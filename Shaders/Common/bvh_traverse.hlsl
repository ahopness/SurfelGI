#ifndef SURFEL_BVH_TRAVERSE_HLSL
#define SURFEL_BVH_TRAVERSE_HLSL

static const uint BVH_STACK_DEPTH = 60u;
static const float BVH_INFINITY = 1e20;
static const float TRI_INTERSECT_EPSILON = 1e-5;

struct Ray {
    float3 origin;
    float3 direction;
};

struct IntersectionResult {
    bool didHit;
    uint4 indices;
    float3 normal;
    float3 barycoord;
    float side;
    float dist;
};

float3 getVertexAttribute(float3 barycoord, uint3 indices) {
    float3 n0 = bvh_attribute[indices.x].xyz;
    float3 n1 = bvh_attribute[indices.y].xyz;
    float3 n2 = bvh_attribute[indices.z].xyz;
    return barycoord.x * n0 + barycoord.y * n1 + barycoord.z * n2;
}

bool intersectsBounds(
    Ray ray,
    BVHNode node,
    float3 invDir,
    out float dist
) {
    float3 boundsMin = float3(node.boundsMinX, node.boundsMinY, node.boundsMinZ);
    float3 boundsMax = float3(node.boundsMaxX, node.boundsMaxY, node.boundsMaxZ);

    float3 tMinPlane = (boundsMin - ray.origin) * invDir;
    float3 tMaxPlane = (boundsMax - ray.origin) * invDir;

    float3 tMinHit = min(tMinPlane, tMaxPlane);
    float3 tMaxHit = max(tMinPlane, tMaxPlane);

    float t0 = max(max(tMinHit.x, tMinHit.y), tMinHit.z);
    float t1 = min(min(tMaxHit.x, tMaxHit.y), tMaxHit.z);

    dist = max(t0, 0.0);
    return t1 >= dist;
}

IntersectionResult intersectsTriangle(Ray ray, float3 a, float3 b, float3 c) {
    IntersectionResult result;
    result.didHit = false;
    result.indices = uint4(0u, 0u, 0u, 0u);
    result.normal = float3(0.0, 0.0, 0.0);
    result.barycoord = float3(0.0, 0.0, 0.0);
    result.side = 0.0;
    result.dist = BVH_INFINITY;

    float3 edge1 = b - a;
    float3 edge2 = c - a;
    float3 n = cross(edge1, edge2);

    float det = -dot(ray.direction, n);
    if (abs(det) < TRI_INTERSECT_EPSILON) {
        return result;
    }

    float invdet = 1.0 / det;
    float3 AO = ray.origin - a;
    float3 DAO = cross(AO, ray.direction);

    float u = dot(edge2, DAO) * invdet;
    float v = -dot(edge1, DAO) * invdet;
    float t = dot(AO, n) * invdet;
    float w = 1.0 - u - v;

    if (u < -TRI_INTERSECT_EPSILON || v < -TRI_INTERSECT_EPSILON || w < -TRI_INTERSECT_EPSILON || t < TRI_INTERSECT_EPSILON) {
        return result;
    }

    result.didHit = true;
    result.barycoord = float3(w, u, v);
    result.dist = t;
    result.side = sign(det);
    result.normal = result.side * normalize(n);
    return result;
}

IntersectionResult intersectTriangles(uint offset, uint count, Ray ray) {
    IntersectionResult closestResult;
    closestResult.didHit = false;
    closestResult.indices = uint4(0u, 0u, 0u, 0u);
    closestResult.normal = float3(0.0, 0.0, 0.0);
    closestResult.barycoord = float3(0.0, 0.0, 0.0);
    closestResult.side = 0.0;
    closestResult.dist = BVH_INFINITY;

    for (uint i = offset; i < offset + count; i = i + 1u) {
        uint3 indices = bvh_index[i].xyz;
        float3 a = bvh_position[indices.x].xyz;
        float3 b = bvh_position[indices.y].xyz;
        float3 c = bvh_position[indices.z].xyz;

        IntersectionResult triResult = intersectsTriangle(ray, a, b, c);
        if (triResult.didHit && triResult.dist < closestResult.dist) {
            closestResult = triResult;
            closestResult.indices = uint4(indices, i);
        }
    }

    return closestResult;
}

IntersectionResult bvhTrace(Ray ray, float maxDistance, bool anyHit) {
    float3 zeroMask = float3(
        ray.direction.x == 0.0 ? 1e20 : 0.0,
        ray.direction.y == 0.0 ? 1e20 : 0.0,
        ray.direction.z == 0.0 ? 1e20 : 0.0
    );
    float3 invDir = sign(ray.direction) / max(abs(ray.direction), float3(1e-20, 1e-20, 1e-20)) + zeroMask;

    int pointer = 0;
    uint stack[BVH_STACK_DEPTH];
    stack[0] = 0u;

    IntersectionResult bestHit;
    bestHit.didHit = false;
    bestHit.indices = uint4(0u, 0u, 0u, 0u);
    bestHit.normal = float3(0.0, 0.0, 0.0);
    bestHit.barycoord = float3(0.0, 0.0, 0.0);
    bestHit.side = 0.0;
    bestHit.dist = maxDistance;

    while (pointer >= 0 && pointer < int(BVH_STACK_DEPTH)) {
        uint currNodeIndex = stack[pointer];
        BVHNode node = bvh[currNodeIndex];
        pointer = pointer - 1;

        float boundsHitDistance = 0.0;
        if (!intersectsBounds(ray, node, invDir, boundsHitDistance) || boundsHitDistance > bestHit.dist) {
            continue;
        }

        uint boundsInfox = node.splitAxisOrTriangleCount;
        uint boundsInfoy = node.rightChildOrTriangleOffset;
        bool isLeaf = (boundsInfox & 0xffff0000u) != 0u;

        if (isLeaf) {
            uint count = boundsInfox & 0x0000ffffu;
            uint offset = boundsInfoy;
            IntersectionResult localHit = intersectTriangles(offset, count, ray);
            if (localHit.didHit && localHit.dist < bestHit.dist) {
                bestHit = localHit;
                if (anyHit) { return bestHit; }
            }
        } else {
            uint leftIndex = currNodeIndex + 1u;
            uint splitAxis = boundsInfox & 0x0000ffffu;
            uint rightIndex = currNodeIndex + boundsInfoy;

            float dirAxis = splitAxis == 0u ? ray.direction.x : (splitAxis == 1u ? ray.direction.y : ray.direction.z);
            bool leftToRight = dirAxis >= 0.0;
            uint c1 = leftToRight ? leftIndex : rightIndex;
            uint c2 = leftToRight ? rightIndex : leftIndex;

            pointer = pointer + 1;
            if (pointer < int(BVH_STACK_DEPTH)) stack[pointer] = c2;
            pointer = pointer + 1;
            if (pointer < int(BVH_STACK_DEPTH)) stack[pointer] = c1;
        }
    }

    return bestHit;
}

IntersectionResult bvhIntersectFirstHit(Ray ray) { return bvhTrace(ray, BVH_INFINITY, false); }
bool bvhOccluded(Ray ray) { return bvhTrace(ray, BVH_INFINITY, true).didHit; }

#endif
