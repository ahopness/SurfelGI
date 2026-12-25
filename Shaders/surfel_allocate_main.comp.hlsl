#include "constants.hlsl"
#include "vertex_packed.hlsl"
#include "grid_helpers.hlsl"
#include "hash_utils.hlsl"

cbuffer AllocateUniforms : register(b0, space2) {
    uint readOffset;
    uint frame;
    uint tileCount;
    uint padding;
    float4 cameraPosition;
};

StructuredBuffer<int> poolBuf : register(t0, space0);
StructuredBuffer<int> tileAlloc : register(t1, space0);
StructuredBuffer<VertexPacked> candPacked : register(t2, space0);
StructuredBuffer<float4> tileIrradiance : register(t3, space0);
StructuredBuffer<int> selectedTiles : register(t4, space0);

RWStructuredBuffer<int> poolAlloc : register(u0, space1);
RWStructuredBuffer<int> poolMax : register(u1, space1);
RWStructuredBuffer<SurfelPacked> surfels : register(u2, space1);
RWStructuredBuffer<SurfelMoments> moments : register(u3, space1);
RWStructuredBuffer<float> guiding : register(u4, space1);
RWStructuredBuffer<float4> surfelDepth : register(u5, space1);
RWStructuredBuffer<int> touched : register(u6, space1);

bool overlaps_preferred_candidate(uint idx, Vertex v, uint scheduledCount) {
    uint priority = hash1(idx ^ frame);
    float radius = surfel_radius_for_pos(v.position, cameraPosition.xyz);
    float maxDistance = radius * 0.30;
    float maxPlaneOffset = radius * 0.04;
    for (uint lane = 0u; lane < scheduledCount; lane++) {
        int otherTile = selectedTiles[lane];
        if (otherTile < 0 || uint(otherTile) == idx) { continue; }
        uint j = uint(otherTile);
        uint otherPriority = hash1(j ^ frame);
        if (otherPriority > priority || (otherPriority == priority && j > idx)) { continue; }
        VertexPacked other = candPacked[j];
        float3 offset = other.data0.xyz - v.position;
        if (dot(offset, offset) < maxDistance * maxDistance &&
            abs(dot(offset, v.normal)) < maxPlaneOffset &&
            dot(v.normal, unpack_vertex(other).normal) > 0.96) {
            return true;
        }
    }
    return false;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint selLen, selStride;
    selectedTiles.GetDimensions(selLen, selStride);
    uint scheduledCount = min(tileCount, selLen);
    if (id.x >= scheduledCount || selectedTiles[id.x] < 0) {
        return;
    }

    uint idx = uint(selectedTiles[id.x]);
    uint surfelCap, surfelStride;
    surfels.GetDimensions(surfelCap, surfelStride);
    int capacity = int(surfelCap);
    uint base = idx * 2u;
    Vertex candidate = unpack_vertex(candPacked[idx]);

    if (!overlaps_preferred_candidate(idx, candidate, scheduledCount)) {
        int prevAlloc = 0;
        InterlockedAdd(poolAlloc[0], 1, prevAlloc);
        if (prevAlloc < capacity) {
            int surfelIdx = poolBuf[prevAlloc];
            InterlockedMax(poolMax[0], surfelIdx + 1);

            float3 norm = normalize(candidate.normal);

            surfels[surfelIdx].posb = float4(candidate.position, float(frame));
            set_surfel_normal(surfels[surfelIdx], norm);
            surfels[surfelIdx].age = 0;
            int oldTouched;
            InterlockedExchange(touched[surfelIdx], 0, oldTouched);

            uint tileTexels = SURFEL_DEPTH_TEXELS * SURFEL_DEPTH_TEXELS;
            uint depthBase = uint(surfelIdx) * tileTexels;
            for (uint i = 0u; i < tileTexels; i = i + 1u) {
                surfelDepth[depthBase + i] = float4(0.0, 0.0, 0.0, 0.0);
            }

            int parentSid = tileAlloc[base + 1u];
            uint childBase = uint(surfelIdx) * SLG_TOTAL_FLOATS;
            float4 tileGI = tileIrradiance[idx];
            uint historySlot = uint(surfelIdx) + readOffset;

            bool transplanted = false;
            if (parentSid >= 0 && parentSid < capacity && parentSid != surfelIdx) {
                SurfelPacked parentSurfel = surfels[parentSid];
                float3 parentNormal = surfel_normal(parentSurfel);
                if (parentSurfel.age < SURFEL_TTL && dot(parentNormal, norm) > 0.95) {
                    transplanted = true;
                    uint parentBase = uint(parentSid) * SLG_TOTAL_FLOATS;
                    for (uint i = 0u; i < SLG_TOTAL_FLOATS; i = i + 1u) {
                        guiding[childBase + i] = guiding[parentBase + i];
                    }

                    uint parentHistorySlot = uint(parentSid) + readOffset;
                    float4 parentIrr = moments[parentHistorySlot].irradiance;
                    float3 seedColor = (tileGI.w > 1e-5) ? tileGI.xyz : parentIrr.xyz;
                    float priorCount = clamp(parentIrr.w, 1.0, 4.0);

                    moments[historySlot].irradiance = float4(seedColor, priorCount);
                    moments[historySlot].msmeData0 = float4(seedColor, 1.0);
                    moments[historySlot].msmeData1 = float4(1.0, 1.0, 1.0, 1.0);
                }
            }

            if (!transplanted) {
                for (uint i = 0u; i < SLG_TOTAL_FLOATS; i = i + 1u) {
                    guiding[childBase + i] = 0.0;
                }
                float priorCount = (tileGI.w > 1e-5) ? 2.0 : 0.0;
                moments[historySlot].irradiance = float4(tileGI.xyz, priorCount);
                moments[historySlot].msmeData0 = float4(tileGI.xyz, 1.0);
                moments[historySlot].msmeData1 = float4(1.0, 1.0, 1.0, 1.0);
            }
        } else {
            int dummy;
            InterlockedAdd(poolAlloc[0], -1, dummy);
        }
    }
}
