#ifndef SURFEL_GRID_HELPERS_HLSL
#define SURFEL_GRID_HELPERS_HLSL

struct SurfelGridMinMax {
    uint4 c0_min;
    uint4 c0_max;
    uint4 c1_min;
    uint4 c1_max;
    uint cascadeCount;
};

int3 surfel_pos_to_grid_coord(float3 pRel) {
    return int3(floor(pRel / SURFEL_GRID_CELL_DIAMETER));
}

float surfel_grid_coord_to_cascade_float(int3 coord) {
    float3 fcoord = float3(coord) + float3(0.5, 0.5, 0.5);
    float max_c = max(abs(fcoord.x), max(abs(fcoord.y), abs(fcoord.z)));
    return log2(max_c / (float(SURFEL_CS) * 0.5));
}

uint surfel_cascade_float_to_cascade(float cf) {
    float v = ceil(max(0.0, cf));
    float clamped = clamp(v, 0.0, float(SURFEL_CASCADES - 1));
    return uint(clamped);
}

int3 surfel_grid_coord_within_cascade(int3 coord, uint cascade) {
    return (coord >> int(cascade)) + int3(SURFEL_CS / 2, SURFEL_CS / 2, SURFEL_CS / 2);
}

float3 surfel_grid_coord_center(uint4 coord, float3 eye_pos) {
    float3 gridPos = float3(coord.xyz) + float3(0.5, 0.5, 0.5) - float3(float(SURFEL_CS) * 0.5, float(SURFEL_CS) * 0.5, float(SURFEL_CS) * 0.5);
    float3 posInCascade = gridPos * SURFEL_GRID_CELL_DIAMETER;
    float cascadeScale = float(1u << coord.w);
    return eye_pos + posInCascade * cascadeScale;
}

uint4 surfel_grid_coord_to_c4(int3 coord) {
    float cf = surfel_grid_coord_to_cascade_float(coord);
    uint cascade = surfel_cascade_float_to_cascade(cf);
    int3 ucoord = surfel_grid_coord_within_cascade(coord, cascade);
    int3 clamped = clamp(ucoord, int3(0, 0, 0), int3(SURFEL_CS - 1, SURFEL_CS - 1, SURFEL_CS - 1));
    return uint4(uint(clamped.x), uint(clamped.y), uint(clamped.z), cascade);
}

uint surfel_grid_c4_to_hash(uint4 c4) {
    uint cs = uint(SURFEL_CS);
    return c4.x + c4.y * cs + c4.z * cs * cs + c4.w * cs * cs * cs;
}

uint surfel_grid_coord_to_hash(int3 coord) {
    return surfel_grid_c4_to_hash(surfel_grid_coord_to_c4(coord));
}

float surfel_radius_for_pos(float3 pos, float3 camPos) {
    float dist = length(pos - camPos);
    float cascadeRadius = SURFEL_GRID_CELL_DIAMETER * float(SURFEL_CS) * 0.5;
    return SURFEL_BASE_RADIUS * max(1.0, dist / cascadeRadius);
}

bool surfel_intersects_grid_coord(
    float3 surfelWorldPos,
    float3 normal,
    float radius,
    uint4 c4,
    float3 gridOrigin
) {
    float3 cellCenterWorld = surfel_grid_coord_center(c4, gridOrigin);
    float cascadeScale = float(1u << c4.w);
    float cellRadius = SURFEL_GRID_CELL_DIAMETER * 0.5 * cascadeScale;

    float3 cellLocalPos = surfelWorldPos - cellCenterWorld;
    float3 closestPoint = clamp(cellLocalPos, float3(-cellRadius, -cellRadius, -cellRadius), float3(cellRadius, cellRadius, cellRadius));
    float3 posOffset = cellLocalPos - closestPoint;

    float distLen = length(posOffset);
    float dotNormal = abs(dot(posOffset, normal));
    float mahalanobisDist = distLen * (1.0 + dotNormal * SURFEL_NORMAL_DIRECTION_SQUISH);

    return mahalanobisDist < radius;
}

SurfelGridMinMax get_surfel_grid_box_min_max(float3 pRel) {
    float radius = surfel_radius_for_pos(pRel, float3(0.0, 0.0, 0.0)) * SURFEL_RADIUS_OVERSCALE;
    float3 boxMin = pRel - float3(radius, radius, radius);
    float3 boxMax = pRel + float3(radius, radius, radius);

    int3 gridMin = surfel_pos_to_grid_coord(boxMin);
    int3 gridMax = surfel_pos_to_grid_coord(boxMax);
    int3 centerCoord = surfel_pos_to_grid_coord(pRel);

    float cf = surfel_grid_coord_to_cascade_float(centerCoord);
    uint c0 = surfel_cascade_float_to_cascade(cf - 0.2);
    uint c1 = surfel_cascade_float_to_cascade(cf + 0.2);

    int3 limit = int3(SURFEL_CS - 1, SURFEL_CS - 1, SURFEL_CS - 1);
    int3 minC0 = clamp(surfel_grid_coord_within_cascade(gridMin, c0), int3(0, 0, 0), limit);
    int3 maxC0 = clamp(surfel_grid_coord_within_cascade(gridMax, c0), int3(0, 0, 0), limit);
    int3 minC1 = clamp(surfel_grid_coord_within_cascade(gridMin, c1), int3(0, 0, 0), limit);
    int3 maxC1 = clamp(surfel_grid_coord_within_cascade(gridMax, c1), int3(0, 0, 0), limit);

    SurfelGridMinMax res;
    res.c0_min = uint4(uint(minC0.x), uint(minC0.y), uint(minC0.z), c0);
    res.c0_max = uint4(uint(maxC0.x), uint(maxC0.y), uint(maxC0.z), c0);
    res.c1_min = uint4(uint(minC1.x), uint(minC1.y), uint(minC1.z), c1);
    res.c1_max = uint4(uint(maxC1.x), uint(maxC1.y), uint(maxC1.z), c1);
    res.cascadeCount = (c0 != c1) ? 2u : 1u;
    return res;
}

float3 reconstruct_view_position(float2 uv, float depth, float4x4 projInv) {
    float4 ndc = float4(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    float4 clip = mul(projInv, ndc);
    return clip.xyz / clip.w;
}

#endif
