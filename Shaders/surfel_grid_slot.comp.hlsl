#include "constants.hlsl"
#include "grid_helpers.hlsl"

cbuffer GridUniforms : register(b0, space2) {
    float4 camPos;
    float4 gridOrigin;
    int totalCells;
    int segments;
    int listCapacity;
    int _pad0;
};

StructuredBuffer<SurfelPacked> surfels : register(t0, space0);
StructuredBuffer<int> poolMax : register(t1, space0);

RWStructuredBuffer<int> offsetsAndList : register(u0, space1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int i = int(id.x);
    int total = poolMax[0];
    uint surfelCap, surfelStride;
    surfels.GetDimensions(surfelCap, surfelStride);
    if (i >= total || id.x >= surfelCap) {
        return;
    }

    SurfelPacked surfel = surfels[i];
    if (surfel.age >= SURFEL_TTL) {
        return;
    }

    float3 worldPos = surfel.posb.xyz;
    float3 normal = surfel_normal(surfel);
    float3 pRel = worldPos - gridOrigin.xyz;
    float gridHalfExtent = SURFEL_GRID_CELL_DIAMETER * float(SURFEL_CS) * 0.5 * exp2(float(SURFEL_CASCADES - 1));
    if (any(abs(pRel) >= float3(gridHalfExtent, gridHalfExtent, gridHalfExtent))) { return; }
    float radius = surfel_radius_for_pos(worldPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;

    SurfelGridMinMax box = get_surfel_grid_box_min_max(pRel);
    for (uint ci = 0u; ci < box.cascadeCount; ci = ci + 1u) {
        bool isC1 = (ci == 1u);
        uint4 currentMin = isC1 ? box.c1_min : box.c0_min;
        uint4 currentMax = isC1 ? box.c1_max : box.c0_max;
        uint cIdx = currentMin.w;

        for (int z = int(currentMin.z); z <= int(currentMax.z); z = z + 1) {
            for (int y = int(currentMin.y); y <= int(currentMax.y); y = y + 1) {
                for (int x = int(currentMin.x); x <= int(currentMax.x); x = x + 1) {
                    uint4 c4 = uint4(uint(x), uint(y), uint(z), cIdx);
                    if (surfel_intersects_grid_coord(worldPos, normal, radius, c4, gridOrigin.xyz)) {
                        int hash = int(surfel_grid_c4_to_hash(c4));
                        int endPlusOne = 0;
                        InterlockedAdd(offsetsAndList[hash], -1, endPlusOne);
                        int writeIdx = endPlusOne - 1;
                        int absoluteIdx = OFFSETS_AND_LIST_START + writeIdx;
                        if (writeIdx >= 0 && absoluteIdx < listCapacity) {
                            offsetsAndList[absoluteIdx] = i;
                        }
                    }
                }
            }
        }
    }
}
