#include "constants.hlsl"
#include "grid_helpers.hlsl"

cbuffer AgeUniforms : register(b0, space2) {
    float4 prevCamPos;
    float4 prevGridOrigin;
};

StructuredBuffer<int> offsetsAndList : register(t0, space0);

RWStructuredBuffer<SurfelPacked> surfels : register(u0, space1);
RWStructuredBuffer<int> poolBuf : register(u1, space1);
RWStructuredBuffer<int> poolAlloc : register(u2, space1);
RWStructuredBuffer<int> poolMax : register(u3, space1);
RWStructuredBuffer<int> touched : register(u4, space1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int idx = int(id.x);
    int total = 0;
    InterlockedAdd(poolMax[0], 0, total);
    uint surfelCap, surfelStride;
    surfels.GetDimensions(surfelCap, surfelStride);
    if (idx >= total || uint(idx) >= surfelCap) {
        return;
    }

    int currentAge = surfels[idx].age;
    int income = 0;
    InterlockedMin(touched[idx], 0, income);

    if (currentAge < SURFEL_TTL) {
        if (income == SURFEL_KILL_SIGNAL) {
            currentAge = SURFEL_LIFE_RECYCLE;
            surfels[idx].age = SURFEL_LIFE_RECYCLE;
        } else {
            int delta = 1;

            float4 posb = surfels[idx].posb;
            float3 pRel = posb.xyz - prevGridOrigin.xyz;
            int3 gridCoord = surfel_pos_to_grid_coord(pRel);
            uint4 c4 = surfel_grid_coord_to_c4(gridCoord);
            uint hashVal = surfel_grid_c4_to_hash(c4);
            int cellIdx = int(hashVal);

            int start = offsetsAndList[cellIdx];
            int end = offsetsAndList[cellIdx + 1];
            int count = end - start;

            int SAFE_CAP = MAX_SURFELS_PER_CELL_FOR_KEEP_ALIVE;
            int excess = max(0, count - SAFE_CAP);

            if (count > SAFE_CAP) {
                delta += excess / 10;
            }
            if (count > SAFE_CAP * 2) {
                delta += (excess * excess) / 32;
            }

            int nextAge = max(0, currentAge + max(min(delta, 8) - income, 0));
            currentAge = nextAge;
            surfels[idx].age = nextAge;
        }

        if (currentAge >= SURFEL_TTL) {
            surfels[idx].age = SURFEL_LIFE_RECYCLED;
            int surfelAllocCount = 0;
            InterlockedAdd(poolAlloc[0], -1, surfelAllocCount);
            int freedSlot = surfelAllocCount - 1;
            uint poolLen, poolStride;
            poolBuf.GetDimensions(poolLen, poolStride);
            if (freedSlot >= 0 && uint(freedSlot) < poolLen) {
                poolBuf[freedSlot] = idx;
            }
        }
    }
}
