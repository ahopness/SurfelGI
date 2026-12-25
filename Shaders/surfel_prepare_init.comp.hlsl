#include "constants.hlsl"

RWStructuredBuffer<SurfelPacked> surfels : register(u0, space1);
RWStructuredBuffer<int> poolBuf : register(u1, space1);
RWStructuredBuffer<int> poolAlloc : register(u2, space1);
RWStructuredBuffer<int> poolMax : register(u3, space1);
RWStructuredBuffer<int> spawnCounter : register(u4, space1);
RWStructuredBuffer<int> retiredCounter : register(u5, space1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x;
    uint cap, stride;
    surfels.GetDimensions(cap, stride);
    if (idx < cap) {
        surfels[idx].age = SURFEL_LIFE_RECYCLED;
        poolBuf[idx] = int(idx);
    }
    if (idx == 0u) {
        int old;
        InterlockedExchange(poolAlloc[0], 0, old);
        InterlockedExchange(poolMax[0], 0, old);
        InterlockedExchange(spawnCounter[0], 0, old);
        InterlockedExchange(retiredCounter[0], 0, old);
    }
}
