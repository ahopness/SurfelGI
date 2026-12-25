#include "update_schedule.hlsl"

cbuffer ScheduleUniforms : register(b0, space2) {
    uint tileCount;
    uint frame;
    uint budget;
    uint pad;
};

RWStructuredBuffer<int> tileAlloc : register(u0, space1);
RWStructuredBuffer<int> selectedTiles : register(u1, space1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint lane = id.x;
    if (lane >= min(budget, tileCount)) { return; }
    uint count = (tileCount - 1u - lane) / budget + 1u;
    uint start = (frame + lane * 17u) % count;
    for (uint k = 0u; k < count; k++) {
        uint rank = lane + ((start + k) % count) * budget;
        uint tile = permute_update_index(rank, tileCount);
        if (tileAlloc[tile * 2u] == 1) {
            tileAlloc[tile * 2u] = 2;
            selectedTiles[lane] = int(tile);
            return;
        }
    }
    selectedTiles[lane] = -1;
}
