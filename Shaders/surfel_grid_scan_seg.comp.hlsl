#include "constants.hlsl"

static const int SEGMENT_SIZE = 1024;
static const uint STEP_COUNT = 10u; // log2(512) + 1

cbuffer GridUniforms : register(b0, space2) {
    float4 camPos;
    float4 gridOrigin;
    int totalCells;
    int segments;
    int listCapacity;
    int _pad0;
};

RWStructuredBuffer<int> offsetsAndList : register(u0, space1);

groupshared int sharedScan[1024];

[numthreads(512, 1, 1)]
void main(uint3 localId : SV_GroupThreadID, uint3 wgId : SV_GroupID) {
    int lid = int(localId.x);
    int seg = int(wgId.x);
    int base = seg * SEGMENT_SIZE;
    int idx2 = lid * 2;
    int g0 = base + idx2;
    int g1 = g0 + 1;

    bool in0 = g0 <= totalCells;
    bool in1 = g1 <= totalCells;

    sharedScan[idx2] = in0 ? offsetsAndList[g0] : 0;
    sharedScan[idx2 + 1] = in1 ? offsetsAndList[g1] : 0;

    GroupMemoryBarrierWithGroupSync();

    for (uint step = 0u; step < STEP_COUNT; step = step + 1u) {
        int mask = (int(1) << int(step)) - 1;
        int rd = ((lid >> int(step)) << int(step + 1u)) + mask;
        int wr = rd + 1 + (lid & mask);
        if (rd < SEGMENT_SIZE && wr < SEGMENT_SIZE) {
            int neighborVal = sharedScan[rd];
            sharedScan[wr] += neighborVal;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (in0) {
        offsetsAndList[g0] = sharedScan[idx2];
    }
    if (in1) {
        offsetsAndList[g1] = sharedScan[idx2 + 1];
    }
}
