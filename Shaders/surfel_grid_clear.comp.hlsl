#include "constants.hlsl"

cbuffer GridUniforms : register(b0, space2) {
    float4 camPos;
    float4 gridOrigin;
    int totalCells;
    int segments;
    int listCapacity;
    int _pad0;
};

RWStructuredBuffer<int> offsetsAndList : register(u0, space1);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int i = int(id.x);
    if (i <= totalCells) {
        offsetsAndList[i] = 0;
    }
}
