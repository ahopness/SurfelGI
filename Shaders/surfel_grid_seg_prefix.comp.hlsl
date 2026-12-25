cbuffer GridUniforms : register(b0, space2) {
    float4 camPos;
    float4 gridOrigin;
    int totalCells;
    int segments;
    int listCapacity;
    int _pad0;
};

RWStructuredBuffer<int> segSums : register(u0, space1);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int accum = 0;
    for (int i = 0; i < segments; i = i + 1) {
        accum += segSums[i];
        segSums[i] = accum;
    }
}
