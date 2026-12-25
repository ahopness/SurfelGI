static const int SEGMENT_SIZE = 1024;

cbuffer GridUniforms : register(b0, space2) {
    float4 camPos;
    float4 gridOrigin;
    int totalCells;
    int segments;
    int listCapacity;
    int _pad0;
};

StructuredBuffer<int> offsetsAndList : register(t0, space0);
RWStructuredBuffer<int> segSums : register(u0, space1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int seg = int(id.x);
    if (seg < segments) {
        int base = seg * SEGMENT_SIZE;
        int last = min(base + SEGMENT_SIZE - 1, totalCells);
        segSums[seg] = offsetsAndList[last];
    }
}
