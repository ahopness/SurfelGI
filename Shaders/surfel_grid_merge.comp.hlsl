static const int SEGMENT_SIZE = 1024;

cbuffer GridUniforms : register(b0, space2) {
    float4 camPos;
    float4 gridOrigin;
    int totalCells;
    int segments;
    int listCapacity;
    int _pad0;
};

StructuredBuffer<int> segSums : register(t0, space0);
RWStructuredBuffer<int> offsetsAndList : register(u0, space1);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int idx = int(id.x);
    if (idx <= totalCells) {
        int seg = idx / SEGMENT_SIZE;
        if (seg > 0) {
            int prevSum = segSums[seg - 1];
            offsetsAndList[idx] = offsetsAndList[idx] + prevSum;
        }
    }
}
