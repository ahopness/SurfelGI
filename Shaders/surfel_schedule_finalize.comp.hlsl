cbuffer ScheduleUniforms : register(b0, space2) {
    uint tileCount;
    uint frame;
    uint budget;
    uint pad;
};

RWStructuredBuffer<int> tileAlloc : register(u0, space1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= tileCount) { return; }
    tileAlloc[id.x * 2u] = (tileAlloc[id.x * 2u] == 2) ? 1 : 0;
}
