RWStructuredBuffer<int> spawnCounter : register(u0, space1);
RWStructuredBuffer<int> retiredCounter : register(u1, space1);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int old;
    InterlockedExchange(spawnCounter[0], 0, old);
    InterlockedExchange(retiredCounter[0], 0, old);
}
