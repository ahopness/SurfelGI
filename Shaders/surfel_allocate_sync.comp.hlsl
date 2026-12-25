StructuredBuffer<int> poolAlloc : register(t0, space0);
RWStructuredBuffer<int> aliveAtomic : register(u0, space1);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int allocNow = poolAlloc[0];
    int old;
    InterlockedExchange(aliveAtomic[0], allocNow, old);
}
