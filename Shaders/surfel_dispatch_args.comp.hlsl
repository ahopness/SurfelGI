StructuredBuffer<int> poolMax : register(t0, space0);
RWStructuredBuffer<uint> indirectArgs : register(u0, space1);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int highMark = poolMax[0];
    int groups = max(1, (highMark + 63) / 64);
    indirectArgs[0] = uint(groups);
    indirectArgs[1] = 1u;
    indirectArgs[2] = 1u;
}
