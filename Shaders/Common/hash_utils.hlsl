#ifndef SURFEL_HASH_UTILS_HLSL
#define SURFEL_HASH_UTILS_HLSL

uint hash1(uint x_in) {
    uint x = x_in;
    x += (x << 10u);
    x ^= (x >> 6u);
    x += (x << 3u);
    x ^= (x >> 11u);
    x += (x << 15u);
    return x;
}

uint hash1_mut(inout uint h) {
    uint res = h;
    h = hash1(res);
    return res;
}

uint hashCombine2(uint x, uint y) {
    uint M = 1664525u;
    uint C = 1013904223u;
    uint seed = (x * M + y + C) * M;
    seed ^= (seed >> 11u);
    seed ^= (seed << 7u) & 0x9d2c5680u;
    seed ^= (seed << 15u) & 0xefc60000u;
    seed ^= (seed >> 18u);
    return seed;
}

float uintToU01Float(uint h_in) {
    uint h = h_in;
    uint mantissaMask = 0x007fffffu;
    uint one = 0x3f800000u;
    h &= mantissaMask;
    h |= one;
    float r2 = asfloat(h);
    return r2 - 1.0;
}

#endif
