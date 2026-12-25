#ifndef SURFEL_VERTEX_PACKED_HLSL
#define SURFEL_VERTEX_PACKED_HLSL

struct VertexPacked {
    float4 data0;
};

struct Vertex {
    float3 position;
    float3 normal;
};

uint pack_unorm(float val, uint bitCount) {
    uint maxVal = (1u << bitCount) - 1u;
    return uint(clamp(val, 0.0, 1.0) * float(maxVal));
}

float pack_normal_11_10_11(float3 n) {
    uint pckd = 0u;
    pckd += pack_unorm(n.x * 0.5 + 0.5, 11u);
    pckd += pack_unorm(n.y * 0.5 + 0.5, 10u) << 11u;
    pckd += pack_unorm(n.z * 0.5 + 0.5, 11u) << 21u;
    return asfloat(pckd);
}

float3 unpack_unit_direction_11_10_11(uint pck) {
    uint mask11 = 2047u;
    uint mask10 = 1023u;
    float div11 = 2047.0;
    float div10 = 1023.0;

    float x = float(pck & mask11) * 2.0 / div11 - 1.0;
    float y = float((pck >> 11u) & mask10) * 2.0 / div10 - 1.0;
    float z = float(pck >> 21u) * 2.0 / div11 - 1.0;
    return float3(x, y, z);
}

VertexPacked pack_vertex(Vertex v) {
    VertexPacked p;
    p.data0 = float4(v.position, pack_normal_11_10_11(v.normal));
    return p;
}

Vertex unpack_vertex(VertexPacked p) {
    Vertex res;
    res.position = p.data0.xyz;
    res.normal = unpack_unit_direction_11_10_11(asuint(p.data0.w));
    return res;
}

#endif
