#include "constants.hlsl"
#include "grid_helpers.hlsl"

static const uint MODE_ALBEDO_MATCH = 18u;

cbuffer DebugUniforms : register(b0, space2) {
    column_major float4x4 projInv;
    column_major float4x4 camWorld;
    float4 camPos;
    float4 prevCamPos;
    float4 gridOrigin;
    float4 occParams;
    uint width;
    uint height;
    uint momentsOffset;
    uint frame;
    uint gridStride;
    uint debugMode;
    float varianceScale;
    int maxFetch;
};

Texture2D<float> texDepth : register(t0, space0);
SamplerState texDepthSampler : register(s0, space0);
Texture2D<float4> texAlbedo : register(t1, space0);
SamplerState texAlbedoSampler : register(s1, space0);
Texture2DArray<float4> diffuseTex : register(t2, space0);
SamplerState diffuseTexSampler : register(s2, space0);

StructuredBuffer<BVHNode> bvh : register(t3, space0);
StructuredBuffer<float4> bvh_position : register(t4, space0);
StructuredBuffer<uint4> bvh_index : register(t5, space0);
StructuredBuffer<float4> bvh_attribute : register(t6, space0);

#include "bvh_traverse.hlsl"

RWStructuredBuffer<float4> overlay : register(u0, space1);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int x = int(id.x);
    int y = int(id.y);
    int W = int(width);
    int H = int(height);
    if (x >= W || y >= H) {
        return;
    }

    float2 uvCoord = float2((float(x) + 0.5) / float(W), (float(y) + 0.5) / float(H));
    float depth = texDepth.SampleLevel(texDepthSampler, uvCoord, 0.0);
    bool validDepth = depth > 1e-6 && depth < 1.0;

    float3 viewPos = reconstruct_view_position(uvCoord, depth, projInv);
    float3 worldPos = mul(camWorld, float4(viewPos, 1.0)).xyz;

    float4 outC = float4(0.0, 0.0, 0.0, 0.0);
    if (validDepth) {
        Ray ray;
        ray.origin = camPos.xyz;
        ray.direction = normalize(worldPos - camPos.xyz);

        IntersectionResult hit = bvhIntersectFirstHit(ray);
        if (hit.didHit) {
            float3 uvMat = getVertexAttribute(hit.barycoord, hit.indices.xyz);
            int matId = int(round(uvMat.z));
            uint dw, dh, layers;
            diffuseTex.GetDimensions(dw, dh, layers);
            int layer = clamp(matId, 0, max(0, int(layers) - 1));
            float3 arrayAlbedo = diffuseTex.SampleLevel(diffuseTexSampler, float3(uvMat.xy, float(layer)), 0.0).rgb;
            float3 gbufferAlbedo = texAlbedo.SampleLevel(texAlbedoSampler, uvCoord, 0.0).rgb;
            float3 err = abs(arrayAlbedo - gbufferAlbedo);
            float3 color = (debugMode == MODE_ALBEDO_MATCH) ? err : arrayAlbedo;
            outC = float4(color, 1.0);
        } else {
            outC = float4(0.0, 0.0, 0.0, 1.0);
        }
    }

    int flatPix = y * W + x;
    overlay[flatPix] = validDepth ? outC : float4(0.0, 0.0, 0.0, 0.0);
}
