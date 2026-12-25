#include "constants.hlsl"
#include "grid_helpers.hlsl"

cbuffer ResolveUniforms : register(b0, space2) {
    column_major float4x4 projInv;
    column_major float4x4 camWorld;
    float4 camPos;
    float4 gridOrigin;
    float4 occParams;
    uint width;
    uint height;
    uint resolveOffset;
    uint frame;
};

Texture2D<float> texDepth : register(t0, space0);
SamplerState texDepthSampler : register(s0, space0);
Texture2D<float4> texNormal : register(t1, space0);
SamplerState texNormalSampler : register(s1, space0);

StructuredBuffer<SurfelPacked> surfels : register(t2, space0);
StructuredBuffer<SurfelMoments> moments : register(t3, space0);
StructuredBuffer<int> offsetsAndList : register(t4, space0);
StructuredBuffer<float4> surfelDepth : register(t5, space0);

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> outputTex : register(u0, space1);
RWStructuredBuffer<int> touched : register(u1, space1);

float4 load_radial_depth(uint index) { return surfelDepth[index]; }
#include "radial_depth.hlsl"

float4 resolveIrradiance(
    int sid,
    float3 worldPos,
    float3 pixNormal
) {
    SurfelPacked s = surfels[sid];
    float3 sNor = surfel_normal(s);
    float weightDir = dot(sNor, pixNormal);
    if (weightDir <= 0.0) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    uint momentsIndex = uint(sid) + resolveOffset;
    SurfelMoments m = moments[momentsIndex];
    float samples = m.irradiance.w;
    if (samples <= 0.0) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float3 sPos = s.posb.xyz;
    float sRad = surfel_radius_for_pos(sPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;
    float eps = radius_based_epsilon(sRad);
    float3 sPosWithOffset = sPos + sNor * eps;
    float3 dV = worldPos - sPosWithOffset;
    float distSq = dot(dV, dV);
    if (distSq >= sRad * sRad) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float distLen = sqrt(distSq);

    float dotN = abs(dot(dV, sNor));
    float squishFactor = 1.0 + dotN * SURFEL_NORMAL_DIRECTION_SQUISH;
    float mahalanobisDist = distLen * squishFactor;

    float weightGeom = (1.0 - smoothstep(0.0, sRad, mahalanobisDist));
    float geomW = weightGeom * weightDir;
    if (geomW <= 0.0) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float3 sIrr = m.irradiance.xyz;
    float birthFrame = s.posb.w;
    float sinceBirth = float(frame) - birthFrame;

    float3 dirWS = dV / max(1e-6, distLen);
    float occ = surfel_radial_occlusion(uint(sid), dirWS, sNor, distLen, occParams);
    geomW *= occ;

    float fade = clamp((sinceBirth + 1.0) / FADE_FRAMES, 0.0, 1.0);
    float conf = clamp(samples / TARGET_SAMPLE_COUNT, 0.0, 1.0);
    float wFinal = geomW * fade * conf;

    return float4(sIrr * wFinal, wFinal);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    uint y = id.y;
    if (x >= width || y >= height) {
        return;
    }

    float2 uv = float2((float(x) + 0.5) / float(width), (float(y) + 0.5) / float(height));
    float depth = texDepth.SampleLevel(texDepthSampler, uv, 0.0);
    bool valid = depth < 1.0 && depth > 0.0;

    float4 outColor = float4(0.0, 0.0, 0.0, 0.0);

    if (valid) {
        float3 encN = texNormal.SampleLevel(texNormalSampler, uv, 0.0).xyz;
        float3 pixNormal = normalize(encN * 2.0 - 1.0);

        float3 viewPos = reconstruct_view_position(uv, depth, projInv);
        float3 worldPos = mul(camWorld, float4(viewPos, 1.0)).xyz;

        float3 pRel = worldPos - gridOrigin.xyz;
        int3 gridCoord = surfel_pos_to_grid_coord(pRel);
        uint4 c4 = surfel_grid_coord_to_c4(gridCoord);
        uint rawHash = surfel_grid_c4_to_hash(c4);
        int cellIdx = int(rawHash);

        uint listLen, listStride;
        offsetsAndList.GetDimensions(listLen, listStride);
        uint surfelCap, surfelStride;
        surfels.GetDimensions(surfelCap, surfelStride);

        int start = offsetsAndList[cellIdx];
        int end = offsetsAndList[cellIdx + 1];
        int listEnd = min(end, int(listLen) - OFFSETS_AND_LIST_START);
        int count = max(listEnd - start, 0);

        float3 sumLight = float3(0.0, 0.0, 0.0);
        float sumWeight = 0.0;
        float bestContrib = 0.0;
        int bestSid = -1;
        int capacity = int(surfelCap);

        for (int i = 0; i < count; i = i + 1) {
            int sid = offsetsAndList[OFFSETS_AND_LIST_START + start + i];
            if (sid >= 0 && sid < capacity && surfels[sid].age < SURFEL_TTL) {
                float4 irr = resolveIrradiance(sid, worldPos, pixNormal);
                if (irr.w > bestContrib) {
                    bestContrib = irr.w;
                    bestSid = sid;
                }
                sumLight += irr.xyz;
                sumWeight += irr.w;
            }
        }

        float3 light = (sumWeight > 1e-5) ? (sumLight / sumWeight) : float3(0.0, 0.0, 0.0);
        float coverage = smoothstep(0.0, 0.01, sumWeight);
        outColor = float4(light, coverage);

        float dominance = bestContrib / (sumWeight + 1e-5);
        if (bestSid >= 0 && dominance > 0.5) {
            float impRange = float(SURFEL_IMPORTANCE_DIRECT_MAX - SURFEL_IMPORTANCE_INDIRECT_MAX);
            float base = float(SURFEL_IMPORTANCE_INDIRECT_MAX);
            int importance = clamp(int(base + dominance * impRange), 0, 100);
            InterlockedMax(touched[bestSid], importance);
        }

        if (bestSid >= 0 && bestContrib > 0.05) {
            InterlockedMax(touched[bestSid], 2);
        }
    }

    outputTex[int2(int(x), int(y))] = outColor;
}
