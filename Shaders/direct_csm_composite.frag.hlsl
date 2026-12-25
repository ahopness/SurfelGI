static const float PI = 3.141592653589793238462;

cbuffer CompositeUniforms : register(b0, space3) {
    column_major float4x4 projInv;
    column_major float4x4 camWorld;
    column_major float4x4 viewMat;
    column_major float4x4 csmLightViewProj0;
    column_major float4x4 csmLightViewProj1;
    column_major float4x4 csmLightViewProj2;
    column_major float4x4 csmLightViewProj3;
    float4 csmSplits;
    float4 lightDir;
    float4 lightColor;
    float4 camPos;
    float2 screenSize;
    uint giMode; // 0 = Combined, 1 = Direct, 2 = Indirect
    float indirectIntensity;
    float shadowBias;
    float exposure;
    uint csmEnabled;
    uint encodeSrgb;
};

Texture2D<float> texDepth : register(t0, space2);
SamplerState texDepthSampler : register(s0, space2);
Texture2D<float4> texNormal : register(t1, space2);
SamplerState texNormalSampler : register(s1, space2);
Texture2D<float4> texAlbedo : register(t2, space2);
SamplerState texAlbedoSampler : register(s2, space2);
Texture2D<float4> texGi : register(t3, space2);
SamplerState texGiSampler : register(s3, space2);
Texture2D<float4> texEnv : register(t4, space2);
SamplerState texEnvSampler : register(s4, space2);
Texture2DArray<float> shadowMapArray : register(t5, space2);
SamplerState shadowSampler : register(s5, space2);

struct FragmentInput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

float3 reconstruct_view_pos(float2 uv, float depth) {
    float4 ndc = float4(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    float4 clip = mul(projInv, ndc);
    return clip.xyz / clip.w;
}

float2 envEquirectUV(float3 dirW) {
    float3 d = normalize(dirW);
    float uCoord = atan2(d.z, d.x) * (0.5 / PI) + 0.5;
    float vCoord = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return float2(uCoord, vCoord);
}

float4x4 shadowMatrix(int c) {
    switch (c) {
        case 0: return csmLightViewProj0;
        case 1: return csmLightViewProj1;
        case 2: return csmLightViewProj2;
        default: return csmLightViewProj3;
    }
}

float filterShadow(int c, float3 worldPos, float3 normal, float NdotL) {
    float4x4 m = shadowMatrix(c);
    uint width, height, layers;
    shadowMapArray.GetDimensions(width, height, layers);
    float2 dims = float2(width, height);
    // HLSL indexes matrix rows, including for column-major storage.
    // Orthographic matrix row norms give world units per shadow texel.
    float sx = length(m[0].xyz);
    float sy = length(m[1].xyz);
    float texelWorld = 2.0 / (max(sx, sy) * dims.x);
    float3 offset = normal * texelWorld * 0.35 * sqrt(max(0.0, 1.0 - NdotL * NdotL));
    float4 clip = mul(m, float4(worldPos + offset, 1.0));
    float3 p = clip.xyz / clip.w;
    float2 uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    if (any(uv < float2(0.0, 0.0)) || any(uv > float2(1.0, 1.0)) || p.z < 0.0 || p.z > 1.0) { return 1.0; }
    float lightDepthScale = length(m[2].xyz);
    float bias = lightDepthScale * texelWorld * (0.08 + 0.25 * (1.0 - NdotL));
    float3 axisX = normalize(m[0].xyz);
    float3 axisY = normalize(m[1].xyz);
    float3 axisZ = normalize(m[2].xyz);
    float nz = dot(normal, axisZ);
    float safeNz = (nz >= 0.0 ? 1.0 : -1.0) * max(abs(nz), 0.1);
    float2 gradient = float2(-dot(normal, axisX) / safeNz * lightDepthScale / sx * 2.0,
                              dot(normal, axisY) / safeNz * lightDepthScale / sy * 2.0);
    float sum = 0.0;
    float total = 0.0;
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            float w = float((3 - abs(x)) * (3 - abs(y)));
            int2 samplePx = clamp(int2(uv * dims) + int2(x, y), int2(0, 0), int2(dims) - int2(1, 1));
            float2 sampleUv = (float2(samplePx) + 0.5) / dims;
            float d = shadowMapArray.SampleLevel(shadowSampler, float3(sampleUv, float(c)), 0.0);
            float receiverDepth = p.z + dot(gradient, sampleUv - uv);
            sum += w * ((receiverDepth - bias <= d) ? 1.0 : 0.0);
            total += w;
        }
    }
    return sum / total;
}

float sampleShadowCascade(float3 worldPos, float3 worldNormal, float viewDepth, float NdotL) {
    if (csmEnabled == 0u) { return 1.0; }
    int c = 0;
    if (viewDepth > csmSplits.x) { c = 1; }
    if (viewDepth > csmSplits.y) { c = 2; }
    if (viewDepth > csmSplits.z) { c = 3; }
    float visibility = filterShadow(c, worldPos, worldNormal, NdotL);
    if (c < 3) {
        float nearDepth = (c > 0) ? csmSplits[c - 1] : 0.0;
        float farDepth = csmSplits[c];
        float blend = smoothstep(lerp(nearDepth, farDepth, 0.9), farDepth, viewDepth);
        if (blend > 0.0) {
            return lerp(visibility, filterShadow(c + 1, worldPos, worldNormal, NdotL), blend);
        }
    }
    return visibility;
}

float3 reinhardToneMapping(float3 colorIn) {
    float3 color = max(colorIn * exposure, float3(0.0, 0.0, 0.0));
    return color / (float3(1.0, 1.0, 1.0) + color);
}

float3 gatherGi(float2 uv, float3 normal, float viewDepth) {
    uint giW, giH, dW, dH;
    texGi.GetDimensions(giW, giH);
    texDepth.GetDimensions(dW, dH);
    float2 giSize = float2(giW, giH);
    float2 screen = float2(dW, dH);

    float2 p = uv * giSize - float2(0.5, 0.5);
    int2 base = int2(floor(p));
    float2 f = frac(p);
    float3 light = float3(0.0, 0.0, 0.0);
    float total = 0.0;

    for (int y = 0; y < 2; y++) {
        for (int x = 0; x < 2; x++) {
            int2 tap = clamp(base + int2(x, y), int2(0, 0), int2(giW, giH) - int2(1, 1));
            float2 tapUv = (float2(tap) + 0.5) / giSize;
            float d = texDepth.SampleLevel(texDepthSampler, tapUv, 0.0);
            if (d >= 1.0) { continue; }
            float z = -reconstruct_view_pos(tapUv, d).z;
            float3 n = normalize(texNormal.SampleLevel(texNormalSampler, tapUv, 0.0).xyz * 2.0 - 1.0);
            float4 tapGi = texGi.SampleLevel(texGiSampler, tapUv, 0.0);
            float covW = max(1e-3, tapGi.a);
            float2 bilinear = lerp(float2(1.0, 1.0) - f, f, float2(float(x), float(y)));
            float w = bilinear.x * bilinear.y * covW * pow(max(0.0, dot(n, normal)), 16.0)
                    * exp(-abs(z - viewDepth) / max(0.02, viewDepth * 0.01));
            light += tapGi.rgb * w;
            total += w;
        }
    }
    if (total < 1e-6) {
        return texGi.SampleLevel(texGiSampler, uv, 0.0).rgb;
    }
    return light / total;
}

float3 evalPixelLinear(float2 uv) {
    float depth = texDepth.SampleLevel(texDepthSampler, uv, 0.0);
    float3 viewPos = reconstruct_view_pos(uv, depth);
    float3 worldPos = mul(camWorld, float4(viewPos, 1.0)).xyz;

    if (depth >= 1.0) {
        float3 rayDir = normalize(worldPos - camPos.xyz);
        float2 envUv = envEquirectUV(rayDir);
        float3 sky = texEnv.SampleLevel(texEnvSampler, envUv, 0.0).rgb;
        return reinhardToneMapping(sky);
    }

    float4 normRough = texNormal.SampleLevel(texNormalSampler, uv, 0.0);
    float3 N = normalize(normRough.xyz * 2.0 - 1.0);
    float roughness = clamp(normRough.w, 0.05, 1.0);
    float3 albedo = texAlbedo.SampleLevel(texAlbedoSampler, uv, 0.0).rgb;
    float3 giIrr = gatherGi(uv, N, -viewPos.z);

    float3 L = normalize(lightDir.xyz);
    float3 V = normalize(camPos.xyz - worldPos);
    float3 H = normalize(L + V);

    float NdotL = max(0.0, dot(N, L));
    float NdotH = max(0.0, dot(N, H));
    float shadow = (NdotL > 0.0) ? sampleShadowCascade(worldPos, N, -viewPos.z, NdotL) : 0.0;

    float3 diff = albedo * (1.0 / PI);
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float denom = NdotH * NdotH * (alpha2 - 1.0) + 1.0;
    float D = alpha2 / max(1e-4, PI * denom * denom);
    float3 spec = float3(0.04, 0.04, 0.04) * min(D * 0.25, 2.0);

    float3 directLight = (diff + spec) * lightColor.rgb * NdotL * shadow;
    float3 indirectLight = giIrr * albedo * indirectIntensity;

    float3 combined = directLight + indirectLight;
    if (giMode == 1u) {
        combined = directLight;
    } else if (giMode == 2u) {
        combined = indirectLight;
    }

    return reinhardToneMapping(combined);
}

float3 linearToSrgb(float3 color) {
    float3 low = color * 12.92;
    float3 high = 1.055 * pow(max(color, float3(0.0, 0.0, 0.0)), 1.0 / 2.4) - 0.055;
    return float3(
        color.r <= 0.0031308 ? low.r : high.r,
        color.g <= 0.0031308 ? low.g : high.g,
        color.b <= 0.0031308 ? low.b : high.b
    );
}

float4 main(FragmentInput input) : SV_Target0 {
    uint width, height;
    texDepth.GetDimensions(width, height);
    float2 dims = float2(width, height);
    int2 px = clamp(int2(input.uv * dims), int2(0, 0), int2(dims) - int2(1, 1));
    float3 cM = evalPixelLinear((float2(px) + 0.5) / dims);
    if (encodeSrgb != 0u) cM = linearToSrgb(cM);
    return float4(cM, 1.0);
}
