#include "constants.hlsl"
#include "grid_helpers.hlsl"

cbuffer IntegrateUniforms : register(b0, space2) {
    float4 lightDir;
    float4 lightColor;
    float4 camPos;
    float4 gridOrigin;
    float4 occParams;
    uint frame;
    uint readOffset;
    uint writeOffset;
    uint baseSampleCount;
    float albedoBoost;
    float giFromDirect;
    float giFromIndirect;
    float envIntensity;
    float envLod;
    float _pad0;
    float _pad1;
    float _pad2;
};

Texture2DArray<float4> diffuseTex : register(t0, space0);
SamplerState diffuseTexSampler : register(s0, space0);
Texture2D<float4> envTexture : register(t1, space0);
SamplerState envSampler : register(s1, space0);
Texture2D<float4> blueNoiseTex : register(t2, space0);
SamplerState blueNoiseSampler : register(s2, space0);

StructuredBuffer<BVHNode> bvh : register(t3, space0);
StructuredBuffer<float4> bvh_position : register(t4, space0);
StructuredBuffer<uint4> bvh_index : register(t5, space0);
StructuredBuffer<float4> bvh_attribute : register(t6, space0);
StructuredBuffer<SurfelPacked> surfels : register(t7, space0);
StructuredBuffer<int> offsetsAndList : register(t8, space0);

#include "bvh_traverse.hlsl"

RWStructuredBuffer<SurfelMoments> moments : register(u0, space1);
RWStructuredBuffer<int> touched : register(u1, space1);
RWStructuredBuffer<float> guidingBuffer : register(u2, space1);
RWStructuredBuffer<float4> surfelDepth : register(u3, space1);

float4 load_radial_depth(uint index) { return surfelDepth[index]; }
#include "radial_depth.hlsl"

struct TangentBasis {
    float3 t;
    float3 b;
    float3 n;
};

TangentBasis getTangentBasis(float3 normal) {
    float3 nNormal = normalize(normal);
    float3 up = (abs(nNormal.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(up, nNormal));
    float3 b = cross(nNormal, t);
    TangentBasis res;
    res.t = t;
    res.b = b;
    res.n = nNormal;
    return res;
}

float3 basis_mul(TangentBasis basis, float3 d) {
    return basis.t * d.x + basis.b * d.y + basis.n * d.z;
}

void update_surfel_depth2(
    uint surfelIndex,
    float2 uvIn,
    float dist,
    float maxDepth,
    float3 dirLocal
) {
    float2 uv = clamp(uvIn, float2(0.0, 0.0), float2(0.999, 0.999));
    uint tu = uint(SURFEL_DEPTH_TEXELS);
    uint base = surfel_depth_base_index(surfelIndex);

    float2 p = uv * float(SURFEL_DEPTH_TEXELS) - float2(0.5, 0.5);
    int2 pxOffsetI = int2(floor(p + float2(0.5, 0.5)));
    int maxI = int(SURFEL_DEPTH_TEXELS - 1u);
    pxOffsetI = clamp(pxOffsetI, int2(0, 0), int2(maxI, maxI));
    uint2 pxOffset = uint2(uint(pxOffsetI.x), uint(pxOffsetI.y));

    uint idx = base + pxOffset.y * tu + pxOffset.x;
    float4 prev = surfelDepth[idx];
    float4 next;

    float d = max(dist, 1e-4);
    float d2 = d * d;
    float d3 = d2 * d;
    float d4 = d2 * d2;
    float4 sampleVal = float4(d, d2, d3, d4);

    if (prev.w == 0.0) {
        float m0 = max(maxDepth, d);
        float m2 = m0 * m0;
        float4 prior = float4(m0, m2, m2 * m0, m2 * m2);
        float alpha0 = (dist >= maxDepth * 0.99) ? 1.0 : 0.05;
        next = prior + alpha0 * (sampleVal - prior);
        next.y = max(next.y, next.x * next.x);
        next.w = max(next.w, next.y * next.y);
    } else {
        float kHit = 0.05;
        float kMiss = 0.01;
        float alpha = (dist > prev.x) ? kMiss : kHit;
        next = prev + alpha * (sampleVal - prev);

        next.y = max(next.y, next.x * next.x);
        next.w = max(next.w, next.y * next.y);
    }

    surfelDepth[idx] = next;
}

float2 envEquirectUV(float3 dirW) {
    float3 d = normalize(dirW);
    float uCoord = atan2(d.z, d.x) * (0.5 / PI) + 0.5;
    float vCoord = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return float2(uCoord, vCoord);
}

float3 sampleEnvEquirect(float3 dirW, float lod) {
    float2 uv = envEquirectUV(dirW);
    float3 hdr = envTexture.SampleLevel(envSampler, uv, lod).rgb;
    float lum = dot(hdr, float3(0.2126, 0.7152, 0.0722));
    float knee = 5.0;
    float maxVal = 15.0;
    if (lum <= knee) { return hdr; }
    float compressed = knee + (maxVal - knee) * (1.0 - exp(-(lum - knee) / (maxVal - knee)));
    return hdr * (compressed / lum);
}

float calculate_luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 sampleDiffuseArray(float2 uvIn, int layerIn) {
    uint w, h, layers;
    diffuseTex.GetDimensions(w, h, layers);
    int layer = clamp(layerIn, 0, max(0, int(layers) - 1));
    return diffuseTex.SampleLevel(diffuseTexSampler, float3(uvIn, float(layer)), 0.0).rgb;
}

float4 blueNoise4(uint surfelIndex, uint sampleIndex, uint purpose) {
    uint combined = sampleIndex + purpose * 0x10000u;
    uint seq = (combined * 4099u + surfelIndex * 7919u) & BLUE_NOISE_MASK;
    uint x = seq & (BLUE_NOISE_SIZE - 1u);
    uint y = seq >> 10u;
    uint w, h;
    blueNoiseTex.GetDimensions(w, h);
    float2 uv = (float2(x % w, y % h) + 0.5) / float2(w, h);
    return blueNoiseTex.SampleLevel(blueNoiseSampler, uv, 0.0);
}

float3 sampleCosineHemisphereLocal(float2 uRand) {
    float r = sqrt(uRand.x);
    float theta = 2.0 * PI * uRand.y;
    float x = r * cos(theta);
    float y = r * sin(theta);
    float z = sqrt(max(0.0, 1.0 - uRand.x));
    return float3(x, y, z);
}

float slgSafeU01(float x) {
    return clamp(x, 1e-6, 1.0 - 1e-6);
}

float pdfSLG(uint surfelIndex, float2 uv, float slgMass) {
    if (slgMass <= 1e-6) { return 0.0; }
    uint cx = min(uint(floor(uv.x * float(SLG_DIM))), SLG_DIM - 1u);
    uint cy = min(uint(floor(uv.y * float(SLG_DIM))), SLG_DIM - 1u);
    uint idx = cy * SLG_DIM + cx;
    uint baseIdx = surfelIndex * SLG_TOTAL_FLOATS;
    float w = max(0.0, guidingBuffer[baseIdx + idx]);
    float J = hemiOctJacobian(uv);
    return (w / slgMass) * float(SLG_LOBE_COUNT) / J;
}

float3 slgGetLobeAxisLocal(uint idx) {
    float x = float(idx % SLG_DIM);
    float y = float(idx / SLG_DIM);
    float2 uv = float2((x + 0.5) / float(SLG_DIM), (y + 0.5) / float(SLG_DIM));
    return hemiOctSquareDecode(uv);
}

struct MSMEData {
    float3 mean;
    float3 shortMean;
    float vbbr;
    float3 variance;
    float inconsistency;
};

MSMEData runMSME(float3 y, MSMEData dataIn, float shortWindowBlend) {
    MSMEData data = dataIn;
    float3 dev = sqrt(max(float3(1e-5, 1e-5, 1e-5), data.variance));
    float3 highThreshold = float3(0.1, 0.1, 0.1) + data.shortMean + dev * 8.0;
    float3 yClamped = min(y, highThreshold);

    float3 delta = yClamped - data.shortMean;
    data.shortMean = lerp(data.shortMean, yClamped, shortWindowBlend);
    float3 delta2 = yClamped - data.shortMean;

    float varianceBlend = shortWindowBlend * 0.5;
    data.variance = lerp(data.variance, delta * delta2, varianceBlend);
    data.variance = max(data.variance, float3(0.0, 0.0, 0.0));

    float3 devNew = sqrt(max(float3(1e-5, 1e-5, 1e-5), data.variance));
    float3 shortDiff = data.mean - data.shortMean;
    float relativeDiff = dot(float3(0.299, 0.587, 0.114), abs(shortDiff) / max(float3(1e-5, 1e-5, 1e-5), devNew));
    data.inconsistency = lerp(data.inconsistency, relativeDiff, 0.08);

    float3 term = (0.5 * data.shortMean) / max(float3(1e-5, 1e-5, 1e-5), devNew);
    float varianceBasedBlendReduction = clamp(dot(float3(0.299, 0.587, 0.114), term), 1.0 / 32.0, 1.0);

    float catchUpFactor = smoothstep(0.0, 1.0, relativeDiff * max(0.02, data.inconsistency - 0.2));
    float catchUpBlend = clamp(catchUpFactor, 1.0 / 256.0, 1.0);

    catchUpBlend *= data.vbbr;
    data.vbbr = lerp(data.vbbr, varianceBasedBlendReduction, 0.1);
    data.mean = lerp(data.mean, yClamped, clamp(catchUpBlend, 0.0, 1.0));
    return data;
}

int slgSampleLobeIndex(uint surfelIndex, float uVal, float totalIn) {
    if (totalIn <= 1e-6) { return -1; }
    uint baseIdx = surfelIndex * SLG_TOTAL_FLOATS;
    uint rowSumOffset = baseIdx + SLG_LOBE_COUNT;

    float targ = clamp(uVal * totalIn, 0.0, totalIn);
    uint row = 0u;
    for (uint r = 0u; r < SLG_DIM; r = r + 1u) {
        float w = max(0.0, guidingBuffer[rowSumOffset + r]);
        if (targ <= w || r == SLG_DIM - 1u) { row = r; break; }
        targ -= w;
    }

    uint rowStart = baseIdx + row * SLG_DIM;
    uint col = 0u;
    for (uint c = 0u; c < SLG_DIM; c = c + 1u) {
        float w = max(0.0, guidingBuffer[rowStart + c]);
        if (targ <= w || c == SLG_DIM - 1u) { col = c; break; }
        targ -= w;
    }

    return int(row * SLG_DIM + col);
}

float slgUpdateFromSample(uint surfelIndex, float2 uv, float lum) {
    float2 gridPos = uv * float(SLG_DIM) - 0.5;
    float2 basePos = floor(gridPos);
    float2 f = frac(gridPos);

    uint baseIdx = surfelIndex * SLG_TOTAL_FLOATS;
    uint rowSumOffset = baseIdx + SLG_LOBE_COUNT;
    float eta = LEARNING_RATE;
    float massDiff = 0.0;

    for (int dy = 0; dy <= 1; dy = dy + 1) {
        for (int dx = 0; dx <= 1; dx = dx + 1) {
            int cx = int(basePos.x) + dx;
            int cy = int(basePos.y) + dy;
            if (cx >= 0 && cx < int(SLG_DIM) && cy >= 0 && cy < int(SLG_DIM)) {
                float wx = (dx == 1) ? f.x : (1.0 - f.x);
                float wy = (dy == 1) ? f.y : (1.0 - f.y);
                float w = wx * wy;
                float targ = lum * w;

                uint idx = uint(cy) * SLG_DIM + uint(cx);
                float oldVal = guidingBuffer[baseIdx + idx];
                float newVal = lerp(oldVal, targ, eta);
                guidingBuffer[baseIdx + idx] = newVal;

                float diff = newVal - oldVal;
                guidingBuffer[rowSumOffset + uint(cy)] += diff;
                massDiff += diff;
            }
        }
    }
    return massDiff;
}

SLGSample sampleGuidedDirection(uint surfelIndex, float slgMass, float pGuide, float4 uRand) {
    float ux = slgSafeU01(uRand.x);
    float uy = slgSafeU01(uRand.y);
    float uz = slgSafeU01(uRand.z);
    float uw = slgSafeU01(uRand.w);

    SLGSample outS;
    if (slgMass > 1e-6 && uw < pGuide) {
        int chosen = slgSampleLobeIndex(surfelIndex, uz, slgMass);
        if (chosen >= 0) {
            uint col = uint(chosen) % SLG_DIM;
            uint row = uint(chosen) / SLG_DIM;
            float2 cellUV = float2(
                (float(col) + ux) / float(SLG_DIM),
                (float(row) + uy) / float(SLG_DIM)
            );
            outS.uv = cellUV;
            outS.dirLocal = hemiOctSquareDecode(cellUV);
            return outS;
        }
    }

    float3 dirLocal = sampleCosineHemisphereLocal(float2(ux, uy));
    outS.dirLocal = dirLocal;
    outS.uv = hemiOctSquareEncode(dirLocal);
    return outS;
}

float slgGetTotalMass(uint surfelIndex) {
    uint baseIdx = surfelIndex * SLG_TOTAL_FLOATS;
    uint rowSumOffset = baseIdx + SLG_LOBE_COUNT;
    float total = 0.0;
    for (uint r = 0u; r < SLG_DIM; r = r + 1u) {
        total += max(0.0, guidingBuffer[rowSumOffset + r]);
    }
    return total;
}

float3 lookupSurfelGI(
    float3 pt_ws,
    float3 normal_ws,
    float3 cam_pos,
    float3 grid_origin,
    uint readOff,
    float4 occP
) {
    float3 pRel = pt_ws - grid_origin;
    int3 gridCoord = surfel_pos_to_grid_coord(pRel);
    uint4 c4 = surfel_grid_coord_to_c4(gridCoord);
    uint hash = surfel_grid_c4_to_hash(c4);
    int cellIdx = int(hash % TOTAL_CELLS);

    uint listLen, listStride;
    offsetsAndList.GetDimensions(listLen, listStride);
    uint surfelCap, surfelStride;
    surfels.GetDimensions(surfelCap, surfelStride);

    int start = offsetsAndList[cellIdx];
    int end = offsetsAndList[cellIdx + 1];
    int listEnd = min(end, int(listLen) - OFFSETS_AND_LIST_START);
    int count = max(listEnd - start, 0);
    if (count <= 0) {
        return float3(0.0, 0.0, 0.0);
    }

    float3 totalColor = float3(0.0, 0.0, 0.0);
    float totalWeight = 0.0;
    float bestContrib = 0.0;
    int bestSid = -1;

    for (int i = 0; i < count; i = i + 1) {
        int sid = offsetsAndList[OFFSETS_AND_LIST_START + start + i];
        if (sid < 0 || uint(sid) >= surfelCap) {
            continue;
        }

        SurfelPacked surfel = surfels[uint(sid)];
        if (surfel.age >= SURFEL_TTL) { continue; }
        float3 sPos = surfel.posb.xyz;
        float3 sNor = normalize(surfel_normal(surfel));

        float directional = dot(sNor, normal_ws);
        if (directional <= 0.0) {
            continue;
        }

        float sRad = surfel_radius_for_pos(sPos, cam_pos) * SURFEL_RADIUS_OVERSCALE;
        float eps = radius_based_epsilon(sRad);
        float3 sPosOff = sPos + sNor * eps;

        float3 dV = pt_ws - sPosOff;
        float distSq = dot(dV, dV);
        if (distSq >= sRad * sRad) {
            continue;
        }
        float dist = sqrt(distSq);
        float3 dirWS = dV / max(1e-6, dist);

        float align = abs(dot(dV, sNor));
        float mahal = dist * (1.0 + align * SURFEL_NORMAL_DIRECTION_SQUISH);
        float weight = (1.0 - smoothstep(0.0, sRad, mahal)) * directional;

        if (weight <= 0.0) {
            continue;
        }

        if (weight > 0.02) {
            float vis = surfel_radial_occlusion_rw(uint(sid), dirWS, sNor, dist, occP);
            weight *= vis;
            if (weight <= 0.0) { continue; }
        }

        uint readSid = uint(sid) + readOff;
        float4 mRead = moments[readSid].irradiance;
        if (mRead.w <= 0.0) {
            continue;
        }
        float3 sIrr = mRead.xyz;
        weight *= clamp(mRead.w / TARGET_SAMPLE_COUNT, 0.05, 1.0);
        float3 contrib = sIrr * weight;
        float lenContrib = length(contrib);
        if (lenContrib > bestContrib) {
            bestContrib = lenContrib;
            bestSid = sid;
        }

        totalWeight += weight;
        totalColor += contrib;
    }

    if (bestSid >= 0 && bestContrib > 0.01) {
        float impMax = float(SURFEL_IMPORTANCE_INDIRECT_MAX);
        int importance = clamp(int(bestContrib * impMax), 0, 50);
        InterlockedMax(touched[bestSid], importance);
    }

    if (totalWeight < 1e-5) { return float3(0.0, 0.0, 0.0); }
    return totalColor / totalWeight;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint index = id.x;
    uint surfelCap, surfelStride;
    surfels.GetDimensions(surfelCap, surfelStride);
    if (index >= surfelCap) {
        return;
    }

    SurfelPacked s = surfels[index];
    if (s.age >= SURFEL_TTL) {
        return;
    }

    TangentBasis basis = getTangentBasis(surfel_normal(s));
    float3 nW = basis.n;

    uint readIdx = index + readOffset;
    SurfelMoments mPrev = moments[readIdx];

    MSMEData msmeState;
    msmeState.mean = mPrev.irradiance.xyz;
    msmeState.shortMean = mPrev.msmeData0.xyz;
    msmeState.vbbr = clamp(mPrev.msmeData0.w, 1.0 / 32.0, 1.0);
    msmeState.variance = max(mPrev.msmeData1.xyz, float3(0.0, 0.0, 0.0));
    msmeState.inconsistency = clamp(mPrev.msmeData1.w, 0.0, 10.0);

    float prevCount = mPrev.irradiance.w;
    uint birthFrame = uint(s.posb.w);
    uint sinceBirth = frame - birthFrame;

    if (_pad0 > 0.0 && sinceBirth > 32u && msmeState.inconsistency < 0.3 && ((index + frame) & 3u) != 0u) {
        moments[index + writeOffset] = mPrev;
        return;
    }
    float slgMass = slgGetTotalMass(index);
    bool hasGrid = slgMass > 1e-5;
    float pGuide = hasGrid ? 0.9 : 0.0;
    float guideRamp = clamp(float(sinceBirth) / 16.0, 0.0, 1.0);
    pGuide = min(pGuide * guideRamp, 0.9);

    float3 diffuseGI = float3(0.0, 0.0, 0.0);
    float validSamples = 0.0;

    uint baseCount = max(1u, baseSampleCount);
    uint boostCount = (msmeState.inconsistency > 0.3) ? 12u : 0u;
    uint sampleCount = baseCount + boostCount;
    if (sinceBirth <= 4u) {
        sampleCount = max(sampleCount, (sinceBirth <= 2u) ? 32u : 16u);
    }

    float3 hitPos0 = s.posb.xyz;
    float debugFlag = 0.0;

    uint DEPTH_PROBE_STRIDE = 4u;
    bool doProbe = (((index ^ frame) & (DEPTH_PROBE_STRIDE - 1u)) == 0u);

    Ray ray;
    float sRad = surfel_radius_for_pos(s.posb.xyz, camPos.xyz);
    float eps = radius_based_epsilon(sRad);
    ray.origin = s.posb.xyz + nW * eps;

    if (doProbe) {
        uint binCount = SURFEL_DEPTH_TEXELS * SURFEL_DEPTH_TEXELS;
        uint bin = (frame + index * 13u) % binCount;
        uint bx = bin % SURFEL_DEPTH_TEXELS;
        uint by = bin / SURFEL_DEPTH_TEXELS;

        float4 n4 = blueNoise4(index, frame, 0u);
        float2 uvDepth = float2(float(bx) + n4.x, float(by) + n4.y) / float(SURFEL_DEPTH_TEXELS);
        float3 dirLocalDepth = hemiOctSquareDecode(uvDepth);
        ray.direction = basis_mul(basis, dirLocalDepth);

        IntersectionResult hitD = bvhTrace(ray, sRad * 2.0, false);
        float maxDepth = sRad * 2.0;
        float dHit = clamp(hitD.dist, 0.0, maxDepth);
        float dLearn = hitD.didHit ? dHit : maxDepth;
        update_surfel_depth2(index, uvDepth, dLearn, maxDepth, dirLocalDepth);
    }

    for (uint i = 0u; i < sampleCount; i = i + 1u) {
        float4 u4 = blueNoise4(index, frame * BLUE_NOISE_STRIDE + i, 1u);
        SLGSample slgS = sampleGuidedDirection(index, slgMass, pGuide, u4);
        float3 dirLocal = slgS.dirLocal;
        float2 uv = slgS.uv;

        float cosTerm = max(0.0, dirLocal.z);
        float pdfCos = cosTerm / PI;

        float pdfGuide = 0.0;
        if (pGuide > 0.0) {
            pdfGuide = pdfSLG(index, uv, slgMass);
        }

        float mixPdf = (1.0 - pGuide) * pdfCos + pGuide * pdfGuide;
        if (mixPdf > 1e-6 && cosTerm > 0.0) {
            debugFlag = 1.0;
            float3 rayDir = basis_mul(basis, dirLocal);
            ray.direction = rayDir;
            IntersectionResult hit = bvhIntersectFirstHit(ray);
            float3 bounceLi = float3(0.0, 0.0, 0.0);

            float maxDepth = sRad * 2.0;
            float dHit = clamp(hit.dist, 0.0, maxDepth);
            float dLearn = hit.didHit ? dHit : maxDepth;
            update_surfel_depth2(index, uv, dLearn, maxDepth, dirLocal);

            if (hit.didHit) {
                float3 hitPoint = ray.origin + ray.direction * hit.dist;
                float3 hitNormal = normalize(hit.normal);
                if (i == 0u) { hitPos0 = hitPoint; }

                float3 uvMat = getVertexAttribute(hit.barycoord, hit.indices.xyz);
                int matId = int(round(uvMat.z));
                float2 hitUv = uvMat.xy;
                float3 hitAlbedo = sampleDiffuseArray(hitUv, matId);
                float y = max(1e-4, dot(hitAlbedo, float3(0.2126, 0.7152, 0.0722)));
                float y2 = 1.0 - pow(max(0.0, 1.0 - y), max(0.0, albedoBoost));
                float scale = y2 / y;
                hitAlbedo = clamp(hitAlbedo * scale, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

                Ray shadowRay2;
                shadowRay2.origin = hitPoint + hitNormal * eps;
                shadowRay2.direction = lightDir.xyz;
                float NdotL2 = max(0.0, dot(hitNormal, lightDir.xyz));
                if (NdotL2 > 0.0 && giFromDirect > 0.0 && !bvhOccluded(shadowRay2)) {
                    bounceLi += lightColor.xyz * hitAlbedo * NdotL2 * (1.0 / PI) * giFromDirect;
                }
                float3 gi = lookupSurfelGI(hitPoint, hitNormal, camPos.xyz, gridOrigin.xyz, readOffset, occParams);
                bounceLi += gi * hitAlbedo * giFromIndirect;
            } else {
                bounceLi = sampleEnvEquirect(rayDir, envLod) * envIntensity;
            }

            diffuseGI += bounceLi * (cosTerm / PI) / mixPdf;
            float lum = calculate_luma(bounceLi) * cosTerm;
            float slgMassDiff = slgUpdateFromSample(index, uv, lum);
            slgMass += slgMassDiff;
            validSamples += 1.0;
        }
    }

    slgMass = max(0.0, slgMass);
    float3 newAvg = diffuseGI / max(1.0, validSamples);

    if (validSamples > 0.0) {
        float tau = 12.5;
        float shortWindowBlend = clamp(1.0 - exp(-validSamples / tau), 0.01, 0.10);

        if (prevCount < 32.0) {
            float blend = 1.0 / (1.0 + prevCount);
            msmeState.mean = lerp(msmeState.mean, newAvg, blend);
            msmeState.shortMean = lerp(msmeState.shortMean, newAvg, blend);
            msmeState.variance = lerp(msmeState.variance, float3(1.0, 1.0, 1.0), blend);
            msmeState.vbbr = max(msmeState.vbbr, 1.0);
            msmeState.inconsistency = max(msmeState.inconsistency, 1.0);
        } else {
            msmeState = runMSME(newAvg, msmeState, shortWindowBlend);
        }
    }

    float totalCount = prevCount;
    if (validSamples > 0.0 && (dot(msmeState.mean, float3(1.0, 1.0, 1.0)) > 1e-5 || sinceBirth > 2u)) {
        totalCount = min(prevCount + 1.0, MAX_TEMPORAL_M);
    }

    float3 meanLocalN = float3(0.0, 0.0, 1.0);
    if (slgMass > 1e-5) {
        uint baseIdx = index * SLG_TOTAL_FLOATS;
        float3 meanLocal = float3(0.0, 0.0, 0.0);
        for (uint li = 0u; li < SLG_LOBE_COUNT; li = li + 1u) {
            float w = guidingBuffer[baseIdx + li];
            if (w <= 0.0) { continue; }
            float3 axisL = slgGetLobeAxisLocal(li);
            meanLocal += axisL * w;
        }
        float meanLen = length(meanLocal);
        if (meanLen > 1e-6) {
            meanLocalN = meanLocal / meanLen;
        }
    }
    float3 meanWorld = normalize(basis_mul(basis, meanLocalN));

    uint outIdx = index + writeOffset;
    moments[outIdx].irradiance = float4(msmeState.mean, totalCount);
    moments[outIdx].msmeData0 = float4(msmeState.shortMean, msmeState.vbbr);
    moments[outIdx].msmeData1 = float4(msmeState.variance, msmeState.inconsistency);
    moments[outIdx].hit = float4(hitPos0, debugFlag);
    moments[outIdx].guiding = float4(meanWorld, slgMass);
}
