#include "constants.hlsl"
#include "grid_helpers.hlsl"

static const uint MODE_OFF = 0u;
static const uint MODE_SURFELS = 1u;
static const uint MODE_IRRADIANCE = 2u;
static const uint MODE_HEATMAP = 3u;
static const uint MODE_CASCADES = 4u;
static const uint MODE_CELL_HASH = 5u;
static const uint MODE_GRID = 6u;
static const uint MODE_WORLD_POS = 7u;
static const uint MODE_DEPTH = 8u;
static const uint MODE_NORMALS = 9u;
static const uint MODE_ALBEDO = 10u;
static const uint MODE_COVERAGE = 11u;
static const uint MODE_SLG = 12u;
static const uint MODE_SPAWN_DESPAWN = 13u;
static const uint MODE_RADIAL_OCC = 14u;
static const uint MODE_RADIAL_TILE = 15u;
static const uint MODE_VARIANCE = 16u;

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
Texture2D<float4> texNormal : register(t1, space0);
SamplerState texNormalSampler : register(s1, space0);
Texture2D<float4> texAlbedo : register(t2, space0);
SamplerState texAlbedoSampler : register(s2, space0);

StructuredBuffer<SurfelPacked> surfels : register(t3, space0);
StructuredBuffer<SurfelMoments> moments : register(t4, space0);
StructuredBuffer<int> offsetsAndList : register(t5, space0);
StructuredBuffer<int> tileAlloc : register(t6, space0);
StructuredBuffer<float4> surfelDepth : register(t7, space0);

RWStructuredBuffer<float4> overlay : register(u0, space1);

float4 load_radial_depth(uint index) { return surfelDepth[index]; }
#include "radial_depth.hlsl"

float4 resolveIrradianceDebug(int sid, float3 worldPos, float3 pixNormal) {
    SurfelPacked s = surfels[sid];
    float3 sPos = s.posb.xyz;
    float3 sNor = surfel_normal(s);
    uint momentsIndex = uint(sid) + momentsOffset;

    float birthFrame = s.posb.w;
    float sinceBirth = float(frame) - birthFrame;

    SurfelMoments m = moments[momentsIndex];
    float3 sIrr = m.irradiance.xyz;
    float samples = m.irradiance.w;

    float sRad = surfel_radius_for_pos(sPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;
    float eps = radius_based_epsilon(sRad);
    float3 sPosWithOffset = sPos + sNor * eps;
    float3 dV = worldPos - sPosWithOffset;
    float distLen = length(dV);

    float weightDir = max(0.0, dot(sNor, pixNormal));
    float dotN = abs(dot(dV, sNor));
    float squishFactor = 1.0 + dotN * SURFEL_NORMAL_DIRECTION_SQUISH;
    float mahalanobisDist = distLen * squishFactor;

    float weightGeom = (1.0 - smoothstep(0.0, sRad, mahalanobisDist));
    float wFinal = weightGeom * weightDir;

    float fade = clamp((sinceBirth + 1.0) / FADE_FRAMES, 0.0, 1.0);
    float conf = clamp(samples / TARGET_SAMPLE_COUNT, 0.0, 1.0);
    wFinal *= fade * conf;

    if (wFinal > 0.0) {
        float3 dirWS = dV / max(1e-6, distLen);
        float occ = surfel_radial_occlusion(uint(sid), dirWS, sNor, distLen, occParams);
        wFinal *= occ;
    }

    return float4(sIrr * wFinal, wFinal);
}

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
    float3 encN = texNormal.SampleLevel(texNormalSampler, uvCoord, 0.0).xyz;
    float3 pixelNormal = normalize(encN * 2.0 - 1.0);
    bool validDepth = depth > 1e-6 && depth < 1.0;

    float3 viewPos = reconstruct_view_position(uvCoord, depth, projInv);
    float3 worldPos = mul(camWorld, float4(viewPos, 1.0)).xyz;
    float3 pRel = worldPos - gridOrigin.xyz;

    int3 gridCoord = surfel_pos_to_grid_coord(pRel);
    uint4 c4 = surfel_grid_coord_to_c4(gridCoord);
    uint rawHash = surfel_grid_c4_to_hash(c4);
    int cellIdx = int(rawHash);

    int start = offsetsAndList[cellIdx];
    int end = offsetsAndList[cellIdx + 1];
    int count = max(end - start, 0);
    int capped = min(maxFetch, count);
    uint surfelCap, surfelStride;
    surfels.GetDimensions(surfelCap, surfelStride);
    int capacity = int(surfelCap);

    float4 outC = float4(0.0, 0.0, 0.0, 0.0);

    if (debugMode == MODE_SURFELS) {
        float sumR = 0.0, sumG = 0.0, sumB = 0.0, sumW = 0.0;
        for (int i = 0; i < capped; i = i + 1) {
            int sid = offsetsAndList[OFFSETS_AND_LIST_START + start + i];
            if (sid >= 0 && sid < capacity) {
                SurfelPacked s = surfels[sid];
                float3 sPos = s.posb.xyz;
                float3 nRaw = surfel_normal(s);
                float sRad = surfel_radius_for_pos(sPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;
                float3 pos_offset = worldPos - sPos;
                float directional_weight = max(0.0, dot(nRaw, pixelNormal));
                float dist = length(pos_offset);
                float mahalanobis_dist = dist * (1.0 + abs(dot(pos_offset, nRaw)) * SURFEL_NORMAL_DIRECTION_SQUISH);
                float weight = (1.0 - smoothstep(0.0, sRad, mahalanobis_dist)) * directional_weight;

                float f = float(sid);
                float r = frac(sin(f * 12.9898)) * 0.75 + 0.25;
                float g = frac(r * 1.3) * 0.75 + 0.25;
                float b = frac(r * 1.7) * 0.75 + 0.25;

                sumR += r * weight;
                sumG += g * weight;
                sumB += b * weight;
                sumW += weight;
            }
        }
        float alpha = clamp(sumW, 0.0, 1.0);
        float invW = (sumW > 0.0) ? (1.0 / sumW) : 0.0;
        outC = float4(sumR * invW, sumG * invW, sumB * invW, alpha);
    } else if (debugMode == MODE_IRRADIANCE) {
        float sumW = 0.0;
        float3 sumLight = float3(0.0, 0.0, 0.0);
        for (int i = 0; i < capped; i = i + 1) {
            int sid = offsetsAndList[OFFSETS_AND_LIST_START + start + i];
            if (sid >= 0 && sid < capacity) {
                float4 irr = resolveIrradianceDebug(sid, worldPos, pixelNormal);
                sumW += irr.w;
                sumLight += irr.xyz;
            }
        }
        float alpha = clamp(sumW, 0.0, 1.0);
        float invW = (sumW > 0.0) ? (1.0 / sumW) : 0.0;
        outC = float4(sumLight * invW, alpha);
    } else if (debugMode == MODE_VARIANCE) {
        float sumW = 0.0;
        float sumVar = 0.0;
        for (int i = 0; i < capped; i = i + 1) {
            int sid = offsetsAndList[OFFSETS_AND_LIST_START + start + i];
            if (sid >= 0 && sid < capacity) {
                SurfelPacked s = surfels[sid];
                float3 sPos = s.posb.xyz;
                float3 sNor = surfel_normal(s);
                float sRad = surfel_radius_for_pos(sPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;
                float3 posOffset = worldPos - sPos;
                float dist = length(posOffset);
                float alignPenalty = abs(dot(posOffset, sNor)) * SURFEL_NORMAL_DIRECTION_SQUISH;
                float mahal = dist * (1.0 + alignPenalty);
                float dotN = max(0.0, dot(sNor, pixelNormal));
                float weight = (1.0 - smoothstep(0.0, sRad, mahal)) * dotN;

                uint momentsIndex = uint(sid) + momentsOffset;
                float3 varianceVec = moments[momentsIndex].msmeData1.xyz;
                float variance = dot(varianceVec, float3(0.2126, 0.7152, 0.0722));
                sumVar += variance * weight;
                sumW += weight;
            }
        }
        float invW = (sumW > 0.0) ? (1.0 / sumW) : 0.0;
        float v = clamp(sumVar * invW * varianceScale, 0.0, 1.0);
        float r = clamp(1.5 - abs(v * 4.0 - 3.0), 0.0, 1.0);
        float g = clamp(1.5 - abs(v * 4.0 - 2.0), 0.0, 1.0);
        float b = clamp(1.5 - abs(v * 4.0 - 1.0), 0.0, 1.0);
        outC = float4(r, g, b, clamp(sumW, 0.0, 1.0));
    } else if (debugMode == MODE_HEATMAP) {
        float heat = float(count) / 64.0;
        outC = (count > 0) ? float4(heat, 1.0 - heat, 0.0, 1.0) : float4(0.0, 0.0, 1.0, 1.0);
    } else if (debugMode == MODE_CASCADES) {
        float cascade = float(c4.w) + 1.0;
        outC = float4(frac(cascade * 0.456), frac(cascade * 0.789), frac(cascade * 0.123), 1.0);
    } else if (debugMode == MODE_CELL_HASH) {
        float cf = float(cellIdx);
        outC = float4(frac(cf * 0.123), frac(cf * 0.456), frac(cf * 0.789), 1.0);
    } else if (debugMode == MODE_GRID) {
        outC = float4(frac(float(gridCoord.x) * 0.1), frac(float(gridCoord.y) * 0.1), frac(float(gridCoord.z) * 0.1), 1.0);
    } else if (debugMode == MODE_WORLD_POS) {
        outC = float4(worldPos, 1.0);
    } else if (debugMode == MODE_DEPTH) {
        float d = clamp(depth, 0.0, 1.0);
        outC = float4(d, d, d, 1.0);
    } else if (debugMode == MODE_NORMALS) {
        outC = float4(pixelNormal * 0.5 + 0.5, 1.0);
    } else if (debugMode == MODE_SPAWN_DESPAWN) {
        uint gx = uint(x) / 8u;
        uint gy = uint(y) / 8u;
        uint tIdx = gy * gridStride + gx;
        int flag = tileAlloc[tIdx * 2u];
        float bestParentSelected = (tileAlloc[tIdx * 2u + 1u] > 0) ? 1.0 : 0.0;
        outC = float4(float(flag), -float(flag), bestParentSelected, 1.0);
    } else if (debugMode == MODE_ALBEDO) {
        float3 albedo = texAlbedo.SampleLevel(texAlbedoSampler, uvCoord, 0.0).xyz;
        outC = float4(albedo, 1.0);
    } else if (debugMode == MODE_COVERAGE) {
        int aliveCount = 0;
        for (int i = 0; i < capped; i = i + 1) {
            int sid = offsetsAndList[OFFSETS_AND_LIST_START + start + i];
            if (sid >= 0 && sid < capacity) {
                if (surfels[sid].age < SURFEL_LIFE_RECYCLE) {
                    aliveCount += 1;
                }
            }
        }
        int deadCount = max(0, count - aliveCount);
        float aliveN = float(aliveCount) / 64.0;
        float deadN = float(deadCount) / 64.0;
        outC = (count > 0) ? float4(deadN, aliveN, 0.0, 1.0) : float4(0.0, 0.0, 1.0, 1.0);
    } else if (debugMode == MODE_SLG) {
        int tileX = x / 8;
        int tileY = y / 8;
        int localX = x % 8;
        int localY = y % 8;
        int centerX = min(W - 1, tileX * 8 + 4);
        int centerY = min(H - 1, tileY * 8 + 4);
        float2 centerUv = float2((float(centerX) + 0.5) / float(W), (float(centerY) + 0.5) / float(H));
        float depthC = texDepth.SampleLevel(texDepthSampler, centerUv, 0.0);

        if (depthC > 1e-6 && depthC < 1.0) {
            float3 viewPosC = reconstruct_view_position(centerUv, depthC, projInv);
            float3 worldPosC = mul(camWorld, float4(viewPosC, 1.0)).xyz;
            float3 pRelC = worldPosC - gridOrigin.xyz;
            int3 gridCoordC = surfel_pos_to_grid_coord(pRelC);
            uint4 c4C = surfel_grid_coord_to_c4(gridCoordC);
            int cellIdxC = int(surfel_grid_c4_to_hash(c4C));

            int startC = offsetsAndList[cellIdxC];
            int endC = offsetsAndList[cellIdxC + 1];
            int countC = min(max(endC - startC, 0), 64);

            int bestSid = -1;
            float maxWeight = -1.0;
            for (int i = 0; i < countC; i = i + 1) {
                int sid = offsetsAndList[OFFSETS_AND_LIST_START + startC + i];
                if (sid >= 0 && sid < capacity) {
                    SurfelPacked s = surfels[sid];
                    float3 sPos = s.posb.xyz;
                    float3 sNor = surfel_normal(s);
                    float dist = length(worldPosC - sPos);
                    float dotN = max(0.0, dot(sNor, pixelNormal));
                    float sRad = surfel_radius_for_pos(sPos, camPos.xyz);
                    float weight = dotN * max(0.0, 1.0 - dist / sRad);
                    if (weight > maxWeight) {
                        maxWeight = weight;
                        bestSid = sid;
                    }
                }
            }

            if (bestSid >= 0) {
                SurfelPacked s = surfels[bestSid];
                uint momentsIndex = uint(bestSid) + momentsOffset;
                SurfelMoments m = moments[momentsIndex];
                outC = m.guiding;

                float age = float(frame) - s.posb.w;
                if (localX == 0 || localY == 0) {
                    outC = (age > 10.0) ? float4(0.0, 1.0, 0.0, 0.2) : float4(1.0, 0.0, 0.0, 0.2);
                }
            } else {
                outC = float4(0.1, 0.0, 0.0, 0.5);
            }
        }
    } else if (debugMode == MODE_RADIAL_OCC) {
        int bestSid = -1;
        float bestW = 0.0;
        for (int i = 0; i < capped; i = i + 1) {
            int sid = offsetsAndList[OFFSETS_AND_LIST_START + start + i];
            if (sid >= 0 && sid < capacity) {
                SurfelPacked s = surfels[sid];
                float3 sPos = s.posb.xyz;
                float3 sNor = surfel_normal(s);
                float sRad = surfel_radius_for_pos(sPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;
                float3 dV = worldPos - sPos;
                float distLen = length(dV);
                float wDir = max(0.0, dot(sNor, pixelNormal));
                float dotN = abs(dot(dV, sNor));
                float mDist = distLen * (1.0 + dotN * SURFEL_NORMAL_DIRECTION_SQUISH);
                float w = (1.0 - smoothstep(0.0, sRad, mDist)) * wDir;
                if (w > bestW) {
                    bestW = w;
                    bestSid = sid;
                }
            }
        }

        if (bestSid >= 0 && bestW > 1e-6) {
            SurfelPacked s = surfels[bestSid];
            float3 sPos = s.posb.xyz;
            float3 sNor = surfel_normal(s);
            float3 dV = worldPos - sPos;
            float distLen = length(dV);
            float3 dirWS = dV / max(1e-6, distLen);

            float3 n = normalize(sNor);
            float3 up = (abs(n.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
            float3 t = normalize(cross(up, n));
            float3 b = cross(n, t);
            float3 hemi = float3(dot(dirWS, t), dot(dirWS, b), max(0.0, dot(dirWS, n)));
            float2 uv = hemiOctSquareEncode(normalize(hemi));
            float4 m = point_sample_radial_depth(uint(bestSid), uv);
            float occ = surfel_radial_occlusion(uint(bestSid), dirWS, sNor, distLen, occParams);
            float blocked = clamp(1.0 - occ, 0.0, 1.0);
            float relDist = distLen / max(0.001, m.x) - blocked;
            outC = float4(blocked, relDist, relDist, relDist);
        }
    } else if (debugMode == MODE_RADIAL_TILE) {
        int tileX = x / 8;
        int tileY = y / 8;
        int localX = x % 8;
        int localY = y % 8;
        int centerX = min(W - 1, tileX * 8 + 4);
        int centerY = min(H - 1, tileY * 8 + 4);
        float2 centerUv = float2((float(centerX) + 0.5) / float(W), (float(centerY) + 0.5) / float(H));
        float depthC = texDepth.SampleLevel(texDepthSampler, centerUv, 0.0);

        if (depthC > 1e-6 && depthC < 1.0) {
            float3 encNC = texNormal.SampleLevel(texNormalSampler, centerUv, 0.0).xyz;
            float3 nC = normalize(encNC * 2.0 - 1.0);
            float3 viewPosC = reconstruct_view_position(centerUv, depthC, projInv);
            float3 worldPosC = mul(camWorld, float4(viewPosC, 1.0)).xyz;
            float3 pRelC = worldPosC - gridOrigin.xyz;
            int3 gridCoordC = surfel_pos_to_grid_coord(pRelC);
            uint4 c4C = surfel_grid_coord_to_c4(gridCoordC);
            int cellIdxC = int(surfel_grid_c4_to_hash(c4C));

            int startC = offsetsAndList[cellIdxC];
            int endC = offsetsAndList[cellIdxC + 1];
            int countC = min(max(endC - startC, 0), 64);

            int bestSid = -1;
            float bestW = -1.0;
            for (int i = 0; i < countC; i = i + 1) {
                int sid = offsetsAndList[OFFSETS_AND_LIST_START + startC + i];
                if (sid >= 0 && sid < capacity) {
                    SurfelPacked s = surfels[sid];
                    float3 sPos = s.posb.xyz;
                    float3 sNor = surfel_normal(s);
                    float dist = length(worldPosC - sPos);
                    float sRad = surfel_radius_for_pos(sPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;
                    float w = max(0.0, dot(sNor, nC)) * max(0.0, 1.0 - dist / sRad);
                    if (w > bestW) {
                        bestW = w;
                        bestSid = sid;
                    }
                }
            }

            if (bestSid >= 0) {
                int tx = localX / 2;
                int ty = localY / 2;
                float2 uvRD = float2(
                    (float(tx) + 0.5) / float(SURFEL_DEPTH_TEXELS),
                    (float(ty) + 0.5) / float(SURFEL_DEPTH_TEXELS)
                );
                float4 m = point_sample_radial_depth(uint(bestSid), uvRD);
                float3 sPos = surfels[bestSid].posb.xyz;
                float sRad = surfel_radius_for_pos(sPos, camPos.xyz) * SURFEL_RADIUS_OVERSCALE;
                float maxDepth = sRad * 2.0;
                float meanN = clamp(m.x / max(1e-6, maxDepth), 0.0, 1.0);
                outC = float4(meanN, meanN, m.w / 255.0, 0.75);
            }
        }
    }

    bool doWrite = validDepth || (debugMode == MODE_SLG);
    int flatPix = y * W + x;
    overlay[flatPix] = doWrite ? outC : float4(0.0, 0.0, 0.0, 0.0);
}
