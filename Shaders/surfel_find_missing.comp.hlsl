#include "constants.hlsl"
#include "hash_utils.hlsl"
#include "vertex_packed.hlsl"
#include "grid_helpers.hlsl"

cbuffer FindMissingUniforms : register(b0, space2) {
    column_major float4x4 projInv;
    column_major float4x4 camWorld;
    float4 camPos;
    float4 prevCamPos;
    float4 prevGridOrigin;
    float2 screenSize;
    uint gridStride;
    uint frame;
    uint readOffset;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

Texture2D<float> texDepth : register(t0, space0);
SamplerState texDepthSampler : register(s0, space0);
Texture2D<float4> texNormal : register(t1, space0);
SamplerState texNormalSampler : register(s1, space0);

StructuredBuffer<SurfelPacked> surfels : register(t2, space0);
StructuredBuffer<int> offsetsAndList : register(t3, space0);
StructuredBuffer<SurfelMoments> moments : register(t4, space0);

RWStructuredBuffer<int> touched : register(u0, space1);
RWStructuredBuffer<int> tileAlloc : register(u1, space1);
RWStructuredBuffer<VertexPacked> candPacked : register(u2, space1);
RWStructuredBuffer<float4> tileIrradiance : register(u3, space1);

groupshared uint gs_px_max_score_loc_packed;
groupshared uint gs_px_min_score_loc_packed;

[numthreads(8, 8, 1)]
void main(uint3 wgId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint gx = wgId.x;
    uint gy = wgId.y;
    uint lx = localId.x;
    uint ly = localId.y;

    uint laneIndex = ly * 8u + lx;
    uint tileIndex = gy * gridStride + gx;
    uint tieMask = hashCombine2(tileIndex, frame) & 63u;

    float3 worldPos = float3(0.0, 0.0, 0.0);
    float3 normal = float3(0.0, 0.0, 1.0);
    int flat = 0;

    float3 accumIrr = float3(0.0, 0.0, 0.0);
    float accumIrrWeight = 0.0;

    if (laneIndex == 0u) {
        uint base = tileIndex * 2u;
        tileAlloc[base] = 0;
        tileAlloc[base + 1u] = -1;
        tileIrradiance[tileIndex] = float4(0.0, 0.0, 0.0, 0.0);
        gs_px_max_score_loc_packed = 0u;
        gs_px_min_score_loc_packed = 0xffffffffu;
    }

    GroupMemoryBarrierWithGroupSync();

    float widthF = screenSize.x;
    float heightF = screenSize.y;
    uint widthU = uint(widthF);
    uint heightU = uint(heightF);

    uint px = gx * 8u + lx;
    uint py = gy * 8u + ly;
    bool pixelInBounds = px < widthU && py < heightU;

    int bestParentSid = -1;
    float maxParentWeight = -1.0;

    uint surfelCap, surfelStride;
    surfels.GetDimensions(surfelCap, surfelStride);
    uint listLen, listStride;
    offsetsAndList.GetDimensions(listLen, listStride);

    if (pixelInBounds) {
        float2 uv = float2((float(px) + 0.5) / widthF, (float(py) + 0.5) / heightF);

        float depth = texDepth.SampleLevel(texDepthSampler, uv, 0.0);
        bool valid = depth > 1e-6 && depth < 1.0;

        if (valid) {
            float3 viewPosRaw = reconstruct_view_position(uv, depth, projInv);
            float4 worldPos4 = mul(camWorld, float4(viewPosRaw, 1.0));
            worldPos = worldPos4.xyz;

            float3 encN = texNormal.SampleLevel(texNormalSampler, uv, 0.0).xyz;
            normal = normalize(encN * 2.0 - 1.0);

            float3 pRelPrev = worldPos - prevGridOrigin.xyz;
            int3 gridCoord = surfel_pos_to_grid_coord(pRelPrev);
            uint4 c4 = surfel_grid_coord_to_c4(gridCoord);
            uint hash = surfel_grid_c4_to_hash(c4);
            flat = int(hash);

            int startIdx = offsetsAndList[flat];
            int endIdx = offsetsAndList[flat + 1];
            int cnt = max(endIdx - startIdx, 0);
            int listEnd = min(endIdx, int(listLen) - OFFSETS_AND_LIST_START);
            int loopCount = max(listEnd - startIdx, 0);

            float totalWeight = 0.0;
            float scoringWeight = 0.0;
            float highest = 0.0;
            float second = 0.0;

            for (int i = 0; i < loopCount; i = i + 1) {
                int sid = offsetsAndList[OFFSETS_AND_LIST_START + startIdx + i];
                if (sid < 0 || uint(sid) >= surfelCap) {
                    continue;
                }
                SurfelPacked packed = surfels[sid];
                if (packed.age >= SURFEL_TTL) { continue; }
                float4 posb = packed.posb;
                float3 surfelNormal = surfel_normal(packed);

                float dotN = dot(surfelNormal, normal);
                if (dotN <= 0.0) { continue; }

                float surfelRadius = surfel_radius_for_pos(posb.xyz, camPos.xyz);
                float maxRad = surfelRadius * SURFEL_RADIUS_OVERSCALE;
                float3 posOffset = worldPos - posb.xyz;
                float dSq = dot(posOffset, posOffset);
                if (dSq >= maxRad * maxRad) { continue; }

                float3 surfel_pRel = posb.xyz - prevGridOrigin.xyz;
                uint surfel_c4_hash = surfel_grid_coord_to_hash(surfel_pos_to_grid_coord(surfel_pRel));
                bool isSameHash = (surfel_c4_hash == hash);

                float d = sqrt(dSq);
                float alignPenalty = abs(dot(posOffset, surfelNormal)) * SURFEL_NORMAL_DIRECTION_SQUISH;
                float mahal = d * (1.0 + alignPenalty);

                float weight = (1.0 - smoothstep(0.0, maxRad, mahal)) * dotN;
                float scoreW = (1.0 - smoothstep(0.0, surfelRadius, mahal)) * dotN;

                totalWeight += weight;
                scoringWeight += scoreW;

                uint momentsIndex = uint(sid) + readOffset;
                float4 surfelIrr = moments[momentsIndex].irradiance;

                bool isMature = (float(frame) - posb.w) >= 2.0 && surfelIrr.w >= 1.0 && packed.age < (SURFEL_TTL - 16) && dotN > 0.9;
                float parentScore = weight * clamp(surfelIrr.w / 8.0, 0.2, 1.0);
                if (isMature && parentScore > maxParentWeight) {
                    bestParentSid = sid;
                    maxParentWeight = parentScore;
                }

                if (weight > highest) {
                    second = highest;
                    highest = weight;
                } else if (weight > second) {
                    second = weight;
                }

                if (surfelIrr.w > 0.0 && dot(surfelIrr.xyz, float3(1.0, 1.0, 1.0)) > 1e-5) {
                    float irrConf = clamp(surfelIrr.w / TARGET_SAMPLE_COUNT, 0.05, 1.0);
                    float irrW = weight * irrConf;
                    accumIrr += surfelIrr.xyz * irrW;
                    accumIrrWeight += irrW;
                }

                bool sameCellKeep = cnt <= MAX_SURFELS_PER_CELL_FOR_KEEP_ALIVE && dotN > 0.8 && isSameHash;
                bool isRecycle = (packed.age == SURFEL_LIFE_RECYCLE);
                if (sameCellKeep && !isRecycle) {
                    InterlockedMax(touched[sid], 5);
                }
            }

            float maxKeepF = float(MAX_SURFELS_PER_CELL_FOR_KEEP_ALIVE);
            float fullness = smoothstep(maxKeepF * 0.75, maxKeepF * 1.0, float(cnt));
            float despawnThreshold = lerp(3.5, 3.0, fullness);
            float secondThresh = lerp(0.9, 0.8, fullness);
            bool shouldConsiderDespawn = scoringWeight > despawnThreshold && second > secondThresh;

            if (shouldConsiderDespawn) {
                uint scoreBits = asuint(scoringWeight);
                uint packedVote = (scoreBits & 0xffffffc0u) | laneIndex;
                InterlockedMax(gs_px_max_score_loc_packed, packedVote);
            }

            bool gateCoverage = second < 0.4 && scoringWeight < 0.15 && cnt < MAX_SURFELS_PER_CELL_FOR_KEEP_ALIVE;
            float gridHalfExtent = SURFEL_GRID_CELL_DIAMETER * float(SURFEL_CS) * 0.5 * exp2(float(SURFEL_CASCADES - 1));
            bool insideGrid = all(abs(pRelPrev) < float3(gridHalfExtent, gridHalfExtent, gridHalfExtent));
            bool wantSpawn = valid && insideGrid && gateCoverage;

            if (wantSpawn) {
                uint scoreAsUint = asuint(totalWeight);
                uint packedVal = (scoreAsUint & 0xffffffc0u) | (laneIndex ^ tieMask);
                InterlockedMin(gs_px_min_score_loc_packed, packedVal);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint maxScorePacked = gs_px_max_score_loc_packed;
    if (maxScorePacked != 0u) {
        uint winningLane = maxScorePacked & 63u;
        if (laneIndex == winningLane) {
            int victimIdx = -1;
            float maxVictimWeight = -1.0;

            int startIdx = offsetsAndList[flat];
            int endIdx = offsetsAndList[flat + 1];
            int listEnd = min(endIdx, int(listLen) - OFFSETS_AND_LIST_START);
            int loopCount = max(listEnd - startIdx, 0);

            for (int i = 0; i < loopCount; i = i + 1) {
                int sid = offsetsAndList[OFFSETS_AND_LIST_START + startIdx + i];
                if (sid < 0 || uint(sid) >= surfelCap) {
                    continue;
                }
                SurfelPacked packed = surfels[sid];
                if (packed.age >= SURFEL_TTL) { continue; }
                float4 posb = packed.posb;
                float3 surfelNormal = surfel_normal(packed);

                float surfelRadius = surfel_radius_for_pos(posb.xyz, camPos.xyz);
                float3 posOffset = worldPos - posb.xyz;
                float d = length(posOffset);
                float alignPenalty = abs(dot(posOffset, surfelNormal)) * SURFEL_NORMAL_DIRECTION_SQUISH;
                float mahal = d * (1.0 + alignPenalty);
                float dirW = max(0.0, dot(surfelNormal, normal));

                float w = (1.0 - smoothstep(0.0, surfelRadius * SURFEL_RADIUS_OVERSCALE, mahal)) * dirW;
                if (w >= maxVictimWeight) {
                    maxVictimWeight = w;
                    victimIdx = sid;
                }
            }

            if (victimIdx >= 0 && ((uint(victimIdx) + frame) & 15u) == 0u) {
                SurfelPacked victim = surfels[victimIdx];
                float3 victimNormal = surfel_normal(victim);
                float radius = surfel_radius_for_pos(victim.posb.xyz, camPos.xyz);
                for (int j = 0; j < loopCount; j++) {
                    int otherId = offsetsAndList[OFFSETS_AND_LIST_START + startIdx + j];
                    if (otherId < 0 || uint(otherId) >= surfelCap) { continue; }
                    SurfelPacked other = surfels[otherId];
                    float3 otherNormal = surfel_normal(other);
                    bool older = other.posb.w < victim.posb.w ||
                        (other.posb.w == victim.posb.w && otherId < victimIdx);
                    float3 offset = other.posb.xyz - victim.posb.xyz;
                    if (older && other.age < SURFEL_TTL && dot(otherNormal, victimNormal) > 0.97 &&
                        length(offset) < radius * 0.35 && abs(dot(offset, victimNormal)) < radius * 0.04) {
                        InterlockedMax(touched[victimIdx], SURFEL_KILL_SIGNAL);
                        break;
                    }
                }
            }
        }
    }

    uint bestPacked = gs_px_min_score_loc_packed;
    if (bestPacked != 0xffffffffu) {
        uint winningLaneIndex = (bestPacked & 63u) ^ tieMask;
        if (laneIndex == winningLaneIndex) {
            uint base = tileIndex * 2u;
            tileAlloc[base] = 1;
            tileAlloc[base + 1u] = bestParentSid;

            Vertex vertex;
            vertex.position = worldPos;
            vertex.normal = normal;
            candPacked[tileIndex] = pack_vertex(vertex);

            if (accumIrrWeight > 1e-5) {
                float3 avgIrr = accumIrr / accumIrrWeight;
                tileIrradiance[tileIndex] = float4(avgIrr, accumIrrWeight);
            }
        }
    }
}
