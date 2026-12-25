#ifndef SURFEL_RADIAL_DEPTH_HLSL
#define SURFEL_RADIAL_DEPTH_HLSL

float2 hemiOctSquareEncode(float3 d) {
    float invL1 = 1.0 / max(1e-8, abs(d.x) + abs(d.y) + max(0.0, d.z));
    float2 p = d.xy * invL1;
    float2 q = float2(p.x + p.y, p.x - p.y);
    return q * 0.5 + 0.5;
}

float3 hemiOctSquareDecode(float2 uv) {
    float2 q = uv * 2.0 - 1.0;
    float2 p = float2(q.x + q.y, q.x - q.y) * 0.5;
    float z = max(0.0, 1.0 - abs(p.x) - abs(p.y));
    return normalize(float3(p.x, p.y, z));
}

float hemiOctJacobian(float2 uv) {
    float2 q = uv * 2.0 - 1.0;
    float2 p = float2(q.x + q.y, q.x - q.y) * 0.5;
    float z = 1.0 - abs(p.x) - abs(p.y);
    float3 v = float3(p.x, p.y, z);
    float r2 = dot(v, v);
    float invR = rsqrt(max(1e-12, r2));
    return 2.0 * invR * invR * invR;
}

float reduce_light_bleeding(float visibility, float amount) {
    float a = clamp(amount, 0.0, 0.99);
    return clamp((visibility - a) / (1.0 - a), 0.0, 1.0);
}

uint surfel_depth_base_index(uint surfelIndex) {
    uint t = uint(SURFEL_DEPTH_TEXELS);
    return surfelIndex * (t * t);
}

float compute_surfel_depth_weight(
    float4 mIn,
    float distIn,
    float cosThetaIn,
    float shadowStrengthIn,
    float bleedReductionIn,
    float grazingBiasScaleIn,
    float varianceBleedScaleIn
) {
    if (mIn.w == 0.0) { return 1.0; }

    float zf = max(distIn, 1e-4);
    float m1 = max(0.0, mIn.x);
    float m2 = max(0.0, mIn.y);
    float m3 = max(0.0, mIn.z);
    float m4 = max(0.0, mIn.w);

    float s = max(1e-4, sqrt(m2));
    float invS = 1.0 / s;
    float invS2 = invS * invS;
    float invS3 = invS2 * invS;
    float invS4 = invS2 * invS2;

    float z = zf * invS;

    float4 b = float4(
        m1 * invS,
        m2 * invS2,
        m3 * invS3,
        m4 * invS4
    );

    float alpha = 2e-6;
    b = b * (1.0 - alpha) + float4(0.5, 0.5, 0.5, 0.5) * alpha;

    float b1 = b.x;
    float b2 = b.y;
    float b3 = b.z;
    float b4 = b.w;

    float varN = max(0.0, b2 - b1 * b1);
    float varFactor = clamp(sqrt(varN), 0.0, 1.0);

    float cosTheta = clamp(cosThetaIn, 0.0, 1.0);
    float grazing = 1.0 - cosTheta;

    float bleed = clamp(
        bleedReductionIn
            + varianceBleedScaleIn * varFactor
            + grazingBiasScaleIn * grazing * varFactor,
        0.0,
        0.99
    );

    float shadow;
    float eps = 1e-6;

    float l10 = b1;
    float l20 = b2;
    float d1 = max(eps, b2 - b1 * b1);
    float l21 = (b3 - b2 * b1) / d1;
    float d2 = max(eps, b4 - b2 * b2 - l21 * l21 * d1);

    float rhs0 = 1.0;
    float rhs1 = z;
    float rhs2 = z * z;

    float y0 = rhs0;
    float y1 = rhs1 - l10 * y0;
    float y2 = rhs2 - l20 * y0 - l21 * y1;

    float z0 = y0;
    float z1 = y1 / d1;
    float z2v = y2 / d2;

    float c2 = z2v;
    float c1 = z1 - l21 * c2;
    float c0 = z0 - l10 * c1 - l20 * c2;

    if (abs(c2) < 1e-6) {
        if (z <= b1) {
            shadow = 0.0;
        } else {
            float diff = z - b1;
            shadow = 1.0 - d1 / (d1 + diff * diff);
        }
    } else {
        float disc = max(0.0, c1 * c1 - 4.0 * c2 * c0);
        float sd = sqrt(disc);

        float z2r = (-c1 - sd) / (2.0 * c2);
        float z3r = (-c1 + sd) / (2.0 * c2);

        if (z2r > z3r) {
            float tmp = z2r;
            z2r = z3r;
            z3r = tmp;
        }

        if (abs(z3r - z2r) < 1e-6) {
            if (z <= b1) {
                shadow = 0.0;
            } else {
                float diff = z - b1;
                shadow = 1.0 - d1 / (d1 + diff * diff);
            }
        } else if (z <= z2r) {
            shadow = 0.0;
        } else if (z <= z3r) {
            float denom = (z3r - z2r) * max(eps, (z - z2r));
            shadow = (z * z3r - b1 * (z + z3r) + b2) / denom;
        } else {
            float denom = max(eps, (z - z2r) * (z - z3r));
            shadow = 1.0 - (z2r * z3r - b1 * (z2r + z3r) + b2) / denom;
        }
    }

    shadow = clamp(shadow, 0.0, 1.0);
    float shadowStrength = max(0.0, shadowStrengthIn);
    shadow = clamp(shadow * shadowStrength, 0.0, 1.0);

    float visibility = 1.0 - shadow;
    visibility = reduce_light_bleeding(visibility, bleed);
    return clamp(visibility, 0.0, 1.0);
}

float4 linear_sample_radial_depth(uint surfelIndex, float2 uvIn) {
    float2 uv = clamp(uvIn, float2(0.0, 0.0), float2(0.999, 0.999));
    int t = int(SURFEL_DEPTH_TEXELS);
    uint tu = uint(SURFEL_DEPTH_TEXELS);
    uint base = surfel_depth_base_index(surfelIndex);

    float2 p = uv * float(SURFEL_DEPTH_TEXELS) - float2(0.5, 0.5);
    int2 i0 = int2(floor(p));
    float2 f = frac(p);
    int2 i1 = i0 + int2(1, 1);

    int maxC = t - 1;
    int2 c0 = clamp(i0, int2(0, 0), int2(maxC, maxC));
    int2 c1 = clamp(i1, int2(0, 0), int2(maxC, maxC));

    uint idx00 = base + uint(c0.y) * tu + uint(c0.x);
    uint idx10 = base + uint(c0.y) * tu + uint(c1.x);
    uint idx01 = base + uint(c1.y) * tu + uint(c0.x);
    uint idx11 = base + uint(c1.y) * tu + uint(c1.x);

    float4 p00 = load_radial_depth(idx00);
    float4 p10 = load_radial_depth(idx10);
    float4 p01 = load_radial_depth(idx01);
    float4 p11 = load_radial_depth(idx11);

    float w00 = (1.0 - f.x) * (1.0 - f.y);
    float w10 = f.x * (1.0 - f.y);
    float w01 = (1.0 - f.x) * f.y;
    float w11 = f.x * f.y;

    float v00 = (p00.w != 0.0) ? 1.0 : 0.0;
    float v10 = (p10.w != 0.0) ? 1.0 : 0.0;
    float v01 = (p01.w != 0.0) ? 1.0 : 0.0;
    float v11 = (p11.w != 0.0) ? 1.0 : 0.0;

    float sw = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
    if (sw < 1e-8) { return float4(0.0, 0.0, 0.0, 0.0); }

    return (p00 * w00 * v00 + p10 * w10 * v10 + p01 * w01 * v01 + p11 * w11 * v11) / sw;
}

float4 point_sample_radial_depth(uint surfelIndex, float2 uvIn) {
    float2 uv = clamp(uvIn, float2(0.0, 0.0), float2(0.999, 0.999));
    uint tu = uint(SURFEL_DEPTH_TEXELS);
    uint base = surfel_depth_base_index(surfelIndex);

    uint2 px = uint2(floor(uv * float(SURFEL_DEPTH_TEXELS)));
    uint x = min(px.x, tu - 1u);
    uint y = min(px.y, tu - 1u);

    uint idx = base + y * tu + x;
    return load_radial_depth(idx);
}

float surfel_radial_occlusion(
    uint surfelIndex,
    float3 dirWS,
    float3 normalWS,
    float dist,
    float4 params
) {
    if (dist <= 0.0001) { return 0.0; }

    float3 n = normalize(normalWS);
    float3 up = (abs(n.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(up, n));
    float3 b = cross(n, t);

    float3 hemi = float3(dot(dirWS, t), dot(dirWS, b), dot(dirWS, n));
    hemi.z = max(0.0, hemi.z);
    float2 uv = hemiOctSquareEncode(normalize(hemi));

    float4 m = linear_sample_radial_depth(surfelIndex, uv);
    float cosTheta = clamp(hemi.z, 0.0, 1.0);
    return compute_surfel_depth_weight(m, dist, cosTheta, params.x, params.y, params.z, params.w);
}

float surfel_radial_occlusion_rw(
    uint surfelIndex,
    float3 dirWS,
    float3 normalWS,
    float dist,
    float4 params
) {
    if (dist <= 0.0001) { return 0.0; }

    float3 n = normalize(normalWS);
    float3 up = (abs(n.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t = normalize(cross(up, n));
    float3 b = cross(n, t);

    float3 hemi = float3(dot(dirWS, t), dot(dirWS, b), dot(dirWS, n));
    hemi.z = max(0.0, hemi.z);
    float2 uv = hemiOctSquareEncode(normalize(hemi));

    float4 m = point_sample_radial_depth(surfelIndex, uv);
    float cosTheta = clamp(hemi.z, 0.0, 1.0);
    return compute_surfel_depth_weight(m, dist, cosTheta, params.x, params.y, params.z, params.w);
}

#endif
