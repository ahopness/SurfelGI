#ifndef SURFEL_CONSTANTS_HLSL
#define SURFEL_CONSTANTS_HLSL

static const float SURFEL_NORMAL_DIRECTION_SQUISH = 2.0;
static const int SURFEL_LIFE_RECYCLE = 0x8000000;
static const int SURFEL_LIFE_RECYCLED = 0x8000001;
static const int SURFEL_CS = 32;
static const uint SURFEL_CS_U = 32u;
static const int SURFEL_CASCADES = 8;
static const float SURFEL_GRID_CELL_DIAMETER = 0.2;
static const int SURFEL_TTL = 500;
static const float SURFEL_BASE_RADIUS = 0.24;
static const uint MAX_SURFELS = 262144u;
static const int MAX_SURFELS_PER_CELL = 64;
static const int MAX_SURFELS_PER_CELL_FOR_KEEP_ALIVE = 32;
static const uint TOTAL_CELLS = 262144u;
static const int TOTAL_CELLS_I = 262144;
static const float SURFEL_RADIUS_OVERSCALE = 1.25;

static const uint SLG_DIM = 8u;
static const uint SLG_LOBE_COUNT = 64u;
static const uint SLG_TOTAL_FLOATS = 72u;

static const int SURFEL_MAX_HEALTH = 100;
static const int SURFEL_KILL_SIGNAL = 255;
static const int SURFEL_IMPORTANCE_INDIRECT_MAX = 50;
static const int SURFEL_IMPORTANCE_DIRECT_MAX = 100;

static const uint SURFEL_DEPTH_TEXELS = 4u;
static const float SURFEL_DEPTH_DEFAULT = 10.0;

static const float FADE_FRAMES = 4.0;
static const float TARGET_SAMPLE_COUNT = 32.0;
static const int OFFSETS_AND_LIST_START = 262145;

static const float MAX_TEMPORAL_M = 200.0;
static const uint BLUE_NOISE_SIZE = 1024u;
static const uint BLUE_NOISE_MASK = 1048575u;
static const uint BLUE_NOISE_STRIDE = 64u;
static const float LEARNING_RATE = 0.02;
static const float PI = 3.141592653589793238462;

// Scalar normal fields guarantee exact 32-byte stride across SPIR-V, DXIL, and MSL.
// Scalar bounds guarantee exact 32-byte stride across SPIR-V, DXIL, and MSL.
struct BVHNode {
    float boundsMinX;
    float boundsMinY;
    float boundsMinZ;
    float boundsMaxX;
    float boundsMaxY;
    float boundsMaxZ;
    uint rightChildOrTriangleOffset;
    uint splitAxisOrTriangleCount;
};

struct SurfelPacked {
    float4 posb;
    float normalX;
    float normalY;
    float normalZ;
    int age;
};

float3 surfel_normal(SurfelPacked s) {
    return float3(s.normalX, s.normalY, s.normalZ);
}

void set_surfel_normal(inout SurfelPacked s, float3 n) {
    s.normalX = n.x;
    s.normalY = n.y;
    s.normalZ = n.z;
}

struct SurfelMoments {
    float4 irradiance;
    float4 msmeData0;
    float4 msmeData1;
    float4 guiding;
    float4 hit;
};

struct SLGSample {
    float3 dirLocal;
    float2 uv;
};

float radius_based_epsilon(float sRad) {
    return clamp(sRad * 0.01, 0.0005, 0.01);
}

#endif
