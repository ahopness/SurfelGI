StructuredBuffer<float4> overlayRead : register(t0, space2);

cbuffer BlitUniforms : register(b0, space3) {
    float width;
    float height;
    float _pad0;
    float _pad1;
};

struct FragmentInput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

float4 main(FragmentInput input) : SV_Target0 {
    int x = clamp(int(floor(input.uv.x * width)), 0, int(width) - 1);
    int y = clamp(int(floor(input.uv.y * height)), 0, int(height) - 1);
    int flat = y * int(width) + x;
    float4 val = overlayRead[flat];
    return float4(val.rgb * val.a, val.a);
}
