Texture2D<float4> fontTex : register(t0, space2);
SamplerState fontSampler : register(s0, space2);

struct FragmentInput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : TEXCOORD1;
};

float4 main(FragmentInput input) : SV_Target0 {
    return input.color * fontTex.Sample(fontSampler, input.uv);
}
