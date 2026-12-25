using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Core;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct CompositeUniforms
{
    public Matrix4x4 ProjInv;
    public Matrix4x4 CamWorld;
    public Matrix4x4 ViewMat;
    public Matrix4x4 CsmLightViewProj0;
    public Matrix4x4 CsmLightViewProj1;
    public Matrix4x4 CsmLightViewProj2;
    public Matrix4x4 CsmLightViewProj3;
    public Vector4 CsmSplits;
    public Vector4 LightDir;
    public Vector4 LightColor;
    public Vector4 CamPos;
    public Vector2 ScreenSize;
    public uint GiMode;
    public float IndirectIntensity;
    public float ShadowBias;
    public float Exposure;
    public uint CsmEnabled;
    public uint EncodeSrgb;
}

public sealed unsafe class CompositePass : IDisposable
{
    private readonly SdlGpuContext _ctx;
    private readonly IntPtr _pipeline;

    public CompositePass(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ctx = ctx;

        IntPtr vs = shaders.LoadGraphicsShader("direct_csm_composite.vert", GPUShaderStage.Vertex);
        IntPtr fs = shaders.LoadGraphicsShader("direct_csm_composite.frag", GPUShaderStage.Fragment);
        try
        {
            var colorTarget = new GPUColorTargetDescription
            {
                Format = _ctx.SwapchainFormat
            };

            var info = new GPUGraphicsPipelineCreateInfo
            {
                VertexShader = vs,
                FragmentShader = fs,
                VertexInputState = new GPUVertexInputState(),
                PrimitiveType = GPUPrimitiveType.TriangleList,
                RasterizerState = new GPURasterizerState
                {
                    FillMode = GPUFillMode.Fill,
                    CullMode = GPUCullMode.None,
                    FrontFace = GPUFrontFace.CounterClockwise
                },
                MultisampleState = new GPUMultisampleState { SampleCount = GPUSampleCount.SampleCount1 },
                DepthStencilState = new GPUDepthStencilState
                {
                    EnableDepthTest = false,
                    EnableDepthWrite = false
                },
                TargetInfo = new GPUGraphicsPipelineTargetInfo
                {
                    ColorTargetDescriptions = (IntPtr)(&colorTarget),
                    NumColorTargets = 1,
                    HasDepthStencilTarget = false
                }
            };
            _pipeline = SdlGpuContext.Check(CreateGPUGraphicsPipeline(_ctx.Device, in info));
        }
        finally
        {
            ReleaseGPUShader(_ctx.Device, vs);
            ReleaseGPUShader(_ctx.Device, fs);
        }
    }

    public void Execute(
        IntPtr command,
        IntPtr targetTexture,
        Camera camera,
        SceneGraph scene,
        GBufferPass gbuffer,
        SurfelGiResolvePass resolvePass,
        CsmShadowSystem csm,
        GpuTexture envTex,
        GiTransportSettings transport)
    {
        var light = scene.DirLight;
        var uData = new CompositeUniforms
        {
            ProjInv = camera.ProjectionMatrixInverse,
            CamWorld = camera.CameraWorldMatrix,
            ViewMat = camera.ViewMatrix,
            CsmLightViewProj0 = csm.CascadeViewProj[0],
            CsmLightViewProj1 = csm.CascadeViewProj[1],
            CsmLightViewProj2 = csm.CascadeViewProj[2],
            CsmLightViewProj3 = csm.CascadeViewProj[3],
            CsmSplits = csm.CascadeSplits,
            LightDir = new Vector4(light.GetLightDirectionToSource(), 0f),
            LightColor = new Vector4(light.Color * light.Intensity, 1f),
            CamPos = new Vector4(camera.Position, 1f),
            ScreenSize = new Vector2(gbuffer.Width, gbuffer.Height),
            GiMode = (uint)transport.Mode,
            IndirectIntensity = transport.IndirectIntensity,
            ShadowBias = light.ShadowBias,
            Exposure = MathF.Max(0f, transport.Exposure),
            CsmEnabled = light.CastShadow ? 1u : 0u,
            EncodeSrgb = _ctx.EncodeSrgb ? 1u : 0u
        };

        var colorAttach = new GPUColorTargetInfo
        {
            Texture = targetTexture,
            LoadOp = GPULoadOp.Clear,
            StoreOp = GPUStoreOp.Store,
            ClearColor = new FColor { R = 0.12f, G = 0.12f, B = 0.15f, A = 1.0f }
        };

        IntPtr pass = SdlGpuContext.Check(BeginGPURenderPass(command, (IntPtr)(&colorAttach), 1, IntPtr.Zero));
        BindGPUGraphicsPipeline(pass, _pipeline);
        ShaderManager.PushFragmentUniform(command, in uData);

        GPUTextureSamplerBinding[] samplers =
        [
            gbuffer.DepthTexture.Binding,
            gbuffer.NormalTexture.Binding,
            gbuffer.AlbedoTexture.Binding,
            resolvePass.OutputTexture.Binding,
            envTex.Binding,
            csm.ShadowMapArray.Binding
        ];
        BindGPUFragmentSamplers(pass, 0, samplers, (uint)samplers.Length);
        DrawGPUPrimitives(pass, 3, 1, 0, 0);
        EndGPURenderPass(pass);
    }

    public void Dispose()
    {
        ReleaseGPUGraphicsPipeline(_ctx.Device, _pipeline);
    }
}
