using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Bvh;
using SurfelGI.Core;
using SurfelGI.GiPipeline;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.Debug;

public enum ScreenDebugMode : uint
{
    Off = 0,
    Surfels = 1,
    Irradiance = 2,
    Heatmap = 3,
    Cascades = 4,
    CellHash = 5,
    GridCoords = 6,
    WorldPos = 7,
    Depth = 8,
    Normals = 9,
    Albedo = 10,
    Coverage = 11,
    SLGGrid = 12,
    SpawnDespawn = 13,
    RadialOcclusion = 14,
    RadialDepthTile = 15,
    Variance = 16,
    AlbedoBVH = 17,
    AlbedoMatch = 18
}

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct DebugUniforms
{
    public Matrix4x4 ProjInv;
    public Matrix4x4 CamWorld;
    public Vector4 CamPos;
    public Vector4 PrevCamPos;
    public Vector4 GridOrigin;
    public Vector4 OccParams;
    public uint Width;
    public uint Height;
    public uint MomentsOffset;
    public uint Frame;
    public uint GridStride;
    public uint DebugMode;
    public float VarianceScale;
    public int MaxFetch;
}

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct BlitUniforms
{
    public float Width;
    public float Height;
    public float Pad0;
    public float Pad1;
}

public sealed unsafe class SurfelScreenDebugPass : IDisposable
{
    private readonly SdlGpuContext _ctx;
    public GpuBuffer<Vector4> OverlayBuffer { get; }

    private readonly IntPtr _mainComputePipeline;
    private readonly IntPtr _bvhComputePipeline;
    private readonly IntPtr _blitPipeline;

    public ScreenDebugMode Mode { get; set; } = ScreenDebugMode.Off;
    public float VarianceScale { get; set; } = 1.0f;
    public int MaxFetchPerPixel { get; set; } = 1024;

    public SurfelScreenDebugPass(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ctx = ctx;
        OverlayBuffer = new GpuBuffer<Vector4>(
            ctx,
            Math.Max(1, ctx.Width * ctx.Height),
            GPUBufferUsageFlags.ComputeStorageWrite | GPUBufferUsageFlags.GraphicsStorageRead,
            "DebugOverlayBuffer");

        _mainComputePipeline = shaders.GetOrCreateComputePipeline("surfel_debug_main.comp");
        _bvhComputePipeline = shaders.GetOrCreateComputePipeline("surfel_debug_bvh.comp");
        _blitPipeline = CreateBlitPipeline(shaders);
    }

    private IntPtr CreateBlitPipeline(ShaderManager shaders)
    {
        IntPtr vs = shaders.LoadGraphicsShader("surfel_debug_blit.vert", GPUShaderStage.Vertex);
        IntPtr fs = shaders.LoadGraphicsShader("surfel_debug_blit.frag", GPUShaderStage.Fragment);
        try
        {
            var colorTarget = new GPUColorTargetDescription
            {
                Format = _ctx.SwapchainFormat,
                BlendState = new GPUColorTargetBlendState
                {
                    EnableBlend = true,
                    SrcColorBlendFactor = GPUBlendFactor.One,
                    DstColorBlendFactor = GPUBlendFactor.OneMinusSrcAlpha,
                    ColorBlendOp = GPUBlendOp.Add,
                    SrcAlphaBlendFactor = GPUBlendFactor.One,
                    DstAlphaBlendFactor = GPUBlendFactor.OneMinusSrcAlpha,
                    AlphaBlendOp = GPUBlendOp.Add,
                    ColorWriteMask = GPUColorComponentFlags.R | GPUColorComponentFlags.G |
                                     GPUColorComponentFlags.B | GPUColorComponentFlags.A
                }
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
            return SdlGpuContext.Check(CreateGPUGraphicsPipeline(_ctx.Device, in info));
        }
        finally
        {
            ReleaseGPUShader(_ctx.Device, vs);
            ReleaseGPUShader(_ctx.Device, fs);
        }
    }

    public void RunAndRenderOverlay(
        IntPtr command,
        IntPtr targetTexture,
        Camera camera,
        GBufferPass gbuffer,
        SurfelPool pool,
        SurfelHashGrid grid,
        SurfelFindMissingPass find,
        SceneBvhBundle bvh,
        OcclusionSettings occlusion,
        Vector3 prevCameraPos)
    {
        if (Mode == ScreenDebugMode.Off)
            return;

        int width = gbuffer.Width;
        int height = gbuffer.Height;
        OverlayBuffer.EnsureCapacity(Math.Max(1, width * height));

        var (_, writeOffset) = pool.GetOffsets();
        Vector3 gridOrigin = Constants.SnapToSurfelGridOrigin(camera.Position);

        var uData = new DebugUniforms
        {
            ProjInv = camera.ProjectionMatrixInverse,
            CamWorld = camera.CameraWorldMatrix,
            CamPos = new Vector4(camera.Position, 1f),
            PrevCamPos = new Vector4(prevCameraPos, 1f),
            GridOrigin = new Vector4(gridOrigin, 1f),
            OccParams = occlusion.ToVector4(),
            Width = (uint)width,
            Height = (uint)height,
            MomentsOffset = writeOffset,
            Frame = _ctx.FrameIndex,
            GridStride = (uint)Math.Max(1, (width + 7) / 8),
            DebugMode = (uint)Mode,
            VarianceScale = VarianceScale,
            MaxFetch = MaxFetchPerPixel
        };

        bool isBvhMode = Mode is ScreenDebugMode.AlbedoBVH or ScreenDebugMode.AlbedoMatch;
        uint gx = (uint)((width + 7) / 8);
        uint gy = (uint)((height + 7) / 8);

        GPUStorageBufferReadWriteBinding[] rw = [OverlayBuffer.AsReadWriteBinding()];
        IntPtr cPass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rw, 1));

        if (isBvhMode)
        {
            GPUTextureSamplerBinding[] samplers =
            [
                gbuffer.DepthTexture.Binding,
                gbuffer.AlbedoTexture.Binding,
                bvh.DiffuseArrayTex.Binding
            ];
            IntPtr[] ro =
            [
                bvh.BvhBuffer.Handle,
                bvh.PositionBuffer.Handle,
                bvh.IndexBuffer.Handle,
                bvh.AttributeBuffer.Handle
            ];
            BindGPUComputePipeline(cPass, _bvhComputePipeline);
            BindGPUComputeSamplers(cPass, 0, samplers, (uint)samplers.Length);
            BindGPUComputeStorageBuffers(cPass, 0, ro, (uint)ro.Length);
            ShaderManager.PushComputeUniform(command, in uData);
            DispatchGPUCompute(cPass, gx, gy, 1);
        }
        else
        {
            GPUTextureSamplerBinding[] samplers =
            [
                gbuffer.DepthTexture.Binding,
                gbuffer.NormalTexture.Binding,
                gbuffer.AlbedoTexture.Binding
            ];
            IntPtr[] ro =
            [
                pool.SurfelBuffer.Handle,
                pool.MomentsBuffer.Handle,
                grid.OffsetsAndListBuffer.Handle,
                find.TileAllocBuffer.Handle,
                pool.SurfelDepthBuffer.Handle
            ];
            BindGPUComputePipeline(cPass, _mainComputePipeline);
            BindGPUComputeSamplers(cPass, 0, samplers, (uint)samplers.Length);
            BindGPUComputeStorageBuffers(cPass, 0, ro, (uint)ro.Length);
            ShaderManager.PushComputeUniform(command, in uData);
            DispatchGPUCompute(cPass, gx, gy, 1);
        }

        EndGPUComputePass(cPass);

        // Blit overlay
        var blitU = new BlitUniforms { Width = width, Height = height };
        var colorAttach = new GPUColorTargetInfo
        {
            Texture = targetTexture,
            LoadOp = GPULoadOp.Load,
            StoreOp = GPUStoreOp.Store
        };
        IntPtr rPass = SdlGpuContext.Check(BeginGPURenderPass(command, (IntPtr)(&colorAttach), 1, IntPtr.Zero));
        BindGPUGraphicsPipeline(rPass, _blitPipeline);
        BindGPUFragmentStorageBuffers(rPass, 0, [OverlayBuffer.Handle], 1);
        ShaderManager.PushFragmentUniform(command, in blitU);
        DrawGPUPrimitives(rPass, 3, 1, 0, 0);
        EndGPURenderPass(rPass);
    }

    public void Dispose()
    {
        ReleaseGPUGraphicsPipeline(_ctx.Device, _blitPipeline);
        OverlayBuffer.Dispose();
    }
}
