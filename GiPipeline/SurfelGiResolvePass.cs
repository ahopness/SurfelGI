using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Core;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct ResolveUniforms
{
    public Matrix4x4 ProjInv;
    public Matrix4x4 CamWorld;
    public Vector4 CamPos;
    public Vector4 GridOrigin;
    public Vector4 OccParams;
    public uint Width;
    public uint Height;
    public uint ResolveOffset;
    public uint Frame;
}

public sealed class SurfelGiResolvePass : IDisposable
{
    private readonly SdlGpuContext _ctx;
    private readonly IntPtr _pipeline;

    public GpuTexture OutputTexture { get; }

    public SurfelGiResolvePass(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ctx = ctx;
        OutputTexture = new GpuTexture(
            ctx,
            ctx.Width,
            ctx.Height,
            GPUTextureFormat.R16G16B16A16Float,
            GPUTextureUsageFlags.ComputeStorageWrite | GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Nearest,
            addressMode: GPUSamplerAddressMode.ClampToEdge,
            label: "SurfelGiOutput");

        _pipeline = shaders.GetOrCreateComputePipeline("surfel_resolve.comp");
    }

    public void Resize(int width, int height)
    {
        OutputTexture.Resize(width, height);
    }

    public void Run(
        IntPtr command,
        Camera camera,
        GBufferPass gbuffer,
        SurfelPool pool,
        SurfelHashGrid grid,
        OcclusionSettings occlusion,
        bool halfResolution = true)
    {
        int width = halfResolution ? (gbuffer.Width + 1) / 2 : gbuffer.Width;
        int height = halfResolution ? (gbuffer.Height + 1) / 2 : gbuffer.Height;
        OutputTexture.Resize(width, height);

        var (_, writeOffset) = pool.GetOffsets();
        Vector3 gridOrigin = Constants.SnapToSurfelGridOrigin(camera.Position);

        var uData = new ResolveUniforms
        {
            ProjInv = camera.ProjectionMatrixInverse,
            CamWorld = camera.CameraWorldMatrix,
            CamPos = new Vector4(camera.Position, 1f),
            GridOrigin = new Vector4(gridOrigin, 1f),
            OccParams = occlusion.ToVector4(),
            Width = (uint)width,
            Height = (uint)height,
            ResolveOffset = writeOffset,
            Frame = _ctx.FrameIndex
        };

        GPUStorageTextureReadWriteBinding[] rwTex = [OutputTexture.AsReadWriteBinding()];
        GPUStorageBufferReadWriteBinding[] rwBuf = [pool.TouchedAtomicBuffer.AsReadWriteBinding()];
        GPUTextureSamplerBinding[] samplers =
        [
            gbuffer.DepthTexture.Binding,
            gbuffer.NormalTexture.Binding
        ];
        IntPtr[] ro =
        [
            pool.SurfelBuffer.Handle,
            pool.MomentsBuffer.Handle,
            grid.OffsetsAndListBuffer.Handle,
            pool.SurfelDepthBuffer.Handle
        ];

        IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, rwTex, 1, rwBuf, 1));
        BindGPUComputePipeline(pass, _pipeline);
        BindGPUComputeSamplers(pass, 0, samplers, (uint)samplers.Length);
        BindGPUComputeStorageBuffers(pass, 0, ro, (uint)ro.Length);
        ShaderManager.PushComputeUniform(command, in uData);
        DispatchGPUCompute(pass, (uint)((width + 7) / 8), (uint)((height + 7) / 8), 1);
        EndGPUComputePass(pass);
    }

    public void Dispose()
    {
        OutputTexture.Dispose();
    }
}
