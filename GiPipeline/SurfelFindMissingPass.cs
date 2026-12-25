using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Core;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct FindMissingUniforms
{
    public Matrix4x4 ProjInv;
    public Matrix4x4 CamWorld;
    public Vector4 CamPos;
    public Vector4 PrevCamPos;
    public Vector4 PrevGridOrigin;
    public Vector2 ScreenSize;
    public uint GridStride;
    public uint Frame;
    public uint ReadOffset;
    public uint Pad0;
    public uint Pad1;
    public uint Pad2;
}

public sealed class SurfelFindMissingPass : IDisposable
{
    private const int GroupSizeX = 8;
    private const int GroupSizeY = 8;

    private readonly SdlGpuContext _ctx;
    private readonly IntPtr _pipeline;
    private readonly SurfelSpawnScheduler _scheduler;

    public Vector3 CameraPosition { get; private set; }
    public GpuBuffer<int> SelectedTileBuffer => _scheduler.SelectedTileBuffer;
    public GpuBuffer<int> TileAllocBuffer { get; }
    public GpuBuffer<Vector4> CandidatePackedBuffer { get; }
    public GpuBuffer<Vector4> TileIrradianceBuffer { get; }

    public SurfelFindMissingPass(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ctx = ctx;
        _scheduler = new SurfelSpawnScheduler(ctx, shaders);

        var rwUsage = GPUBufferUsageFlags.ComputeStorageRead | GPUBufferUsageFlags.ComputeStorageWrite;
        const int initialTiles = 4096;
        TileAllocBuffer = new GpuBuffer<int>(ctx, initialTiles * 2, rwUsage, "TileAllocBuffer");
        CandidatePackedBuffer = new GpuBuffer<Vector4>(ctx, initialTiles, rwUsage, "CandidatePackedBuffer");
        TileIrradianceBuffer = new GpuBuffer<Vector4>(ctx, initialTiles, rwUsage, "TileIrradianceBuffer");

        _pipeline = shaders.GetOrCreateComputePipeline("surfel_find_missing.comp");
    }

    private void EnsureTileBuffers(int tileCount)
    {
        int needed = Math.Max(1, tileCount);
        TileAllocBuffer.EnsureCapacity(needed * 2);
        CandidatePackedBuffer.EnsureCapacity(needed);
        TileIrradianceBuffer.EnsureCapacity(needed);
    }

    public int Run(
        IntPtr command,
        Camera camera,
        GBufferPass gbuffer,
        SurfelPool pool,
        SurfelHashGrid grid,
        Vector3 prevCameraPos)
    {
        int width = gbuffer.Width;
        int height = gbuffer.Height;
        int tileW = Math.Max(1, (width + GroupSizeX - 1) / GroupSizeX);
        int tileH = Math.Max(1, (height + GroupSizeY - 1) / GroupSizeY);
        int tileCount = tileW * tileH;

        CameraPosition = camera.Position;
        EnsureTileBuffers(tileCount);

        var (readOffset, _) = pool.GetOffsets();
        Vector3 prevGridOrigin = Constants.SnapToSurfelGridOrigin(prevCameraPos);

        var uData = new FindMissingUniforms
        {
            ProjInv = camera.ProjectionMatrixInverse,
            CamWorld = camera.CameraWorldMatrix,
            CamPos = new Vector4(camera.Position, 1f),
            PrevCamPos = new Vector4(prevCameraPos, 1f),
            PrevGridOrigin = new Vector4(prevGridOrigin, 1f),
            ScreenSize = new Vector2(width, height),
            GridStride = (uint)tileW,
            Frame = _ctx.FrameIndex,
            ReadOffset = readOffset
        };

        GPUStorageBufferReadWriteBinding[] rw =
        [
            pool.TouchedAtomicBuffer.AsReadWriteBinding(),
            TileAllocBuffer.AsReadWriteBinding(),
            CandidatePackedBuffer.AsReadWriteBinding(),
            TileIrradianceBuffer.AsReadWriteBinding()
        ];
        GPUTextureSamplerBinding[] samplers =
        [
            gbuffer.DepthTexture.Binding,
            gbuffer.NormalTexture.Binding
        ];
        IntPtr[] ro =
        [
            pool.SurfelBuffer.Handle,
            grid.OffsetsAndListBuffer.Handle,
            pool.MomentsBuffer.Handle
        ];

        IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rw, (uint)rw.Length));
        BindGPUComputePipeline(pass, _pipeline);
        BindGPUComputeSamplers(pass, 0, samplers, (uint)samplers.Length);
        BindGPUComputeStorageBuffers(pass, 0, ro, (uint)ro.Length);
        ShaderManager.PushComputeUniform(command, in uData);
        DispatchGPUCompute(pass, (uint)tileW, (uint)tileH, 1);
        EndGPUComputePass(pass);

        _scheduler.Run(command, TileAllocBuffer, tileCount, _ctx.FrameIndex);
        return tileCount;
    }

    public void Dispose()
    {
        _scheduler.Dispose();
        TileIrradianceBuffer.Dispose();
        CandidatePackedBuffer.Dispose();
        TileAllocBuffer.Dispose();
    }
}
