using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Core;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct AllocateUniforms
{
    public uint ReadOffset;
    public uint Frame;
    public uint TileCount;
    public uint Padding;
    public Vector4 CameraPosition;
}

public sealed class SurfelAllocatePass : IDisposable
{
    private readonly SdlGpuContext _ctx;
    private readonly IntPtr _mainPipeline;
    private readonly IntPtr _syncPipeline;

    public SurfelAllocatePass(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ctx = ctx;
        _mainPipeline = shaders.GetOrCreateComputePipeline("surfel_allocate_main.comp");
        _syncPipeline = shaders.GetOrCreateComputePipeline("surfel_allocate_sync.comp");
    }

    public void Run(
        IntPtr command,
        SurfelPool pool,
        SurfelFindMissingPass find,
        int tileCount)
    {
        if (tileCount <= 0)
            return;

        var (readOffset, _) = pool.GetOffsets();
        var uData = new AllocateUniforms
        {
            ReadOffset = readOffset,
            Frame = _ctx.FrameIndex,
            TileCount = (uint)tileCount,
            CameraPosition = new Vector4(find.CameraPosition, 1f)
        };

        // Pass 1: allocate_main
        GPUStorageBufferReadWriteBinding[] rwMain =
        [
            pool.PoolAllocAtomicBuffer.AsReadWriteBinding(),
            pool.PoolMaxAtomicBuffer.AsReadWriteBinding(),
            pool.SurfelBuffer.AsReadWriteBinding(),
            pool.MomentsBuffer.AsReadWriteBinding(),
            pool.GuidingBuffer.AsReadWriteBinding(),
            pool.SurfelDepthBuffer.AsReadWriteBinding(),
            pool.TouchedAtomicBuffer.AsReadWriteBinding()
        ];
        IntPtr[] roMain =
        [
            pool.PoolBuffer.Handle,
            find.TileAllocBuffer.Handle,
            find.CandidatePackedBuffer.Handle,
            find.TileIrradianceBuffer.Handle,
            find.SelectedTileBuffer.Handle
        ];

        IntPtr pass1 = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwMain, (uint)rwMain.Length));
        BindGPUComputePipeline(pass1, _mainPipeline);
        BindGPUComputeStorageBuffers(pass1, 0, roMain, (uint)roMain.Length);
        ShaderManager.PushComputeUniform(command, in uData);
        uint groups = (Math.Min((uint)tileCount, SurfelSpawnScheduler.SpawnBudget) + 63) / 64;
        DispatchGPUCompute(pass1, groups, 1, 1);
        EndGPUComputePass(pass1);

        // Pass 2: sync_alive (separate pass ensures poolAlloc write is visible)
        GPUStorageBufferReadWriteBinding[] rwSync =
        [
            pool.AliveAtomicBuffer.AsReadWriteBinding()
        ];
        IntPtr pass2 = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwSync, (uint)rwSync.Length));
        BindGPUComputePipeline(pass2, _syncPipeline);
        BindGPUComputeStorageBuffers(pass2, 0, [pool.PoolAllocAtomicBuffer.Handle], 1);
        DispatchGPUCompute(pass2, 1, 1, 1);
        EndGPUComputePass(pass2);
    }

    public void Dispose() { }
}
