using System.Runtime.InteropServices;
using SurfelGI.Core;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct ScheduleUniforms
{
    public uint TileCount;
    public uint Frame;
    public uint Budget;
    public uint Pad;
}

public sealed class SurfelSpawnScheduler : IDisposable
{
    public const uint SpawnBudget = 1024;
    private readonly IntPtr _selectPipeline;
    private readonly IntPtr _finalizePipeline;

    public GpuBuffer<int> SelectedTileBuffer { get; }

    public SurfelSpawnScheduler(SdlGpuContext ctx, ShaderManager shaders)
    {
        var rwUsage = GPUBufferUsageFlags.ComputeStorageRead | GPUBufferUsageFlags.ComputeStorageWrite;
        SelectedTileBuffer = new GpuBuffer<int>(ctx, (int)SpawnBudget, rwUsage, "SelectedSpawnTiles");
        _selectPipeline = shaders.GetOrCreateComputePipeline("surfel_schedule_select.comp");
        _finalizePipeline = shaders.GetOrCreateComputePipeline("surfel_schedule_finalize.comp");
    }

    public void Run(IntPtr command, GpuBuffer<int> tiles, int tileCount, uint frame)
    {
        if (tileCount <= 0)
            return;

        var uData = new ScheduleUniforms
        {
            TileCount = (uint)tileCount,
            Frame = frame,
            Budget = SpawnBudget
        };

        // Pass 1: select_candidates (writes tileAlloc=2 and selectedTiles)
        GPUStorageBufferReadWriteBinding[] rwSelect =
        [
            tiles.AsReadWriteBinding(),
            SelectedTileBuffer.AsReadWriteBinding()
        ];
        IntPtr pass1 = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwSelect, (uint)rwSelect.Length));
        BindGPUComputePipeline(pass1, _selectPipeline);
        ShaderManager.PushComputeUniform(command, in uData);
        DispatchGPUCompute(pass1, (SpawnBudget + 63) / 64, 1, 1);
        EndGPUComputePass(pass1);

        // Pass 2: finalize_candidates (separate pass guarantees tileAlloc visibility)
        GPUStorageBufferReadWriteBinding[] rwFinalize =
        [
            tiles.AsReadWriteBinding()
        ];
        IntPtr pass2 = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwFinalize, (uint)rwFinalize.Length));
        BindGPUComputePipeline(pass2, _finalizePipeline);
        ShaderManager.PushComputeUniform(command, in uData);
        DispatchGPUCompute(pass2, ((uint)tileCount + 63) / 64, 1, 1);
        EndGPUComputePass(pass2);
    }

    public void Dispose()
    {
        SelectedTileBuffer.Dispose();
    }
}
