using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Core;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct GridUniforms
{
    public Vector4 CamPos;
    public Vector4 GridOrigin;
    public int TotalCells;
    public int Segments;
    public int ListCapacity;
    public int Pad0;
}

public sealed class SurfelHashGrid : IDisposable
{
    private const int WorkgroupSize = 512;
    private const int SegmentSize = WorkgroupSize * 2;

    public GpuBuffer<int> OffsetsAndListBuffer { get; }
    public GpuBuffer<int> SegmentSumBuffer { get; }
    private readonly int _segments;

    private readonly IntPtr _clearPipeline;
    private readonly IntPtr _countPipeline;
    private readonly IntPtr _scanSegPipeline;
    private readonly IntPtr _collectSegPipeline;
    private readonly IntPtr _segPrefixPipeline;
    private readonly IntPtr _mergePipeline;
    private readonly IntPtr _slotPipeline;

    public SurfelHashGrid(SdlGpuContext ctx, ShaderManager shaders)
    {
        int headerSize = Constants.TOTAL_CELLS + 1;
        int listSize = (Constants.TOTAL_CELLS + 1) * Constants.MAX_SURFELS_PER_CELL;
        int needed = headerSize + listSize;

        var rwUsage = GPUBufferUsageFlags.ComputeStorageRead | GPUBufferUsageFlags.ComputeStorageWrite;
        OffsetsAndListBuffer = new GpuBuffer<int>(ctx, needed, rwUsage, "OffsetsAndList");
        _segments = Math.Max(1, (int)Math.Ceiling((Constants.TOTAL_CELLS + 1.0) / SegmentSize));
        SegmentSumBuffer = new GpuBuffer<int>(ctx, _segments, rwUsage, "SegmentSums");

        _clearPipeline = shaders.GetOrCreateComputePipeline("surfel_grid_clear.comp");
        _countPipeline = shaders.GetOrCreateComputePipeline("surfel_grid_count.comp");
        _scanSegPipeline = shaders.GetOrCreateComputePipeline("surfel_grid_scan_seg.comp");
        _collectSegPipeline = shaders.GetOrCreateComputePipeline("surfel_grid_collect_seg.comp");
        _segPrefixPipeline = shaders.GetOrCreateComputePipeline("surfel_grid_seg_prefix.comp");
        _mergePipeline = shaders.GetOrCreateComputePipeline("surfel_grid_merge.comp");
        _slotPipeline = shaders.GetOrCreateComputePipeline("surfel_grid_slot.comp");
    }

    public void Build(IntPtr command, SurfelPool pool, Camera camera, GpuBuffer<uint>? indirectArgs = null)
    {
        Vector3 gridOrigin = Constants.SnapToSurfelGridOrigin(camera.Position);
        var uData = new GridUniforms
        {
            CamPos = new Vector4(camera.Position, 1f),
            GridOrigin = new Vector4(gridOrigin, 1f),
            TotalCells = Constants.TOTAL_CELLS,
            Segments = _segments,
            ListCapacity = OffsetsAndListBuffer.Count
        };

        uint clearGroups = (uint)((Constants.TOTAL_CELLS + 1 + 255) / 256);
        uint surfelGroups = (uint)((pool.Capacity + 63) / 64);
        uint collectGroups = (uint)((_segments + 63) / 64);

        GPUStorageBufferReadWriteBinding[] rwList = [OffsetsAndListBuffer.AsReadWriteBinding()];
        GPUStorageBufferReadWriteBinding[] rwSeg = [SegmentSumBuffer.AsReadWriteBinding()];
        IntPtr[] roSurfelsAndMax = [pool.SurfelBuffer.Handle, pool.PoolMaxAtomicBuffer.Handle];

        // Each stage gets its own compute pass so SDL_GPU inserts proper barriers between writes and reads.
        // 1. Clear
        {
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwList, 1));
            BindGPUComputePipeline(pass, _clearPipeline);
            ShaderManager.PushComputeUniform(command, in uData);
            DispatchGPUCompute(pass, clearGroups, 1, 1);
            EndGPUComputePass(pass);
        }

        // 2. Count
        {
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwList, 1));
            BindGPUComputePipeline(pass, _countPipeline);
            BindGPUComputeStorageBuffers(pass, 0, roSurfelsAndMax, 2);
            ShaderManager.PushComputeUniform(command, in uData);
            if (indirectArgs != null)
                DispatchGPUComputeIndirect(pass, indirectArgs.Handle, 0);
            else
                DispatchGPUCompute(pass, surfelGroups, 1, 1);
            EndGPUComputePass(pass);
        }

        // 3. Scan segments
        {
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwList, 1));
            BindGPUComputePipeline(pass, _scanSegPipeline);
            ShaderManager.PushComputeUniform(command, in uData);
            DispatchGPUCompute(pass, (uint)_segments, 1, 1);
            EndGPUComputePass(pass);
        }

        // 4. Collect segment sums
        {
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwSeg, 1));
            BindGPUComputePipeline(pass, _collectSegPipeline);
            BindGPUComputeStorageBuffers(pass, 0, [OffsetsAndListBuffer.Handle], 1);
            ShaderManager.PushComputeUniform(command, in uData);
            DispatchGPUCompute(pass, collectGroups, 1, 1);
            EndGPUComputePass(pass);
        }

        // 5. Prefix sum over segment sums
        {
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwSeg, 1));
            BindGPUComputePipeline(pass, _segPrefixPipeline);
            ShaderManager.PushComputeUniform(command, in uData);
            DispatchGPUCompute(pass, 1, 1, 1);
            EndGPUComputePass(pass);
        }

        // 6. Merge segment sums back into offsets
        {
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwList, 1));
            BindGPUComputePipeline(pass, _mergePipeline);
            BindGPUComputeStorageBuffers(pass, 0, [SegmentSumBuffer.Handle], 1);
            ShaderManager.PushComputeUniform(command, in uData);
            DispatchGPUCompute(pass, clearGroups, 1, 1);
            EndGPUComputePass(pass);
        }

        // 7. Slot surfels into flat list
        {
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rwList, 1));
            BindGPUComputePipeline(pass, _slotPipeline);
            BindGPUComputeStorageBuffers(pass, 0, roSurfelsAndMax, 2);
            ShaderManager.PushComputeUniform(command, in uData);
            if (indirectArgs != null)
                DispatchGPUComputeIndirect(pass, indirectArgs.Handle, 0);
            else
                DispatchGPUCompute(pass, surfelGroups, 1, 1);
            EndGPUComputePass(pass);
        }
    }

    public void Dispose()
    {
        SegmentSumBuffer.Dispose();
        OffsetsAndListBuffer.Dispose();
    }
}
