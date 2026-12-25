using SurfelGI.Core;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

public sealed unsafe class SurfelPreparePass : IDisposable
{
    private readonly GpuBuffer<int> _spawnCounterAtomic;
    private readonly GpuBuffer<int> _retiredCounterAtomic;

    private readonly IntPtr _initPipeline;
    private readonly IntPtr _resetPipeline;
    private bool _isInitialized;
    private int _currentCapacity;

    public GpuBuffer<int> SpawnCounterAtomic => _spawnCounterAtomic;
    public GpuBuffer<int> RetiredCounterAtomic => _retiredCounterAtomic;

    public SurfelPreparePass(SdlGpuContext ctx, ShaderManager shaders)
    {
        var rwUsage = GPUBufferUsageFlags.ComputeStorageRead | GPUBufferUsageFlags.ComputeStorageWrite;
        _spawnCounterAtomic = new GpuBuffer<int>(ctx, new[] { 0 }, rwUsage, "SpawnCounterAtomic");
        _retiredCounterAtomic = new GpuBuffer<int>(ctx, new[] { 0 }, rwUsage, "RetiredCounterAtomic");

        _initPipeline = shaders.GetOrCreateComputePipeline("surfel_prepare_init.comp");
        _resetPipeline = shaders.GetOrCreateComputePipeline("surfel_prepare_reset.comp");
    }

    public void Run(IntPtr command, SurfelPool pool, bool forceClear = false)
    {
        int capacity = pool.Capacity;

        if (!_isInitialized || _currentCapacity != capacity || forceClear)
        {
            GPUStorageBufferReadWriteBinding[] rw =
            [
                pool.SurfelBuffer.AsReadWriteBinding(),
                pool.PoolBuffer.AsReadWriteBinding(),
                pool.PoolAllocAtomicBuffer.AsReadWriteBinding(),
                pool.PoolMaxAtomicBuffer.AsReadWriteBinding(),
                _spawnCounterAtomic.AsReadWriteBinding(),
                _retiredCounterAtomic.AsReadWriteBinding()
            ];
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rw, (uint)rw.Length));
            BindGPUComputePipeline(pass, _initPipeline);
            DispatchGPUCompute(pass, (uint)((capacity + 63) / 64), 1, 1);
            EndGPUComputePass(pass);

            _isInitialized = true;
            _currentCapacity = capacity;
        }
        else
        {
            GPUStorageBufferReadWriteBinding[] rw =
            [
                _spawnCounterAtomic.AsReadWriteBinding(),
                _retiredCounterAtomic.AsReadWriteBinding()
            ];
            IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rw, (uint)rw.Length));
            BindGPUComputePipeline(pass, _resetPipeline);
            DispatchGPUCompute(pass, 1, 1, 1);
            EndGPUComputePass(pass);
        }
    }

    public void Dispose()
    {
        _spawnCounterAtomic.Dispose();
        _retiredCounterAtomic.Dispose();
    }
}
