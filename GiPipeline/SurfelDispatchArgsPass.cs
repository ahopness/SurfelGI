using SurfelGI.Core;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

public sealed class SurfelDispatchArgsPass : IDisposable
{
    public GpuBuffer<uint> IndirectArgsBuffer { get; }
    private readonly IntPtr _pipeline;

    public SurfelDispatchArgsPass(SdlGpuContext ctx, ShaderManager shaders, string label = "SurfelDispatchArgs")
    {
        IndirectArgsBuffer = new GpuBuffer<uint>(
            ctx,
            new uint[] { 1, 1, 1 },
            GPUBufferUsageFlags.ComputeStorageWrite | GPUBufferUsageFlags.Indirect,
            label);
        _pipeline = shaders.GetOrCreateComputePipeline("surfel_dispatch_args.comp");
    }

    public void Run(IntPtr command, SurfelPool pool)
    {
        GPUStorageBufferReadWriteBinding[] rw =
        [
            IndirectArgsBuffer.AsReadWriteBinding()
        ];
        IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rw, (uint)rw.Length));
        BindGPUComputePipeline(pass, _pipeline);
        BindGPUComputeStorageBuffers(pass, 0, [pool.PoolMaxAtomicBuffer.Handle], 1);
        DispatchGPUCompute(pass, 1, 1, 1);
        EndGPUComputePass(pass);
    }

    public void Dispose()
    {
        IndirectArgsBuffer.Dispose();
    }
}
