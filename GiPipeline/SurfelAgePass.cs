using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Core;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct AgeUniforms
{
    public Vector4 PrevCamPos;
    public Vector4 PrevGridOrigin;
}

public sealed class SurfelAgePass : IDisposable
{
    private readonly IntPtr _pipeline;

    public SurfelAgePass(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ = ctx;
        _pipeline = shaders.GetOrCreateComputePipeline("surfel_age.comp");
    }

    public void Run(
        IntPtr command,
        SurfelPool pool,
        SurfelHashGrid grid,
        Vector3 prevCameraPos,
        GpuBuffer<uint> indirectArgs)
    {
        Vector3 prevGridOrigin = Constants.SnapToSurfelGridOrigin(prevCameraPos);
        var uData = new AgeUniforms
        {
            PrevCamPos = new Vector4(prevCameraPos, 1f),
            PrevGridOrigin = new Vector4(prevGridOrigin, 1f)
        };

        GPUStorageBufferReadWriteBinding[] rw =
        [
            pool.SurfelBuffer.AsReadWriteBinding(),
            pool.PoolBuffer.AsReadWriteBinding(),
            pool.PoolAllocAtomicBuffer.AsReadWriteBinding(),
            pool.PoolMaxAtomicBuffer.AsReadWriteBinding(),
            pool.TouchedAtomicBuffer.AsReadWriteBinding()
        ];

        IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rw, (uint)rw.Length));
        BindGPUComputePipeline(pass, _pipeline);
        BindGPUComputeStorageBuffers(pass, 0, [grid.OffsetsAndListBuffer.Handle], 1);
        ShaderManager.PushComputeUniform(command, in uData);
        DispatchGPUComputeIndirect(pass, indirectArgs.Handle, 0);
        EndGPUComputePass(pass);
    }

    public void Dispose() { }
}
