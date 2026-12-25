using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Bvh;
using SurfelGI.Core;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct IntegrateUniforms
{
    public Vector4 LightDir;
    public Vector4 LightColor;
    public Vector4 CamPos;
    public Vector4 GridOrigin;
    public Vector4 OccParams;
    public uint Frame;
    public uint ReadOffset;
    public uint WriteOffset;
    public uint BaseSampleCount;
    public float AlbedoBoost;
    public float GiFromDirect;
    public float GiFromIndirect;
    public float EnvIntensity;
    public float EnvLod;
    public float Pad0;
    public float Pad1;
    public float Pad2;
}

public sealed class SurfelIntegratePass : IDisposable
{
    private readonly SdlGpuContext _ctx;
    private readonly GpuTexture _blueNoiseTex;
    private readonly IntPtr _pipeline;

    public SurfelIntegratePass(SdlGpuContext ctx, ShaderManager shaders, GpuTexture blueNoiseTex)
    {
        _ctx = ctx;
        _blueNoiseTex = blueNoiseTex;
        _pipeline = shaders.GetOrCreateComputePipeline("surfel_integrate.comp");
    }

    public void Run(
        IntPtr command,
        SurfelPool pool,
        SceneBvhBundle bvh,
        SurfelHashGrid grid,
        Camera camera,
        DirectionalLightData dirLight,
        GpuTexture envTex,
        GiTransportSettings transport,
        OcclusionSettings occlusion,
        GpuBuffer<uint> indirectArgs)
    {
        var (readOffset, writeOffset) = pool.GetOffsets();
        Vector3 lightDir = dirLight.GetLightDirectionToSource();
        Vector3 lightColor = dirLight.Color * dirLight.Intensity;
        Vector3 gridOrigin = Constants.SnapToSurfelGridOrigin(camera.Position);

        var uData = new IntegrateUniforms
        {
            LightDir = new Vector4(lightDir, 0f),
            LightColor = new Vector4(lightColor, 1f),
            CamPos = new Vector4(camera.Position, 1f),
            GridOrigin = new Vector4(gridOrigin, 1f),
            OccParams = occlusion.ToVector4(),
            Frame = _ctx.FrameIndex,
            ReadOffset = readOffset,
            WriteOffset = writeOffset,
            BaseSampleCount = (uint)Math.Max(1, transport.BaseSampleCount),
            AlbedoBoost = MathF.Max(0f, transport.AlbedoBoost),
            GiFromDirect = MathF.Max(0f, transport.GiFromDirect),
            GiFromIndirect = MathF.Max(0f, transport.GiFromIndirect),
            EnvIntensity = MathF.Max(0f, transport.EnvIntensity),
            EnvLod = MathF.Max(0f, transport.EnvLod),
            Pad0 = transport.StaggerUpdates ? 1f : 0f
        };

        GPUTextureSamplerBinding[] samplers =
        [
            bvh.DiffuseArrayTex.Binding,
            envTex.Binding,
            _blueNoiseTex.Binding
        ];
        IntPtr[] ro =
        [
            bvh.BvhBuffer.Handle,
            bvh.PositionBuffer.Handle,
            bvh.IndexBuffer.Handle,
            bvh.AttributeBuffer.Handle,
            pool.SurfelBuffer.Handle,
            grid.OffsetsAndListBuffer.Handle
        ];
        GPUStorageBufferReadWriteBinding[] rw =
        [
            pool.MomentsBuffer.AsReadWriteBinding(),
            pool.TouchedAtomicBuffer.AsReadWriteBinding(),
            pool.GuidingBuffer.AsReadWriteBinding(),
            pool.SurfelDepthBuffer.AsReadWriteBinding()
        ];

        IntPtr pass = SdlGpuContext.Check(BeginGPUComputePass(command, null, 0, rw, (uint)rw.Length));
        BindGPUComputePipeline(pass, _pipeline);
        BindGPUComputeSamplers(pass, 0, samplers, (uint)samplers.Length);
        BindGPUComputeStorageBuffers(pass, 0, ro, (uint)ro.Length);
        ShaderManager.PushComputeUniform(command, in uData);
        DispatchGPUComputeIndirect(pass, indirectArgs.Handle, 0);
        EndGPUComputePass(pass);
    }

    public void Dispose() { }
}
