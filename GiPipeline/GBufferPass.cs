using System.Numerics;
using System.Runtime.InteropServices;
using SurfelGI.Core;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.GiPipeline;

[StructLayout(LayoutKind.Sequential, Pack = 16)]
public struct GBufferUniforms
{
    public Matrix4x4 ViewProj;
    public Matrix4x4 Model;
    public Matrix4x4 NormalMat;
    public Vector4 BaseColor;
    public uint HasTexture;
    public float Roughness;
    public float Metalness;
    public float Pad0;
}

public sealed unsafe class GBufferPass : IDisposable
{
    private readonly SdlGpuContext _ctx;

    public GpuTexture NormalTexture { get; }
    public GpuTexture AlbedoTexture { get; }
    public GpuTexture DepthTexture { get; }
    public GpuTexture WhiteFallbackTexture { get; }

    private readonly IntPtr _pipelineCullBack;
    private readonly IntPtr _pipelineDoubleSided;

    public int Width => NormalTexture.Width;
    public int Height => NormalTexture.Height;

    public GBufferPass(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ctx = ctx;

        NormalTexture = new GpuTexture(
            ctx, ctx.Width, ctx.Height,
            GPUTextureFormat.R16G16B16A16Float,
            GPUTextureUsageFlags.ColorTarget | GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Nearest,
            addressMode: GPUSamplerAddressMode.ClampToEdge,
            label: "GBuffer_Normal");

        AlbedoTexture = new GpuTexture(
            ctx, ctx.Width, ctx.Height,
            GPUTextureFormat.R16G16B16A16Float,
            GPUTextureUsageFlags.ColorTarget | GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Nearest,
            addressMode: GPUSamplerAddressMode.ClampToEdge,
            label: "GBuffer_Albedo");

        DepthTexture = new GpuTexture(
            ctx, ctx.Width, ctx.Height,
            GPUTextureFormat.D32Float,
            GPUTextureUsageFlags.DepthStencilTarget | GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Nearest,
            addressMode: GPUSamplerAddressMode.ClampToEdge,
            label: "GBuffer_Depth");

        WhiteFallbackTexture = new GpuTexture(
            ctx, 1, 1,
            GPUTextureFormat.R8G8B8A8UnormSRGB,
            GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Linear,
            addressMode: GPUSamplerAddressMode.Repeat,
            label: "WhiteFallback");
        WhiteFallbackTexture.UploadLayer<byte>([255, 255, 255, 255], 4);

        IntPtr vs = shaders.LoadGraphicsShader("gbuffer.vert", GPUShaderStage.Vertex);
        IntPtr fs = shaders.LoadGraphicsShader("gbuffer.frag", GPUShaderStage.Fragment);
        try
        {
            _pipelineCullBack = CreatePipelineVariant(vs, fs, GPUCullMode.Back);
            _pipelineDoubleSided = CreatePipelineVariant(vs, fs, GPUCullMode.None);
        }
        finally
        {
            ReleaseGPUShader(_ctx.Device, vs);
            ReleaseGPUShader(_ctx.Device, fs);
        }
    }

    private IntPtr CreatePipelineVariant(IntPtr vs, IntPtr fs, GPUCullMode cullMode)
    {
        var vb = new GPUVertexBufferDescription
        {
            Slot = 0,
            Pitch = (uint)sizeof(MeshVertex),
            InputRate = GPUVertexInputRate.Vertex
        };
        GPUVertexAttribute* attrs = stackalloc GPUVertexAttribute[3];
        attrs[0] = new GPUVertexAttribute { Location = 0, BufferSlot = 0, Format = GPUVertexElementFormat.Float3, Offset = 0 };
        attrs[1] = new GPUVertexAttribute { Location = 1, BufferSlot = 0, Format = GPUVertexElementFormat.Float3, Offset = 12 };
        attrs[2] = new GPUVertexAttribute { Location = 2, BufferSlot = 0, Format = GPUVertexElementFormat.Float2, Offset = 24 };

        GPUColorTargetDescription* targets = stackalloc GPUColorTargetDescription[2];
        targets[0] = new GPUColorTargetDescription { Format = GPUTextureFormat.R16G16B16A16Float };
        targets[1] = new GPUColorTargetDescription { Format = GPUTextureFormat.R16G16B16A16Float };

        var info = new GPUGraphicsPipelineCreateInfo
        {
            VertexShader = vs,
            FragmentShader = fs,
            VertexInputState = new GPUVertexInputState
            {
                VertexBufferDescriptions = (IntPtr)(&vb),
                NumVertexBuffers = 1,
                VertexAttributes = (IntPtr)attrs,
                NumVertexAttributes = 3
            },
            PrimitiveType = GPUPrimitiveType.TriangleList,
            RasterizerState = new GPURasterizerState
            {
                FillMode = GPUFillMode.Fill,
                CullMode = cullMode,
                FrontFace = GPUFrontFace.CounterClockwise
            },
            MultisampleState = new GPUMultisampleState { SampleCount = GPUSampleCount.SampleCount1 },
            DepthStencilState = new GPUDepthStencilState
            {
                EnableDepthTest = true,
                EnableDepthWrite = true,
                CompareOp = GPUCompareOp.LessOrEqual
            },
            TargetInfo = new GPUGraphicsPipelineTargetInfo
            {
                ColorTargetDescriptions = (IntPtr)targets,
                NumColorTargets = 2,
                HasDepthStencilTarget = true,
                DepthStencilFormat = GPUTextureFormat.D32Float
            }
        };
        return SdlGpuContext.Check(CreateGPUGraphicsPipeline(_ctx.Device, in info));
    }

    public void Resize(int width, int height)
    {
        NormalTexture.Resize(width, height);
        AlbedoTexture.Resize(width, height);
        DepthTexture.Resize(width, height);
    }

    public void PrepareMaterials(SceneGraph scene)
    {
        foreach (var inst in scene.Meshes)
        {
            foreach (var mat in inst.Materials)
            {
                if (mat.GpuDiffuseTexture != null || mat.DiffuseMap?.Rgba8Data == null)
                    continue;

                var data = mat.DiffuseMap;
                var tex = new GpuTexture(
                    _ctx,
                    data.Width,
                    data.Height,
                    GPUTextureFormat.R8G8B8A8UnormSRGB,
                    GPUTextureUsageFlags.Sampler,
                    filter: GPUFilter.Linear,
                    addressMode: GPUSamplerAddressMode.Repeat,
                    label: data.Name);
                try
                {
                    tex.UploadLayer<byte>(data.Rgba8Data, 4);
                    mat.GpuDiffuseTexture = tex;
                }
                catch
                {
                    tex.Dispose();
                    throw;
                }
            }
        }
    }

    public void Execute(IntPtr command, SceneGraph scene, Camera camera)
    {
        PrepareMaterials(scene);

        GPUColorTargetInfo* colorTargets = stackalloc GPUColorTargetInfo[2];
        colorTargets[0] = new GPUColorTargetInfo
        {
            Texture = NormalTexture.Handle,
            LoadOp = GPULoadOp.Clear,
            StoreOp = GPUStoreOp.Store,
            ClearColor = new FColor { R = 0.5f, G = 0.5f, B = 1.0f, A = 1.0f }
        };
        colorTargets[1] = new GPUColorTargetInfo
        {
            Texture = AlbedoTexture.Handle,
            LoadOp = GPULoadOp.Clear,
            StoreOp = GPUStoreOp.Store,
            ClearColor = new FColor { R = 0f, G = 0f, B = 0f, A = 1.0f }
        };
        var depthTarget = new GPUDepthStencilTargetInfo
        {
            Texture = DepthTexture.Handle,
            LoadOp = GPULoadOp.Clear,
            StoreOp = GPUStoreOp.Store,
            StencilLoadOp = GPULoadOp.DontCare,
            StencilStoreOp = GPUStoreOp.DontCare,
            ClearDepth = 1.0f
        };

        IntPtr pass = SdlGpuContext.Check(BeginGPURenderPass(command, (IntPtr)colorTargets, 2, in depthTarget));

        foreach (var inst in scene.Meshes)
        {
            if (!inst.Visible || inst.GpuBuffers == null)
                continue;

            Matrix4x4.Invert(inst.WorldMatrix, out Matrix4x4 invWorld);
            Matrix4x4 normalMat = Matrix4x4.Transpose(invWorld);

            GPUBufferBinding vb = new() { Buffer = inst.GpuBuffers.VertexBuffer.Handle };
            GPUBufferBinding ib = new() { Buffer = inst.GpuBuffers.IndexBuffer.Handle };
            BindGPUVertexBuffers(pass, 0, [vb], 1);
            BindGPUIndexBuffer(pass, in ib, GPUIndexElementSize.IndexElementSize32Bit);

            foreach (var grp in inst.Mesh.Groups)
            {
                if (grp.IndexCount <= 0) continue;
                var mat = grp.MaterialIndex < inst.Materials.Count ? inst.Materials[grp.MaterialIndex] : new MaterialData();
                var tex = mat.GpuDiffuseTexture ?? WhiteFallbackTexture;

                var uData = new GBufferUniforms
                {
                    ViewProj = camera.ViewProjectionMatrix,
                    Model = inst.WorldMatrix,
                    NormalMat = normalMat,
                    BaseColor = new Vector4(mat.BaseColorLinear, 1.0f),
                    HasTexture = mat.GpuDiffuseTexture != null ? 1u : 0u,
                    Roughness = mat.Roughness,
                    Metalness = mat.Metalness
                };

                BindGPUGraphicsPipeline(pass, mat.DoubleSided ? _pipelineDoubleSided : _pipelineCullBack);
                ShaderManager.PushVertexUniform(command, in uData);
                ShaderManager.PushFragmentUniform(command, in uData);
                BindGPUFragmentSamplers(pass, 0, [tex.Binding], 1);
                DrawGPUIndexedPrimitives(pass, (uint)grp.IndexCount, 1, (uint)grp.StartIndex, 0, 0);
            }
        }

        EndGPURenderPass(pass);
    }

    public void Dispose()
    {
        ReleaseGPUGraphicsPipeline(_ctx.Device, _pipelineCullBack);
        ReleaseGPUGraphicsPipeline(_ctx.Device, _pipelineDoubleSided);
        WhiteFallbackTexture.Dispose();
        DepthTexture.Dispose();
        AlbedoTexture.Dispose();
        NormalTexture.Dispose();
    }
}
