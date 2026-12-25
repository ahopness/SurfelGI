using System.Numerics;
using SurfelGI.Core;
using SurfelGI.GiPipeline;
using static SDL3.SDL;

namespace SurfelGI.Debug;

public static unsafe class SurfelResolveValidation
{
    public static void Run(SdlGpuContext ctx, ShaderManager shaders)
    {
        const int count = 160;
        const int usefulSid = count - 1;
        using var depth = new GpuTexture(ctx, 1, 1, GPUTextureFormat.D32Float,
            GPUTextureUsageFlags.DepthStencilTarget | GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Nearest, addressMode: GPUSamplerAddressMode.ClampToEdge);
        using var normal = new GpuTexture(ctx, 1, 1, GPUTextureFormat.R16G16B16A16Float,
            GPUTextureUsageFlags.ColorTarget | GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Nearest, addressMode: GPUSamplerAddressMode.ClampToEdge);
        using var output = new GpuTexture(ctx, 1, 1, GPUTextureFormat.R16G16B16A16Float,
            GPUTextureUsageFlags.ComputeStorageWrite | GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Nearest, addressMode: GPUSamplerAddressMode.ClampToEdge);

        var roUsage = GPUBufferUsageFlags.ComputeStorageRead;
        var rwUsage = GPUBufferUsageFlags.ComputeStorageRead | GPUBufferUsageFlags.ComputeStorageWrite;

        var surfels = new SurfelPacked[count];
        var history = new SurfelMoments[count * 2];
        for (int i = 0; i < count; i++)
        {
            surfels[i] = new SurfelPacked { PosB = new Vector4(0, 0, 0.5f, 0), Normal = -Vector3.UnitZ };
            history[i].Irradiance = history[i + count].Irradiance = new Vector4(0.25f, 0.5f, 1, 32);
        }
        surfels[usefulSid].Normal = Vector3.UnitZ;

        using var surfelBuffer = new GpuBuffer<SurfelPacked>(ctx, surfels, roUsage);
        using var moments = new GpuBuffer<SurfelMoments>(ctx, history, roUsage);
        using var grid = new GpuBuffer<int>(ctx, Constants.OFFSETS_AND_LIST_START + count, roUsage);
        using var touched = new GpuBuffer<int>(ctx, count, rwUsage);
        using var radialDepth = new GpuBuffer<Vector4>(ctx,
            count * Constants.SURFEL_DEPTH_TEXELS * Constants.SURFEL_DEPTH_TEXELS, roUsage);

        int half = Constants.SURFEL_CS / 2;
        int cell = half + half * Constants.SURFEL_CS + (half + 2) * Constants.SURFEL_CS * Constants.SURFEL_CS;
        grid.Upload(new[] { 0, count }, (uint)cell);

        IntPtr pipeline = shaders.GetOrCreateComputePipeline("surfel_resolve.comp");

        foreach (int slot in new[] { 0, 31, 32, 63, 64, 127, 128, count - 1 })
        foreach (uint bank in new[] { 0u, (uint)count })
        {
            int[] list = Enumerable.Range(0, count).ToArray();
            (list[slot], list[usefulSid]) = (list[usefulSid], list[slot]);
            grid.Upload(list, (uint)Constants.OFFSETS_AND_LIST_START);
            touched.Upload(new int[count]);

            var uData = new ResolveUniforms
            {
                ProjInv = Matrix4x4.Identity,
                CamWorld = Matrix4x4.Identity,
                Width = 1,
                Height = 1,
                Frame = 64,
                ResolveOffset = bank
            };

            IntPtr cmd = SdlGpuContext.Check(AcquireGPUCommandBuffer(ctx.Device));

            var colorTarget = new GPUColorTargetInfo
            {
                Texture = normal.Handle,
                LoadOp = GPULoadOp.Clear,
                StoreOp = GPUStoreOp.Store,
                ClearColor = new FColor { R = 0.5f, G = 0.5f, B = 1f, A = 1f }
            };
            var depthTarget = new GPUDepthStencilTargetInfo
            {
                Texture = depth.Handle,
                LoadOp = GPULoadOp.Clear,
                StoreOp = GPUStoreOp.Store,
                StencilLoadOp = GPULoadOp.DontCare,
                StencilStoreOp = GPUStoreOp.DontCare,
                ClearDepth = 0.5f
            };
            IntPtr renderPass = SdlGpuContext.Check(BeginGPURenderPass(cmd, (IntPtr)(&colorTarget), 1, in depthTarget));
            EndGPURenderPass(renderPass);

            GPUStorageTextureReadWriteBinding[] rwTex = [output.AsReadWriteBinding()];
            GPUStorageBufferReadWriteBinding[] rwBuf = [touched.AsReadWriteBinding()];
            IntPtr cPass = SdlGpuContext.Check(BeginGPUComputePass(cmd, rwTex, 1, rwBuf, 1));
            BindGPUComputePipeline(cPass, pipeline);
            BindGPUComputeSamplers(cPass, 0, [depth.Binding, normal.Binding], 2);
            BindGPUComputeStorageBuffers(cPass, 0, [surfelBuffer.Handle, moments.Handle, grid.Handle, radialDepth.Handle], 4);
            ShaderManager.PushComputeUniform(cmd, in uData);
            DispatchGPUCompute(cPass, 1, 1, 1);
            EndGPUComputePass(cPass);

            SdlGpuContext.Check(SubmitGPUCommandBuffer(cmd));
            ctx.WaitIdle();

            var result = FrameCapture.ReadBuffer(ctx, touched);
            if (result[usefulSid] <= 0 || result.Take(usefulSid).Any(v => v != 0))
                throw new InvalidOperationException($"Resolve lost the only contributing surfel at cell slot {slot}, moments bank {bank}.");
        }
        Console.WriteLine("[Resolve] GPU checks passed: crowded cell permutations across lookup limits, both moments banks.");
    }
}
