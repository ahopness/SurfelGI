using System.Numerics;
using ImGuiNET;
using SDL3;
using SurfelGI.Core;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.Debug;

public sealed unsafe class ImGuiController : IDisposable
{
    private readonly SdlGpuContext _ctx;
    private IntPtr _imguiContext;
    private IntPtr _pipeline;
    private GpuTexture? _fontTexture;

    private IntPtr _vertexBuffer;
    private IntPtr _vertexTransferBuffer;
    private uint _vertexBufferSize;

    private IntPtr _indexBuffer;
    private IntPtr _indexTransferBuffer;
    private uint _indexBufferSize;

    // Scene state
    public int SelectedSceneIndex = 4; // Sponza (Heavy) default
    public Action<int>? OnSceneSelected;
    public Action? OnResetSurfels;

    // Telemetry
    public float Fps;
    public float FrameTimeMs;
    public int TriangleCount;
    public int BvhNodeCount;

    private static readonly string[] SceneLabels = ScenePresets.All.Select(p => p.Label).ToArray();

    private static readonly string[] GiModeLabels =
    {
        "Combined",
        "Direct Only",
        "Indirect Only"
    };

    private static readonly string[] DebugModeLabels =
    {
        "Off",
        "Surfels",
        "Irradiance",
        "Heatmap",
        "Cascades",
        "Cell Hash",
        "Grid Coords",
        "World Pos",
        "Depth",
        "Normals",
        "Albedo",
        "Coverage",
        "SLG Grid",
        "Spawn / Despawn",
        "Radial Occlusion",
        "Radial Depth Tile",
        "Variance",
        "Albedo BVH",
        "Albedo Match"
    };

    public ImGuiController(SdlGpuContext ctx, ShaderManager shaders)
    {
        _ctx = ctx;
        _imguiContext = ImGui.CreateContext();
        ImGui.SetCurrentContext(_imguiContext);

        var io = ImGui.GetIO();
        io.NativePtr->IniFilename = null;
        io.BackendFlags |= ImGuiBackendFlags.RendererHasVtxOffset;
        ImGui.StyleColorsDark();

        CreateDeviceObjects(shaders);
    }

    private void CreateDeviceObjects(ShaderManager shaders)
    {
        var io = ImGui.GetIO();
        io.Fonts.GetTexDataAsRGBA32(out byte* pixels, out int width, out int height, out int bytesPerPixel);

        var byteSpan = new ReadOnlySpan<byte>(pixels, width * height * bytesPerPixel);
        _fontTexture = new GpuTexture(
            _ctx,
            width,
            height,
            GPUTextureFormat.R8G8B8A8Unorm,
            GPUTextureUsageFlags.Sampler,
            filter: GPUFilter.Linear,
            addressMode: GPUSamplerAddressMode.ClampToEdge,
            label: "ImGui_Font");
        _fontTexture.UploadLayer<byte>(byteSpan, bytesPerPixel);
        io.Fonts.SetTexID(_fontTexture.Handle);

        IntPtr vs = shaders.LoadGraphicsShader("imgui.vert", GPUShaderStage.Vertex);
        IntPtr fs = shaders.LoadGraphicsShader("imgui.frag", GPUShaderStage.Fragment);
        try
        {
            var vbDesc = new GPUVertexBufferDescription
            {
                Slot = 0,
                Pitch = (uint)sizeof(ImDrawVert),
                InputRate = GPUVertexInputRate.Vertex
            };

            GPUVertexAttribute* attrs = stackalloc GPUVertexAttribute[3];
            attrs[0] = new GPUVertexAttribute { Location = 0, BufferSlot = 0, Format = GPUVertexElementFormat.Float2, Offset = 0 };
            attrs[1] = new GPUVertexAttribute { Location = 1, BufferSlot = 0, Format = GPUVertexElementFormat.Float2, Offset = 8 };
            attrs[2] = new GPUVertexAttribute { Location = 2, BufferSlot = 0, Format = GPUVertexElementFormat.Ubyte4Norm, Offset = 16 };

            var targetDesc = new GPUColorTargetDescription
            {
                Format = _ctx.SwapchainFormat,
                BlendState = new GPUColorTargetBlendState
                {
                    EnableBlend = true,
                    SrcColorBlendFactor = GPUBlendFactor.SrcAlpha,
                    DstColorBlendFactor = GPUBlendFactor.OneMinusSrcAlpha,
                    ColorBlendOp = GPUBlendOp.Add,
                    SrcAlphaBlendFactor = GPUBlendFactor.One,
                    DstAlphaBlendFactor = GPUBlendFactor.OneMinusSrcAlpha,
                    AlphaBlendOp = GPUBlendOp.Add,
                    ColorWriteMask = GPUColorComponentFlags.R | GPUColorComponentFlags.G |
                                     GPUColorComponentFlags.B | GPUColorComponentFlags.A
                }
            };

            var info = new GPUGraphicsPipelineCreateInfo
            {
                VertexShader = vs,
                FragmentShader = fs,
                VertexInputState = new GPUVertexInputState
                {
                    VertexBufferDescriptions = (IntPtr)(&vbDesc),
                    NumVertexBuffers = 1,
                    VertexAttributes = (IntPtr)attrs,
                    NumVertexAttributes = 3
                },
                PrimitiveType = GPUPrimitiveType.TriangleList,
                RasterizerState = new GPURasterizerState
                {
                    FillMode = GPUFillMode.Fill,
                    CullMode = GPUCullMode.None,
                    FrontFace = GPUFrontFace.CounterClockwise
                },
                MultisampleState = new GPUMultisampleState { SampleCount = GPUSampleCount.SampleCount1 },
                DepthStencilState = new GPUDepthStencilState
                {
                    EnableDepthTest = false,
                    EnableDepthWrite = false
                },
                TargetInfo = new GPUGraphicsPipelineTargetInfo
                {
                    ColorTargetDescriptions = (IntPtr)(&targetDesc),
                    NumColorTargets = 1,
                    HasDepthStencilTarget = false
                }
            };
            _pipeline = SdlGpuContext.Check(CreateGPUGraphicsPipeline(_ctx.Device, in info));
        }
        finally
        {
            ReleaseGPUShader(_ctx.Device, vs);
            ReleaseGPUShader(_ctx.Device, fs);
        }
    }

    public bool WantsCaptureMouse
    {
        get
        {
            ImGui.SetCurrentContext(_imguiContext);
            return ImGui.GetIO().WantCaptureMouse;
        }
    }

    public bool WantsCaptureKeyboard
    {
        get
        {
            ImGui.SetCurrentContext(_imguiContext);
            return ImGui.GetIO().WantCaptureKeyboard;
        }
    }

    public void ProcessEvent(in SDL.Event e)
    {
        ImGui.SetCurrentContext(_imguiContext);
        var io = ImGui.GetIO();
        var eventType = (SDL.EventType)e.Type;

        switch (eventType)
        {
            case SDL.EventType.MouseMotion:
                io.AddMousePosEvent(e.Motion.X, e.Motion.Y);
                break;
            case SDL.EventType.MouseButtonDown:
            case SDL.EventType.MouseButtonUp:
                int button = e.Button.Button switch
                {
                    1 => 0, // Left
                    3 => 1, // Right
                    2 => 2, // Middle
                    _ => -1
                };
                if (button >= 0)
                    io.AddMouseButtonEvent(button, eventType == SDL.EventType.MouseButtonDown);
                break;
            case SDL.EventType.MouseWheel:
                io.AddMouseWheelEvent(e.Wheel.X, e.Wheel.Y);
                break;
        }
    }

    public void UpdateInput(float dt, int width, int height, Vector2 mousePos, bool leftDown, bool rightDown, float wheelDelta)
    {
        ImGui.SetCurrentContext(_imguiContext);
        var io = ImGui.GetIO();
        io.DisplaySize = new Vector2(width, height);
        io.DeltaTime = dt > 0f ? dt : (1f / 60f);
        io.AddMousePosEvent(mousePos.X, mousePos.Y);
        io.AddMouseButtonEvent(0, leftDown);
        io.AddMouseButtonEvent(1, rightDown);
        if (wheelDelta != 0f)
            io.AddMouseWheelEvent(0f, wheelDelta);
    }

    public void BeginFrame(float dt, int width, int height)
    {
        ImGui.SetCurrentContext(_imguiContext);
        var io = ImGui.GetIO();
        io.DisplaySize = new Vector2(width, height);
        io.DeltaTime = dt > 0f ? dt : (1f / 60f);
    }

    public void BuildUi(
        LightingController lighting,
        GiTransportSettings gi,
        OcclusionSettings occlusion,
        SurfelScreenDebugPass debugPass)
    {
        ImGui.SetCurrentContext(_imguiContext);
        ImGui.NewFrame();

        ImGui.SetNextWindowPos(new Vector2(12, 12), ImGuiCond.FirstUseEver);
        ImGui.SetNextWindowSize(new Vector2(360, 680), ImGuiCond.FirstUseEver);

        if (ImGui.Begin("Surfel GI Controls"))
        {
            ImGui.Text($"FPS: {Fps:F1} ({FrameTimeMs:F2} ms)");
            ImGui.Text($"Triangles: {TriangleCount:N0} | BVH Nodes: {BvhNodeCount:N0}");
            ImGui.Separator();

            if (ImGui.CollapsingHeader("Scene", ImGuiTreeNodeFlags.DefaultOpen))
            {
                if (ImGui.Combo("Preset", ref SelectedSceneIndex, SceneLabels, SceneLabels.Length))
                    OnSceneSelected?.Invoke(SelectedSceneIndex);
                if (ImGui.Button("Reset Surfels"))
                    OnResetSurfels?.Invoke();
            }

            if (ImGui.CollapsingHeader("Light", ImGuiTreeNodeFlags.DefaultOpen))
            {
                bool changed = false;
                changed |= ImGui.SliderFloat("Sun Azimuth", ref lighting.Config.AzimuthDeg, -180f, 180f);
                changed |= ImGui.SliderFloat("Sun Elevation", ref lighting.Config.ElevationDeg, 5f, 89f);
                changed |= ImGui.SliderFloat("Sun Intensity", ref lighting.Config.Intensity, 0f, 30f);
                ImGui.Checkbox("Animate Sun", ref lighting.Config.Animate);
                ImGui.SliderFloat("Sun Speed", ref lighting.Config.Speed, 0.05f, 3f);
                if (changed)
                    lighting.UpdateLightFromAngles();
            }

            if (ImGui.CollapsingHeader("GI", ImGuiTreeNodeFlags.DefaultOpen))
            {
                int giMode = (int)gi.Mode;
                if (ImGui.Combo("Output Mode", ref giMode, GiModeLabels, GiModeLabels.Length))
                    gi.Mode = (GiOutputMode)giMode;

                ImGui.Checkbox("Half resolution GI", ref gi.HalfResolutionGi);
                ImGui.Checkbox("Stagger settled updates", ref gi.StaggerUpdates);
                ImGui.SliderFloat("Exposure", ref gi.Exposure, 0.05f, 8f);
                ImGui.SliderFloat("Indirect Scale", ref gi.IndirectIntensity, 0f, 5f);
                ImGui.SliderFloat("GI From Direct", ref gi.GiFromDirect, 0f, 5f);
                ImGui.SliderFloat("GI From Indirect", ref gi.GiFromIndirect, 0f, 5f);
                ImGui.SliderFloat("Albedo Boost", ref gi.AlbedoBoost, 0.1f, 3f);
            }

            if (ImGui.CollapsingHeader("Integrator", ImGuiTreeNodeFlags.DefaultOpen))
            {
                ImGui.SliderInt("Base Ray Count", ref gi.BaseSampleCount, 1, 32);
                ImGui.SliderFloat("Env Intensity", ref gi.EnvIntensity, 0f, 5f);
                ImGui.SliderFloat("Env Mip LOD", ref gi.EnvLod, 0f, 8f);
            }

            if (ImGui.CollapsingHeader("Occlusion", ImGuiTreeNodeFlags.DefaultOpen))
            {
                ImGui.SliderFloat("Shadow Strength", ref occlusion.ShadowStrength, 0f, 3f);
                ImGui.SliderFloat("Bleed Reduction", ref occlusion.BleedReduction, 0f, 1f);
                ImGui.SliderFloat("Grazing Bias", ref occlusion.GrazingBiasScale, 0f, 1f);
                ImGui.SliderFloat("Variance Bleed", ref occlusion.VarianceBleedScale, 0f, 2f);
            }

            if (ImGui.CollapsingHeader("Debug", ImGuiTreeNodeFlags.DefaultOpen))
            {
                int dbgMode = (int)debugPass.Mode;
                if (ImGui.Combo("Debug Mode", ref dbgMode, DebugModeLabels, DebugModeLabels.Length))
                    debugPass.Mode = (ScreenDebugMode)dbgMode;

                float varScale = debugPass.VarianceScale;
                if (ImGui.SliderFloat("Variance Scale", ref varScale, 0.1f, 10f))
                    debugPass.VarianceScale = varScale;
            }
        }
        ImGui.End();
        ImGui.Render();
    }

    public void Render(IntPtr command, IntPtr targetTexture, int width, int height)
    {
        ImGui.SetCurrentContext(_imguiContext);
        var drawData = ImGui.GetDrawData();
        if (drawData.CmdListsCount == 0 || drawData.TotalVtxCount == 0 || drawData.TotalIdxCount == 0 || width <= 0 || height <= 0)
            return;

        PrepareDrawData(drawData, command);

        var target = new GPUColorTargetInfo
        {
            Texture = targetTexture,
            LoadOp = GPULoadOp.Load,
            StoreOp = GPUStoreOp.Store
        };
        IntPtr pass = SdlGpuContext.Check(BeginGPURenderPass(command, (IntPtr)(&target), 1, IntPtr.Zero));
        BindGPUGraphicsPipeline(pass, _pipeline);

        var viewport = new GPUViewport { X = 0, Y = 0, W = width, H = height, MinDepth = 0f, MaxDepth = 1f };
        SetGPUViewport(pass, in viewport);

        float L = drawData.DisplayPos.X;
        float R = drawData.DisplayPos.X + drawData.DisplaySize.X;
        float T = drawData.DisplayPos.Y;
        float B = drawData.DisplayPos.Y + drawData.DisplaySize.Y;
        Matrix4x4 projection = new(
            2.0f / (R - L), 0.0f, 0.0f, 0.0f,
            0.0f, 2.0f / (T - B), 0.0f, 0.0f,
            0.0f, 0.0f, 0.5f, 0.0f,
            (R + L) / (L - R), (T + B) / (B - T), 0.5f, 1.0f
        );
        ShaderManager.PushVertexUniform(command, in projection);

        BindGPUVertexBuffers(pass, 0, [new GPUBufferBinding { Buffer = _vertexBuffer }], 1);
        var indexBinding = new GPUBufferBinding { Buffer = _indexBuffer };
        BindGPUIndexBuffer(pass, in indexBinding, GPUIndexElementSize.IndexElementSize16Bit);
        BindGPUFragmentSamplers(pass, 0, [_fontTexture!.Binding], 1);

        Vector2 clipOff = drawData.DisplayPos;
        int globalVtxOffset = 0;
        int globalIdxOffset = 0;

        for (int n = 0; n < drawData.CmdListsCount; n++)
        {
            var cmdList = drawData.CmdLists[n];
            for (int i = 0; i < cmdList.CmdBuffer.Size; i++)
            {
                var pcmd = cmdList.CmdBuffer[i];
                if (pcmd.UserCallback != IntPtr.Zero)
                    continue;

                int clipX = (int)MathF.Max(0, pcmd.ClipRect.X - clipOff.X);
                int clipY = (int)MathF.Max(0, pcmd.ClipRect.Y - clipOff.Y);
                int clipW = (int)MathF.Min(width, pcmd.ClipRect.Z - clipOff.X) - clipX;
                int clipH = (int)MathF.Min(height, pcmd.ClipRect.W - clipOff.Y) - clipY;
                if (clipW <= 0 || clipH <= 0)
                    continue;

                var scissor = new Rect { X = clipX, Y = clipY, W = clipW, H = clipH };
                SetGPUScissor(pass, in scissor);
                DrawGPUIndexedPrimitives(
                    pass,
                    pcmd.ElemCount,
                    1,
                    pcmd.IdxOffset + (uint)globalIdxOffset,
                    (int)pcmd.VtxOffset + globalVtxOffset,
                    0);
            }
            globalIdxOffset += cmdList.IdxBuffer.Size;
            globalVtxOffset += cmdList.VtxBuffer.Size;
        }

        EndGPURenderPass(pass);
    }

    private void PrepareDrawData(ImDrawDataPtr drawData, IntPtr command)
    {
        uint vertexSize = (uint)(drawData.TotalVtxCount * sizeof(ImDrawVert));
        uint indexSize = (uint)(drawData.TotalIdxCount * sizeof(ushort));

        EnsureBufferAndTransfer(ref _vertexBuffer, ref _vertexTransferBuffer, ref _vertexBufferSize, vertexSize, GPUBufferUsageFlags.Vertex);
        EnsureBufferAndTransfer(ref _indexBuffer, ref _indexTransferBuffer, ref _indexBufferSize, indexSize, GPUBufferUsageFlags.Index);

        var vtxPtr = (byte*)SdlGpuContext.Check(MapGPUTransferBuffer(_ctx.Device, _vertexTransferBuffer, true));
        var idxPtr = (byte*)SdlGpuContext.Check(MapGPUTransferBuffer(_ctx.Device, _indexTransferBuffer, true));

        uint vtxCursor = 0;
        uint idxCursor = 0;
        for (int n = 0; n < drawData.CmdListsCount; n++)
        {
            var cmdList = drawData.CmdLists[n];
            uint vBytes = (uint)(cmdList.VtxBuffer.Size * sizeof(ImDrawVert));
            uint iBytes = (uint)(cmdList.IdxBuffer.Size * sizeof(ushort));
            Buffer.MemoryCopy((void*)cmdList.VtxBuffer.Data, vtxPtr + vtxCursor, vBytes, vBytes);
            Buffer.MemoryCopy((void*)cmdList.IdxBuffer.Data, idxPtr + idxCursor, iBytes, iBytes);
            vtxCursor += vBytes;
            idxCursor += iBytes;
        }

        UnmapGPUTransferBuffer(_ctx.Device, _vertexTransferBuffer);
        UnmapGPUTransferBuffer(_ctx.Device, _indexTransferBuffer);

        IntPtr copyPass = SdlGpuContext.Check(BeginGPUCopyPass(command));
        var vtxSrc = new GPUTransferBufferLocation { TransferBuffer = _vertexTransferBuffer, Offset = 0 };
        var vtxDst = new GPUBufferRegion { Buffer = _vertexBuffer, Offset = 0, Size = vertexSize };
        UploadToGPUBuffer(copyPass, in vtxSrc, in vtxDst, true);

        var idxSrc = new GPUTransferBufferLocation { TransferBuffer = _indexTransferBuffer, Offset = 0 };
        var idxDst = new GPUBufferRegion { Buffer = _indexBuffer, Offset = 0, Size = indexSize };
        UploadToGPUBuffer(copyPass, in idxSrc, in idxDst, true);
        EndGPUCopyPass(copyPass);
    }

    private void EnsureBufferAndTransfer(
        ref IntPtr buffer,
        ref IntPtr transferBuffer,
        ref uint currentSize,
        uint requiredSize,
        GPUBufferUsageFlags usage)
    {
        if (buffer != IntPtr.Zero && transferBuffer != IntPtr.Zero && currentSize >= requiredSize)
            return;

        if (buffer != IntPtr.Zero) { ReleaseGPUBuffer(_ctx.Device, buffer); buffer = IntPtr.Zero; }
        if (transferBuffer != IntPtr.Zero) { ReleaseGPUTransferBuffer(_ctx.Device, transferBuffer); transferBuffer = IntPtr.Zero; }

        uint newSize = Math.Max(requiredSize + 5000, 16384);
        var bufInfo = new GPUBufferCreateInfo { Usage = usage, Size = newSize };
        buffer = SdlGpuContext.Check(CreateGPUBuffer(_ctx.Device, in bufInfo));

        var transferInfo = new GPUTransferBufferCreateInfo { Usage = GPUTransferBufferUsage.Upload, Size = newSize };
        transferBuffer = SdlGpuContext.Check(CreateGPUTransferBuffer(_ctx.Device, in transferInfo));
        currentSize = newSize;
    }

    public void Dispose()
    {
        _ctx.WaitIdle();
        if (_vertexBuffer != IntPtr.Zero) { ReleaseGPUBuffer(_ctx.Device, _vertexBuffer); _vertexBuffer = IntPtr.Zero; }
        if (_indexBuffer != IntPtr.Zero) { ReleaseGPUBuffer(_ctx.Device, _indexBuffer); _indexBuffer = IntPtr.Zero; }
        if (_vertexTransferBuffer != IntPtr.Zero) { ReleaseGPUTransferBuffer(_ctx.Device, _vertexTransferBuffer); _vertexTransferBuffer = IntPtr.Zero; }
        if (_indexTransferBuffer != IntPtr.Zero) { ReleaseGPUTransferBuffer(_ctx.Device, _indexTransferBuffer); _indexTransferBuffer = IntPtr.Zero; }
        _fontTexture?.Dispose();
        if (_pipeline != IntPtr.Zero) { ReleaseGPUGraphicsPipeline(_ctx.Device, _pipeline); _pipeline = IntPtr.Zero; }
        if (_imguiContext != IntPtr.Zero) { ImGui.DestroyContext(_imguiContext); _imguiContext = IntPtr.Zero; }
    }
}
