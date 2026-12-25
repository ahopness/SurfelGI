using System.Diagnostics;
using System.Numerics;
using SDL3;
using SurfelGI.Bvh;
using SurfelGI.Core;
using SurfelGI.Debug;
using SurfelGI.GiPipeline;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI;

internal static unsafe class Program
{
    [STAThread]
    public static void Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "--self-test")
        {
            RunSelfTest(args);
            return;
        }

        int maxSmokeFrames = 0;
        if (args.Length >= 2 && args[0] == "--smoke-frames" && int.TryParse(args[1], out int parsedFrames))
            maxSmokeFrames = parsedFrames;

        if (!Init(InitFlags.Video))
            throw new InvalidOperationException($"SDL.Init failed: {GetError()}");

        IntPtr window = CreateWindow(
            "SDL_GPU Surfel Global Illumination",
            1600,
            900,
            WindowFlags.Resizable | WindowFlags.HighPixelDensity);
        if (window == IntPtr.Zero)
            throw new InvalidOperationException($"SDL.CreateWindow failed: {GetError()}");

        try
        {
            RunInteractive(window, maxSmokeFrames);
        }
        finally
        {
            DestroyWindow(window);
            Quit();
        }
    }

    private static void RunInteractive(IntPtr window, int maxSmokeFrames)
    {
        using var ctx = new SdlGpuContext(window);
        using var shaders = new ShaderManager(ctx);
        using var assets = new AssetLoader(ctx);
        using var blueNoiseTex = assets.LoadBlueNoiseTexture();

        var camera = new Camera { Aspect = (float)ctx.Width / Math.Max(1, ctx.Height) };
        var controls = new OrbitControls(camera);
        using var scene = new SceneGraph();
        var lighting = new LightingController(scene.DirLight);
        var giSettings = new GiTransportSettings();
        var occlusionSettings = new OcclusionSettings();

        using var csm = new CsmShadowSystem(ctx, shaders);
        using var gbuffer = new GBufferPass(ctx, shaders);
        using var surfelPool = new SurfelPool(ctx);
        using var hashGrid = new SurfelHashGrid(ctx, shaders);
        using var preparePass = new SurfelPreparePass(ctx, shaders);
        using var findMissingPass = new SurfelFindMissingPass(ctx, shaders);
        using var allocDispatchPass = new SurfelDispatchArgsPass(ctx, shaders, "AllocDispatchArgs");
        using var integratorDispatchPass = new SurfelDispatchArgsPass(ctx, shaders, "IntegratorDispatchArgs");
        using var agePass = new SurfelAgePass(ctx, shaders);
        using var allocatePass = new SurfelAllocatePass(ctx, shaders);
        using var integratePass = new SurfelIntegratePass(ctx, shaders, blueNoiseTex);
        using var resolvePass = new SurfelGiResolvePass(ctx, shaders);
        using var compositePass = new CompositePass(ctx, shaders);
        using var debugPass = new SurfelScreenDebugPass(ctx, shaders);
        using var imgui = new ImGuiController(ctx, shaders);

        SceneBvhBundle? bvhBundle = null;
        GpuTexture? currentEnvTex = null;
        Vector3 prevCameraPos = Vector3.Zero;
        bool forceClearSurfels = true;

        void LoadSceneByIndex(int presetIndex)
        {
            var preset = ScenePresets.All[Math.Clamp(presetIndex, 0, ScenePresets.All.Count - 1)];
            scene.ClearMeshes();
            lighting.ResetToDefaults();
            giSettings.ResetDefaults();
            occlusionSettings.ResetDefaults();

            var (envCpu, envGpu) = assets.LoadEnvironmentTexture(preset.HdrPath);
            currentEnvTex = envGpu;
            scene.EnvironmentTexture = envGpu;

            Vector2 sunUv = LightingController.FindSunPositionWeighted(envCpu);
            lighting.SetAnglesFromEnvMapSunUV(sunUv.X, sunUv.Y);

            preset.Populate(scene, assets, occlusionSettings, giSettings, lighting.Config);
            lighting.UpdateLightFromAngles();

            camera.Position = preset.CameraPosition;
            camera.Target = preset.CameraTarget;
            camera.UpdateMatrices();
            prevCameraPos = camera.Position;

            bvhBundle?.Dispose();
            bvhBundle = SceneBvhBundle.Create(ctx, scene);

            imgui.TriangleCount = bvhBundle.IndexBuffer.Count;
            imgui.BvhNodeCount = bvhBundle.BvhBuffer.Count;
            forceClearSurfels = true;
        }

        imgui.OnSceneSelected = LoadSceneByIndex;
        imgui.OnResetSurfels = () => { forceClearSurfels = true; };
        LoadSceneByIndex(imgui.SelectedSceneIndex);

        var frameTimer = Stopwatch.StartNew();
        double lastFrameSec = 0.0;
        int fpsFrames = 0;
        double fpsAccum = 0.0;
        float currentFps = 60f;
        float currentFrameMs = 16.6f;
        bool shouldQuit = false;

        try
        {
            while (!shouldQuit)
            {
                while (PollEvent(out var e))
                {
                    var type = (EventType)e.Type;
                    if (type == EventType.Quit)
                        shouldQuit = true;
                    else if (type == EventType.WindowPixelSizeChanged)
                    {
                        int nw = Math.Max(1, e.Window.Data1);
                        int nh = Math.Max(1, e.Window.Data2);
                        ctx.UpdateDimensions(nw, nh);
                        camera.Aspect = (float)nw / nh;
                        camera.UpdateMatrices();
                        gbuffer.Resize(nw, nh);
                        resolvePass.Resize(nw, nh);
                    }
                    else if (type == EventType.KeyDown && !imgui.WantsCaptureKeyboard)
                    {
                        Keycode key = e.Key.Key;
                        if (key >= Keycode.Alpha1 && key <= Keycode.Alpha6)
                        {
                            int idx = (int)key - (int)Keycode.Alpha1;
                            if (idx >= 0 && idx < ScenePresets.All.Count)
                            {
                                imgui.SelectedSceneIndex = idx;
                                LoadSceneByIndex(idx);
                            }
                        }
                        else if (key == Keycode.R)
                            forceClearSurfels = true;
                        else if (key == Keycode.M)
                            debugPass.Mode = (ScreenDebugMode)(((int)debugPass.Mode + 1) % Enum.GetValues<ScreenDebugMode>().Length);
                    }

                    imgui.ProcessEvent(in e);
                    controls.SuppressInput = imgui.WantsCaptureMouse;
                    controls.HandleEvent(in e);
                }

                if (shouldQuit) break;

                double nowSec = frameTimer.Elapsed.TotalSeconds;
                float dt = (float)(nowSec - lastFrameSec);
                lastFrameSec = nowSec;

                fpsFrames++;
                fpsAccum += dt;
                if (fpsAccum >= 0.25)
                {
                    currentFps = (float)(fpsFrames / fpsAccum);
                    currentFrameMs = 1000f / Math.Max(0.1f, currentFps);
                    fpsFrames = 0;
                    fpsAccum = 0.0;
                }
                imgui.Fps = currentFps;
                imgui.FrameTimeMs = currentFrameMs;

                lighting.UpdateAnimation(nowSec);
                imgui.BeginFrame(dt, ctx.Width, ctx.Height);
                imgui.BuildUi(lighting, giSettings, occlusionSettings, debugPass);
                controls.Update();

                IntPtr cmd = SdlGpuContext.Check(AcquireGPUCommandBuffer(ctx.Device));
                if (!WaitAndAcquireGPUSwapchainTexture(cmd, window, out IntPtr swapchain, out uint sw, out uint sh))
                {
                    CancelGPUCommandBuffer(cmd);
                    throw new InvalidOperationException(GetError());
                }
                if (swapchain == IntPtr.Zero)
                {
                    SdlGpuContext.Check(SubmitGPUCommandBuffer(cmd));
                    continue;
                }

                if ((int)sw != ctx.Width || (int)sh != ctx.Height)
                {
                    ctx.UpdateDimensions((int)sw, (int)sh);
                    camera.Aspect = (float)sw / sh;
                    camera.UpdateMatrices();
                    gbuffer.Resize((int)sw, (int)sh);
                    resolvePass.Resize((int)sw, (int)sh);
                }

                GpuTexture envTex = currentEnvTex ?? blueNoiseTex;

                csm.Execute(cmd, scene, camera);
                gbuffer.Execute(cmd, scene, camera);
                preparePass.Run(cmd, surfelPool, forceClearSurfels);
                forceClearSurfels = false;

                int tileCount = findMissingPass.Run(cmd, camera, gbuffer, surfelPool, hashGrid, prevCameraPos);
                allocDispatchPass.Run(cmd, surfelPool);
                agePass.Run(cmd, surfelPool, hashGrid, prevCameraPos, allocDispatchPass.IndirectArgsBuffer);
                allocatePass.Run(cmd, surfelPool, findMissingPass, tileCount);
                integratorDispatchPass.Run(cmd, surfelPool);
                hashGrid.Build(cmd, surfelPool, camera, integratorDispatchPass.IndirectArgsBuffer);
                integratePass.Run(
                    cmd, surfelPool, bvhBundle!, hashGrid, camera, scene.DirLight, envTex,
                    giSettings, occlusionSettings, integratorDispatchPass.IndirectArgsBuffer);
                resolvePass.Run(cmd, camera, gbuffer, surfelPool, hashGrid, occlusionSettings, giSettings.HalfResolutionGi);
                compositePass.Execute(cmd, swapchain, camera, scene, gbuffer, resolvePass, csm, envTex, giSettings);
                debugPass.RunAndRenderOverlay(
                    cmd, swapchain, camera, gbuffer, surfelPool, hashGrid, findMissingPass, bvhBundle!, occlusionSettings, prevCameraPos);
                imgui.Render(cmd, swapchain, ctx.Width, ctx.Height);

                SdlGpuContext.Check(SubmitGPUCommandBuffer(cmd));

                surfelPool.SwapMoments();
                prevCameraPos = camera.Position;
                ctx.FrameIndex++;

                if (maxSmokeFrames > 0 && ctx.FrameIndex >= (uint)maxSmokeFrames)
                {
                    Console.WriteLine($"[SmokeTest] Successfully rendered {ctx.FrameIndex} windowed frames ({ctx.Width}x{ctx.Height}, format={ctx.SwapchainFormat}). Closing window.");
                    shouldQuit = true;
                }
            }
        }
        finally
        {
            bvhBundle?.Dispose();
        }
    }

    private static void RunSelfTest(string[] args)
    {
        Console.WriteLine("=== SDL_GPU SurfelGI Self-Test ===");

        // 1. Verify CPU/GPU struct sizes
        Console.WriteLine($"sizeof(SurfelPacked)  = {sizeof(SurfelPacked)} bytes (expected 32)");
        Console.WriteLine($"sizeof(SurfelMoments) = {sizeof(SurfelMoments)} bytes (expected 80)");
        Console.WriteLine($"sizeof(BvhNodeGpu)    = {sizeof(BvhNodeGpu)} bytes (expected 32)");
        if (sizeof(SurfelPacked) != 32 || sizeof(SurfelMoments) != 80 || sizeof(BvhNodeGpu) != 32)
            throw new InvalidOperationException("GPU struct size mismatch.");

        // 2. Verify HDR/EXR loading + sun extraction + glTF/BVH
        string pubDir = AssetLoader.FindPublicDirectory();
        var hdrData = GltfAndHdrReader.LoadRadianceHdr(Path.Combine(pubDir, "exr/pizzo_pernice_puresky_2k.hdr"));
        Vector2 hdrSun = LightingController.FindSunPositionWeighted(hdrData);
        Console.WriteLine($"Loaded HDR '{hdrData.Name}': {hdrData.Width}x{hdrData.Height}, Sun UV=({hdrSun.X:F3}, {hdrSun.Y:F3})");

        var exrData = ExrReader.Load(Path.Combine(pubDir, "exr/hay_bales_1k.exr"));
        Vector2 exrSun = LightingController.FindSunPositionWeighted(exrData);
        Console.WriteLine($"Loaded EXR '{exrData.Name}': {exrData.Width}x{exrData.Height}, Sun UV=({exrSun.X:F3}, {exrSun.Y:F3})");

        var sw = Stopwatch.StartNew();
        var leonardoMeshes = GltfAndHdrReader.ParseGltfFile(
            Path.Combine(pubDir, "models/leonardo.glb"),
            Matrix4x4.CreateScale(7f),
            null);
        var allPos = new List<Vector4>();
        var allTri = new List<Vector4>();
        foreach (var (mesh, _, world) in leonardoMeshes)
        {
            for (int i = 0; i + 2 < mesh.Indices.Length; i += 3)
            {
                Vector3 p0 = Vector3.Transform(mesh.Vertices[mesh.Indices[i]].Position, world);
                Vector3 p1 = Vector3.Transform(mesh.Vertices[mesh.Indices[i + 1]].Position, world);
                Vector3 p2 = Vector3.Transform(mesh.Vertices[mesh.Indices[i + 2]].Position, world);
                uint b = (uint)allPos.Count;
                allPos.Add(new Vector4(p0, 0f));
                allPos.Add(new Vector4(p1, 0f));
                allPos.Add(new Vector4(p2, 0f));
                allTri.Add(new Vector4(
                    BitConverter.UInt32BitsToSingle(b),
                    BitConverter.UInt32BitsToSingle(b + 1),
                    BitConverter.UInt32BitsToSingle(b + 2),
                    0f));
            }
        }
        var (nodes, tris) = MeshBvhBuilder.BuildSah(allPos.ToArray(), allTri.ToArray());
        sw.Stop();
        Console.WriteLine($"Built SAH BVH for 'leonardo.glb': {tris.Length:N0} triangles -> {nodes.Length:N0} BVH nodes in {sw.ElapsedMilliseconds} ms.");

        // 3. Headless SDL_GPU device + unit tests + full pipeline validation
        if (!Init(InitFlags.Video))
            throw new InvalidOperationException($"SDL.Init(Video) failed: {GetError()}");
        try
        {
            RunSelfTestGpu(args);
        }
        finally
        {
            Quit();
        }
    }

    private static void RunSelfTestGpu(string[] args)
    {
        using var ctx = new SdlGpuContext(debugMode: true);
        using var shaders = new ShaderManager(ctx);

        GpuUnitTests.RunAll(ctx, shaders);
        ScheduleValidation.Run(ctx, shaders);
        SurfelResolveValidation.Run(ctx, shaders);

        using var assets = new AssetLoader(ctx);
        using var blueNoiseTex = assets.LoadBlueNoiseTexture();
        var camera = new Camera { Aspect = (float)ctx.Width / ctx.Height };
        using var scene = new SceneGraph();
        var lighting = new LightingController(scene.DirLight);
        var giSettings = new GiTransportSettings();
        var occlusionSettings = new OcclusionSettings();

        using var csm = new CsmShadowSystem(ctx, shaders);
        using var gbuffer = new GBufferPass(ctx, shaders);
        using var surfelPool = new SurfelPool(ctx);
        using var hashGrid = new SurfelHashGrid(ctx, shaders);
        using var preparePass = new SurfelPreparePass(ctx, shaders);
        using var findMissingPass = new SurfelFindMissingPass(ctx, shaders);
        using var allocDispatchPass = new SurfelDispatchArgsPass(ctx, shaders, "AllocDispatchArgs");
        using var integratorDispatchPass = new SurfelDispatchArgsPass(ctx, shaders, "IntegratorDispatchArgs");
        using var agePass = new SurfelAgePass(ctx, shaders);
        using var allocatePass = new SurfelAllocatePass(ctx, shaders);
        using var integratePass = new SurfelIntegratePass(ctx, shaders, blueNoiseTex);
        using var resolvePass = new SurfelGiResolvePass(ctx, shaders);
        using var compositePass = new CompositePass(ctx, shaders);
        using var debugPass = new SurfelScreenDebugPass(ctx, shaders);
        using var imgui = new ImGuiController(ctx, shaders);

        int sceneIndex = args.Length > 1 && int.TryParse(args[1], out int parsedScene) ? parsedScene : 0;
        imgui.SelectedSceneIndex = Math.Clamp(sceneIndex, 0, ScenePresets.All.Count - 1);
        var preset = ScenePresets.All[imgui.SelectedSceneIndex];
        var (envCpu, envGpu) = assets.LoadEnvironmentTexture(preset.HdrPath);
        scene.EnvironmentTexture = envGpu;
        preset.Populate(scene, assets, occlusionSettings, giSettings, lighting.Config);
        lighting.UpdateLightFromAngles();
        camera.Position = preset.CameraPosition;
        camera.Target = preset.CameraTarget;
        camera.UpdateMatrices();
        using var bvhBundle = SceneBvhBundle.Create(ctx, scene);

        using var offscreenTarget = new GpuTexture(
            ctx, ctx.Width, ctx.Height, ctx.SwapchainFormat,
            GPUTextureUsageFlags.ColorTarget | GPUTextureUsageFlags.Sampler,
            label: "OffscreenTarget");

        if (args.Contains("full-resolution")) giSettings.HalfResolutionGi = false;
        if (args.Contains("indirect")) giSettings.Mode = GiOutputMode.Indirect;
        if (args.Contains("direct")) giSettings.Mode = GiOutputMode.Direct;
        if (args.Contains("reference")) giSettings.StaggerUpdates = false;

        var benchmark = Stopwatch.StartNew();
        double steadyMilliseconds = 0;
        Vector3 initialCameraOffset = camera.Position - camera.Target;
        int frameCount = args.Length > 2 && int.TryParse(args[2], out int parsedCount) ? parsedCount : 8;
        int lastLiveSurfels = 0;

        for (int testFrame = 0; testFrame < frameCount; testFrame++)
        {
            var frameWatch = Stopwatch.StartNew();
            Vector3 previousPosition = camera.Position;
            if (args.Contains("camera-sweep"))
            {
                camera.Position = camera.Target + Vector3.Transform(initialCameraOffset,
                    Matrix4x4.CreateRotationY(MathF.Sin(testFrame * 0.2f) * 0.8f));
                camera.UpdateMatrices();
            }
            else if (testFrame == 4)
            {
                camera.Position += new Vector3(0.25f, 0, 0);
                camera.UpdateMatrices();
            }
            if (testFrame == 16)
            {
                lighting.Config.AzimuthDeg += 20f;
                lighting.UpdateLightFromAngles();
            }
            if (testFrame == 24)
            {
                gbuffer.Resize(960, 540);
                resolvePass.Resize(960, 540);
                offscreenTarget.Resize(960, 540);
                camera.Aspect = 960f / 540f;
                camera.UpdateMatrices();
            }
            if (testFrame == 40 && !args.Contains("static") && !args.Contains("camera-sweep"))
            {
                camera.Position = camera.Target + new Vector3(0, 20, 150);
                camera.UpdateMatrices();
            }

            IntPtr cmd = SdlGpuContext.Check(AcquireGPUCommandBuffer(ctx.Device));
            csm.Execute(cmd, scene, camera);
            gbuffer.Execute(cmd, scene, camera);
            preparePass.Run(cmd, surfelPool, testFrame == 0);
            int tileCount = findMissingPass.Run(cmd, camera, gbuffer, surfelPool, hashGrid, previousPosition);
            allocDispatchPass.Run(cmd, surfelPool);
            agePass.Run(cmd, surfelPool, hashGrid, previousPosition, allocDispatchPass.IndirectArgsBuffer);
            allocatePass.Run(cmd, surfelPool, findMissingPass, tileCount);
            integratorDispatchPass.Run(cmd, surfelPool);
            hashGrid.Build(cmd, surfelPool, camera, integratorDispatchPass.IndirectArgsBuffer);
            integratePass.Run(cmd, surfelPool, bvhBundle, hashGrid, camera, scene.DirLight, envGpu, giSettings, occlusionSettings, integratorDispatchPass.IndirectArgsBuffer);
            resolvePass.Run(cmd, camera, gbuffer, surfelPool, hashGrid, occlusionSettings, giSettings.HalfResolutionGi);
            compositePass.Execute(cmd, offscreenTarget.Handle, camera, scene, gbuffer, resolvePass, csm, envGpu, giSettings);
            if (args.Contains("debug-modes") && testFrame == frameCount - 1)
            {
                debugPass.Mode = ScreenDebugMode.Normals;
                debugPass.RunAndRenderOverlay(cmd, offscreenTarget.Handle, camera, gbuffer, surfelPool, hashGrid, findMissingPass, bvhBundle, occlusionSettings, previousPosition);
                debugPass.Mode = ScreenDebugMode.AlbedoBVH;
                debugPass.RunAndRenderOverlay(cmd, offscreenTarget.Handle, camera, gbuffer, surfelPool, hashGrid, findMissingPass, bvhBundle, occlusionSettings, previousPosition);
                debugPass.Mode = ScreenDebugMode.Off;
            }
            imgui.UpdateInput(1f / 60f, gbuffer.Width, gbuffer.Height, Vector2.Zero, false, false, 0f);
            imgui.BuildUi(lighting, giSettings, occlusionSettings, debugPass);
            imgui.Render(cmd, offscreenTarget.Handle, gbuffer.Width, gbuffer.Height);

            SdlGpuContext.Check(SubmitGPUCommandBuffer(cmd));
            ctx.WaitIdle();

            if (args.Contains("surfel-stats") && (testFrame < 8 || testFrame >= frameCount - 4))
            {
                var live = FrameCapture.ReadBuffer(ctx, surfelPool.SurfelBuffer)
                    .Where(s => s.Age < Constants.SURFEL_TTL).ToArray();
                lastLiveSurfels = live.Length;
                Console.WriteLine($"[Surfels] frame={testFrame} live={live.Length} born={live.Count(s => s.PosB.W == testFrame)}");
                if (args.Contains("capture"))
                    FrameCapture.Save(ctx, offscreenTarget, $"/tmp/sdlgpu-surfelgi-stability-{testFrame}.png");
            }
            if (testFrame >= 8)
                steadyMilliseconds += frameWatch.Elapsed.TotalMilliseconds;
            surfelPool.SwapMoments();
            ctx.FrameIndex++;
        }

        // Verify non-black, non-flat rendered image
        byte[] rgba = FrameCapture.ReadTextureRgba8(ctx, offscreenTarget);
        double sumLum = 0.0, sumLum2 = 0.0;
        int pixelCount = offscreenTarget.Width * offscreenTarget.Height;
        for (int i = 0; i < rgba.Length; i += 4)
        {
            double lum = (0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2]) / 255.0;
            sumLum += lum;
            sumLum2 += lum * lum;
        }
        double meanLum = sumLum / pixelCount;
        double varLum = Math.Max(0.0, sumLum2 / pixelCount - meanLum * meanLum);
        Console.WriteLine($"[ImageCheck] meanLum={meanLum:F4} stdDev={Math.Sqrt(varLum):F4}");
        if (meanLum <= 0.001 || Math.Sqrt(varLum) <= 0.001)
            throw new InvalidOperationException($"Rendered image check failed: meanLum={meanLum:F4}, stdDev={Math.Sqrt(varLum):F4}");

        if (args.Contains("surfel-stats") && lastLiveSurfels <= 0)
            throw new InvalidOperationException("No live surfels were spawned during self-test.");

        if (args.Contains("capture"))
        {
            string outPath = $"/tmp/sdlgpu-surfelgi-{sceneIndex}.png";
            FrameCapture.Save(ctx, offscreenTarget, outPath);
            Console.WriteLine($"[Capture] Saved {outPath}");
        }

        Console.WriteLine($"[Validation] {preset.Label}: {frameCount} completed GPU frames, {benchmark.Elapsed.TotalMilliseconds / frameCount:F2} ms/frame wall time, steady {steadyMilliseconds / Math.Max(1, frameCount - 8):F2} ms/frame.");
        Console.WriteLine("=== All Self-Tests Passed ===");
    }
}
