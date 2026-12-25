using System.Numerics;
using SurfelGI.Core;
using SurfelGI.GiPipeline;
using SurfelGI.Scene;
using static SDL3.SDL;

namespace SurfelGI.Debug;

public static class GpuUnitTests
{
    public static void RunAll(SdlGpuContext ctx, ShaderManager shaders)
    {
        TestShaderReflectionArtifacts(shaders);
        TestBufferRoundTrip(ctx);
        TestSurfelPreparePass(ctx, shaders);
        TestSurfelDispatchArgsPass(ctx, shaders);
        TestSurfelHashGrid(ctx, shaders);
        TestSurfelAgePass(ctx, shaders);
        Console.WriteLine("[UnitTests] All GPU pass unit tests passed.");
    }

    private static void TestShaderReflectionArtifacts(ShaderManager shaders)
    {
        string[] expected =
        {
            "gbuffer.vert", "gbuffer.frag",
            "shadow.vert", "shadow.frag",
            "direct_csm_composite.vert", "direct_csm_composite.frag",
            "surfel_debug_blit.vert", "surfel_debug_blit.frag",
            "imgui.vert", "imgui.frag",
            "surfel_prepare_init.comp", "surfel_prepare_reset.comp",
            "surfel_find_missing.comp",
            "surfel_schedule_select.comp", "surfel_schedule_finalize.comp",
            "surfel_dispatch_args.comp",
            "surfel_age.comp",
            "surfel_allocate_main.comp", "surfel_allocate_sync.comp",
            "surfel_grid_clear.comp", "surfel_grid_count.comp", "surfel_grid_scan_seg.comp",
            "surfel_grid_collect_seg.comp", "surfel_grid_seg_prefix.comp", "surfel_grid_merge.comp",
            "surfel_grid_slot.comp",
            "surfel_integrate.comp",
            "surfel_resolve.comp",
            "surfel_debug_main.comp", "surfel_debug_bvh.comp"
        };

        foreach (string name in expected)
        {
            foreach (string ext in new[] { "spv", "msl", "dxil", "json" })
            {
                string path = Path.Combine(shaders.CompiledDir, $"{name}.{ext}");
                if (!File.Exists(path) || new FileInfo(path).Length == 0)
                    throw new InvalidOperationException($"Missing or empty shader artifact: {path}");
            }
        }
        Console.WriteLine($"[UnitTest] Shader artifacts verified: {expected.Length} shaders x 4 formats (spv/msl/dxil/json).");
    }

    private static void TestBufferRoundTrip(SdlGpuContext ctx)
    {
        var rwUsage = GPUBufferUsageFlags.ComputeStorageRead | GPUBufferUsageFlags.ComputeStorageWrite;
        int[] src = Enumerable.Range(0, 1024).Select(i => i * 37 - 123).ToArray();
        using var buf = new GpuBuffer<int>(ctx, src, rwUsage, "RoundTripTest");
        int[] dst = FrameCapture.ReadBuffer(ctx, buf);
        if (!src.SequenceEqual(dst))
            throw new InvalidOperationException("GPU buffer upload/readback round-trip mismatch.");
        Console.WriteLine("[UnitTest] Buffer round-trip passed.");
    }

    private static void TestSurfelPreparePass(SdlGpuContext ctx, ShaderManager shaders)
    {
        using var pool = new SurfelPool(ctx, 128);
        using var prepare = new SurfelPreparePass(ctx, shaders);

        // First call initializes pool
        Submit(ctx, cmd => prepare.Run(cmd, pool, true));
        var surfels = FrameCapture.ReadBuffer(ctx, pool.SurfelBuffer);
        if (surfels.Any(s => s.Age != Constants.SURFEL_LIFE_RECYCLED))
            throw new InvalidOperationException("Prepare init did not mark all surfels as recycled.");

        var poolStack = FrameCapture.ReadBuffer(ctx, pool.PoolBuffer);
        for (int i = 0; i < 128; i++)
            if (poolStack[i] != i)
                throw new InvalidOperationException($"Prepare init pool stack mismatch at {i}: got {poolStack[i]}.");

        if (FrameCapture.ReadBuffer(ctx, pool.PoolAllocAtomicBuffer)[0] != 0 ||
            FrameCapture.ReadBuffer(ctx, pool.PoolMaxAtomicBuffer)[0] != 0)
            throw new InvalidOperationException("Prepare init did not zero pool atomics.");

        // Mutate counters, then run reset
        prepare.SpawnCounterAtomic.Upload([42]);
        prepare.RetiredCounterAtomic.Upload([7]);
        Submit(ctx, cmd => prepare.Run(cmd, pool, false));
        if (FrameCapture.ReadBuffer(ctx, prepare.SpawnCounterAtomic)[0] != 0 ||
            FrameCapture.ReadBuffer(ctx, prepare.RetiredCounterAtomic)[0] != 0)
            throw new InvalidOperationException("Prepare reset did not clear frame counters.");

        Console.WriteLine("[UnitTest] SurfelPreparePass (init + reset) passed.");
    }

    private static void TestSurfelDispatchArgsPass(SdlGpuContext ctx, ShaderManager shaders)
    {
        using var pool = new SurfelPool(ctx, 256);
        using var dispatchArgs = new SurfelDispatchArgsPass(ctx, shaders, "DispatchArgsUnitTest");

        foreach (var (highMark, expectedGroups) in new[] { (0, 1u), (1, 1u), (64, 1u), (65, 2u), (128, 2u), (129, 3u), (1000, 16u) })
        {
            pool.PoolMaxAtomicBuffer.Upload([highMark]);
            Submit(ctx, cmd => dispatchArgs.Run(cmd, pool));
            uint[] args = FrameCapture.ReadBuffer(ctx, dispatchArgs.IndirectArgsBuffer);
            if (args[0] != expectedGroups || args[1] != 1u || args[2] != 1u)
                throw new InvalidOperationException($"DispatchArgs mismatch for highMark={highMark}: got ({args[0]}, {args[1]}, {args[2]}), expected ({expectedGroups}, 1, 1).");
        }
        Console.WriteLine("[UnitTest] SurfelDispatchArgsPass passed.");
    }

    private static void TestSurfelHashGrid(SdlGpuContext ctx, ShaderManager shaders)
    {
        using var pool = new SurfelPool(ctx, 64);
        using var prepare = new SurfelPreparePass(ctx, shaders);
        using var grid = new SurfelHashGrid(ctx, shaders);

        Submit(ctx, cmd => prepare.Run(cmd, pool, true));

        // Place 3 live surfels near the origin (cascade 0)
        var surfels = new SurfelPacked[]
        {
            new() { PosB = new Vector4(0.1f, 0.1f, 0.1f, 0), Normal = Vector3.UnitY, Age = 0 },
            new() { PosB = new Vector4(0.15f, 0.1f, 0.1f, 0), Normal = Vector3.UnitY, Age = 0 },
            new() { PosB = new Vector4(-1.0f, 0.0f, -1.0f, 0), Normal = Vector3.UnitX, Age = 0 },
        };
        pool.SurfelBuffer.Upload(surfels);
        pool.PoolMaxAtomicBuffer.Upload([3]);

        var camera = new Camera { Position = Vector3.Zero, Target = -Vector3.UnitZ };
        camera.UpdateMatrices();

        Submit(ctx, cmd => grid.Build(cmd, pool, camera));

        int[] data = FrameCapture.ReadBuffer(ctx, grid.OffsetsAndListBuffer);

        // Verify offsets are non-decreasing
        for (int i = 0; i < Constants.TOTAL_CELLS; i++)
        {
            if (data[i] < 0 || data[i + 1] < data[i])
                throw new InvalidOperationException($"HashGrid offsets not monotonic at cell {i}: {data[i]} -> {data[i + 1]}.");
        }

        int totalEntries = data[Constants.TOTAL_CELLS];
        if (totalEntries < 3)
            throw new InvalidOperationException($"HashGrid expected >= 3 slotted entries, got {totalEntries}.");

        // Verify all 3 surfel indices appear in the flat list
        var listSlice = data.AsSpan(Constants.OFFSETS_AND_LIST_START, totalEntries).ToArray();
        for (int sid = 0; sid < 3; sid++)
        {
            if (!listSlice.Contains(sid))
                throw new InvalidOperationException($"HashGrid lost surfel index {sid}.");
        }

        Console.WriteLine($"[UnitTest] SurfelHashGrid passed ({totalEntries} cell-surfel entries, monotonic offsets).");
    }

    private static void TestSurfelAgePass(SdlGpuContext ctx, ShaderManager shaders)
    {
        using var pool = new SurfelPool(ctx, 64);
        using var prepare = new SurfelPreparePass(ctx, shaders);
        using var grid = new SurfelHashGrid(ctx, shaders);
        using var dispatchArgs = new SurfelDispatchArgsPass(ctx, shaders, "AgeTestArgs");
        using var agePass = new SurfelAgePass(ctx, shaders);

        Submit(ctx, cmd => prepare.Run(cmd, pool, true));

        var surfels = new SurfelPacked[]
        {
            // surfel 0: normal aging (0 -> 1)
            new() { PosB = new Vector4(0.1f, 0.1f, 0.1f, 0), Normal = Vector3.UnitY, Age = 0 },
            // surfel 1: touched with 5 (stays at 10)
            new() { PosB = new Vector4(0.5f, 0.1f, 0.1f, 0), Normal = Vector3.UnitY, Age = 10 },
            // surfel 2: kill signal (recycled)
            new() { PosB = new Vector4(1.0f, 0.1f, 0.1f, 0), Normal = Vector3.UnitY, Age = 5 },
        };
        pool.SurfelBuffer.Upload(surfels);
        pool.PoolMaxAtomicBuffer.Upload([3]);
        pool.PoolAllocAtomicBuffer.Upload([3]);
        pool.TouchedAtomicBuffer.Upload([0, 5, Constants.SURFEL_KILL_SIGNAL]);

        var camera = new Camera { Position = Vector3.Zero, Target = -Vector3.UnitZ };
        camera.UpdateMatrices();

        Submit(ctx, cmd =>
        {
            grid.Build(cmd, pool, camera);
            dispatchArgs.Run(cmd, pool);
            agePass.Run(cmd, pool, grid, Vector3.Zero, dispatchArgs.IndirectArgsBuffer);
        });

        var after = FrameCapture.ReadBuffer(ctx, pool.SurfelBuffer);
        if (after[0].Age != 1)
            throw new InvalidOperationException($"SurfelAgePass expected surfel 0 age=1, got {after[0].Age}.");
        if (after[1].Age != 10)
            throw new InvalidOperationException($"SurfelAgePass expected touched surfel 1 age=10, got {after[1].Age}.");
        if (after[2].Age != Constants.SURFEL_LIFE_RECYCLED)
            throw new InvalidOperationException($"SurfelAgePass expected killed surfel 2 recycled ({Constants.SURFEL_LIFE_RECYCLED}), got {after[2].Age}.");

        int allocAfter = FrameCapture.ReadBuffer(ctx, pool.PoolAllocAtomicBuffer)[0];
        if (allocAfter != 2)
            throw new InvalidOperationException($"SurfelAgePass expected poolAlloc=2 after recycling 1 surfel, got {allocAfter}.");

        int[] touchedAfter = FrameCapture.ReadBuffer(ctx, pool.TouchedAtomicBuffer);
        if (touchedAfter[1] != 0 || touchedAfter[2] != 0)
            throw new InvalidOperationException("SurfelAgePass did not reset touched counters to 0.");

        Console.WriteLine("[UnitTest] SurfelAgePass (aging, touch keep-alive, kill & recycle) passed.");
    }

    private static void Submit(SdlGpuContext ctx, Action<IntPtr> encode)
    {
        IntPtr cmd = SdlGpuContext.Check(AcquireGPUCommandBuffer(ctx.Device));
        encode(cmd);
        SdlGpuContext.Check(SubmitGPUCommandBuffer(cmd));
        ctx.WaitIdle();
    }
}
