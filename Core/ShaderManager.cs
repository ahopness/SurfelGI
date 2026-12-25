using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using static SDL3.SDL;

namespace SurfelGI.Core;

public sealed class GraphicsShaderReflection
{
    [JsonPropertyName("samplers")]
    public uint Samplers { get; set; }

    [JsonPropertyName("storage_textures")]
    public uint StorageTextures { get; set; }

    [JsonPropertyName("storage_buffers")]
    public uint StorageBuffers { get; set; }

    [JsonPropertyName("uniform_buffers")]
    public uint UniformBuffers { get; set; }
}

public sealed class ComputeShaderReflection
{
    [JsonPropertyName("samplers")]
    public uint Samplers { get; set; }

    [JsonPropertyName("readonly_storage_textures")]
    public uint ReadonlyStorageTextures { get; set; }

    [JsonPropertyName("readonly_storage_buffers")]
    public uint ReadonlyStorageBuffers { get; set; }

    [JsonPropertyName("readwrite_storage_textures")]
    public uint ReadwriteStorageTextures { get; set; }

    [JsonPropertyName("readwrite_storage_buffers")]
    public uint ReadwriteStorageBuffers { get; set; }

    [JsonPropertyName("uniform_buffers")]
    public uint UniformBuffers { get; set; }

    [JsonPropertyName("threadcount_x")]
    public uint ThreadCountX { get; set; }

    [JsonPropertyName("threadcount_y")]
    public uint ThreadCountY { get; set; }

    [JsonPropertyName("threadcount_z")]
    public uint ThreadCountZ { get; set; }
}

public sealed unsafe class ShaderManager : IDisposable
{
    private readonly SdlGpuContext _ctx;
    private readonly string _compiledDir;
    private readonly Dictionary<string, IntPtr> _computePipelines = new();

    public string CompiledDir => _compiledDir;

    public ShaderManager(SdlGpuContext ctx, string? compiledDir = null)
    {
        _ctx = ctx;
        _compiledDir = compiledDir ?? FindCompiledShaderDirectory();
    }

    public static string FindCompiledShaderDirectory()
    {
        string baseDir = Path.Combine(AppContext.BaseDirectory, "Shaders", "Compiled");
        if (Directory.Exists(baseDir))
            return baseDir;

        string? curr = Directory.GetCurrentDirectory();
        while (curr != null)
        {
            string candidate = Path.Combine(curr, "Shaders", "Compiled");
            if (Directory.Exists(candidate))
                return candidate;
            curr = Directory.GetParent(curr)?.FullName;
        }
        return baseDir;
    }

    private (GPUShaderFormat Format, string Extension, string Entrypoint) SelectFormat()
    {
        GPUShaderFormat formats = GetGPUShaderFormats(_ctx.Device);
        if ((formats & GPUShaderFormat.SPIRV) != 0)
            return (GPUShaderFormat.SPIRV, "spv", "main");
        if ((formats & GPUShaderFormat.DXIL) != 0)
            return (GPUShaderFormat.DXIL, "dxil", "main");
        if ((formats & GPUShaderFormat.MSL) != 0)
            return (GPUShaderFormat.MSL, "msl", "main0");
        throw new InvalidOperationException($"No supported SDL_GPU shader format available (flags={formats}).");
    }

    public GraphicsShaderReflection LoadGraphicsReflection(string name)
    {
        string jsonPath = Path.Combine(_compiledDir, $"{name}.json");
        string json = File.ReadAllText(jsonPath);
        return JsonSerializer.Deserialize<GraphicsShaderReflection>(json)
            ?? throw new InvalidOperationException($"Failed to parse graphics shader reflection: {jsonPath}");
    }

    public ComputeShaderReflection LoadComputeReflection(string name)
    {
        string jsonPath = Path.Combine(_compiledDir, $"{name}.json");
        string json = File.ReadAllText(jsonPath);
        return JsonSerializer.Deserialize<ComputeShaderReflection>(json)
            ?? throw new InvalidOperationException($"Failed to parse compute shader reflection: {jsonPath}");
    }

    public IntPtr LoadGraphicsShader(string name, GPUShaderStage stage)
    {
        var (format, extension, entrypoint) = SelectFormat();
        byte[] code = File.ReadAllBytes(Path.Combine(_compiledDir, $"{name}.{extension}"));
        GraphicsShaderReflection refl = LoadGraphicsReflection(name);

        fixed (byte* codePtr = code)
        {
            var info = new GPUShaderCreateInfo
            {
                Code = (IntPtr)codePtr,
                CodeSize = (nuint)code.Length,
                Entrypoint = entrypoint,
                Format = format,
                Stage = stage,
                NumSamplers = refl.Samplers,
                NumStorageTextures = refl.StorageTextures,
                NumStorageBuffers = refl.StorageBuffers,
                NumUniformBuffers = refl.UniformBuffers
            };
            return SdlGpuContext.Check(CreateGPUShader(_ctx.Device, in info));
        }
    }

    public IntPtr GetOrCreateComputePipeline(string name)
    {
        if (_computePipelines.TryGetValue(name, out IntPtr existing))
            return existing;

        var (format, extension, entrypoint) = SelectFormat();
        byte[] code = File.ReadAllBytes(Path.Combine(_compiledDir, $"{name}.{extension}"));
        ComputeShaderReflection refl = LoadComputeReflection(name);

        IntPtr entryPtr = Marshal.StringToCoTaskMemUTF8(entrypoint);
        try
        {
            fixed (byte* codePtr = code)
            {
                var info = new GPUComputePipelineCreateInfo
                {
                    Code = (IntPtr)codePtr,
                    CodeSize = (nuint)code.Length,
                    Entrypoint = entryPtr,
                    Format = format,
                    NumSamplers = refl.Samplers,
                    NumReadonlyStorageTextures = refl.ReadonlyStorageTextures,
                    NumReadonlyStorageBuffers = refl.ReadonlyStorageBuffers,
                    NumReadwriteStorageTextures = refl.ReadwriteStorageTextures,
                    NumReadwriteStorageBuffers = refl.ReadwriteStorageBuffers,
                    NumUniformBuffers = refl.UniformBuffers,
                    ThreadcountX = refl.ThreadCountX,
                    ThreadcountY = refl.ThreadCountY,
                    ThreadcountZ = refl.ThreadCountZ
                };
                IntPtr pipeline = SdlGpuContext.Check(CreateGPUComputePipeline(_ctx.Device, in info));
                _computePipelines[name] = pipeline;
                return pipeline;
            }
        }
        finally
        {
            Marshal.FreeCoTaskMem(entryPtr);
        }
    }

    public static void PushVertexUniform<T>(IntPtr command, in T value, uint slot = 0) where T : unmanaged
    {
        fixed (T* ptr = &value)
            PushGPUVertexUniformData(command, slot, (IntPtr)ptr, (uint)sizeof(T));
    }

    public static void PushFragmentUniform<T>(IntPtr command, in T value, uint slot = 0) where T : unmanaged
    {
        fixed (T* ptr = &value)
            PushGPUFragmentUniformData(command, slot, (IntPtr)ptr, (uint)sizeof(T));
    }

    public static void PushComputeUniform<T>(IntPtr command, in T value, uint slot = 0) where T : unmanaged
    {
        fixed (T* ptr = &value)
            PushGPUComputeUniformData(command, slot, (IntPtr)ptr, (uint)sizeof(T));
    }

    public void Dispose()
    {
        foreach (var kv in _computePipelines)
            ReleaseGPUComputePipeline(_ctx.Device, kv.Value);
        _computePipelines.Clear();
    }
}
