using System.Runtime.InteropServices;
using static SDL3.SDL;

namespace SurfelGI.Core;

public sealed class GpuTexture : IDisposable
{
    private readonly SdlGpuContext _ctx;
    public IntPtr Handle { get; private set; }
    public IntPtr Sampler { get; private set; }
    public int Width { get; private set; }
    public int Height { get; private set; }
    public int DepthOrArrayLayers { get; private set; }
    public uint MipLevelCount { get; private set; }
    public GPUTextureFormat Format { get; }
    public GPUTextureUsageFlags Usage { get; }
    public GPUTextureType TextureType { get; }
    public string Label { get; }

    public GpuTexture(
        SdlGpuContext ctx,
        int width,
        int height,
        GPUTextureFormat format,
        GPUTextureUsageFlags usage,
        int depthOrArrayLayers = 1,
        uint mipLevelCount = 1,
        GPUTextureType textureType = GPUTextureType.TextureType2D,
        GPUFilter filter = GPUFilter.Linear,
        GPUSamplerAddressMode addressMode = GPUSamplerAddressMode.ClampToEdge,
        string label = "")
    {
        _ctx = ctx;
        Format = format;
        Usage = usage;
        TextureType = textureType;
        Label = label;

        Allocate(width, height, depthOrArrayLayers, mipLevelCount);
        CreateSampler(filter, addressMode);
    }

    private void Allocate(int width, int height, int depthOrArrayLayers, uint mipLevelCount)
    {
        if (Handle != IntPtr.Zero)
        {
            ReleaseGPUTexture(_ctx.Device, Handle);
            Handle = IntPtr.Zero;
        }

        Width = Math.Max(1, width);
        Height = Math.Max(1, height);
        DepthOrArrayLayers = Math.Max(1, depthOrArrayLayers);
        MipLevelCount = Math.Max(1u, mipLevelCount);

        var info = new GPUTextureCreateInfo
        {
            Type = TextureType,
            Format = Format,
            Usage = Usage,
            Width = (uint)Width,
            Height = (uint)Height,
            LayerCountOrDepth = (uint)DepthOrArrayLayers,
            NumLevels = MipLevelCount,
            SampleCount = GPUSampleCount.SampleCount1
        };
        Handle = SdlGpuContext.Check(CreateGPUTexture(_ctx.Device, in info));
        if (!string.IsNullOrEmpty(Label))
            SetGPUTextureName(_ctx.Device, Handle, Label);
    }

    private void CreateSampler(GPUFilter filter, GPUSamplerAddressMode addressMode)
    {
        var samplerInfo = new GPUSamplerCreateInfo
        {
            MinFilter = filter,
            MagFilter = filter,
            MipmapMode = filter == GPUFilter.Linear ? GPUSamplerMipmapMode.Linear : GPUSamplerMipmapMode.Nearest,
            AddressModeU = addressMode,
            AddressModeV = addressMode,
            AddressModeW = addressMode,
            MinLod = 0f,
            MaxLod = Math.Max(0f, MipLevelCount - 1f),
            MaxAnisotropy = 1f
        };
        Sampler = SdlGpuContext.Check(CreateGPUSampler(_ctx.Device, in samplerInfo));
    }

    public bool Resize(int width, int height)
    {
        width = Math.Max(1, width);
        height = Math.Max(1, height);
        if (Width == width && Height == height && Handle != IntPtr.Zero)
            return false;

        Allocate(width, height, DepthOrArrayLayers, MipLevelCount);
        return true;
    }

    public void UploadLayer<T>(
        ReadOnlySpan<T> data,
        int bytesPerPixel,
        uint layer = 0,
        uint mipLevel = 0,
        int mipWidth = 0,
        int mipHeight = 0) where T : unmanaged
    {
        int w = mipWidth > 0 ? mipWidth : Math.Max(1, Width >> (int)mipLevel);
        int h = mipHeight > 0 ? mipHeight : Math.Max(1, Height >> (int)mipLevel);
        ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(data);
        int expected = checked(w * h * bytesPerPixel);
        if (bytes.Length != expected)
            throw new ArgumentException($"Texture data size ({bytes.Length}) does not match expected size ({expected}) for {w}x{h}x{bytesPerPixel}.");

        _ctx.Upload(bytes, (pass, transfer) =>
        {
            var source = new GPUTextureTransferInfo
            {
                TransferBuffer = transfer,
                Offset = 0,
                PixelsPerRow = (uint)w,
                RowsPerLayer = (uint)h
            };
            var dest = new GPUTextureRegion
            {
                Texture = Handle,
                MipLevel = mipLevel,
                Layer = layer,
                X = 0,
                Y = 0,
                Z = 0,
                W = (uint)w,
                H = (uint)h,
                D = 1
            };
            UploadToGPUTexture(pass, in source, in dest, false);
        });
    }

    public GPUTextureSamplerBinding Binding => new()
    {
        Texture = Handle,
        Sampler = Sampler
    };

    public GPUStorageTextureReadWriteBinding AsReadWriteBinding(uint layer = 0, uint mipLevel = 0, bool cycle = false) => new()
    {
        Texture = Handle,
        MipLevel = mipLevel,
        Layer = layer,
        Cycle = cycle ? (byte)1 : (byte)0
    };

    public void Dispose()
    {
        if (Sampler != IntPtr.Zero)
        {
            ReleaseGPUSampler(_ctx.Device, Sampler);
            Sampler = IntPtr.Zero;
        }
        if (Handle != IntPtr.Zero)
        {
            ReleaseGPUTexture(_ctx.Device, Handle);
            Handle = IntPtr.Zero;
        }
    }
}
