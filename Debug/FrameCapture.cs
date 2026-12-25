using System.Runtime.InteropServices;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SurfelGI.Core;
using static SDL3.SDL;

namespace SurfelGI.Debug;

public static unsafe class FrameCapture
{
    public static T[] ReadBuffer<T>(SdlGpuContext ctx, GpuBuffer<T> source) where T : unmanaged
    {
        byte[] raw = ctx.Download(source.SizeInBytes, (pass, transfer) =>
        {
            var src = new GPUBufferRegion
            {
                Buffer = source.Handle,
                Offset = 0,
                Size = source.SizeInBytes
            };
            var dst = new GPUTransferBufferLocation
            {
                TransferBuffer = transfer,
                Offset = 0
            };
            DownloadFromGPUBuffer(pass, in src, in dst);
        });

        int count = Math.Min(source.Count, raw.Length / sizeof(T));
        T[] result = new T[count];
        MemoryMarshal.Cast<byte, T>(raw.AsSpan(0, count * sizeof(T))).CopyTo(result);
        return result;
    }

    public static byte[] ReadTextureRgba8(SdlGpuContext ctx, GpuTexture target)
    {
        uint byteSize = checked((uint)(target.Width * target.Height * 4));
        byte[] raw = ctx.Download(byteSize, (pass, transfer) =>
        {
            var src = new GPUTextureRegion
            {
                Texture = target.Handle,
                MipLevel = 0,
                Layer = 0,
                X = 0,
                Y = 0,
                Z = 0,
                W = (uint)target.Width,
                H = (uint)target.Height,
                D = 1
            };
            var dst = new GPUTextureTransferInfo
            {
                TransferBuffer = transfer,
                Offset = 0,
                PixelsPerRow = (uint)target.Width,
                RowsPerLayer = (uint)target.Height
            };
            DownloadFromGPUTexture(pass, in src, in dst);
        });

        bool bgra = target.Format is GPUTextureFormat.B8G8R8A8Unorm or GPUTextureFormat.B8G8R8A8UnormSRGB;
        if (!bgra)
            return raw;

        byte[] rgba = new byte[raw.Length];
        for (int i = 0; i < raw.Length; i += 4)
        {
            rgba[i + 0] = raw[i + 2];
            rgba[i + 1] = raw[i + 1];
            rgba[i + 2] = raw[i + 0];
            rgba[i + 3] = 255;
        }
        return rgba;
    }

    public static void Save(SdlGpuContext ctx, GpuTexture target, string path)
    {
        byte[] rgba = ReadTextureRgba8(ctx, target);
        using var image = Image.LoadPixelData<Rgba32>(rgba, target.Width, target.Height);
        image.Save(path);
    }
}
