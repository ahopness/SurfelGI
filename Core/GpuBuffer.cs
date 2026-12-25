using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static SDL3.SDL;

namespace SurfelGI.Core;

public sealed unsafe class GpuBuffer<T> : IDisposable where T : unmanaged
{
    private readonly SdlGpuContext _ctx;
    public IntPtr Handle { get; private set; }
    public int Count { get; private set; }
    public uint SizeInBytes { get; private set; }
    public GPUBufferUsageFlags Usage { get; }
    public string Label { get; }
    public int Version { get; private set; }

    public GpuBuffer(SdlGpuContext ctx, int count, GPUBufferUsageFlags usage, string label = "")
    {
        _ctx = ctx;
        Usage = usage;
        Label = label;
        Allocate(count);
    }

    public GpuBuffer(SdlGpuContext ctx, ReadOnlySpan<T> initialData, GPUBufferUsageFlags usage, string label = "")
    {
        _ctx = ctx;
        Usage = usage;
        Label = label;
        Allocate(Math.Max(1, initialData.Length));
        if (!initialData.IsEmpty)
            Upload(initialData);
    }

    private void Allocate(int count)
    {
        if (Handle != IntPtr.Zero)
        {
            ReleaseGPUBuffer(_ctx.Device, Handle);
            Handle = IntPtr.Zero;
        }

        Count = Math.Max(1, count);
        ulong rawSize = (ulong)Count * (ulong)sizeof(T);
        SizeInBytes = checked((uint)Math.Max(4UL, (rawSize + 3UL) & ~3UL));

        var desc = new GPUBufferCreateInfo
        {
            Usage = Usage,
            Size = SizeInBytes
        };
        Handle = SdlGpuContext.Check(CreateGPUBuffer(_ctx.Device, in desc));
        if (!string.IsNullOrEmpty(Label))
            SetGPUBufferName(_ctx.Device, Handle, Label);
        Version++;
    }

    public bool EnsureCapacity(int neededCount)
    {
        if (neededCount <= Count && Handle != IntPtr.Zero)
            return false;

        Allocate(neededCount);
        return true;
    }

    public void Upload(ReadOnlySpan<T> data, uint dstOffsetElements = 0)
    {
        if (data.IsEmpty)
            return;

        ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(data);
        uint dstOffsetBytes = checked(dstOffsetElements * (uint)sizeof(T));
        uint byteSize = checked((uint)bytes.Length);

        _ctx.Upload(bytes, (pass, transfer) =>
        {
            var src = new GPUTransferBufferLocation
            {
                TransferBuffer = transfer,
                Offset = 0
            };
            var dst = new GPUBufferRegion
            {
                Buffer = Handle,
                Offset = dstOffsetBytes,
                Size = byteSize
            };
            UploadToGPUBuffer(pass, in src, in dst, false);
        });
    }

    public void UploadSingle(in T value, uint dstOffsetElements = 0)
    {
        Upload(MemoryMarshal.CreateReadOnlySpan(ref Unsafe.AsRef(in value), 1), dstOffsetElements);
    }

    public GPUStorageBufferReadWriteBinding AsReadWriteBinding(bool cycle = false) => new()
    {
        Buffer = Handle,
        Cycle = cycle ? (byte)1 : (byte)0
    };

    public void Dispose()
    {
        if (Handle != IntPtr.Zero)
        {
            ReleaseGPUBuffer(_ctx.Device, Handle);
            Handle = IntPtr.Zero;
        }
    }
}
