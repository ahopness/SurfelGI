using System.Runtime.InteropServices;
using static SDL3.SDL;

namespace SurfelGI.Core;

public sealed unsafe class SdlGpuContext : IDisposable
{
    public IntPtr Window { get; }
    public IntPtr Device { get; }
    public GPUTextureFormat SwapchainFormat { get; private set; }
    public bool EncodeSrgb { get; private set; }
    public int Width { get; private set; }
    public int Height { get; private set; }
    public uint FrameIndex { get; set; }

    public SdlGpuContext(IntPtr window, bool debugMode = true)
    {
        Window = window;
        Device = Check(CreateGPUDevice(
            GPUShaderFormat.SPIRV | GPUShaderFormat.DXIL | GPUShaderFormat.MSL,
            debugMode,
            null));

        if (!ClaimWindowForGPUDevice(Device, window))
        {
            DestroyGPUDevice(Device);
            throw new InvalidOperationException(GetError());
        }

        SwapchainFormat = GetGPUSwapchainTextureFormat(Device, Window);
        EncodeSrgb = SwapchainFormat is not (GPUTextureFormat.R8G8B8A8UnormSRGB or GPUTextureFormat.B8G8R8A8UnormSRGB);

        GetWindowSizeInPixels(Window, out int w, out int h);
        Width = Math.Max(1, w);
        Height = Math.Max(1, h);
    }

    public SdlGpuContext(bool debugMode = true)
    {
        Window = IntPtr.Zero;
        Device = Check(CreateGPUDevice(
            GPUShaderFormat.SPIRV | GPUShaderFormat.DXIL | GPUShaderFormat.MSL,
            debugMode,
            null));

        SwapchainFormat = GPUTextureFormat.R8G8B8A8Unorm;
        EncodeSrgb = true;
        Width = 1280;
        Height = 720;
    }

    public void UpdateDimensions(int width, int height)
    {
        Width = Math.Max(1, width);
        Height = Math.Max(1, height);
    }

    public void WaitIdle()
    {
        WaitForGPUIdle(Device);
    }

    public void Upload(ReadOnlySpan<byte> bytes, Action<IntPtr, IntPtr> copy)
    {
        if (bytes.IsEmpty)
            return;

        uint size = checked((uint)bytes.Length);
        var info = new GPUTransferBufferCreateInfo
        {
            Usage = GPUTransferBufferUsage.Upload,
            Size = size
        };
        IntPtr transfer = Check(CreateGPUTransferBuffer(Device, in info));
        try
        {
            IntPtr ptr = Check(MapGPUTransferBuffer(Device, transfer, false));
            bytes.CopyTo(new Span<byte>((void*)ptr, bytes.Length));
            UnmapGPUTransferBuffer(Device, transfer);

            IntPtr command = Check(AcquireGPUCommandBuffer(Device));
            IntPtr pass = Check(BeginGPUCopyPass(command));
            copy(pass, transfer);
            EndGPUCopyPass(pass);
            Check(SubmitGPUCommandBuffer(command));
        }
        finally
        {
            ReleaseGPUTransferBuffer(Device, transfer);
        }
    }

    public byte[] Download(uint byteSize, Action<IntPtr, IntPtr> copy)
    {
        if (byteSize == 0)
            return Array.Empty<byte>();

        var info = new GPUTransferBufferCreateInfo
        {
            Usage = GPUTransferBufferUsage.Download,
            Size = byteSize
        };
        IntPtr transfer = Check(CreateGPUTransferBuffer(Device, in info));
        try
        {
            IntPtr command = Check(AcquireGPUCommandBuffer(Device));
            IntPtr pass = Check(BeginGPUCopyPass(command));
            copy(pass, transfer);
            EndGPUCopyPass(pass);

            IntPtr fence = Check(SubmitGPUCommandBufferAndAcquireFence(command));
            try
            {
                Check(WaitForGPUFences(Device, true, [fence], 1));
            }
            finally
            {
                ReleaseGPUFence(Device, fence);
            }

            IntPtr ptr = Check(MapGPUTransferBuffer(Device, transfer, false));
            byte[] result = new byte[byteSize];
            new ReadOnlySpan<byte>((void*)ptr, checked((int)byteSize)).CopyTo(result);
            UnmapGPUTransferBuffer(Device, transfer);
            return result;
        }
        finally
        {
            ReleaseGPUTransferBuffer(Device, transfer);
        }
    }

    public static IntPtr Check(IntPtr handle) =>
        handle != IntPtr.Zero
            ? handle
            : throw new InvalidOperationException(GetError());

    public static void Check(bool success)
    {
        if (!success)
            throw new InvalidOperationException(GetError());
    }

    public void Dispose()
    {
        WaitForGPUIdle(Device);
        if (Window != IntPtr.Zero)
            ReleaseWindowFromGPUDevice(Device, Window);
        DestroyGPUDevice(Device);
    }
}
