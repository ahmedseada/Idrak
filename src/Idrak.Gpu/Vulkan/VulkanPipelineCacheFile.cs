// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// Idrak's own pipeline cache on disk: the driver's data of the device's VkPipelineCache (vkGetPipelineCacheData), one
/// file a device (<c>vulkan-pipelines-DEVICE.bin</c>) in the Vulkan tuning cache's folder (IDRAK_VULKAN_TUNING_CACHE, as
/// <see cref="VulkanBackend.TuningCacheFile"/> names it), so a process after a library update compiles only the kernels
/// that changed, whatever room the driver's own cache has left. A file holds the identity it was made under (the device's
/// UUID, the driver's UUID and version, the vendor and device IDs and the pipeline cache UUID the device reports) and the
/// SHA-256 of the driver's data before the data; it is read only where every one is this device's and the data's own
/// header (VkPipelineCacheHeaderVersionOne, as Vulkan requires) names the same device and pipeline cache UUID. A file of
/// another driver (stale), of another device (foreign), cut short, changed on disk, of another format or past the size
/// bound is deleted, and the cache starts empty. IDRAK_VULKAN_PIPELINE_CACHE=0 keeps none (the driver's cache alone);
/// IDRAK_VULKAN_PIPELINE_CACHE_MB bounds a file.
/// </summary>
internal static class VulkanPipelineCacheFile
{
    // A file: this magic, the identity, the data's length, the data's SHA-256, then the data.
    private static ReadOnlySpan<byte> Magic => "IDRKVKP1"u8;

    /// <summary>The bytes before the data: the magic, the device and driver UUIDs, the driver version, vendor and device IDs, the pipeline cache UUID, the data's length and its SHA-256.</summary>
    internal const int HeaderBytes = 8 + 16 + 16 + 4 + 4 + 4 + 16 + 8 + 32;

    /// <summary>The driver data's own header (VkPipelineCacheHeaderVersionOne): its size, its version, the vendor and device IDs, the pipeline cache UUID.</summary>
    internal const int DriverHeaderBytes = 32;

    /// <summary>The most bytes a file holds where IDRAK_VULKAN_PIPELINE_CACHE_MB does not say.</summary>
    internal const long DefaultMaxBytes = 1L << 30;

    /// <summary>What a pipeline cache is made under: the device, its driver and the pipeline caches the driver reads.</summary>
    internal readonly record struct Identity(Guid Device, Guid Driver, uint DriverVersion, uint VendorId, uint DeviceId, Guid PipelineCache)
    {
        /// <summary>The identity of the device <paramref name="facts"/> describe.</summary>
        public static Identity Of(VulkanDeviceFacts facts) =>
            new(facts.DeviceUuid, facts.DriverUuid, facts.DriverVersion, facts.VendorId, facts.DeviceId, facts.PipelineCacheUuid);
    }

    /// <summary>Whether a pipeline cache file is kept (IDRAK_VULKAN_PIPELINE_CACHE: 0, false, off or no keeps none).</summary>
    internal static bool Enabled => !Idrak.Abstraction.Devices.TuningFiles.IsOff(Environment.GetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE"));

    /// <summary>The most bytes of driver data a file holds (IDRAK_VULKAN_PIPELINE_CACHE_MB in MiB, else <see cref="DefaultMaxBytes"/>).</summary>
    internal static long MaxBytes =>
        Environment.GetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_CACHE_MB") is { Length: > 0 } text
        && long.TryParse(text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long mb) && mb >= 0 && mb <= long.MaxValue >> 20
            ? mb << 20 : DefaultMaxBytes;

    /// <summary>
    /// The file a device's pipelines are kept in: beside the Vulkan tuning cache (<paramref name="tuningFile"/>), named by
    /// the device (<paramref name="deviceKey"/>, VulkanBackend.DeviceKey); null where the tuning cache keeps nothing or the
    /// setting is off.
    /// </summary>
    internal static string? PathFor(string? tuningFile, string deviceKey) =>
        tuningFile is null || !Enabled ? null
            : Path.Combine(Path.GetDirectoryName(Path.GetFullPath(tuningFile)) ?? ".", $"vulkan-pipelines-{deviceKey}.bin");

    /// <summary>
    /// The kept driver data of <paramref name="path"/> for the device <paramref name="identity"/> names, or null: none kept,
    /// or one refused (<paramref name="refusal"/> says why; the file deleted), so the cache starts empty.
    /// </summary>
    internal static byte[]? Load(string path, Identity identity, long maxBytes, out string? refusal)
    {
        refusal = null;
        byte[]? data;
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }

            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            data = Read(file, identity, maxBytes, out refusal);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            refusal = $"not read: {e.Message}";
            return null;
        }

        // Deleted only once the file is closed (Windows deletes no file a handle still holds open).
        if (refusal is not null)
        {
            Delete(path);
            return null;
        }

        return data;
    }

    // A kept file's driver data, or null with why it is refused.
    private static byte[]? Read(FileStream file, Identity identity, long maxBytes, out string? refusal)
    {
        refusal = null;
        long length = file.Length;
        if (length < HeaderBytes + DriverHeaderBytes)
        {
            refusal = string.Create(CultureInfo.InvariantCulture, $"{length} bytes, shorter than a pipeline cache with its header");
            return null;
        }

        Span<byte> header = stackalloc byte[HeaderBytes];
        file.ReadExactly(header);
        if (!header[..Magic.Length].SequenceEqual(Magic))
        {
            refusal = "not Idrak's pipeline cache (another format)";
            return null;
        }

        var kept = IdentityIn(header);
        if (kept.Device != identity.Device || kept.VendorId != identity.VendorId || kept.DeviceId != identity.DeviceId)
        {
            refusal = "made on another device (foreign)";
            return null;
        }

        if (kept.Driver != identity.Driver || kept.DriverVersion != identity.DriverVersion || kept.PipelineCache != identity.PipelineCache)
        {
            refusal = "made by another driver (stale)";
            return null;
        }

        long count = BinaryPrimitives.ReadInt64LittleEndian(header[68..]);
        if (count != length - HeaderBytes)
        {
            refusal = string.Create(CultureInfo.InvariantCulture, $"{length - HeaderBytes} bytes of data where its header states {count} (cut short or padded)");
            return null;
        }

        if (count > maxBytes || count > Array.MaxLength)
        {
            refusal = string.Create(CultureInfo.InvariantCulture, $"{count} bytes, past the bound of {maxBytes} (IDRAK_VULKAN_PIPELINE_CACHE_MB)");
            return null;
        }

        var data = GC.AllocateUninitializedArray<byte>((int)count);
        file.ReadExactly(data);
        Span<byte> hash = stackalloc byte[32];
        SHA256.HashData(data, hash);
        if (!hash.SequenceEqual(header[76..]))
        {
            refusal = "its data does not match the hash stored with it (changed on disk)";
            return null;
        }

        refusal = DriverHeaderRefusal(data, identity);
        return refusal is null ? data : null;
    }

    /// <summary>
    /// Why the driver data's own header (VkPipelineCacheHeaderVersionOne: its fields least significant byte first, as
    /// Vulkan writes them) is not one this device's driver reads, or null: its size and version, the vendor and device IDs
    /// and the pipeline cache UUID.
    /// </summary>
    internal static string? DriverHeaderRefusal(ReadOnlySpan<byte> data, Identity identity)
    {
        if (data.Length < DriverHeaderBytes)
        {
            return string.Create(CultureInfo.InvariantCulture, $"the driver's data ({data.Length} bytes) is shorter than its header");
        }

        uint size = BinaryPrimitives.ReadUInt32LittleEndian(data), version = BinaryPrimitives.ReadUInt32LittleEndian(data[4..]);
        uint vendor = BinaryPrimitives.ReadUInt32LittleEndian(data[8..]), device = BinaryPrimitives.ReadUInt32LittleEndian(data[12..]);
        if (size < DriverHeaderBytes || size > data.Length)
        {
            return string.Create(CultureInfo.InvariantCulture, $"the driver's header states {size} bytes");
        }

        if (version != VulkanDriver.PipelineCacheHeaderVersionOne)
        {
            return string.Create(CultureInfo.InvariantCulture, $"the driver's header is of version {version}");
        }

        if (vendor != identity.VendorId || device != identity.DeviceId)
        {
            return "the driver's header names another device (foreign)";
        }

        return new Guid(data[16..DriverHeaderBytes]) != identity.PipelineCache ? "the driver's header names another pipeline cache UUID (stale)" : null;
    }

    /// <summary>
    /// Keeps <paramref name="data"/> (the driver's) for <paramref name="identity"/> in <paramref name="path"/>: written to a
    /// temporary file, then moved (a reader never sees half a file; another process's write is replaced whole). False where
    /// it could not be written (nothing is kept then).
    /// </summary>
    internal static bool Store(string path, Identity identity, ReadOnlySpan<byte> data)
    {
        string temporary = $"{path}.{Environment.ProcessId}.tmp";
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
            Span<byte> header = stackalloc byte[HeaderBytes];
            Magic.CopyTo(header);
            identity.Device.TryWriteBytes(header[8..24]);
            identity.Driver.TryWriteBytes(header[24..40]);
            BinaryPrimitives.WriteUInt32LittleEndian(header[40..], identity.DriverVersion);
            BinaryPrimitives.WriteUInt32LittleEndian(header[44..], identity.VendorId);
            BinaryPrimitives.WriteUInt32LittleEndian(header[48..], identity.DeviceId);
            identity.PipelineCache.TryWriteBytes(header[52..68]);
            BinaryPrimitives.WriteInt64LittleEndian(header[68..], data.Length);
            SHA256.HashData(data, header[76..]);
            using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                file.Write(header);
                file.Write(data);
            }

            File.Move(temporary, path, overwrite: true);
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Delete(temporary);
            return false;
        }
    }

    /// <summary>Deletes a kept file (errors ignored).</summary>
    internal static void Delete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    // The identity a file's header holds.
    private static Identity IdentityIn(ReadOnlySpan<byte> header) => new(
        new Guid(header[8..24]), new Guid(header[24..40]), BinaryPrimitives.ReadUInt32LittleEndian(header[40..]),
        BinaryPrimitives.ReadUInt32LittleEndian(header[44..]), BinaryPrimitives.ReadUInt32LittleEndian(header[48..]), new Guid(header[52..68]));
}
