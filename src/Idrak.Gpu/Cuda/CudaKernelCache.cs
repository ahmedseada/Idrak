// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Security.Cryptography;
using System.Text;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// CUDA kernel modules compiled by the driver's linker (PTX to a cubin, ComputeResources.CudaParallelCompile) kept on disk,
/// so a module compiles once per device, driver and library build rather than at every start, as HIP's code objects are
/// kept (HipKernelCache). One cubin per key, in the library's cache folder (ComputeResources.CacheFolder: IDRAK_CACHE, or
/// ~/.cache/idrak) under cuda/kernels/; the key hashes everything the cubin depends on: the module's PTX text, the device
/// (its name and compute target), the driver (its CUDA version and release) and the library's version. A file of another
/// key is never read. Each file holds the SHA-256 of its cubin before it (<see cref="Store"/>, written to a temporary file
/// and moved: a reader or another process never sees half a file): one whose contents no longer match is deleted and the
/// module compiled again, never loaded; one the driver refuses is deleted the same way (<see cref="Delete"/>). Past
/// ComputeResources.CudaKernelCacheBytes the least recently written files go. IDRAK_CUDA_KERNEL_CACHE=0 keeps nothing (the
/// driver's own compile then), IDRAK_CUDA_KERNEL_CACHE=folder moves it.
/// </summary>
internal sealed class CudaKernelCache(string? folder)
{
    /// <summary>Bumped when the way a key is formed, or a file is laid out, changes.</summary>
    private const int FormatVersion = 1;

    // A file: this magic, the SHA-256 of the cubin, then the cubin.
    private static ReadOnlySpan<byte> Magic => "IDRKCUB1"u8;

    private const int HashBytes = 32;

    private static int HeaderBytes => Magic.Length + HashBytes;

    // Files trimmed at most once a store this many bytes apart (the folder listed only then).
    private long _sinceTrim = long.MaxValue;

    /// <summary>Why the last <see cref="Load"/> refused a kept file (its contents did not match its hash), or null.</summary>
    public string? LastRefusal { get; private set; }

    /// <summary>The folder cubins are kept in (null: none kept).</summary>
    public string? Folder { get; } = folder;

    /// <summary>The cache the environment asks for.</summary>
    public static CudaKernelCache FromEnvironment() => new(DefaultFolder());

    // Tests pass the environment read (then its IDRAK_CACHE, when given, stands for the cache folder).
    internal static string? DefaultFolder(Func<string, string?>? environment = null)
    {
        string? setting = (environment ?? Environment.GetEnvironmentVariable)("IDRAK_CUDA_KERNEL_CACHE");
        if (Idrak.Abstraction.Devices.TuningFiles.IsOff(setting))
        {
            return null;
        }

        if (!string.IsNullOrEmpty(setting))
        {
            return setting;
        }

        string root = environment?.Invoke("IDRAK_CACHE") is { Length: > 0 } cache ? cache : ComputeResources.CacheFolder;
        return Path.Combine(root, "cuda", "kernels");
    }

    /// <summary>
    /// The key of a module's cubin: a hash of its <paramref name="ptx"/> text, the <paramref name="device"/> (name and
    /// compute target), the <paramref name="driver"/> (CUDA version and release) and the library's version.
    /// </summary>
    public static string Key(string ptx, string device, string driver)
    {
        ArgumentNullException.ThrowIfNull(ptx);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(Encoding.UTF8.GetBytes(new StringBuilder()
            .Append(FormatVersion).Append('\n')
            .Append(typeof(CudaKernelCache).Assembly.GetName().Version).Append('\n')
            .Append(device).Append('\n')
            .Append(driver).Append('\n')
            .Append(ptx.Length).Append('\n').ToString()));
        hash.AppendData(Encoding.UTF8.GetBytes(ptx));
        return Convert.ToHexStringLower(hash.GetHashAndReset())[..32];
    }

    /// <summary>The file a key's cubin is kept in (null when nothing is kept).</summary>
    public string? PathOf(string key, string target)
    {
        if (Folder is null)
        {
            return null;
        }

        var name = new StringBuilder();
        foreach (char c in target.Length > 0 ? target : "current")
        {
            name.Append(char.IsAsciiLetterOrDigit(c) || c is '-' or '.' ? c : '_');
        }

        return Path.Combine(Folder, $"{name}-{key}.cubin");
    }

    /// <summary>
    /// The kept cubin of a key, or null: none kept, or one whose contents do not match the hash stored with it (deleted, so
    /// it is compiled again; <see cref="LastRefusal"/> says why).
    /// </summary>
    public byte[]? Load(string key, string target)
    {
        LastRefusal = null;
        string? refusal;
        byte[]? code;
        string path;
        try
        {
            if (PathOf(key, target) is not { } kept || !File.Exists(kept))
            {
                return null;
            }

            path = kept;
            using (var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                code = Read(file, out refusal);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }

        // Refused only once the file is closed: Windows deletes no file a handle (this read's) still holds open.
        return refusal is null ? code : Refuse(path, refusal);
    }

    // A kept file's cubin, or null with why it is refused (its length, no hash, contents that do not match it).
    private static byte[]? Read(FileStream file, out string? refusal)
    {
        refusal = null;
        long length = file.Length;
        Span<byte> header = stackalloc byte[Magic.Length + HashBytes];
        if (length <= HeaderBytes || length - HeaderBytes > Array.MaxLength)
        {
            refusal = $"{length} bytes, not a cubin with its hash";
            return null;
        }

        file.ReadExactly(header);
        if (!header[..Magic.Length].SequenceEqual(Magic))
        {
            refusal = "no content hash (another format)";
            return null;
        }

        byte[] code = GC.AllocateUninitializedArray<byte>((int)(length - HeaderBytes));
        file.ReadExactly(code);
        Span<byte> hash = stackalloc byte[HashBytes];
        SHA256.HashData(code, hash);
        if (!hash.SequenceEqual(header[Magic.Length..]))
        {
            refusal = "its contents do not match the hash stored with them";
            return null;
        }

        return code;
    }

    // A kept file that must not be loaded: deleted (compiled again by the caller), the reason kept for diagnostics.
    private byte[]? Refuse(string path, string reason)
    {
        LastRefusal = $"{path}: {reason}; compiled again";
        try
        {
            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }

        return null;
    }

    /// <summary>
    /// Keeps a cubin with the SHA-256 of its contents before it (written to a temporary file, then moved: a reader never
    /// sees half a file), then trims the folder to ComputeResources.CudaKernelCacheBytes; errors are ignored.
    /// </summary>
    public void Store(string key, string target, byte[] code)
    {
        if (PathOf(key, target) is not { } path)
        {
            return;
        }

        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            string temporary = $"{path}.{Environment.ProcessId}.{Environment.CurrentManagedThreadId}.tmp";
            Span<byte> header = stackalloc byte[Magic.Length + HashBytes];
            Magic.CopyTo(header);
            SHA256.HashData(code, header[Magic.Length..]);
            using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                file.Write(header);
                file.Write(code);
            }

            File.Move(temporary, path, overwrite: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return;
        }

        long since = Interlocked.Add(ref _sinceTrim, code.Length + HeaderBytes);
        if (since >= ComputeResources.CudaKernelCacheBytes / 16 || since < 0)
        {
            Interlocked.Exchange(ref _sinceTrim, 0);
            Trim(ComputeResources.CudaKernelCacheBytes);
        }
    }

    /// <summary>
    /// Deletes the least recently written cubins until the folder holds at most <paramref name="limit"/> bytes of them
    /// (other files left as they are); errors are ignored. The bytes it holds after.
    /// </summary>
    internal long Trim(long limit)
    {
        if (Folder is null || !Directory.Exists(Folder))
        {
            return 0;
        }

        try
        {
            var files = new DirectoryInfo(Folder).GetFiles("*.cubin").OrderBy(f => f.LastWriteTimeUtc).ToList();
            long total = files.Sum(f => f.Length);
            foreach (var file in files)
            {
                if (total <= limit)
                {
                    break;
                }

                try
                {
                    long length = file.Length;
                    file.Delete();
                    total -= length;
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                }
            }

            return total;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return 0;
        }
    }

    /// <summary>Forgets a key's cubin (one the driver refused).</summary>
    public void Delete(string key, string target)
    {
        try
        {
            if (PathOf(key, target) is { } path)
            {
                File.Delete(path);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }
}
