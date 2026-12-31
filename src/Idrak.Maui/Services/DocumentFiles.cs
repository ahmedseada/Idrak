// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Microsoft.Maui.Devices;
using Microsoft.Maui.Storage;

namespace Idrak.Maui;

/// <summary>A document file the labs read: where it is, what it is called, and whether it is the app's own copy.</summary>
/// <param name="Path">The file.</param>
/// <param name="Name">Its name as shown and as the model reads it ("report.pdf").</param>
/// <param name="IsCopy">Whether the app copied it into its cache (a file the system gives as a stream only): removed when the document is closed.</param>
public sealed record DocumentFile(string Path, string Name, bool IsCopy = false);

/// <summary>
/// Document files for the labs: picked with MAUI's file picker (the types are the extensions and media types of the formats
/// registered in <see cref="DocumentFormats"/>: PDF, and whatever an app registers), opened by the library, and read as the
/// app's document setting says (<see cref="IdrakMauiOptions.DocumentInput"/>).
/// </summary>
public static class DocumentFiles
{
    /// <summary>The documents the library reads, with their extensions: "pdf (.pdf)".</summary>
    public static string Readable() => string.Join(", ", DocumentFormats.Names.Select(n => $"{n} ({string.Join(", ", DocumentFormats.Get(n).Extensions)})"));

    /// <summary>
    /// A document picked with <paramref name="picker"/> (null: MAUI's), or null when none was; one the system gives as a
    /// stream only (a content URI) is copied into the cache once.
    /// </summary>
    /// <exception cref="IOException">The picker or the copy failed (the message says why).</exception>
    public static async Task<DocumentFile?> PickAsync(IFilePicker? picker = null, CancellationToken cancellationToken = default)
    {
        FileResult? picked;
        try
        {
            picked = await (picker ?? FilePicker.Default).PickAsync(new PickOptions { PickerTitle = "A document to read", FileTypes = Types() }).ConfigureAwait(true);
        }
        catch (Exception e) when (e is not OutOfMemoryException and not OperationCanceledException)
        {
            throw new IOException($"No document could be picked: {e.Message}", e);
        }

        if (picked is null)
        {
            return null;
        }

        string name = Path.GetFileName(picked.FileName) is { Length: > 0 } file ? file : "document";
        if (picked.FullPath is { Length: > 0 } path && File.Exists(path))
        {
            return new DocumentFile(path, name);
        }

        string folder = Path.Combine(ComputeResources.CacheFolder, "documents");
        Directory.CreateDirectory(folder);
        string copy = Path.Combine(folder, Guid.NewGuid().ToString("N") + Path.GetExtension(name));
        try
        {
            await using var from = await picked.OpenReadAsync().ConfigureAwait(true);
            await using var to = File.Create(copy);
            await from.CopyToAsync(to, cancellationToken).ConfigureAwait(true);
        }
        catch
        {
            Remove(copy);
            throw;
        }

        return new DocumentFile(copy, name, IsCopy: true);
    }

    /// <summary>The file types a picker offers: the registered formats' extensions, or their media types where the system asks for those.</summary>
    public static FilePickerFileType Types() => new(new Dictionary<DevicePlatform, IEnumerable<string>>
    {
        [DevicePlatform.Android] = [.. DocumentFormats.MediaTypes],
        [DevicePlatform.iOS] = ["public.data"],                                  // any file: the library knows a document by its bytes
        [DevicePlatform.MacCatalyst] = ["public.data"],
        [DevicePlatform.WinUI] = [.. DocumentFormats.Extensions],
    });

    /// <summary>
    /// How documents are read with the setting's text: <see cref="DocumentInputSettings"/> as "key=value" with ";" between
    /// them ("dpi=200; max_pages=20"), over the library's defaults, each page given as <paramref name="mode"/> unless the text
    /// says otherwise ("as=text"). Null or empty: the defaults.
    /// </summary>
    /// <exception cref="FormatException">Not such a text, or a value a setting does not take (the message says which).</exception>
    public static DocumentInputOptions Options(string? settings, string? mode = null)
    {
        var options = mode is null ? new DocumentInputOptions() : new DocumentInputOptions { Mode = mode };
        foreach (string setting in (settings ?? "").Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int equals = setting.IndexOf('=', StringComparison.Ordinal);
            if (equals <= 0)
            {
                throw new FormatException($"'{setting}' is not key=value; the keys are {string.Join(", ", DocumentInputSettings.Names)}.");
            }

            try
            {
                options = DocumentInputSettings.With(options, setting[..equals], setting[(equals + 1)..].Trim());
            }
            catch (ArgumentException e)
            {
                throw new FormatException(e.Message, e);
            }
        }

        return options;
    }

    // A copy the app made, taken away; one that cannot be is left for the cache's own cleaning.
    internal static void Remove(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Still open elsewhere, or gone already.
        }
    }
}
