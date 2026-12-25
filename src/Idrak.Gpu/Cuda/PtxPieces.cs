// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

/// <summary>
/// A module's PTX cut by kernel into pieces the driver's linker compiles side by side (CudaBackend.LoadThroughCache), each
/// a module of its own: the linker compiles one text on one thread, so a module of many kernels, compiled whole, held its
/// load for seconds on one thread while the others had nothing to do. Each piece is the text before the module's first
/// kernel (its version, target and declarations) and whole kernels, in the order the module writes them, the kernels shared
/// out so the pieces' texts are as even as they can be (the largest first, each to the piece holding the least so far).
/// The linker compiles each kernel on its own: where the module declares no function and no global variable (no code or
/// state two kernels could share), a kernel's code is the same in a piece as in the whole module. A dynamic shared memory
/// array the module declares between its kernels (.extern .shared: a name for the block's shared memory, no storage) is
/// declared at the head of every piece; a module that declares anything else between its kernels stays whole.
/// </summary>
internal static class PtxPieces
{
    // The directives a kernel's head may hold at a line's start after its parameters (its launch bounds and the like).
    private static readonly string[] KernelHeads =
        [".maxntid", ".reqntid", ".minnctapersm", ".maxnctapersm", ".maxnreg", ".reqnctapercluster", ".explicitcluster", ".maxclusterrank",
         ".blocksareclusters", ".noreturn", ".pragma"];

    // What the text before the first kernel may not declare: code or state two kernels could share.
    private static readonly string[] Shared = [".func", ".global", ".weak", ".common", ".alias"];

    /// <summary>
    /// The pieces of <paramref name="ptx"/>: at most <paramref name="most"/>, each holding at least about
    /// <paramref name="least"/> characters of it (ComputeResources.CudaModulePieceBytes), and in <paramref name="kernels"/>
    /// the kernels each holds; the text alone (and null) where it holds one kernel, where <paramref name="most"/> or its size
    /// leaves one piece, or where it declares anything but kernels (and dynamic shared memory arrays) after its first one, or
    /// code or a global variable before it.
    /// </summary>
    public static string[] Of(string ptx, int most, long least, out string[][]? kernels)
    {
        kernels = null;
        if (most < 2 || least <= 0 || ptx.Length < 2 * least)
        {
            return [ptx];
        }

        var starts = new List<int>();
        var names = new List<string>();
        var hoisted = new List<(int Start, int Length)>();                // the .extern .shared lines between kernels
        ReadOnlySpan<char> text = ptx;
        for (int at = 0; at < text.Length;)
        {
            int end = text[at..].IndexOf('\n');
            end = end < 0 ? text.Length : at + end;
            var line = text[at..end].TrimEnd('\r');
            if (line.Length > 0 && line[0] == '.')
            {
                if (KernelName(line) is { } name)
                {
                    starts.Add(at);
                    names.Add(name);
                }
                else if (starts.Count > 0 && ExternShared(line))
                {
                    hoisted.Add((at, Math.Min(end + 1, text.Length) - at));
                }
                else if (starts.Count == 0 ? Declares(line, Shared) : !Declares(line, KernelHeads))
                {
                    return [ptx];                                          // something besides kernels: whole
                }
            }

            at = end + 1;
        }

        int pieces = (int)Math.Min(Math.Min(most, starts.Count), ptx.Length / least);
        if (pieces < 2)
        {
            return [ptx];
        }

        // Each kernel's text, its own lines from its start to the next kernel's (the hoisted lines left out), and the head
        // every piece starts with: the text before the first kernel, then the hoisted lines (each ending its line).
        int count = starts.Count;
        var lengths = new int[count];
        int hoistedAt = 0;
        for (int i = 0; i < count; i++)
        {
            int to = i + 1 < count ? starts[i + 1] : ptx.Length;
            lengths[i] = to - starts[i];
            for (; hoistedAt < hoisted.Count && hoisted[hoistedAt].Start < to; hoistedAt++)
            {
                lengths[i] -= hoisted[hoistedAt].Length;
            }
        }

        var head = new System.Text.StringBuilder(ptx, 0, starts[0], starts[0] + hoisted.Sum(h => h.Length + 1));
        foreach (var (start, length) in hoisted)
        {
            head.Append(ptx, start, length);
            if (ptx[start + length - 1] != '\n')
            {
                head.Append('\n');
            }
        }

        string prelude = head.ToString();
        var order = new int[count];
        for (int i = 0; i < count; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (a, b) => lengths[a] != lengths[b] ? lengths[b].CompareTo(lengths[a]) : a.CompareTo(b));
        var pieceOf = new int[count];
        var held = new long[pieces];
        foreach (int i in order)
        {
            int lightest = 0;
            for (int p = 1; p < pieces; p++)
            {
                lightest = held[p] < held[lightest] ? p : lightest;
            }

            pieceOf[i] = lightest;
            held[lightest] += lengths[i];
        }

        var made = new string[pieces];
        kernels = new string[pieces][];
        for (int p = 0; p < pieces; p++)
        {
            var mine = new List<int>();
            for (int i = 0; i < count; i++)
            {
                if (pieceOf[i] == p)
                {
                    mine.Add(i);
                }
            }

            kernels[p] = [.. mine.Select(i => names[i])];
            made[p] = string.Create(prelude.Length + (int)held[p], (Ptx: ptx, Prelude: prelude, Starts: starts, Hoisted: hoisted, Mine: mine), static (span, state) =>
            {
                state.Prelude.AsSpan().CopyTo(span);
                int written = state.Prelude.Length;
                foreach (int i in state.Mine)
                {
                    // The kernel's text, the hoisted lines within it left out.
                    int from = state.Starts[i], to = i + 1 < state.Starts.Count ? state.Starts[i + 1] : state.Ptx.Length;
                    foreach (var (start, length) in state.Hoisted)
                    {
                        if (start >= from && start < to)
                        {
                            state.Ptx.AsSpan(from, start - from).CopyTo(span[written..]);
                            written += start - from;
                            from = start + length;
                        }
                    }

                    state.Ptx.AsSpan(from, to - from).CopyTo(span[written..]);
                    written += to - from;
                }
            });
        }

        return made;
    }

    // Whether the line declares a dynamic shared memory array (".extern .shared ...").
    private static bool ExternShared(ReadOnlySpan<char> line)
    {
        if (!line.StartsWith(".extern", StringComparison.Ordinal) || line.Length == ".extern".Length || line[".extern".Length] is not (' ' or '\t'))
        {
            return false;
        }

        var rest = line[".extern".Length..].TrimStart();
        return rest.StartsWith(".shared", StringComparison.Ordinal) && rest.Length > ".shared".Length && rest[".shared".Length] is ' ' or '\t';
    }

    // The kernel a line declares (".visible .entry name(" or ".entry name("), or null.
    private static string? KernelName(ReadOnlySpan<char> line)
    {
        if (line.StartsWith(".visible ", StringComparison.Ordinal))
        {
            line = line[".visible ".Length..].TrimStart();
        }

        if (!line.StartsWith(".entry ", StringComparison.Ordinal))
        {
            return null;
        }

        line = line[".entry ".Length..].TrimStart();
        int end = line.IndexOfAny('(', ' ', '\t');
        return end == 0 ? null : (end < 0 ? line : line[..end]).ToString();
    }

    // Whether the line starts with one of `directives`, after any of the linkage directives before it (".visible .func").
    private static bool Declares(ReadOnlySpan<char> line, string[] directives)
    {
        foreach (string linkage in (ReadOnlySpan<string>)[".visible ", ".extern "])
        {
            if (line.StartsWith(linkage, StringComparison.Ordinal))
            {
                line = line[linkage.Length..].TrimStart();
            }
        }

        foreach (string directive in directives)
        {
            if (line.StartsWith(directive, StringComparison.Ordinal) && (line.Length == directive.Length || line[directive.Length] is ' ' or '\t' or ';'))
            {
                return true;
            }
        }

        return false;
    }
}
