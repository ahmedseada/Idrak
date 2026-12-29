// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Hip;

/// <summary>
/// A kernel text without a branch brought down to a number of vector registers: where more hold live values, the one read
/// again last goes to the thread's part of local memory and comes back in a register of its own just before that read. What
/// a program holds beyond a device's registers then costs reads of local memory, not the kernel.
/// <para>
/// Only a register written once by one instruction, alone (no part of a range) and read outside the parts where some lanes are
/// off is moved; the others stay (an address, a few words stored together). The kernel must use no local memory of its own.
/// </para>
/// </summary>
internal static class GcnSpill
{
    // The bytes of local memory an instruction's constant reaches.
    private const int MostReach = 65536;

    // Reads of a basic block take no register another of its reads wrote: a new one every so many.
    private const int ReadsTogether = 16;

    private sealed class Register
    {
        /// <summary>The lines that read it, in order, and how many are behind.</summary>
        public List<int> Reads { get; } = [];

        public int Passed;

        public int Writes;

        /// <summary>Whether it must stay where it is.</summary>
        public bool Fixed;

        /// <summary>The register that holds it now (null: in its slot), and its slot (-1: none yet).</summary>
        public int? Now;

        public int Slot = -1;

        public int NextRead => Passed < Reads.Count ? Reads[Passed] : int.MaxValue;
    }

    /// <summary>
    /// <paramref name="kernel"/>, of blocks of <paramref name="threads"/>, with at most <paramref name="most"/> vector registers alive at
    /// once in <paramref name="localMemory"/> bytes at most a block; <paramref name="tid"/>: its thread's index in the block (a register
    /// written once, at the start). Null when not enough can be moved, or it takes more.
    /// </summary>
    public static GcnKernelSource? Fit(GcnKernelSource kernel, int most, string tid, int threads, int localMemory)
    {
        int slotBytes = 4 * threads, mostSlots = Math.Min(localMemory, MostReach) / slotBytes;
        string[] lines = Encoding.UTF8.GetString(kernel.Text).Split('\n');
        var registers = new Dictionary<int, Register>();
        Register Of(int id) => registers.TryGetValue(id, out var known) ? known : registers[id] = new();
        bool partial = false;
        int next = 0;
        var tokens = Array.ConvertAll(lines, Tokens);
        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i].TrimStart();
            if (line.StartsWith("s_cbranch", StringComparison.Ordinal) || line.StartsWith("s_branch", StringComparison.Ordinal))
            {
                throw new ArgumentException($"{kernel.Name} branches: {line}", nameof(kernel));
            }

            partial = line.StartsWith("s_and_saveexec", StringComparison.Ordinal) || (partial && !line.StartsWith("s_mov_b64 exec", StringComparison.Ordinal));
            foreach (var t in tokens[i])
            {
                for (int id = t.First; id < t.First + t.Count; id++)
                {
                    var r = Of(id);
                    r.Fixed |= t.Count > 1 || partial;
                    r.Writes += t.Written ? 1 : 0;
                    r.Fixed |= r.Writes > 1;
                    if (!t.Written && (r.Reads.Count == 0 || r.Reads[^1] != i))
                    {
                        r.Reads.Add(i);
                    }

                    next = Math.Max(next, id + 1);
                }
            }
        }

        var free = new Stack<int>();
        int slots = 0, reads = 0, labels = 0, address = next++;
        var alive = new HashSet<Register>();
        var text = new StringBuilder(kernel.Text.Length + kernel.Text.Length / 4);
        bool placed = false;
        for (int i = 0; i < lines.Length; i++)
        {
            var here = new HashSet<Register>();
            foreach (var t in tokens[i])
            {
                for (int id = t.First; id < t.First + t.Count; id++)
                {
                    here.Add(registers[id]);
                }
            }

            // Room for what the line reads back and what it writes.
            int wanted = here.Count(r => !alive.Contains(r));
            while (alive.Count + wanted > most - 1)
            {
                Register? victim = null;
                foreach (var r in alive)
                {
                    if (!r.Fixed && !here.Contains(r) && (victim is null || r.NextRead > victim.NextRead))
                    {
                        victim = r;
                    }
                }

                if (victim is null || !placed)
                {
                    return null;
                }

                if (victim.Slot < 0)
                {
                    victim.Slot = free.TryPop(out int left) ? left : slots++;
                    if (slots > mostSlots)
                    {
                        return null;
                    }

                    Line($"  ds_write_b32 %v{address}, %v{victim.Now}{Offset(victim.Slot)}");
                }

                victim.Now = null;
                alive.Remove(victim);
            }

            foreach (var r in here)
            {
                if (r.Slot >= 0 && r.Now is null)
                {
                    if (++reads % ReadsTogether == 0)
                    {
                        Line($".Lspill{labels++}:");
                    }

                    r.Now = next++;
                    alive.Add(r);
                    Line($"  ds_read_b32 %v{r.Now}, %v{address}{Offset(r.Slot)}");
                }
            }

            // The line with its registers where they are now.
            int from = 0;
            foreach (var t in tokens[i])
            {
                if (t.Count == 1)
                {
                    var r = registers[t.First];
                    r.Now ??= t.First;
                    text.Append(lines[i], from, t.At - from).Append(CultureInfo.InvariantCulture, $"%v{r.Now}");
                    from = t.At + t.Length;
                }
            }

            text.Append(lines[i], from, lines[i].Length - from);
            if (i < lines.Length - 1)
            {
                text.Append('\n');
            }

            foreach (var r in here)
            {
                alive.Add(r);
                while (r.Passed < r.Reads.Count && r.Reads[r.Passed] <= i)
                {
                    r.Passed++;
                }

                if (r.Passed == r.Reads.Count)
                {
                    alive.Remove(r);
                    if (r.Slot >= 0)
                    {
                        free.Push(r.Slot);
                        r.Slot = -1;
                    }
                }
            }

            // The thread's own slots start where its index is known.
            if (!placed && tokens[i].Any(t => t.Written && t.Count == 1 && lines[i].AsSpan(t.At, t.Length).SequenceEqual(tid)))
            {
                Line($"  v_lshlrev_b32_e32 %v{address}, 2, {tid}");
                placed = true;
            }
        }

        string fitted = text.ToString();
        if (slots > 0)
        {
            // Beside the block's size, before any instruction.
            int size = fitted.IndexOf(".reqd_workgroup_size", StringComparison.Ordinal), end = fitted.IndexOf('\n', size) + 1;
            fitted = string.Concat(fitted.AsSpan(0, end), string.Create(CultureInfo.InvariantCulture, $".lds {slots * slotBytes}\n"), fitted.AsSpan(end));
        }

        return new(kernel.Name, Encoding.UTF8.GetBytes(fitted));

        void Line(FormattableString line) => text.Append(line.ToString(CultureInfo.InvariantCulture)).Append('\n');

        string Offset(int slot) => slot == 0 ? "" : string.Create(CultureInfo.InvariantCulture, $" offset:{slot * slotBytes}");
    }

    // A vector register in a line: its place in the text, the registers it names, whether the line writes it (its first
    // operand, a store's apart).
    private readonly record struct Token(int At, int Length, int First, int Count, bool Written);

    private static Token[] Tokens(string line)
    {
        int comment = line.IndexOf(';', StringComparison.Ordinal), end = comment < 0 ? line.Length : comment;
        if (line.AsSpan(0, end).IndexOf("%v") < 0)
        {
            return [];
        }

        var text = line.AsSpan(0, end);
        int start = end - text.TrimStart().Length, operands = start + text[start..].IndexOf(' ') + 1;
        bool store = text[start..].StartsWith("global_store") || text[start..].StartsWith("ds_write");
        var found = new List<Token>();
        for (int at = operands; (at = line.IndexOf("%v", at, end - at, StringComparison.Ordinal)) >= 0;)
        {
            int p = at + 2, first, count = 1;
            if (line[p] == '[')
            {
                first = Number(line, ref p, 1);
                count = Number(line, ref p, 1) - first + 1;
                p++;
            }
            else
            {
                first = Number(line, ref p, 0);
            }

            found.Add(new(at, p - at, first, count, !store && text[operands..at].Trim().IsEmpty));
            at = p;
        }

        return [.. found];
    }

    private static int Number(string line, ref int at, int skipped)
    {
        int value = 0;
        for (at += skipped; at < line.Length && char.IsAsciiDigit(line[at]); at++)
        {
            value = 10 * value + line[at] - '0';
        }

        return value;
    }
}
