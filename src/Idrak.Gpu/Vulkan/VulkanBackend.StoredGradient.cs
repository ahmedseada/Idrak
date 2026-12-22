// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The input's gradient through a weight kept as stored (Backend.StoredGradient): dx [m, k] += dy [m, n] · W, W n rows of k
// values of a type the reader reads (VulkanReader: the GGUF block types among them), never a wider copy of W. A workgroup
// of 256 invocations takes one pattern block's columns of k and a run of dy's rows; W's rows a step at a time: each step
// row's pattern block decoded in registers through the reader's arithmetic (DescribedBlock: its values split among the
// row's invocations, a run of them each) into workgroup memory beside dy's values of the step, then each invocation adds
// the step's terms into its 8 outputs (fma, W's rows in order); the outputs added to dx at the end. A type it does not
// take (no reader, a wide reading, a pattern block not a power of two from 16 to 2048 values) goes to the host's.
internal sealed unsafe partial class VulkanBackend
{
    // Invocations a gradient workgroup; dx values an invocation sums; W's values a step's workgroup memory holds at most.
    private const int GradientInvocations = 256, GradientOutputs = 8, GradientValues = 4096;

    /// <summary>The gradient kernels of one type: one for rows whose pattern blocks start on whole words, one for any start.</summary>
    private sealed class GradientKernels(VulkanKernel aligned, VulkanKernel any)
    {
        public VulkanKernel Aligned { get; } = aligned;

        public VulkanKernel Any { get; } = any;
    }

    [ReadsStored(nameof(weight))]
    public override void StoredGradientKernel(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (!DescribedGradient(dy, weight, dx, m, n, k))
        {
            base.StoredGradientKernel(dy, weight, dx, m, n, k);
        }
    }

    // A reader's gradient shape: W's rows a step, and dy's rows a workgroup (its 256 invocations' 8 outputs over a pattern
    // block's columns); null where the kernel does not take the reader.
    private static (int Step, int Rows)? GradientShape(VulkanReader reader)
    {
        int pattern = reader.PatternValues;
        if (reader.Wide || pattern < 16 || pattern > 2048 || (pattern & (pattern - 1)) != 0)
        {
            return null;
        }

        int rows = GradientOutputs * GradientInvocations / pattern;
        return (Math.Min(GradientValues / pattern, pattern), rows);
    }

    /// <summary>Whether the gradient kernel takes W at m × n × k (<see cref="GradientLaunch"/>): a type the reader reads, whole pattern blocks a row, within workgroup memory and the grid.</summary>
    public override bool StoredGradientTakes(Storage weight, int m, int n, int k) => GradientLaunch(weight, m, n, k) is not null;

    // dx += dy · W on this device: false where it does not read the type or the shapes do not fit (the host's then).
    private bool DescribedGradient(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (!Fit(dy, dx) || GradientLaunch(weight, m, n, k) is not var (kernel, rowBytes, blocks, groupsY))
        {
            return false;
        }

        Span<byte> b = stackalloc byte[16];
        var push = new Push(b).I(m).I(n).I(k).U(rowBytes).Bytes;
        Dispatch(kernel, blocks, groupsY, 1, [dy, weight, dx], push);
        return true;
    }

    // The gradient kernel (built once for the type), W's row bytes and the grid for W at m × n × k: null where this device
    // does not read the type or the shapes do not fit.
    private (VulkanKernel Kernel, uint RowBytes, uint Blocks, uint GroupsY)? GradientLaunch(Storage weight, int m, int n, int k)
    {
        var description = weight.Description;
        if (m <= 0 || n <= 0 || k <= 0 || ReaderOf(description) is not { } reader || GradientShape(reader) is not var (step, rows)
            || k % reader.PatternValues != 0 || (long)m * k > int.MaxValue || (long)m * n > int.MaxValue || !Fit(weight))
        {
            return null;
        }

        if (4L * (step * reader.PatternValues + rows * step + reader.TableWords.Length) > Limits.SharedBytes)
        {
            return null;
        }

        long rowBytes = (long)k / description!.UnitValues * description.UnitBytes;
        long blocks = k / reader.PatternValues, groupsY = (m + rows - 1) / rows;
        if (rowBytes * n > weight.Length * 4L || rowBytes * n > uint.MaxValue || blocks > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY)
        {
            return null;
        }

        var kernels = Kept(VulkanTypePlan.Of(description)).Form(VulkanForm.Gradient,
            () => new GradientKernels(GradientKernel(reader, step, rows, aligned: true), GradientKernel(reader, step, rows, aligned: false)));
        bool aligned = rowBytes % 4 == 0 && reader.PatternBytes % 4 == 0;
        return (aligned ? kernels.Aligned : kernels.Any, (uint)rowBytes, (uint)blocks, (uint)groupsY);
    }

    // The gradient kernel of a reader: workgroup (p, g) takes pattern block p's columns of k and dy's rows g · rows on; a step
    // of `step` W rows: invocation i decodes values (i / step) · run .. + run - 1 of row i mod step's block (zeros past n),
    // the step's dy values staged beside them, then each invocation's outputs o = i + 256 q (row o / pattern, column o mod
    // pattern) take the step's terms in W's row order.
    private static VulkanKernel GradientKernel(VulkanReader reader, int step, int rows, bool aligned)
    {
        int pattern = reader.PatternValues, parts = GradientInvocations / step, run = pattern / parts;
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"described_gradient_{reader.Description.KeyNumber:x8}{(aligned ? "" : "_any")}"),
            GradientInvocations);
        var (dy, w, dx) = (k.Buffer("dy"), k.Buffer("w"), k.Buffer("dx"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var values = k.Shared("values", step * pattern);
        var scales = k.Shared("scales", rows * step);
        var tables = reader.Tables(k, k.LocalX, GradientInvocations);
        var tid = k.LocalX;
        var (block, m0) = (k.GroupX, k.GroupY * rows);
        var (j, part) = (tid % step, tid / step);
        var sums = new Var[GradientOutputs];
        var outRows = new Val[GradientOutputs];
        var outColumns = new Val[GradientOutputs];
        for (int q = 0; q < GradientOutputs; q++)
        {
            sums[q] = k.Local(0f);
            outRows[q] = (tid + GradientInvocations * q) / pattern;
            outColumns[q] = (tid + GradientInvocations * q) % pattern;
        }

        k.For(k.Int(0), n, step, r0 =>
        {
            // The step's rows' pattern blocks decoded, each invocation its run of one row's values (zeros past n).
            var row = r0 + j;
            for (int at = 0; at < parts; at++)
            {
                int first = at * run;
                k.If(part.Eq(at), () => k.If(row < n, () =>
                {
                    var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)reader.PatternBytes);
                    var words = aligned
                        ? new DescribedWords(k, i => w.UInt(i), (start >> 2).AsInt())
                        : new DescribedWords(k, i => w.UInt(i), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(reader.PatternBytes - 1))) >> 2).AsInt());
                    var decoded = new DescribedBlock(reader, words, tables);
                    for (int u = first; u < first + run; u++)
                    {
                        var value = decoded.Value(u);
                        values[j * pattern + k.Int(u)] = value.Kind == ScalarKind.Float ? value : k.Convert(value, ScalarKind.Float);
                    }
                }, () =>
                {
                    for (int u = first; u < first + run; u++)
                    {
                        values[j * pattern + k.Int(u)] = k.Float(0f);
                    }
                }));
            }

            // dy's values of the step's rows for the workgroup's rows of dy (zeros past m and n).
            k.For(tid, k.Int(rows * step), GradientInvocations, l =>
            {
                var (i, jj) = (l / step, l % step);
                var scale = k.Local(0f);
                k.If((m0 + i < m) & (r0 + jj < n), () => scale.V = dy[(m0 + i) * n + r0 + jj]);
                scales[l] = scale.V;
            });
            k.Barrier();

            for (int q = 0; q < GradientOutputs; q++)
            {
                for (int jj = 0; jj < step; jj++)
                {
                    sums[q].V = k.Fma(scales[outRows[q] * step + jj], values[outColumns[q] + jj * pattern], sums[q].V);
                }
            }

            k.Barrier();                                                      // the step is read before the next is staged
        });

        for (int q = 0; q < GradientOutputs; q++)
        {
            var (r, c, sum) = (m0 + outRows[q], block * pattern + outColumns[q], sums[q]);
            k.If(r < m, () =>
            {
                var at = r * depth + c;
                dx[at] = k.AddRounded(dx[at], sum.V);
            });
        }

        var built = k.Build();
        return new VulkanKernel(built) { DefaultSubgroupSize = true };
    }
}
