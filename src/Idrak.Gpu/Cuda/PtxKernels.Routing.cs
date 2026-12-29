// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// PTX for the mixture-of-experts operations (Backend.Routing.cs). Their order and arithmetic are those of
// Vulkan's (VulkanKernels.Routing.cs), HIP's (GcnKernels.Routing.cs) and the CPU's (CpuBackend.Routing.cs), whose routing
// and products they equal bit for bit. Indices, offsets, choices and counts are int32. One thread a unit (Elementwise):
// - route_choose_f32: a thread per token. Its k most probable experts are found as the CPU walks a row: each expert is
//   inserted after every chosen one at least as probable, so ties go to the lowest index. The list is kept in the
//   token's own slots of `choices` (no limit on k), then sorted into increasing expert order. The weights' sum is added
//   in that order, and each weight is divided by it (div.rn: correctly rounded) when asked.
// - route_counts_f32: a thread per expert.
// - route_offsets_f32: one thread; the counts are added in expert order.
// - route_place_f32: a thread per expert; its rows are placed in slot order.
// The experts' gated pairs and products are made from their weights' element type (StoredExperts, PtxKernels.Stored.cs), one
// launch for up to ExpertsPerLaunch experts. The driver API has no launch whose size the device writes: dynamic parallelism
// needs the device runtime linked, and graph conditional nodes need a newer driver. So the launch walks its experts one
// after another. Each expert's addresses come from its slot of the parameters, its rows from the offsets on the device. An
// expert without rows costs two reads, not a launch. Each output is one fused multiply-add chain over k from zero, in order
// (rule 86, the CPU's product). The bias is added after it with add.rn, never contracted; a null bias pointer means none.
// Then comes a gated pair's activation as gated_act_f32 computes it (GatedActivation).
//
// | Kernel             | Arguments                                                              | Thread         |
// |--------------------|------------------------------------------------------------------------|----------------|
// | route_choose_f32   | probabilities, weights, choices; experts, k, normalize; n (tokens)      | a token        |
// | route_counts_f32   | choices, counts; slots; n (experts)                                    | an expert      |
// | route_offsets_f32  | counts, offsets; slots, experts; n (1)                                 | all            |
// | route_place_f32    | choices, offsets, tokenOfRow, slotRow; slots, k; n (experts)           | an expert      |
internal static partial class PtxKernels
{
    /// <summary>The kernels of this file (in the main module).</summary>
    public static readonly string[] RoutingNames = ["route_choose_f32", "route_counts_f32", "route_offsets_f32", "route_place_f32"];

    /// <summary>
    /// The experts one expert launch takes: each expert's addresses are parameters of their own (a slot), read as the
    /// launch reaches the expert. A mixture with more experts takes a launch for each such group.
    /// </summary>
    public const int ExpertsPerLaunch = 16;

    private static void BuildRouting(StringBuilder sb)
    {
        // probabilities[row + expert] of the expert in %r11 into %f2 (row = %r4).
        const string Probability = """
            add.u32 %r12, %r4, %r11;
            mul.wide.u32 %rd3, %r12, 4;
            add.u64 %rd3, %b_probabilities, %rd3;
            ld.global.f32 %f2, [%rd3];
            """;

        // choices[first + %r10] into %r11 (first = %r5), its address in %rd2.
        const string Choice = """
            add.u32 %r10, %r5, %r10;
            mul.wide.u32 %rd2, %r10, 4;
            add.u64 %rd2, %b_choices, %rd2;
            ld.global.u32 %r11, [%rd2];
            """;

        Elementwise(sb, "route_choose_f32", ["probabilities", "weights", "choices"], [("u32", "experts"), ("u32", "k"), ("u32", "normalize")],
            $$"""
            mul.lo.u32 %r4, %i, %s_experts;
            mul.lo.u32 %r5, %i, %s_k;
            mov.u32 %r6, 0;
            mov.u32 %r7, 0;
            CH_EXPERT:
            setp.ge.u32 %p1, %r7, %s_experts;
            @%p1 bra CH_SORT;
            add.u32 %r8, %r4, %r7;
            mul.wide.u32 %rd1, %r8, 4;
            add.u64 %rd1, %b_probabilities, %rd1;
            ld.global.f32 %f1, [%rd1];
            mov.u32 %r9, %r6;
            CH_WALK:
            setp.eq.u32 %p2, %r9, 0;
            @%p2 bra CH_PLACED;
            sub.u32 %r10, %r9, 1;
            {{Choice}}
            {{Probability}}
            setp.gt.f32 %p3, %f1, %f2;
            @!%p3 bra CH_PLACED;
            sub.u32 %r9, %r9, 1;
            bra CH_WALK;
            CH_PLACED:
            setp.ge.u32 %p4, %r9, %s_k;
            @%p4 bra CH_NEXT;
            sub.u32 %r13, %s_k, 1;
            min.u32 %r13, %r6, %r13;
            CH_SHIFT:
            setp.le.u32 %p5, %r13, %r9;
            @%p5 bra CH_PUT;
            add.u32 %r10, %r5, %r13;
            mul.wide.u32 %rd2, %r10, 4;
            add.u64 %rd2, %b_choices, %rd2;
            add.s64 %rd4, %rd2, -4;
            ld.global.u32 %r11, [%rd4];
            st.global.u32 [%rd2], %r11;
            sub.u32 %r13, %r13, 1;
            bra CH_SHIFT;
            CH_PUT:
            add.u32 %r10, %r5, %r9;
            mul.wide.u32 %rd2, %r10, 4;
            add.u64 %rd2, %b_choices, %rd2;
            st.global.u32 [%rd2], %r7;
            add.u32 %r6, %r6, 1;
            min.u32 %r6, %r6, %s_k;
            CH_NEXT:
            add.u32 %r7, %r7, 1;
            bra CH_EXPERT;
            CH_SORT:
            mov.u32 %r14, 1;
            CH_SORT_NEXT:
            setp.ge.u32 %p1, %r14, %s_k;
            @%p1 bra CH_SUM;
            mov.u32 %r10, %r14;
            {{Choice}}
            mov.u32 %r15, %r11;
            mov.u32 %r16, %r14;
            CH_SORT_WALK:
            setp.eq.u32 %p2, %r16, 0;
            @%p2 bra CH_SORT_PUT;
            add.s64 %rd4, %rd2, -4;
            ld.global.u32 %r11, [%rd4];
            setp.le.s32 %p3, %r11, %r15;
            @%p3 bra CH_SORT_PUT;
            st.global.u32 [%rd2], %r11;
            mov.u64 %rd2, %rd4;
            sub.u32 %r16, %r16, 1;
            bra CH_SORT_WALK;
            CH_SORT_PUT:
            st.global.u32 [%rd2], %r15;
            add.u32 %r14, %r14, 1;
            bra CH_SORT_NEXT;
            CH_SUM:
            mov.f32 %f3, {{Zero}};
            mov.u32 %r17, 0;
            CH_SUM_NEXT:
            setp.ge.u32 %p1, %r17, %s_k;
            @%p1 bra CH_WEIGHTS;
            mov.u32 %r10, %r17;
            {{Choice}}
            {{Probability}}
            add.rn.f32 %f3, %f3, %f2;
            add.u32 %r17, %r17, 1;
            bra CH_SUM_NEXT;
            CH_WEIGHTS:
            setp.ne.u32 %p6, %s_normalize, 0;
            mov.u32 %r17, 0;
            CH_WEIGHT_NEXT:
            setp.ge.u32 %p1, %r17, %s_k;
            @%p1 bra DONE;
            mov.u32 %r10, %r17;
            {{Choice}}
            {{Probability}}
            div.rn.f32 %f4, %f2, %f3;
            selp.f32 %f4, %f4, %f2, %p6;
            add.u32 %r10, %r5, %r17;
            mul.wide.u32 %rd5, %r10, 4;
            add.u64 %rd5, %b_weights, %rd5;
            st.global.f32 [%rd5], %f4;
            add.u32 %r17, %r17, 1;
            bra CH_WEIGHT_NEXT;
            """);

        // counts[e] = the slots whose choice is e (every thread reads the same slot at once: one load a warp).
        Elementwise(sb, "route_counts_f32", ["choices", "counts"], [("u32", "slots")],
            """
            mov.u32 %r4, 0;
            mov.u32 %r5, 0;
            mov.u64 %rd1, %b_choices;
            RC_SLOT:
            setp.ge.u32 %p1, %r5, %s_slots;
            @%p1 bra RC_DONE;
            ld.global.u32 %r6, [%rd1];
            setp.eq.u32 %p2, %r6, %i;
            selp.u32 %r7, 1, 0, %p2;
            add.u32 %r4, %r4, %r7;
            add.u64 %rd1, %rd1, 4;
            add.u32 %r5, %r5, 1;
            bra RC_SLOT;
            RC_DONE:
            st.global.u32 [%a_counts], %r4;
            """);

        // offsets[e] = the counts before e, added in expert order; offsets[experts] = slots.
        Elementwise(sb, "route_offsets_f32", ["counts", "offsets"], [("u32", "slots"), ("u32", "experts")],
            """
            mov.u32 %r4, 0;
            mov.u32 %r5, 0;
            mov.u64 %rd1, %b_counts;
            mov.u64 %rd2, %b_offsets;
            RO_EXPERT:
            setp.ge.u32 %p1, %r5, %s_experts;
            @%p1 bra RO_END;
            st.global.u32 [%rd2], %r4;
            ld.global.u32 %r6, [%rd1];
            add.u32 %r4, %r4, %r6;
            add.u64 %rd1, %rd1, 4;
            add.u64 %rd2, %rd2, 4;
            add.u32 %r5, %r5, 1;
            bra RO_EXPERT;
            RO_END:
            st.global.u32 [%rd2], %s_slots;
            """);

        // Expert e's rows in slot order: tokenOfRow[row] = slot / k and slotRow[slot] = row, row from offsets[e] on.
        Elementwise(sb, "route_place_f32", ["choices", "offsets", "tokenOfRow", "slotRow"], [("u32", "slots"), ("u32", "k")],
            """
            ld.global.u32 %r4, [%a_offsets];
            mov.u32 %r5, 0;
            mov.u32 %r8, 0;
            mov.u32 %r9, 0;
            mov.u64 %rd1, %b_choices;
            RP_SLOT:
            setp.ge.u32 %p1, %r5, %s_slots;
            @%p1 bra DONE;
            ld.global.u32 %r6, [%rd1];
            setp.ne.u32 %p2, %r6, %i;
            @%p2 bra RP_NEXT;
            mul.wide.u32 %rd2, %r4, 4;
            add.u64 %rd2, %b_tokenOfRow, %rd2;
            st.global.u32 [%rd2], %r8;
            mul.wide.u32 %rd3, %r5, 4;
            add.u64 %rd3, %b_slotRow, %rd3;
            st.global.u32 [%rd3], %r4;
            add.u32 %r4, %r4, 1;
            RP_NEXT:
            add.u32 %r9, %r9, 1;
            setp.eq.u32 %p3, %r9, %s_k;
            @%p3 mov.u32 %r9, 0;
            @%p3 add.u32 %r8, %r8, 1;
            add.u64 %rd1, %rd1, 4;
            add.u32 %r5, %r5, 1;
            bra RP_SLOT;
            """);
    }
}
