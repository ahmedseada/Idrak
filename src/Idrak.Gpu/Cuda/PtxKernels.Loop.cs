// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// The token loop's kernel (CudaBackend.Loop.cs): the last node of a WHILE node's body, after the recorded decoding step.
internal static partial class PtxKernels
{
    /// <summary>The token loop's kernel name.</summary>
    internal const string TokenLoopTickName = "token_loop_tick";

    /// <summary>
    /// The token loop's kernel: thread 0 counts the steps left (<c>p_count</c>, a word the host sets before each launch)
    /// down by one and sets the WHILE node's condition (<c>p_handle</c>) to whether any are left, by
    /// <c>cudaGraphSetConditional</c>, a function the driver's own JIT provides (no device runtime library is linked).
    /// PTX 8.3: conditional nodes come with a CUDA 12.3 driver, which takes it; on any target.
    /// </summary>
    internal static string TokenLoopTick(PtxHeader header) => $$"""
        .version {{header.Version("8.3")}}
        .target {{header.Target("sm_50")}}
        .address_size 64
        .extern .func cudaGraphSetConditional (.param .b64 handle, .param .b32 value);
        .visible .entry {{TokenLoopTickName}}(
            .param .u64 p_count, .param .u64 p_handle
        )
        .maxntid 32, 1, 1
        {{EntryOpen()}}
            .reg .pred %p<2>;
            .reg .b32 %r<4>;
            .reg .b64 %rd<3>;
            mov.u32 %r0, %tid.x;
            setp.ne.u32 %p0, %r0, 0;
            @%p0 bra DONE;
            ld.param.u64 %rd0, [p_count];
            ld.param.u64 %rd1, [p_handle];
            cvta.to.global.u64 %rd0, %rd0;
            ld.global.u32 %r1, [%rd0];
            sub.u32 %r1, %r1, 1;
            st.global.u32 [%rd0], %r1;
            setp.ne.u32 %p1, %r1, 0;
            selp.u32 %r2, 1, 0, %p1;
            {
                .param .b64 a0;
                .param .b32 a1;
                st.param.b64 [a0], %rd1;
                st.param.b32 [a1], %r2;
                call.uni cudaGraphSetConditional, (a0, a1);
            }
        DONE:
            ret;
        }
        """;
}
