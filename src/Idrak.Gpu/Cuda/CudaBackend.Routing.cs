// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// The mixture-of-experts operations on the device, as Vulkan's and HIP's:
// - the routing in four launches (PtxKernels.Routing.cs): each token's choices and weights, each expert's count, the
//   offsets, then the rows grouped by expert;
// - the experts' gated pairs and products (CudaBackend.Stored.cs) in one launch each for all the experts. The launch is cut
//   by rows: each warp finds its rows' experts in the offsets, where they are, and their addresses in a table on the device
//   (AddressTables).
// An empty expert therefore costs nothing, and the host never learns the counts.
// Nothing is read back, so a mixture-of-experts layer routes here (Backend.RoutesExperts) and a decoding step through it
// is captured in a CUDA graph, whose launches read the tables they were recorded with: they stay while the graph does. Shapes
// past the kernels' 32-bit indices take the host fallback.
internal sealed unsafe partial class CudaBackend
{
    // Each slot's chosen expert (and, while route_choose_f32 runs, each token's list) and each expert's slot count between
    // the routing's launches (kept in stream order, as the split sums' partials are).
    private readonly KeptScratch _routeChoices = new(), _routeCounts = new();

    public override void RouteTopKKernel(Storage probabilities, Storage weights, Storage offsets, Storage tokenOfRow, Storage slotRow, int tokens, int experts, int k,
        bool normalize)
    {
        long slots = (long)tokens * k;
        if (tokens < 0 || experts <= 0 || k <= 0 || k > experts || (long)tokens * experts > int.MaxValue || slots > int.MaxValue)
        {
            base.RouteTopKKernel(probabilities, weights, offsets, tokenOfRow, slotRow, tokens, experts, k, normalize);
            return;
        }

        var choices = _routeChoices.Get(this, (int)Math.Max(1, slots));
        var counts = _routeCounts.Get(this, experts);
        Launch1D(K("route_choose_f32"), tokens, P(probabilities), P(weights), P(choices), U(experts), U(k), U(normalize ? 1 : 0), U(tokens));
        Launch1D(K("route_counts_f32"), experts, P(choices), P(counts), U((int)slots), U(experts));
        Launch1D(K("route_offsets_f32"), 1, P(counts), P(offsets), U((int)slots), U(experts), U(1));
        Launch1D(K("route_place_f32"), experts, P(choices), P(offsets), P(tokenOfRow), P(slotRow), U((int)slots), U(k), U(experts));
    }
}
