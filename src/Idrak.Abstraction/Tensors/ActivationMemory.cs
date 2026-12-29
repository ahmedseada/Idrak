// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

/// <summary>
/// How training keeps activations in the decoder layers. Results that no backward step reads (projections before their
/// bias or rotation, head rearrangements, residual sums, the output projections) are released as soon as their last
/// forward use is done (<see cref="ReleaseUnused"/>, on by default: free memory, no extra work). With
/// <see cref="RecomputeFeedForward"/>, the feed-forward block's activation (act(gate) · up, the largest activation of a
/// block) is released after the forward pass too and recomputed from gate and up when the backward pass needs it: one
/// element-wise kernel per block for about a fifth less activation memory.
/// </summary>
/// <example>
/// <code>
/// using (ActivationMemory.Recompute())
/// {
///     loss = model.Forward(tokens) …;   // the feed-forward activations are recomputed in loss.Backward()
///     loss.Backward();
/// }
/// </code>
/// </example>
public static class ActivationMemory
{
    [ThreadStatic]
    private static int t_recompute;

    [ThreadStatic]
    private static ElementType? t_compress;

    [ThreadStatic]
    private static int t_checkpoint;

    /// <summary>Release results no backward step reads during the forward pass (default true; false keeps every result until the step ends).</summary>
    public static bool ReleaseUnused { get; set; } = true;

    /// <summary>Whether the feed-forward activations are recomputed in the backward pass on this thread (see <see cref="Recompute"/>).</summary>
    public static bool RecomputeFeedForward => t_recompute > 0;

    /// <summary>Recomputes the feed-forward activations in the backward pass on this thread until the returned scope is disposed.</summary>
    public static Scope Recompute()
    {
        t_recompute++;
        return new Scope(0);
    }

    /// <summary>
    /// Whether kept activations are held as the library's own bfloat16 until the backward pass on this thread, which kernels of
    /// its own write (see <see cref="CompressToBFloat16"/>); false for an app's version of it.
    /// </summary>
    public static bool BFloat16 => ReferenceEquals(t_compress, ElementType.BFloat16) && BlockWriters.For(ElementType.BFloat16) is null;

    /// <summary>The element type kept activations are held in until the backward pass on this thread (<see cref="CompressTo"/>), or null for their own values.</summary>
    public static ElementType? StoredType => t_compress;

    /// <summary>
    /// The type trainers hold activations in where their options name none and compress them: IDRAK_ACTIVATION_TYPE, any
    /// registered element type that can be read and written; null (the default) for bfloat16.
    /// </summary>
    public static string? DefaultType { get; set; } = Environment.GetEnvironmentVariable("IDRAK_ACTIVATION_TYPE")?.Trim() is { Length: > 0 } name ? name : null;

    /// <summary>
    /// The type a trainer holds activations in, from its two settings: <paramref name="type"/> (a registered element type's
    /// name) decides alone, else <see cref="DefaultType"/> or bfloat16 when <paramref name="compress"/> is on, else null (their
    /// own float32 values).
    /// </summary>
    /// <exception cref="NotSupportedException">The type named is not registered, or cannot be read or written.</exception>
    public static ElementType? Choose(string? type, bool compress)
    {
        if ((type ?? (compress ? DefaultType : null)) is not { } name)
        {
            return compress ? TypeUses.For(ElementTypes.Registered(ElementType.BFloat16), "activations") : null;
        }

        var found = ElementTypes.Get(name);
        return ReferenceEquals(found, ElementType.Float32) ? null : TypeUses.For(found, "activations");
    }

    /// <summary>
    /// Holds the activations the backward pass reads as bfloat16 between the passes on this thread until the returned
    /// scope is disposed: half their memory, one pack and one unpack pass each. The decoder compresses the inputs of its
    /// tensor-core products and attention (queries, keys, values, the attention output, the normalized inputs of the
    /// projections, the feed-forward gate, up and activation), which those products round to bfloat16 anyway.
    /// </summary>
    public static Scope CompressToBFloat16() => CompressTo(ElementTypes.Registered(ElementType.BFloat16));

    /// <summary>
    /// <see cref="CompressToBFloat16"/> with any element type that can be read and written, on this thread until the returned
    /// scope is disposed: each activation is stored in the type by rows of its last dimension (a plain integer type in its
    /// scaled form, <see cref="ScaledTypes"/>) and widened when its backward step reads it. A type narrower than bfloat16 takes
    /// less memory and rounds what the gradients are made from; null leaves activations as they are.
    /// </summary>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public static Scope CompressTo(ElementType? type)
    {
        var previous = t_compress;
        t_compress = type is null || ReferenceEquals(type, ElementType.Float32) ? null : TypeUses.For(type, "activations");
        return new Scope(1, previous);
    }

    /// <summary>Whether modules that run their own blocks checkpoint them on this thread (see <see cref="CheckpointBlocks"/>).</summary>
    public static bool CheckpointsBlocks => t_checkpoint > 0;

    /// <summary>
    /// Asks the modules that run blocks of their own outside the decoder's loop (a vision tower trained through
    /// <c>IVisionTuningPart.Tower</c>) to run each block with activation checkpointing on this thread until the returned
    /// scope is disposed: only each block's output is kept, and the block runs again in the backward pass. A tuner opens it
    /// when it checkpoints the decoder's blocks (its out-of-memory ladder or <c>Checkpointing</c>); without gradient
    /// recording it changes nothing.
    /// </summary>
    public static Scope CheckpointBlocks()
    {
        t_checkpoint++;
        return new Scope(2);
    }

    /// <summary>Holds the values in the type in effect until the backward pass reads them (<see cref="CompressTo"/>, <see cref="CompressToBFloat16"/>); nothing without one.</summary>
    public static void Compress(params Tensor?[] tensors)
    {
        if (t_compress is not { } type || !Autograd.IsEnabled)
        {
            return;
        }

        foreach (var tensor in tensors)
        {
            tensor?.CompressTo(type);
        }
    }

    /// <summary>Releases the values of results no backward step reads, while gradients are recorded.</summary>
    public static void Release(params Tensor?[] tensors) => Release([], tensors);

    /// <summary>
    /// Releases the values of <paramref name="tensors"/> except where they share memory with <paramref name="kept"/>:
    /// a view (a reshape, or a permutation that only moves dimensions of size 1) of a result still needed shares its
    /// memory, which must stay. Values that views not copied yet still read (<see cref="Tensor.IsView"/>) are released
    /// once the last of them is copied to its own or disposed.
    /// </summary>
    public static void Release(ReadOnlySpan<Tensor> kept, params Tensor?[] tensors)
    {
        if (!ReleaseUnused || !Autograd.IsEnabled)
        {
            return;
        }

        foreach (var tensor in tensors)
        {
            if (tensor is null)
            {
                continue;
            }

            // The memory each holds as it is (comparing through Storage would copy a view to its own first). A kept view
            //  of these values defers their release until it no longer reads them (DropValue); a kept reshape
            // shares them for good.
            bool shared = false;
            foreach (var needed in kept)
            {
                shared |= ReferenceEquals(needed.Held, tensor.Held) && !needed.IsView;
            }

            if (!shared)
            {
                tensor.DropValue();
            }
        }
    }

    /// <summary>Ends <see cref="Recompute"/>, <see cref="CompressTo"/>, <see cref="CompressToBFloat16"/> or <see cref="CheckpointBlocks"/>.</summary>
    public readonly struct Scope : IDisposable
    {
        private readonly int _kind;
        private readonly ElementType? _previous;                            // what activations were held in before the scope

        internal Scope(int kind, ElementType? previous = null) => (_kind, _previous) = (kind, previous);

        /// <inheritdoc />
        public void Dispose()
        {
            if (_kind == 0)
            {
                t_recompute--;
            }
            else if (_kind == 1)
            {
                t_compress = _previous;
            }
            else
            {
                t_checkpoint--;
            }
        }
    }
}

/// <summary>Compresses a tensor (<see cref="ActivationMemory.CompressToBFloat16"/>) when disposed: at the end of the block that last reads it.</summary>
public readonly struct CompressAfter(Tensor tensor) : IDisposable
{
    /// <inheritdoc />
    public void Dispose() => ActivationMemory.Compress(tensor);
}
