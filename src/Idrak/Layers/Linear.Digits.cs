// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Layers;

// x's digits written by the kernel that writes x, asked for by the step that runs the products of x after it: the step asks
// those products for the layout they take x in (DigitLayout: Backend.StoredXLayout), asks the writer for x and its digits
// in that layout (AddRmsNormFor, GatedFor), then hands the digits to the products (ForwardOnDigits), which dispose of them
// after the last. The device keeps nothing between the calls; where it writes no digits, every call here is the plain one.
public sealed partial class Linear
{
    /// <summary>
    /// The layout the stored products of <paramref name="layers"/> (1 to 3 plain stored weights of one description: a group
    /// as <see cref="StoredMany"/> reads it, or one) take x [<paramref name="m"/>, <paramref name="k"/>] in on
    /// <paramref name="device"/>, asked before x is written; null where they do not all take x rounded in one layout, a
    /// lone product's layer telemetry is on (its own forward is then run), or gradients are recorded.
    /// </summary>
    internal static XDigitLayout? DigitLayout(Device device, int m, int k, ReadOnlySpan<Linear> layers)
    {
        if (m <= 0 || !DigitReaders(device, k, layers))
        {
            return null;
        }

        var backend = device.Backend;
        return layers.Length switch
        {
            1 => backend.StoredXLayout(m, k, [(layers[0]._stored!.Storage, layers[0]._stored!.Shape[0])]),
            2 => backend.StoredXLayout(m, k, [(layers[0]._stored!.Storage, layers[0]._stored!.Shape[0]), (layers[1]._stored!.Storage, layers[1]._stored!.Shape[0])]),
            _ => backend.StoredXLayout(m, k, [(layers[0]._stored!.Storage, layers[0]._stored!.Shape[0]), (layers[1]._stored!.Storage, layers[1]._stored!.Shape[0]),
                (layers[2]._stored!.Storage, layers[2]._stored!.Shape[0])]),
        };
    }

    // Whether `layers` may read x's digits in one device call: 1 to 3 plain stored weights of one description on `device`,
    // rows of k values, nothing recorded, no sharded run gathering weights (ForwardHooks), and a lone product's layer
    // telemetry off (its own forward then runs).
    private static bool DigitReaders(Device device, int k, ReadOnlySpan<Linear> layers)
    {
        if (Autograd.IsEnabled || ForwardHooks.Listening || k <= 0 || layers.Length is < 1 or > 3 || layers.Length == 1 && Telemetry.IsEnabled(TelemetryLevel.Layers))
        {
            return false;
        }

        var description = layers[0]._stored?.Storage.Description;
        foreach (var layer in layers)
        {
            if (!PlainStored(layer) || layer._stored is not { } w || w.Shape[1] != k || w.Device != device || description is null
                || !Equals(w.Storage.Description, description))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// a + b (a residual addition) and its RMS normalization by <paramref name="norm"/>, the normalized rows' digits also
    /// written for <paramref name="readers"/> (the stored products that read them next) in the layout those take them in,
    /// where the device writes them so (Backend.AddRmsNormAffineDigits); else the plain pass
    /// (<see cref="Tensor.AddRmsNormAffine"/>) and no digits. The caller hands the digits to the readers
    /// (<see cref="ForwardOnDigits"/>), which dispose of them.
    /// </summary>
    internal static (Tensor Sum, Tensor Normalized, XDigits? Digits) AddRmsNormFor(Tensor a, Tensor b, RMSNorm norm, ReadOnlySpan<Linear> readers)
    {
        int cols = a.Shape[^1], rows = a.Size / Math.Max(1, cols);
        if (readers.IsEmpty || a.Device != b.Device || a.Size != b.Size || DigitLayout(a.Device, rows, cols, readers) is not { } layout)
        {
            var (plainSum, plainNormalized) = Tensor.AddRmsNormAffine(a, b, norm.Gain, norm.Epsilon, norm.Offset);
            return (plainSum, plainNormalized, null);
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var sum = Tensor.Empty([.. a.Shape], a.Device);
        var y = Tensor.Empty([.. a.Shape], a.Device);
        var digits = a.Backend.AddRmsNormAffineDigits(a.Storage, b.Storage, sum.Storage, norm.Gain.Storage, y.Storage, rows, cols, norm.Epsilon, norm.Offset, layout);
        if (digits is null)
        {
            a.Backend.AddRmsNormAffine(a.Storage, b.Storage, sum.Storage, norm.Gain.Storage, y.Storage, rows, cols, norm.Epsilon, norm.Offset);
        }

        return (sum, Tensor.Traced("add_rms_norm", y, start), digits);
    }

    /// <summary>
    /// act(gate) · up (<see cref="Tensor.GatedActivation"/>), its digits also written for <paramref name="reader"/> (the
    /// stored product that reads it next) in the layout that takes it in, where the device writes them so
    /// (Backend.GatedActivationDigits); else the plain pass and no digits. Inference only: recorded nowhere.
    /// </summary>
    internal static (Tensor Hidden, XDigits? Digits) GatedFor(Tensor gate, Tensor up, FeedForwardActivation activation, Linear reader)
    {
        int k = gate.Shape[^1], m = gate.Size / Math.Max(1, k);
        if (gate.Device != up.Device || !gate.Shape.SequenceEqual(up.Shape) || DigitLayout(gate.Device, m, k, [reader]) is not { } layout)
        {
            return (Tensor.GatedActivation(gate, up, activation), null);
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Tensor.Empty([.. gate.Shape], gate.Device);
        var digits = gate.Backend.GatedActivationDigits(gate.Storage, up.Storage, y.Storage, gate.Size, (int)activation, layout);
        if (digits is null)
        {
            gate.Backend.GatedActivation(gate.Storage, up.Storage, y.Storage, gate.Size, (int)activation);
        }

        return (Tensor.Traced("gated_activation", y, start), digits);
    }

    /// <summary>
    /// The products of <paramref name="layers"/> over <paramref name="input"/> (as <see cref="ForwardMany"/>, or the layer's
    /// own forward for one), each lane that takes x in the layout of <paramref name="digits"/> reading them
    /// (Backend.StoredMatMulOnDigits) instead of rounding x itself; the digits disposed of here once the products are queued.
    /// </summary>
    internal static Tensor[] ForwardOnDigits(Tensor input, XDigits? digits, params Linear[] layers)
    {
        using (digits)
        {
            if (digits is not null && OnDigits(input, digits, layers) is { } done)
            {
                return done;
            }

            return layers.Length == 1 ? new[] { layers[0].Forward(input) } : ForwardMany(input, layers);
        }
    }

    // The products over x's digits in one device call (StoredMany's checks), or null where the layers do not fit or the
    // device does not take them (nothing run).
    private static Tensor[]? OnDigits(Tensor input, XDigits digits, Linear[] layers)
    {
        int k = input.Shape[^1], m = input.Size / Math.Max(1, k);
        if (m == 0 || !DigitReaders(input.Device, k, layers))
        {
            return null;
        }

        using var gathered = ForwardHooks.Listening ? Offloading.Gather(layers) : null;   // a sharded run's weights of every layer (plan 23, C6)
        using var offload = Offloading.EnterMany(layers, input);       // offloaded weights of all the layers staged together
        long start = Telemetry.Start(TelemetryLevel.Operations);
        var x = input.Contiguous();
        var outputs = new Tensor[layers.Length];
        for (int j = 0; j < layers.Length; j++)
        {
            outputs[j] = Tensor.Empty([.. input.Shape[..^1], layers[j]._stored!.Shape[0]], input.Device);
        }

        var backend = input.Backend;
        var a = layers[0]._stored!;
        bool done = layers.Length switch
        {
            1 => backend.StoredMatMulOnDigits(x.Storage, digits, m, k, [(a.Storage, outputs[0].Storage, a.Shape[0])]),
            2 => backend.StoredMatMulOnDigits(x.Storage, digits, m, k, [(a.Storage, outputs[0].Storage, a.Shape[0]),
                (layers[1]._stored!.Storage, outputs[1].Storage, layers[1]._stored!.Shape[0])]),
            _ => backend.StoredMatMulOnDigits(x.Storage, digits, m, k, [(a.Storage, outputs[0].Storage, a.Shape[0]),
                (layers[1]._stored!.Storage, outputs[1].Storage, layers[1]._stored!.Shape[0]), (layers[2]._stored!.Storage, outputs[2].Storage, layers[2]._stored!.Shape[0])]),
        };

        if (!done)
        {
            foreach (var output in outputs)
            {
                output.Dispose();
            }

            return null;
        }

        for (int j = 0; j < outputs.Length; j++)
        {
            outputs[j] = Tensor.Traced(layers.Length == 1 ? "matmul_stored" : "matmul_stored_many", outputs[j], start);
        }

        return outputs;
    }
}
