// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models;

namespace Idrak.Layers;

/// <summary>
/// The Snake activation (Ziyin et al. 2020), whose learned frequency lets a network that writes sound keep a period:
/// x + sin²(α·x) / α, with a frequency α a channel, or x + sin²(α·x) / β with an amount of its own a channel. The values are
/// stored as they are or as logarithms (<see cref="LogScale"/>: α and β are then their exponentials). Over [channels, steps],
/// [batch, channels, steps] or [batch, channels, 1, steps].
/// <para>
/// Read for inference (values that take no gradient) the frequencies and the divided amounts are made once, with the layer;
/// load other values into such a layer by making another.
/// </para>
/// </summary>
public sealed class Snake : Module
{
    private readonly Tensor? _frequency, _amount;                                 // α and 1 / (β + ε), made once when nothing trains

    /// <summary>A new activation over <paramref name="channels"/>, every frequency (and amount) starting at <paramref name="initial"/>.</summary>
    /// <param name="channels">The channels.</param>
    /// <param name="amounts">Whether each channel has an amount β beside its frequency.</param>
    /// <param name="logScale">Whether the values are kept as logarithms.</param>
    /// <param name="initial">The frequencies and amounts to start from.</param>
    /// <param name="epsilon">Added to the divisor.</param>
    /// <param name="device">Where the values live.</param>
    public Snake(int channels, bool amounts = false, bool logScale = false, float initial = 1f, float epsilon = 1e-9f, Device? device = null)
        : this(Filled(channels, initial, logScale, device), amounts ? Filled(channels, initial, logScale, device) : null, logScale, epsilon)
    {
    }

    /// <summary>Over existing values, one a channel, in any shape; the layer takes ownership.</summary>
    /// <param name="alpha">The frequencies (their logarithms on a log scale).</param>
    /// <param name="beta">The amounts, or null for one parameter a channel (the frequency divides too).</param>
    /// <param name="logScale">Whether the values are logarithms.</param>
    /// <param name="epsilon">Added to the divisor.</param>
    /// <exception cref="ArgumentException">Not as many amounts as frequencies.</exception>
    public Snake(Tensor alpha, Tensor? beta = null, bool logScale = false, float epsilon = 1e-9f)
    {
        ArgumentNullException.ThrowIfNull(alpha);
        if (alpha.Size == 0 || beta is not null && beta.Size != alpha.Size)
        {
            throw new ArgumentException($"A Snake activation has a frequency a channel{(beta is null ? "" : $" and as many amounts; got {alpha.Size} and {beta.Size}")}.", nameof(alpha));
        }

        (Alpha, Beta, LogScale, Epsilon) = (alpha, beta, logScale, epsilon);
        if (!alpha.RequiresGrad && beta?.RequiresGrad != true)
        {
            int c = alpha.Size;
            var frequency = alpha.ToArray();
            var amount = beta?.ToArray() ?? [.. frequency];
            for (int i = 0; i < c; i++)
            {
                frequency[i] = logScale ? PortableMathF.Exp(frequency[i]) : frequency[i];
                amount[i] = 1f / ((logScale ? PortableMathF.Exp(amount[i]) : amount[i]) + epsilon);
            }

            _frequency = Tensor.Persistent(frequency, [c], alpha.Device);
            _amount = Tensor.Persistent(amount, [c], alpha.Device);
        }
    }

    /// <summary>
    /// From stored values: <c>{prefix}.alpha</c>, and <c>{prefix}.beta</c> when the checkpoint has it (one a channel, in any
    /// shape: [channels] or [1, channels, 1]).
    /// </summary>
    public static Snake FromStored(StoredLayers stored, string prefix, int channels, bool logScale = false, float epsilon = 1e-9f)
    {
        ArgumentNullException.ThrowIfNull(stored);
        return new Snake(Read("alpha"), stored.Contains(StoredLayers.Join(prefix, "beta")) ? Read("beta") : null, logScale, epsilon);

        Tensor Read(string part)
        {
            string name = StoredLayers.Join(prefix, part);
            var tensor = stored.Tensor(name);
            return tensor.Size == channels ? tensor
                : throw new InvalidDataException($"'{name}' is {Tensor.FormatShape(tensor.Shape)}, the configuration says {channels} channels.");
        }
    }

    /// <summary>The frequencies, one a channel (their logarithms on a log scale).</summary>
    public Tensor Alpha { get; }

    /// <summary>The amounts, one a channel, or null when the frequency divides too.</summary>
    public Tensor? Beta { get; }

    /// <summary>Whether the values are kept as logarithms.</summary>
    public bool LogScale { get; }

    /// <summary>Added to the divisor.</summary>
    public float Epsilon { get; }

    /// <summary>The channels.</summary>
    public int Channels => Alpha.Size;

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input)
    {
        int c = Channels, axis = input.Rank == 2 ? 0 : 1;
        if (input.Rank is < 2 or > 4 || input.Shape[axis] != c)
        {
            throw new ArgumentException($"The Snake activation takes [{c}, steps] or [batch, {c}, steps], got {Tensor.FormatShape(input.Shape)}.");
        }

        int inner = input.Size / c / (axis == 0 ? 1 : Math.Max(1, input.Shape[0]));
        if (input.Size == 0)
        {
            return input;
        }

        var (frequency, amount) = (_frequency, _amount);
        if (frequency is null || amount is null)
        {
            var alpha = Alpha.Reshape(c);
            frequency = LogScale ? alpha.Exp() : alpha;
            var divisor = Beta is null ? frequency : LogScale ? Beta.Reshape(c).Exp() : Beta.Reshape(c);
            amount = (divisor + Epsilon).Pow(-1f);
        }

        return input + input.GroupAffine(frequency, null, c, inner).Sin().Square().GroupAffine(amount, null, c, inner);
    }

    private static Tensor Filled(int channels, float value, bool logScale, Device? device)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (logScale && !(value > 0f))
        {
            throw new ArgumentOutOfRangeException(nameof(value), value, "On a log scale the frequencies start above zero.");
        }

        var values = new float[channels];
        values.AsSpan().Fill(logScale ? PortableMathF.Log(value) : value);
        return CreateParameter(values, [channels], device ?? Device.Default);
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => Beta is null ? [Alpha] : [Alpha, Beta];

    /// <inheritdoc />
    protected override void MoveTo(Device device) => throw new NotSupportedException("The activation's values are made on their device.");

    /// <inheritdoc />
    public override void Dispose()
    {
        _frequency?.Dispose();
        _amount?.Dispose();
        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() => $"Snake({Channels}{(Beta is null ? "" : ", amounts")}{(LogScale ? ", log scale" : "")})";
}
