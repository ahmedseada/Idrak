// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

/// <summary>Global switches for automatic differentiation.</summary>
public static class Autograd
{
    [ThreadStatic]
    private static int t_disabledDepth;

    /// <summary>Whether operations on the current thread record the graph needed for <see cref="Tensor.Backward()"/>.</summary>
    public static bool IsEnabled => t_disabledDepth == 0;

    /// <summary>
    /// Turns gradient recording off on this thread until the returned scope is disposed.
    /// Use it for inference and evaluation: it is faster and allocates less.
    /// </summary>
    /// <example><c>using (Autograd.NoGrad()) { var prediction = model.Forward(x); }</c></example>
    public static NoGradScope NoGrad()
    {
        t_disabledDepth++;
        return new NoGradScope(true);
    }

    [ThreadStatic]
    private static int t_firstPassDepth;

    // The choices of a pass: pairs of what a choice was for and the choice, in the order they were made. One left open is
    // kept under the complement of what it is for until its last word comes (RecordChoice).
    internal sealed class RecordedChoices(List<int> choices)
    {
        // How many are open: while none is, a choice is only added.
        private int _open;

        public void Add(int what, int choice, bool open)
        {
            if (!open && _open > 0)
            {
                for (int i = choices.Count - 2; i >= 0; i -= 2)
                {
                    if (choices[i] == what)
                    {
                        break;                                             // the last one for it has its last word: this is another
                    }

                    if (choices[i] == ~what)
                    {
                        (choices[i], choices[i + 1]) = (what, choice);
                        _open--;
                        return;
                    }
                }
            }

            _open += open ? 1 : 0;
            choices.Add(open ? ~what : what);
            choices.Add(choice);
        }
    }

    // A recompute asks for the choices in the order its first pass made them, so the next one is the one asked for. One the
    // recompute does not ask for again (a measured path whose outcome was kept too) is passed over; one asked for in another
    // order takes the last the first pass made for it.
    internal sealed class ReplayedChoices(IReadOnlyList<int> choices)
    {
        private int _next;

        public bool TryTake(int what, out int choice)
        {
            for (int i = _next; i + 1 < choices.Count; i += 2)
            {
                if (choices[i] == what || choices[i] == ~what)
                {
                    (_next, choice) = (i + 2, choices[i + 1]);
                    return true;
                }
            }

            for (int i = _next - 2; i >= 0; i -= 2)
            {
                if (choices[i] == what || choices[i] == ~what)
                {
                    choice = choices[i + 1];
                    return true;
                }
            }

            choice = 0;
            return false;
        }
    }

    [ThreadStatic]
    private static RecordedChoices? t_recordedChoices;

    [ThreadStatic]
    private static ReplayedChoices? t_replayedChoices;

    /// <summary>
    /// Whether a pass the backward pass runs again with recording (an activation checkpoint's first pass,
    /// <see cref="FirstPass"/>) runs on this thread: operations then compute as they do while recording (the kernels and
    /// paths a gradient needs, no inference-only ones), so the kept output is the one the recompute gives, bit for bit.
    /// </summary>
    public static bool IsFirstPass => t_firstPassDepth > 0;

    /// <summary>
    /// Turns gradient recording off on this thread until disposed, for a pass the backward pass runs again with recording
    /// (activation checkpointing): operations compute as they do while recording (<see cref="IsFirstPass"/>), and each
    /// choice that hangs on the device's state at the time (a measured path or kernel, the memory free;
    /// <see cref="RecordChoice"/>) goes into <paramref name="choices"/>, which <see cref="Replay"/> hands to the recompute.
    /// </summary>
    /// <param name="choices">Receives the pass's choices, in order: for each what it was for, then the choice.</param>
    public static ChoiceScope FirstPass(List<int> choices)
    {
        ArgumentNullException.ThrowIfNull(choices);
        var scope = new ChoiceScope(t_recordedChoices, t_replayedChoices, firstPass: true);
        t_disabledDepth++;
        t_firstPassDepth++;
        t_recordedChoices = new RecordedChoices(choices);                  // a recompute's go on being read
        return scope;
    }

    /// <summary>
    /// Until disposed, the operations on this thread that make a choice <see cref="FirstPass"/> records take the one in
    /// <paramref name="choices"/> instead of choosing again (the recompute of a checkpointed pass): it runs exactly the kernels
    /// the first pass ran, whatever was measured in between.
    /// </summary>
    /// <param name="choices">What the first pass recorded.</param>
    public static ChoiceScope Replay(IReadOnlyList<int> choices)
    {
        ArgumentNullException.ThrowIfNull(choices);
        var scope = new ChoiceScope(t_recordedChoices, t_replayedChoices, firstPass: false);
        t_recordedChoices = null;
        t_replayedChoices = new ReplayedChoices(choices);
        return scope;
    }

    /// <summary>
    /// Whether this thread runs a pass whose choices are kept or replayed (<see cref="FirstPass"/>, <see cref="Replay"/>). A
    /// device (or an operation) that picks one of several kernels by what it measured, or by its state at the time, then asks
    /// <see cref="TryReplayChoice"/> before it chooses and hands what it chose to <see cref="RecordChoice"/>; false, and
    /// neither is needed, in every other pass.
    /// </summary>
    public static bool KeepsChoices => t_recordedChoices is not null || t_replayedChoices is not null;

    /// <summary>
    /// The choice the first pass made for <paramref name="what"/>, while its recompute runs on this thread; false when it made
    /// none (choose then as in any pass). It is kept for a pass recorded inside the recompute too.
    /// </summary>
    /// <param name="what">What the choice is for: a number of the operation, its shape and its device (a hash), the same in both passes.</param>
    /// <param name="choice">The choice.</param>
    public static bool TryReplayChoice(int what, out int choice)
    {
        if (t_replayedChoices is { } replayed && replayed.TryTake(what, out choice))
        {
            t_recordedChoices?.Add(what, choice, open: false);
            return true;
        }

        choice = 0;
        return false;
    }

    /// <summary>
    /// Keeps the choice made for <paramref name="what"/> for the recompute, while a first pass runs on this thread; nothing is
    /// done otherwise.
    /// </summary>
    /// <param name="what">What the choice is for, as for <see cref="TryReplayChoice"/>.</param>
    /// <param name="choice">The choice.</param>
    /// <param name="open">
    /// It may not be the last word (what runs unless a measurement that follows says otherwise): the next choice for
    /// <paramref name="what"/> that is not open takes its place, and it stands when none comes.
    /// </param>
    public static void RecordChoice(int what, int choice, bool open = false) => t_recordedChoices?.Add(what, choice, open);

    /// <summary>
    /// Until disposed, no choice made on this thread is kept or replayed: for runs that are not the pass's own (candidates
    /// being timed).
    /// </summary>
    public static ChoiceScope PauseChoices()
    {
        var scope = new ChoiceScope(t_recordedChoices, t_replayedChoices, firstPass: false);
        (t_recordedChoices, t_replayedChoices) = (null, null);
        return scope;
    }

    /// <summary>Restores what <see cref="FirstPass"/>, <see cref="Replay"/> or <see cref="PauseChoices"/> changed when disposed.</summary>
    public readonly struct ChoiceScope : IDisposable
    {
        private readonly RecordedChoices? _recorded;
        private readonly ReplayedChoices? _replayed;
        private readonly bool _firstPass;

        internal ChoiceScope(RecordedChoices? recorded, ReplayedChoices? replayed, bool firstPass) =>
            (_recorded, _replayed, _firstPass) = (recorded, replayed, firstPass);

        /// <inheritdoc />
        public void Dispose()
        {
            if (_firstPass)
            {
                t_disabledDepth--;
                t_firstPassDepth--;
            }

            t_recordedChoices = _recorded;
            t_replayedChoices = _replayed;
        }
    }

    /// <summary>
    /// Defines an operation with its own forward and backward steps, written with public tensor operations (see
    /// <see cref="DifferentiableFunction"/>). Call <see cref="DifferentiableFunction.Apply"/> to run it.
    /// </summary>
    /// <param name="name">The operation's name (for telemetry and error messages).</param>
    /// <param name="forward">Computes the result from the inputs. It runs without recording gradients.</param>
    /// <param name="backward">
    /// Given the inputs, the forward result and the gradient of the loss with respect to that result, returns the gradient
    /// with respect to each input, in order and of the input's shape (null for an input that needs none). It runs without
    /// recording gradients; the tensors it creates are disposed after the gradients are added to the inputs'.
    /// </param>
    /// <example>
    /// <code>
    /// var softplus = Autograd.Function("softplus", x => (x[0].Exp() + 1f).Log(), (x, y, g) => [g * x[0].Sigmoid()]);
    /// </code>
    /// </example>
    public static DifferentiableFunction Function(string name, Func<IReadOnlyList<Tensor>, Tensor> forward,
        Func<IReadOnlyList<Tensor>, Tensor, Tensor, IReadOnlyList<Tensor?>> backward) => new(name, forward, backward);

    [ThreadStatic]
    private static Action<Tensor, bool>? t_gradientReady;

    [ThreadStatic]
    private static int t_backwardDepth;

    /// <summary>
    /// Until the returned scope is disposed, <paramref name="ready"/> is called on this thread for each tensor that
    /// requires gradients and was created directly (a parameter) once a backward pass on this thread finished its
    /// gradient: every operation of that pass that read it has passed its gradient back. The second argument is true in
    /// the outermost backward pass and false in one run inside another's backward step (a checkpointed block's), whose
    /// parameters the outer pass may still add to. A data-parallel run reduces finished gradients while the backward pass
    /// goes on. The listener before the scope answers again after it.
    /// </summary>
    /// <param name="ready">Called with the parameter and whether the pass is the outermost.</param>
    public static IDisposable OnGradientReady(Action<Tensor, bool> ready)
    {
        ArgumentNullException.ThrowIfNull(ready);
        var scope = new ReadyScope(t_gradientReady);
        t_gradientReady = ready;
        return scope;
    }

    // A leaf's gradient is finished in the backward pass now running on this thread.
    internal static void GradientFinished(Tensor leaf)
    {
        if (t_gradientReady is { } ready)
        {
            ready(leaf, t_backwardDepth == 1);
        }
    }

    // Whether anyone listens for finished gradients on this thread (one static read in the backward loop).
    internal static bool ListensForGradients => t_gradientReady is not null;

    // A backward pass begins (true) or ends (false) on this thread: the depth tells an outer pass from one nested in it.
    internal static void Backward(bool begins) => t_backwardDepth += begins ? 1 : -1;

    private sealed class ReadyScope(Action<Tensor, bool>? previous) : IDisposable
    {
        private bool _ended;

        public void Dispose()
        {
            if (!_ended)
            {
                _ended = true;
                t_gradientReady = previous;
            }
        }
    }

    /// <summary>Restores gradient recording when disposed.</summary>
    public readonly struct NoGradScope : IDisposable
    {
        private readonly bool _active;

        internal NoGradScope(bool active) => _active = active;

        /// <inheritdoc />
        public void Dispose()
        {
            if (_active)
            {
                t_disabledDepth--;
            }
        }
    }
}
