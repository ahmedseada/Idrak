// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;

namespace Idrak.Gpu.Vulkan;

// How a decoding step runs (DecodingContext.CaptureStep, ComputeGraph): replayed from a recorded graph (secondary command
// buffers executed from the batch, VulkanBackend.Graphs.cs), recorded with simultaneous use (a replay may be queued while
// the last is pending) or without it (a replay waits for its last one first, so a driver may chain the buffers rather
// than copy them), or run live every step (no graph: recording refused, CaptureEnabled false, the step's commands queued
// as any). Which is fastest is the device's and its driver's own matter, and only the real step tells: one driver ran a
// decoding step slower replayed than live, while a step of dependent element-wise dispatches timed at start ranked the
// forms the other way on it. So the form is a choice of the decoding step re-timed in its chunks as a decode
// lane's tie is (StepRetimes: each form takes whole chunks in turns, forwards then backwards, timed by halves on the
// device, its chunks started over where the step's time jumps inside the set): the three forms open as a step set at the
// first recording of a step of that shape (GraphFormKeyFor: its layers' caches, so a small model's decision never stands
// for another's), not a choice inside another set's lane; replayed, the formula's choice, runs until the set is decided,
// and a tie within 3 % of the fastest holding replayed keeps it (StepRetimes.Open's keepFirst). A live chunk's first step
// asks the step's choices as a recording does (RunLiveSteps), so its other ties are decided in whichever form it runs.
// The decision is stored with the kernel choices, and a set left open re-opens in a later process (OpenTies). Other
// recordings (a measurement's, a training step's, a graph recorded directly) stay replayed. IDRAK_VULKAN_GRAPHS names the
// form instead (replayed, single or live); IDRAK_VULKAN_HIDE=graphs still turns graphs off. The same bits in every form:
// the same commands in the same order.
internal sealed unsafe partial class VulkanBackend : ILiveSteps
{
    /// <summary>How a decoding step runs (see the file's header); the values are the step set's lanes and the record's.</summary>
    internal enum GraphForm
    {
        /// <summary>Replayed from a graph recorded with simultaneous use (as before).</summary>
        Replayed,

        /// <summary>Replayed from a graph recorded without simultaneous use, a replay waiting for its last one.</summary>
        Single,

        /// <summary>Run live every step (no graph).</summary>
        Live,
    }

    /// <summary>The choice's key among the kernel choices (its record and its open tie) for a decoding step of <paramref name="layers"/> layers' caches.</summary>
    internal static VulkanTuneKey GraphFormKeyFor(int layers) => new(VulkanTuneOp.GraphForm, 0, layers, 0, 0);

    // The forms, the formula's (replayed) first: the step set's lanes.
    private static readonly int[] GraphForms = [(int)GraphForm.Replayed, (int)GraphForm.Single, (int)GraphForm.Live];

    // A live chunk's recording (RunLiveSteps): what stands for its executable, and the thread whose live step asks the
    // step sets now (0: none).
    private static readonly IntPtr LiveExecutable = -1;
    private int _liveThread;

    // The decoding step about to be recorded (DecodingStep: its layers' caches; 0: not a decoding step's recording), and the
    // latest decoding step's (the facts).
    private int _stepLayers, _formLayers;

    // IDRAK_VULKAN_GRAPHS, read at start (null: decided in the step); how this process decided a forms' set (the facts).
    private GraphForm? _graphFormSetting;
    private string? _graphFormHow;

    /// <summary>Tests: the form every decoding step takes instead of the device's (null: the device's); its step set is not timed meanwhile.</summary>
    internal GraphForm? GraphFormForTests { get; set; }

    /// <summary>Live steps run (tests and diagnostics).</summary>
    internal long LiveSteps;

    /// <summary>A form's name (IDRAK_VULKAN_GRAPHS, the facts).</summary>
    internal static string GraphFormName(GraphForm form) => form switch
    {
        GraphForm.Single => "single",
        GraphForm.Live => "live",
        _ => "replayed",
    };

    /// <summary>The form a name names, or null.</summary>
    internal static GraphForm? ParseGraphForm(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        "replayed" => GraphForm.Replayed,
        "single" => GraphForm.Single,
        "live" => GraphForm.Live,
        _ => null,
    };

    // Whether graphs are recorded here at all: IDRAK_VULKAN_HIDE=graphs records none, nor IDRAK_VULKAN_CHECK_NAN (a recorded
    // command has not run, so its output could not be checked), nor a run that times every command alone.
    private bool GraphsOn => !CheckNan && !ProfileCommands && _features.Has(VulkanFeatures.Graphs);

    // Reads IDRAK_VULKAN_GRAPHS at start.
    private void ReadGraphFormSetting() => _graphFormSetting = ParseGraphForm(Environment.GetEnvironmentVariable("IDRAK_VULKAN_GRAPHS"));

    void ILiveSteps.DecodingStep(int layers) => _stepLayers = Math.Max(layers, 0);

    // The form the record for a step of `layers` stands for now: decided, or its step set's turn; null where nothing is
    // recorded (replayed then: the set opens at the step's first recording). Under the _tuned lock.
    private GraphForm? RecordedFormLocked(int layers)
    {
        if (!OwnLocked(GraphFormKeyFor(layers), out int held))
        {
            return null;
        }

        int value = StepRetimes.IsCode(held, out int at) ? _steps.Holds(at) ? _steps.Value(at) : (int)GraphForm.Replayed : held;
        return (uint)value <= (uint)GraphForm.Live ? (GraphForm)value : GraphForm.Replayed;
    }

    // The forms' step set's place for a step of `layers` where it is open, else −1. Under the _tuned lock.
    private int FormSetLocked(int layers) =>
        OwnLocked(GraphFormKeyFor(layers), out int held) && StepRetimes.IsCode(held, out int at) && _steps.Holds(at) ? at : -1;

    // Whether the decoding step about to be recorded runs live (CaptureEnabled false): the tests' form, the setting, else
    // the record's (read once; a tie left open by an earlier process stands for replayed until the step's first recording
    // re-opens it). Not a decoding step's recording: no.
    private bool StepsLiveNow
    {
        get
        {
            int layers = _stepLayers;
            if (layers == 0)
            {
                return false;
            }

            if ((GraphFormForTests ?? _graphFormSetting) is GraphForm fixedForm)
            {
                return fixedForm == GraphForm.Live;
            }

            lock (_tuned)
            {
                if (!_tuningLoaded)
                {
                    _tuningLoaded = true;
                    LoadTuning();
                }

                return RecordedFormLocked(layers) == GraphForm.Live;
            }
        }
    }

    // The form a recording made now takes (BeginCapture, once the recording is counted): a decoding step's is the tests'
    // form, the setting, else the record's (an open tie re-opened at its first use), else the three forms opened as a step
    // set (replayed until its turn moves on), the set asked by the recording; any other (a measurement's, a graph recorded
    // directly) replayed. A decoding step's recording that finds live (it reaches BeginCapture only when called directly)
    // records replayed.
    private GraphForm StepForm()
    {
        int layers = _stepLayers;
        if (layers == 0 || _measureRecording)
        {
            return GraphForm.Replayed;
        }

        _formLayers = layers;
        var key = GraphFormKeyFor(layers);
        if ((GraphFormForTests ?? _graphFormSetting) is not GraphForm form)
        {
            if (!TryTuned(key, out int value))
            {
                value = OpenGraphForms(key);
            }

            form = (uint)value <= (uint)GraphForm.Live ? (GraphForm)value : GraphForm.Replayed;
        }

        AskGraphForm(layers);                                              // an open set stays open while the form is fixed
        return form == GraphForm.Live ? GraphForm.Replayed : form;
    }

    // Opens the forms' step set for `key` (the formula's replayed standing, stored as the open tie's winner): the value it
    // stands for now, replayed also where no set opens (no timestamps, tuning off, a follower).
    private int OpenGraphForms(VulkanTuneKey key)
    {
        lock (_tuned)
        {
            if (OwnLocked(key, out int held))
            {
                return held;                                               // another thread opened it meanwhile
            }

            if (!Autotune || t_timing || MeasurementsHeld || OpenStepLocked(key, GraphForms) is not int opened)
            {
                return (int)GraphForm.Replayed;
            }

            _tuned[key] = opened;
        }

        SaveTuning(key, (int)GraphForm.Replayed);
        SaveOpenTie(key, new OpenTie(GraphForms, OpenTieKind.Step, float.NaN, 0));
        if (LogTuning)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (a decoding step of {key.A} layers: replayed, single and live re-timed in its chunks; replayed until decided, a tie within 3 % holding it keeps it)"));
        }

        return (int)GraphForm.Replayed;
    }

    // The forms' step set for a step of `layers` asked by the recording being made (a step's, or a live chunk's first
    // step): it holds the choice.
    private void AskGraphForm(int layers)
    {
        lock (_tuned)
        {
            if (FormSetLocked(layers) is int at and >= 0)
            {
                _steps.Asked(at, _captures);
            }
        }
    }

    // Whether step set `index` is a forms' set while the tests fix the form (its chunks then go untimed: what runs is not
    // its turn's form). Under the _tuned lock.
    private bool PinnedFormSetLocked(int index) => GraphFormForTests is not null && index >= 0 && _stepKeys[index].Op == VulkanTuneOp.GraphForm;

    /// <summary>How the latest decoding step runs here now, and how that was chosen (the device's facts).</summary>
    internal (GraphForm Form, string How) GraphFormChoice
    {
        get
        {
            if (!GraphsOn)
            {
                return (GraphForm.Live, "graphs off here");
            }

            if (GraphFormForTests is GraphForm pinned)
            {
                return (pinned, "tests");
            }

            if (_graphFormSetting is GraphForm set)
            {
                return (set, "IDRAK_VULKAN_GRAPHS");
            }

            int layers = _formLayers;
            lock (_tuned)
            {
                return layers > 0 && RecordedFormLocked(layers) is GraphForm form
                    ? (form, string.Create(CultureInfo.InvariantCulture, $"a step of {layers} layers: ") + (FormSetLocked(layers) >= 0
                        ? "re-timed in its chunks, its turn now" : _graphFormHow ?? "decided in its chunks (stored)"))
                    : (GraphForm.Replayed, "the formula's, until a decoding step is recorded (then re-timed in its chunks)");
            }
        }
    }

    // The form and how it was chosen, for the device's facts.
    private string DescribeGraphForm()
    {
        var (form, how) = GraphFormChoice;
        return $"{GraphFormName(form)} ({how})";
    }

    /// <summary>Tests: the forms' choices forgotten in this process (their sets released), so a decoding step's next recording opens its set anew.</summary>
    internal void ForgetGraphFormsForTests()
    {
        lock (_tuned)
        {
            foreach (var key in _tuned.Keys.Where(k => k.Op == VulkanTuneOp.GraphForm).ToArray())
            {
                if (_tuned.Remove(key, out int held) && StepRetimes.IsCode(held, out int at) && _steps.Holds(at))
                {
                    _steps.Release(at);
                }
            }

            _openTies?.RemoveAll(entry => entry.Key.Op == VulkanTuneOp.GraphForm);
        }
    }

    /// <summary>
    /// Tests: the form the record for the latest decoding step's shape holds (decided or its set's turn) and whether its set
    /// is open; null where none (or no decoding step yet).
    /// </summary>
    internal (GraphForm Form, bool Open)? GraphFormRecordForTests()
    {
        int layers = _formLayers;
        lock (_tuned)
        {
            return layers > 0 && RecordedFormLocked(layers) is GraphForm form ? (form, FormSetLocked(layers) >= 0) : null;
        }
    }

    // A refused recording's steps run live (DecodingContext.ReplaySteps; `layers`: the step's). Where graphs are recorded
    // here (the refusal was the form's), a chunk's first step at a new epoch is the live step's recording: the choices it
    // asks are the step sets' asks, as a recording's (StepUseLocked), the forms' set's too; then the chunk takes its turn as
    // a replayed one does (StepChunk), timed by halves on the device where a set takes the chunks. Elsewhere (graphs off) the
    // steps just run.
    void ILiveSteps.RunLiveSteps(int times, int layers, Action step)
    {
        int from = 0;
        if (GraphsOn && DeviceTimestamps && Autotune)
        {
            bool records;
            lock (_tuned)
            {
                records = _stepExecutable != LiveExecutable || _stepCapturedEpoch != _steps.Epoch;
                if (records)
                {
                    _captures++;
                    _captureEpoch = _steps.Epoch;
                }
            }

            if (records)
            {
                _liveThread = Environment.CurrentManagedThreadId;
                try
                {
                    _formLayers = layers;
                    AskGraphForm(layers);
                    step();
                    Interlocked.Increment(ref LiveSteps);
                }
                finally
                {
                    _liveThread = 0;
                    lock (_tuned)
                    {
                        (_stepExecutable, _stepCapturedEpoch, _stepCapture) = (LiveExecutable, _captureEpoch, _captures);
                    }
                }

                from = 1;
            }

            if (times > from && StepChunk(LiveExecutable, times - from, count => RunLive(count, step)))
            {
                return;
            }
        }

        RunLive(times - from, step);
    }

    // `count` live steps.
    private void RunLive(int count, Action step)
    {
        for (int i = 0; i < count; i++)
        {
            step();
        }

        Interlocked.Add(ref LiveSteps, count);
    }

    // The forms' medians, for the facts: each form's median step time.
    private static string GraphFormsText(int[] lanes, float[] medians) =>
        string.Join(", ", lanes.Select((lane, i) => string.Create(CultureInfo.InvariantCulture, $"{GraphFormName((GraphForm)lane)} {1000f * medians[i]:F1} us")));
}
