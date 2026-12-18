// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// A network whose layers form a graph rather than a chain: values can be used several times (skip connections,
/// branches) and combined. Nodes run in order; each is a layer (<see cref="Linear"/>, <see cref="Conv2d"/>,
/// <see cref="BatchNorm"/>, … or your own) or one of the graph's operations (the structural identity, cast, add, sub, mul,
/// div, concat, shape, gather, slice, unsqueeze, squeeze, reshape; and matmul, relu, tanh, sigmoid, exp, log, abs, neg,
/// sqrt, pow, clip, leaky_relu, elu, hard_sigmoid, hard_swish, max, min, softmax, flatten, transpose, reduce_mean,
/// global_average_pool), following the ONNX operators of the same names. Values are read by position. Integer
/// values such as shapes are computed on the host, so shape arithmetic works for any batch size. Constants are buffers:
/// they move with the model and are saved with its weights. <see cref="ToJson"/> and <see cref="FromJson"/> describe a
/// graph, its layers through their own descriptions. The ONNX importer creates these for models with skip connections, and the ONNX exporter writes
/// them back.
/// </summary>
public sealed class GraphModule : Module, Idrak.Onnx.Abstractions.IOnnxExportable
{
    /// <inheritdoc />
    Idrak.Onnx.Abstractions.OnnxValue Idrak.Onnx.Abstractions.IOnnxExportable.ExportOnnx(Idrak.Onnx.Abstractions.OnnxGraph graph, Idrak.Onnx.Abstractions.OnnxValue input,
        IReadOnlyList<int> outputShape) => Idrak.Onnx.OnnxLayerExports.Graph(graph, this, input);

    // The operations a node can run, following the ONNX operators of the same names: a layer, the structural ones (which
    // also work on integer values computed on the host) and the element-wise and tensor ones.
    private const string Operations = "layer, identity, cast, add, sub, mul, div, concat, shape, gather, slice, unsqueeze, squeeze, reshape, matmul, "
        + "relu, tanh, sigmoid, exp, log, abs, neg, sqrt, pow, clip, leaky_relu, elu, hard_sigmoid, hard_swish, max, min, softmax, flatten, "
        + "transpose, reduce_mean, global_average_pool";

    private const string Format = "idrak-graph/1";
    private readonly List<GraphNode> _nodes;

    // The values by position (their slots): the integer constants, the float constants, the input, then each node's output
    // in order. A pass reads every value by its slot; the names stay only for the description and the messages.
    private readonly string[] _integerNames;
    private readonly GraphValues.HostValue[] _integers;
    private readonly string[] _constantNames;
    private readonly Tensor[] _constants;
    private readonly int[][] _inputSlots;                                   // each node's inputs' slots (-1: an omitted optional input)
    private readonly int _inputSlot;
    private readonly int _outputSlot;

    /// <summary>Creates the graph.</summary>
    /// <param name="input">Name of the input value.</param>
    /// <param name="output">Name of the value returned.</param>
    /// <param name="nodes">The operations, in an order where every input is available when its node runs.</param>
    /// <param name="constants">Float constants (the module takes ownership).</param>
    /// <param name="integers">Integer constants (shapes, axes, indices) with their dimensions.</param>
    /// <exception cref="ArgumentException">A node uses a value before it is computed, is a layer node without a layer or
    /// runs an operation that is not registered; or the output is never computed.</exception>
    public GraphModule(string input, string output, IEnumerable<GraphNode> nodes, IEnumerable<(string Name, Tensor Value)>? constants = null,
        IEnumerable<(string Name, long[] Values, int[] Dims)>? integers = null)
    {
        Input = input;
        Output = output;
        _nodes = [.. nodes];
        var floats = constants?.ToList() ?? [];
        var whole = integers?.ToList() ?? [];
        _integerNames = [.. whole.Select(c => c.Name)];
        _integers = [.. whole.Select(c => new GraphValues.HostValue(c.Values, c.Dims))];
        _constantNames = [.. floats.Select(c => c.Name)];
        _constants = [.. floats.Select(c => c.Value)];
        _inputSlot = _integers.Length + _constants.Length;

        // The names, resolved once here where they come in: each input to the latest value of its name defined before its
        // node (the slots walked back from the last defined), as a pass by name would read it.
        var names = new string[_inputSlot + 1 + _nodes.Count];
        _integerNames.CopyTo(names, 0);
        _constantNames.CopyTo(names, _integers.Length);
        names[_inputSlot] = input;
        _inputSlots = new int[_nodes.Count][];
        for (int n = 0; n < _nodes.Count; n++)
        {
            var node = _nodes[n];
            int defined = _inputSlot + 1 + n;
            var slots = new int[node.Inputs.Count];
            for (int i = 0; i < slots.Length; i++)
            {
                string name = node.Inputs[i];
                slots[i] = name.Length == 0 ? -1
                    : SlotOf(names, defined, name) is int slot ? slot
                    : throw new ArgumentException($"Node '{node.Output}' ({node.Op}) uses '{name}' before it is computed.");
            }

            if (node.Op == "layer" && node.Layer is null)
            {
                throw new ArgumentException($"Node '{node.Output}' is a layer node without a layer.");
            }

            if (!IsOperation(node.Op))
            {
                throw new ArgumentException($"Node '{node.Output}' uses the operation '{node.Op}', which is not registered (a graph runs {Operations}).");
            }

            _inputSlots[n] = slots;
            names[defined] = node.Output;
        }

        _outputSlot = SlotOf(names, names.Length, output) ?? throw new ArgumentException($"The output '{output}' is never computed.");
    }

    /// <summary>Name of the input value.</summary>
    public string Input { get; }

    /// <summary>Name of the output value.</summary>
    public string Output { get; }

    /// <summary>The operations in execution order.</summary>
    public IReadOnlyList<GraphNode> Nodes => _nodes;

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _nodes.Where(n => n.Layer is not null).Select(n => n.Layer!);

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => base.Buffers().Concat(_constants);

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        for (int i = 0; i < _constants.Length; i++)
        {
            _constants[i] = MoveTensor(_constants[i], device);
        }
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        foreach (var constant in _constants)
        {
            constant.Dispose();
        }

        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() => $"GraphModule({_nodes.Count} nodes, {Children().Count()} layers)";

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) =>
        Trace(input)[_outputSlot] as Tensor ?? throw new InvalidOperationException($"The output '{Output}' is an integer value, not a tensor.");

    // Every value the graph computes for `input`, by slot (InputSlot, NodeSlot, OutputSlot): tensors, and integers
    // computed on the host (GraphValues.HostValue).
    internal object[] Trace(Tensor input)
    {
        var values = new object[_inputSlot + 1 + _nodes.Count];
        _integers.CopyTo(values, 0);
        _constants.CopyTo(values, _integers.Length);
        values[_inputSlot] = input;
        var reader = new SlotInputs(values);                                // one input reader for every node, not one per node
        for (int n = 0; n < _nodes.Count; n++)
        {
            reader.Node = _nodes[n];
            reader.Slots = _inputSlots[n];
            values[_inputSlot + 1 + n] = RunNode(reader.Node, reader.Arg);
        }

        return values;
    }

    // The input's slot, a node's output's, the output's, and a node's inputs' (-1 for an omitted one).
    internal int InputSlot => _inputSlot;

    internal int OutputSlot => _outputSlot;

    internal int NodeSlot(int node) => _inputSlot + 1 + node;

    internal IReadOnlyList<int> InputSlots(int node) => _inputSlots[node];

    // The name of the value in `slot` (an integer constant, a float constant, the input or a node's output).
    internal string NameOf(int slot) =>
        slot < _integers.Length ? _integerNames[slot]
        : slot < _inputSlot ? _constantNames[slot - _integers.Length]
        : slot == _inputSlot ? Input
        : _nodes[slot - _inputSlot - 1].Output;

    // Reads the inputs of the node being run by their slots: one instance and one delegate serve a whole pass (each node is
    // run before the next is set).
    private sealed class SlotInputs
    {
        private readonly object[] _values;

        public SlotInputs(object[] values)
        {
            _values = values;
            Arg = Read;
        }

        public GraphNode Node { get; set; } = null!;

        public int[] Slots { get; set; } = [];

        public Func<int, object> Arg { get; }

        private object Read(int i) => Slots[i] >= 0 ? _values[Slots[i]] : throw new InvalidOperationException($"Value '{Node.Inputs[i]}' is not available.");
    }

    // The latest of the first `count` names equal to `name`, or null.
    private static int? SlotOf(string[] names, int count, string name)
    {
        for (int i = count - 1; i >= 0; i--)
        {
            if (string.Equals(names[i], name, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return null;
    }

    // Whether a node may run `op`: a fixed switch over the graph's own operations.
    private static bool IsOperation(string op) => op is "layer" or "identity" or "cast" or "add" or "sub" or "mul" or "div" or "concat" or "shape"
        or "gather" or "slice" or "unsqueeze" or "squeeze" or "reshape" or "matmul" or "relu" or "tanh" or "sigmoid" or "exp" or "log" or "abs"
        or "neg" or "sqrt" or "pow" or "clip" or "leaky_relu" or "elu" or "hard_sigmoid" or "hard_swish" or "max" or "min" or "softmax"
        or "flatten" or "transpose" or "reduce_mean" or "global_average_pool";

    // The float constants in order, and the integer constants.
    internal IReadOnlyList<(string Name, Tensor Value)> Constants => [.. _constantNames.Select((n, i) => (n, _constants[i]))];

    internal IReadOnlyList<(string Name, long[] Values, int[] Dims)> IntegerConstants => [.. _integerNames.Select((n, i) => (n, _integers[i].Values, _integers[i].Dims))];

    // Runs one node of a graph being read (the ONNX importer's), its inputs by name through the reader's own `lookup` (null
    // for a value that is not available).
    internal static object RunNode(GraphNode node, Func<string, object?> lookup) =>
        RunNode(node, i => lookup(node.Inputs[i]) ?? throw new InvalidOperationException($"Value '{node.Inputs[i]}' is not available."));

    private static object RunNode(GraphNode node, Func<int, object> arg)
    {
        try
        {
            return Run(node, arg, node.Inputs.Count);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            throw new InvalidOperationException($"Graph node '{node.Output}' ({node.Op}) failed: {ex.Message}", ex);
        }
    }

    // An integer value computed on the host, as the graph holds it.
    internal static object IntegerValue(long[] values, int[] dims) => new GraphValues.HostValue(values, dims);

    // A value's integers: a host value's own, or a tensor's values truncated.
    internal static long[] AsIntegers(object value) => GraphValues.AsIntegers(value);

    // ------------------------------------------------------------------ operations


    private static object Run(GraphNode node, Func<int, object> arg, int count)
    {
        var a = node.Attributes;
        Tensor T(int i) => arg(i) as Tensor ?? throw new InvalidOperationException($"input {i} must be a tensor");
        long[] Ints(int i) => AsIntegers(arg(i));
        long[]? Axes(int inputIndex) => a?["axes"] is JsonArray axes ? [.. axes.Select(v => (long)v!)] : count > inputIndex && node.Inputs[inputIndex].Length > 0 ? Ints(inputIndex) : null;
        long Int(string name, long fallback) => a?[name] is JsonValue v ? (long)v : fallback;
        float Float(string name, float fallback) => a?[name] is JsonValue v ? (float)v : fallback;
        bool Has(int i) => count > i && node.Inputs[i].Length > 0;

        switch (node.Op)
        {
            case "layer":
                return node.Layer!.Forward(T(0));
            case "identity" or "cast":
                return arg(0);
            case "add" or "sub" or "mul" or "div":
                return Binary(node.Op, arg(0), arg(1));
            case "reshape":
                return Reshape(T(0), Ints(1), Int("allowzero", 0) == 1);
            case "concat":
                int concatAxis = (int)Int("axis", 0);
                var parts = Enumerable.Range(0, count).Select(arg).ToList();
                if (parts.All(v => v is GraphValues.HostValue))
                {
                    return new GraphValues.HostValue([.. parts.SelectMany(v => ((GraphValues.HostValue)v).Values)], [parts.Sum(v => ((GraphValues.HostValue)v).Values.Length)]);
                }

                var tensors = parts.Select(v => v as Tensor ?? throw new NotSupportedException("concatenating tensors with integer values")).ToList();
                return Tensor.Concat(tensors, Normalize(concatAxis, tensors[0].Rank));
            case "shape":
                var shape = arg(0) is Tensor st ? st.Shape.ToArray() : ((GraphValues.HostValue)arg(0)).Dims;
                int start = Normalize((int)Int("start", 0), shape.Length + 1), end = a?["end"] is JsonValue e ? Normalize((int)e, shape.Length + 1) : shape.Length;
                return new GraphValues.HostValue([.. shape[start..end].Select(d => (long)d)], [end - start]);
            case "gather":
                return Gather(arg(0), arg(1), (int)Int("axis", 0));
            case "slice":
                return Slice(arg(0), Ints(1), Ints(2), count > 3 && node.Inputs[3].Length > 0 ? Ints(3) : null, count > 4 && node.Inputs[4].Length > 0 ? Ints(4) : null);
            case "unsqueeze":
                return Unsqueeze(arg(0), Axes(1) ?? throw new InvalidOperationException("unsqueeze needs axes"));
            case "squeeze":
                return Squeeze(arg(0), Axes(1));
            case "matmul":
                return T(0).MatMul(T(1));
            case "relu":
                return T(0).Relu();
            case "tanh":
                return T(0).Tanh();
            case "sigmoid":
                return T(0).Sigmoid();
            case "exp":
                return T(0).Exp();
            case "log":
                return T(0).Log();
            case "abs":
                return T(0).Abs();
            case "neg":
                return -T(0);
            case "sqrt":
                return (T(0).Log() * 0.5f).Exp();
            case "pow":
                return Pow(T(0), Single(T(1), "pow", "exponent"));
            case "clip":
                return Clip(T(0), Has(1) ? Single(T(1), "clip", "minimum") : a?["min"] is not null ? Float("min", 0f) : null,
                    Has(2) ? Single(T(2), "clip", "maximum") : a?["max"] is not null ? Float("max", 0f) : null);
            case "leaky_relu":
                return T(0).Relu() - (-T(0)).Relu() * Float("alpha", 0.01f);
            case "elu":
                return T(0).Relu() + ((-(-T(0)).Relu()).Exp() - 1f) * Float("alpha", 1f);
            case "hard_sigmoid":
                return Clip(T(0) * Float("alpha", 0.2f) + Float("beta", 0.5f), 0f, 1f);
            case "hard_swish":
                return T(0) * Clip(T(0) * (1f / 6f) + 0.5f, 0f, 1f);
            case "max":
                return Fold(arg, count, (x, y) => Binary("add", y, Relu(Binary("sub", x, y))));     // y + relu(x − y)
            case "min":
                return Fold(arg, count, (x, y) => Binary("sub", x, Relu(Binary("sub", x, y))));     // x − relu(x − y)
            case "softmax":
                var s = T(0);
                long softmaxAxis = Int("axis", -1);
                return softmaxAxis == -1 || softmaxAxis == s.Rank - 1 ? s.Softmax() : throw new NotSupportedException("softmax over an axis other than the last");
            case "flatten":
                var f = T(0);
                int at = Normalize((int)Int("axis", 1), f.Rank), outer = 1;
                for (int i = 0; i < at; i++)
                {
                    outer *= f.Shape[i];
                }

                return f.Reshape(outer, f.Size / Math.Max(outer, 1));
            case "transpose":
                var x0 = T(0);
                int[] perm = a?["perm"] is JsonArray p ? [.. p.Select(v => (int)v!)] : [.. Enumerable.Range(0, x0.Rank).Reverse()];
                return x0.Permute(perm);
            case "reduce_mean":
                var r = T(0);
                long[] reduceAxes = a?["axes"] is JsonArray given ? [.. given.Select(v => (long)v!)] : Has(1) ? Ints(1) : [.. Enumerable.Range(0, r.Rank).Select(i => (long)i)];
                bool keep = Int("keepdims", 1) == 1;
                foreach (int reduce in reduceAxes.Select(v => Normalize((int)v, r.Rank)).OrderDescending())
                {
                    r = r.Mean(reduce, keep);
                }

                return r;
            case "global_average_pool":
                var g = T(0);
                return g.Reshape(g.Shape[0], g.Shape[1], -1).Mean(2).Reshape(g.Shape[0], g.Shape[1], 1, 1);
            default:
                throw new NotSupportedException($"the graph operation '{node.Op}' is not registered (a graph runs {Operations})");
        }
    }

    // A single value's float (a pow's exponent, a clip's bound given as an input).
    private static float Single(Tensor t, string op, string what) => t.Size == 1 ? t.ToArray()[0] : throw new NotSupportedException($"{op} with a {what} that is not a single value");

    // x^e from multiplications for small whole exponents (any sign of x), otherwise exp(e · log x) (x must be positive).
    private static Tensor Pow(Tensor x, float e)
    {
        if (e == MathF.Floor(e) && e is >= 0f and <= 8f)
        {
            if (e == 0f)
            {
                return x * 0f + 1f;
            }

            var result = x;
            for (int i = 1; i < (int)e; i++)
            {
                result *= x;
            }

            return result;
        }

        return (x.Log() * e).Exp();
    }

    // min(max(x, lo), hi) from two ReLUs: lo + relu(x − lo) − relu(x − hi).
    private static Tensor Clip(Tensor x, float? lo, float? hi) => (lo, hi) switch
    {
        ({ } l, { } h) => (x - l).Relu() - (x - h).Relu() + l,
        ({ } l, null) => (x - l).Relu() + l,
        (null, { } h) => h - (h - x).Relu(),
        _ => x,
    };

    private static object Relu(object value) => ((Tensor)value).Relu();

    // The inputs combined left to right.
    private static Tensor Fold(Func<int, object> arg, int count, Func<object, object, object> combine)
    {
        object result = arg(0);
        for (int i = 1; i < count; i++)
        {
            result = combine(result, arg(i));
        }

        return result as Tensor ?? throw new InvalidOperationException("expected a tensor");
    }

    internal static int Normalize(int axis, int rank) => axis < 0 ? axis + rank : axis;

    internal static object Binary(string op, object left, object right)
    {
        if (left is GraphValues.HostValue hl && right is GraphValues.HostValue hr)
        {
            long Apply(long x, long y) => op switch { "add" => x + y, "sub" => x - y, "mul" => x * y, _ => x / y };
            return hl.Values.Length == hr.Values.Length ? new GraphValues.HostValue([.. hl.Values.Zip(hr.Values, Apply)], hl.Dims)
                : hr.Values.Length == 1 ? new GraphValues.HostValue([.. hl.Values.Select(v => Apply(v, hr.Values[0]))], hl.Dims)
                : new GraphValues.HostValue([.. hr.Values.Select(v => Apply(hl.Values[0], v))], hr.Dims);
        }

        var a = left as Tensor ?? throw new NotSupportedException("integer values with tensors");
        var b = right as Tensor ?? throw new NotSupportedException("integer values with tensors");
        if (b.Size == 1 && a.Size != 1 || b.Size == 1 && a.Size == 1 && b.Rank <= a.Rank)
        {
            float v = b.ToArray()[0];
            return op switch { "add" => a + v, "sub" => a - v, "mul" => a * v, _ => a / v };
        }

        if (a.Size == 1)
        {
            float v = a.ToArray()[0];
            return op switch
            {
                "add" => b + v,
                "sub" => v - b,
                "mul" => b * v,
                _ => throw new NotSupportedException("dividing a scalar by a tensor"),
            };
        }

        if (a.Shape.SequenceEqual(b.Shape))
        {
            return op switch { "add" => a + b, "sub" => a - b, "mul" => a * b, _ => throw new NotSupportedException("dividing by a tensor") };
        }

        // Broadcasting: the smaller operand (leading 1-sized dimensions dropped) must equal the other's trailing dimensions.
        var small = Trim(b);
        if (op is "add" or "sub" && small.Rank < a.Rank && a.Shape[(a.Rank - small.Rank)..].SequenceEqual(small.Shape))
        {
            return op == "add" ? a + small : a + small * -1f;
        }

        small = Trim(a);
        if (op == "add" && small.Rank < b.Rank && b.Shape[(b.Rank - small.Rank)..].SequenceEqual(small.Shape))
        {
            return b + small;
        }

        throw new NotSupportedException($"{op} of shapes {Tensor.FormatShape(a.Shape)} and {Tensor.FormatShape(b.Shape)} (only equal shapes, scalars and trailing broadcasts)");
    }

    // Drops leading 1-sized dimensions of a constant-like operand ([1, C] → [C]) so trailing broadcasts line up.
    private static Tensor Trim(Tensor t)
    {
        int lead = 0;
        while (lead < t.Rank - 1 && t.Shape[lead] == 1)
        {
            lead++;
        }

        return lead == 0 ? t : t.Reshape(t.Shape[lead..]);
    }

    private static Tensor Reshape(Tensor x, long[] target, bool allowZero)
    {
        var shape = new int[target.Length];
        for (int i = 0; i < target.Length; i++)
        {
            shape[i] = target[i] == 0 && !allowZero ? x.Shape[i] : (int)target[i];
        }

        return x.Reshape(shape);
    }

    private static object Gather(object data, object indices, int axis)
    {
        var index = indices switch
        {
            GraphValues.HostValue h => h,
            Tensor t => new GraphValues.HostValue([.. t.ToArray().Select(v => (long)v)], t.Shape.ToArray()),
            _ => throw new InvalidOperationException("bad indices"),
        };
        if (data is GraphValues.HostValue host)
        {
            long Pick(long i) => host.Values[i < 0 ? i + host.Values.Length : i];
            return new GraphValues.HostValue([.. index.Values.Select(Pick)], index.Dims);
        }

        var x = (Tensor)data;
        axis = Normalize(axis, x.Rank);
        var pieces = index.Values.Select(i => x.Narrow(axis, (int)(i < 0 ? i + x.Shape[axis] : i), 1)).ToList();
        var gathered = pieces.Count == 1 ? pieces[0] : Tensor.Concat(pieces, axis);
        int[] shape = [.. x.Shape[..axis].ToArray(), .. index.Dims, .. x.Shape[(axis + 1)..].ToArray()];
        return gathered.Reshape(shape);
    }

    private static object Slice(object data, long[] starts, long[] ends, long[]? axes, long[]? steps)
    {
        if (steps is not null && steps.Any(s => s != 1))
        {
            throw new NotSupportedException("slices with a step other than 1");
        }

        if (data is GraphValues.HostValue host)
        {
            int n = host.Values.Length;
            int from = (int)Math.Clamp(starts[0] < 0 ? starts[0] + n : starts[0], 0, n), to = (int)Math.Clamp(ends[0] < 0 ? ends[0] + n : ends[0], 0, n);
            return new GraphValues.HostValue(host.Values[from..Math.Max(from, to)], [Math.Max(0, to - from)]);
        }

        var x = (Tensor)data;
        for (int i = 0; i < starts.Length; i++)
        {
            int axis = Normalize((int)(axes?[i] ?? i), x.Rank), size = x.Shape[axis];
            int from = (int)Math.Clamp(starts[i] < 0 ? starts[i] + size : starts[i], 0, size);
            int to = (int)Math.Clamp(ends[i] < 0 ? ends[i] + size : ends[i], 0, size);
            if (from != 0 || to != size)
            {
                x = x.Narrow(axis, from, Math.Max(0, to - from));
            }
        }

        return x;
    }

    private static object Unsqueeze(object data, long[] axes)
    {
        int[] dims = data is Tensor t ? t.Shape.ToArray() : ((GraphValues.HostValue)data).Dims;
        var result = dims.ToList();
        foreach (int axis in axes.Select(v => Normalize((int)v, dims.Length + axes.Length)).Order())
        {
            result.Insert(axis, 1);
        }

        return data is Tensor tensor ? tensor.Reshape([.. result]) : new GraphValues.HostValue(((GraphValues.HostValue)data).Values, [.. result]);
    }

    private static object Squeeze(object data, long[]? axes)
    {
        int[] dims = data is Tensor t ? t.Shape.ToArray() : ((GraphValues.HostValue)data).Dims;
        var drop = new bool[dims.Length];                                  // the dropped axes, by position
        for (int i = 0; i < dims.Length; i++)
        {
            drop[i] = axes is null && dims[i] == 1;
        }

        foreach (long axis in axes ?? [])
        {
            drop[Normalize((int)axis, dims.Length)] = true;
        }

        int[] result = [.. dims.Where((d, i) => !drop[i])];
        return data is Tensor tensor ? tensor.Reshape(result) : new GraphValues.HostValue(((GraphValues.HostValue)data).Values, result);
    }

    // ------------------------------------------------------------------ description

    /// <summary>
    /// The graph as JSON (format "idrak-graph/1"): nodes, constants' shapes and the integer constants. Weights and float
    /// constants are not included; save them with <see cref="Idrak.ModuleFiles.Save(Module, string)"/>. A layer node holds
    /// its layer's own description (<see cref="IDescribedLayer"/>); a layer that does not describe itself is refused.
    /// </summary>
    public JsonObject ToJson() => new()
    {
        ["format"] = Format,
        ["input"] = Input,
        ["output"] = Output,
        ["constants"] = new JsonArray([.. _constantNames.Select((n, i) => (JsonNode)new JsonObject
        {
            ["name"] = n,
            ["shape"] = new JsonArray([.. _constants[i].Shape.ToArray().Select(d => (JsonNode)d)]),
        })]),
        ["integers"] = new JsonArray([.. _integerNames.Select((n, i) => (JsonNode)new JsonObject
        {
            ["name"] = n,
            ["values"] = new JsonArray([.. _integers[i].Values.Select(v => (JsonNode)v)]),
            ["dims"] = new JsonArray([.. _integers[i].Dims.Select(d => (JsonNode)d)]),
        })]),
        ["nodes"] = new JsonArray([.. _nodes.Select(n =>
        {
            var node = new JsonObject
            {
                ["op"] = n.Op,
                ["inputs"] = new JsonArray([.. n.Inputs.Select(i => (JsonNode)i)]),
                ["output"] = n.Output,
            };
            if (n.Attributes is not null)
            {
                node["attributes"] = n.Attributes.DeepClone();
            }

            if (n.Layer is not null)
            {
                node["layer"] = LayerDescriptions.Describe(n.Layer);
            }

            return (JsonNode)node;
        })]),
    };

    /// <summary>
    /// Rebuilds a graph described by <see cref="ToJson"/> on <paramref name="device"/>, with zero constants and fresh layers
    /// (load the weights next); each layer made again from its description by a fixed switch over the library's type names.
    /// </summary>
    public static GraphModule FromJson(JsonObject description, Device? device = null)
    {
        if ((string?)description["format"] != Format)
        {
            throw new InvalidDataException($"Not a Idrak graph description (format '{description["format"]}').");
        }

        device ??= Device.Default;
        var constants = description["constants"]!.AsArray().Select(c =>
        {
            int[] shape = [.. c!["shape"]!.AsArray().Select(d => (int)d!)];
            return ((string)c["name"]!, Tensor.Persistent(new float[shape.Aggregate(1, (x, y) => x * y)], shape, device, requiresGrad: false));
        }).ToList();
        var integers = description["integers"]!.AsArray().Select(c =>
            ((string)c!["name"]!, c["values"]!.AsArray().Select(v => (long)v!).ToArray(), c["dims"]!.AsArray().Select(v => (int)v!).ToArray()));
        var nodes = description["nodes"]!.AsArray().Select(n => new GraphNode(
            (string)n!["op"]!,
            [.. n["inputs"]!.AsArray().Select(i => (string)i!)],
            (string)n["output"]!,
            n["attributes"]?.DeepClone().AsObject(),
            n["layer"] is JsonObject layer ? LayerDescriptions.Create(layer, device) : null));
        return new GraphModule((string)description["input"]!, (string)description["output"]!, nodes, constants, integers);
    }

    /// <summary>Whether <paramref name="description"/> is a graph description (rather than a network builder's).</summary>
    public static bool IsDescription(JsonObject description) => (string?)description["format"] == Format;
}
