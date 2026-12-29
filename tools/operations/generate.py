"""Generates the operation table from the device contract.

Every operation of the device contract is a method `NameKernel` on `Backend`
(src/Idrak.Abstraction/Devices/Backend.cs, then the partial files in SOURCES): the device's own kernel. Most are
virtual, with a default body that is the host fallback, a composition of other operations, or none (it returns
false). The operations of a capability interface (IFloat8Backend, IRecurrentKernels, ...) are not virtual: their body starts by forwarding to the interface,
`=> _field is { } own && own.Name(...);` (no kernel otherwise) or `if (_field is { } own) { return own.Name(...); }`
followed by the default. From those declarations and their documentation this script writes

  src/Idrak.Abstraction/Operations/Operations.g.cs    a descriptor per operation (Ops), its index and its kernel
                                                      delegate (OperationKernels), with what its default body does
  src/Idrak.Abstraction/Devices/Backend.Operations.g.cs
                                                      `Name(...)` on Backend, which runs the kernel registered for the
                                                      device (Kernels.Register) or else `NameKernel`
  src/Idrak.Abstraction.Testing/Devices/OperationCalls.g.cs
                                                      the testing kit's recorder (a kernel per operation that reports
                                                      each call with its arguments) and replay (`Name(...)` from the
                                                      recorded arguments), for the device conformance check

Every `NameKernel` needs a `<summary>`: the descriptor, the delegate and `Name(...)` reuse it.

Run it after adding, removing or changing an operation:

  python3 tools/operations/generate.py

The test "operations: ..." in tests/Idrak.Tests/OperationTests.cs fails when the generated files and Backend disagree.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BACKEND = ROOT / "src/Idrak.Abstraction/Devices/Backend.cs"
# The files declaring operations, in slot order: Backend.cs first, then partial files whose operations come after its
# (a new group of operations goes in a file of its own, appended here, so the slots of the earlier ones do not move).
SOURCES = [BACKEND, ROOT / "src/Idrak.Abstraction/Devices/Backend.Routing.cs", ROOT / "src/Idrak.Abstraction/Devices/Backend.Layout.cs",
           ROOT / "src/Idrak.Abstraction/Devices/Backend.Elements.cs", ROOT / "src/Idrak.Abstraction/Devices/Backend.Stored.cs",
           ROOT / "src/Idrak.Abstraction/Devices/Backend.Sequences.cs", ROOT / "src/Idrak.Abstraction/Devices/Backend.Groups.cs"]
# The parameters holding indices, token ids or offsets, by operation: "in" read by the kernel, "out" written
# by it, "inout" both. Each is a storage of the device's index type (BackendCapabilities.IndexType); `Name(...)` converts
# one of another type for the call (Backend.IndicesAs / IndicesBack, counted) before the kernel runs.
INDICES = {
    "LogSoftmaxTopK": {"indices": "out"},
    "Gather": {"indices": "in"},
    "GatherBFloat16": {"indices": "in"},
    "GatherBFloat16Columns": {"indices": "in"},
    "OneHot": {"indices": "in"},
    "ScatterAdd": {"indices": "in"},
    "SampleRows": {"ids": "out"},
    "PenalizeRows": {"history": "in"},
    "HistoryPush": {"ids": "in", "history": "inout"},
    "RouteTopK": {"offsets": "out", "tokenOfRow": "out", "slotRow": "out"},
    "ExpertGatedPair": {"offsets": "in"},
    "ExpertMatMul": {"offsets": "in"},
    "StoredGather": {"indices": "in"},
    "ExpertStoredMatMul": {"offsets": "in"},
}
# The storages whose element type is the kernel's own contract, by operation: every type is read as it is stored (a weight
# kept in its file's format, a conversion's source and destination), so the dispatcher never converts them. Every other
# storage that is not an index (INDICES) holds values: one of a type the device's kernel does not take
# (BackendCapabilities.ValueTypes, or a type whose ElementType.Kernels names the operation) is converted for the call
# (Backend's ValueConversions, counted) before the kernel runs, and converted back when the kernel changed it.
TYPED_AS_STORED = {
    "ConvertElements": {"source", "destination"},
    "StoredMatMul": {"weight"},
    "ExpandStored": {"weight"},
    "StoredMatMulTransposed": {"weight"},
    "StoredGather": {"weight"},
    "ExpertStoredMatMul": {"experts"},
}
# The parameter whose element type chooses the kernel, by operation (Operation.TypeParameter): a kernel may be registered
# for some types only (Kernels.RegisterFor), and a call of another type runs the next one, or the device's own. It is a
# storage kept as stored, a span of tuples whose first element is one (all of one type: the first's chooses), or the
# ElementType itself (chosen_type).
CHOSEN_BY_TYPE = {
    "StoredMatMul": "weight",
    "ExpandStored": "weight",
    "StoredMatMulTransposed": "weight",
    "StoredGather": "weight",
    "ExpertStoredMatMul": "experts",
    "KeyValueWriteStored": "type",
    "KeyValueExpandStored": "type",
    "AttentionStored": "type",
}
OPERATIONS = ROOT / "src/Idrak.Abstraction/Operations/Operations.g.cs"
DISPATCH = ROOT / "src/Idrak.Abstraction/Devices/Backend.Operations.g.cs"
CALLS = ROOT / "src/Idrak.Abstraction.Testing/Devices/OperationCalls.g.cs"

HEADER = """// <auto-generated>
// Generated by tools/operations/generate.py from src/Idrak.Abstraction/Devices/Backend.cs, Backend.Routing.cs, Backend.Layout.cs, Backend.Elements.cs, Backend.Stored.cs, Backend.Sequences.cs and Backend.Groups.cs; do not edit.
// </auto-generated>
// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

#nullable enable
"""


def split_top(text, sep=","):
    """Splits on `sep` outside brackets, parentheses and generic arguments."""
    parts, depth, current = [], 0, ""
    for ch in text:
        if ch in "([<{":
            depth += 1
        elif ch in ")]>}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current)
    return [p.strip() for p in parts]


def strip_default(parameter):
    """The parameter without its default value."""
    depth = 0
    for i, ch in enumerate(parameter):
        if ch in "([<{":
            depth += 1
        elif ch in ")]>}":
            depth -= 1
        elif ch == "=" and depth == 0:
            return parameter[:i].strip()
    return parameter


def argument(parameter):
    """The argument passing a parameter on: its name, with ref, out or in."""
    words = strip_default(parameter).split()
    modifier = next((w for w in words if w in ("ref", "out", "in")), None)
    name = words[-1]
    return f"{modifier} {name}" if modifier else name


def parts(parameter):
    """(modifier, type, name) of a parameter: modifier is ref, out, in or None."""
    words = strip_default(parameter).split()
    modifier = next((w for w in words[:-1] if w in ("ref", "out", "in")), None)
    declared = " ".join(w for w in words[:-1] if w not in ("ref", "out", "in", "params", "scoped"))
    return modifier, declared, words[-1]


def tuple_types(declared):
    """The element types of a span of tuples, `ReadOnlySpan<(Storage Packed, int Columns)>` -> [Storage, int]."""
    inner = declared[declared.index("(") + 1:declared.rindex(")")]
    return [" ".join(element.split()[:-1]) for element in split_top(inner)]


def chosen_type(op, parameters):
    """The expression of the element type that chooses `op`'s kernel (CHOSEN_BY_TYPE), or None."""
    chosen = CHOSEN_BY_TYPE.get(op)
    if chosen is None:
        return None
    declared = next((parts(q)[1] for q in split_top(parameters) if parts(q)[2] == chosen), None)
    if declared == "ElementType":
        return chosen
    kept = chosen in TYPED_AS_STORED.get(op, set())
    if kept and declared == "Storage":
        return f"{chosen}.ElementType"
    if kept and declared is not None and declared.startswith("ReadOnlySpan<(Storage "):
        first = split_top(declared[declared.index("(") + 1:declared.rindex(")")])[0].split()[-1]
        return f"{chosen}.IsEmpty ? ElementType.Float32 : {chosen}[0].{first}.ElementType"    # none: nothing to multiply
    sys.exit(f"CHOSEN_BY_TYPE: {op}'s {chosen} is neither an ElementType nor among its TYPED_AS_STORED")


def recorded(parameter):
    """How the recorder keeps an argument: storages and values as they are, spans as arrays, a ref cache as null."""
    modifier, declared, name = parts(parameter)
    if modifier == "ref":
        return "null"
    if declared.startswith("ReadOnlySpan<("):
        items = ", ".join(f"t.Item{i + 1}" for i in range(len(tuple_types(declared))))
        return f"Array.ConvertAll({name}.ToArray(), t => new object?[] {{ {items} }})"
    if declared.startswith("ReadOnlySpan<"):
        return f"{name}.ToArray()"
    return name


def unboxed(declared, value):
    """A recorded value cast back to its declared type."""
    return f"({declared}){value}" if declared.endswith("?") else f"({declared}){value}!"


def replayed(parameter, i):
    """The argument a replay passes from the recorded `a[i]`."""
    modifier, declared, _name = parts(parameter)
    if modifier == "ref":
        return "ref cache"
    if declared.startswith("ReadOnlySpan<("):
        items = ", ".join(unboxed(t, f"t[{j}]") for j, t in enumerate(tuple_types(declared)))
        return f"Array.ConvertAll((object?[][])a[{i}]!, t => ({items}))"
    if declared.startswith("ReadOnlySpan<"):
        element = declared[declared.index("<") + 1:-1]
        return f"({element}[])a[{i}]!"
    return unboxed(declared, f"a[{i}]")


def documentation(source, start):
    """The `///` lines right above the declaration starting at `start`, without their indentation and slashes."""
    lines = source[:start].split("\n")[:-1]
    block = []
    while lines and lines[-1].strip().startswith("///"):
        block.insert(0, lines.pop().strip()[3:].removeprefix(" "))
    return block


def body(source, end):
    """The default body after the parameter list at `end`: `=> ...;` or a block, as written."""
    rest = source[end:].lstrip()
    if rest.startswith("=>"):
        return rest[:rest.index(";") + 1]
    depth, i = 0, 0
    while True:
        depth += {"{": 1, "}": -1}.get(rest[i], 0)
        i += 1
        if depth == 0 and rest[i - 1] == "}":
            break
    return rest[:i]


# The forward of a capability interface's operation: `=> _field is { } own && own.Name(...);` (nothing else: no kernel
# without the interface), or a block starting with `if (_field is { } own) { return own.Name(...); }` (or a void call and
# `return;`) followed by the default.
FORWARD_NONE = re.compile(r"=>\s*(_\w+) is \{ \} own && own\.\w+\(.*\);\Z", re.S)
FORWARD_BLOCK = re.compile(r"\{\s*if \((_\w+) is \{ \} own\)\s*\{\s*(?:return )?own\.\w+\([^;]*\);\s*(?:return;\s*)?\}\s*", re.S)


def capability(text):
    """(field, default body) of a capability forward, or (None, the body) for an operation of the device itself."""
    match = FORWARD_NONE.match(text)
    if match:
        return match.group(1), "=> false;"
    match = FORWARD_BLOCK.match(text)
    if match:
        return match.group(1), "{\n        " + text[match.end():]
    return None, text


def fallback(text):
    """What a default body does: KernelSource.None, Host or Composed."""
    if text.startswith("=>"):
        return "None" if re.fullmatch(r"=>\s*(false|0)\s*;", text) else "Composed"
    return "Host" if "new HostCall(" in text else "Composed"


def operations(source):
    """(name, return type, parameter list, doc lines, fallback, default body, capability field) of every `public [virtual] ... NameKernel(...)` in order."""
    found = []
    for match in re.finditer(r"^    public (virtual )?(.+?) (\w+)Kernel\(", source, re.M):
        start = match.end()
        depth, i = 1, start
        while depth:
            depth += {"(": 1, ")": -1}.get(source[i], 0)
            i += 1
        parameters = " ".join(source[start:i - 1].split())
        docs = documentation(source, match.start())
        name = match.group(3)
        if not any(line.startswith("<summary>") for line in docs):
            sys.exit(f"{name}Kernel in Backend ({', '.join(p.name for p in SOURCES)}) has no <summary>: the generated descriptor needs one")
        field, default = capability(body(source, i))
        if (field is None) != (match.group(1) is not None):
            sys.exit(f"{name}Kernel in Backend ({', '.join(p.name for p in SOURCES)}): a device's own operation is virtual, a capability's forwards to its interface")
        found.append((name, match.group(2), parameters, docs, fallback(default), default, field))
    return found


def summary(docs):
    """The text of the `<summary>` element of a doc block, as lines."""
    text = "\n".join(docs)
    inner = text[text.index("<summary>") + len("<summary>"):text.index("</summary>")]
    return [line for line in inner.strip("\n").split("\n")]


def outside_backend(lines, members):
    """Doc lines for a declaration outside Backend: crefs to Backend's members qualified, parameter references as code."""
    result = []
    for line in lines:
        line = re.sub(r'<see cref="(\w+)"\s*/>', lambda m: f'<see cref="Backend.{m.group(1)}"/>' if m.group(1) in members else m.group(0), line)
        result.append(line)
    return result


def as_code(lines):
    """Parameter references written as code (for a declaration without those parameters)."""
    return [re.sub(r'<paramref name="(\w+)"\s*/>', r"<c>\1</c>", line) for line in lines]


def choose(d, returns, guarded, own, indent, last=False):
    """Appends the call of a device's own kernel from NameRegistered: through NameGuarded where refused kernels fall back."""
    if returns == "void":
        d.append(f"{indent}if (RefusedKernelsFallBack)")
        d.append(f"{indent}{{")
        d.append(f"{indent}    {guarded};")
        d.append(f"{indent}}}")
        d.append(f"{indent}else")
        d.append(f"{indent}{{")
        d.append(f"{indent}    {own};")
        d.append(f"{indent}}}")
        if not last:
            d.append("")
            d.append(f"{indent}return;")
    else:
        d.append(f"{indent}return RefusedKernelsFallBack ? {guarded} : {own};")


def value_storages(op, parameters):
    """(name, optional) of each storage of `op` holding values: not an index (INDICES), not typed as stored."""
    skip = set(INDICES.get(op, {})) | TYPED_AS_STORED.get(op, set())
    found = []
    for q in split_top(parameters):
        modifier, declared, name = parts(q)
        if modifier is None and declared in ("Storage", "Storage?") and name not in skip:
            found.append((name, declared == "Storage?"))
    return found


def dispatch_body(d, returns, own, guarded, registered):
    """The three ways a call runs: the device's own kernel, its guarded call, or the registered path."""
    if returns == "void":
        d.append("        if (_kernels is null && _moves is null)")
        d.append("        {")
        d.append(f"            {own};")
        d.append("        }")
        d.append("        else if (ReferenceEquals(_kernels, s_guardedKernels))")
        d.append("        {")
        d.append(f"            {guarded};")
        d.append("        }")
        d.append("        else")
        d.append("        {")
        d.append(f"            {registered};")
        d.append("        }")
    else:
        d.append(f"        return _kernels is null && _moves is null ? {own} : ReferenceEquals(_kernels, s_guardedKernels) ? {guarded} : {registered};")


def generate():
    # One text for every source, in order: positions stay within a file (each ends with a newline), so a declaration's
    # documentation and body are read as in its own file.
    source = "\n".join(path.read_text(encoding="utf-8") for path in SOURCES)
    ops = operations(source)
    if not ops:
        sys.exit(f"no `public virtual ... NameKernel(` in {BACKEND}")
    members = set(re.findall(r"^    public (?:abstract |virtual |override |static )*[\w<>?,\[\]() ]+? (\w+)[(\s]", source, re.M))
    members |= {name for name, *_ in ops}

    # Overloads share the method name; their descriptors and delegates are numbered (MaxPoolBackward, MaxPoolBackward2).
    seen, named, bodies, fields = {}, [], {}, {}
    for name, returns, parameters, docs, default, text, field in ops:
        seen[name] = seen.get(name, 0) + 1
        op = name if seen[name] == 1 else f"{name}{seen[name]}"
        named.append((name, op, returns, parameters, docs, default))
        bodies[op] = text
        fields[op] = field
    overloaded = {name for name, count in seen.items() if count > 1}
    for op, kept in TYPED_AS_STORED.items():
        found = next((p for name, o, r, p, *_ in named if o == op), None)
        if found is None or any(n not in [parts(q)[2] for q in split_top(found)] for n in kept):
            sys.exit(f"TYPED_AS_STORED names {op} or a parameter of it that Backend does not declare")
    for op in CHOSEN_BY_TYPE:
        found = next((p for name, o, r, p, *_ in named if o == op), None)
        if found is None:
            sys.exit(f"CHOSEN_BY_TYPE names {op}, which Backend does not declare")
        chosen_type(op, found)
    for op, uses in INDICES.items():
        found = next((p for name, o, r, p, *_ in named if o == op), None)
        if found is None:
            sys.exit(f"INDICES names {op}, which Backend does not declare")
        names = [parts(p)[2] for p in split_top(found)]
        if any(n not in names for n in uses) or next(r for _, o, r, *_ in named if o == op) != "void":
            sys.exit(f"INDICES: {op} has no parameter among {', '.join(uses)}, or returns a value")

    o = [HEADER, "using Idrak.Abstraction.Devices;", "", "namespace Idrak.Abstraction.Operations;", ""]
    o.append("/// <summary>The index of each operation in a device's kernel slots (see <see cref=\"Ops\"/>).</summary>")
    o.append("internal static class OperationIndex")
    o.append("{")
    for index, (_, op, *_rest) in enumerate(named):
        o.append(f"    public const int {op} = {index};")
    o.append("")
    o.append(f"    /// <summary>The number of operations.</summary>")
    o.append(f"    public const int Count = {len(named)};")
    o.append("}")
    o.append("")
    o.append("/// <summary>")
    o.append("/// The kernel delegate of each operation (<see cref=\"Operation.KernelType\"/>): the device's backend, then the operation's")
    o.append("/// arguments. A kernel registered with <see cref=\"Kernels.Register\"/> has its operation's type, checked by the compiler.")
    o.append("/// </summary>")
    o.append("public static class OperationKernels")
    o.append("{")
    for i, (_, op, returns, parameters, docs, _default) in enumerate(named):
        plain = ", ".join(strip_default(p) for p in split_top(parameters))
        if i:
            o.append("")
        o.append("    /// <summary>")
        o.append(f"    /// A kernel for <see cref=\"Ops.{op}\"/>, given the device it runs on (<c>backend</c>) and the operation's arguments:")
        o.extend(f"    /// {line}".rstrip() for line in outside_backend(summary(docs), members))
        o.append("    /// </summary>")
        o.append(f"    public delegate {returns} {op}(Backend backend{', ' + plain if plain else ''});")
    o.append("}")
    o.append("")
    o.append("/// <summary>")
    o.append("/// The operations of the device contract, one descriptor each, in slot order. A device runs each through")
    o.append("/// <c>Backend.Name(...)</c>; <see cref=\"Kernels.Register\"/> adds kernels for them.")
    o.append("/// </summary>")
    o.append("public static partial class Ops")
    o.append("{")
    for method, op, _returns, _parameters, docs, default in named:
        o.append("    /// <summary>")
        o.extend(f"    /// {line}".rstrip() for line in as_code(outside_backend(summary(docs), members)))
        o.append("    /// </summary>")
        described = [] if op not in INDICES else ["IndexParameters = [" + ", ".join(f'"{n}"' for n in INDICES[op]) + "]"]
        described += [] if op not in CHOSEN_BY_TYPE else [f'TypeParameter = "{CHOSEN_BY_TYPE[op]}"']
        indices = " { " + ", ".join(described) + " }" if described else ""
        o.append(f"    public static readonly Operation<OperationKernels.{op}> {op} = new(\"{op}\", OperationIndex.{op}, KernelSource.{default}){indices};")
        o.append("")
    o.append("    /// <summary>Every operation, by <see cref=\"Operation.Index\"/>.</summary>")
    o.append("    public static IReadOnlyList<Operation> All { get; } =")
    o.append("    [")
    for _, op, *_rest in named:
        o.append(f"        {op},")
    o.append("    ];")
    o.append("")
    o.append("    /// <summary>The operation named <paramref name=\"name\"/> (as <see cref=\"Operation.Name\"/>, any case), or null.</summary>")
    o.append("    public static Operation? Find(string name)")
    o.append("    {")
    o.append("        foreach (var operation in All)")
    o.append("        {")
    o.append("            if (operation.Name.Equals(name, StringComparison.OrdinalIgnoreCase))")
    o.append("            {")
    o.append("                return operation;")
    o.append("            }")
    o.append("        }")
    o.append("")
    o.append("        return null;")
    o.append("    }")
    o.append("}")

    d = [HEADER, "using System.Runtime.CompilerServices;", "using Idrak.Abstraction.Devices.Cpu;", "using Idrak.Abstraction.Operations;", "", "namespace Idrak.Abstraction.Devices;", ""]
    d.append("// Name(...) runs the kernel registered for the device, else its own NameKernel. With RetryOnHost on, the device's own")
    d.append("// kernel of an operation whose default is the host fallback runs under a HostRetry: a DeviceException is reported")
    d.append("// with the operation and the call runs again through NameOnHost, a copy of NameKernel's default body. Composed")
    d.append("// operations need no retry of their own (their parts retry one by one), and operations with no fallback throw.")
    d.append("// A registered kernel is not retried: it is an app's or a plug-in's choice for this device (it may handle some cases")
    d.append("// itself and pass others to the device's kernel or elsewhere), so the dispatcher can't tell which host computation")
    d.append("// matches it or whether its error came from the device at all; its errors reach the caller. An operation the device")
    d.append("// has no kernel of its own for already runs its host fallback: it is not retried (it would only run twice).")
    d.append("// On a device that guards its moves (an IOffloadingBackend) every call takes the second path, inside an operation scope.")
    d.append("// On a device that builds its kernels when first used (BuildsKernelsWhenUsed: a driver may refuse one, throwing a")
    d.append("// KernelUnavailableException) a refused kernel falls back whatever RetryOnHost says: an operation with a host fallback")
    d.append("// runs NameOnHost, a composed one NameComposed (a copy of its default body), one with no kernel otherwise returns its")
    d.append("// \"none\" value so the caller takes its own path; other errors reach the caller. Its calls take a third path,")
    d.append("// NameGuarded (the device's kernel in a try region, free until it throws), straight from Name(...) when nothing else")
    d.append("// takes them off the fast path (its slots are s_guardedKernels), else from NameRegistered; which operations the device")
    d.append("// owns is looked up only when a kernel is refused (the catch's filter).")
    d.append("public abstract partial class Backend")
    d.append("{")
    for i, (method, op, returns, parameters, docs, default) in enumerate(named):
        arguments = ", ".join(argument(p) for p in split_top(parameters))
        plain = ", ".join(strip_default(p) for p in split_top(parameters))
        call = f"kernel(this{', ' + arguments if arguments else ''})"
        own = f"{method}Kernel({arguments})"
        registered = f"{op}Registered({arguments})"
        guarded = f"{op}Guarded({arguments})"
        slot = f"Kernel(OperationIndex.{op}{f', {chosen_type(op, parameters)}' if op in CHOSEN_BY_TYPE else ''})"
        if i:
            d.append("")
        # The fast path (no kernel registered for this device and no trace: one field read) is inlined into the call
        # site; the registered path stays out of line.
        runs = f"Runs <see cref=\"Ops.{op}\"/>: the kernel registered for this device (<see cref=\"Kernels.Register\"/>), else <c>{method}Kernel</c>."
        if any("</remarks>" in line for line in docs):
            d.extend(f"    /// {line.replace('</remarks>', f'<para>{runs}</para></remarks>')}".rstrip() for line in docs)
        else:
            d.extend(f"    /// {line}".rstrip() for line in docs)
            d.append(f"    /// <remarks>{runs}</remarks>")
        d.append("    [MethodImpl(MethodImplOptions.AggressiveInlining)]")
        d.append(f"    public {returns} {method}({parameters})")
        d.append("    {")
        uses = INDICES.get(op)
        values = value_storages(op, parameters)
        if uses:
            # An index storage of another type than this device's kernel takes: converted once for the call.
            check = " || ".join(f"!ReferenceEquals({n}.ElementType, indexType)" for n in uses)
            d.append(f"        var indexType = IndexTypeAt(OperationIndex.{op});")
            d.append(f"        if ({check})")
            d.append("        {")
            d.append(f"            {op}Converted({arguments});")
            d.append("            return;")
            d.append("        }")
            d.append("")
        if values:
            # A value storage of a type other than float32 (one field read each): the dispatcher checks it against the
            # kernel's value types and converts it for the call where the kernel does not take it.
            check = " || ".join(f"({n} is not null && {n}.Typed)" if optional else f"{n}.Typed" for n, optional in values)
            d.append(f"        if ({check})")
            d.append("        {")
            if returns == "void":
                d.append(f"            {op}Values({arguments});")
                d.append("            return;")
            else:
                d.append(f"            return {op}Values({arguments});")
            d.append("        }")
            d.append("")
        dispatch_body(d, returns, own, guarded, registered)
        d.append("    }")
        if values:
            mapped = ", ".join(f"{argument(q)}Value" if parts(q)[2] in [n for n, _ in values] else argument(q) for q in split_top(parameters))
            d.append("")
            d.append(f"    // {op} with a value storage of another type than float32: each one the kernel does not take converted once for the")
            d.append("    // call, counted, and converted back when the kernel changed it.")
            d.append("    [MethodImpl(MethodImplOptions.NoInlining)]")
            d.append(f"    private {returns} {op}Values({plain})")
            d.append("    {")
            d.append(f"        using var valueConversions = new ValueConversions(this, Ops.{op}, OperationIndex.{op});")
            for n, optional in values:
                d.append(f"        var {n}Value = valueConversions.{'Maybe' if optional else 'In'}({n});")
            if returns == "void":
                d.append(f"        {op}Run({mapped});")
                d.append("        valueConversions.Done();")
            else:
                d.append(f"        var returned = {op}Run({mapped});")
                d.append("        valueConversions.Done();")
                d.append("        return returned;")
            d.append("    }")
            d.append("")
            d.append("    [MethodImpl(MethodImplOptions.NoInlining)]")
            d.append(f"    private {returns} {op}Run({plain})")
            d.append("    {")
            dispatch_body(d, returns, own, guarded, registered)
            d.append("    }")
        if uses:
            # Each index storage in the kernel's type (converted in when read), the call, then each written one converted back.
            converted = [(n, f"{n}As", use) for n, use in uses.items()]
            mapped = ", ".join(next((a for n, a, _ in converted if n == argument(p)), argument(p)) for p in split_top(parameters))
            d.append("")
            d.append(f"    // {op} with index storages of another type than this device's kernel takes: each converted once for the call, counted.")
            d.append("    [MethodImpl(MethodImplOptions.NoInlining)]")
            d.append(f"    private void {op}Converted({plain})")
            d.append("    {")
            for n, a, use in converted:
                d.append(f"        var {a} = IndicesAs(Ops.{op}, {n}, OperationIndex.{op}, read: {'false' if use == 'out' else 'true'});")
            writes = any(use != "in" for _, _, use in converted)
            if writes:
                d.append("        bool done = false;")
            d.append("        try")
            d.append("        {")
            d.append(f"            {method}({mapped});")
            if writes:
                d.append("            done = true;")
            d.append("        }")
            d.append("        finally")
            d.append("        {")
            for n, a, use in converted:
                d.append(f"            IndicesBack(Ops.{op}, {n}, {a}, write: {'false' if use == 'in' else 'done'});")
            d.append("        }")
            d.append("    }")
        d.append("")
        d.append("    [MethodImpl(MethodImplOptions.NoInlining)]")
        d.append(f"    private {returns} {op}Registered({plain})")
        d.append("    {")
        # On a device that guards its moves (an IOffloadingBackend), the call is an operation: no move runs between reading the
        # storages' addresses and queuing the work that uses them.
        d.append("        using var operation = EnterOperation();")
        if default == "Host":
            # With RetryOnHost the device's own kernel runs under a HostRetry (see the comment the file starts with).
            ret = "" if returns == "void" else "return "
            host = f"{op}OnHost({arguments})"
            d.append(f"        if ({slot} is OperationKernels.{op} kernel)")
            d.append("        {")
            d.append(f"            {ret}{call};")
            if returns == "void":
                d.append("            return;")
            d.append("        }")
            d.append("")
            d.append("        if (!RetryOnHost)")
            d.append("        {")
            choose(d, returns, guarded, own, "            ")
            d.append("        }")
            d.append("")
            d.append(f"        if (!OwnsKernel(OperationIndex.{op}))")
            d.append("        {")
            d.append(f"            {ret}{own};")
            if returns == "void":
                d.append("            return;")
            d.append("        }")
            d.append("")
            d.append(f"        var retry = new HostRetry(Ops.{op});")
            d.append("        try")
            d.append("        {")
            d.append(f"            {ret}{own};")
            d.append("        }")
            d.append("        catch (DeviceException failure)")
            d.append("        {")
            d.append("            retry.Failed(this, failure);")
            d.append(f"            {ret}{host};")
            d.append("        }")
            d.append("        finally")
            d.append("        {")
            d.append("            retry.End();")
            d.append("        }")
            fallback_call, where = host, "the host"
        else:
            # A composed operation falls back to a copy of its default body, one with no kernel otherwise to its "none".
            ret = "" if returns == "void" else "return "
            composed = default == "Composed"
            fallback_call = f"{op}Composed({arguments})" if composed else "default"
            where = "its composed path" if composed else "the caller's path"
            d.append(f"        if ({slot} is OperationKernels.{op} kernel)")
            d.append("        {")
            d.append(f"            {ret}{call};")
            if returns == "void":
                d.append("            return;")
            d.append("        }")
            d.append("")
            choose(d, returns, guarded, own, "        ", last=True)
        d.append("    }")
        # The call on a device whose refused kernels fall back: the device's kernel, and a refused one's fallback (only
        # for a kernel of the device's own: an operation it has none for runs its fallback already).
        d.append("")
        d.append(f"    // {op} on a device whose refused kernels fall back (BuildsKernelsWhenUsed): {where} when its kernel is refused.")
        d.append("    [MethodImpl(MethodImplOptions.NoInlining)]")
        d.append(f"    private {returns} {op}Guarded({plain})")
        d.append("    {")
        d.append("        try")
        d.append("        {")
        d.append(f"            {'' if returns == 'void' else 'return '}{own};")
        d.append("        }")
        d.append(f"        catch (KernelUnavailableException refused) when (OwnsKernel(OperationIndex.{op}))")
        d.append("        {")
        d.append(f"            FellBack(Ops.{op}.Name, refused, \"{where}\");")
        d.append(f"            {'' if returns == 'void' else 'return '}{fallback_call};")
        d.append("        }")
        d.append("    }")
        if default == "Host":
            # The default body of NameKernel, not virtual: the host fallback whatever the device overrides (or whichever
            # capability it implements), counted as a host call of the operation.
            text = bodies[op]
            d.append("")
            if fields[op] is None:
                d.append(f"    // The host fallback of {op} (the default body of {method}Kernel), for RetryOnHost.")
                d.append(f"    private {returns} {op}OnHost({plain})")
            else:
                # A capability's operation: the device's own kernel (its interface) runs it on the host for what it has
                # no pass for.
                d.append(f"    /// <summary>")
                d.append(f"    /// The host fallback of <see cref=\"{method}\"/> (what runs on a device without its capability interface), for")
                d.append(f"    /// <see cref=\"RetryOnHost\"/> and for a device's own kernel to run the cases it has no pass for.")
                d.append(f"    /// </summary>")
                d.append(f"    protected {returns} {op}OnHost({plain})")
            d.extend(f"    {line}" if j == 0 else line.rstrip() for j, line in enumerate(text.split("\n")))
        elif default == "Composed":
            # The default body of NameKernel: what a refused kernel of the device's own falls back to.
            d.append("")
            d.append(f"    // The composed path of {op} (the default body of {method}Kernel), for a refused kernel (BuildsKernelsWhenUsed).")
            d.append(f"    private {returns} {op}Composed({plain})")
            d.extend(f"    {line}" if j == 0 else line.rstrip() for j, line in enumerate(bodies[op].split("\n")))

    # Which operations a device has a kernel of its own for: its NameKernel overrides Backend's (a delegate bound to the
    # device's method says which type declares it: no method is looked up by name), or it implements the operation's
    # capability interface. An overloaded method needs a delegate type to pick its overload.
    d.append("")
    for method, op, returns, parameters, _docs, _default in named:
        if method in overloaded and fields[op] is None:
            plain = ", ".join(strip_default(p) for p in split_top(parameters))
            d.append(f"    private delegate {returns} {op}Own({plain});")
            d.append("")
    d.append("    // Which operations `b` has a kernel of its own for, by operation index (Kernels.OwnKernels keeps it per device type).")
    d.append("    internal static bool[] OwnKernelsOf(Backend b)")
    d.append("    {")
    d.append("        var own = new bool[OperationIndex.Count];")
    for method, op, *_rest in named:
        if fields[op] is not None:
            d.append(f"        own[OperationIndex.{op}] = b.{fields[op]} is not null;")
        elif method in overloaded:
            d.append(f"        own[OperationIndex.{op}] = Overrides(({op}Own)b.{method}Kernel);")
        else:
            d.append(f"        own[OperationIndex.{op}] = Overrides(b.{method}Kernel);")
    d.append("        return own;")
    d.append("    }")
    d.append("}")

    c = [HEADER, "using Idrak.Abstraction.Devices;", "using Idrak.Abstraction.Operations;", "",
         "namespace Idrak.Abstraction.Testing.Devices;", ""]
    c.append("// Every operation of the device contract, as the conformance check records and replays it.")
    c.append("internal static class OperationCalls")
    c.append("{")
    c.append("    // The operations this file knows; Ops.All.Count when it is current.")
    c.append(f"    public const int Count = {len(named)};")
    c.append("")
    c.append("    // The parameter names of each operation (after the backend), by operation index.")
    c.append("    public static readonly string[][] Parameters =")
    c.append("    [")
    for _method, _op, _returns, parameters, _docs, _default in named:
        names = ", ".join(f'"{parts(p)[2]}"' for p in split_top(parameters))
        c.append(f"        [{names}],")
    c.append("    ];")
    c.append("")
    c.append("    // Registers, for devices of `kind`, a kernel per operation that reports each call to `recorder` with its arguments")
    c.append("    // and runs the device's own kernel (NameKernel).")
    c.append("    public static IDisposable[] Intercept(string kind, CallRecorder recorder) =>")
    c.append("    [")
    for method, op, returns, parameters, _docs, _default in named:
        split = split_top(parameters)
        typed = ", ".join(["Backend backend"] + [strip_default(p) for p in split])
        boxed = ", ".join(recorded(p) for p in split)
        arguments = ", ".join(argument(p) for p in split)
        c.append(f"        Kernels.Register(Ops.{op}, kind, (OperationKernels.{op})(({typed}) =>")
        c.append("        {")
        c.append(f"            var call = recorder.Enter(backend, Ops.{op}, [{boxed}]);")
        c.append("            try")
        c.append("            {")
        if returns == "void":
            c.append(f"                backend.{method}Kernel({arguments});")
            c.append("                CallRecorder.Returned(call, null);")
        else:
            c.append(f"                var result = backend.{method}Kernel({arguments});")
            c.append("                CallRecorder.Returned(call, result);")
            c.append("                return result;")
        c.append("            }")
        c.append("            finally")
        c.append("            {")
        c.append("                recorder.Exit(call);")
        c.append("            }")
        c.append("        })),")
    c.append("    ];")
    c.append("")
    c.append("    // Runs `operation` on `backend` through the dispatcher (Backend.Name(...)) with arguments as Intercept records them;")
    c.append("    // returns what it returns (null for nothing).")
    c.append("    public static object? Invoke(Backend backend, Operation operation, object?[] a)")
    c.append("    {")
    c.append("        IDisposable? cache = null;")
    c.append("        try")
    c.append("        {")
    c.append("            switch (operation.Index)")
    c.append("            {")
    for index, (method, op, returns, parameters, _docs, _default) in enumerate(named):
        arguments = ", ".join(replayed(p, i) for i, p in enumerate(split_top(parameters)))
        c.append(f"                case {index}:")
        if returns == "void":
            c.append(f"                    backend.{method}({arguments});")
            c.append("                    return null;")
        else:
            c.append(f"                    return backend.{method}({arguments});")
    c.append("                default:")
    c.append("                    throw new NotSupportedException($\"{operation} is not known to this version of the testing kit.\");")
    c.append("            }")
    c.append("        }")
    c.append("        finally")
    c.append("        {")
    c.append("            cache?.Dispose();")
    c.append("        }")
    c.append("    }")
    c.append("}")

    OPERATIONS.parent.mkdir(parents=True, exist_ok=True)
    OPERATIONS.write_text("\n".join(o) + "\n", encoding="utf-8", newline="\n")
    DISPATCH.write_text("\n".join(d) + "\n", encoding="utf-8", newline="\n")
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    CALLS.write_text("\n".join(c) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(named)} operations: {OPERATIONS.relative_to(ROOT)}, {DISPATCH.relative_to(ROOT)}, {CALLS.relative_to(ROOT)}")


if __name__ == "__main__":
    generate()
