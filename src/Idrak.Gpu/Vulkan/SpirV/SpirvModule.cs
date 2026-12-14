// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// Writes one SPIR-V 1.3 compute module (Vulkan 1.1): capability Shader, the Logical / GLSL450 memory model, the
/// GLSL.std.450 instructions, one entry point "main" with its local size, and a single function. Types and constants
/// are created once and shared; every other instruction goes into its section in the order the specification requires.
/// A module may declare extensions (SPV_KHR_cooperative_matrix) for the devices that report them.
/// </summary>
internal sealed class SpirvModule
{
    /// <summary>SPIR-V 1.3, the version Vulkan 1.1 consumes without extensions (StorageBuffer is core).</summary>
    public const uint Version = 0x00010300;

    private const uint Magic = 0x07230203;

    private readonly List<uint> _annotations = [];
    private readonly List<uint> _debug = [];
    private readonly List<uint> _globals = [];                           // types, constants and global variables
    private List<uint> _variables = [];                                  // the function's variables (first block)
    private readonly List<uint> _prologue = [];                          // loads at the start of the first block
    private List<uint> _body = [];                                       // the function's code after its first label
    private readonly List<uint> _functions = [];                         // the helper functions, each whole (after the entry point's)
    private (List<uint> Variables, List<uint> Body, bool Terminated, List<uint> Header)? _helper;   // the entry point's code while a helper is written
    private readonly Dictionary<string, uint> _types = [];
    private readonly Dictionary<(uint Type, uint Bits), uint> _constants = [];
    private readonly List<uint> _interface = [];
    // The capabilities declared, a bit each at its code (emitted in ascending order), and the extensions as declared
    // (emitted sorted, each once).
    private readonly ulong[] _capabilities = new ulong[CapabilityCodes / 64];
    private readonly List<string> _extensions = [];

    // Codes of the capabilities a module may declare: every one the generators use is below.
    private const int CapabilityCodes = 8192;
    private readonly List<uint> _modes = [];                             // execution modes after LocalSize (whole instructions)
    private uint _next = 1;
    private bool _terminated;

    /// <summary>Creates the module and its fixed parts: the extended instruction set and the function's first block.</summary>
    public SpirvModule()
    {
        GlslSet = Id();
        Function = Id();
        EntryLabel = Id();
    }

    /// <summary>The id of the GLSL.std.450 import.</summary>
    public uint GlslSet { get; }

    /// <summary>The id of the entry-point function.</summary>
    public uint Function { get; }

    /// <summary>The label of the function's first block, where its variables are declared.</summary>
    public uint EntryLabel { get; }

    /// <summary>Whether the current block already ended with a branch or return.</summary>
    public bool Terminated => _terminated;

    /// <summary>A fresh result id.</summary>
    public uint Id() => _next++;

    /// <summary>Declares a capability beyond Shader (61 GroupNonUniform, 63 GroupNonUniformArithmetic, …), once.</summary>
    public void Capability(uint capability)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(capability, (uint)CapabilityCodes);
        _capabilities[capability >> 6] |= 1UL << (int)(capability & 63);
    }

    /// <summary>Whether the module declares <paramref name="capability"/>.</summary>
    public bool Declares(uint capability) => capability < CapabilityCodes && (_capabilities[capability >> 6] & (1UL << (int)(capability & 63))) != 0;

    /// <summary>Declares a SPIR-V extension ("SPV_KHR_cooperative_matrix"), once.</summary>
    public void Extension(string name) => _extensions.Add(name);              // each emitted once (Build)

    /// <summary>Adds an execution mode of the entry point (after its LocalSize): <paramref name="mode"/> with its literal operands.</summary>
    public void ExecutionMode(uint mode, params uint[] operands) => Emit(_modes, SpirvOp.ExecutionMode, [Function, mode, .. operands]);

    /// <summary>
    /// Whether the module declares the Vulkan memory model (<see cref="UseVulkanMemoryModel"/>) in place of GLSL450.
    /// </summary>
    public bool VulkanMemoryModel { get; private set; }

    /// <summary>
    /// Declares the Vulkan memory model (OpMemoryModel Logical Vulkan; capabilities VulkanMemoryModel and
    /// VulkanMemoryModelDeviceScope; SPV_KHR_vulkan_memory_model, an extension in SPIR-V 1.3): for a kernel whose
    /// workgroups order their storage-buffer accesses with each other (device-scope atomics and barriers, non-private
    /// loads and stores). A module that does not declare it keeps the GLSL450 model and its words.
    /// </summary>
    public void UseVulkanMemoryModel()
    {
        VulkanMemoryModel = true;
        Capability(5345);                                                  // VulkanMemoryModel
        Capability(5346);                                                  // VulkanMemoryModelDeviceScope
        Extension("SPV_KHR_vulkan_memory_model");
    }

    // ------------------------------------------------------------------ types

    public uint TypeVoid() => Type("void", () => Emit(_globals, SpirvOp.TypeVoid, Id()));

    public uint TypeBool() => Type("bool", () => Emit(_globals, SpirvOp.TypeBool, Id()));

    /// <summary>A 32-bit integer type, signed or not.</summary>
    public uint TypeInt(bool signed) => Type(signed ? "int" : "uint", () => Emit(_globals, SpirvOp.TypeInt, Id(), 32, signed ? 1u : 0u));

    public uint TypeFloat() => Type("float", () => Emit(_globals, SpirvOp.TypeFloat, Id(), 32));

    /// <summary>The 16-bit float type (capability Float16, declared by the caller).</summary>
    public uint TypeHalf() => Type("half", () => Emit(_globals, SpirvOp.TypeFloat, Id(), 16));

    // The integer and float types of other widths than 32 (SpirV\KernelBuilder.Integer.cs): each made the first time a
    // kernel uses it, with its capability, and kept in its own field (no table).
    private uint _int8, _uint8, _int16, _uint16, _int64, _uint64, _double;

    /// <summary>An 8-bit integer type, signed or not (capability Int8: shaderInt8).</summary>
    public uint TypeInt8(bool signed) => signed ? Width(ref _int8, 8, 1, 39) : Width(ref _uint8, 8, 0, 39);

    /// <summary>A 16-bit integer type, signed or not (capability Int16: shaderInt16).</summary>
    public uint TypeInt16(bool signed) => signed ? Width(ref _int16, 16, 1, 22) : Width(ref _uint16, 16, 0, 22);

    /// <summary>A 64-bit integer type, signed or not (capability Int64: shaderInt64).</summary>
    public uint TypeInt64(bool signed) => signed ? Width(ref _int64, 64, 1, 11) : Width(ref _uint64, 64, 0, 11);

    /// <summary>The 64-bit float type (capability Float64: shaderFloat64).</summary>
    public uint TypeDouble()
    {
        if (_double == 0)
        {
            Capability(10);                                                // Float64
            _double = Emit(_globals, SpirvOp.TypeFloat, Id(), 64);
        }

        return _double;
    }

    // The bfloat16 type (SPV_KHR_bfloat16: a 16-bit float of float32's exponent), made the first time a kernel uses it.
    private uint _bfloat16;

    /// <summary>The bfloat16 type (OpTypeFloat 16 with the BFloat16KHR encoding; capability BFloat16TypeKHR, declared by the caller).</summary>
    public uint TypeBFloat16()
    {
        if (_bfloat16 == 0)
        {
            _bfloat16 = Emit(_globals, SpirvOp.TypeFloat, Id(), 16, 0);   // FP encoding 0: BFloat16KHR
        }

        return _bfloat16;
    }

    // An integer type of `bits` (OpTypeInt bits signedness) in `field`, made with `capability` the first time.
    private uint Width(ref uint field, uint bits, uint signedness, uint capability)
    {
        if (field == 0)
        {
            Capability(capability);
            field = Emit(_globals, SpirvOp.TypeInt, Id(), bits, signedness);
        }

        return field;
    }

    /// <summary>
    /// A cooperative matrix type (SPV_KHR_cooperative_matrix) of <paramref name="component"/>, <paramref name="scope"/> (3
    /// Subgroup; 2 Workgroup, SPV_NV_cooperative_matrix2's), <paramref name="rows"/> × <paramref name="columns"/>, for use
    /// <paramref name="use"/> (0 the left operand A, 1 the right operand B, 2 the accumulator).
    /// </summary>
    public uint TypeCooperativeMatrix(uint component, uint rows, uint columns, uint use, uint scope = 3)
    {
        uint s = ConstantUInt(scope), r = ConstantUInt(rows), c = ConstantUInt(columns), u = ConstantUInt(use);
        return Type(scope == 3 ? $"coop:{component}:{rows}:{columns}:{use}" : $"coop:{component}:{rows}:{columns}:{use}:{scope}",
            () => Emit(_globals, SpirvOp.TypeCooperativeMatrixKHR, Id(), component, s, r, c, u));
    }

    public uint TypeVector(uint component, uint count) =>
        Type($"vec{count}:{component}", () => Emit(_globals, SpirvOp.TypeVector, Id(), component, count));

    /// <summary>A fixed-length array (workgroup memory: no explicit layout).</summary>
    public uint TypeArray(uint element, uint length)
    {
        uint lengthId = Constant(TypeInt(false), length);
        return Type($"array:{element}:{length}", () => Emit(_globals, SpirvOp.TypeArray, Id(), element, lengthId));
    }

    /// <summary>A runtime array with a 4-byte stride (the storage buffers' 32-bit words).</summary>
    public uint TypeRuntimeArray(uint element) => Type($"rtarray:{element}", () =>
    {
        uint id = Emit(_globals, SpirvOp.TypeRuntimeArray, Id(), element);
        Decorate(id, Decoration.ArrayStride, 4);
        return id;
    });

    /// <summary>A new runtime array of <paramref name="element"/> with its own stride (never shared: the 16-byte views' arrays).</summary>
    public uint TypeRuntimeArrayStrided(uint element, uint stride)
    {
        uint id = Emit(_globals, SpirvOp.TypeRuntimeArray, Id(), element);
        Decorate(id, Decoration.ArrayStride, stride);
        return id;
    }

    /// <summary>A new struct type (never shared: structs carry their own layout decorations).</summary>
    public uint TypeStruct(params uint[] members) => TypeStructAs(Id(), members);

    /// <summary>A new struct type with an id reserved earlier (code may refer to it before it is defined).</summary>
    public uint TypeStructAs(uint id, uint[] members) => Emit(_globals, SpirvOp.TypeStruct, [id, .. members]);

    public uint TypePointer(StorageClass storage, uint type) =>
        Type($"ptr:{(uint)storage}:{type}", () => Emit(_globals, SpirvOp.TypePointer, Id(), (uint)storage, type));

    public uint TypeFunction(uint result) => Type($"fn:{result}", () => Emit(_globals, SpirvOp.TypeFunction, Id(), result));

    /// <summary>The type of a function of <paramref name="parameters"/> returning <paramref name="result"/>.</summary>
    public uint TypeFunction(uint result, uint[] parameters) => parameters.Length == 0 ? TypeFunction(result)
        : Type($"fn:{result}:{string.Join(",", parameters)}", () => Emit(_globals, SpirvOp.TypeFunction, [Id(), result, .. parameters]));

    /// <summary>Whether a helper function is being written (<see cref="BeginFunction"/>): the entry point's prologue values are not in it.</summary>
    public bool InHelper => _helper is not null;

    /// <summary>
    /// Starts a helper function (a cooperative matrix's per-element operation or reduction's combine) returning
    /// <paramref name="result"/> with <paramref name="parameterTypes"/>: the code written until <see cref="EndFunction"/> is
    /// its own (its variables in its first block), the entry point's resumed after it. Not nested.
    /// </summary>
    public uint BeginFunction(uint result, uint[] parameterTypes, out uint[] parameters)
    {
        if (_helper is not null)
        {
            throw new InvalidOperationException("SPIR-V: a helper function inside another.");
        }

        uint function = Id();
        var header = new List<uint>();
        Emit(header, SpirvOp.Function, result, function, 0, TypeFunction(result, parameterTypes));
        parameters = new uint[parameterTypes.Length];
        for (int i = 0; i < parameters.Length; i++)
        {
            parameters[i] = Id();
            Emit(header, SpirvOp.FunctionParameter, parameterTypes[i], parameters[i]);
        }

        Emit(header, SpirvOp.Label, Id());
        _helper = (_variables, _body, _terminated, header);
        (_variables, _body, _terminated) = ([], [], false);
        return function;
    }

    /// <summary>Ends the helper function begun last, returning <paramref name="value"/>, and resumes the entry point's code.</summary>
    public void EndFunction(uint value)
    {
        if (_helper is not { } outer)
        {
            throw new InvalidOperationException("SPIR-V: no helper function to end.");
        }

        Terminate(SpirvOp.ReturnValue, value);
        _functions.AddRange(outer.Header);
        _functions.AddRange(_variables);
        _functions.AddRange(_body);
        Emit(_functions, SpirvOp.FunctionEnd);
        (_variables, _body, _terminated) = (outer.Variables, outer.Body, outer.Terminated);
        _helper = null;
    }

    private uint Type(string key, Func<uint> create)
    {
        if (!_types.TryGetValue(key, out uint id))
        {
            id = create();
            _types[key] = id;
        }

        return id;
    }

    // ------------------------------------------------------------------ constants

    /// <summary>A 32-bit constant of <paramref name="type"/> with these bits.</summary>
    public uint Constant(uint type, uint bits)
    {
        if (!_constants.TryGetValue((type, bits), out uint id))
        {
            id = Emit(_globals, SpirvOp.Constant, type, Id(), bits);
            _constants[(type, bits)] = id;
        }

        return id;
    }

    public uint ConstantInt(int value) => Constant(TypeInt(true), unchecked((uint)value));

    public uint ConstantUInt(uint value) => Constant(TypeInt(false), value);

    public uint ConstantFloat(float value) => Constant(TypeFloat(), BitConverter.SingleToUInt32Bits(value));

    /// <summary>
    /// A constant of a type of 8 or 16 bits (<paramref name="bits"/> sign-extended to the word for a signed type, zeros above
    /// for an unsigned one, as the specification requires) or of 64 bits (two words, low first). Each call declares its own
    /// (repeated constants are valid SPIR-V): nothing is looked up.
    /// </summary>
    public uint ConstantWide(uint type, ulong bits, int width)
    {
        uint id = Id();
        if (width == 64)
        {
            Emit(_globals, SpirvOp.Constant, type, id, (uint)bits, (uint)(bits >> 32));
        }
        else
        {
            Emit(_globals, SpirvOp.Constant, type, id, (uint)bits);
        }

        return id;
    }

    /// <summary>A composite constant with every component <paramref name="constituent"/> (a cooperative matrix takes one).</summary>
    public uint ConstantComposite(uint type, uint constituent) =>
        Type($"composite:{type}:{constituent}", () => Emit(_globals, SpirvOp.ConstantComposite, type, Id(), constituent));

    public uint ConstantBool(bool value) => Type(value ? "true" : "false",
        () => Emit(_globals, value ? SpirvOp.ConstantTrue : SpirvOp.ConstantFalse, TypeBool(), Id()));

    // ------------------------------------------------------------------ globals, decorations, names

    /// <summary>A module-scope variable; Input variables are added to the entry point's interface.</summary>
    public uint GlobalVariable(uint pointerType, StorageClass storage) => GlobalVariableAs(Id(), pointerType, storage);

    /// <summary>
    /// A module-scope Private variable holding <paramref name="words"/> (an array of 32-bit unsigned constants, its
    /// initializer): a kernel's own table, read at indices computed at run time (copied to workgroup memory where it is
    /// read often). Each call declares its own.
    /// </summary>
    public uint ConstantWords(uint[] words)
    {
        uint array = TypeArray(TypeInt(false), (uint)words.Length);
        var operands = new uint[words.Length + 2];
        operands[0] = array;
        operands[1] = Id();
        for (int i = 0; i < words.Length; i++)
        {
            operands[i + 2] = ConstantUInt(words[i]);
        }

        Emit(_globals, SpirvOp.ConstantComposite, operands);
        uint variable = Id();
        Emit(_globals, SpirvOp.Variable, TypePointer(StorageClass.Private, array), variable, (uint)StorageClass.Private, operands[1]);
        return variable;
    }

    /// <summary>A module-scope variable with an id reserved earlier.</summary>
    public uint GlobalVariableAs(uint id, uint pointerType, StorageClass storage)
    {
        Emit(_globals, SpirvOp.Variable, pointerType, id, (uint)storage);
        if (storage == StorageClass.Input)
        {
            _interface.Add(id);
        }

        return id;
    }

    public void Decorate(uint target, Decoration decoration, params uint[] operands) =>
        Emit(_annotations, SpirvOp.Decorate, [target, (uint)decoration, .. operands]);

    public void MemberDecorate(uint structType, uint member, Decoration decoration, params uint[] operands) =>
        Emit(_annotations, SpirvOp.MemberDecorate, [structType, member, (uint)decoration, .. operands]);

    /// <summary>A debug name (shown by spirv-dis and driver tools).</summary>
    public void Name(uint target, string name) => Emit(_debug, SpirvOp.Name, [target, .. Text(name)]);

    public void MemberName(uint structType, uint member, string name) => Emit(_debug, SpirvOp.MemberName, [structType, member, .. Text(name)]);

    // ------------------------------------------------------------------ function code

    /// <summary>A Function-storage variable, declared in the first block as SPIR-V requires.</summary>
    public uint LocalVariable(uint pointerType) => Emit(_variables, SpirvOp.Variable, pointerType, Id(), (uint)StorageClass.Function);

    /// <summary>
    /// An instruction with a result placed at the start of the first block (after the variables), so its value dominates
    /// all the code: loads of built-in variables and push constants, which may first be asked for inside a branch.
    /// </summary>
    public uint PrologueValue(SpirvOp op, uint type, params uint[] operands)
    {
        uint id = Id();
        Emit(_prologue, op, [type, id, .. operands]);
        return id;
    }

    /// <summary>Appends an instruction to the current block.</summary>
    public void Code(SpirvOp op, params uint[] operands)
    {
        if (_terminated)
        {
            throw new InvalidOperationException($"SPIR-V: {op} after the block ended.");
        }

        Emit(_body, op, operands);
    }

    /// <summary>Appends an instruction with a result (type, new id, operands) and returns the id.</summary>
    public uint Value(SpirvOp op, uint type, params uint[] operands)
    {
        uint id = Id();
        Code(op, [type, id, .. operands]);
        return id;
    }

    /// <summary>A GLSL.std.450 instruction on its operands.</summary>
    public uint Ext(Glsl instruction, uint type, params uint[] operands) => Value(SpirvOp.ExtInst, type, [GlslSet, (uint)instruction, .. operands]);

    /// <summary>Ends the current block with a branch, a conditional branch or a return.</summary>
    public void Terminate(SpirvOp op, params uint[] operands)
    {
        Code(op, operands);
        _terminated = true;
    }

    /// <summary>Starts a new block (the previous one must have ended).</summary>
    public void Label(uint label)
    {
        if (!_terminated)
        {
            throw new InvalidOperationException("SPIR-V: a block starts before the previous one ended.");
        }

        _terminated = false;
        Emit(_body, SpirvOp.Label, label);
    }

    // ------------------------------------------------------------------ the module

    /// <summary>
    /// The finished module's words: header, then each section in the order of the specification's logical layout. With
    /// <paramref name="infNanPreserved"/>, 32-bit floats' signed zeros, infinities and NaNs kept (SPV_KHR_float_controls:
    /// the SignedZeroInfNanPreserve capability after the module's capabilities, the extension after its extensions and
    /// the execution mode, width 32, after LocalSize), for a device that reports it: its driver may then not assume floats
    /// are finite, so tests against ±∞ and NaN stay as written. Called once with and once without: the same module.
    /// </summary>
    public uint[] Finish(uint localX, uint localY, uint localZ, bool infNanPreserved = false)
    {
        if (!_terminated)
        {
            Terminate(SpirvOp.Return);
        }

        uint voidType = TypeVoid();
        uint functionType = TypeFunction(voidType);
        var words = new List<uint>(_globals.Count + _body.Count + 128) { Magic, Version, 0, 0, 0 };
        Emit(words, SpirvOp.Capability, 1);                              // Shader
        for (uint capability = 0; capability < CapabilityCodes; capability++)
        {
            if (Declares(capability))
            {
                Emit(words, SpirvOp.Capability, capability);
            }
        }

        if (infNanPreserved)
        {
            Emit(words, SpirvOp.Capability, PreserveCapability);
        }

        var extensions = new List<string>(_extensions);
        extensions.Sort(StringComparer.Ordinal);
        for (int i = 0; i < extensions.Count; i++)
        {
            if (i == 0 || extensions[i] != extensions[i - 1])
            {
                Emit(words, SpirvOp.Extension, Text(extensions[i]));
            }
        }

        if (infNanPreserved)
        {
            Emit(words, SpirvOp.Extension, Text("SPV_KHR_float_controls"));   // (a second time where the module declares it)
        }

        Emit(words, SpirvOp.ExtInstImport, [GlslSet, .. Text("GLSL.std.450")]);
        Emit(words, SpirvOp.MemoryModel, 0, VulkanMemoryModel ? 3u : 1);  // Logical, Vulkan or GLSL450
        Emit(words, SpirvOp.EntryPoint, [5, Function, .. Text("main"), .. _interface]);   // GLCompute
        Emit(words, SpirvOp.ExecutionMode, Function, 17, localX, localY, localZ);         // LocalSize
        if (infNanPreserved)
        {
            Emit(words, SpirvOp.ExecutionMode, Function, PreserveMode, 32);
        }
        words.AddRange(_modes);
        words.AddRange(_debug);
        words.AddRange(_annotations);
        words.AddRange(_globals);
        Emit(words, SpirvOp.Function, voidType, Function, 0, functionType);
        Emit(words, SpirvOp.Label, EntryLabel);
        words.AddRange(_variables);
        words.AddRange(_prologue);
        words.AddRange(_body);
        Emit(words, SpirvOp.FunctionEnd);
        words.AddRange(_functions);
        words[3] = _next;                                                // the id bound
        return [.. words];
    }

    private static uint Emit(List<uint> section, SpirvOp op, params uint[] operands)
    {
        section.Add((uint)(operands.Length + 1) << 16 | (uint)op);
        section.AddRange(operands);
        return operands.Length switch
        {
            0 => 0,
            _ when op is SpirvOp.Constant or SpirvOp.ConstantComposite or SpirvOp.ConstantTrue or SpirvOp.ConstantFalse or SpirvOp.Variable => operands[1],
            _ => operands[0],
        };
    }

    // SignedZeroInfNanPreserve: the execution mode and its capability.
    private const uint PreserveMode = 4461, PreserveCapability = 4466;

    /// <summary>
    /// A plug-in's own module (SPIR-V the library did not generate) with 32-bit floats' signed zeros, infinities and NaNs
    /// kept, as <see cref="Finish"/> makes the library's: the capability goes after the module's capabilities, the extension
    /// after its extensions, the execution mode after the entry point's first; a module that already declares the mode is
    /// returned as it is.
    /// </summary>
    public static uint[] WithInfNanPreserved(uint[] words)
    {
        const uint Preserve = PreserveMode;
        int capabilitiesEnd = -1, extensionsEnd = -1, modeEnd = -1;
        uint entry = 0;
        for (int i = 5; i < words.Length;)
        {
            int length = (int)(words[i] >> 16);
            var op = (SpirvOp)(words[i] & 0xFFFF);
            if (length == 0 || i + length > words.Length)
            {
                throw new ArgumentException("SPIR-V: an instruction runs past the module's end.", nameof(words));
            }

            if (op == SpirvOp.Capability)
            {
                capabilitiesEnd = i + length;
            }
            else if (op == SpirvOp.Extension)
            {
                extensionsEnd = i + length;
            }
            else if (op == SpirvOp.EntryPoint)
            {
                entry = words[i + 2];
            }
            else if (op == SpirvOp.ExecutionMode && words[i + 1] == entry)
            {
                if (words[i + 2] == Preserve)
                {
                    return words;
                }

                modeEnd = modeEnd < 0 ? i + length : modeEnd;
            }
            else if (op == SpirvOp.Function)
            {
                break;
            }

            i += length;
        }

        if (capabilitiesEnd < 0 || modeEnd < 0)
        {
            throw new ArgumentException("SPIR-V: no capability or no execution mode of the entry point.", nameof(words));
        }

        var result = new List<uint>(words.Length + 16);
        var extension = new List<uint>();
        Emit(extension, SpirvOp.Extension, Text("SPV_KHR_float_controls"));
        int extensionAt = Math.Max(extensionsEnd, capabilitiesEnd);
        for (int i = 0; i < words.Length; i++)
        {
            if (i == capabilitiesEnd)
            {
                Emit(result, SpirvOp.Capability, PreserveCapability);
            }

            if (i == extensionAt)
            {
                result.AddRange(extension);
            }

            if (i == modeEnd)
            {
                Emit(result, SpirvOp.ExecutionMode, entry, Preserve, 32);
            }

            result.Add(words[i]);
        }

        return [.. result];
    }

    // A literal string: UTF-8, nul-terminated, padded with zeros to whole words.
    private static uint[] Text(string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        var words = new uint[bytes.Length / 4 + 1];
        for (int i = 0; i < bytes.Length; i++)
        {
            words[i / 4] |= (uint)bytes[i] << (8 * (i % 4));
        }

        return words;
    }
}
