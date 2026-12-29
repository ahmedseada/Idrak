# Element types

How a tensor's values are stored is data, not code: an `ElementType` in a registry. The library's own types (float32,
bfloat16, fp8, int4, every GGUF block format, ...) and one an app makes up go the same way, on every device.

## Defining one

A type says how many values a block holds, in how many bits, and how to read and write a block. It says so once; the CPU's
vector code, CUDA's PTX, Vulkan's SPIR-V and HIP's GCN are all made from it at run time.

```csharp
// 8 values in 6 bytes: a 16-bit float scale, then a signed 4-bit code for each value.
var nib8 = new ElementType
{
    Name = "nib8", Summary = "8 signed 4-bit codes and their scale", BlockSize = 8, BlockBits = 48, IsFloat = true, IsSigned = true,
    Decoder = BlockProgram.Create(8, 6, (b, i) =>
        ((b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15).SignExtend(4).ToFloat() * b.Half(0)),
};
ElementTypes.Register(nib8);
```

That is enough to use it everywhere: to save, convert and merge models in it, to load, look up and multiply weights kept in it,
to train adapters over them, and to keep caches in it. Blocks may be of any size, a prime number of values or
bytes included; a row that does not fill its last block is filled up with zeros.

`BlockProgram` has integer and float arithmetic, shifts, comparisons, `Select`, 16-bit floats and lookup tables
(`BlockTable`). It has no loops over the data and no branches, which is what lets every device run it side by side.

## Writing

The library's general writer writes a type from its `Decoder` alone. It finds out once how the blocks are made (scales, offsets,
codes, tables and their bits), then searches each block for the numbers that come back nearest. It is what writes the GGUF
formats too. A type that knows better says so, and each part is optional:

| Part | Runs on | For |
| --- | --- | --- |
| `Encoder` | every device | a type a formula writes: `BlockProgram.CreateEncoder` |
| `Writer` | the CPU | a type with a search of its own (`IBlockWriter`) |
| `FromFloat32` | the CPU | a conversion you already have |
| `QuickWriting` | | the type's own formula for what is written at every step, the search for what is stored to stay |

Which way writes a type, first to last: the method a user chose by name (`IDRAK_BLOCK_WRITERS`), the type's own, the general one.
An app replaces the general one by registering its own under the name `generic` (`BlockWriters`), or changes only how codes are
chosen (`IBlockCodes`).

How hard to search is a setting: `IDRAK_BLOCK_EFFORT` for what is stored to stay (1 unless set), `IDRAK_BLOCK_STEP_EFFORT` for what
is written at every step, such as caches (0). Devices write with a program of at most `IDRAK_BLOCK_PROGRAM_SIZE` instructions; for a
longer one the CPU writes. A type whose blocks the general writer cannot work out (`BlockWriters.Refusal` says why) is read only until it
gives one of the parts above.

### A type for each part of a model

`idrak convert <model> <folder> --type "<rules>"` (`CheckpointConversion.Convert` in code) writes a checkpoint again with a type for
each part, read and written tensor by tensor, so a model of any size converts in a small amount of memory. It works on the
checkpoint's own files, so the model's family need not be registered. A rule names a role (`embed`, `attention`, `mlp`, `experts`,
`head`) or a tensor's name with `*` and `?`, and the last rule that matches decides:

```
idrak convert model model-small --type "*=q4_k; *embed_tokens*=q8_0; experts=my_2bit" -P my-types.dll
```

What no rule names, and what a type cannot hold (a vector, rows that are not whole blocks), is copied byte for byte. A converted
model loads in the types its file stores: without `-w` nothing is written again in a larger format, and placements count each part in
its own type.

## Changing a library type

Register a copy with the part changed. Everything that names the type uses yours from then on, on every device;
`ElementTypes.Unregister` gives the library's back.

```csharp
ElementTypes.Register(new ElementType(ElementTypes.Get("q4_0")) { Writer = mine });
```

## Where a type can be used

By name, wherever something is stored:

| What | Option | Setting |
| --- | --- | --- |
| Weights, per part of a model | `PretrainedOptions.WeightTypes`, such as `experts=int4_x32;embed=fp8;layers.0.*=float32` | `IDRAK_WEIGHT_TYPES` |
| Key/value caches | `--kv` | `IDRAK_KV_CACHE_TYPE` |
| Activations kept for the backward pass | `FineTuningOptions.ActivationType` | `IDRAK_ACTIVATION_TYPE` |
| Optimizer state | `StoredAdam`, `StoredSgd` | |
| Saved models, merged adapters | `--type` | |
| Tensors of safetensors and GGUF files | the type's own name, `SafeTensorTypes`, `GgufTypes` | |

An integer type has no scale, so it holds real numbers through its scaled form: `int4_x32` is a scale and 32 int4 codes.

## Devices

A device that makes its kernels from programs (`BackendCapabilities.StoresDecodedFormats`) reads any type with a `Decoder`
and writes any that has a program for it: its own `Encoder`, or the one the general writer makes.
`Backend.SupportsStoredType` answers for one type. What a device cannot do itself is never silent: a use that needs the
missing part is refused by name, and a call that goes through the CPU is counted and named (`Diagnostics.HostFallback`).

A Vulkan driver can take long to build the kernel that writes a type of large blocks (up to a minute seen). The run waits
`IDRAK_VULKAN_BUILD_WAIT_MS` for it (2000 unless set, -1 for as long as it takes), then the CPU writes until it is there. The
built kernel is kept on disk for the next start.

The bytes a device writes are the CPU's, bit for bit, unless the type's `Encoder` divides: devices round a quotient's last bit
differently, which can move a code by one. Sums may be added in another order for speed, so a product matches to rounding.
