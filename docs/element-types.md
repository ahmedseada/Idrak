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

That is enough to load, look up and multiply weights kept in it, and to train adapters over them. Blocks may be of any size, a prime number of values or
bytes included; a row that does not fill its last block is filled up with zeros.

`BlockProgram` has integer and float arithmetic, shifts, comparisons, `Select`, 16-bit floats and lookup tables
(`BlockTable`). It has no loops over the data and no branches, which is what lets every device run it side by side.

## Writing

Reading a type says nothing about how best to write it, so writing is the type's own to say, and each part is optional:

| Part | Runs on | For |
| --- | --- | --- |
| `Encoder` | every device | a type a formula writes: `BlockProgram.CreateEncoder` |
| `Writer` | the CPU | a type whose best bytes take a search |
| `FromFloat32` | the CPU | a conversion you already have |

A type with none of them is read only, unless a general method is registered (`BlockWriters`, under the name `generic`).
Which way writes a type, first to last: the method a user chose by name (`IDRAK_BLOCK_WRITERS`), the type's own, the general one.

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
and writes any with an `Encoder`. `Backend.SupportsStoredType` answers for one type. What a device cannot do itself is never
silent: a use that needs the missing part is refused by name, and a call that goes through the CPU is counted and named
(`Diagnostics.HostFallback`).

The bytes a device writes are the CPU's, bit for bit. Sums may be added in another order for speed, so a product matches to rounding.
