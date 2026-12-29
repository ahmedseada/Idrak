// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction;

/// <summary>
/// What each use of an element type needs of it, in one place: every option that names a type (a key/value cache, weights,
/// experts, embeddings, activations) resolves the name here, so any registered type is taken by all of them and one that
/// lacks what a use needs is refused with its name and the missing part.
/// </summary>
public static class TypeUses
{
    /// <summary>
    /// The type real values are stored in when <paramref name="type"/> is named for <paramref name="use"/> ("a key/value
    /// cache"): <paramref name="type"/> itself, or a plain integer type's scaled form (<see cref="ScaledTypes"/>).
    /// </summary>
    /// <param name="type">The type named.</param>
    /// <param name="use">What it is for, as a refusal names it.</param>
    /// <param name="written">Whether the use stores values itself (false: it only reads values already stored).</param>
    /// <exception cref="NotSupportedException">The type cannot hold the values: the message names it and the part it lacks.</exception>
    public static ElementType For(ElementType type, string use, bool written = true)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentException.ThrowIfNullOrWhiteSpace(use);
        if (ReferenceEquals(type, ElementType.Bool))
        {
            throw new NotSupportedException($"The element type {type.Name} cannot store {use}: it holds truth values only.");
        }

        if (ScaledTypes.NeedsScale(type))
        {
            type = ScaledTypes.Refusal(type) is { } why ? throw new NotSupportedException($"The element type {type.Name} cannot store {use}: {why}") : ScaledTypes.Registered(type);
        }

        if (type.ToFloat32 is null)
        {
            throw new NotSupportedException($"The element type {type.Name} cannot store {use}: it has no {nameof(ElementType.Decoder)} (nor {nameof(ElementType.ToFloat32)}), so its values cannot be read.");
        }

        return !written || type.FromFloat32 is not null ? type
            : throw new NotSupportedException($"The element type {type.Name} cannot store {use}: it has no {nameof(ElementType.Encoder)} or {nameof(ElementType.Writer)} (nor {nameof(ElementType.FromFloat32)}), "
                + $"and no general method writes it ({nameof(BlockWriters)}, '{BlockWriters.Generic}'), so values cannot be written in it.");
    }

    /// <summary>
    /// Refuses <paramref name="type"/> for <paramref name="use"/> on <paramref name="device"/> when the device makes its
    /// kernels from the type's <see cref="ElementType.Decoder"/> and it has none (and no kernel is registered for the type): the
    /// message names the type and the device. A device that makes no such kernels runs the use's
    /// <paramref name="operations"/> on the host, counted, so nothing is refused there. Nor is a type only the CPU can write
    /// (it has no <see cref="ElementType.Encoder"/>, or a method chosen by name comes before it): the device reads it and the
    /// host writes it, counted and named (<see cref="Diagnostics.HostFallback"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">The type cannot hold the values, or has no program the device reads it with.</exception>
    public static void Check(ElementType type, Device device, string use, bool written, params ReadOnlySpan<Operation> operations)
    {
        ArgumentNullException.ThrowIfNull(device);
        type = For(type, use, written);
        if (!device.Backend.Capabilities.StoresDecodedFormats || device.Backend.Capabilities.StoresAnyFormat || Registered(type, device.Backend, operations))
        {
            return;
        }

        if (type.Decoder is null)
        {
            throw new NotSupportedException($"The element type {type.Name} cannot store {use} on {device}: it has no {nameof(ElementType.Decoder)}, the program {device} makes its kernels from "
                + $"({nameof(ElementType.ToFloat32)} runs on the CPU only).");
        }

        if (!device.Backend.SupportsStoredType(type))
        {
            throw new NotSupportedException($"The element type {type.Name} cannot store {use} on {device}: the kernels {device} would make from its {nameof(ElementType.Decoder)} do not fit it "
                + $"({nameof(Backend)}.{nameof(Backend.SupportsStoredType)}).");
        }
    }

    /// <summary>
    /// Whether <paramref name="backend"/> runs <paramref name="operations"/> over values stored as <paramref name="type"/>
    /// on the device itself: it reads any type, makes its kernels from the type's programs, or has kernels registered for
    /// the type for every one of them. False where a call goes through the host.
    /// </summary>
    /// <param name="type">The stored type.</param>
    /// <param name="backend">The device's backend.</param>
    /// <param name="written">Whether the operations also store values (with the type's <see cref="ElementType.Encoder"/>: one only the CPU writes goes through the host).</param>
    /// <param name="operations">The operations the use calls.</param>
    public static bool Runs(ElementType type, Backend backend, bool written, params ReadOnlySpan<Operation> operations)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentNullException.ThrowIfNull(backend);
        var capabilities = backend.Capabilities;
        return type.ToFloat32 is not null && (!written || type.FromFloat32 is not null)
            && (capabilities.StoresAnyFormat || capabilities.StoresDecodedFormats && type.Decoder is not null && (!written || type.Encoder is not null) && backend.SupportsStoredType(type)
                || Registered(type, backend, operations));
    }

    private static bool Registered(ElementType type, Backend backend, ReadOnlySpan<Operation> operations)
    {
        foreach (var operation in operations)
        {
            if (!Kernels.RegisteredFor(operation, backend, type))
            {
                return false;
            }
        }

        return operations.Length > 0;
    }
}
