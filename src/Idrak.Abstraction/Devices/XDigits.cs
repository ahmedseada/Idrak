// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The layout in which the stored products that read an input x next take it rounded (its digits, as each product's own
/// rounding of x makes them), asked of those products by the step that runs them (<see cref="Backend.StoredXLayout"/>),
/// for the kernel that writes x to write the digits beside it (<see cref="Backend.AddRmsNormAffineDigits"/>,
/// <see cref="Backend.GatedActivationDigits"/>). A device's own: only its writers and products read it.
/// </summary>
public abstract class XDigitLayout
{
    internal XDigitLayout()
    {
    }
}

/// <summary>
/// x's digits written beside x by the kernel that wrote it, in the layout the products after it asked for: the step hands
/// them to those products (<see cref="Backend.StoredMatMulOnDigits"/>) and disposes of them after the last one; nothing
/// else on the device keeps or matches them.
/// </summary>
public abstract class XDigits : IDisposable
{
    private bool _released;

    internal XDigits()
    {
    }

    /// <summary>The layout they were written in.</summary>
    public abstract XDigitLayout Layout { get; }

    /// <summary>Gives the digits' room back (once; the products that read them were queued before).</summary>
    public void Dispose()
    {
        if (!_released)
        {
            _released = true;
            Release();
        }

        GC.SuppressFinalize(this);
    }

    /// <summary>Whether they are still held (not disposed of).</summary>
    public bool Held => !_released;

    // The device's room for the digits given back.
    internal abstract void Release();
}
