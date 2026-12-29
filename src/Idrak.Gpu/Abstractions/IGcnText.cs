// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Abstractions;

/// <summary>What a kernel's text gives the emitter: fresh virtual registers and lines.</summary>
internal interface IGcnText
{
    /// <summary>A fresh vector register.</summary>
    string V();

    /// <summary>A fresh scalar register.</summary>
    string S();

    /// <summary>A fresh pair of scalar registers.</summary>
    string SPair();

    /// <summary>The first of <paramref name="count"/> fresh adjacent vector registers.</summary>
    int Range(int count);

    /// <summary>An instruction line.</summary>
    void L(FormattableString line);

    /// <summary>A fresh label's name, unique in the kernel.</summary>
    string NewLabel();

    /// <summary>A label's line. A new basic block starts there: the registers earlier loads took may be loads' again (rule 80 holds within one).</summary>
    void Label(string label);
}
