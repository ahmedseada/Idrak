// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

/// <summary>
/// A module's text as the backend loads it (CudaBackend.LoadLibraryModule): generated in the device's first form
/// (PtxKernels.PtxForm), with the PTX ISA and target its header declares, and generated again in another form where the
/// driver does not take that one. Nothing is read back from the text: its generator writes each form as it is.
/// </summary>
internal sealed class PtxText
{
    private readonly Func<PtxKernels.PtxHeader, string> _build;

    public PtxText(PtxKernels.PtxForm form, Func<PtxKernels.PtxHeader, string> build)
    {
        _build = build;
        Form = form;
        (Text, Version, Target) = PtxKernels.Generate(form, build);
    }

    /// <summary>The form <see cref="Text"/> is written in.</summary>
    public PtxKernels.PtxForm Form { get; }

    /// <summary>The text in <see cref="Form"/>.</summary>
    public string Text { get; }

    /// <summary>The PTX ISA the header declares as written ("6.0"; "?" where it writes none).</summary>
    public string Version { get; }

    /// <summary>The target the header declares as written ("sm_50", "sm_90a"; empty where it writes none).</summary>
    public string Target { get; }

    /// <summary>The declared PTX ISA as one number (6.0 → 60), or 0 where it declares none.</summary>
    public int VersionNumber => System.Version.TryParse(Version, out var v) ? v.Major * 10 + v.Minor : 0;

    /// <summary>The text in <paramref name="form"/>: <see cref="Text"/> where that is its form, else generated anew.</summary>
    public string In(PtxKernels.PtxForm form) => form == Form ? Text : PtxKernels.Generate(form, _build).Text;
}
