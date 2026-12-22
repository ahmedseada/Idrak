// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Gpu.Hip;

/// <summary>
/// Every backend's measured choices held fixed for runs in one process that a test compares bit for bit when the test is
/// about something other than the kernels' choice (a control file, a placement, a cache's growth, a resume). A tie the tuner
/// re-times in the real pass may be decided between the runs, so they would take different lanes: allowed in use, but
/// not what such a test asks. From construction the CPU's and HIP's ties keep their head to head's winners (re-timing
/// held: CpuRetimes.Hidden, HipBackend.RetimeHidden), so every choice is fixed once measured; a CUDA or Vulkan device,
/// whose re-timing cannot be held in a running process, runs a warm-up first and then takes its own choices back
/// (<see cref="WarmUp"/>: ExportChoices, then ImportChoices, each tie the lane it stands for, never re-timed again).
/// Autotuning stays on, so the tuned path is what runs. Disposing restores the switches and the device's own choices.
/// </summary>
internal sealed class HeldChoices : IDisposable
{
    private readonly Device _device;
    private readonly bool _cpu, _hip;
    private bool _imported;

    public HeldChoices(Device device)
    {
        _device = device;
        (_cpu, _hip) = (CpuRetimes.Hidden, HipBackend.RetimeHidden);
        CpuRetimes.Hidden = true;
        HipBackend.RetimeHidden = true;
    }

    /// <summary>Whether the device's re-timing cannot be held, so the compared runs need a warm-up run first.</summary>
    public bool NeedsWarmUp => _device.Type is not (DeviceType.Cpu or DeviceType.Hip);

    /// <summary>
    /// Before the compared runs: on a device whose re-timing cannot be held, <paramref name="run"/> once (the same work, so
    /// every choice the runs ask is measured), then the device's choices taken back as its own; nothing elsewhere.
    /// </summary>
    public void WarmUp(Action run)
    {
        ArgumentNullException.ThrowIfNull(run);
        if (!NeedsWarmUp)
        {
            return;
        }

        run();
        if (_device.Backend.ExportChoices() is { } choices && _device.Backend.ImportChoices(choices).Taken)
        {
            _imported = true;
        }
    }

    public void Dispose()
    {
        CpuRetimes.Hidden = _cpu;
        HipBackend.RetimeHidden = _hip;
        if (_imported)
        {
            _device.Backend.LeaveChoices();
        }
    }
}
