// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// One storage's values in system memory while a loaded model lends its place on the device to another
/// (<see cref="ModelShare"/>). Giving back copies the words down (the bytes as they are, so a packed weight returns bit for
/// bit) and evicts the storage (<see cref="Backend.Evict"/>): the storage and its tensors stay the same objects, only
/// the device memory goes. Weights nothing wrote since are not copied again (<see cref="Storage.Version"/>): their copy may
/// stay in system memory while they are on the device. Works on every device through the contract each one has.
/// </summary>
internal sealed class HostCopy
{
    private Storage? _memory;                                             // the CPU device's block with the values, or null
    private bool _valid;                                                  // it holds the storage's values as they are
    private int _version;                                                 // the storage's version it was copied at
    private long _pass;                                                   // the model's gradient passes it was copied at

    /// <summary>Whether the values are here (on the device too, or only here while the storage is evicted).</summary>
    public bool Holds => _valid && _memory is not null;

    /// <summary>Used outside its model's runs (<see cref="TakeBackAlone"/>): it stays on the device from then on.</summary>
    public bool Stays { get; private set; }

    /// <summary>Bytes of system memory held.</summary>
    public long HostBytes => _memory?.ByteLength ?? 0;

    /// <summary>
    /// Gives the storage's device memory back, its values kept here; the bytes given back, 0 when it cannot go now (it is
    /// away already, released, kept on the device, or system memory has no room for it).
    /// </summary>
    /// <param name="storage">A storage nothing uses now (its model runs no step).</param>
    /// <param name="frozen">Whether only an in-place write changes its values (<see cref="Storage.Version"/> counts those); trained weights and caches are copied each time.</param>
    /// <param name="pass">The model's passes that recorded gradients so far: a later one may have trained it.</param>
    /// <param name="owner">The model it belongs to.</param>
    /// <param name="copied">The bytes copied down (0 when the copy here was still right).</param>
    public static long Give(Storage storage, bool frozen, long pass, ModelShare owner, out long copied)
    {
        copied = 0;
        if (!storage.TryAddRef())
        {
            return 0;
        }

        try
        {
            return GiveHeld(storage, frozen, pass, owner, out copied);
        }
        finally
        {
            storage.Release();                                            // its owner may have let go meanwhile: freed here then
        }
    }

    private static long GiveHeld(Storage storage, bool frozen, long pass, ModelShare owner, out long copied)
    {
        copied = 0;
        var copy = storage.Copy;
        if (copy is null)
        {
            copy = new HostCopy();
            storage.Copy = copy;
            storage.Released += copy.Drop;                                // the model's end frees the system memory too
        }

        lock (copy)
        {
            if (storage.Evicted || copy.Stays)
            {
                return 0;
            }

            if (!(copy.Holds && frozen && copy._version == storage.Version && copy._pass == pass))
            {
                try
                {
                    copy._memory ??= Device.Cpu.Backend.Allocate(storage.Length, zeroed: false);
                }
                catch (ResourceLimitExceededException)
                {
                    return 0;                                             // the CPU's own limit: this one stays where it is
                }

                copy._valid = false;
                storage.Backend.Download(storage, ((IHostStorage)copy._memory).HostMemory[..storage.Length]);
                (copy._valid, copy._version, copy._pass, copied) = (true, storage.Version, pass, storage.ByteLength);
            }

            using (storage.Backend.AllocationsOf(owner))                   // back to where the model's blocks lie together, not to the pool
            {
                storage.Backend.Evict(storage, copy.Fill);
            }

            return storage.ByteLength;
        }
    }

    // What Backend.Restore refills the storage with.
    private void Fill(Storage storage) => storage.Backend.Upload(((IHostStorage)_memory!).HostMemory[..storage.Length], storage);

    /// <summary>
    /// Gives an away storage memory on its device again and its values; the bytes taken back, 0 when it is not away. With
    /// <paramref name="keep"/> the values stay here too, for the next time. <paramref name="owner"/>: the model it belongs to, or
    /// null when it returns alone.
    /// </summary>
    /// <exception cref="ResourceLimitExceededException">The device has no room for it: it stays away, its values here.</exception>
    public static long TakeBack(Storage storage, bool keep, ModelShare? owner)
    {
        if (storage.Copy is not { } copy || !storage.TryAddRef())
        {
            return 0;
        }

        try
        {
            lock (copy)
            {
                if (!storage.Evicted || !copy.Holds)
                {
                    return 0;
                }

                using (storage.Backend.AllocationsOf(owner))               // never a block a recorded graph writes at its replays
                {
                    if (!storage.Backend.Restore(storage))
                    {
                        return 0;
                    }
                }

                if (!keep)
                {
                    copy.Free();
                }

                return storage.ByteLength;
            }
        }
        finally
        {
            storage.Release();
        }
    }

    /// <summary>
    /// Writes the values of <paramref name="from"/>, away in system memory, into <paramref name="to"/> on any device without
    /// bringing them back to their own first (a layer that leaves a full device); false when they are not away.
    /// </summary>
    public static bool TryCopy(Tensor from, Tensor to)
    {
        var storage = from.Held;
        if (storage.Copy is not { } copy || from.IsView)
        {
            return false;
        }

        lock (copy)
        {
            var target = to.Storage;
            if (!storage.Away || target.Length != storage.Length)
            {
                return false;
            }

            target.Backend.Upload(((IHostStorage)copy._memory!).HostMemory[..storage.Length], target);
            return true;
        }
    }

    /// <summary>
    /// A kernel or a copy reads the address of an away storage outside its model's runs: it returns, alone, and stays on the
    /// device from then on, since nothing tells when that use ends.
    /// </summary>
    public bool TakeBackAlone(Storage storage)
    {
        lock (this)
        {
            Stays = true;
            return !storage.Evicted || TakeBack(storage, keep: false, owner: null) > 0;
        }
    }

    /// <summary>The storage's values were replaced on the device: what is here is no longer them.</summary>
    public void Outdate() => _version = unchecked(_version - 1);

    // The storage was released for good.
    private void Drop()
    {
        lock (this)
        {
            Free();
        }
    }

    private void Free()
    {
        var memory = _memory;
        (_memory, _valid) = (null, false);
        memory?.Release();
    }
}
