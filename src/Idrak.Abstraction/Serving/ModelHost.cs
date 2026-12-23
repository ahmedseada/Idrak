// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Serving;

/// <summary>A loaded model as reported by <see cref="ModelHost{TModel}.Loaded"/>.</summary>
/// <param name="Name">The name it was loaded under.</param>
/// <param name="LoadedAt">When it was loaded.</param>
/// <param name="ExpiresAt">When it will be unloaded if unused (null = never, or in use).</param>
/// <param name="ActiveUsers">Leases currently held.</param>
public sealed record LoadedModel(string Name, DateTimeOffset LoadedAt, DateTimeOffset? ExpiresAt, int ActiveUsers);

/// <summary>
/// Keeps models loaded between requests and unloads each one when its keep-alive time has passed without use,
/// freeing its device memory. Loading happens on first use (the lease reports how long it took).
/// </summary>
public sealed class ModelHost<TModel> : IDisposable where TModel : class, IDisposable
{
    private readonly Func<string, TModel> _load;
    private readonly TimeSpan? _defaultKeepAlive;
    private readonly TimeProvider _time;
    // The models loaded and the loads under way, by name (ordinal; a few, walked).
    private readonly List<(string Name, Entry Entry)> _models = [];
    private readonly List<(string Name, Pending Pending)> _loading = [];
    private readonly Lock _lock = new();
    private bool _disposed;
    private readonly ITimer _sweeper;

    /// <summary>Creates the host.</summary>
    /// <param name="load">
    /// Loads a model by name. It runs outside the host's lock (a download or a load never blocks <see cref="Loaded"/>,
    /// <see cref="Unload"/>, the keep-alive sweep or another name); concurrent first requests for one name still load it
    /// once, the later ones waiting for that load alone.
    /// </param>
    /// <param name="defaultKeepAlive">Used when a lease does not specify one (null = forever).</param>
    /// <param name="timeProvider">Clock, replaceable in tests.</param>
    public ModelHost(Func<string, TModel> load, TimeSpan? defaultKeepAlive, TimeProvider? timeProvider = null)
    {
        _load = load;
        _defaultKeepAlive = defaultKeepAlive;
        _time = timeProvider ?? TimeProvider.System;
        _sweeper = _time.CreateTimer(_ => Sweep(), null, TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(1));
    }

    /// <summary>
    /// The most models kept loaded at once (null: no limit). Loading another first unloads idle ones, the longest unused
    /// first, until it fits: large models (one a device) then replace each other instead of filling its memory. A model in
    /// use is never unloaded for it.
    /// </summary>
    public int? MaxLoaded { get; init; }

    /// <summary>Models currently loaded.</summary>
    public IReadOnlyList<LoadedModel> Loaded
    {
        get
        {
            lock (_lock)
            {
                return [.. _models.Select(p => new LoadedModel(p.Name, p.Entry.LoadedAt, p.Entry.Users > 0 ? null : p.Entry.ExpiresAt, p.Entry.Users))];
            }
        }
    }

    /// <summary>The names being loaded now (a first <see cref="Acquire(string, TimeSpan?)"/> still running), in no order.</summary>
    public IReadOnlyList<string> Loading
    {
        get
        {
            lock (_lock)
            {
                return [.. _loading.Select(p => p.Name)];
            }
        }
    }

    /// <summary>Returns the model <paramref name="name"/>, loading it if needed; it stays loaded for the default keep-alive after the lease ends.</summary>
    public Lease Acquire(string name) => Acquire(name, _defaultKeepAlive);

    /// <summary>
    /// Returns the model <paramref name="name"/>, loading it if needed. Dispose the lease when done; the model then stays
    /// loaded for <paramref name="keepAlive"/> (<see cref="TimeSpan.Zero"/> unloads at once, null keeps it forever).
    /// The load runs on the calling thread without the host's lock held; a second caller for the same name waits for
    /// that load (its lease reports the time it waited), and a failed load fails every caller waiting for it.
    /// </summary>
    public Lease Acquire(string name, TimeSpan? keepAlive)
    {
        Pending? waitFor = null;
        Pending? mine = null;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (IndexOf(_models, name) is int at and >= 0)
            {
                var entry = _models[at].Entry;
                entry.Users++;
                return new Lease(this, name, entry.Model, TimeSpan.Zero, keepAlive);
            }

            if (IndexOf(_loading, name) is int pending and >= 0)
            {
                waitFor = _loading[pending].Pending;
                waitFor.Waiters++;
            }
            else
            {
                MakeRoomLocked();
                mine = new Pending();
                _loading.Add((name, mine));
            }
        }

        long start = _time.GetTimestamp();
        if (waitFor is not null)
        {
            // Another caller is loading this name: wait for that load alone (the host's lock stays free).
            var loaded = waitFor.Done.Task.GetAwaiter().GetResult();
            return new Lease(this, name, loaded.Model, _time.GetElapsedTime(start), keepAlive);
        }

        TModel model;
        try
        {
            model = _load(name);
        }
        catch (Exception error)
        {
            lock (_lock)
            {
                Remove(_loading, name);
            }

            mine!.Fail(error);
            throw;
        }

        var loadTime = _time.GetElapsedTime(start);
        Entry added;
        lock (_lock)
        {
            Remove(_loading, name);
            if (_disposed)
            {
                model.Dispose();
                var gone = new ObjectDisposedException(GetType().FullName);
                mine!.Fail(gone);
                throw gone;
            }

            // The loader and every caller that waited hold it from the start, so nothing unloads it before they have it.
            added = new Entry(model, _time.GetUtcNow()) { Users = 1 + mine!.Waiters };
            Remove(_models, name);
            _models.Add((name, added));
        }

        mine.Done.TrySetResult(added);
        return new Lease(this, name, model, loadTime, keepAlive);
    }

    /// <summary>Unloads a model now if nobody is using it; returns whether it was unloaded.</summary>
    public bool Unload(string name)
    {
        lock (_lock)
        {
            if (IndexOf(_models, name) is int at and >= 0 && _models[at].Entry is { Users: 0 } entry)
            {
                _models.RemoveAt(at);
                entry.Model.Dispose();
                return true;
            }

            return false;
        }
    }

    private void Release(string name, TimeSpan? keepAlive)
    {
        lock (_lock)
        {
            int at = IndexOf(_models, name);
            if (at < 0)
            {
                return;
            }

            var entry = _models[at].Entry;
            entry.Users--;
            entry.LastUsed = _time.GetUtcNow();
            entry.ExpiresAt = keepAlive is { } k ? _time.GetUtcNow() + k : null;
            if (entry.Users == 0 && keepAlive == TimeSpan.Zero)
            {
                _models.RemoveAt(at);
                entry.Model.Dispose();
            }
        }
    }

    // Unloads idle models, the longest unused first, until one more fits under MaxLoaded (the loads under way count).
    // Called under the lock.
    private void MakeRoomLocked()
    {
        if (MaxLoaded is not { } most)
        {
            return;
        }

        foreach (var (name, entry) in _models.Where(p => p.Entry.Users == 0).OrderBy(p => p.Entry.LastUsed ?? p.Entry.LoadedAt).ToList())
        {
            if (_models.Count + _loading.Count < Math.Max(1, most))
            {
                return;
            }

            Remove(_models, name);
            entry.Model.Dispose();
        }
    }

    internal void Sweep()
    {
        lock (_lock)
        {
            var now = _time.GetUtcNow();
            foreach (var (name, entry) in _models.Where(p => p.Entry.Users == 0 && p.Entry.ExpiresAt <= now).ToList())
            {
                Remove(_models, name);
                entry.Model.Dispose();
            }
        }
    }

    /// <summary>Unloads everything.</summary>
    public void Dispose()
    {
        _sweeper.Dispose();
        lock (_lock)
        {
            _disposed = true;
            foreach (var (_, entry) in _models)
            {
                entry.Model.Dispose();
            }

            _models.Clear();
        }
    }

    // The place of `name` among `items` (ordinal), or −1; a null name is refused, as a table by name refuses it.
    private static int IndexOf<T>(List<(string Name, T Item)> items, string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        for (int i = 0; i < items.Count; i++)
        {
            if (string.Equals(items[i].Name, name, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }

    // `name` taken out of `items`, where it is there.
    private static void Remove<T>(List<(string Name, T Item)> items, string name)
    {
        if (IndexOf(items, name) is int at and >= 0)
        {
            items.RemoveAt(at);
        }
    }

    // A first load under way: the callers that wait for it, and its outcome.
    private sealed class Pending
    {
        public TaskCompletionSource<Entry> Done { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public int Waiters { get; set; }

        // The load failed: every waiter gets the failure, and the task is marked observed here, since the loader itself
        // throws it and often nobody waits (else every failed load came back as an UnobservedTaskException).
        public void Fail(Exception error)
        {
            Done.TrySetException(error);
            _ = Done.Task.Exception;
        }
    }

    private sealed class Entry(TModel model, DateTimeOffset loadedAt)
    {
        public TModel Model { get; } = model;
        public DateTimeOffset LoadedAt { get; } = loadedAt;
        public DateTimeOffset? ExpiresAt { get; set; }
        public DateTimeOffset? LastUsed { get; set; }
        public int Users { get; set; }
    }

    /// <summary>Use of a hosted model; dispose it to start the keep-alive countdown.</summary>
    public sealed class Lease : IDisposable
    {
        private readonly ModelHost<TModel> _host;
        private int _released;

        internal Lease(ModelHost<TModel> host, string name, TModel model, TimeSpan loadDuration, TimeSpan? keepAlive)
        {
            _host = host;
            Name = name;
            Model = model;
            LoadDuration = loadDuration;
            KeepAlive = keepAlive;
        }

        /// <summary>The model name.</summary>
        public string Name { get; }

        /// <summary>The model.</summary>
        public TModel Model { get; }

        /// <summary>Time spent loading for this lease (zero when it was already loaded).</summary>
        public TimeSpan LoadDuration { get; }

        /// <summary>How long the model stays loaded after this lease (null = forever).</summary>
        public TimeSpan? KeepAlive { get; set; }

        /// <inheritdoc />
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _released, 1) == 0)
            {
                _host.Release(Name, KeepAlive);
            }
        }
    }
}
