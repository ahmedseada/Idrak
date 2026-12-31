// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Devices;

/// <summary>What a loaded model does now (<see cref="ModelShareState.Activity"/>).</summary>
public enum ShareActivity
{
    /// <summary>No request runs: its memory may be given to another model.</summary>
    Idle = 0,

    /// <summary>A step runs: nothing of it is taken.</summary>
    Running = 1,

    /// <summary>A request is open between two steps (its reader holds a chunk, or another model has its turn).</summary>
    Resting = 2,

    /// <summary>A request waits for room on the device.</summary>
    Waiting = 3,

    /// <summary>The model is being loaded.</summary>
    Loading = 4,
}

/// <summary>
/// One loaded model on a device, as it is now (<see cref="DeviceShares.On"/>): what an app shows, and what a sharing policy
/// decides by.
/// </summary>
/// <param name="Id">The share's number in this process.</param>
/// <param name="Name">The model's name (<see cref="ShareOptions.Name"/>, else its file's or folder's).</param>
/// <param name="Device">The device it runs on.</param>
/// <param name="Activity">What it does now.</param>
/// <param name="Priority">Its priority (<see cref="ShareOptions.Priority"/>): lower ones give back first.</param>
/// <param name="DeviceBytes">Its weights and caches in the device's memory now.</param>
/// <param name="AwayBytes">Its weights and caches given back, waiting in system memory for its next request.</param>
/// <param name="CanGiveBytes">The most it may give back now (0 while a step runs, when it keeps its memory, or down to its least).</param>
/// <param name="ExpectedBytes">What a request of its takes on the device in all, measured from its runs (estimated before the first; the room its pool turns blocks over in is asked for on top); 0 when nothing is known yet.</param>
/// <param name="HostBytes">System memory holding values it gave back (and the copies kept for the next time).</param>
/// <param name="Idle">The time since its last request ended (zero while one is open).</param>
/// <param name="Requests">The requests it ran.</param>
/// <param name="GivenBytes">The bytes it gave back in all.</param>
/// <param name="TakenBytes">The bytes it took back in all.</param>
/// <param name="Waited">The time its requests waited for room in all.</param>
public sealed record ModelShareState(long Id, string Name, Device Device, ShareActivity Activity, int Priority, long DeviceBytes, long AwayBytes, long CanGiveBytes,
    long ExpectedBytes, long HostBytes, TimeSpan Idle, long Requests, long GivenBytes, long TakenBytes, TimeSpan Waited)
{
    /// <summary>"chat: running, 4.7 GiB on cuda:0, 0 B away".</summary>
    public override string ToString() =>
        $"{Name}: {Activity.ToString().ToLowerInvariant()}, {MemoryUsage.Format(DeviceBytes)} on {Device}, {MemoryUsage.Format(AwayBytes)} away in system memory";
}

/// <summary>
/// What a model needs on a device (<see cref="ISharingPolicy.Choose"/>): <paramref name="Bytes"/> more than is free, and the
/// models that may give now, each as measured.
/// </summary>
/// <param name="Model">The model that needs the room.</param>
/// <param name="Bytes">The bytes to be given back so its request fits.</param>
/// <param name="Givers">The other models with memory to give now (<see cref="ModelShareState.CanGiveBytes"/> above 0), the longest unused first.</param>
/// <param name="MoveTime">
/// What the change costs as this device's moves were measured: the giver's bytes down and the needing model's own up; zero
/// before any move was measured.
/// </param>
public sealed record ShareNeed(ModelShareState Model, long Bytes, IReadOnlyList<ModelShareState> Givers, TimeSpan MoveTime);

/// <summary>What one model gives back (<see cref="ISharingPolicy.Choose"/>).</summary>
/// <param name="Model">The model that gives.</param>
/// <param name="Bytes">The bytes asked of it; at most its <see cref="ModelShareState.CanGiveBytes"/> is taken.</param>
public sealed record ShareGift(ModelShareState Model, long Bytes);

/// <summary>
/// Device memory a loaded model holds beside its weights and gives back with them while it does not run
/// (<see cref="ModelShare.Hold"/>): the caches of a <see cref="Idrak.Abstraction.Generation.DecodingContext"/>, a pool of pages, an app's own tables.
/// </summary>
public interface IHeldMemory
{
    /// <summary>The storages held now, on any device; read between the model's steps.</summary>
    IEnumerable<Storage> HeldStorages();

    /// <summary>Some of them gave their memory back, and will return at other addresses: what kept an address (a recorded step) is made again.</summary>
    void StoragesMoved();
}

/// <summary>
/// Who may keep what when several loaded models share a device (<see cref="SharingPolicies"/>). The library asks it only when
/// a request does not fit beside the others; it never takes anything from a model while one of its steps runs, whatever
/// the policy says.
/// </summary>
public interface ISharingPolicy : IKind
{
    /// <summary>Which models give back how much so <paramref name="need"/> fits; empty: nobody gives.</summary>
    IReadOnlyList<ShareGift> Choose(ShareNeed need);

    /// <summary>
    /// How long <paramref name="running"/>, an answer that could stop between two steps, keeps the device while
    /// <paramref name="waiting"/> waits for its room; null: until its request ends.
    /// </summary>
    TimeSpan? Turn(ModelShareState running, ShareNeed waiting);

    /// <summary>
    /// Whether a request that finds no room waits for the steps of running models to end (true, the default), or goes on with
    /// what is free: its layers on the CPU, or refused.
    /// </summary>
    bool Waits => true;
}

/// <summary>
/// The policies by which loaded models share a device, by name (ignoring case). The library registers <see cref="Turns"/>
/// (the default: a model that runs gets the room it needs from those that do not, and long answers take turns between
/// steps), <see cref="Idle"/> (only models without an open request give back; an answer keeps its room until it ends)
/// and <see cref="None"/> (every model keeps what it has). The policy of every device is <see cref="EnvironmentVariable"/>'s
/// (IDRAK_DEVICE_SHARING), else <see cref="Turns"/>; <see cref="Use"/> sets one for a device, or for all. A model alone
/// on its device is never asked for anything, so the policy changes nothing for it.
/// </summary>
public static class SharingPolicies
{
    /// <summary>Models that do not run give back to the one that does; long answers take turns between steps.</summary>
    public const string Turns = "turns";

    /// <summary>Only models without an open request give back.</summary>
    public const string Idle = "idle";

    /// <summary>Every model keeps what it has.</summary>
    public const string None = "none";

    /// <summary>The variable naming the policy: "IDRAK_DEVICE_SHARING" ("idle"; for single devices "turns,cuda:1=none").</summary>
    public const string EnvironmentVariable = "IDRAK_DEVICE_SHARING";

    private static readonly SlotTable<string, ISharingPolicy> Table = new(nameof(SharingPolicies), comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a sharing policy decides which model gives its device memory back: falling back to another would take from models the app said keep theirs");

    static SharingPolicies() => Overrides.AsLibraryDefaults(() =>
    {
        Register(new TurnsPolicy());
        Register(new IdlePolicy());
        Register(new NonePolicy());
    });

    // The policies set by name: "" for every device, else a device's name. Read from the variable on first use.
    private static Dictionary<string, string>? s_chosen;

    /// <summary>Registers <paramref name="policy"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ISharingPolicy policy)
    {
        ArgumentNullException.ThrowIfNull(policy);
        ArgumentException.ThrowIfNullOrWhiteSpace(policy.Name);
        Table.Register(policy.Name, policy, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's policy <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The policy registered as <paramref name="name"/>, or null.</summary>
    public static ISharingPolicy? Find(string name) => Table.Find(name);

    /// <summary>The policy registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names it and the registered ones.</exception>
    public static ISharingPolicy Get(string name) => Table.Find(name)
        ?? throw new NotRegisteredException(nameof(SharingPolicies), name, Table.Keys,
            $"Sharing policy '{name}' is not registered (registered: {string.Join(", ", Table.Keys)}); add it with SharingPolicies.Register.");

    /// <summary>The library's policy <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ISharingPolicy? Default(string name) => Table.Default(name);

    /// <summary>Who registered the policy <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered policy as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Values.Select(p => $"{p.Name}: {p.Summary}"));

    /// <summary>The policy's name for <paramref name="device"/>: the one set for it, else the one set for every device, else <see cref="Turns"/>.</summary>
    public static string NameFor(Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        var chosen = Chosen;
        return chosen.Count == 0 ? Turns
            : chosen.TryGetValue(device.ToString(), out string? own) ? own
            : chosen.GetValueOrDefault("", Turns);
    }

    /// <summary>The policy loaded models share <paramref name="device"/> by.</summary>
    /// <exception cref="NotSupportedException">The name chosen is not registered.</exception>
    public static ISharingPolicy For(Device device) => Get(NameFor(device));

    /// <summary>
    /// Shares <paramref name="device"/> (every device without a policy of its own when null) by the policy
    /// <paramref name="name"/> from the next request on; null gives it back to the setting before (the variable's, else <see cref="Turns"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">No policy is registered under the name.</exception>
    public static void Use(string? name, Device? device = null)
    {
        if (name is not null)
        {
            Get(name);
        }

        var chosen = new Dictionary<string, string>(Chosen, StringComparer.OrdinalIgnoreCase);
        string key = device?.ToString() ?? "";
        if ((name ?? Parse(Environment.GetEnvironmentVariable(EnvironmentVariable), EnvironmentVariable).GetValueOrDefault(key)) is { } set)
        {
            chosen[key] = set;
        }
        else
        {
            chosen.Remove(key);
        }

        Volatile.Write(ref s_chosen, chosen);
    }

    private static Dictionary<string, string> Chosen
    {
        get
        {
            if (Volatile.Read(ref s_chosen) is { } chosen)
            {
                return chosen;
            }

            chosen = Parse(Environment.GetEnvironmentVariable(EnvironmentVariable), EnvironmentVariable);
            return Interlocked.CompareExchange(ref s_chosen, chosen, null) ?? chosen;
        }
    }

    // "turns", or "turns,cuda:1=none": the names by device ("" for every device).
    internal static Dictionary<string, string> Parse(string? value, string where)
    {
        var chosen = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (string part in (value ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int equals = part.IndexOf('=', StringComparison.Ordinal);
            string device = equals < 0 ? "" : part[..equals].Trim(), name = part[(equals + 1)..].Trim();
            if (name.Length == 0 || equals == 0)
            {
                throw new ArgumentException($"{where} '{value}': a sharing policy's name, or device=name, several separated by commas (turns,cuda:1=none).");
            }

            Get(name);                                                     // a name nobody registered is refused here
            chosen[device] = name;
        }

        return chosen;
    }

    // What both giving policies take: the lowest priority first, among equals the longest unused, only what is needed.
    private static List<ShareGift> LongestUnusedFirst(ShareNeed need, Func<ModelShareState, bool> gives)
    {
        var gifts = new List<ShareGift>();
        long left = need.Bytes;
        foreach (var model in need.Givers.Where(gives).OrderBy(m => m.Priority).ThenBy(m => m.Activity == ShareActivity.Idle ? 0 : 1).ThenByDescending(m => m.Idle))
        {
            if (left <= 0)
            {
                break;
            }

            long bytes = Math.Min(left, model.CanGiveBytes);
            gifts.Add(new ShareGift(model, bytes));
            left -= bytes;
        }

        return gifts;
    }

    private sealed class TurnsPolicy : ISharingPolicy
    {
        public string Name => Turns;

        public string Summary => "a model that runs takes the room it needs from those that do not (lowest priority, then longest unused, first); long answers take turns between steps, "
            + "each long enough that moving stays a small share of the time";

        public IReadOnlyList<ShareGift> Choose(ShareNeed need) => LongestUnusedFirst(need, _ => true);

        // Two moves a turn against the turn itself: they stay SharingMoveShare of the whole. A model of higher priority does not wait.
        public TimeSpan? Turn(ModelShareState running, ShareNeed waiting) => waiting.Model.Priority > running.Priority ? TimeSpan.Zero
            : waiting.MoveTime * ((1 - ComputeResources.SharingMoveShare) / ComputeResources.SharingMoveShare);
    }

    private sealed class IdlePolicy : ISharingPolicy
    {
        public string Name => Idle;

        public string Summary => "models without an open request give back to the one that runs (lowest priority, then longest unused, first); an answer keeps its room until it ends";

        public IReadOnlyList<ShareGift> Choose(ShareNeed need) => LongestUnusedFirst(need, _ => true);

        public TimeSpan? Turn(ModelShareState running, ShareNeed waiting) => null;
    }

    private sealed class NonePolicy : ISharingPolicy
    {
        public string Name => None;

        public string Summary => "every model keeps the device memory it took; one that finds no room computes on the CPU what it can, or fails";

        public bool Waits => false;

        public IReadOnlyList<ShareGift> Choose(ShareNeed need) => [];

        public TimeSpan? Turn(ModelShareState running, ShareNeed waiting) => null;
    }
}
