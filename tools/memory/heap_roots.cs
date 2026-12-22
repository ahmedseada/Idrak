#:package Microsoft.Diagnostics.Runtime@4.2.751201
#:project ../../tests/Idrak.Tests.Library/Idrak.Tests.Library.csproj
#:property PublishAot=false
// What holds a process's managed heap after tests: the tests named run here, in this process, on the CPU (or the devices
// --devices names; a run on CUDA or Vulkan opens the card, so it goes inside the card lock), then two full collections that compact the large-object heap too, then a snapshot of this process read with
// ClrMD (Microsoft.Diagnostics.Runtime). Every live object is reached from the roots breadth first, static fields first
// (by name), then the runtime's other roots (stacks, handles, the finalizer queue), so each object counts for the first
// root that reaches it. Prints the live bytes by type, by root, and the largest objects with the path that holds them.
//
//     dotnet run -c Release tools/memory/heap_roots.cs -- FILTER [--devices cpu,vulkan:1] [--top 25] [--wait MS] [--repository PATH]
//
// --wait: then the process left idle that long and reported again (the CPU pool's idle give-back, IDRAK_CPU_POOL_IDLE_MS).
// --aggressive: the collections before each report aggressive (GCCollectionMode.Aggressive: the memory the collector keeps
// for reuse decommitted too, as the CPU pool's give-back does), not only forced and compacting.
//
// FILTER is the test runner's (substring pieces split by "|"); PATH the repository (default: the current folder).
using System.Diagnostics;
using System.Globalization;
using Idrak;
using Idrak.Tests.Runner;
using Microsoft.Diagnostics.Runtime;

string filter = args.Length > 0 ? args[0] : throw new ArgumentException("Give the tests to run: a filter, as IDRAK_FILTER takes it.");
int top = int.Parse(Option("--top") ?? "25", CultureInfo.InvariantCulture);
bool aggressive = args.Contains("--aggressive");
var devices = (Option("--devices") ?? "cpu").Split(',').Select(DeviceNamed).ToArray();
string repository = Path.GetFullPath(Option("--repository") ?? Directory.GetCurrentDirectory());

var summary = TestRunner.Run(TestSuite.All, new TestRunOptions
{
    Filters = filter.Split('|'),
    Devices = devices,
    RepositoryRoot = repository,
    Output = Console.Out,
});
Console.WriteLine($"tests: {summary.Counts}");

Report("after the tests");
if (Option("--wait") is { } wait)
{
    // A long-lived process left idle: the CPU pool's timer frees the sizes untouched for its idle time
    // (ComputeResources.CpuPoolIdle, IDRAK_CPU_POOL_IDLE_MS) and gives the heap back a moment later.
    Thread.Sleep(int.Parse(wait, CultureInfo.InvariantCulture));
    Report($"after {wait} ms idle");
}

// Two full collections that compact the large-object heap too, then the heap's and the process's figures and the CPU
// pool's, then this process's snapshot: the live bytes by type, by root, and the largest objects with what holds them.
void Report(string when)
{
    for (int pass = 0; pass < 2; pass++)
    {
        System.Runtime.GCSettings.LargeObjectHeapCompactionMode = System.Runtime.GCLargeObjectHeapCompactionMode.CompactOnce;
        GC.Collect(GC.MaxGeneration, aggressive ? GCCollectionMode.Aggressive : GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
    }

    var info = GC.GetGCMemoryInfo(GCKind.FullBlocking);
    using (var self = Process.GetCurrentProcess())
    {
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{when} ({(System.Runtime.GCSettings.IsServerGC ? "server" : "workstation")} GC, {(aggressive ? "aggressive" : "forced")} collections): managed heap {info.HeapSizeBytes:N0} bytes, {info.TotalCommittedBytes:N0} committed, {info.FragmentedBytes:N0} fragmented, {info.PinnedObjectsCount:N0} pinned objects; process private bytes {self.PrivateMemorySize64:N0}, working set {self.WorkingSet64:N0}; the CPU pool {Device.Cpu.Backend.GetMemoryUsage()}"));
    }

    using var target = DataTarget.CreateSnapshotAndAttach(Environment.ProcessId);
    var runtime = target.ClrVersions[0].CreateRuntime();
    var heap = runtime.Heap;

    // The roots: every static field that holds an object, by name; then the runtime's own.
    var roots = new List<(string Name, ulong Address)>();
    foreach (var module in runtime.EnumerateModules())
    {
        foreach (var (methodTable, _) in module.EnumerateTypeDefToMethodTableMap())
        {
            if (heap.GetTypeByMethodTable(methodTable) is not { } type)
            {
                continue;
            }

            foreach (var field in type.StaticFields)
            {
                if (!field.IsObjectReference)
                {
                    continue;
                }

                foreach (var domain in runtime.AppDomains)
                {
                    var value = field.ReadObject(domain);
                    if (value.IsValid && !value.IsNull)
                    {
                        roots.Add(($"static {type.Name}.{field.Name}", value.Address));
                    }
                }
            }
        }
    }

    int named = roots.Count;
    foreach (var root in heap.EnumerateRoots())
    {
        if (root.Object.IsValid && !root.Object.IsNull)
        {
            roots.Add(($"{root.RootKind}", root.Object.Address));
        }
    }

    // Breadth first from the roots: each object's parent and root, its type's and root's bytes.
    var parent = new Dictionary<ulong, ulong>();
    var rootOf = new Dictionary<ulong, int>();
    var byType = new Dictionary<string, (long Count, long Bytes)>();
    var byRoot = new long[roots.Count];
    var sizes = new List<(ulong Address, long Size, string Type)>();
    var queue = new Queue<ulong>();
    for (int r = 0; r < roots.Count; r++)
    {
        ulong address = roots[r].Address;
        if (rootOf.TryAdd(address, r))
        {
            parent[address] = 0;
            queue.Enqueue(address);
        }
    }

    long total = 0;
    while (queue.Count > 0)
    {
        ulong address = queue.Dequeue();
        var obj = heap.GetObject(address);
        if (!obj.IsValid || obj.Type is null)
        {
            continue;
        }

        long size = (long)obj.Size;
        string name = obj.Type.Name ?? "?";
        total += size;
        var (count, bytes) = byType.GetValueOrDefault(name);
        byType[name] = (count + 1, bytes + size);
        int root = rootOf[address];
        byRoot[root] += size;
        sizes.Add((address, size, name));
        foreach (var child in obj.EnumerateReferences(carefully: false, considerDependantHandles: true))
        {
            if (child.IsValid && !child.IsNull && rootOf.TryAdd(child.Address, root))
            {
                parent[child.Address] = address;
                queue.Enqueue(child.Address);
            }
        }
    }

    Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"live: {total:N0} bytes in {sizes.Count:N0} objects, from {roots.Count:N0} roots ({named:N0} static fields)"));
    Console.WriteLine("by type:");
    foreach (var (name, (count, bytes)) in byType.OrderByDescending(t => t.Value.Bytes).Take(top))
    {
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {bytes,15:N0}  {count,10:N0}  {name}"));
    }

    Console.WriteLine("by root (each object counted for the first root that reaches it):");
    foreach (int r in Enumerable.Range(0, roots.Count).OrderByDescending(r => byRoot[r]).Take(top))
    {
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {byRoot[r],15:N0}  {roots[r].Name} ({heap.GetObject(roots[r].Address).Type?.Name})"));
    }

    Console.WriteLine("the largest objects, and what holds each (root first):");
    foreach (var (address, size, name) in sizes.OrderByDescending(s => s.Size).Take(top))
    {
        var path = new List<string>();
        for (ulong at = address; at != 0 && path.Count < 40; at = parent[at])
        {
            path.Add(heap.GetObject(at).Type?.Name ?? "?");
        }

        path.Reverse();
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {size,15:N0}  {name}: {roots[rootOf[address]].Name} -> {string.Join(" -> ", path)}"));
    }
}

// A device by its name ("cpu", "vulkan:1"): the CPU, or the kind's device of that ordinal as its probe lists it (not opened).
static Device DeviceNamed(string name)
{
    if (name.Equals("cpu", StringComparison.OrdinalIgnoreCase))
    {
        return Device.Cpu;
    }

    foreach (var kind in Idrak.Gpu.BuiltInDevices.All.Kinds)
    {
        for (int i = 0; i < kind.Devices.Count; i++)
        {
            if (name.Equals($"{kind.Name}:{i}", StringComparison.OrdinalIgnoreCase))
            {
                return kind.Devices[i];
            }
        }
    }

    throw new ArgumentException($"No device {name}.");
}

string? Option(string name)
{
    int at = Array.IndexOf(args, name);
    return at >= 0 && at + 1 < args.Length ? args[at + 1] : null;
}
