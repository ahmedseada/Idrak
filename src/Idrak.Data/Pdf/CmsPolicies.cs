// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Data.Pdf;

/// <summary>
/// The policy inputs of a path check (RFC 5280, 6.1.1 (c), (e), (f), (g)): the user-initial-policy-set (empty: any policy)
/// and the initial explicit-policy, policy-mapping-inhibit and any-policy-inhibit flags.
/// </summary>
internal readonly record struct CmsPolicyInputs(IReadOnlyList<string> Initial, bool RequireExplicit, bool InhibitMapping, bool InhibitAny)
{
    /// <summary>RFC 5280's defaults: any policy, every flag off (a timestamp authority's path, an indirect list's issuer's).</summary>
    public static CmsPolicyInputs Default => new([], false, false, false);

    /// <summary>The inputs a check's options give a signer's path.</summary>
    public static CmsPolicyInputs From(SignatureCheckOptions options) =>
        new(options.InitialPolicies, options.RequireExplicitPolicy, options.InhibitPolicyMapping, options.InhibitAnyPolicy);

    /// <summary>Whether the initial set is anyPolicy (empty, or holding anyPolicy).</summary>
    public bool AnyInitial => Initial.Count == 0 || Initial.Contains(CmsOids.AnyPolicy);
}

/// <summary>
/// Certificate policy processing on a path (RFC 5280, 6.1.2 to 6.1.5), with the valid policy tree kept as RFC 9618's valid
/// policy graph: the same policies come out, and a node per policy and depth bounds its size by the certificates' policies
/// (a tree can grow exponentially with mappings). The certificate policies, policy mappings, policy constraints and
/// inhibit-any-policy of every certificate below the trusted one are read whether marked critical or not; the trusted
/// certificate's own are not (it is the path's anchor, RFC 5280 6.1). The result is the user-constrained policy set.
/// </summary>
internal static class CmsPolicies
{
    // One node of the graph: a valid policy at a depth, the policies it expects of the next certificate (each once), its
    // parents, how many children it has (a node left without any is pruned), and whether it has been taken out.
    private sealed class Node(string policy, string[] expected, List<Node> parents)
    {
        public string Policy { get; } = policy;

        public string[] Expected { get; set; } = expected;

        public List<Node> Parents { get; } = parents;

        public int Children { get; set; }

        public bool Gone { get; set; }
    }

    // One depth of the graph: its nodes in the order made, a node per policy (a certificate's policies come each once),
    // found by halving them sorted by policy, and the nodes expecting a policy found by halving the (expected policy,
    // place) pairs: a certificate's policies and mappings are a hostile file's to choose, so no lookup walks the depth.
    private sealed class Level
    {
        private Node[]? _byPolicy;                                       // made on a lookup; a node taken out stays, Gone
        private (string Policy, int Place)[]? _byExpected;               // made when the depth below is built

        public List<Node> Nodes { get; } = [];

        public int Count => Nodes.Count;

        // A node of a policy the depth has no node of (the indexes are made again on the next lookup).
        public void Add(Node node)
        {
            Nodes.Add(node);
            _byPolicy = null;
            _byExpected = null;
        }

        // A node of a mapping's policy, which the mappings do not look up again (each names its own): the policy index stays.
        public void AddMapped(Node node)
        {
            Nodes.Add(node);
            _byExpected = null;
        }

        public void ExpectedChanged() => _byExpected = null;

        public Node? Find(string policy)
        {
            _byPolicy ??= [.. Nodes.OrderBy(n => n.Policy, StringComparer.Ordinal)];
            int low = 0, high = _byPolicy.Length - 1;
            while (low <= high)
            {
                int middle = low + ((high - low) >> 1);
                int order = string.CompareOrdinal(_byPolicy[middle].Policy, policy);
                if (order == 0)
                {
                    return _byPolicy[middle].Gone ? null : _byPolicy[middle];
                }

                if (order < 0)
                {
                    low = middle + 1;
                }
                else
                {
                    high = middle - 1;
                }
            }

            return null;
        }

        // The node of `policy` taken out of the depth (its index entry left, marked Gone).
        public bool Remove(string policy, out Node? removed)
        {
            removed = Find(policy);
            if (removed is null)
            {
                return false;
            }

            removed.Gone = true;
            Nodes.Remove(removed);
            return true;
        }

        // The nodes Prune marked Gone taken out.
        public void Removed() => Nodes.RemoveAll(n => n.Gone);

        // The nodes expecting `policy`, in the depth's order, added to `into`.
        public void Expecting(string policy, List<Node> into)
        {
            if (_byExpected is null)
            {
                var pairs = new List<(string Policy, int Place)>();
                for (int place = 0; place < Nodes.Count; place++)
                {
                    foreach (string expected in Nodes[place].Expected)
                    {
                        pairs.Add((expected, place));
                    }
                }

                pairs.Sort((x, y) => string.CompareOrdinal(x.Policy, y.Policy) is var order and not 0 ? order : x.Place.CompareTo(y.Place));
                _byExpected = [.. pairs];
            }

            int low = 0, high = _byExpected.Length;
            while (low < high)
            {
                int middle = low + ((high - low) >> 1);
                if (string.CompareOrdinal(_byExpected[middle].Policy, policy) < 0)
                {
                    low = middle + 1;
                }
                else
                {
                    high = middle;
                }
            }

            for (int i = low; i < _byExpected.Length && string.Equals(_byExpected[i].Policy, policy, StringComparison.Ordinal); i++)
            {
                into.Add(Nodes[_byExpected[i].Place]);
            }
        }
    }

    // `names` each once, in the order first met (sorted with their places to find the later ones).
    internal static List<string> FirstOnce(List<string> names)
    {
        var order = new int[names.Count];
        for (int i = 0; i < order.Length; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (x, y) => string.CompareOrdinal(names[x], names[y]) is var compared and not 0 ? compared : x.CompareTo(y));
        var later = new bool[names.Count];
        for (int i = 1; i < order.Length; i++)
        {
            later[order[i]] = string.Equals(names[order[i - 1]], names[order[i]], StringComparison.Ordinal);
        }

        var once = new List<string>();
        for (int i = 0; i < names.Count; i++)
        {
            if (!later[i])
            {
                once.Add(names[i]);
            }
        }

        return once;
    }

    // `names` sorted ordinally, each once.
    private static List<string> SortedOnce(IEnumerable<string> names)
    {
        var sorted = names.ToList();
        sorted.Sort(StringComparer.Ordinal);
        int kept = 0;
        for (int i = 0; i < sorted.Count; i++)
        {
            if (kept == 0 || !string.Equals(sorted[kept - 1], sorted[i], StringComparison.Ordinal))
            {
                sorted[kept++] = sorted[i];
            }
        }

        sorted.RemoveRange(kept, sorted.Count - kept);
        return sorted;
    }

    // Whether `sorted` (SortedOnce) holds `name`.
    private static bool Holds(List<string> sorted, string name)
    {
        int low = 0, high = sorted.Count - 1;
        while (low <= high)
        {
            int middle = low + ((high - low) >> 1);
            int order = string.CompareOrdinal(sorted[middle], name);
            if (order == 0)
            {
                return true;
            }

            if (order < 0)
            {
                low = middle + 1;
            }
            else
            {
                high = middle - 1;
            }
        }

        return false;
    }

    /// <summary>
    /// Why the path (first certificate to anchor) fails its policy processing, or null; <paramref name="policies"/> the
    /// user-constrained policy set (ordinal order; anyPolicy when every policy is), empty when it fails or holds none.
    /// </summary>
    public static string? Check(List<CmsCertificate> path, CmsPolicyInputs inputs, out List<string> policies)
    {
        policies = [];
        int n = path.Count - 1;                                                // the certificates below the anchor
        if (n > 0 && !inputs.RequireExplicit && Silent(path))
        {
            // No certificate below the anchor states a policy, a mapping or a requirement: the graph is gone at the first
            // one (6.1.3 (e)), and explicit_policy, from n + 1, cannot reach 0 before the end. Valid, for no policy.
            return null;
        }

        int explicitPolicy = inputs.RequireExplicit ? 0 : n + 1;
        int inhibitAny = inputs.InhibitAny ? 0 : n + 1;
        int policyMapping = inputs.InhibitMapping ? 0 : n + 1;
        var top = new Level();
        top.Add(new Node(CmsOids.AnyPolicy, [CmsOids.AnyPolicy], []));
        var levels = new List<Level>(n + 1) { top };
        bool graph = true;
        for (int i = 1; i <= n; i++)
        {
            var certificate = path[n - i];
            var current = new Level();
            levels.Add(current);
            if (graph && certificate.Policies is { } certified)
            {
                var previous = levels[i - 1];
                var anyAbove = previous.Find(CmsOids.AnyPolicy);

                // (d) (1): each policy the certificate names, under the nodes expecting it, else under anyPolicy.
                foreach (string policy in certified)
                {
                    if (policy == CmsOids.AnyPolicy)
                    {
                        continue;
                    }

                    var parents = new List<Node>();
                    previous.Expecting(policy, parents);
                    if (parents.Count == 0 && anyAbove is { } any)
                    {
                        parents.Add(any);
                    }

                    if (parents.Count > 0)
                    {
                        Add(current, policy, [policy], parents);
                    }
                }

                // (d) (2): anyPolicy, while it is not inhibited (or on a self-issued CA's certificate), stands for every
                // policy the depth above expects that no node names yet.
                if (certified.Contains(CmsOids.AnyPolicy) && (inhibitAny > 0 || (i < n && certificate.SelfIssued)))
                {
                    var met = new List<string>();
                    foreach (var node in previous.Nodes)
                    {
                        met.AddRange(node.Expected);
                    }

                    var expected = FirstOnce(met).FindAll(policy => current.Find(policy) is null);
                    foreach (string policy in expected)
                    {
                        var parents = new List<Node>();
                        previous.Expecting(policy, parents);
                        Add(current, policy, [policy], parents);
                    }
                }

                // (d) (3): nodes above left without children are pruned.
                graph = Prune(levels, i - 1);
            }
            else
            {
                graph = false;                                                 // (e): no certificate policies
            }

            // (f)
            if (!graph && explicitPolicy == 0)
            {
                return $"{certificate.Named}'s certificate leaves the path no valid certificate policy, and an explicit one is required ({Required(inputs)})";
            }

            if (i == n)
            {
                break;
            }

            // 6.1.4 (a) and (b): policy mappings.
            if (certificate.PolicyMappings is { } mappings)
            {
                foreach (var (issuer, subject) in mappings)
                {
                    if (issuer == CmsOids.AnyPolicy || subject == CmsOids.AnyPolicy)
                    {
                        return $"{certificate.Named}'s certificate maps anyPolicy (RFC 5280 6.1.4 (a): a mapping names policies)";
                    }
                }

                if (graph)
                {
                    foreach (var group in mappings.GroupBy(m => m.Issuer, StringComparer.Ordinal))
                    {
                        string[] mapped = [.. FirstOnce([.. group.Select(m => m.Subject)])];
                        if (policyMapping > 0)
                        {
                            if (current.Find(group.Key) is { } node)
                            {
                                node.Expected = mapped;
                                current.ExpectedChanged();
                            }
                            else if (current.Find(CmsOids.AnyPolicy) is not null && levels[i - 1].Find(CmsOids.AnyPolicy) is { } any)
                            {
                                any.Children++;
                                current.AddMapped(new Node(group.Key, mapped, [any]));
                            }
                        }
                        else if (current.Remove(group.Key, out var removed))
                        {
                            foreach (var parent in removed!.Parents)
                            {
                                parent.Children--;
                            }

                            graph = current.Count > 0 && Prune(levels, i - 1);
                            if (!graph)
                            {
                                break;
                            }
                        }
                    }
                }
            }

            // (h), (i), (j): the counters, then the certificate's own limits.
            if (!certificate.SelfIssued)
            {
                explicitPolicy = Math.Max(0, explicitPolicy - 1);
                policyMapping = Math.Max(0, policyMapping - 1);
                inhibitAny = Math.Max(0, inhibitAny - 1);
            }

            if (certificate.RequireExplicitPolicy is { } require && require < explicitPolicy)
            {
                explicitPolicy = require;
            }

            if (certificate.InhibitPolicyMapping is { } inhibit && inhibit < policyMapping)
            {
                policyMapping = inhibit;
            }

            if (certificate.InhibitAnyPolicy is { } skip && skip < inhibitAny)
            {
                inhibitAny = skip;
            }
        }

        // 6.1.5 (a), (b): the last certificate's counter and its own requirement.
        var last = path[0];
        if (n > 0)
        {
            explicitPolicy = Math.Max(0, explicitPolicy - 1);
            if (last.RequireExplicitPolicy == 0)
            {
                explicitPolicy = 0;
            }
        }
        else
        {
            explicitPolicy = Math.Max(0, explicitPolicy - 1);
        }

        // (g), as RFC 9618 5.4 computes it: the authority-constrained set (the valid policies under anyPolicy, and anyPolicy
        // at the last depth), then the user's initial set laid over it.
        var found = new List<string>();
        if (graph)
        {
            for (int depth = 1; depth <= n; depth++)
            {
                foreach (var node in levels[depth].Nodes)
                {
                    if (node.Policy != CmsOids.AnyPolicy && node.Parents.Exists(p => p.Policy == CmsOids.AnyPolicy))
                    {
                        found.Add(node.Policy);
                    }
                }
            }

            if (levels[n].Find(CmsOids.AnyPolicy) is not null)
            {
                found.Add(CmsOids.AnyPolicy);
            }
        }

        var authority = SortedOnce(found);                                     // sorted ordinally, each once
        var user = authority;
        if (!inputs.AnyInitial)
        {
            var initial = SortedOnce(inputs.Initial);
            var kept = authority.FindAll(policy => Holds(initial, policy));
            if (Holds(authority, CmsOids.AnyPolicy))
            {
                kept.AddRange(initial);
            }

            user = SortedOnce(kept);
        }

        if (explicitPolicy == 0 && user.Count == 0)
        {
            return inputs.AnyInitial
                ? $"the path is valid for no certificate policy, and an explicit one is required ({Required(inputs)})"
                : $"the path is valid for none of the policies {string.Join(", ", inputs.Initial)} (SignatureCheckOptions.InitialPolicies), and an explicit one is required ({Required(inputs)})";
        }

        policies = [.. user];
        return null;
    }

    // Whether no certificate below the anchor carries a policy extension (policies, mappings, policy constraints).
    private static bool Silent(List<CmsCertificate> path)
    {
        for (int i = 0; i < path.Count - 1; i++)
        {
            if (path[i].Policies is not null || path[i].PolicyMappings is not null || path[i].RequireExplicitPolicy is not null)
            {
                return false;
            }
        }

        return true;
    }

    private static string Required(CmsPolicyInputs inputs) =>
        inputs.RequireExplicit ? $"SignatureCheckOptions.RequireExplicitPolicy, {SignatureCheckOptions.RequireExplicitPolicyVariable}" : "by the path's policy constraints";

    // A node of a policy the depth has no node of (a certificate's policies come each once, and (d) (2) adds only those
    // no node names).
    private static void Add(Level level, string policy, string[] expected, List<Node> parents)
    {
        var node = new Node(policy, expected, parents);
        foreach (var parent in parents)
        {
            parent.Children++;
        }

        level.Add(node);
    }

    // Prunes the nodes at depth and above that have no children (repeated upward); whether the graph still has a node at
    // the depth below (false: the graph is gone, RFC 5280's NULL tree).
    private static bool Prune(List<Level> levels, int depth)
    {
        for (int d = depth; d >= 0; d--)
        {
            var level = levels[d];
            List<Node>? childless = null;
            foreach (var node in level.Nodes)
            {
                if (node.Children == 0)
                {
                    (childless ??= []).Add(node);
                }
            }

            if (childless is null)
            {
                break;
            }

            foreach (var node in childless)
            {
                node.Gone = true;
                foreach (var parent in node.Parents)
                {
                    parent.Children--;
                }
            }

            level.Removed();
        }

        return levels[depth + 1].Count > 0;
    }
}
