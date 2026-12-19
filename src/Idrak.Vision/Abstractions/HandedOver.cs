// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Vision.Abstractions;

// What a "not registered" message names of a caller's own list: each item's name, or "none".
internal static class HandedOver
{
    internal static string Names<T>(IReadOnlyList<T>? own, Func<T, string> name) => own is null || own.Count == 0 ? "none" : string.Join(", ", own.Select(name));
}
