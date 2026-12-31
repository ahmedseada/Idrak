// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Shaping;

/// <summary>
/// The joining form each letter of a text is written in, from the joining types of its neighbours alone (Unicode's
/// cursive joining rules: marks are passed over, a zero width non-joiner breaks a join, a zero width joiner and a
/// lengthening stroke cause one). For whoever needs the forms as data, without shaping with a font.
/// </summary>
public static class JoiningForms
{
    /// <summary>
    /// For each UTF-16 unit of <paramref name="text"/> (logical order) the form of the letter that starts there: "isol",
    /// "init" (joined to the next letter), "medi" (to both) or "fina" (to the one before); null for what takes no form (a
    /// character of a script that does not join, a mark, a joiner, the second unit of a pair).
    /// </summary>
    public static string?[] Of(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var forms = new string?[text.Length];
        int last = -1;                                                          // the letter before, marks passed over
        var lastType = JoiningType.U;
        bool lastJoined = false;                                                // whether that one is joined to the one before it
        for (int i = 0; i < text.Length;)
        {
            int point = UnicodeText.CodePointAt(text, i, out int width);
            var type = ArabicPresentationForms.JoiningTypeOf(point);
            if (type == JoiningType.T)
            {
                i += width;
                continue;
            }

            bool joined = lastType is JoiningType.L or JoiningType.D or JoiningType.C && type is JoiningType.R or JoiningType.D or JoiningType.C;
            if (last >= 0)
            {
                forms[last] = Form(lastType, lastJoined, joined);
            }

            (last, lastType, lastJoined) = (i, type, joined);
            i += width;
        }

        if (last >= 0)
        {
            forms[last] = Form(lastType, lastJoined, false);
        }

        return forms;
    }

    private static string? Form(JoiningType type, bool before, bool after) =>
        type is JoiningType.U or JoiningType.C ? null : before && after ? "medi" : before ? "fina" : after ? "init" : "isol";
}
