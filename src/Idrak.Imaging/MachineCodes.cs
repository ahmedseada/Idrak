// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Machine-read codes of digits as their standards write them: Code 128 (ISO/IEC 15417) and QR codes (ISO/IEC 18004) of the
/// sizes one block of error correction covers. What is drawn from them is read back by any reader of codes.
/// </summary>
internal static class MachineCodes
{
    // The widths of the bars and spaces of Code 128's characters, three of each, by their value; the last is the stop's, which
    // ends with a bar more.
    private static readonly string[] Characters =
    [
        "212222", "222122", "222221", "121223", "121322", "131222", "122213", "122312", "132212", "221213", "221312", "231212", "112232", "122132", "122231", "113222", "123122", "123221",
        "223211", "221132", "221231", "213212", "223112", "312131", "311222", "321122", "321221", "312212", "322112", "322211", "212123", "212321", "232121", "111323", "131123", "131321",
        "112313", "132113", "132311", "211313", "231113", "231311", "112133", "112331", "132131", "113123", "113321", "133121", "313121", "211331", "231131", "213113", "213311", "213131",
        "311123", "311321", "331121", "312113", "312311", "332111", "314111", "221411", "431111", "111224", "111422", "121124", "121421", "141122", "141221", "112214", "112412", "122114",
        "122411", "142112", "142211", "241211", "221114", "413111", "241112", "134111", "111242", "121142", "121241", "114212", "124112", "124211", "411212", "421112", "421211", "212141",
        "214121", "412121", "111143", "111341", "131141", "114113", "114311", "411113", "411311", "113141", "114131", "311141", "411131", "211412", "211214", "211232", "2331112",
    ];

    private const int StartOfPairs = 105, StartOfText = 104, ToPairs = 99, Stop = 106;

    /// <summary>The widths of a Code 128's bars and the spaces between them, in modules, a bar first and last.</summary>
    public static IReadOnlyList<int> Bars(string digits)
    {
        // Two digits a character; of an odd number the first stands alone, as text, before the pairs.
        var values = new List<int>();
        int at = 0;
        if (digits.Length % 2 == 1)
        {
            values.AddRange([StartOfText, digits[0] - '0' + 16]);
            at = 1;
            if (digits.Length > 1)
            {
                values.Add(ToPairs);
            }
        }
        else
        {
            values.Add(StartOfPairs);
        }

        for (; at < digits.Length; at += 2)
        {
            values.Add(10 * (digits[at] - '0') + digits[at + 1] - '0');
        }

        int check = values[0];
        for (int k = 1; k < values.Count; k++)
        {
            check += k * values[k];
        }

        values.Add(check % 103);
        values.Add(Stop);
        return [.. values.SelectMany(v => Characters[v]).Select(w => w - '0')];
    }

    // A square's data and error correction codewords by its version (1 to 5), with the correction level that covers it in one block: L.
    private static readonly (int Data, int Correction)[] Blocks = [(19, 7), (34, 10), (55, 15), (80, 20), (108, 26)];

    /// <summary>The modules of the smallest QR code that holds the digits, row by row, dark ones true, without the light margin around it.</summary>
    public static bool[,] Square(string digits)
    {
        int bits = 4 + 10 + 10 * (digits.Length / 3) + (digits.Length % 3) switch { 1 => 4, 2 => 7, _ => 0 }, version = 1;
        while (Blocks[version - 1].Data * 8 < bits)
        {
            version++;
        }

        var (data, correction) = Blocks[version - 1];
        byte[] words = Words(digits, data);
        byte[] all = [.. words, .. Correction(words, correction)];
        int size = 17 + 4 * version;
        var dark = new bool[size, size];
        var set = new bool[size, size];
        Patterns(dark, set, version);

        // The data runs up and down in columns two wide, from the right, over what is not set yet.
        int bit = 0;
        for (int right = size - 1; right > 0; right -= 2)
        {
            right -= right == 6 ? 1 : 0;                                       // (the column of the timing pattern is passed over)
            for (int step = 0; step < size; step++)
            {
                int row = (right + 1 & 2) == 0 ? size - 1 - step : step;         // up, then down
                for (int column = right; column > right - 2; column--)
                {
                    if (!set[row, column])
                    {
                        dark[row, column] = bit < 8 * all.Length && (all[bit / 8] >> (7 - bit % 8) & 1) == 1;
                        bit++;
                    }
                }
            }
        }

        // Of the eight masks, the one whose pattern a reader mistakes least.
        bool[,]? best = null;
        int least = int.MaxValue;
        for (int mask = 0; mask < 8; mask++)
        {
            var masked = Masked(dark, set, mask);
            int penalty = Penalty(masked);
            if (penalty < least)
            {
                (least, best) = (penalty, masked);
            }
        }

        return best!;
    }

    // The digits as a numeric segment, three in ten bits, closed and filled up to `count` words.
    internal static byte[] Words(string digits, int count)
    {
        var words = new byte[count];
        int at = 0;
        void Put(int value, int bits)
        {
            for (int k = bits - 1; k >= 0 && at < 8 * count; k--, at++)
            {
                words[at / 8] |= (byte)((value >> k & 1) << (7 - at % 8));
            }
        }

        Put(1, 4);
        Put(digits.Length, 10);
        for (int k = 0; k < digits.Length; k += 3)
        {
            string part = digits.Substring(k, Math.Min(3, digits.Length - k));
            Put(int.Parse(part, System.Globalization.CultureInfo.InvariantCulture), part.Length switch { 3 => 10, 2 => 7, _ => 4 });
        }

        Put(0, Math.Min(4, 8 * count - at));
        at = (at + 7) / 8 * 8;
        for (int k = 0; at < 8 * count; k++)
        {
            Put(k % 2 == 0 ? 0xEC : 0x11, 8);
        }

        return words;
    }

    // Reed-Solomon's remainder of the words over GF(256) (the polynomial 0x11D).
    internal static byte[] Correction(ReadOnlySpan<byte> words, int count)
    {
        static byte Times(int a, int b)
        {
            int product = 0;
            for (; b > 0; b >>= 1)
            {
                product ^= (b & 1) == 1 ? a : 0;
                a = a << 1 ^ (a >= 128 ? 0x11D : 0);
            }

            return (byte)product;
        }

        // The generator, its highest coefficient (1) left out.
        var generator = new byte[count];
        generator[^1] = 1;
        for (int k = 0, root = 1; k < count; k++, root = Times(root, 2))
        {
            for (int j = 0; j < count; j++)
            {
                generator[j] = (byte)(Times(generator[j], root) ^ (j + 1 < count ? generator[j + 1] : 0));
            }
        }

        var rest = new byte[count];
        foreach (byte word in words)
        {
            int factor = word ^ rest[0];
            for (int j = 0; j < count; j++)
            {
                rest[j] = (byte)((j + 1 < count ? rest[j + 1] : 0) ^ Times(generator[j], factor));
            }
        }

        return rest;
    }

    // What every code of a version has: the three finders, the alignment pattern, the timing rows; and the place of the format.
    private static void Patterns(bool[,] dark, bool[,] set, int version)
    {
        int size = dark.GetLength(0);
        void Put(int row, int column, bool on)
        {
            if (row >= 0 && column >= 0 && row < size && column < size)
            {
                (dark[row, column], set[row, column]) = (on, true);
            }
        }

        for (int k = 0; k < size; k++)
        {
            Put(6, k, k % 2 == 0);
            Put(k, 6, k % 2 == 0);
        }

        foreach (var (row, column) in ((int, int)[])[(3, 3), (3, size - 4), (size - 4, 3)])
        {
            for (int y = -4; y <= 4; y++)
            {
                for (int x = -4; x <= 4; x++)
                {
                    int ring = Math.Max(Math.Abs(x), Math.Abs(y));
                    Put(row + y, column + x, ring is not (2 or 4));
                }
            }
        }

        if (version > 1)
        {
            for (int y = -2; y <= 2; y++)
            {
                for (int x = -2; x <= 2; x++)
                {
                    Put(size - 7 + y, size - 7 + x, Math.Max(Math.Abs(x), Math.Abs(y)) != 1);
                }
            }
        }

        for (int k = 0; k < 9; k++)
        {
            (set[8, k], set[k, 8]) = (true, true);
            if (k < 8)
            {
                (set[8, size - 1 - k], set[size - 1 - k, 8]) = (true, true);
            }
        }
    }

    // The code under a mask, with its format: the correction level L and the mask, protected by a BCH code.
    private static bool[,] Masked(bool[,] dark, bool[,] set, int mask)
    {
        int size = dark.GetLength(0);
        var masked = (bool[,])dark.Clone();
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                masked[y, x] ^= !set[y, x] && mask switch
                {
                    0 => (x + y) % 2 == 0, 1 => y % 2 == 0, 2 => x % 3 == 0, 3 => (x + y) % 3 == 0, 4 => (x / 3 + y / 2) % 2 == 0,
                    5 => x * y % 2 + x * y % 3 == 0, 6 => (x * y % 2 + x * y % 3) % 2 == 0, _ => ((x + y) % 2 + x * y % 3) % 2 == 0,
                };
            }
        }

        int format = 1 << 3 | mask, rest = format;
        for (int k = 0; k < 10; k++)
        {
            rest = rest << 1 ^ (rest >> 9) * 0x537;
        }

        int bits = (format << 10 | rest) ^ 0x5412;
        for (int k = 0; k < 15; k++)
        {
            bool on = (bits >> k & 1) == 1;
            // Beside the finder at the top left, and again beside the other two.
            if (k < 6)
            {
                masked[k, 8] = on;
            }
            else if (k < 8)
            {
                masked[k + 1, 8] = on;
            }
            else
            {
                masked[8, k == 8 ? 7 : 14 - k] = on;
            }

            if (k < 8)
            {
                masked[8, size - 1 - k] = on;
            }
            else
            {
                masked[size - 15 + k, 8] = on;
            }
        }

        masked[size - 8, 8] = true;                                            // always dark
        return masked;
    }

    // How easily a pattern is mistaken: runs of one tone, blocks of one, rows that look like a finder, and more of one tone than
    // of the other.
    private static int Penalty(bool[,] dark)
    {
        int size = dark.GetLength(0), penalty = 0, count = 0;
        ReadOnlySpan<bool> finder = [true, false, true, true, true, false, true, false, false, false, false];
        for (int way = 0; way < 2; way++)
        {
            bool At(int line, int k) => way == 0 ? dark[line, k] : dark[k, line];
            for (int line = 0; line < size; line++)
            {
                for (int k = 0, run = 0; k < size; k++)
                {
                    run = k > 0 && At(line, k) == At(line, k - 1) ? run + 1 : 1;
                    penalty += run == 5 ? 3 : run > 5 ? 1 : 0;
                }

                for (int k = 0; k + finder.Length <= size; k++)
                {
                    bool same = true, back = true;
                    for (int j = 0; j < finder.Length; j++)
                    {
                        same &= At(line, k + j) == finder[j];
                        back &= At(line, k + j) == finder[^(j + 1)];
                    }

                    penalty += (same ? 40 : 0) + (back ? 40 : 0);
                }
            }
        }

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                count += dark[y, x] ? 1 : 0;
                penalty += y > 0 && x > 0 && dark[y, x] == dark[y - 1, x] && dark[y, x] == dark[y, x - 1] && dark[y, x] == dark[y - 1, x - 1] ? 3 : 0;
            }
        }

        return penalty + 10 * (Math.Abs(20 * count - 10 * size * size) / (size * size));
    }
}
