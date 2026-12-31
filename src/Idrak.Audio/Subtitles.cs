// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Audio;

/// <summary>
/// How much of a transcription one subtitle shows: a segment with its words' times (<see cref="TranscriptSegment.Words"/>)
/// is cut between words so that no cue is over a limit, each cue timed by its own words. 0 is no limit; with none a segment
/// is one cue.
/// </summary>
public sealed record SubtitleOptions
{
    /// <summary>The words of a cue at most (1: a cue a word); 0: any number.</summary>
    public int MaxWords { get; init; }

    /// <summary>The characters of a cue at most, the spaces between its words counted (a longer word is a cue alone); 0: any number.</summary>
    public int MaxCharacters { get; init; }

    /// <summary>The seconds from a cue's first word to the end of its last at most (a longer word is a cue alone); 0: any length.</summary>
    public double MaxSeconds { get; init; }

    /// <summary>Whether a limit is set, so the words' times are needed.</summary>
    public bool ByWords => MaxWords > 0 || MaxCharacters > 0 || MaxSeconds > 0;
}

/// <summary>A transcription's segments as subtitles: SubRip (.srt) or WebVTT (.vtt); segments without text are left out.</summary>
public static class Subtitles
{
    /// <summary>SubRip: numbered cues, times as HH:MM:SS,mmm.</summary>
    public static string Srt(Transcription transcription) => Render(transcription, vtt: false);

    /// <summary>WebVTT: a WEBVTT header, times as HH:MM:SS.mmm.</summary>
    public static string Vtt(Transcription transcription) => Render(transcription, vtt: true);

    /// <summary>The segments as SubRip (numbered cues, HH:MM:SS,mmm) or WebVTT (a WEBVTT header, HH:MM:SS.mmm); segments without text are left out.</summary>
    public static string Render(Transcription transcription, bool vtt) => Render(transcription, vtt, new SubtitleOptions());

    /// <summary><see cref="Render(Transcription, bool)"/> with each segment cut into cues within the limits of <paramref name="options"/>, by its words' times.</summary>
    /// <exception cref="ArgumentException">A limit is set and a segment has no word times: transcribe with <see cref="TranscriptionOptions.WordTimes"/>.</exception>
    public static string Render(Transcription transcription, bool vtt, SubtitleOptions options)
    {
        ArgumentNullException.ThrowIfNull(transcription);
        ArgumentNullException.ThrowIfNull(options);
        var text = new StringBuilder(vtt ? "WEBVTT\n\n" : "");
        int cue = 0;
        foreach (var segment in transcription.Segments)
        {
            string words = segment.Text.Trim();
            if (words.Length == 0)
            {
                continue;
            }

            if (!options.ByWords)
            {
                Cue(segment.Start, segment.End, words);
                continue;
            }

            if (segment.Words is not { } timed)
            {
                throw new ArgumentException($"The segment at {Timestamp(segment.Start, vtt)} has no word times to cut its subtitles by: transcribe with TranscriptionOptions.WordTimes.", nameof(transcription));
            }

            for (int first = 0, next; first < timed.Count; first = next)
            {
                next = first + 1;
                int length = timed[first].Text.Length;
                while (next < timed.Count && (options.MaxWords <= 0 || next - first < options.MaxWords)
                    && (options.MaxCharacters <= 0 || length + 1 + timed[next].Text.Length <= options.MaxCharacters)
                    && (options.MaxSeconds <= 0 || timed[next].End - timed[first].Start <= options.MaxSeconds))
                {
                    length += 1 + timed[next++].Text.Length;
                }

                Cue(timed[first].Start, timed[next - 1].End, string.Join(' ', timed.Skip(first).Take(next - first).Select(w => w.Text)));
            }
        }

        return text.ToString();

        void Cue(double start, double end, string words)
        {
            if (!vtt)
            {
                text.Append(++cue).Append('\n');
            }

            text.Append(Timestamp(start, vtt)).Append(" --> ").Append(Timestamp(Math.Max(start, end), vtt)).Append('\n').Append(words).Append("\n\n");
        }
    }

    /// <summary><paramref name="seconds"/> as HH:MM:SS,mmm (SubRip) or HH:MM:SS.mmm (WebVTT); never below zero.</summary>
    public static string Timestamp(double seconds, bool vtt)
    {
        long ms = (long)Math.Round(Math.Max(0, seconds) * 1000);
        return string.Create(CultureInfo.InvariantCulture, $"{ms / 3_600_000:00}:{ms / 60_000 % 60:00}:{ms / 1000 % 60:00}{(vtt ? '.' : ',')}{ms % 1000:000}");
    }
}
