// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Audio.Plugins;
using Idrak.Audio.Plugins.IdrakAudio;
using Idrak.Audio.Plugins.RnNoise;
using Idrak.Audio.Plugins.Vits;
using Idrak.Maui;
using Idrak.Maui.Abstractions;
using Idrak.Vision.Plugins;
using Microsoft.Extensions.DependencyInjection;

namespace Idrak.Mobile;

/// <summary>
/// The app's start: its fonts, the library first (<c>UseIdrak</c>, before any device or download: the features, the
/// navigation host with the bottom bar or the rail, the theme's services), its options handing over the model families it
/// shows, RNNoise and its own Self-test feature.
/// </summary>
public static class MauiProgram
{
    /// <summary>Builds the app.</summary>
    public static MauiApp CreateMauiApp()
    {
        var builder = MauiApp.CreateBuilder();
        builder.UseMauiApp<App>()
            .ConfigureFonts(fonts =>
            {
                // The design's fonts (Resources/Fonts, SIL OFL 1.1), under the aliases Idrak.Maui's styles name.
                fonts.AddFont("Inter-Regular.otf", "Inter");
                fonts.AddFont("Inter-Medium.otf", "InterMedium");
                fonts.AddFont("Inter-SemiBold.otf", "InterSemiBold");
                fonts.AddFont("Inter-Bold.otf", "InterBold");
                fonts.AddFont("Inter-ExtraBold.otf", "InterExtraBold");
                fonts.AddFont("JetBrainsMono-Regular.ttf", "JetBrainsMono");
                fonts.AddFont("JetBrainsMono-Bold.ttf", "JetBrainsMonoBold");
                fonts.AddFont("IBMPlexSansArabic-SemiBold.ttf", "IbmPlexArabicSemiBold");
            })
            .UseIdrak(options =>
            {
                // The app's defaults; what the user saves in the settings page is applied over them.
                options.Theme = IdrakThemeChoice.System;

                // The animated splash over the host page while the app starts (the library's is off unless an app asks: it
                // is Idrak's own mark and name); the settings' splash length chooses how much of it plays.
                options.ShowSplash = true;

                // The small models the Models page offers to tap: the app's own list (the library suggests none). The last
                // is the smallest Qwen-VL, a vision-language model the OCR lab reads with (the lab measures whether it fits
                // this phone before loading it, and refuses it with the limit named when it does not).
                options.SuggestedModels = ["Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf", "Qwen/Qwen2-VL-2B-Instruct"];

                // The model families the app shows, handed over (the library has none: a model of another family is
                // refused as not registered). The Chat lab's text families (Qwen, Llama, Gemma, Mistral and the rest of
                // Idrak.Text.Plugins') come with the OCR lab's vision-language ones (Gemma 3 vision, Qwen2-VL and
                // Qwen2.5-VL, LLaVA). The Transcribe lab reads Whisper and IdrakAudio; the Speak lab IdrakAudio and VITS
                // without a phonemizer (a checkpoint that reads phonemes is listed with that reason: the espeak-ng
                // phonemizer runs a program, which an app cannot).
                options.ModelFamilies = BuiltInVisionFamilies.All;
                options.SpeechFamilies = BuiltInAudioFamilies.Speech;
                options.SynthesisFamilies = [new IdrakAudioSynthesisFamily(), new VitsSpeechFamily { Phonemizers = [] }];

                // RNNoise, a live cleaning step for the Transcribe lab's pipeline setting (rnnoise model=PATH, its model
                // file kept on the phone), asked before the library's processors.
                options.AudioProcessors = [RnNoisePlugin.Processor];

                // The app's own features, beside the library's.
                options.Features = AppFeatures.All;
            });

        builder.Services.AddSingleton(new OcrLabOptions());

        // The Terminal page runs the idrak commands in the app's own process (Idrak.Cli.Commands): one runner for the app (one
        // command at a time), allowing what the Terminal's setting allows (other programs and a network listener on a desktop
        // by default, nothing on a phone), read at each command; never console input (the page is the shell).
        builder.Services.AddSingleton<ICommandRunner>(sp =>
        {
            var options = sp.GetRequiredService<IdrakMauiOptions>();
            return new IdrakCommandRunner(allows: () => options.TerminalAllowInEffect);
        });

        return builder.Build();
    }
}
