// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;

namespace Idrak.Cli.Shared;

/// <summary>
/// Concept pages for <c>idrak help topics</c> and <c>idrak help TOPIC</c>: devices, formats, models, plugins,
/// config, env and exit codes. The choices a page lists are read from the libraries' own names and the tool's families.
/// </summary>
internal static class HelpTopics
{
    /// <summary>The topics, in listing order, with one line each.</summary>
    public static IReadOnlyList<(string Name, string Summary)> All { get; } =
    [
        ("devices", "Device names, the default device, backends and what each device reports"),
        ("formats", "KV cache, checkpoint, dataset and tool-call formats"),
        ("models", "Model names (hub ids, folders, GGUF, .ikm, aliases) and the supported families"),
        ("plugins", "Loading plug-in assemblies, and what their plug-ins provide"),
        ("config", "The config file, its keys and profiles"),
        ("env", "Every environment variable Idrak reads"),
        ("exit-codes", "What the tool's exit codes mean"),
        ("arabic", "Messages in Arabic (--lang ar) and how they are shown right to left in a terminal"),
        ("audio", "Sound files, speech recognition and synthesis, voices: the commands"),
        ("reinforcement", "Reinforcement learning: idrak reinforce (language models, classic environments, DQN)"),
    ];

    /// <summary>The topic names.</summary>
    public static IEnumerable<string> Names => All.Select(t => t.Name);

    /// <summary>The page of <paramref name="name"/> (also "exit codes", "exitcodes", "environment"), or null.</summary>
    public static string? Page(string name) => PageText(name) is { } text ? text.TrimEnd('\n') + "\n" : null;

    private static string? PageText(string name) => name.ToLowerInvariant().Replace(' ', '-') switch
    {
        "topics" => Index(),
        "devices" => Devices,
        "formats" => Formats(),
        "models" => Models(),
        "plugins" or "plug-ins" => Plugins,
        "config" => Config,
        "env" or "environment" => "idrak help env: every environment variable Idrak reads\n" + EnvironmentVariables.Reference(),
        "exit-codes" or "exitcodes" => ExitCodesPage,
        "arabic" or "lang" or "language" or "rtl" => Arabic,
        "audio" or "speech" or "sound" => Audio(),
        "reinforcement" or "rl" => Reinforcement(),
        _ => null,
    };

    private static string Index()
    {
        var text = new StringBuilder("idrak help TOPIC: concept pages\n\n");
        int width = All.Max(t => t.Name.Length);
        foreach (var (name, summary) in All)
        {
            text.Append("  ").Append(name.PadRight(width)).Append("  ").Append(summary).Append('\n');
        }

        return text.Append("\nExample: idrak help devices\n").ToString();
    }

    private const string Devices = """
        idrak help devices

        A device is where tensors live and their math runs: cpu, cuda:N, vulkan:N or hip:N. -d/--device NAME
        chooses it for a command; the config's "device" gives a default; otherwise the
        default device is the one whose saved proof runs a model step's work fastest, the CPU among them (devices
        within 3 % re-timed head to head), else the CPU (no proof recorded, or IDRAK_DEVICE_PROOF=off).

        Devices a backend can drive but does not list (a software Vulkan driver, a GPU another backend already
        drives) are reached by name only. Vulkan devices are numbered by what they report (discrete, integrated,
        virtual, CPU, each by UUID), so vulkan:N names the same GPU in every run.

        Each device reports its memory, compute units, subgroup (warp, wavefront) size, matrix units and the kernel
        width chosen from its limits; nothing is chosen by a card's or vendor's name. Kernel choices that limits do
        not decide are measured on the device the first time and kept in the cache (IDRAK_AUTOTUNE=0: formulas only).

        Commands: idrak devices, idrak doctor, idrak bench, idrak report.
        Variables: IDRAK_DISABLE_CUDA, IDRAK_DISABLE_VULKAN, IDRAK_DISABLE_HIP, VK_ICD_FILENAMES (idrak help env).
        """;

    private static string Formats()
    {
        var text = new StringBuilder($$"""
            idrak help formats

            KV cache formats (-k/--kv) store the attention cache. Checkpoint formats read and write
            weights (safetensors, GGUF, ...); dataset file formats read rows (Parquet, JSON Lines, CSV, ...); tool-call
            formats parse the calls a model writes, detected from its chat template.

            KV cache formats: auto, {{string.Join(", ", Idrak.Abstraction.Generation.KeyValueLayouts.BuiltIns.Select(l => l.Name))}}
            Checkpoint formats: {{string.Join(", ", CheckpointFormatNames())}}
            Dataset file formats: {{string.Join(", ", Idrak.Data.DataFiles.Formats.Select(f => $"{f.Name} ({string.Join(" ", f.Extensions)})"))}}
            Tool-call formats: {{string.Join(", ", Idrak.Text.Plugins.BuiltInFamilies.All.ToolCallFormats.Select(f => f.Name).Distinct())}}

            Commands: idrak inspect.
            """);
        return text.ToString();
    }

    private static string Audio()
    {
        return $$$"""
            idrak help audio

            Sound files are decoded and written in C#, with no outside program: WAV, FLAC and MP3 (MP2 read too) are
            built in. Speech models are families, never the library's: Idrak.Audio.Plugins has Whisper, VITS with uroman's
            Arabic romanizer, OpenVoice, IdrakAudio, and the espeak-ng phonemizer, which runs the espeak-ng program the
            user installs. A model is read by the family that states its config.json's architecture; a model whose family
            is not there is refused with "not registered" (an audio-language family of an outside package comes with -P).

              idrak transcribe MODEL AUDIO...       speech to text: text, JSON, SRT or WebVTT
              idrak speak MODEL TEXT -o OUT         text to speech, in a speaker or an installed voice (--voice)
              idrak voice add NAME --from CLIPS     install a person's voice, with their consent (voice list, show, ...)
              idrak data audio FILES -o DIR         convert, resample and split into a folder with manifest.jsonl
              idrak data mel FILES -o DIR           a model's log-mel input features as .npy
              idrak audio process IN -o OUT --pipeline P   sound through an audio pipeline, to hear what it does
              idrak audio processors                the processors a pipeline names, live or whole recording, options

            An audio pipeline names processors in order: "highpass=80, dehum=50, denoise=1.5 quantile=0.2, normalize=-20".
            transcribe --audio-clean (IDRAK_AUDIO_CLEAN) and speak --audio-clean run one; --clean on pretrain, voice train
            and data audio takes one too (a comma list of the cleaning stages alone keeps --clean-settings). --live takes
            only live processors: a whole-recording one is refused, naming its live alternative.

            The library's, and the families the tool hands over (Idrak.Audio.Plugins'):
              audio processors: {{{string.Join(", ", Idrak.Audio.Abstractions.AudioProcessors.Names)}}}, and rnnoise (Idrak.Audio.Plugins)
              cleaning stages (--clean): {{{string.Join(", ", Idrak.Audio.Abstractions.AudioCleaners.Names)}}}
              codecs (read): {{{string.Join(", ", Idrak.Audio.Abstractions.AudioCodecs.Library.Select(c => c.Name))}}} ({{{string.Join(" ", Idrak.Audio.Abstractions.AudioCodecs.Library.SelectMany(c => c.Extensions))}}})
              encoders (write): {{{string.Join(", ", Idrak.Audio.Abstractions.AudioEncoders.Library.Select(e => e.Name))}}} ({{{string.Join(" ", Idrak.Audio.Abstractions.AudioEncoders.Library.Select(e => e.Extension))}}})
              feature extractors: {{{string.Join(", ", Idrak.Audio.Abstractions.AudioFeatureExtractors.Names)}}}
              speech recognition families: {{{string.Join(", ", Idrak.Audio.Plugins.BuiltInAudioFamilies.Speech.Select(f => f.Name))}}}
              speech synthesis families: {{{string.Join(", ", Idrak.Audio.Plugins.BuiltInAudioFamilies.Synthesis.Select(f => f.Name))}}}
              vocoders: {{{string.Join(", ", Idrak.Audio.Abstractions.Vocoders.Names)}}} (HiFi-GAN from its folder)
              voice converter families: {{{string.Join(", ", Idrak.Audio.Plugins.BuiltInAudioFamilies.VoiceConverters.Select(f => f.Name))}}}
              splitters (data audio --split): {{{string.Join(", ", Idrak.Audio.Abstractions.AudioSplitters.Names)}}}
              live commit policies (transcribe --live --commit): {{{string.Join(", ", Idrak.Audio.Abstractions.LiveCommitPolicies.Names)}}}
              captures (transcribe --live --capture): {{{string.Join(", ", Idrak.Audio.Abstractions.AudioCaptures.Library.Select(c => c.Name))}}}

            Installed voices live in {{{Idrak.Audio.FolderVoiceStore.DefaultRoot}}} (IDRAK_VOICES; --voices DIR for one command).
            A voice is a person's likeness: voice add records their consent, voice show prints it; the library cannot
            verify it. The library plays no sound: open what speak writes in any player.
            Variables: IDRAK_VOICES, IDRAK_STFT_PATH, IDRAK_AUDIO_CLEAN, IDRAK_CACHE (idrak help env).
            """;
    }

    private static string Reinforcement()
    {
        return $$$"""
            idrak help reinforcement

            A language model's adapters learn from what the model does: each iteration plays episodes in an environment
            with the model's own sampled replies, scores them with a reward, estimates each episode's advantage (against
            the others of its group: the same situation played again) and updates the adapters with a policy loss. The
            general part (rollouts, advantages, losses, the trainer, checkpoints) is Idrak.Reinforcement; the language-model
            policy, the prompts environment and the text rewards are Idrak.Text's; environments several apps use (coding)
            are Idrak.Reinforcement.Plugins'. A name that is none of these is refused with "not registered".

            An environment whose observations are numbers (the classic environments: bandit, cartpole, pendulum and
            mountain-car) needs no model: idrak reinforce builds a small network from --hidden, --activation and
            --value-head and trains it on-policy (ppo, reinforce, grpo: a categorical policy for discrete actions, a
            Gaussian one for a box) or off-policy (dqn: a Q-network with a target network and a replay buffer, discrete
            actions only). DIR receives the policy or the Q-network and idrak-reinforce.json, its settings.

              idrak reinforce --list                  the names a run takes (environments, rewards, losses, ...)
              idrak reinforce MODEL --env prompts --data FILE --reward exact -o DIR
                                                      prompts with references, the reply scored by a reward expression
              idrak reinforce MODEL --env coding --suite DIR -o DIR
                                                      coding tasks: the model works with the coding tools in a sandbox,
                                                      rewarded by the hidden tests
              idrak reinforce MODEL ... --teacher BIG    a teacher's distributions on the model's own replies beside the reward
              idrak reinforce MODEL --algorithm distill --teacher BIG --data FILE -o DIR
              idrak distill --teacher BIG --student MODEL --data FILE --on-policy -o DIR
                                                      on-policy distillation alone (Agarwal et al. 2024); on a
                                                      cluster each rank samples its shards' prompts (--shards)
              idrak reinforce --env cartpole --algorithm ppo --iterations 50 -o runs/cartpole
                                                      PPO on CartPole: a categorical policy of 64, 64 tanh with a value head
              idrak reinforce --env cartpole --algorithm dqn --steps 50000 -o runs/cartpole-dqn
                                                      DQN on CartPole (IDRAK_RL_DQN_* for its settings)
              idrak reinforce --env pendulum --algorithm ppo -o runs/pendulum
                                                      a Gaussian policy for a box of actions (dqn refuses a box)
              idrak cluster sim --topology FILE -- reinforce MODEL ... -o DIR
                                                      on a simulated cluster: each rank plays its shards' episodes (--shards,
                                                      --spread), rank 0 writes the adapter, checkpoints and log (--cluster
                                                      FILE: one rank of a real cluster)
              idrak cluster sim --topology FILE --dashboard -- reinforce MODEL ... -o DIR
                                                      steered from the cluster dashboard (idrak cluster ui starts runs too):
                                                      paused, resumed and stopped at an iteration, every rank at the same one;
                                                      its iterations, rewards and pass rate shown from DIR/log.jsonl

            idrak reinforce --list names the environments, rewards, policy and Q-learning losses, advantage estimators,
            command sandboxes, teacher divergences, pair sources and preference losses.

            A run is reproducible from its seed (--seed, IDRAK_RL_SEED) on every device and thread count; it writes
            checkpoints into DIR/checkpoints and goes on from the latest with --resume. A coding episode runs the model's
            commands on this machine: the process sandbox limits the programs, time, output and memory; container
            (Docker or Podman, IDRAK_SANDBOX=container with an image of your own) isolates them.
            Variables: IDRAK_RL_* (every run setting; the command line wins), IDRAK_RL_DQN_* (dqn's), IDRAK_SANDBOX_*
            (idrak help env).
            """;
    }

    // The checkpoint formats a model is read in, in the order a path is offered to them (as the model cache asks them).
    private static IEnumerable<string> CheckpointFormatNames() =>
        [new Idrak.Models.GgufCheckpointFormat(null).Name, new Idrak.Models.PyTorchCheckpointFormat().Name, Idrak.Models.SafeTensorsCheckpointFormat.Format.Name];

    private static string Models()
    {
        return $$$"""
            idrak help models

            A model argument is, everywhere: a Hugging Face id (Qwen/Qwen3-0.6B), a local folder (config.json and
            safetensors), a GGUF file, a .ikm model package, or an alias from the config
            ("aliases": {"qwen": {"model": "Qwen/Qwen3-0.6B"}}). Hub models are downloaded into the cache once
            (idrak pull) and found there afterwards; -k/--kv chooses the KV cache format, --context the context length.

            Families (config.json "architectures"): {{{string.Join(", ", Idrak.Text.Plugins.BuiltInFamilies.All.Families.SelectMany(f => f.Names))}}}
            GGUF architectures (general.architecture): {{{string.Join(", ", Idrak.Text.Plugins.BuiltInFamilies.All.GgufArchitectures.SelectMany(a => a.Names))}}}
            RoPE scalings (rope_scaling's type): {{{string.Join(", ", Idrak.Abstraction.Generation.RopeScalings.All.SelectMany(s => s.Names))}}}

            Commands: idrak pull, list, show, memory, chat, run, serve, alias set.
            Variables: HF_TOKEN, HF_HOME, HF_ENDPOINT, IDRAK_CACHE (idrak help env).
            """;
    }

    private const string Plugins = """
        idrak help plugins

        -P/--plugin PATH (repeatable), or the config's "plugins" list, loads an assembly before the command runs. The
        assembly names its plug-ins with [assembly: IdrakPlugin(typeof(X))] (X an IIdrakPlugin, Idrak.Abstraction.Plugins),
        and each lists what it provides: implementations of the contracts the commands use. A command walks what every
        plug-in provides in order (the -P assemblies in the order given, then Idrak's own optional packages) and takes the
        first item of the contract it needs. Model families (a family list, IFamilyProvider: text, vision-language,
        encoder, encoder-decoder and GGUF families; speech, synthesis, voice converter, audio-language and image model
        families) and environment kinds come before the tool's own: a checkpoint is read by the first family that states
        its name, --env NAME takes the first kind of that name, and a name none states is not registered.

        Idrak's own optional packages, which the tool does not reference, are found where the host references them or
        they lie next to the tool: Idrak.Onnx.Runtime (ONNX Runtime, which idrak onnx check compares with).

        Commands: idrak onnx check, idrak new plugin.
        """;

    private const string Arabic = """
        idrak help arabic

        --lang ar (or the config's "lang", or IDRAK_LANG=ar) prints the tool's messages in Arabic: idrak help (titles,
        command summaries, the common options), usage errors, doctor, devices, questions and the chat's own lines.
        The rest of a command's help stays English. JSON, CSV and Markdown output are never translated, so scripts
        read the same keys and values in every language.

        Most terminals show characters left to right in the order they arrive: Windows' console host (cmd and
        PowerShell windows), Windows Terminal, VS Code's terminal, xterm, kitty, Alacritty, WezTerm, foot and iTerm2.
        For them the tool shapes Arabic (each letter in its joined form, lam-alef as one ligature) and reorders every
        line by the Unicode Bidirectional Algorithm, so it reads right to left while English words, numbers and paths
        inside it keep their order. Terminals that do this themselves get the text as it is: GNOME Terminal and other
        VTE terminals (0.58 and later), Konsole, mlterm, mintty (Git Bash) and macOS Terminal. Output to a file or a
        pipe is never reordered.

        --lang-render (the config's "lang-render", IDRAK_LANG_RENDER) overrides the choice:
          auto          reorder unless the terminal does it itself or the output is not a terminal (the default)
          visual        always shape and reorder (for a terminal the tool does not recognize)
          visual-right  as visual, and lines that read right to left end at the right edge of the terminal
          logical       never: the text as stored (for a terminal that applies the algorithm itself)

        Check: idrak help --lang ar should show the title line as "idrak" followed by Arabic that reads right to left
        with joined letters. Letters apart or words in reverse order: try --lang-render visual (or logical if the text
        was right before); boxes instead of letters: choose a terminal font with Arabic (Cascadia Code, Courier New,
        DejaVu Sans Mono). The Windows console host needs such a font in the window's properties.

        Examples:
          idrak help --lang ar
          idrak doctor --lang ar --lang-render visual
          idrak config set lang ar
        """;

    private const string Config = """
        idrak help config

        The config file (--config, IDRAK_CONFIG, or ~/.idrak/config.json) gives defaults; options on the command line
        win. Keys: "device", "cache", "plugins" (a list of paths), "aliases" (NAME: {"model", "kv"}),
        "lang" (en or ar) and "lang-render" (auto, visual, visual-right or logical; idrak help arabic),
        "tokens" (written by idrak login; never printed), "profile" (the profile in use) and "profiles"
        (NAME: {keys...}): a profile's keys are read before the top-level ones, so one file serves a phone and a
        desktop. IDRAK_CONFIG_PROFILE chooses the profile for one shell.

        Commands: idrak init, idrak config get/set/unset/list (--config-profile NAME), idrak alias set, idrak login.
        """;

    private const string ExitCodesPage = """
        idrak help exit-codes

          0  success
          1  the operation failed (the message says why and what to do next; IDRAK_TRACE=1 adds the stack);
             idrak doctor: a check failed; idrak report --tests: a test failed
          2  a usage error: an unknown command or option, a missing argument, or a question with no terminal to
             ask on (add --yes)
          3  not available here: the command needs what the process it runs in does not allow (another program, a
             network listener, the console's keyboard), as in an app that runs the commands itself
        130  stopped by the process it runs in (an app's Stop)

        Ctrl+C stops long commands cleanly (a second Ctrl+C ends at once).
        """;
}
