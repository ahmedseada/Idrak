// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// IDRAK_VULKAN_PIPELINE_STATS (diagnostics): where the device lists VK_KHR_pipeline_executable_properties, every
// pipeline is built with its statistics kept, and once built they are read and written: to the profile file
// (IDRAK_VULKAN_PROFILE: "pipeline stats" lines) where one is written, else to the error output ("idrak pipeline stats"
// lines). Each statistic as the driver names it (registers, workgroup memory, scratch, occupancy and the like: what a
// driver reports is its own), for each of the pipeline's executables. Unset, nothing changes: the extension is not
// enabled and no pipeline is built differently.
internal sealed unsafe partial class VulkanBackend
{
    // Whether pipelines keep their statistics here (set at device creation) and the two functions that read them.
    private bool _pipelineStats;
    private delegate* unmanaged<IntPtr, VkPipelineInfo*, uint*, VkPipelineExecutableProperties*, int> _executableProperties;
    private delegate* unmanaged<IntPtr, VkPipelineExecutableInfo*, uint*, VkPipelineExecutableStatistic*, int> _executableStatistics;

    /// <summary>Whether IDRAK_VULKAN_PIPELINE_STATS asks for pipelines' statistics (any value but empty, 0 or false).</summary>
    internal static bool PipelineStatsRequested() =>
        Environment.GetEnvironmentVariable("IDRAK_VULKAN_PIPELINE_STATS") is { Length: > 0 } value && value is not ("0" or "false");

    // The statistics functions, once the device is made with the extension (`enabled`).
    private void UsePipelineStats(bool enabled)
    {
        if (!enabled)
        {
            return;
        }

        fixed (byte* properties = "vkGetPipelineExecutablePropertiesKHR\0"u8)
        fixed (byte* statistics = "vkGetPipelineExecutableStatisticsKHR\0"u8)
        {
            _executableProperties = (delegate* unmanaged<IntPtr, VkPipelineInfo*, uint*, VkPipelineExecutableProperties*, int>)vkGetDeviceProcAddr(_device, properties);
            _executableStatistics = (delegate* unmanaged<IntPtr, VkPipelineExecutableInfo*, uint*, VkPipelineExecutableStatistic*, int>)vkGetDeviceProcAddr(_device, statistics);
        }

        _pipelineStats = _executableProperties != null && _executableStatistics != null;
    }

    // The flags a pipeline is built with for its statistics (0 where they are not asked for).
    private uint PipelineStatsFlags => _pipelineStats ? PipelineCreateCaptureStatistics : 0;

    // Reads a built pipeline's statistics and writes them (see the file's header); nothing where they are not asked for.
    private void ReportPipelineStats(VulkanKernel kernel, ulong pipeline)
    {
        if (!_pipelineStats)
        {
            return;
        }

        var info = new VkPipelineInfo { SType = StructurePipelineInfo, Pipeline = pipeline };
        uint count = 0;
        if (_executableProperties(_device, &info, &count, null) != Success || count == 0)
        {
            return;
        }

        var executables = new VkPipelineExecutableProperties[count];
        for (int i = 0; i < executables.Length; i++)
        {
            executables[i].SType = StructurePipelineExecutableProperties;
        }

        fixed (VkPipelineExecutableProperties* each = executables)
        {
            if (_executableProperties(_device, &info, &count, each) is not (Success or Incomplete))
            {
                return;
            }
        }

        var line = new StringBuilder();
        for (uint e = 0; e < count; e++)
        {
            var query = new VkPipelineExecutableInfo { SType = StructurePipelineExecutableInfo, Pipeline = pipeline, ExecutableIndex = e };
            uint stats = 0;
            if (_executableStatistics(_device, &query, &stats, null) != Success || stats == 0)
            {
                continue;
            }

            var values = new VkPipelineExecutableStatistic[stats];
            for (int i = 0; i < values.Length; i++)
            {
                values[i].SType = StructurePipelineExecutableStatistic;
            }

            fixed (VkPipelineExecutableStatistic* each = values)
            {
                if (_executableStatistics(_device, &query, &stats, each) is not (Success or Incomplete))
                {
                    continue;
                }

                fixed (VkPipelineExecutableProperties* executable = &executables[e])
                {
                    line.Append(line.Length > 0 ? "; " : "").Append(Text(executable->Name)).Append(':');
                }

                for (int i = 0; i < stats; i++)
                {
                    var s = &each[i];
                    string value = s->Format switch
                    {
                        StatisticBool32 => (s->Value & 0xFFFFFFFF) != 0 ? "true" : "false",
                        StatisticInt64 => ((long)s->Value).ToString(CultureInfo.InvariantCulture),
                        StatisticFloat64 => BitConverter.UInt64BitsToDouble(s->Value).ToString("0.###", CultureInfo.InvariantCulture),
                        _ => s->Value.ToString(CultureInfo.InvariantCulture),
                    };
                    line.Append(' ').Append(Text(s->Name)).Append('=').Append(value);
                }
            }
        }

        if (line.Length == 0)
        {
            return;
        }

        if (s_profileFile is not null)
        {
            ProfileLine(string.Create(CultureInfo.InvariantCulture, $"pipeline stats\t{kernel.Name}\t{line}"));
        }
        else
        {
            Console.Error.WriteLine($"idrak pipeline stats {Name} {kernel.Name}: {line}");
        }

        // A driver's name as it writes it (nul-terminated ASCII in a fixed field).
        static string Text(byte* text)
        {
            int length = 0;
            while (length < 256 && text[length] != 0)
            {
                length++;
            }

            return Encoding.ASCII.GetString(text, length).Replace(' ', '_');
        }
    }
}
