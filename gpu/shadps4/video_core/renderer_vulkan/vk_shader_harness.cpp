// SPDX-License-Identifier: GPL-2.0-or-later
#include "video_core/renderer_vulkan/vk_shader_harness.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <utility>

#include "common/logging/log.h"
#include "video_core/renderer_vulkan/vk_checkpoints.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include <fmt/format.h>
#include <vk_mem_alloc.h>

namespace Vulkan {
namespace {

/// All bindings of one draw together never exceed this in the mutation/capture passes.
constexpr u64 MaxHarnessBytes = 64u << 20;

/// The mutation patterns, cycled over the batches: zeros, all-ones, a float max, a negative,
/// then a seeded LCG filling the whole range with arbitrary words.
constexpr u32 NumPatterns = 5;

void FillPattern(u32 pattern, u32 seed, u32 bytes, u8* out) {
    switch (pattern) {
    case 0:
        std::memset(out, 0, bytes);
        break;
    case 1:
        std::memset(out, 0xFF, bytes);
        break;
    case 2: {
        // 7F7F... : large positive values for every 32-bit lane.
        for (u32 i = 0; i + 4 <= bytes; i += 4) {
            const u32 value = 0x7F7FFFFFu;
            std::memcpy(out + i, &value, 4);
        }
        break;
    }
    case 3: {
        for (u32 i = 0; i + 4 <= bytes; i += 4) {
            const u32 value = 0x80000001u; // negative, non-NaN
            std::memcpy(out + i, &value, 4);
        }
        break;
    }
    default: {
        u32 state = seed * 747796405u + 2891336453u;
        for (u32 i = 0; i + 4 <= bytes; i += 4) {
            state = state * 1664525u + 1013904223u;
            std::memcpy(out + i, &state, 4);
        }
        break;
    }
    }
}

struct MutationRange {
    vk::Buffer buffer;
    u64 offset;
    u64 size;
    u64 backup_offset;
};

struct CaptureRange {
    vk::Buffer buffer;
    u64 offset;
    u64 size;
    u64 staging_offset;
};

} // namespace

ShaderHarness* ShaderHarness::Get() {
    static ShaderHarness* const instance = []() -> ShaderHarness* {
        const char* value = std::getenv("BB_SHADER_HARNESS");
        if (value == nullptr || value[0] == '\0') {
            return nullptr;
        }
        auto* harness = new ShaderHarness;
        harness->target = std::strtoull(value, nullptr, 16);
        const char* batches = std::getenv("BB_SHADER_HARNESS_BATCHES");
        harness->batches =
            batches != nullptr ? u32(std::max(1L, std::strtol(batches, nullptr, 10))) : 16u;
        const char* dispatches = std::getenv("BB_SHADER_HARNESS_DISPATCHES");
        harness->dispatches =
            dispatches != nullptr ? u32(std::max(1L, std::strtol(dispatches, nullptr, 10))) : 64u;
        const char* mutate = std::getenv("BB_SHADER_HARNESS_MUTATE");
        harness->mutations = mutate != nullptr && mutate[0] == '1';
        const char* capture = std::getenv("BB_SHADER_HARNESS_CAPTURE");
        harness->capture = capture != nullptr && capture[0] == '1';
        std::printf("GPU: shader harness on %016llx: %u batches of %u extra dispatches%s%s\n",
                    static_cast<unsigned long long>(harness->target), harness->batches,
                    harness->dispatches, harness->mutations ? ", mutations" : "",
                    harness->capture ? ", capture" : "");
        std::fflush(stdout);
        return harness;
    }();
    return instance;
}

void ShaderHarness::InitDevice(const Instance& instance) {
    if (device_ready) {
        return;
    }
    device_ready = true;
    device = instance.GetDevice();
    timestamp_period = instance.GetPhysicalDevice().getProperties().limits.timestampPeriod;
    const vk::QueryPoolCreateInfo query_info{
        .queryType = vk::QueryType::eTimestamp,
        .queryCount = batches * 2,
    };
    auto [query_result, pool] = device.createQueryPoolUnique(query_info);
    ASSERT_MSG(query_result == vk::Result::eSuccess, "Shader harness: query pool: {}",
               vk::to_string(query_result));
    query_pool = std::move(pool);
    if (!mutations && !capture) {
        return;
    }
    // One device-local backup and one host-visible staging buffer, created once and reused:
    // the backup holds the original bytes so the mutation pass can restore them on the GPU,
    // the staging receives the captured contents the host then writes to the file.
    VmaAllocationCreateInfo alloc_info{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };
    const VkBufferCreateInfo buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = MaxHarnessBytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkBuffer buffer{};
    VmaAllocation allocation{};
    if (vmaCreateBuffer(instance.GetAllocator(), &buffer_info, &alloc_info, &buffer, &allocation,
                        nullptr) == VK_SUCCESS) {
        backup_buffer = buffer;
        backup_allocation = allocation;
        backup_size = MaxHarnessBytes;
        if (vmaMapMemory(instance.GetAllocator(), allocation, &backup_mapped) != VK_SUCCESS) {
            backup_mapped = nullptr;
        }
    } else {
        LOG_CRITICAL(Render_Vulkan, "Shader harness: no memory for its buffers");
    }
}

void ShaderHarness::RecordBatches(const Instance& instance, Scheduler& scheduler,
                                  vk::CommandBuffer cmdbuf, u32 dim_x, u32 dim_y, u32 dim_z,
                                  std::span<const HarnessBufferBinding> buffers,
                                  std::span<const u32> user_data) {
    RecordCommon(instance, scheduler, cmdbuf, buffers, user_data, dim_x, dim_y, dim_z, {}, 0,
                 false);
}

void ShaderHarness::RecordIndirectBatches(const Instance& instance, Scheduler& scheduler,
                                         vk::CommandBuffer cmdbuf, vk::Buffer args, u64 offset,
                                         std::span<const HarnessBufferBinding> buffers,
                                         std::span<const u32> user_data) {
    RecordCommon(instance, scheduler, cmdbuf, buffers, user_data, 0, 0, 0, args, offset, true);
}

void ShaderHarness::RecordCommon(const Instance& instance, Scheduler& scheduler,
                                 vk::CommandBuffer cmdbuf,
                                 std::span<const HarnessBufferBinding> buffers,
                                 std::span<const u32> user_data, u32 dim_x, u32 dim_y, u32 dim_z,
                                 vk::Buffer args, u64 args_offset, bool indirect) {
    InitDevice(instance);
    if (!query_pool) {
        return;
    }
    const auto dispatch = [&] {
        if (indirect) {
            cmdbuf.dispatchIndirect(args, args_offset);
        } else {
            cmdbuf.dispatch(dim_x, dim_y, dim_z);
        }
    };

    // The ranges the shader reads, clamped to the harness buffer.
    std::vector<MutationRange> ranges;
    u64 cursor = 0;
    for (const HarnessBufferBinding& binding : buffers) {
        if (binding.buffer == vk::Buffer{} || binding.size == 0 ||
            cursor + binding.size > MaxHarnessBytes) {
            continue;
        }
        ranges.push_back({binding.buffer, binding.offset, binding.size, cursor});
        cursor += binding.size;
    }

    // Mutation pass: back up on the GPU, overwrite with a pattern per batch, dispatch, and in
    // the end restore from the backup - the host (and so the save) never sees the mutations.
    if (mutations && !ranges.empty() && backup_buffer != vk::Buffer{} && backup_size != 0) {
        // Timestamps are read back below: the queries must be reset first (validation rule).
        cmdbuf.resetQueryPool(*query_pool, 0, batches * 2);
        for (const MutationRange& range : ranges) {
            const vk::BufferCopy copy{
                .srcOffset = range.offset, .dstOffset = range.backup_offset, .size = range.size};
            cmdbuf.copyBuffer(range.buffer, backup_buffer, copy);
        }
        cmdbuf.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *query_pool, 0);
        for (u32 batch = 1; batch <= batches; ++batch) {
            const u32 pattern = (batch - 1) % NumPatterns;
            std::array<u8, 4096> chunk{};
            FillPattern(pattern, batch, u32(chunk.size()), chunk.data());
            for (const MutationRange& range : ranges) {
                // vkCmdUpdateBuffer needs 4-byte aligned offsets and sizes.
                const u64 begin = (range.offset + 3) & ~u64{3};
                const u64 end = (range.offset + range.size) & ~u64{3};
                for (u64 at = begin; at < end; at += chunk.size()) {
                    const u64 size = std::min<u64>(chunk.size(), end - at) & ~u64{3};
                    if (size == 0) {
                        break;
                    }
                    cmdbuf.updateBuffer(range.buffer, at, size, chunk.data());
                }
            }
            GpuCheckpointHarness(cmdbuf, batch, dispatches);
            for (u32 i = 0; i < dispatches; ++i) {
                dispatch();
            }
            cmdbuf.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *query_pool,
                                   batch * 2 - 1);
            if (batch < batches) {
                cmdbuf.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *query_pool,
                                       batch * 2);
            }
        }
        for (const MutationRange& range : ranges) {
            const vk::BufferCopy copy{
                .srcOffset = range.backup_offset, .dstOffset = range.offset, .size = range.size};
            cmdbuf.copyBuffer(backup_buffer, range.buffer, copy);
        }
        // Read the batch timestamps once the GPU is done with them, on the priority thread.
        const u32 count = batches * 2;
        scheduler.DeferPriorityOperation([this, count] {
            std::vector<u64> ticks(count);
            device.getQueryPoolResults(*query_pool, 0, count, count * sizeof(u64), ticks.data(),
                                       sizeof(u64),
                                       vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
            double slowest = 0.0;
            u32 slowest_batch = 0;
            for (u32 batch = 1; batch <= batches; ++batch) {
                const u64 start = ticks[(batch - 1) * 2];
                const u64 end = ticks[(batch - 1) * 2 + 1];
                const double ms = static_cast<double>(end - start) * timestamp_period / 1e6;
                if (ms > slowest) {
                    slowest = ms;
                    slowest_batch = batch;
                }
                if (ms > 500.0) {
                    std::printf("GPU: harness batch %u took %.1f ms: RUNAWAY LOOP?\n", batch, ms);
                }
            }
            std::printf("GPU: harness done: %u batches of %u dispatches, slowest batch %u at "
                        "%.2f ms\n",
                        batches, dispatches, slowest_batch, slowest);
            std::fflush(stdout);
        });
    } else {
        for (u32 batch = 1; batch <= batches; ++batch) {
            GpuCheckpointHarness(cmdbuf, batch, dispatches);
            for (u32 i = 0; i < dispatches; ++i) {
                dispatch();
            }
        }
    }

    // Capture: header and constants now, the buffer contents through the staging buffer and a
    // deferred write (the GPU must have the copies done before the host reads them).
    if (capture && !ranges.empty() && backup_buffer != vk::Buffer{} && backup_mapped != nullptr) {
        std::vector<CaptureRange> captured;
        u64 staging = 0;
        for (const MutationRange& range : ranges) {
            const vk::BufferCopy copy{
                .srcOffset = range.offset, .dstOffset = staging, .size = range.size};
            cmdbuf.copyBuffer(range.buffer, backup_buffer, copy);
            captured.push_back({range.buffer, range.offset, range.size, staging});
            staging += range.size;
        }
        const u32 index = capture_index++ % 256;
        const char* dir = std::getenv("BB_CRASH_DUMP_DIR");
        const std::string path =
            (std::filesystem::path(dir != nullptr && *dir != '\0' ? dir : ".") /
             fmt::format("harness-capture-{:04}.bin", index))
                .string();
        std::vector<u32> constants(user_data.begin(), user_data.end());
        const u32 dims[3] = {dim_x, dim_y, dim_z};
        const u64 shader = target;
        const u32 binding_count = u32(captured.size());
        scheduler.DeferPriorityOperation([this, path, constants = std::move(constants),
                                          dims = std::array<u32, 3>{dims[0], dims[1], dims[2]},
                                          shader, binding_count, captured = std::move(captured)] {
            std::FILE* file = std::fopen(path.c_str(), "wb");
            if (file == nullptr) {
                return;
            }
            const u32 magic = 0x48534242; // "BBSH"
            const u32 version = 1;
            std::fwrite(&magic, sizeof(magic), 1, file);
            std::fwrite(&version, sizeof(version), 1, file);
            std::fwrite(&shader, sizeof(shader), 1, file);
            std::fwrite(dims.data(), sizeof(u32), 3, file);
            const u32 constant_words = u32(constants.size());
            std::fwrite(&constant_words, sizeof(constant_words), 1, file);
            std::fwrite(&binding_count, sizeof(binding_count), 1, file);
            std::fwrite(constants.data(), sizeof(u32), constants.size(), file);
            for (const CaptureRange& range : captured) {
                std::fwrite(&range.offset, sizeof(range.offset), 1, file);
                std::fwrite(&range.size, sizeof(range.size), 1, file);
                const auto* data = static_cast<const u8*>(backup_mapped) + range.staging_offset;
                std::fwrite(data, 1, range.size, file);
            }
            std::fclose(file);
            std::printf("GPU: harness capture written: %s\n", path.c_str());
            std::fflush(stdout);
        });
    }
}

} // namespace Vulkan
