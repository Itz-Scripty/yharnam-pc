// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_SHADER_HARNESS=<hash, hex> isolates a suspect shader in place:
//
// - It repeats the shader's dispatch many extra times, in batches, each with a checkpoint
//   naming it (a hang or a device lost is attributed to a batch).
// - BB_SHADER_HARNESS_MUTATE=1 pushes the worst-case inputs through the same pipeline: the
//   bound buffers are backed up on the GPU, overwritten with pattern data (zeros, maxima,
//   random), dispatched, and finally restored on the GPU - nothing on the host changes, so
//   the save can not be corrupted by a mutation.
// - Per-batch GPU timestamps are read back after the work completes (a batch over 500 ms is
//   reported as runaway).
// - BB_SHADER_HARNESS_CAPTURE=1 writes the real inputs of each dispatch (bound buffer
//   contents, constants, dispatch dims, image descriptors) to a file for later replay.
//
// Off by default: with BB_SHADER_HARNESS unset nothing changes.
#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>
#include <vector>

#include "common/types.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace Vulkan {

class Instance;
class Scheduler;

/// A bound buffer range the shader reads: the Vulkan buffer and the byte range in it.
struct HarnessBufferBinding {
    vk::Buffer buffer;
    u64 offset;
    u64 size;
};

class ShaderHarness {
public:
    /// The harness when BB_SHADER_HARNESS is set, else null (checked once).
    static ShaderHarness* Get();

    [[nodiscard]] bool Targets(u64 shader_hash) const {
        return shader_hash == target;
    }

    /// Records the extra batches (and, with mutations, the backup/mutation/restore) after the
    /// game's own dispatch. `buffers` are the ranges it reads; the constants and dims are kept
    /// for the capture.
    void RecordBatches(const Instance& instance, Scheduler& scheduler,
                       vk::CommandBuffer cmdbuf, u32 dim_x, u32 dim_y, u32 dim_z,
                       std::span<const HarnessBufferBinding> buffers,
                       std::span<const u32> user_data);

    /// The same for an indirect dispatch (the arguments are the game's).
    void RecordIndirectBatches(const Instance& instance, Scheduler& scheduler,
                               vk::CommandBuffer cmdbuf, vk::Buffer args, u64 offset,
                               std::span<const HarnessBufferBinding> buffers,
                               std::span<const u32> user_data);

private:
    void InitDevice(const Instance& instance);
    void RecordCommon(const Instance& instance, Scheduler& scheduler,
                      vk::CommandBuffer cmdbuf, std::span<const HarnessBufferBinding> buffers,
                      std::span<const u32> user_data, u32 dim_x, u32 dim_y, u32 dim_z,
                      vk::Buffer args, u64 args_offset, bool indirect);

    u64 target{};
    u32 batches{};
    u32 dispatches{};
    bool mutations{};
    bool capture{};
    bool device_ready{};
    vk::Device device{};
    vk::UniqueQueryPool query_pool{};
    vk::Buffer backup_buffer{};
    void* backup_allocation{};
    /// The host mapping of the backup/staging buffer (host-visible).
    void* backup_mapped{};
    u64 backup_size{};
    /// The device's timestamp period in nanoseconds per tick.
    double timestamp_period{1.0};
    u32 capture_index{};
};

} // namespace Vulkan
