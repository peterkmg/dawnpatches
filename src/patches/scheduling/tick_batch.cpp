// TickBatch: enables UE's native FBatchTickFunctionTask for zero-prerequisite, single-group,
// GameThread tick functions that already opt into bAllowTickBatching=1 during StartFrame.
// Placed in [Optional] (default off) because batching shares one completion event per tick group
// and can reorder high-priority dependent ticks relative to later batch members.

#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "TickBatch";

constexpr std::string_view kPatQueueAllCall =
    "8B EB 39 5F 18 7E 1B 48 8B F3 48 8B 4F 10 48 8B 0C 0E E8 ?? ?? ?? ?? FF C5 48 8D 76 08 "
    "3B 6F 18 7C E8 48 8B 47 08 38 98 CD 09 00 00";
constexpr std::string_view kPatQueueOrBatch =
    "80 7B 0B 01 75 18 4D 8B CB 48 8D 54 24 20 4C 8B C3 49 8B CD E8 ?? ?? ?? ?? "
    "48 8B 7C 24 20 48 85 FF 74 3A";

using QueueAllFn = void (*)(void* level);
using QueueOrBatchFn = void* (*)(void* sequencer, void* prereqs, void* tick_fn, const void* ctx);

int g_ready = 0;
std::atomic<bool> g_enabled{false};
thread_local int t_queue_depth = 0;

AtomicPatch8 g_patch_all{}, g_patch_qob{};
QueueAllFn g_orig_queue_all = nullptr;
QueueOrBatchFn g_orig_queue_or_batch = nullptr;

std::atomic<std::int64_t> g_st_batched{0}, g_st_single{0}, g_st_prereq{0};
std::atomic<std::int64_t> g_st_not_opted{0}, g_st_async_hipri{0}, g_st_multigroup{0};
std::atomic<std::int32_t> g_st_max_batches{0};

void hook_queue_all_ticks(void* level) {
  t_queue_depth++;
  g_orig_queue_all(level);
  t_queue_depth--;
}

void* hook_queue_or_batch(void* sequencer, void* prereqs, void* tick_fn, const void* ctx) {
  if (g_enabled.load(std::memory_order_acquire) && t_queue_depth > 0 &&
      sequencer && prereqs && tick_fn && ctx) {
    auto* seq = static_cast<std::uint8_t*>(sequencer);
    std::uint8_t* allow_p = seq + 0x9cd;
    std::uint8_t b_log = *(seq + 0x9cf);
    if (*allow_p == 0 && b_log == 0) {
      std::int32_t prereq_num = *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(prereqs) + 8);
      std::uint8_t flags = *(static_cast<const std::uint8_t*>(tick_fn) + 0x0a);
      const auto* idata = *reinterpret_cast<const std::uint8_t* const*>(static_cast<const std::uint8_t*>(tick_fn) + 0x20);

      if (prereq_num != 0) {
        g_st_prereq.fetch_add(1, std::memory_order_relaxed);
      } else if ((flags & 0x60u) != 0) {
        g_st_async_hipri.fetch_add(1, std::memory_order_relaxed);
      } else if ((flags & 0x10u) == 0) {
        g_st_not_opted.fetch_add(1, std::memory_order_relaxed);
      } else if (!idata || idata[2] != idata[3] || idata[2] >= 6) {
        g_st_multigroup.fetch_add(1, std::memory_order_relaxed);
      } else {
        *allow_p = 1;
        void* ret = g_orig_queue_or_batch(sequencer, prereqs, tick_fn, ctx);
        *allow_p = 0;
        g_st_batched.fetch_add(1, std::memory_order_relaxed);
        std::int32_t nb = *reinterpret_cast<const std::int32_t*>(seq + 0x10);
        std::int32_t cur = g_st_max_batches.load(std::memory_order_relaxed);
        if (nb > cur) g_st_max_batches.compare_exchange_weak(cur, nb, std::memory_order_relaxed);
        return ret;
      }
    }
  }
  g_st_single.fetch_add(1, std::memory_order_relaxed);
  return g_orig_queue_or_batch(sequencer, prereqs, tick_fn, ctx);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p_all = find_unique(kTag, kPatQueueAllCall);
  std::uintptr_t p_qob = find_unique(kTag, kPatQueueOrBatch);
  if (!p_all || !p_qob) return false;

  std::uintptr_t disp_all = p_all + 0x13;
  std::uintptr_t disp_qob = p_qob + 0x15;
  std::uintptr_t tgt_all = rel32_target(disp_all);
  std::uintptr_t tgt_qob = rel32_target(disp_qob);
  bool has_allow_flag = find_unique_in(tgt_qob, 0x80, "44 38 89 CD 09 00 00") != 0 ||
                        find_unique_in(tgt_qob, 0x80, "80 B9 CD 09 00 00 00") != 0;
  if (!in_text(tgt_all) || !in_text(tgt_qob) ||
      !match_bytes(tgt_all, "48 8B C4 48 89 58 18 55 56 57") || !has_allow_flag) {
    log_msg(kTag, "target prologue/offset mismatch");
    return false;
  }

  std::uint8_t stub_all[14]{0xff, 0x25, 0, 0, 0, 0};
  auto f1 = reinterpret_cast<std::uintptr_t>(&hook_queue_all_ticks);
  std::memcpy(stub_all + 6, &f1, 8);
  void* cave_all = NearCodeSlab::emit(kTag, disp_all, stub_all);

  std::uint8_t stub_qob[14]{0xff, 0x25, 0, 0, 0, 0};
  auto f2 = reinterpret_cast<std::uintptr_t>(&hook_queue_or_batch);
  std::memcpy(stub_qob + 6, &f2, 8);
  void* cave_qob = NearCodeSlab::emit(kTag, disp_qob, stub_qob);

  if (!cave_all || !cave_qob ||
      !prepare_call_redirect(disp_all, cave_all, g_patch_all) ||
      !prepare_call_redirect(disp_qob, cave_qob, g_patch_qob)) {
    log_msg(kTag, "call redirect preparation failed");
    return false;
  }

  g_orig_queue_all = reinterpret_cast<QueueAllFn>(tgt_all);
  g_orig_queue_or_batch = reinterpret_cast<QueueOrBatchFn>(tgt_qob);
  g_ready = 1;
  log_msg(kTag, "ready all=%p qob=%p",
          reinterpret_cast<void*>(disp_all - 1), reinterpret_cast<void*>(disp_qob - 1));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_enabled.store(true, std::memory_order_release);
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_qob) || !tx.apply(kTag, g_patch_all)) {
      g_enabled.store(false, std::memory_order_release);
      return 0;
    }
    tx.commit();
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  restore_patch8(kTag, g_patch_all);
  restore_patch8(kTag, g_patch_qob);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[TickBatch]\nBatched=%lld\nSingle=%lld\nPrereq=%lld\nNotOptedIn=%lld\nAsyncHiPri=%lld\nMultiGroup=%lld\nMaxBatches=%d\n",
               static_cast<long long>(g_st_batched.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_single.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_prereq.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_not_opted.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_async_hipri.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_multigroup.load(std::memory_order_relaxed)),
               g_st_max_batches.load(std::memory_order_relaxed));
}

Patch g_patch{
    PatchMeta{
        .key = "TickBatch",
        .subsystem = "Scheduling",
        .summary = "Batch opted-in zero-prerequisite single-group GameThread ticks (experimental)",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Tradeoff,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_enabled,
    nullptr,
    report_stats,
};

} // namespace

void register_tick_batch() { register_patch(&g_patch); }

} // namespace ep::patches
