// NaniteUploadTwoWorkerNT:
// Nanite::FStreamingManager::InstallReadyPages copies up to 500 streamed pages (50-62 MiB) per
// frame from PendingPageStagingMemory into the mapped Nanite.PageUploadBuffer via a 500-way
// ParallelFor(CopyPageTask). On an 8-core CPU this saturates 7 of 8 worker threads (~65 worker-ms
// per burst, starving GameThread TG0 to 6-11 ms), runs scalar/rep-movsb writes across 7 threads
// contending on write-combining fill buffers, and issues up to 500 per-page sfence barriers.
//
// This patch atomically redirects only InstallReadyPages's ParallelFor call site (aligned 8-byte
// CAS on both GOG 1.2.1 and Steam 1.2.1) to a byte-balanced 2-worker SSE2 non-temporal streaming
// copy using UE's own ParallelFor(2, ...) join semantics:
//   - Splits [0..NumTasks) into 2 byte-balanced contiguous ranges (or runs inline for < 256 KiB)
//   - Aligns each destination to 64 bytes, streams full 64-byte lines with unaligned SSE2 loads +
//     aligned _mm_stream_si128 (movntdq), copies exact tail bytes, and emits ONE _mm_sfence() per
//     worker range
//   - Preserves the exact native FBulkDataBatchReadRequest release on every task (including
//     skipped tasks with null dst)
// Paired with D3D12LargeUploadL0 (>8 MiB L0 WC staging), cuts 55-60 MiB burst copy time from
// ~9.8 ms across 7 cores (~5.6 GB/s) to ~3 ms across 2 cores (~19 GB/s), freeing 5 CPU cores.
// 100% lossless (bit-identical destination bytes and identical request releases).

#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <emmintrin.h>
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace ep::patches {
namespace {

constexpr const char* kTag = "NaniteUploadTwoWorkerNT";
constexpr std::uint64_t kInlineThresholdBytes = 256ull * 1024ull;

// Unique 51-byte sequence in Nanite::FStreamingManager::InstallReadyPages around the CopyPageTask
// ParallelFor call (byte-identical on GOG 1.2.1 and Steam 1.2.1):
//   8B 4D 80                 mov ecx, [rbp-0x80]         ; NumTasks
//   48 8D 44 24 78           lea rax, [rsp+0x78]         ; &UploadTasks
//   48 89 45 C8              mov [rbp-0x38], rax
//   48 8D 55 E8              lea rdx, [rbp-0x18]         ; &TFunctionRef
//   48 8D 45 C8              lea rax, [rbp-0x38]
//   45 33 C0                 xor r8d, r8d                ; Flags = 0
//   48 89 45 F0              mov [rbp-0x10], rax         ; Body.Obj
//   48 8D 05 ?? ?? ?? ??     lea rax, [rip+CopyPageTask] ; Body.Callable (+27, rel32 at +30)
//   48 89 45 E8              mov [rbp-0x18], rax
//   E8 ?? ?? ?? ??           call ParallelFor            ; (+38, rel32 at +39)
//   48 8B 4C 24 78           mov rcx, [rsp+0x78]
//   48 85 C9                 test rcx, rcx
constexpr std::string_view kPatInstallParallelFor =
    "8B 4D 80 48 8D 44 24 78 48 89 45 C8 48 8D 55 E8 "
    "48 8D 45 C8 45 33 C0 48 89 45 F0 48 8D 05 ?? ?? ?? ?? "
    "48 89 45 E8 E8 ?? ?? ?? ?? 48 8B 4C 24 78 48 85 C9";

// Complete 70-byte InstallReadyPages CopyPageTask lambda (copy + request release + ret,
// byte-identical on GOG 1.2.1 and Steam 1.2.1 except the 4-byte memcpy rel32).
constexpr std::string_view kPatCopyTaskFull =
    "40 53 48 83 EC 20 48 8B 01 48 63 1A 48 C1 E3 05 48 03 18 "
    "48 8B 4B 08 48 85 C9 74 0D 44 8B 43 18 48 8B 53 10 E8 ?? ?? ?? ?? "
    "48 8B 03 48 8B 48 08 48 85 C9 74 0B 48 83 60 08 00 48 8B 01 FF 50 10 "
    "48 83 C4 20 5B C3";

// Exact 40-byte ParallelFor(int32, TFunctionRef&, Flags) wrapper prologue (GOG + Steam 1.2.1).
constexpr std::string_view kPatParallelForPrologue =
    "4C 8B DC 48 83 EC 68 48 8B 02 4D 8D 4B E8 49 83 63 D8 00 "
    "83 64 24 48 00 49 89 43 E8 48 8B 42 08 8B D1 49 89 43 F0 48 8D";

struct PendingPageRaw {
  std::uint64_t pad0;
  void* request;  // +0x08: FBulkDataBatchReadRequest* (vtable[2] = Release)
};

struct UploadTaskRaw {
  PendingPageRaw* pending;  // +0x00
  std::uint8_t* dst;        // +0x08
  const std::uint8_t* src;  // +0x10
  std::uint32_t size;       // +0x18
  std::uint32_t pad;        // +0x1C
};
static_assert(sizeof(UploadTaskRaw) == 0x20);

struct TArrayUploadTasksRaw {
  UploadTaskRaw* data;
  std::int32_t num;
  std::int32_t max;
};

struct TFunctionRefRaw {
  void(__fastcall* callable)(void* obj, const std::int32_t* index_ptr);
  void* obj;
};

using ParallelForFn = void(__fastcall*)(std::int32_t num, const TFunctionRefRaw* body,
                                        std::uint32_t flags);
using RequestReleaseFn = void(__fastcall*)(void* req);

ParallelForFn g_orig_parallel_for = nullptr;
std::uintptr_t g_expected_callable = 0;
AtomicPatch8 g_patch_pf{};

bool g_prepared = false;
bool g_ready = false;

std::atomic<bool> g_enabled{false};
std::atomic<std::uint64_t> g_burst_calls{0};
std::atomic<std::uint64_t> g_big_bursts{0};
std::atomic<std::uint64_t> g_total_bytes{0};
std::atomic<std::uint64_t> g_total_us{0};
std::atomic<std::uint64_t> g_max_burst_us{0};
std::atomic<std::uint64_t> g_fallbacks{0};

std::int64_t g_qpc_freq = 0;

// Copy `n` bytes from `src` to write-combined/system-RAM `dst` using aligned SSE2 non-temporal
// stores (no sfence inside; caller emits one _mm_sfence() after the worker's entire range).
inline void nt_copy_nofence(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
  if (n < 128) {
    std::memcpy(dst, src, n);
    return;
  }
  auto addr = reinterpret_cast<std::uintptr_t>(dst);
  std::size_t head = (64u - (addr & 63u)) & 63u;
  if (head) {
    std::memcpy(dst, src, head);
    dst += head;
    src += head;
    n -= head;
  }
  while (n >= 64) {
    __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0));
    __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16));
    __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32));
    __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48));
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 0), v0);
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 16), v1);
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 32), v2);
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 48), v3);
    src += 64;
    dst += 64;
    n -= 64;
  }
  if (n) {
    std::memcpy(dst, src, n);
  }
}

inline void execute_task_range(UploadTaskRaw* tasks, std::int32_t begin, std::int32_t end,
                               std::uint64_t* out_copy_ticks = nullptr,
                               std::uint64_t* out_rel_ticks = nullptr) {
  LARGE_INTEGER c0{}, c1{}, c2{};
  if (out_copy_ticks) QueryPerformanceCounter(&c0);
  bool did_write = false;
  for (std::int32_t i = begin; i < end; ++i) {
    UploadTaskRaw& t = tasks[i];
    if (t.dst && t.size) {
      did_write = true;
      nt_copy_nofence(t.dst, t.src, t.size);
    }
  }
  if (did_write) {
    _mm_sfence();
  }
  if (out_copy_ticks) QueryPerformanceCounter(&c1);
  // Release bulk-data batch read handles after payload copy completes (exact native sequence).
  for (std::int32_t i = begin; i < end; ++i) {
    PendingPageRaw* p = tasks[i].pending;
    if (p) {
      void* req = p->request;
      if (req) {
        p->request = nullptr;
        void** vtbl = *reinterpret_cast<void***>(req);
        reinterpret_cast<RequestReleaseFn>(vtbl[2])(req);
      }
    }
  }
  if (out_rel_ticks) {
    QueryPerformanceCounter(&c2);
    *out_copy_ticks = static_cast<std::uint64_t>(c1.QuadPart - c0.QuadPart);
    *out_rel_ticks = static_cast<std::uint64_t>(c2.QuadPart - c1.QuadPart);
  }
}

struct TwoWorkerCtx {
  UploadTaskRaw* tasks;
  std::int32_t splits[3];  // [0, mid, num]
  std::uint64_t copy_ticks[2];
  std::uint64_t rel_ticks[2];
};

void __fastcall two_worker_body(void* obj, const std::int32_t* index_ptr) {
  auto* ctx = static_cast<TwoWorkerCtx*>(obj);
  std::int32_t idx = *index_ptr;
  if (idx == 0 || idx == 1) {
    execute_task_range(ctx->tasks, ctx->splits[idx], ctx->splits[idx + 1],
                       &ctx->copy_ticks[idx], &ctx->rel_ticks[idx]);
  }
}

void __fastcall hk_install_parallel_for(std::int32_t num, const TFunctionRefRaw* body,
                                        std::uint32_t flags) {
  if (!g_enabled.load(std::memory_order_acquire) || num <= 0 || !body || !body->obj ||
      reinterpret_cast<std::uintptr_t>(body->callable) != g_expected_callable) {
    if (g_enabled.load(std::memory_order_relaxed) && num > 0) {
      g_fallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    g_orig_parallel_for(num, body, flags);
    return;
  }

  // body->obj points to lambda capture { TArray<UploadTask>* }
  auto* arr = *reinterpret_cast<TArrayUploadTasksRaw* const*>(body->obj);
  if (!arr || !arr->data) {
    g_fallbacks.fetch_add(1, std::memory_order_relaxed);
    g_orig_parallel_for(num, body, flags);
    return;
  }

  LARGE_INTEGER t0{}, t1{};
  QueryPerformanceCounter(&t0);

  UploadTaskRaw* tasks = arr->data;
  std::uint64_t total_bytes = 0;
  for (std::int32_t i = 0; i < num; ++i) {
    if (tasks[i].dst) total_bytes += tasks[i].size;
  }

  std::uint64_t max_copy_ticks = 0, max_rel_ticks = 0;
  if (num < 2 || total_bytes < kInlineThresholdBytes) {
    execute_task_range(tasks, 0, num, &max_copy_ticks, &max_rel_ticks);
  } else {
    std::uint64_t half = total_bytes >> 1;
    std::uint64_t acc = 0;
    std::int32_t mid = num >> 1;
    for (std::int32_t i = 0; i < num; ++i) {
      if (tasks[i].dst) acc += tasks[i].size;
      if (acc >= half) {
        mid = i + 1;
        break;
      }
    }
    if (mid <= 0) mid = 1;
    if (mid >= num) mid = num - 1;

    TwoWorkerCtx ctx{tasks, {0, mid, num}, {0, 0}, {0, 0}};
    TFunctionRefRaw ref{&two_worker_body, &ctx};
    g_orig_parallel_for(2, &ref, flags);
    max_copy_ticks = (ctx.copy_ticks[0] > ctx.copy_ticks[1]) ? ctx.copy_ticks[0] : ctx.copy_ticks[1];
    max_rel_ticks = (ctx.rel_ticks[0] > ctx.rel_ticks[1]) ? ctx.rel_ticks[0] : ctx.rel_ticks[1];
  }

  QueryPerformanceCounter(&t1);
  if (g_qpc_freq > 0) {
    auto us = static_cast<std::uint64_t>(((t1.QuadPart - t0.QuadPart) * 1000000LL) / g_qpc_freq);
    g_burst_calls.fetch_add(1, std::memory_order_relaxed);
    g_total_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
    g_total_us.fetch_add(us, std::memory_order_relaxed);

    std::uint64_t prev_max = g_max_burst_us.load(std::memory_order_relaxed);
    while (us > prev_max &&
           !g_max_burst_us.compare_exchange_weak(prev_max, us, std::memory_order_relaxed)) {
    }

    if (total_bytes >= 16ull * 1024ull * 1024ull) {
      auto bn = g_big_bursts.fetch_add(1, std::memory_order_relaxed) + 1;
      if (bn <= 12 || (bn & 15) == 0) {
        double mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
        double ms = static_cast<double>(us) / 1000.0;
        double copy_ms = static_cast<double>(max_copy_ticks) * 1000.0 / static_cast<double>(g_qpc_freq);
        double rel_ms = static_cast<double>(max_rel_ticks) * 1000.0 / static_cast<double>(g_qpc_freq);
        double gbps = (us > 0) ? (static_cast<double>(total_bytes) / (static_cast<double>(us) * 1000.0))
                               : 0.0;
        log_msg(kTag, "burst #%llu: %d pages, %.2f MiB in %.2f ms (copy=%.2f rel=%.2f, %.2f GB/s)",
                static_cast<unsigned long long>(bn), static_cast<int>(num), mb, ms, copy_ms, rel_ms,
                gbps);
      }
    }
  }
}

bool prepare() {
  if (g_prepared) return g_ready;
  g_prepared = true;

  LARGE_INTEGER freq{};
  QueryPerformanceFrequency(&freq);
  g_qpc_freq = freq.QuadPart;

  std::uintptr_t site = find_unique(kTag, kPatInstallParallelFor);
  if (!site) return false;

  std::uintptr_t lea_disp = site + 30;
  std::uintptr_t call_site = site + 38;
  if (*reinterpret_cast<const std::uint8_t*>(call_site) != 0xE8) {
    log_msg(kTag, "missing E8 ParallelFor call at %p", reinterpret_cast<void*>(call_site));
    return false;
  }

  std::uintptr_t copy_fn = rel32_target(lea_disp);
  if (!in_text(copy_fn) || !in_text(copy_fn + 70) || !match_bytes(copy_fn, kPatCopyTaskFull)) {
    log_msg(kTag, "CopyPageTask mismatch at %p", reinterpret_cast<void*>(copy_fn));
    return false;
  }

  std::uintptr_t pf_target = rel32_target(call_site + 1);
  if (!in_text(pf_target) || !in_text(pf_target + 40) ||
      !match_bytes(pf_target, kPatParallelForPrologue)) {
    log_msg(kTag, "ParallelFor target mismatch at %p", reinterpret_cast<void*>(pf_target));
    return false;
  }

  g_expected_callable = copy_fn;
  g_orig_parallel_for = reinterpret_cast<ParallelForFn>(pf_target);

  std::uint8_t stub[14] = {0xFF, 0x25, 0, 0, 0, 0};
  auto dst = reinterpret_cast<std::uintptr_t>(&hk_install_parallel_for);
  std::memcpy(stub + 6, &dst, 8);
  void* stub_mem = NearCodeSlab::emit(kTag, call_site, stub);
  if (!stub_mem) return false;

  if (!prepare_call_redirect(call_site + 1, stub_mem, g_patch_pf)) {
    log_msg(kTag, "prepare_call_redirect failed at %p", reinterpret_cast<void*>(call_site + 1));
    return false;
  }
  if (g_patch_pf.width != 8) {
    log_msg(kTag, "unexpected non-8B CAS width (%u)", static_cast<unsigned>(g_patch_pf.width));
    return false;
  }

  log_msg(kTag, "ready site=%p pf=%p copy_task=%p", reinterpret_cast<void*>(call_site),
          reinterpret_cast<void*>(pf_target), reinterpret_cast<void*>(copy_fn));
  g_ready = true;
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_enabled.store(true, std::memory_order_release);
    if (!g_patch_pf.installed && !apply_patch8(kTag, g_patch_pf)) {
      g_enabled.store(false, std::memory_order_release);
      return 0;
    }
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  if (g_patch_pf.installed && !restore_patch8(kTag, g_patch_pf)) return -1;
  return 0;
}

void report_stats(FILE* out) {
  auto bytes = g_total_bytes.load(std::memory_order_relaxed);
  auto us = g_total_us.load(std::memory_order_relaxed);
  double gbps = (us > 0) ? (static_cast<double>(bytes) / (static_cast<double>(us) * 1000.0)) : 0.0;
  std::fprintf(out,
               "[%s]\nCalls=%llu\nBigBursts=%llu\nTotalMiB=%.2f\nTotalMs=%.2f\nAvgGBps=%.2f\nMaxBurstMs=%.2f\nFallbacks=%llu\n",
               kTag, static_cast<unsigned long long>(g_burst_calls.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_big_bursts.load(std::memory_order_relaxed)),
               static_cast<double>(bytes) / (1024.0 * 1024.0),
               static_cast<double>(us) / 1000.0, gbps,
               static_cast<double>(g_max_burst_us.load(std::memory_order_relaxed)) / 1000.0,
               static_cast<unsigned long long>(g_fallbacks.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = kTag,
        .subsystem = "Nanite",
        .summary = "Replace 500-way Nanite page upload ParallelFor with byte-balanced 2-worker SSE2 non-temporal copy",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Lossless,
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

void register_nanite_upload_two_worker_nt() { register_patch(&g_patch); }

void run_nanite_nt_copy_for_test(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
  nt_copy_nofence(dst, src, n);
  _mm_sfence();
}

} // namespace ep::patches
