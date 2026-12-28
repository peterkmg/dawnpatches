// ClothWorkerWriteback: offloads ChaosCloth WriteSimulationData to the parallel cloth worker
// thread and skips redundant CalculateBounds_AnyThread + PhysicsField queries when empty.

#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "ClothWorkerWriteback";

constexpr std::string_view kPatCompleteGt =
    "48 83 EC 28 80 B9 88 01 00 00 00 74 05 E8 ?? ?? ?? ?? 48 83 C4 28 C3";
constexpr std::string_view kPatWorkerExec =
    "48 8B 8B A8 00 00 00 48 8B 89 D8 00 00 00 E8 ?? ?? ?? ?? 0F B6 8B B0 00 00 00 85 C9";
constexpr std::string_view kPatWorkerTickCall =
    "48 8B 8B A8 00 00 00 E8 ?? ?? ?? ?? 48 8D 4C 24 30 E8";
constexpr std::string_view kPatPfSite =
    "48 8B 8B D8 00 00 00 E8 ?? ?? ?? ?? 48 85 C0 0F 84 ?? ?? ?? ?? "
    "48 8B B8 70 02 00 00 48 85 FF 0F 84 ?? ?? ?? ?? 48 8D 55 D0 48 8B CB E8";
constexpr std::string_view kHeadPfTrans =
    "48 8B C4 48 89 58 08 48 89 70 18 48 89 78 20 88 50 10 55 41 54 41 55 41 56 41 57 48 8B EC 48 83 EC 40 8B 99 58 02 00 00";
constexpr std::string_view kHeadPfPers =
    "48 8B C4 48 89 58 08 48 89 70 18 48 89 78 20 88 50 10 55 41 54 41 55 41 56 41 57 48 8B EC 48 83 EC 40 8B 99 98 02 00 00";

int g_ready = 0;
std::atomic<bool> g_worker_active{false};
std::atomic<std::int32_t> g_wk_entered{0};
std::atomic<std::int32_t> g_pending_wb{0};
std::atomic<std::int32_t> g_stat_worker_wb{0};
std::atomic<std::int32_t> g_stat_gt_skipped{0};
std::atomic<std::int32_t> g_stat_gt_fallback{0};
volatile std::int32_t g_stat_pf_skipped = 0;

void (*g_fn_proxy_tick)(void*) = nullptr;
void (*g_fn_write_sim)(void*) = nullptr;

AtomicPatch8 g_patch_gt{}, g_patch_wk{}, g_patch_pf{};

void worker_tick_and_write(void* proxy) {
  g_fn_proxy_tick(proxy);
  g_wk_entered.fetch_add(1, std::memory_order_acq_rel);
  if (g_worker_active.load(std::memory_order_acquire) && proxy) {
    auto* flag = reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uint8_t*>(proxy) + 0x188);
    if (*flag == 1) {
      g_fn_write_sim(proxy);
      g_pending_wb.fetch_add(1, std::memory_order_acq_rel);
      *flag = 2;
      g_stat_worker_wb.fetch_add(1, std::memory_order_relaxed);
    }
  }
  g_wk_entered.fetch_sub(1, std::memory_order_release);
}

void gt_complete_write(void* proxy) {
  if (proxy) {
    auto* flag = reinterpret_cast<volatile std::uint8_t*>(static_cast<std::uint8_t*>(proxy) + 0x188);
    if (*flag == 2) {
      *flag = 0;
      g_pending_wb.fetch_sub(1, std::memory_order_release);
      g_stat_gt_skipped.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  g_stat_gt_fallback.fetch_add(1, std::memory_order_relaxed);
  g_fn_write_sim(proxy);
}

bool emit_rel32(std::uint8_t*& c, std::uintptr_t target) {
  auto next = reinterpret_cast<std::uintptr_t>(c + 4);
  if (!fits_rel32(next, target)) return false;
  auto r = static_cast<std::int32_t>(static_cast<std::int64_t>(target) - static_cast<std::int64_t>(next));
  std::memcpy(c, &r, 4);
  c += 4;
  return true;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p_gt = find_unique(kTag, kPatCompleteGt);
  std::uintptr_t p_wk = find_unique(kTag, kPatWorkerExec);
  std::uintptr_t p_pf = find_unique(kTag, kPatPfSite);
  if (!p_gt || !p_wk || !p_pf) return false;

  std::uintptr_t fn_get_world = rel32_target(p_pf + 8);
  std::uintptr_t pf_skip1 = rel32_target(p_pf + 17);
  std::uintptr_t pf_skip2 = rel32_target(p_pf + 33);
  if (pf_skip1 != pf_skip2) {
    log_msg(kTag, "PF skip target mismatch");
    return false;
  }
  if (*reinterpret_cast<const std::uint8_t*>(pf_skip1 - 44) != 0xE8 ||
      *reinterpret_cast<const std::uint8_t*>(pf_skip1 - 5) != 0xE8) {
    log_msg(kTag, "PF Fill*Commands call layout differs");
    return false;
  }
  std::uintptr_t fn_pf_trans = rel32_target(pf_skip1 - 43);
  std::uintptr_t fn_pf_pers = rel32_target(pf_skip1 - 4);
  if (!match_bytes(fn_pf_trans, kHeadPfTrans) || !match_bytes(fn_pf_pers, kHeadPfPers)) {
    log_msg(kTag, "PF Fill*Commands field offsets differ");
    return false;
  }

  std::uintptr_t p_wk_tick = find_unique_in(p_wk + 28, 48, kPatWorkerTickCall);
  if (!p_wk_tick) {
    log_msg(kTag, "worker Proxy::Tick call site not found");
    return false;
  }
  std::uintptr_t wk_call_disp = p_wk_tick + 8;

  g_fn_write_sim = reinterpret_cast<void (*)(void*)>(rel32_target(p_gt + 14));
  g_fn_proxy_tick = reinterpret_cast<void (*)(void*)>(rel32_target(wk_call_disp));

  std::uint8_t stub_gt[14]{0xff, 0x25, 0, 0, 0, 0};
  auto f_gt = reinterpret_cast<std::uintptr_t>(&gt_complete_write);
  std::memcpy(stub_gt + 6, &f_gt, 8);
  void* cave_gt = NearCodeSlab::emit(kTag, p_gt, stub_gt);

  std::uint8_t stub_wk[14]{0xff, 0x25, 0, 0, 0, 0};
  auto f_wk = reinterpret_cast<std::uintptr_t>(&worker_tick_and_write);
  std::memcpy(stub_wk + 6, &f_wk, 8);
  void* cave_wk = NearCodeSlab::emit(kTag, wk_call_disp, stub_wk);

  std::uint8_t* cave_pf = NearCodeSlab::reserve_rw(kTag, p_pf, 160);
  if (!cave_gt || !cave_wk || !cave_pf) return false;

  std::uint8_t* c = cave_pf;
  std::uintptr_t pf_slow = p_pf + 37;
  auto emit_bytes = [&](std::initializer_list<std::uint8_t> b) {
    for (std::uint8_t v : b) *c++ = v;
  };
  emit_bytes({0x48, 0x8B, 0x8B, 0xD8, 0x00, 0x00, 0x00}); // mov rcx, [rbx+0xd8]
  *c++ = 0xE8;
  if (!emit_rel32(c, fn_get_world)) return false;
  emit_bytes({0x48, 0x85, 0xC0, 0x0F, 0x84});
  if (!emit_rel32(c, pf_skip1)) return false;
  emit_bytes({0x48, 0x8B, 0xB8, 0x70, 0x02, 0x00, 0x00}); // mov rdi, [rax+0x270]
  emit_bytes({0x48, 0x85, 0xFF, 0x0F, 0x84});
  if (!emit_rel32(c, pf_skip1)) return false;
  emit_bytes({0x8B, 0x8F, 0x58, 0x02, 0x00, 0x00});       // mov ecx, [rdi+0x258]
  emit_bytes({0x0B, 0x8F, 0x98, 0x02, 0x00, 0x00});       // or ecx, [rdi+0x298]
  emit_bytes({0x0F, 0x85});
  if (!emit_rel32(c, pf_slow)) return false;
  emit_bytes({0x48, 0x8B, 0x93, 0x00, 0x01, 0x00, 0x00}); // mov rdx, [rbx+0x100]
  emit_bytes({0x48, 0x85, 0xD2, 0x0F, 0x84});
  if (!emit_rel32(c, pf_slow)) return false;
  emit_bytes({0x8B, 0x8A, 0x68, 0x04, 0x00, 0x00});       // mov ecx, [rdx+0x468]
  emit_bytes({0x0B, 0x8A, 0x78, 0x04, 0x00, 0x00});       // or ecx, [rdx+0x478]
  emit_bytes({0x0F, 0x85});
  if (!emit_rel32(c, pf_slow)) return false;
  auto pstat = reinterpret_cast<std::uintptr_t>(&g_stat_pf_skipped);
  *c++ = 0x48; *c++ = 0xB8; std::memcpy(c, &pstat, 8); c += 8;
  emit_bytes({0xF0, 0xFF, 0x00});                         // lock inc dword [rax]
  *c++ = 0xE9;
  if (!emit_rel32(c, pf_skip1)) return false;

  if (!NearCodeSlab::seal_rx(cave_pf, static_cast<std::size_t>(c - cave_pf))) return false;

  auto pf_addr = reinterpret_cast<std::uintptr_t>(cave_pf);
  if (!fits_rel32(p_pf + 5, pf_addr)) return false;
  auto rel_pf = static_cast<std::int32_t>(static_cast<std::int64_t>(pf_addr) - static_cast<std::int64_t>(p_pf + 5));
  std::uint8_t jmp_pf[7]{0xE9, 0, 0, 0, 0, 0x90, 0x90};
  std::memcpy(jmp_pf + 1, &rel_pf, 4);

  if (!prepare_call_redirect(p_gt + 14, cave_gt, g_patch_gt) ||
      !prepare_call_redirect(wk_call_disp, cave_wk, g_patch_wk) ||
      !prepare_inline8(p_pf, jmp_pf, g_patch_pf)) {
    log_msg(kTag, "patch preparation failed");
    return false;
  }

  g_ready = 1;
  log_msg(kTag, "ready gt=%p wk=%p pf=%p",
          reinterpret_cast<void*>(p_gt + 14), reinterpret_cast<void*>(wk_call_disp), reinterpret_cast<void*>(p_pf));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_gt)) return 0;
    g_worker_active.store(true, std::memory_order_release);
    if (!tx.apply(kTag, g_patch_wk) || !tx.apply(kTag, g_patch_pf)) {
      g_worker_active.store(false, std::memory_order_release);
      return 0;
    }
    tx.commit();
    return 1;
  }
  restore_patch8(kTag, g_patch_pf);
  g_worker_active.store(false, std::memory_order_release);
  if (!restore_patch8(kTag, g_patch_wk)) return -1;
  for (int i = 0; i < 50 && (g_wk_entered.load(std::memory_order_acquire) != 0 ||
                             g_pending_wb.load(std::memory_order_acquire) > 0); ++i) {
    Sleep(1);
  }
  if (g_wk_entered.load(std::memory_order_acquire) != 0 ||
      g_pending_wb.load(std::memory_order_acquire) > 0) {
    // Keep GT consumer installed until all flag==2 worker writebacks have been consumed.
    return -1;
  }
  return restore_patch8(kTag, g_patch_gt) ? 0 : 1;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[ClothWorkerWriteback]\nWorkerWriteback=%d\nGTSkipped=%d\nGTFallback=%d\nPFSkipped=%d\n",
               g_stat_worker_wb.load(std::memory_order_relaxed),
               g_stat_gt_skipped.load(std::memory_order_relaxed),
               g_stat_gt_fallback.load(std::memory_order_relaxed),
               static_cast<int>(g_stat_pf_skipped));
}

Patch g_patch{
    PatchMeta{
        .key = "ClothWorkerWriteback",
        .subsystem = "Cloth",
        .summary = "Offload ChaosCloth WriteSimulationData to cloth workers and skip empty PhysicsField queries",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    report_stats,
};

} // namespace

void register_cloth_worker_writeback() { register_patch(&g_patch); }

} // namespace ep::patches
