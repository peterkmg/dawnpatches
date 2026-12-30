// ClothWorkerRefToLocal: eliminate dead AddDefaulted stores and offload GetCurrentRefToLocalMatrices
// from GameThread ClothFill to FClothSimulationProxy::Tick on cloth workers.

#include "engine/core.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <emmintrin.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "ClothWorkerRefToLocal";

constexpr std::string_view kPatTickDispatch =
    "45 33 C0 0F 28 F1 48 8B F9 E8 ?? ?? ?? ?? 0F 28 CE 48 8B CF E8 ?? ?? ?? ?? "
    "80 BF 88 01 00 00 00 0F 84";
constexpr std::string_view kPatFillSimCtx =
    "48 89 5C 24 08 57 48 83 EC 30 48 8B 81 50 01 00 00 48 8B D9 F3 0F 10 99 84 01 00 00 "
    "0F 28 D1 48 8B 91 D8 00 00 00 48 8B 89 E0 00 00 00 48 89 44 24 28 C6 44 24 20 00 "
    "E8 ?? ?? ?? ?? 48 8B BB 50";
constexpr std::string_view kPatFillSimCaller =
    "40 88 BB 89 01 00 00 E8 ?? ?? ?? ?? 0F B6 8B 58 01 00 00 85 C9 0F 85";
constexpr std::string_view kPatAddDefSite =
    "45 3B 77 0C 7E 0B 41 8B D6 49 8B CF E8 ?? ?? ?? ?? 41 8B D6 49 8B CF E8 ?? ?? ?? ?? "
    "80 BD 80 03 00 00 00 0F 85 ?? ?? ?? ??";
constexpr std::string_view kPatRtlSite =
    "48 8D 55 80 49 8B CD E8 ?? ?? ?? ?? 48 8B 48 08 4C 8B 30 48 83 60 08 00 48 83 20 00 "
    "48 89 4D A8 48 8D 4D 80 4C 89 75 A0 E8 ?? ?? ?? ?? 45 33 FF 4D 85 F6 74 1F 48 63 47 04 "
    "85 C0 78 17 41 3B 46 08 7D 11 4D 8B 3E 48 69 C8 F0 01 00 00 48 83 C1 40 4C 03 F9 "
    "48 8D 4D A0 E8 ?? ?? ?? ?? 44 8B 47 04 4D 8B CF 48 8B D6 48 8B CB E8 ?? ?? ?? ?? EB";
constexpr std::string_view kPatGetCurRtl =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 41 56 41 57 48 83 EC 30 4D 8B F9 "
    "41 8B E8 48 8B DA 4C 8B F1 E8 ?? ?? ?? ?? 33 FF 48 8B F0 48 85";
constexpr std::string_view kPatUpdRtl =
    "44 89 4C 24 20 4C 89 44 24 18 53 55 56 57 41 54 41 55 41 56 41 57 48 83 EC 78 "
    "48 8B 9A 50 05 00 00 48 8B F2 48 8B F9 48 85 DB 0F 84 B0 02 00 00";
constexpr std::string_view kPatUpdRtlInner =
    "4C 8B DC 49 89 5B 18 49 89 73 20 55 57 41 54 41 56 41 57 49 8D AB E8 FE FF FF "
    "48 81 EC F0 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 48 4C";
constexpr std::string_view kPatProxyTick =
    "48 8B C4 48 89 58 20 55 56 57 48 81 EC C0 00 00 00 0F 29 70 D8 33 FF 48 8B D9 "
    "0F 29 78 C8 44 0F 29 40 B8 44 0F 29 48 A8 44 0F 29 50 98 40 38 B9";

using TArrayRaw = ue::TArray<void>;

struct SharedPtrRaw {
  void* ptr;
  void* ref;
};

using FillWrapFn = void (*)(void* proxy, float dt, std::uint8_t force_flag);
using InitSimFn = void (*)(void* proxy, float dt);
using GetCurRtlFn = void (*)(const void* comp, TArrayRaw* out_rtl, std::int32_t lod_idx, const void* extra_bones);
using UpdRtlInnerFn = void (*)(TArrayRaw* out_rtl, const TArrayRaw* comp_trans, const TArrayRaw* bone_vis,
                               const TArrayRaw* leader_map, const TArrayRaw* ref_inv, const void* ref_skel,
                               const void* render_data, std::int32_t lod_idx, const void* extra_bones,
                               void* out_leader_mapped);
using ProxyTickFn = std::uint8_t (*)(void* proxy);
using WeakGetFn = void* (*)(const void* weak_ptr);
using GetClothLodFn = SharedPtrRaw* (*)(const void* asset, SharedPtrRaw* out_sp);
using RelSharedPtrFn = void (*)(SharedPtrRaw* sp);
using VCallPtrFn = const void* (*)(const void* obj);

constexpr unsigned kNumSlots = 512;
constexpr std::int32_t kMaxVisBones = 512;

struct DeferSlot {
  SRWLOCK lock;
  const void* proxy;
  std::uint8_t* context;
  const void* skinned_asset;
  const void* render_data;
  const TArrayRaw* ref_inv;
  const void* ref_skel;
  const void* expected_out_data;
  const void* expected_bone_data;
  std::int32_t expected_n;
  std::int32_t lod_idx;
  std::atomic<std::int32_t> pending;
  std::int32_t has_vis;
  TArrayRaw vis_arr;
  std::uint8_t vis_buf[kMaxVisBones];
};

DeferSlot g_slots[kNumSlots]{};
constexpr TArrayRaw kEmptyVis{nullptr, 0, 0};

AtomicPatch8 g_patch_tick_disp{}, g_patch_adddef{}, g_patch_get_rtl{}, g_patch_tick{};
std::uintptr_t g_rtl_ret_expected = 0;

FillWrapFn g_orig_fill_wrap = nullptr;
InitSimFn g_orig_init_sim = nullptr;
GetCurRtlFn g_orig_get_rtl = nullptr;
UpdRtlInnerFn g_native_upd_inner = nullptr;
ProxyTickFn g_orig_tick = nullptr;
WeakGetFn g_native_weak_get = nullptr;
VCallPtrFn g_native_get_skinned_asset = nullptr;
GetClothLodFn g_native_get_cloth_lod = nullptr;
RelSharedPtrFn g_native_rel_sp = nullptr;

thread_local const void* tls_active_proxy = nullptr;
thread_local std::uint8_t* tls_active_ctx = nullptr;

std::atomic<std::int64_t> g_st_deferred{0}, g_st_worker_ran{0}, g_st_cancelled{0}, g_st_aborted{0};
std::atomic<std::int64_t> g_st_fb_asset{0}, g_st_fb_override{0};
std::atomic<std::int64_t> g_st_fb_lod{0}, g_st_fb_bnum{0}, g_st_fb_vis{0}, g_st_fb_cap{0}, g_st_fb_slot{0}, g_st_in_flight{0};
std::atomic<bool> g_enabled{false};
std::atomic<std::int32_t> g_disp_entered{0};
std::atomic<std::int32_t> g_rtl_entered{0};
int g_ready = 0;

inline unsigned slot_idx(const void* ctx) {
  auto x = reinterpret_cast<std::uintptr_t>(ctx);
  return static_cast<unsigned>((x >> 6) ^ (x >> 15)) & (kNumSlots - 1);
}

void absjump(std::uint8_t* p, const void* to) {
  p[0] = 0xff;
  p[1] = 0x25;
  std::memset(p + 2, 0, 4);
  std::memcpy(p + 6, &to, 8);
}

void fill_identity_mats(float* dst, std::int32_t count) {
  const __m128 r0 = _mm_setr_ps(1.0f, 0.0f, 0.0f, 0.0f);
  const __m128 r1 = _mm_setr_ps(0.0f, 1.0f, 0.0f, 0.0f);
  const __m128 r2 = _mm_setr_ps(0.0f, 0.0f, 1.0f, 0.0f);
  const __m128 r3 = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
  for (std::int32_t i = 0; i < count; ++i) {
    float* m = dst + static_cast<std::size_t>(i) * 16;
    _mm_storeu_ps(m + 0, r0);
    _mm_storeu_ps(m + 4, r1);
    _mm_storeu_ps(m + 8, r2);
    _mm_storeu_ps(m + 12, r3);
  }
}

bool all_bones_visible(const std::uint8_t* src_comp) {
  std::int32_t read_idx = *reinterpret_cast<const std::int32_t*>(src_comp + 0x610);
  if (static_cast<unsigned>(read_idx) > 1u) return false;
  const auto* trans = reinterpret_cast<const TArrayRaw*>(src_comp + 0x5c8 + static_cast<std::size_t>(read_idx) * 16);
  const auto* vis = reinterpret_cast<const TArrayRaw*>(src_comp + 0x770 + static_cast<std::size_t>(read_idx) * 16);
  if (vis->num != trans->num || vis->num <= 0 || !vis->data) return true;
  const auto* p = static_cast<const std::uint8_t*>(vis->data);
  for (std::int32_t i = 0; i < vis->num; ++i) {
    if (p[i] != 1) return false;
  }
  return true;
}

void clear_slot_locked(DeferSlot* s) {
  s->pending.store(0, std::memory_order_release);
  s->proxy = nullptr;
  s->context = nullptr;
  s->skinned_asset = nullptr;
  s->render_data = nullptr;
  s->ref_inv = nullptr;
  s->ref_skel = nullptr;
  s->expected_out_data = nullptr;
  s->expected_bone_data = nullptr;
  s->expected_n = 0;
  s->lod_idx = -1;
  s->has_vis = 0;
}

void cancel_pending(const std::uint8_t* ctx) {
  if (!ctx) return;
  unsigned base = slot_idx(ctx);
  for (unsigned probe = 0; probe < 8; ++probe) {
    DeferSlot* s = &g_slots[(base + probe) & (kNumSlots - 1)];
    if (s->pending.load(std::memory_order_acquire) == 0) continue;
    AcquireSRWLockExclusive(&s->lock);
    if (s->pending.load(std::memory_order_relaxed) != 0 && s->context == ctx) {
      clear_slot_locked(s);
      g_st_in_flight.fetch_sub(1, std::memory_order_release);
      g_st_cancelled.fetch_add(1, std::memory_order_relaxed);
    }
    ReleaseSRWLockExclusive(&s->lock);
  }
}

void hook_fill_and_init(void* proxy, float dt) {
  g_disp_entered.fetch_add(1, std::memory_order_acq_rel);
  const void* prev_proxy = tls_active_proxy;
  std::uint8_t* prev_ctx = tls_active_ctx;
  std::uint8_t* ctx =
      proxy ? *reinterpret_cast<std::uint8_t* const*>(static_cast<const std::uint8_t*>(proxy) + 0xe0) : nullptr;
  cancel_pending(ctx);
  tls_active_proxy = proxy;
  tls_active_ctx = ctx;
  g_orig_fill_wrap(proxy, dt, 0);
  tls_active_proxy = prev_proxy;
  tls_active_ctx = prev_ctx;
  g_orig_init_sim(proxy, dt);
  // If InitializeSimulation declined to dispatch a worker task (suspended, dt <= 0, invalid LOD, etc.),
  // immediately cancel any deferred record for this context so zero stale entries survive a skipped tick.
  if (proxy) {
    const auto* p = static_cast<const std::uint8_t*>(proxy);
    if (p[0x188] == 0) {
      auto* cur_ctx = *reinterpret_cast<std::uint8_t* const*>(p + 0xe0);
      cancel_pending(cur_ctx);
      if (ctx && cur_ctx != ctx) cancel_pending(ctx);
    }
  }
  g_disp_entered.fetch_sub(1, std::memory_order_release);
}

void hook_get_cur_rtl(const void* comp, TArrayRaw* out_rtl, std::int32_t lod_idx, const void* extra_bones) {
  g_rtl_entered.fetch_add(1, std::memory_order_acq_rel);
  std::uint8_t* ctx = tls_active_ctx;
  const void* proxy = tls_active_proxy;
  // Clear any prior pending entry across all probe slots before either native fallback or fresh deferral,
  // even when FillSimulationContext is called outside Tick_GameThread.
  if (out_rtl && reinterpret_cast<std::uintptr_t>(out_rtl) >= 0x88) {
    cancel_pending(reinterpret_cast<const std::uint8_t*>(out_rtl) - 0x88);
  }
  if (!g_enabled.load(std::memory_order_acquire) || !ctx || !proxy ||
      reinterpret_cast<std::uint8_t*>(out_rtl) != ctx + 0x88 || !comp || lod_idx < 0) {
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }

  const auto* c = static_cast<const std::uint8_t*>(comp);
  const void* asset = g_native_get_skinned_asset(comp);
  if (!asset) {
    g_st_fb_asset.fetch_add(1, std::memory_order_relaxed);
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }

  void* const* comp_vtbl = *reinterpret_cast<void* const* const*>(c);
  const auto* override_sp = static_cast<const void* const*>(reinterpret_cast<VCallPtrFn>(comp_vtbl[0xb80 / 8])(comp));
  if (override_sp && *override_sp != nullptr) {
    g_st_fb_override.fetch_add(1, std::memory_order_relaxed);
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }

  void* const* asset_vtbl = *reinterpret_cast<void* const* const*>(asset);
  const void* render_data = reinterpret_cast<VCallPtrFn>(asset_vtbl[0x3b0 / 8])(asset);
  const void* ref_skel = reinterpret_cast<VCallPtrFn>(asset_vtbl[0x330 / 8])(asset);
  const auto* ref_inv = static_cast<const TArrayRaw*>(reinterpret_cast<VCallPtrFn>(asset_vtbl[0x390 / 8])(asset));
  if (!render_data || !ref_skel || !ref_inv || ref_inv->num <= 0 ||
      lod_idx >= *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(render_data) + 8)) {
    g_st_fb_lod.fetch_add(1, std::memory_order_relaxed);
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }

  const auto* bone_trans = reinterpret_cast<const TArrayRaw*>(ctx + 0x78);
  if (bone_trans->num < ref_inv->num || !bone_trans->data) {
    g_st_fb_bnum.fetch_add(1, std::memory_order_relaxed);
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }
  if (out_rtl->max < ref_inv->num || !out_rtl->data) {
    g_st_fb_cap.fetch_add(1, std::memory_order_relaxed);
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }

  const std::uint8_t* vis_src = c;
  const TArrayRaw* lbm = nullptr;
  if (*reinterpret_cast<const std::int32_t*>(c + 0x564) != 0) {
    const auto* leader = static_cast<const std::uint8_t*>(g_native_weak_get(c + 0x560));
    const auto* cand_lbm = reinterpret_cast<const TArrayRaw*>(c + 0x638);
    if (leader && cand_lbm->num == *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(ref_skel) + 0x28)) {
      vis_src = leader;
      lbm = cand_lbm;
    }
  }
  bool need_vis = !all_bones_visible(vis_src);
  if (need_vis && bone_trans->num > kMaxVisBones) {
    g_st_fb_vis.fetch_add(1, std::memory_order_relaxed);
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }

  // Because cancel_pending(ctx) already cleared all 8 probe slots for ctx, the first empty slot is unique.
  unsigned base = slot_idx(ctx);
  DeferSlot* chosen = nullptr;
  for (unsigned probe = 0; probe < 8; ++probe) {
    DeferSlot* s = &g_slots[(base + probe) & (kNumSlots - 1)];
    AcquireSRWLockExclusive(&s->lock);
    if (s->pending.load(std::memory_order_relaxed) == 0) {
      chosen = s;
      break;
    }
    ReleaseSRWLockExclusive(&s->lock);
  }
  if (!chosen) {
    g_st_fb_slot.fetch_add(1, std::memory_order_relaxed);
    g_rtl_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_rtl(comp, out_rtl, lod_idx, extra_bones);
    return;
  }

  chosen->proxy = proxy;
  chosen->context = ctx;
  chosen->skinned_asset = asset;
  chosen->render_data = render_data;
  chosen->ref_inv = ref_inv;
  chosen->ref_skel = ref_skel;
  chosen->expected_out_data = out_rtl->data;
  chosen->expected_bone_data = bone_trans->data;
  chosen->expected_n = ref_inv->num;
  chosen->lod_idx = lod_idx;
  chosen->has_vis = need_vis ? 1 : 0;
  if (need_vis) {
    std::int32_t read_idx = *reinterpret_cast<const std::int32_t*>(vis_src + 0x610);
    const auto* vis = reinterpret_cast<const TArrayRaw*>(vis_src + 0x770 + static_cast<std::size_t>(read_idx) * 16);
    const auto* vp = static_cast<const std::uint8_t*>(vis->data);
    std::int32_t nb = bone_trans->num;
    if (lbm && lbm->data) {
      const auto* map = static_cast<const std::int32_t*>(lbm->data);
      for (std::int32_t i = 0; i < nb; ++i) {
        std::int32_t li = (i < lbm->num) ? map[i] : -1;
        chosen->vis_buf[i] = (li >= 0 && li < vis->num) ? vp[li] : 1;
      }
    } else {
      for (std::int32_t i = 0; i < nb; ++i) chosen->vis_buf[i] = (i < vis->num) ? vp[i] : 1;
    }
    chosen->vis_arr = {chosen->vis_buf, nb, kMaxVisBones};
  }
  g_st_in_flight.fetch_add(1, std::memory_order_acq_rel);
  chosen->pending.store(1, std::memory_order_release);
  ReleaseSRWLockExclusive(&chosen->lock);
  g_st_deferred.fetch_add(1, std::memory_order_relaxed);
  g_rtl_entered.fetch_sub(1, std::memory_order_release);
}

std::uint8_t hook_proxy_tick(void* proxy) {
  if (proxy) {
    auto* ctx = *reinterpret_cast<std::uint8_t* const*>(static_cast<const std::uint8_t*>(proxy) + 0xe0);
    if (ctx) {
      unsigned base = slot_idx(ctx);
      for (unsigned probe = 0; probe < 8; ++probe) {
        DeferSlot* s = &g_slots[(base + probe) & (kNumSlots - 1)];
        if (s->pending.load(std::memory_order_acquire) != 0) {
          const void *asset = nullptr, *render_data = nullptr, *ref_skel = nullptr;
          const void *expected_out_data = nullptr, *expected_bone_data = nullptr;
          const TArrayRaw* ref_inv = nullptr;
          std::int32_t lod_idx = -1, expected_n = 0;
          bool run = false, has_vis = false, stale_proxy = false;
          TArrayRaw local_vis{nullptr, 0, 0};
          std::uint8_t local_vis_buf[kMaxVisBones];
          AcquireSRWLockExclusive(&s->lock);
          if (s->pending.load(std::memory_order_relaxed) != 0 && s->context == ctx) {
            if (s->proxy == proxy) {
              asset = s->skinned_asset;
              render_data = s->render_data;
              ref_inv = s->ref_inv;
              ref_skel = s->ref_skel;
              expected_out_data = s->expected_out_data;
              expected_bone_data = s->expected_bone_data;
              expected_n = s->expected_n;
              lod_idx = s->lod_idx;
              has_vis = (s->has_vis != 0);
              if (has_vis && s->vis_arr.num > 0 && s->vis_arr.num <= kMaxVisBones) {
                std::memcpy(local_vis_buf, s->vis_buf, static_cast<std::size_t>(s->vis_arr.num));
                local_vis = {local_vis_buf, s->vis_arr.num, kMaxVisBones};
              }
              run = true;
            } else {
              stale_proxy = true;
            }
            clear_slot_locked(s);
          }
          ReleaseSRWLockExclusive(&s->lock);
          if (stale_proxy) {
            g_st_aborted.fetch_add(1, std::memory_order_relaxed);
            g_st_in_flight.fetch_sub(1, std::memory_order_release);
            continue;
          }
          if (run) {
            auto* out_rtl = reinterpret_cast<TArrayRaw*>(ctx + 0x88);
            const auto* bone_trans = reinterpret_cast<const TArrayRaw*>(ctx + 0x78);
            // Revalidate output buffer, bone buffer, and bone count before writing a single byte.
            if (!out_rtl->data || out_rtl->data != expected_out_data ||
                expected_n <= 0 || out_rtl->max < expected_n ||
                !bone_trans->data || bone_trans->data != expected_bone_data ||
                bone_trans->num < expected_n || !ref_inv || ref_inv->num != expected_n) {
              g_st_aborted.fetch_add(1, std::memory_order_relaxed);
              g_st_in_flight.fetch_sub(1, std::memory_order_release);
              break;
            }
            out_rtl->num = expected_n;
            fill_identity_mats(static_cast<float*>(out_rtl->data), expected_n);

            SharedPtrRaw sp{nullptr, nullptr};
            g_native_get_cloth_lod(asset, &sp);
            const void* extra_bones = nullptr;
            if (sp.ptr && lod_idx >= 0 && lod_idx < *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(sp.ptr) + 8)) {
              auto arr = *static_cast<const std::uintptr_t*>(sp.ptr);
              extra_bones = reinterpret_cast<const void*>(arr + static_cast<std::int64_t>(lod_idx) * 0x1f0 + 0x40);
            }
            g_native_upd_inner(out_rtl, bone_trans, has_vis ? &local_vis : &kEmptyVis, nullptr,
                               ref_inv, ref_skel, render_data, lod_idx, extra_bones, nullptr);
            g_native_rel_sp(&sp);
            g_st_worker_ran.fetch_add(1, std::memory_order_relaxed);
            g_st_in_flight.fetch_sub(1, std::memory_order_release);
            break;
          }
        }
      }
    }
  }
  return g_orig_tick(proxy);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t f_tick_disp = find_unique(kTag, kPatTickDispatch);
  std::uintptr_t f_fill_sim = find_unique(kTag, kPatFillSimCtx);
  std::uintptr_t f_fill_caller = find_unique(kTag, kPatFillSimCaller);
  std::uintptr_t f_adddef = find_unique(kTag, kPatAddDefSite);
  std::uintptr_t f_rtl_site = find_unique(kTag, kPatRtlSite);
  std::uintptr_t f_get_rtl = find_unique(kTag, kPatGetCurRtl);
  std::uintptr_t f_upd_rtl = find_unique(kTag, kPatUpdRtl);
  std::uintptr_t f_upd_in = find_unique(kTag, kPatUpdRtlInner);
  std::uintptr_t f_tick = find_unique(kTag, kPatProxyTick);
  if (!f_tick_disp || !f_fill_sim || !f_fill_caller || !f_adddef || !f_rtl_site || !f_get_rtl ||
      !f_upd_rtl || !f_upd_in || !f_tick) {
    return false;
  }

  std::uintptr_t fill_wrap_disp = f_tick_disp + 10;
  std::uintptr_t init_sim_disp = f_tick_disp + 21;
  std::uintptr_t fill_wrap_fn = rel32_target(fill_wrap_disp);
  std::uintptr_t init_sim_fn = rel32_target(init_sim_disp);
  std::uintptr_t fill_call_disp = f_fill_caller + 8;
  std::uintptr_t adddef_call = f_adddef + 23;
  std::uintptr_t orig_adddef_fn = rel32_target(adddef_call + 1);
  std::uintptr_t get_cloth_lod_va = rel32_target(f_rtl_site + 8);
  std::uintptr_t rel_sp_va = rel32_target(f_rtl_site + 41);
  std::uintptr_t rtl_call_target = rel32_target(f_rtl_site + 107);
  std::uintptr_t rtl_ret = f_rtl_site + 111;

  std::uintptr_t cloth_fill_fn = rel32_target(f_fill_sim + 56);
  std::uintptr_t weak_get_call = f_adddef - 0x45;
  if (f_fill_caller <= fill_wrap_fn || f_fill_caller - fill_wrap_fn > 0x80 ||
      rel32_target(fill_call_disp) != f_fill_sim ||
      *reinterpret_cast<const std::uint8_t*>(weak_get_call) != 0xe8 ||
      *reinterpret_cast<const std::uint8_t*>(f_get_rtl + 0x24) != 0xe8 ||
      *reinterpret_cast<const std::uint8_t*>(f_upd_rtl + 0xc5) != 0x48 ||
      *reinterpret_cast<const std::uint8_t*>(f_upd_rtl + 0xc6) != 0x8d ||
      *reinterpret_cast<const std::uint8_t*>(f_upd_rtl + 0x203) != 0xe8 ||
      rel32_target(f_upd_rtl + 0x204) != f_upd_in ||
      rtl_call_target != f_get_rtl || rel32_target(f_rtl_site + 89) != rel_sp_va ||
      cloth_fill_fn >= f_adddef || f_adddef - cloth_fill_fn > 0x400) {
    log_msg(kTag, "linkage verification failed");
    return false;
  }

  std::uintptr_t weak_get_va = rel32_target(weak_get_call + 1);
  std::uintptr_t get_asset_va = rel32_target(f_get_rtl + 0x25);

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, f_tick_disp, 0x200);
  if (!cave) return false;

  // Single atomic hook in Tick_GameThread at f_tick_disp+3 (`movaps xmm6,xmm1; mov rdi,rcx; call FillWrap; ...`):
  // preserves xmm6=dt and rdi=proxy, invokes hook_fill_and_init(proxy, dt), and resumes at `cmp byte ptr [rdi+0x188], 0`.
  // Site alignment: GOG mod8==0 (8B CAS), Steam mod16==4 (16B CAS).
  std::uintptr_t tick_disp_site = f_tick_disp + 3;
  std::uintptr_t tick_disp_ret = f_tick_disp + 25;
  std::uint8_t* disp_cave = cave + 0x00;
  std::memcpy(disp_cave, reinterpret_cast<const void*>(tick_disp_site), 6); // movaps xmm6,xmm1; mov rdi,rcx
  auto fn_disp = reinterpret_cast<std::uintptr_t>(&hook_fill_and_init);
  disp_cave[6] = 0x48;
  disp_cave[7] = 0xb8;
  std::memcpy(disp_cave + 8, &fn_disp, 8);
  disp_cave[16] = 0xff;
  disp_cave[17] = 0xd0; // call rax
  auto disp_cave_end = reinterpret_cast<std::uintptr_t>(disp_cave + 23);
  if (!fits_rel32(disp_cave_end, tick_disp_ret)) return false;
  auto disp_back =
      static_cast<std::int32_t>(static_cast<std::int64_t>(tick_disp_ret) - static_cast<std::int64_t>(disp_cave_end));
  disp_cave[18] = 0xe9;
  std::memcpy(disp_cave + 19, &disp_back, 4);
  g_orig_fill_wrap = reinterpret_cast<FillWrapFn>(fill_wrap_fn);
  g_orig_init_sim = reinterpret_cast<InitSimFn>(init_sim_fn);

  // Patch right AFTER `44 8B 47 04` (`mov r8d, [rdi+4]` at f_rtl_site+93) at f_rtl_site+97
  // (`4D 8B CF 48 8B D6 48 8B CB`, mod8 == 3 -> single 8-byte atomic write on both GOG and Steam),
  // preserving native r8d LOD load intact and replaying the remaining 9 setup bytes in the cave.
  std::uintptr_t rtl_patch_site = f_rtl_site + 97;
  if (!match_bytes(f_rtl_site + 93, "44 8B 47 04 4D 8B CF 48 8B D6 48 8B CB E8")) {
    log_msg(kTag, "GetCurrentRefToLocalMatrices arg setup bytes mismatch");
    return false;
  }
  std::uint8_t* rtl_cave = cave + 0x60;
  std::memcpy(rtl_cave, reinterpret_cast<const void*>(rtl_patch_site), 9); // mov r9,r15; mov rdx,rsi; mov rcx,rbx
  auto fn_rtl = reinterpret_cast<std::uintptr_t>(&hook_get_cur_rtl);
  rtl_cave[9] = 0x48;
  rtl_cave[10] = 0xb8;
  std::memcpy(rtl_cave + 11, &fn_rtl, 8);
  rtl_cave[19] = 0xff;
  rtl_cave[20] = 0xd0; // call rax
  auto rtl_cave_end = reinterpret_cast<std::uintptr_t>(rtl_cave + 26);
  if (!fits_rel32(rtl_cave_end, rtl_ret)) return false;
  auto rtl_back = static_cast<std::int32_t>(static_cast<std::int64_t>(rtl_ret) - static_cast<std::int64_t>(rtl_cave_end));
  rtl_cave[21] = 0xe9;
  std::memcpy(rtl_cave + 22, &rtl_back, 4);
  g_orig_get_rtl = reinterpret_cast<GetCurRtlFn>(f_get_rtl);

  absjump(cave + 0xc0, reinterpret_cast<const void*>(&hook_proxy_tick));
  std::memcpy(cave + 0xe0, reinterpret_cast<const void*>(f_tick), 7);
  absjump(cave + 0xe7, reinterpret_cast<const void*>(f_tick + 7));
  g_orig_tick = reinterpret_cast<ProxyTickFn>(cave + 0xe0);

  constexpr std::uint8_t kAddDefStub[] = {
      0x80, 0xbd, 0x80, 0x03, 0x00, 0x00, 0x00,
      0x75, 0x16,
      0x48, 0x85, 0xf6,
      0x74, 0x11,
      0x83, 0x79, 0x08, 0x00,
      0x75, 0x0b,
      0x3b, 0x51, 0x0c,
      0x77, 0x06,
      0x89, 0x51, 0x08,
      0x31, 0xc0,
      0xc3,
  };
  std::uint8_t* adddef_stub = cave + 0x120;
  std::memcpy(adddef_stub, kAddDefStub, sizeof(kAddDefStub));
  absjump(adddef_stub + sizeof(kAddDefStub), reinterpret_cast<const void*>(orig_adddef_fn));

  if (!NearCodeSlab::seal_rx(cave, 0x200)) return false;

  if (!prepare_jmp5(tick_disp_site, disp_cave, g_patch_tick_disp) ||
      !prepare_jmp5(rtl_patch_site, rtl_cave, g_patch_get_rtl) ||
      !prepare_jmp5(f_tick, cave + 0xc0, g_patch_tick) ||
      !prepare_call_redirect(adddef_call + 1, adddef_stub, g_patch_adddef)) {
    log_msg(kTag, "patch preparation failed");
    return false;
  }

  for (auto& s : g_slots) InitializeSRWLock(&s.lock);
  g_native_upd_inner = reinterpret_cast<UpdRtlInnerFn>(f_upd_in);
  g_native_weak_get = reinterpret_cast<WeakGetFn>(weak_get_va);
  g_native_get_skinned_asset = reinterpret_cast<VCallPtrFn>(get_asset_va);
  g_native_get_cloth_lod = reinterpret_cast<GetClothLodFn>(get_cloth_lod_va);
  g_native_rel_sp = reinterpret_cast<RelSharedPtrFn>(rel_sp_va);
  g_rtl_ret_expected = rtl_ret;

  g_ready = 1;
  log_msg(kTag, "ready tick_disp=%p adddef=%p rtl_site=%p tick=%p",
          reinterpret_cast<void*>(tick_disp_site), reinterpret_cast<void*>(adddef_call),
          reinterpret_cast<void*>(rtl_patch_site), reinterpret_cast<void*>(f_tick));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_tick) || !tx.apply(kTag, g_patch_adddef)) {
      return 0;
    }
    g_enabled.store(true, std::memory_order_release);
    if (!tx.apply(kTag, g_patch_get_rtl) || !tx.apply(kTag, g_patch_tick_disp)) {
      g_enabled.store(false, std::memory_order_release);
      return 0;
    }
    tx.commit();
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  restore_patch8(kTag, g_patch_tick_disp);
  restore_patch8(kTag, g_patch_get_rtl);
  restore_patch8(kTag, g_patch_adddef);
  for (int i = 0; i < 50 && (g_disp_entered.load(std::memory_order_acquire) != 0 ||
                             g_rtl_entered.load(std::memory_order_acquire) != 0 ||
                             g_st_in_flight.load(std::memory_order_acquire) > 0); ++i) {
    Sleep(1);
  }
  if (g_disp_entered.load(std::memory_order_acquire) != 0 ||
      g_rtl_entered.load(std::memory_order_acquire) != 0 ||
      g_st_in_flight.load(std::memory_order_acquire) > 0) {
    log_msg(kTag, "deferring tick hook teardown while %lld cloth context(s) remain pending",
            static_cast<long long>(g_st_in_flight.load(std::memory_order_acquire)));
    return -1;
  }
  return restore_patch8(kTag, g_patch_tick) ? 0 : 1;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[ClothWorkerRefToLocal]\nDeferred=%lld\nWorkerRan=%lld\nCancelled=%lld\nAborted=%lld\nInFlight=%lld\n",
               static_cast<long long>(g_st_deferred.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_worker_ran.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_cancelled.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_aborted.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_in_flight.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "ClothWorkerRefToLocal",
        .subsystem = "Cloth",
        .summary = "Skip dead BoneTransforms identity fills and offload RefToLocal calculation to cloth workers",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {.cmpxchg16b = true},
        .default_on = true,
    },
    set_enabled,
    nullptr,
    report_stats,
};

namespace self_test_impl {

struct MockState {
  int orig_rtl_calls = 0;
  int upd_inner_calls = 0;
  int orig_tick_calls = 0;
  std::uint8_t next_dispatch = 1;
  const void* comp = nullptr;
  const void* asset = nullptr;
  const void* render_data = nullptr;
  const void* ref_skel = nullptr;
  const TArrayRaw* ref_inv = nullptr;
  void* override_ptr = nullptr;
};

MockState* g_mock = nullptr;

const void* mock_get_skinned_asset(const void*) { return g_mock->asset; }
const void* mock_get_override(const void*) { return &g_mock->override_ptr; }
const void* mock_get_render_data(const void*) { return g_mock->render_data; }
const void* mock_get_ref_skel(const void*) { return g_mock->ref_skel; }
const void* mock_get_ref_inv(const void*) { return g_mock->ref_inv; }
void mock_orig_get_rtl(const void*, TArrayRaw*, std::int32_t, const void*) { ++g_mock->orig_rtl_calls; }
SharedPtrRaw* mock_get_cloth_lod(const void*, SharedPtrRaw* sp) {
  sp->ptr = nullptr;
  sp->ref = nullptr;
  return sp;
}
void mock_rel_sp(SharedPtrRaw*) {}
void mock_upd_inner(TArrayRaw*, const TArrayRaw*, const TArrayRaw*, const TArrayRaw*, const TArrayRaw*, const void*,
                    const void*, std::int32_t, const void*, void*) {
  ++g_mock->upd_inner_calls;
}
std::uint8_t mock_orig_tick(void*) {
  ++g_mock->orig_tick_calls;
  return 1;
}
void mock_fill_wrap(void* proxy, float, std::uint8_t) {
  auto* p = static_cast<std::uint8_t*>(proxy);
  p[0x188] = 0;
  auto* ctx = *reinterpret_cast<std::uint8_t**>(p + 0xe0);
  auto* out_rtl = reinterpret_cast<TArrayRaw*>(ctx + 0x88);
  hook_get_cur_rtl(g_mock->comp, out_rtl, 0, nullptr);
}
void mock_init_sim(void* proxy, float) {
  static_cast<std::uint8_t*>(proxy)[0x188] = g_mock->next_dispatch;
}

bool run() {
  for (auto& s : g_slots) InitializeSRWLock(&s.lock);
  auto saved_fill = g_orig_fill_wrap;
  auto saved_init = g_orig_init_sim;
  auto saved_rtl = g_orig_get_rtl;
  auto saved_upd = g_native_upd_inner;
  auto saved_tick = g_orig_tick;
  auto saved_asset = g_native_get_skinned_asset;
  auto saved_lod = g_native_get_cloth_lod;
  auto saved_rel = g_native_rel_sp;
  bool saved_en = g_enabled.load(std::memory_order_relaxed);
  auto saved_def = g_st_deferred.load(), saved_run = g_st_worker_ran.load();
  auto saved_can = g_st_cancelled.load(), saved_abt = g_st_aborted.load();
  auto saved_inf = g_st_in_flight.load();

  g_orig_fill_wrap = &mock_fill_wrap;
  g_orig_init_sim = &mock_init_sim;
  g_orig_get_rtl = &mock_orig_get_rtl;
  g_native_upd_inner = &mock_upd_inner;
  g_orig_tick = &mock_orig_tick;
  g_native_get_skinned_asset = &mock_get_skinned_asset;
  g_native_get_cloth_lod = &mock_get_cloth_lod;
  g_native_rel_sp = &mock_rel_sp;
  g_enabled.store(true, std::memory_order_release);
  g_st_deferred.store(0);
  g_st_worker_ran.store(0);
  g_st_cancelled.store(0);
  g_st_aborted.store(0);
  g_st_in_flight.store(0);

  void* comp_vtbl[0xc00 / 8]{};
  comp_vtbl[0xb80 / 8] = reinterpret_cast<void*>(&mock_get_override);
  void* asset_vtbl[0x400 / 8]{};
  asset_vtbl[0x330 / 8] = reinterpret_cast<void*>(&mock_get_ref_skel);
  asset_vtbl[0x390 / 8] = reinterpret_cast<void*>(&mock_get_ref_inv);
  asset_vtbl[0x3b0 / 8] = reinterpret_cast<void*>(&mock_get_render_data);

  alignas(64) std::uint8_t comp_mem[0x800]{};
  *reinterpret_cast<void***>(comp_mem) = comp_vtbl;
  alignas(64) std::uint8_t asset_mem[64]{};
  *reinterpret_cast<void***>(asset_mem) = asset_vtbl;
  alignas(64) std::uint8_t render_data_mem[32]{};
  *reinterpret_cast<std::int32_t*>(render_data_mem + 8) = 2; // 2 LODs
  alignas(64) std::uint8_t ref_skel_mem[64]{};

  constexpr std::int32_t kBones = 4;
  alignas(64) float out_buf[kBones * 16]{};
  alignas(64) float alt_buf[kBones * 16]{};
  alignas(64) std::uint8_t bone_buf[kBones * 64]{};
  alignas(64) std::uint8_t alt_bone_buf[kBones * 64]{};
  TArrayRaw ref_inv{bone_buf, kBones, kBones};

  MockState mock{};
  mock.comp = comp_mem;
  mock.asset = asset_mem;
  mock.render_data = render_data_mem;
  mock.ref_skel = ref_skel_mem;
  mock.ref_inv = &ref_inv;
  g_mock = &mock;

  alignas(64) std::uint8_t ctx[0x100]{};
  alignas(64) std::uint8_t proxy_a[0x200]{};
  alignas(64) std::uint8_t proxy_b[0x200]{};
  *reinterpret_cast<std::uint8_t**>(proxy_a + 0xe0) = ctx;
  *reinterpret_cast<std::uint8_t**>(proxy_b + 0xe0) = ctx;

  auto* bone_trans = reinterpret_cast<TArrayRaw*>(ctx + 0x78);
  auto* out_rtl = reinterpret_cast<TArrayRaw*>(ctx + 0x88);
  auto reset_ctx = [&]() {
    *bone_trans = {bone_buf, kBones, kBones};
    *out_rtl = {out_buf, 0, kBones};
    for (float& v : out_buf) v = -7.0f;
    for (float& v : alt_buf) v = -9.0f;
  };

  bool ok = true;

  // 1. Dispatched tick defers on GT and executes on worker.
  reset_ctx();
  mock.next_dispatch = 1;
  hook_fill_and_init(proxy_a, 0.016f);
  ok &= (g_st_deferred.load() == 1 && g_st_in_flight.load() == 1 && mock.orig_rtl_calls == 0);
  hook_proxy_tick(proxy_a);
  ok &= (g_st_worker_ran.load() == 1 && g_st_in_flight.load() == 0 && mock.upd_inner_calls == 1 &&
         out_rtl->num == kBones && out_buf[0] == 1.0f && out_buf[5] == 1.0f);

  // 2. Skipped tick (proxy[0x188] == 0) cancels immediately on GT.
  reset_ctx();
  mock.next_dispatch = 0;
  hook_fill_and_init(proxy_a, 0.0f);
  ok &= (g_st_deferred.load() == 2 && g_st_cancelled.load() == 1 && g_st_in_flight.load() == 0);
  hook_proxy_tick(proxy_a);
  ok &= (g_st_worker_ran.load() == 1 && mock.upd_inner_calls == 1 && out_buf[0] == -7.0f);

  // 3. External caller outside Tick_GameThread runs native synchronously and clears any pending slot.
  reset_ctx();
  mock.next_dispatch = 1;
  hook_fill_and_init(proxy_a, 0.016f);
  ok &= (g_st_in_flight.load() == 1);
  hook_get_cur_rtl(comp_mem, out_rtl, 0, nullptr);
  ok &= (mock.orig_rtl_calls == 1 && g_st_in_flight.load() == 0 && g_st_cancelled.load() == 2);

  // 4. Probe-hole non-duplication & native fallback clears slot at probe > 0 without touching colliding slot.
  reset_ctx();
  unsigned base = slot_idx(ctx);
  DeferSlot* collider = &g_slots[base];
  collider->proxy = proxy_b;
  collider->context = ctx + 0x10; // colliding different context at probe 0
  collider->pending.store(1, std::memory_order_release);
  g_st_in_flight.fetch_add(1);
  mock.next_dispatch = 1;
  hook_fill_and_init(proxy_a, 0.016f); // inserts ctx at probe 1
  ok &= (g_slots[(base + 1) & (kNumSlots - 1)].pending.load() == 1 && g_st_in_flight.load() == 2);
  out_rtl->max = kBones - 1; // force native fallback on next fill
  hook_fill_and_init(proxy_a, 0.016f);
  ok &= (g_slots[(base + 1) & (kNumSlots - 1)].pending.load() == 0 && collider->pending.load() == 1 &&
         g_st_in_flight.load() == 1);
  clear_slot_locked(collider);
  g_st_in_flight.fetch_sub(1);

  // 5. Proxy mismatch (context address reused by another proxy) aborts with zero writes.
  reset_ctx();
  mock.next_dispatch = 1;
  hook_fill_and_init(proxy_a, 0.016f);
  hook_proxy_tick(proxy_b);
  ok &= (g_st_aborted.load() == 1 && g_st_in_flight.load() == 0 && out_buf[0] == -7.0f);

  // 6. Reallocated output buffer or bone buffer aborts with zero writes.
  reset_ctx();
  mock.next_dispatch = 1;
  hook_fill_and_init(proxy_a, 0.016f);
  out_rtl->data = alt_buf;
  hook_proxy_tick(proxy_a);
  ok &= (g_st_aborted.load() == 2 && g_st_in_flight.load() == 0 && alt_buf[0] == -9.0f && out_buf[0] == -7.0f);

  reset_ctx();
  mock.next_dispatch = 1;
  hook_fill_and_init(proxy_a, 0.016f);
  bone_trans->data = alt_bone_buf;
  hook_proxy_tick(proxy_a);
  ok &= (g_st_aborted.load() == 3 && g_st_in_flight.load() == 0 && out_buf[0] == -7.0f);

  for (auto& s : g_slots) clear_slot_locked(&s);
  g_mock = nullptr;
  g_orig_fill_wrap = saved_fill;
  g_orig_init_sim = saved_init;
  g_orig_get_rtl = saved_rtl;
  g_native_upd_inner = saved_upd;
  g_orig_tick = saved_tick;
  g_native_get_skinned_asset = saved_asset;
  g_native_get_cloth_lod = saved_lod;
  g_native_rel_sp = saved_rel;
  g_enabled.store(saved_en, std::memory_order_release);
  g_st_deferred.store(saved_def);
  g_st_worker_ran.store(saved_run);
  g_st_cancelled.store(saved_can);
  g_st_aborted.store(saved_abt);
  g_st_in_flight.store(saved_inf);
  return ok;
}

} // namespace self_test_impl

} // namespace

bool test_cloth_worker_reftolocal_lifecycle() { return self_test_impl::run(); }

void register_cloth_worker_reftolocal() { register_patch(&g_patch); }

} // namespace ep::patches
