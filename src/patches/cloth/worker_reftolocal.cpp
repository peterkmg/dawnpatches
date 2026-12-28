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

using FillSimCtxFn = void (*)(void* proxy, float dt);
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
  std::uint8_t* context;
  const void* skinned_asset;
  const void* render_data;
  const TArrayRaw* ref_inv;
  const void* ref_skel;
  std::int32_t lod_idx;
  std::atomic<std::int32_t> pending;
  std::int32_t has_vis;
  TArrayRaw vis_arr;
  std::uint8_t vis_buf[kMaxVisBones];
};

DeferSlot g_slots[kNumSlots]{};
constexpr TArrayRaw kEmptyVis{nullptr, 0, 0};

AtomicPatch8 g_patch_fill{}, g_patch_adddef{}, g_patch_get_rtl{}, g_patch_tick{};
std::uintptr_t g_rtl_ret_expected = 0;

FillSimCtxFn g_orig_fill_sim = nullptr;
GetCurRtlFn g_orig_get_rtl = nullptr;
UpdRtlInnerFn g_native_upd_inner = nullptr;
ProxyTickFn g_orig_tick = nullptr;
WeakGetFn g_native_weak_get = nullptr;
VCallPtrFn g_native_get_skinned_asset = nullptr;
GetClothLodFn g_native_get_cloth_lod = nullptr;
RelSharedPtrFn g_native_rel_sp = nullptr;

thread_local std::uint8_t* tls_active_ctx = nullptr;

std::atomic<std::int64_t> g_st_deferred{0}, g_st_worker_ran{0}, g_st_fb_asset{0}, g_st_fb_override{0};
std::atomic<std::int64_t> g_st_fb_lod{0}, g_st_fb_bnum{0}, g_st_fb_vis{0}, g_st_fb_cap{0}, g_st_fb_slot{0}, g_st_in_flight{0};
std::atomic<bool> g_enabled{false};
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

void hook_fill_sim_ctx(void* proxy, float dt) {
  std::uint8_t* prev = tls_active_ctx;
  tls_active_ctx = proxy ? *reinterpret_cast<std::uint8_t* const*>(static_cast<const std::uint8_t*>(proxy) + 0xe0) : nullptr;
  g_orig_fill_sim(proxy, dt);
  tls_active_ctx = prev;
}

void hook_get_cur_rtl(const void* comp, TArrayRaw* out_rtl, std::int32_t lod_idx, const void* extra_bones) {
  g_rtl_entered.fetch_add(1, std::memory_order_acq_rel);
  std::uint8_t* ctx = tls_active_ctx;
  if (!g_enabled.load(std::memory_order_acquire) || !ctx ||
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

  unsigned base = slot_idx(ctx);
  DeferSlot* chosen = nullptr;
  bool was_pending = false;
  for (unsigned probe = 0; probe < 8; ++probe) {
    DeferSlot* s = &g_slots[(base + probe) & (kNumSlots - 1)];
    AcquireSRWLockExclusive(&s->lock);
    bool sp = s->pending.load(std::memory_order_relaxed) != 0;
    if (!sp || s->context == ctx) {
      chosen = s;
      was_pending = sp;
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

  chosen->context = ctx;
  chosen->skinned_asset = asset;
  chosen->render_data = render_data;
  chosen->ref_inv = ref_inv;
  chosen->ref_skel = ref_skel;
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
  if (!was_pending) g_st_in_flight.fetch_add(1, std::memory_order_acq_rel);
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
          const TArrayRaw* ref_inv = nullptr;
          std::int32_t lod_idx = -1;
          bool run = false, has_vis = false;
          TArrayRaw local_vis{nullptr, 0, 0};
          std::uint8_t local_vis_buf[kMaxVisBones];
          AcquireSRWLockExclusive(&s->lock);
          if (s->pending.load(std::memory_order_relaxed) != 0 && s->context == ctx) {
            asset = s->skinned_asset;
            render_data = s->render_data;
            ref_inv = s->ref_inv;
            ref_skel = s->ref_skel;
            lod_idx = s->lod_idx;
            has_vis = (s->has_vis != 0);
            if (has_vis && s->vis_arr.num > 0 && s->vis_arr.num <= kMaxVisBones) {
              std::memcpy(local_vis_buf, s->vis_buf, static_cast<std::size_t>(s->vis_arr.num));
              local_vis = {local_vis_buf, s->vis_arr.num, kMaxVisBones};
            }
            s->pending.store(0, std::memory_order_release);
            s->context = nullptr;
            run = true;
          }
          ReleaseSRWLockExclusive(&s->lock);
          if (run) {
            auto* out_rtl = reinterpret_cast<TArrayRaw*>(ctx + 0x88);
            const auto* bone_trans = reinterpret_cast<const TArrayRaw*>(ctx + 0x78);
            std::int32_t n = ref_inv->num;
            out_rtl->num = n;
            fill_identity_mats(static_cast<float*>(out_rtl->data), n);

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

  std::uintptr_t f_fill_sim = find_unique(kTag, kPatFillSimCtx);
  std::uintptr_t f_fill_caller = find_unique(kTag, kPatFillSimCaller);
  std::uintptr_t f_adddef = find_unique(kTag, kPatAddDefSite);
  std::uintptr_t f_rtl_site = find_unique(kTag, kPatRtlSite);
  std::uintptr_t f_get_rtl = find_unique(kTag, kPatGetCurRtl);
  std::uintptr_t f_upd_rtl = find_unique(kTag, kPatUpdRtl);
  std::uintptr_t f_upd_in = find_unique(kTag, kPatUpdRtlInner);
  std::uintptr_t f_tick = find_unique(kTag, kPatProxyTick);
  if (!f_fill_sim || !f_fill_caller || !f_adddef || !f_rtl_site || !f_get_rtl || !f_upd_rtl || !f_upd_in || !f_tick) {
    return false;
  }

  std::uintptr_t fill_call_disp = f_fill_caller + 8;
  std::uintptr_t adddef_call = f_adddef + 23;
  std::uintptr_t orig_adddef_fn = rel32_target(adddef_call + 1);
  std::uintptr_t get_cloth_lod_va = rel32_target(f_rtl_site + 8);
  std::uintptr_t rel_sp_va = rel32_target(f_rtl_site + 41);
  std::uintptr_t rtl_call_target = rel32_target(f_rtl_site + 107);
  std::uintptr_t rtl_ret = f_rtl_site + 111;

  std::uintptr_t cloth_fill_fn = rel32_target(f_fill_sim + 56);
  std::uintptr_t weak_get_call = f_adddef - 0x45;
  if (rel32_target(fill_call_disp) != f_fill_sim ||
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

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, f_fill_sim, 0x200);
  if (!cave) return false;

  // Redirect the single FillSimulationContext caller (16B atomic on both GOG and Steam)
  absjump(cave + 0x00, reinterpret_cast<const void*>(&hook_fill_sim_ctx));
  g_orig_fill_sim = reinterpret_cast<FillSimCtxFn>(f_fill_sim);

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

  if (!prepare_call_redirect(fill_call_disp, cave + 0x00, g_patch_fill) ||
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
  log_msg(kTag, "ready fill_call=%p adddef=%p rtl_site=%p tick=%p",
          reinterpret_cast<void*>(fill_call_disp - 1), reinterpret_cast<void*>(adddef_call),
          reinterpret_cast<void*>(rtl_patch_site), reinterpret_cast<void*>(f_tick));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_tick) || !tx.apply(kTag, g_patch_adddef)) return 0;
    g_enabled.store(true, std::memory_order_release);
    if (!tx.apply(kTag, g_patch_get_rtl) || !tx.apply(kTag, g_patch_fill)) {
      g_enabled.store(false, std::memory_order_release);
      return 0;
    }
    tx.commit();
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  restore_patch8(kTag, g_patch_fill);
  restore_patch8(kTag, g_patch_get_rtl);
  restore_patch8(kTag, g_patch_adddef);
  for (int i = 0; i < 50 && (g_rtl_entered.load(std::memory_order_acquire) != 0 ||
                             g_st_in_flight.load(std::memory_order_acquire) > 0); ++i) {
    Sleep(1);
  }
  if (g_rtl_entered.load(std::memory_order_acquire) != 0 ||
      g_st_in_flight.load(std::memory_order_acquire) > 0) {
    log_msg(kTag, "deferring tick hook teardown while %lld cloth context(s) remain pending",
            static_cast<long long>(g_st_in_flight.load(std::memory_order_acquire)));
    return -1;
  }
  return restore_patch8(kTag, g_patch_tick) ? 0 : 1;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[ClothWorkerRefToLocal]\nDeferred=%lld\nWorkerRan=%lld\nInFlight=%lld\n",
               static_cast<long long>(g_st_deferred.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_worker_ran.load(std::memory_order_relaxed)),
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
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    report_stats,
};

} // namespace

void register_cloth_worker_reftolocal() { register_patch(&g_patch); }

} // namespace ep::patches
