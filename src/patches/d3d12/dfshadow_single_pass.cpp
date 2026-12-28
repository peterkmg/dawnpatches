// DFShadowSinglePass: race-free single-pass distance-field shadow object scatter with expanded
// per-tile object capacity (default 256, 2x stock 128).
// Uses strict W^X separation: latched state lives in NearDataSlab (PAGE_READWRITE) while the
// RenderThread latch trampoline lives in NearCodeSlab (PAGE_EXECUTE_READ).
// Placed in [Optional] (default off) because fixed-stride tile capacity trades dynamic compaction
// for skipping the counting pass; 256 objects/tile covers all tested outdoor scenes cleanly.

#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "DFShadowSinglePass";

constexpr std::string_view kPatLatchCall =
    "41 8B 44 24 08 FF C8 89 43 2C E8 ?? ?? ?? ?? 4C 8B 45 80 41 80 B8 F0 01 00 00 00";

constexpr std::string_view kPatMaxObj =
    "83 7D A0 01 8B 4C 24 64 49 89 47 20 8B 05 ?? ?? ?? ?? 0F 44 05 ?? ?? ?? ?? 89 4D 80";

constexpr std::string_view kPatCullChk =
    "8B 44 24 70 41 89 47 60 49 89 5F 58 83 3D ?? ?? ?? ?? 00 0F 84 65 05 00 00";

constexpr std::string_view kPatScatterChk =
    "8B 05 ?? ?? ?? ?? 48 8B B6 38 DF 00 00 F7 D8 0F B6 85 A0 01 00 00 1B D2 83 E2 02";

constexpr std::string_view kPatRaytraceChk =
    "83 3D ?? ?? ?? ?? 00 48 8B 0D ?? ?? ?? ?? 8B 05 ?? ?? ?? ?? 0F 95 44 24 30";

struct DfsState {
  volatile std::int32_t frame_compact;
  volatile std::int32_t frame_max_obj;
  volatile std::int32_t want_single;
  volatile std::int32_t want_max_obj;
  volatile std::uint64_t latch_calls;
  volatile std::int32_t* orig_compact;
  volatile std::int32_t* orig_max_obj;
};

int g_ready = 0;
DfsState* g_state = nullptr;
AtomicPatch8 g_patch_call{};
AtomicPatch8 g_patch_max{};
AtomicPatch8 g_patch_cull{};
AtomicPatch8 g_patch_scat{};
AtomicPatch8 g_patch_rt{};

bool prepare_rel32_patch(std::uintptr_t disp_addr, std::uintptr_t next_ip, std::uintptr_t target, AtomicPatch8& out) {
  if (!fits_rel32(next_ip, target)) return false;
  auto d32 = static_cast<std::int32_t>(static_cast<std::int64_t>(target) - static_cast<std::int64_t>(next_ip));
  std::uint8_t bytes[4]{};
  std::memcpy(bytes, &d32, 4);
  return prepare_inline8(disp_addr, bytes, out);
}

bool emit_rel32(std::uint8_t*& w, std::uintptr_t target, std::size_t imm_after = 0) {
  auto next_ip = reinterpret_cast<std::uintptr_t>(w) + 4 + imm_after;
  if (!fits_rel32(next_ip, target)) return false;
  auto d32 = static_cast<std::int32_t>(static_cast<std::int64_t>(target) - static_cast<std::int64_t>(next_ip));
  std::memcpy(w, &d32, 4);
  w += 4;
  return true;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p_call = find_unique(kTag, kPatLatchCall);
  std::uintptr_t p_max = find_unique(kTag, kPatMaxObj);
  std::uintptr_t p_cull = find_unique(kTag, kPatCullChk);
  std::uintptr_t p_scat = find_unique(kTag, kPatScatterChk);
  std::uintptr_t p_rt = find_unique(kTag, kPatRaytraceChk);
  if (!p_call || !p_max || !p_cull || !p_scat || !p_rt) return false;

  std::uintptr_t g_max = rel32_target(p_max + 14);
  // cmp [rip+disp32], imm8 has next_ip = disp_addr + 5
  std::int32_t d_cull = 0, d_rt = 0;
  std::memcpy(&d_cull, reinterpret_cast<const void*>(p_cull + 14), 4);
  std::memcpy(&d_rt, reinterpret_cast<const void*>(p_rt + 2), 4);
  std::uintptr_t g_cull = static_cast<std::uintptr_t>(static_cast<std::intptr_t>(p_cull + 14 + 5) + d_cull);
  std::uintptr_t g_scat = rel32_target(p_scat + 2);
  std::uintptr_t g_rt = static_cast<std::uintptr_t>(static_cast<std::intptr_t>(p_rt + 2 + 5) + d_rt);
  if (g_cull != g_scat || g_cull != g_rt) {
    log_msg(kTag, "GDFShadowCompactCulledObjects mismatch (%p/%p/%p)",
            reinterpret_cast<void*>(g_cull), reinterpret_cast<void*>(g_scat), reinterpret_cast<void*>(g_rt));
    return false;
  }

  g_state = static_cast<DfsState*>(NearDataSlab::alloc_rw(kTag, p_cull, sizeof(DfsState), 64));
  if (!g_state) return false;
  g_state->orig_compact = reinterpret_cast<volatile std::int32_t*>(g_cull);
  g_state->orig_max_obj = reinterpret_cast<volatile std::int32_t*>(g_max);
  g_state->frame_compact = *g_state->orig_compact;
  g_state->frame_max_obj = *g_state->orig_max_obj;
  g_state->want_single = 0;
  int max_obj = config_int("DFShadowSinglePass", "MaxObjectsPerTile", 256);
  g_state->want_max_obj = (max_obj >= 128 && max_obj <= 1024) ? max_obj : 256;

  std::uintptr_t call_disp = p_call + 11;
  std::uintptr_t orig_target = rel32_target(call_disp);

  std::uint8_t* code = NearCodeSlab::reserve_rw(kTag, call_disp, 160);
  if (!code) return false;
  std::uint8_t* w = code;

  // cmp dword ptr [rip + want_single], 0
  *w++ = 0x83; *w++ = 0x3d;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->want_single), 1)) return false;
  *w++ = 0x00;
  // je stock_branch
  *w++ = 0x74;
  std::uint8_t* je_off = w++;
  // mov dword ptr [rip + frame_compact], 0
  *w++ = 0xc7; *w++ = 0x05;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->frame_compact), 4)) return false;
  std::memset(w, 0, 4);
  w += 4;
  // mov eax, [rip + want_max_obj] ; mov [rip + frame_max_obj], eax
  *w++ = 0x8b; *w++ = 0x05;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->want_max_obj))) return false;
  *w++ = 0x89; *w++ = 0x05;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->frame_max_obj))) return false;
  // inc qword ptr [rip + latch_calls] (after both fields published) ; jmp orig_target
  *w++ = 0x48; *w++ = 0xff; *w++ = 0x05;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->latch_calls))) return false;
  *w++ = 0xe9;
  if (!emit_rel32(w, orig_target)) return false;

  *je_off = static_cast<std::uint8_t>(w - (je_off + 1));
  // stock_branch: copy *orig_compact and *orig_max_obj into frame_compact / frame_max_obj, then inc latch_calls
  *w++ = 0x4c; *w++ = 0x8b; *w++ = 0x15;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->orig_compact))) return false;
  *w++ = 0x41; *w++ = 0x8b; *w++ = 0x02;
  *w++ = 0x89; *w++ = 0x05;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->frame_compact))) return false;
  *w++ = 0x4c; *w++ = 0x8b; *w++ = 0x15;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->orig_max_obj))) return false;
  *w++ = 0x41; *w++ = 0x8b; *w++ = 0x02;
  *w++ = 0x89; *w++ = 0x05;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->frame_max_obj))) return false;
  *w++ = 0x48; *w++ = 0xff; *w++ = 0x05;
  if (!emit_rel32(w, reinterpret_cast<std::uintptr_t>(&g_state->latch_calls))) return false;
  *w++ = 0xe9;
  if (!emit_rel32(w, orig_target)) return false;

  if (!NearCodeSlab::seal_rx(code, static_cast<std::size_t>(w - code))) return false;

  auto f_max = reinterpret_cast<std::uintptr_t>(&g_state->frame_max_obj);
  auto f_cmp = reinterpret_cast<std::uintptr_t>(&g_state->frame_compact);
  if (!prepare_call_redirect(call_disp, code, g_patch_call) ||
      !prepare_rel32_patch(p_max + 14, p_max + 18, f_max, g_patch_max) ||
      !prepare_rel32_patch(p_cull + 14, p_cull + 19, f_cmp, g_patch_cull) ||
      !prepare_rel32_patch(p_scat + 2, p_scat + 6, f_cmp, g_patch_scat) ||
      !prepare_rel32_patch(p_rt + 2, p_rt + 7, f_cmp, g_patch_rt)) {
    log_msg(kTag, "rel32 patch preparation failed");
    return false;
  }

  g_ready = 1;
  log_msg(kTag, "ready call=%p max=%p(%d) compact=%p(%d)",
          reinterpret_cast<void*>(call_disp), reinterpret_cast<void*>(g_max), *g_state->orig_max_obj,
          reinterpret_cast<void*>(g_cull), *g_state->orig_compact);
  return true;
}

void poll_config() {
  if (!g_state) return;
  int max_obj = config_int("DFShadowSinglePass", "MaxObjectsPerTile", 256);
  g_state->want_max_obj = (max_obj >= 128 && max_obj <= 1024) ? max_obj : 256;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_state->frame_compact = *g_state->orig_compact;
    g_state->frame_max_obj = *g_state->orig_max_obj;
    g_state->want_single = 0;
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_max) || !tx.apply(kTag, g_patch_cull) ||
        !tx.apply(kTag, g_patch_scat) || !tx.apply(kTag, g_patch_rt) ||
        !tx.apply(kTag, g_patch_call)) {
      return 0;
    }
    tx.commit();
    g_state->want_single = 1;
    return 1;
  }
  g_state->want_single = 0;
  std::uint64_t calls_before = g_state->latch_calls;
  if (calls_before > 0) {
    bool latched_stock = false;
    for (int i = 0; i < 50; ++i) {
      if (g_state->latch_calls > calls_before && g_state->frame_compact == *g_state->orig_compact) {
        latched_stock = true;
        break;
      }
      Sleep(1);
    }
    if (!latched_stock) {
      // Wait for RenderThread to observe want_single=0 and latch back to stock before removing redirects.
      return -1;
    }
  }
  bool ok = restore_patch8(kTag, g_patch_call);
  ok = restore_patch8(kTag, g_patch_rt) && ok;
  ok = restore_patch8(kTag, g_patch_scat) && ok;
  ok = restore_patch8(kTag, g_patch_cull) && ok;
  ok = restore_patch8(kTag, g_patch_max) && ok;
  return ok ? 0 : 1;
}

void report_stats(FILE* f) {
  if (g_ready <= 0 || !g_state) return;
  std::fprintf(f, "[DFShadowSinglePass]\nActive=%d\nFrameCompact=%d\nFrameMaxObj=%d\nLatchCalls=%llu\n",
               g_state->want_single, g_state->frame_compact, g_state->frame_max_obj,
               static_cast<unsigned long long>(g_state->latch_calls));
}

Patch g_patch{
    PatchMeta{
        .key = "DFShadowSinglePass",
        .subsystem = "D3D12",
        .summary = "Single-pass distance-field shadow object scatter with 2x per-tile capacity (256)",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Tradeoff,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_enabled,
    poll_config,
    report_stats,
};

} // namespace

void register_dfshadow_single_pass() { register_patch(&g_patch); }

} // namespace ep::patches
