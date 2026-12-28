// NaniteFixedBinMerge: collapse non-programmable Nanite raster bins into UE's fixed-function bins (0..15).
// Eliminates redundant programmable raster bins for materials whose render-thread PackMaterialBitFlags
// has zero active programmable features (no WPO, no PDO, no Masked/Discard, no active Displacement).

#include "engine/nanite.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "NaniteFixedBinMerge";

constexpr std::string_view kPatApplyRegister =
    "48 8D 1C 08 49 8B CC 4C 8B C3 48 8D 54 24 38 E8 ?? ?? ?? ?? "
    "80 A4 24 D1 00 00 00 F0 B8 FF FF 00 00 83 3D ?? ?? ?? ?? 00";

constexpr std::string_view kPatCacheRasterHelpers =
    "49 8B CC E8 ?? ?? ?? ?? 49 8B CC 0F B6 F8 E8 ?? ?? ?? ?? 49 8B CC 0F B6 D8 E8 ?? ?? ?? ?? "
    "48 8B 55 88 44 0F B6 C8 44 0F B6 45 80 48 83 C2 50 40 88 7C 24 28 49 8B CC 88 5C 24 20 E8 ?? ?? ?? ??";

constexpr std::string_view kPatInitRasterHidden =
    "33 C9 E8 ?? ?? ?? ?? 48 8B C8 4C 8B 10 41 FF 92 18 03 00 00 48 89 46 68 "
    "48 8B 05 ?? ?? ?? ?? 48 8B 88 98 04 00 00 48 8B 01 FF 90 18 03 00 00 48 8B 4D 67 48 89 46 70";

using RegisterFn = void* (*)(void* pipelines, void* out_bin, ue::FNaniteRasterPipelineView* pipe);
using GetFixedFn = void* (*)(ue::FNaniteRasterPipelineView* out_pipe, std::uint8_t mask);
using MatBoolFn = std::uint8_t (*)(const void* mat);
using PackFlagsFn = std::uint32_t (*)(const void* mat, const ue::FNaniteRasterPipelineView* pipe,
                                      std::uint8_t prog_uvs, std::uint8_t uses_wpo,
                                      std::uint8_t uses_pdo, std::uint8_t uses_disp);
using GetRenderProxyFn = void* (*)(void* mat_iface);
using GetMatNoFallbackFn = const void* (*)(const void* proxy, std::int32_t feature_level);

int g_ready = 0;
AtomicPatch8 g_patch_pri{};
AtomicPatch8 g_patch_fb{};
RegisterFn g_fn_register = nullptr;
GetFixedFn g_fn_get_fixed = nullptr;
MatBoolFn g_fn_uses_disp = nullptr;
MatBoolFn g_fn_uses_pdo = nullptr;
MatBoolFn g_fn_uses_wpo = nullptr;
PackFlagsFn g_fn_pack_flags = nullptr;
void* volatile* g_engine_ptr = nullptr;

std::atomic<std::int64_t> g_merged{0};
std::atomic<std::int64_t> g_already_fixed{0};
std::atomic<std::int64_t> g_kept_prog{0};
std::atomic<std::int64_t> g_cleared_disp{0};
std::atomic<std::int64_t> g_skipped_hidden{0};
std::atomic<std::int64_t> g_skipped_unloaded{0};
std::atomic<std::int64_t> g_invalid{0};

void* hook_register(void* pipelines, void* out_bin, ue::FNaniteRasterPipelineView* pipe,
                    const ue::FSceneNaniteView* scene, std::uint32_t pass_idx) {
  if (!pipelines || !out_bin || !pipe || !scene || pass_idx >= 2u ||
      reinterpret_cast<std::uintptr_t>(pipelines) !=
          reinterpret_cast<std::uintptr_t>(scene->raster_pipelines) + static_cast<std::uintptr_t>(pass_idx) * 0x130u) {
    g_invalid.fetch_add(1, std::memory_order_relaxed);
    return g_fn_register(pipelines, out_bin, pipe);
  }

  std::int32_t feature_level = scene->feature_level;
  if (feature_level < 0 || feature_level > 4 || !pipe->material_proxy) {
    g_invalid.fetch_add(1, std::memory_order_relaxed);
    return g_fn_register(pipelines, out_bin, pipe);
  }

  auto* engine = g_engine_ptr ? static_cast<std::uint8_t*>(*g_engine_ptr) : nullptr;
  auto* hidden_mat = engine ? *reinterpret_cast<std::uint8_t* const*>(engine + 0x498) : nullptr;
  if (!hidden_mat) {
    g_skipped_unloaded.fetch_add(1, std::memory_order_relaxed);
    return g_fn_register(pipelines, out_bin, pipe);
  }
  auto get_proxy = (*reinterpret_cast<GetRenderProxyFn* const*>(hidden_mat))[0x318 / 8];
  void* hidden_proxy = get_proxy ? get_proxy(hidden_mat) : nullptr;
  if (!hidden_proxy) {
    g_skipped_unloaded.fetch_add(1, std::memory_order_relaxed);
    return g_fn_register(pipelines, out_bin, pipe);
  }
  if (pipe->material_proxy == hidden_proxy) {
    g_skipped_hidden.fetch_add(1, std::memory_order_relaxed);
    return g_fn_register(pipelines, out_bin, pipe);
  }

  std::uint8_t f0 = pipe->flags0;
  std::uint8_t f1 = pipe->flags1;
  if ((f1 & 0x02u) != 0) {
    g_kept_prog.fetch_add(1, std::memory_order_relaxed);
    return g_fn_register(pipelines, out_bin, pipe);
  }

  auto fixed_mask = static_cast<std::uint8_t>((f0 & 0x01u) | ((f0 >> 3) & 0x06u) | ((f1 & 0x04u) << 1));
  if ((fixed_mask & 0x06u) == 0x06u) {
    g_kept_prog.fetch_add(1, std::memory_order_relaxed);
    return g_fn_register(pipelines, out_bin, pipe);
  }

  bool to_fixed = false;
  if ((f0 & 0x0eu) == 0u) {
    to_fixed = true;
  } else {
    auto get_mat = (*reinterpret_cast<GetMatNoFallbackFn* const*>(pipe->material_proxy))[0x50 / 8];
    const void* mat = get_mat ? get_mat(pipe->material_proxy, feature_level) : nullptr;
    if (!mat) {
      g_skipped_unloaded.fetch_add(1, std::memory_order_relaxed);
      return g_fn_register(pipelines, out_bin, pipe);
    }
    std::uint8_t uses_disp = g_fn_uses_disp(mat);
    std::uint8_t uses_pdo = g_fn_uses_pdo(mat);
    std::uint8_t uses_wpo = g_fn_uses_wpo(mat);
    std::uint32_t flags = g_fn_pack_flags(mat, pipe, 0, uses_wpo, uses_pdo, uses_disp);
    if ((flags & 0x0fu) == 0u) {
      to_fixed = true;
    } else {
      if ((flags & 0x08u) == 0u && (f0 & 0x04u) != 0u) {
        pipe->flags0 = static_cast<std::uint8_t>(f0 & ~0x04u);
        pipe->flags1 = static_cast<std::uint8_t>(f1 & ~0x01u);
        g_cleared_disp.fetch_add(1, std::memory_order_relaxed);
      }
      g_kept_prog.fetch_add(1, std::memory_order_relaxed);
    }
  }

  if (to_fixed) {
    ue::FNaniteRasterPipelineView fixed_pipe{};
    g_fn_get_fixed(&fixed_pipe, fixed_mask);
    if (std::memcmp(pipe, &fixed_pipe, sizeof(fixed_pipe)) == 0) {
      g_already_fixed.fetch_add(1, std::memory_order_relaxed);
    } else {
      std::memcpy(pipe, &fixed_pipe, sizeof(fixed_pipe));
      g_merged.fetch_add(1, std::memory_order_relaxed);
    }
  }

  return g_fn_register(pipelines, out_bin, pipe);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p = find_unique(kTag, kPatApplyRegister);
  std::uintptr_t q = find_unique(kTag, kPatCacheRasterHelpers);
  std::uintptr_t r = find_unique(kTag, kPatInitRasterHidden);
  if (!p || !q || !r) return false;

  if (!match_bytes(p + 0x62, "48 8D 94 24 B8 00 00 00 48 8B CB 8B F8 E8 ?? ?? ?? ?? 84 C0 74 35 "
                             "48 8B 4C 24 50 4C 8D 84 24 B8 00 00 00 48 8D 94 24 D8 00 00 00 E8 ?? ?? ?? ??") ||
      !match_bytes(p + 0x2bb, "8B AC 24 40 01 00 00 48 8B 94 24 38 01 00 00")) {
    log_msg(kTag, "Apply fallback or stack frame layout mismatch");
    return false;
  }

  std::uintptr_t reg_pri = rel32_target(p + 0x10);
  std::uintptr_t reg_fb = rel32_target(p + 0x8e);
  std::uintptr_t get_fb = rel32_target(p + 0x70);
  if (reg_pri != reg_fb) {
    log_msg(kTag, "primary/fallback Register mismatch");
    return false;
  }
  if (!match_bytes(get_fb + 0x63, "48 8D 4C 24 20 E8 ?? ?? ?? ??")) {
    log_msg(kTag, "GetFallbackPipeline GetFixedFunctionPipeline call mismatch");
    return false;
  }
  std::uintptr_t get_fixed = rel32_target(get_fb + 0x69);

  g_fn_register = reinterpret_cast<RegisterFn>(reg_pri);
  g_fn_get_fixed = reinterpret_cast<GetFixedFn>(get_fixed);
  g_fn_uses_disp = reinterpret_cast<MatBoolFn>(rel32_target(q + 0x04));
  g_fn_uses_pdo = reinterpret_cast<MatBoolFn>(rel32_target(q + 0x0f));
  g_fn_uses_wpo = reinterpret_cast<MatBoolFn>(rel32_target(q + 0x1a));
  g_fn_pack_flags = reinterpret_cast<PackFlagsFn>(rel32_target(q + 0x3c));
  g_engine_ptr = reinterpret_cast<void* volatile*>(rel32_target(r + 0x1b));

  auto helper = reinterpret_cast<std::uint64_t>(&hook_register);
  std::uint8_t stub[] = {
      0x48, 0x83, 0xEC, 0x38,                               // sub rsp, 0x38
      0x4C, 0x8B, 0x8C, 0x24, 0x78, 0x01, 0x00, 0x00,       // mov r9, [rsp+0x178] (scene)
      0x8B, 0x84, 0x24, 0x80, 0x01, 0x00, 0x00,             // mov eax, [rsp+0x180] (pass_idx)
      0x89, 0x44, 0x24, 0x20,                               // mov [rsp+0x20], eax
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,                   // mov rax, &hook_register
      0xFF, 0xD0,                                           // call rax
      0x48, 0x83, 0xC4, 0x38,                               // add rsp, 0x38
      0xC3                                                  // ret
  };
  std::memcpy(stub + 25, &helper, 8);
  void* cave = NearCodeSlab::emit(kTag, p + 0x10, stub);
  if (!cave) return false;

  if (!prepare_call_redirect(p + 0x10, cave, g_patch_pri) ||
      !prepare_call_redirect(p + 0x8e, cave, g_patch_fb)) {
    log_msg(kTag, "call redirect preparation failed");
    return false;
  }

  log_msg(kTag, "ready pri=%p fb=%p reg=%p fixed=%p",
          reinterpret_cast<void*>(p + 0x0f), reinterpret_cast<void*>(p + 0x8d),
          reinterpret_cast<void*>(reg_pri), reinterpret_cast<void*>(get_fixed));
  g_ready = 1;
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_pri) || !tx.apply(kTag, g_patch_fb)) return 0;
    tx.commit();
    return 1;
  }
  restore_patch8(kTag, g_patch_fb);
  restore_patch8(kTag, g_patch_pri);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f,
               "[NaniteFixedBinMerge]\nMerged=%lld\nAlreadyFixed=%lld\nKeptProg=%lld\n"
               "ClearedDeadDisp=%lld\nSkippedHidden=%lld\nSkippedUnloaded=%lld\nInvalid=%lld\n",
               static_cast<long long>(g_merged.load(std::memory_order_relaxed)),
               static_cast<long long>(g_already_fixed.load(std::memory_order_relaxed)),
               static_cast<long long>(g_kept_prog.load(std::memory_order_relaxed)),
               static_cast<long long>(g_cleared_disp.load(std::memory_order_relaxed)),
               static_cast<long long>(g_skipped_hidden.load(std::memory_order_relaxed)),
               static_cast<long long>(g_skipped_unloaded.load(std::memory_order_relaxed)),
               static_cast<long long>(g_invalid.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "NaniteFixedBinMerge",
        .subsystem = "Nanite",
        .summary = "Collapse non-programmable Nanite raster bins into UE fixed-function bins 0..15",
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

void register_nanite_fixed_bin_merge() { register_patch(&g_patch); }

} // namespace ep::patches
