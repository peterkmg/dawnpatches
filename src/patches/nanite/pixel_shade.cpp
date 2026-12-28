// NanitePixelShade: fail-closed positive-allowlist Pixel-Mode promotion for Nanite ShadeGBufferCS.
// Promotes audited 64x1x1 Nanite shading compute shaders (which have no real non-constant derivatives
// or non-Vogel 2D implicit-LOD sampling) from 2x2 Quad Mode to Pixel Mode, eliminating helper-lane waste.
// Unknown shaders (DLCs, mods, future updates) fail closed and remain in Quad Mode.

#include "engine/nanite.hpp"
#include "engine/nanite_pixel_shade_allowlist.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "NanitePixelShade";

constexpr std::string_view kPatBuildShade =
    "8B 0D ?? ?? ?? ?? 83 F9 01 75 05 0F B6 C1 EB 15 83 F9 02 74 0E 48 85 C0 74 09 "
    "0F B6 80 9D 00 00 00 EB 02 32 C0 48 8B 4B 20 24 01 44 0F B6 C0 B8 FB FF 00 00 "
    "66 41 C1 E0 02 66 23 D0 66 44 0B C2 8B 53 38 66 44 89 43 44 41 C0 E8 02 41 80 E0 01 "
    "E8 ?? ?? ?? ??";

constexpr std::size_t kCacheSize = 1024;
// Packed single-word atomic cache entry: high 62 bits = key tag, low 2 bits = verdict (1 = allowed, 2 = keep quad).
// Single 64-bit atomic load/store guarantees coherent key+verdict publication with zero torn mixes.
std::atomic<std::uint64_t> g_cache[kCacheSize]{};
int g_ready = 0;
AtomicPatch8 g_patch_call{};
volatile std::int32_t* g_binning_mode = nullptr;
std::atomic<std::int64_t> g_promoted{0};
std::atomic<std::int64_t> g_kept_quad{0};
std::atomic<std::int64_t> g_invalid{0};

bool is_allowlisted(std::uint64_t h) {
  return std::binary_search(engine::kNanitePixelShadeAllowlist.begin(),
                            engine::kNanitePixelShadeAllowlist.end(), h);
}

std::uint8_t check_shader_pixel_mode(ue::FNaniteShadingPipelineView* pipeline) {
  if (!pipeline || !g_binning_mode || *g_binning_mode != 0) return 0;
  const ue::FD3D12ComputeShaderView* cs = pipeline->compute_shader;
  if (!cs) return 0;
  const std::uint8_t* code = cs->code;
  std::int32_t code_len = cs->code_len;
  if (!code || code_len < 64 || code_len > 16 * 1024 * 1024) {
    g_invalid.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }

  std::uint32_t magic = 0;
  std::uint32_t dxbc_size = 0;
  std::memcpy(&magic, code, 4);
  std::memcpy(&dxbc_size, code + 24, 4);
  if (magic != 0x43425844u || dxbc_size < 64u || dxbc_size > static_cast<std::uint32_t>(code_len)) {
    g_invalid.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }

  std::uint64_t digest = 0;
  std::memcpy(&digest, code + 4, 8);
  std::uint64_t k = digest ^ (static_cast<std::uint64_t>(dxbc_size) << 32) ^ 0x9e3779b97f4a7c15ULL;
  std::uint64_t tag = (k << 2);
  if (tag == 0) tag = 4ULL;
  auto slot = static_cast<std::size_t>((k ^ (k >> 32)) & (kCacheSize - 1));

  std::uint64_t entry = g_cache[slot].load(std::memory_order_relaxed);
  std::int32_t verdict = ((entry & ~3ULL) == tag) ? static_cast<std::int32_t>(entry & 3ULL) : 0;
  if (verdict != 1 && verdict != 2) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (std::uint32_t i = 0; i < dxbc_size; ++i) {
      h = (h * 0x100000001b3ULL) ^ code[i];
    }
    verdict = is_allowlisted(h) ? 1 : 2;
    g_cache[slot].store(tag | static_cast<std::uint64_t>(verdict), std::memory_order_relaxed);
  }

  if (verdict == 1) {
    pipeline->material_flags = static_cast<std::uint16_t>(pipeline->material_flags | 0x04u);
    g_promoted.fetch_add(1, std::memory_order_relaxed);
    return 1;
  }
  g_kept_quad.fetch_add(1, std::memory_order_relaxed);
  return 0;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p = find_unique(kTag, kPatBuildShade);
  if (!p) return false;

  std::uintptr_t mode_addr = rel32_target(p + 2);
  if ((mode_addr & 3u) != 0) {
    log_msg(kTag, "GNaniteShadeBinningMode unaligned");
    return false;
  }

  std::uintptr_t call_addr = p + 80;
  std::uintptr_t pack_fn = rel32_target(call_addr + 1);

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, call_addr, 128);
  if (!cave) return false;

  std::uint8_t code[] = {
      0x45, 0x84, 0xC0,                         // test r8b, r8b
      0x75, 0x00,                               // jne tail_jmp (patched below)
      0x48, 0x83, 0xEC, 0x38,                   // sub rsp, 0x38
      0x48, 0x89, 0x4C, 0x24, 0x20,             // mov [rsp+0x20], rcx
      0x89, 0x54, 0x24, 0x28,                   // mov [rsp+0x28], edx
      0x48, 0x89, 0xD9,                         // mov rcx, rbx (FNaniteShadingPipeline*)
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,       // mov rax, &check_shader_pixel_mode
      0xFF, 0xD0,                               // call rax
      0x44, 0x0F, 0xB6, 0xC0,                   // movzx r8d, al
      0x48, 0x8B, 0x4C, 0x24, 0x20,             // mov rcx, [rsp+0x20]
      0x8B, 0x54, 0x24, 0x28,                   // mov edx, [rsp+0x28]
      0x48, 0x83, 0xC4, 0x38,                   // add rsp, 0x38
      0xE9, 0, 0, 0, 0                          // jmp pack_fn
  };
  constexpr std::size_t kOffMov64 = 23;
  constexpr std::size_t kOffJmp = sizeof(code) - 5;
  code[4] = static_cast<std::uint8_t>(kOffJmp - 5);

  auto cave_end = reinterpret_cast<std::uintptr_t>(cave + sizeof(code));
  if (!fits_rel32(cave_end, pack_fn)) return false;
  auto d_pack = static_cast<std::int32_t>(static_cast<std::int64_t>(pack_fn) - static_cast<std::int64_t>(cave_end));
  auto helper_addr = reinterpret_cast<std::uintptr_t>(&check_shader_pixel_mode);
  std::memcpy(code + kOffMov64, &helper_addr, 8);
  std::memcpy(code + kOffJmp + 1, &d_pack, 4);
  std::memcpy(cave, code, sizeof(code));
  if (!NearCodeSlab::seal_rx(cave, sizeof(code))) return false;

  if (!prepare_call_redirect(call_addr + 1, cave, g_patch_call)) return false;

  g_binning_mode = reinterpret_cast<volatile std::int32_t*>(mode_addr);
  log_msg(kTag, "ready call=%p pack=%p mode=%p allowlist=%zu",
          reinterpret_cast<void*>(call_addr), reinterpret_cast<void*>(pack_fn),
          reinterpret_cast<void*>(mode_addr), engine::kNanitePixelShadeAllowlist.size());
  g_ready = 1;
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_call) ? 1 : 0;
  restore_patch8(kTag, g_patch_call);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[NanitePixelShade]\nPromoted=%lld\nKeptQuad=%lld\nInvalid=%lld\n",
               static_cast<long long>(g_promoted.load(std::memory_order_relaxed)),
               static_cast<long long>(g_kept_quad.load(std::memory_order_relaxed)),
               static_cast<long long>(g_invalid.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "NanitePixelShade",
        .subsystem = "Nanite",
        .summary = "Promote allowlisted non-derivative Nanite shading CS from 2x2 Quad Mode to Pixel Mode",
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

void register_nanite_pixel_shade() { register_patch(&g_patch); }

} // namespace ep::patches
