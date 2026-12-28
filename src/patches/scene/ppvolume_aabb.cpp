// PPVolumeAabb: post-process volume blending skips precise Chaos collision distance queries
// when the volume's brush component bounding box is farther from the view than BlendRadius.

#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "PPVolumeAabb";

constexpr std::string_view kPatCall =
    "48 8B 06 4C 8D 4D 67 0F 28 D7 44 0F 29 4D D7 48 8D 55 D7 F2 44 0F 11 55 E7 48 8B CE FF 50 10 "
    "F3 0F 10 4D 67 0F 2F CF 0F 82 ?? ?? ?? ?? F3 0F 10 45 C3 0F 2F C8 0F 87";
constexpr std::string_view kPatEncGog =
    "40 53 48 83 EC 70 0F 10 02 48 8B 49 E0 49 8B D9 F2 0F 10 4A 10 0F 29 74 24 60 0F 28 F2";
constexpr std::string_view kPatEncSteam =
    "4C 8B DC 49 89 5B 10 57 48 83 EC 70 0F 10 02 48 8B 49 E0 33 DB F2 0F 10 4A 10 49 8B F9 0F 29 74 24 60 0F 28 F2";

using EncFn = std::int8_t (*)(void*, double*, float, float*);

int g_ready = 0;
std::uintptr_t g_enc_impl = 0;
AtomicPatch8 g_patch_site{};
std::atomic<bool> g_active{false};
std::atomic<std::int64_t> g_skipped{0}, g_passed{0};

std::int8_t hook_enc(void* iface, double* pt, float r, float* out, float blend) {
  auto f = reinterpret_cast<EncFn>((*static_cast<void***>(iface))[2]);
  if (g_active.load(std::memory_order_relaxed) && reinterpret_cast<std::uintptr_t>(f) == g_enc_impl && pt && blend >= 0.0f) {
    auto* brush = *reinterpret_cast<std::uint8_t* const*>(static_cast<std::uint8_t*>(iface) - 0x20);
    if (brush) {
      const auto* b = reinterpret_cast<const double*>(brush + 0x108);
      double ex = b[3], ey = b[4], ez = b[5], sr = b[6];
      if (ex >= 0 && ey >= 0 && ez >= 0 && sr > 0 &&
          std::fabs(std::sqrt(ex * ex + ey * ey + ez * ez) - sr) <= 0.01 * sr + 1.0) {
        double dx = std::fabs(pt[0] - b[0]) - ex;
        double dy = std::fabs(pt[1] - b[1]) - ey;
        double dz = std::fabs(pt[2] - b[2]) - ez;
        dx = dx > 0 ? dx : 0;
        dy = dy > 0 ? dy : 0;
        dz = dz > 0 ? dz : 0;
        double d2 = dx * dx + dy * dy + dz * dz;
        double lim = static_cast<double>(blend) * 1.001 + 1.0;
        if (d2 > lim * lim) {
          if (out) *out = static_cast<float>(std::sqrt(d2));
          g_skipped.fetch_add(1, std::memory_order_relaxed);
          return 0;
        }
      }
    }
    g_passed.fetch_add(1, std::memory_order_relaxed);
  }
  return f(iface, pt, r, out);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p = find_unique(kTag, kPatCall);
  if (!p) return false;
  std::uintptr_t e = 0;
  std::uintptr_t hits[2]{};
  if (find_all(kPatEncGog, hits, 2) == 1) {
    e = hits[0];
  } else if (find_all(kPatEncSteam, hits, 2) == 1) {
    e = hits[0];
  }
  if (!e) {
    log_msg(kTag, "EncompassesPoint prologue not found");
    return false;
  }

  // Patch at p+0 (mod16=4 on GOG, mod8=0 on Steam -> 100% atomic on both builds),
  // copying the 28-byte setup before `call [rax+0x10]` (`FF 50 10` at p+28) into the cave.
  std::uintptr_t s = p;
  std::uint8_t* cv = NearCodeSlab::reserve_rw(kTag, s, 96);
  if (!cv) return false;

  std::memcpy(cv, reinterpret_cast<const void*>(s), 28);
  std::uint8_t code[] = {
      0x48, 0x83, 0xEC, 0x30,
      0xF3, 0x0F, 0x10, 0x45, 0xC3,
      0xF3, 0x0F, 0x11, 0x44, 0x24, 0x20,
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,
      0xFF, 0xD0,
      0x48, 0x83, 0xC4, 0x30,
      0xE9, 0, 0, 0, 0,
  };
  auto fn = reinterpret_cast<std::uintptr_t>(&hook_enc);
  std::memcpy(code + 17, &fn, 8);
  auto cave_end = reinterpret_cast<std::uintptr_t>(cv + 28 + sizeof(code));
  if (!fits_rel32(cave_end, p + 31)) return false;
  auto back = static_cast<std::int32_t>(static_cast<std::int64_t>(p + 31) - static_cast<std::int64_t>(cave_end));
  std::memcpy(code + sizeof(code) - 4, &back, 4);
  std::memcpy(cv + 28, code, sizeof(code));
  if (!NearCodeSlab::seal_rx(cv, 28 + sizeof(code))) return false;

  if (!prepare_jmp5(s, cv, g_patch_site)) return false;

  g_enc_impl = e;
  g_ready = 1;
  log_msg(kTag, "ready site=%p enc=%p", reinterpret_cast<void*>(s), reinterpret_cast<void*>(e));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_active.store(true, std::memory_order_release);
    if (!apply_patch8(kTag, g_patch_site)) {
      g_active.store(false, std::memory_order_release);
      return 0;
    }
    return 1;
  }
  restore_patch8(kTag, g_patch_site);
  g_active.store(false, std::memory_order_release);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "PPVolumeAabb",
        .subsystem = "Scene",
        .summary = "Skip precise Chaos collision distance queries for out-of-range PostProcessVolumes",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_enabled,
    nullptr,
    nullptr,
};

} // namespace

void register_ppvolume_aabb() { register_patch(&g_patch); }

} // namespace ep::patches
