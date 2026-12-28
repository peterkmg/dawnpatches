// SkinCSCopyRequired: copy only LOD-required + extra bone component-space transforms into
// FDynamicSkelMeshObjectDataGPUSkin instead of copying the entire skeleton every frame.
// Placed in [Optional] (default off), matching the verified default profile.

#include "engine/core.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "SkinCSCopyRequired";

constexpr std::string_view kPatFrame =
    "48 8B C4 48 89 58 20 55 56 57 41 54 41 55 41 56 41 57 48 8D A8 B8 FE FF FF "
    "48 81 EC 10 02 00 00 4C 8B BD 80 01 00 00 48 8B F9 8B 8D 70 01 00 00";
constexpr std::string_view kPatLod =
    "89 4F 60 4D 63 77 08 44 0F 29 B8 28 FF FF FF 48 8B 85 78 01 00 00 48 89 44 24 58 "
    "4C 89 4D 10 4C 89 44 24 70";
constexpr std::string_view kPatExtra =
    "48 83 65 88 00 48 8B 86 00 05 00 00 48 85 C0 74 10 F6 40 54 02 75 0A 48 05 88 02 00 00 "
    "48 89 45 88 4C 63 BE 10 06 00 00 48 8D 5F 50 4D 03 FF 4E 63 AC FE D0 05 00 00 45 85 ED "
    "0F 85 ?? ?? ?? ?? 33 C0 4C 8D 7F 10 39 47 58 48 0F 44 C3 48 8B 9E 50 05 00 00 48 89 45 90 "
    "8B 47 60 89 44 24 54";
constexpr std::string_view kPatCall =
    "8B 4C 24 54 85 C9 0F 88 ?? ?? ?? ?? 48 8B 54 24 70 3B 4A 08 0F 8D ?? ?? ?? ?? "
    "F6 5C 24 50 48 8D 86 38 06 00 00 48 8B 5D 88 4D 8B C4 4D 1B C9 4C 23 C8 48 8B 45 90 "
    "48 89 44 24 48 48 8B 44 24 68 48 89 5C 24 40 89 4C 24 38 49 8B CF 48 89 54 24 30 "
    "48 8B 55 08 48 89 44 24 28 4C 89 6C 24 20 E8 ?? ?? ?? ??";
constexpr std::string_view kPatCopy =
    "4C 63 63 08 43 8D 04 2C 89 43 08 8B 43 0C 41 2B C4 44 3B E8 0F 87 ?? ?? ?? ?? "
    "4A 8B 94 FE C8 05 00 00 4E 8D 04 6D 00 00 00 00 4D 03 C5 4B 8D 0C 64 48 C1 E1 05 "
    "48 03 0B 49 C1 E0 05 E8 ?? ?? ?? ?? E9 ?? ?? ?? ??";
constexpr std::string_view kPatLodReq =
    "49 8B 02 45 8B 51 08 4C 89 44 24 28 44 8B 42 08 4C 8B 3C C8 49 81 C7 48 04 00 00";
// Steam 1.2.1 PGO inline variant of SendRenderDynamicData_Concurrent bone transform copy
constexpr std::string_view kPatSteamBlock =
    "48 83 64 24 60 00 48 8B 87 00 05 00 00 48 85 C0 74 11 F6 40 54 02 75 0B 48 05 88 02 00 00 "
    "48 89 44 24 60 4C 63 BF 10 06 00 00 48 8D 5E 50 4D 03 FF 4E 63 A4 FF D0 05 00 00 45 85 E4 74 41 "
    "4C 63 73 08 43 8D 04 26 89 43 08 8B 43 0C 41 2B C6 44 3B E0 76 0B 41 8B D6 48 8B CB E8 ?? ?? ?? ?? "
    "4A 8B 94 FF C8 05 00 00 4B 8D 0C 76 48 C1 E1 05 4F 8D 04 64 48 03 0B 49 C1 E0 05 E8 ?? ?? ?? ?? 44 8B 6E 60";
constexpr std::string_view kPatSteamCallCheck =
    "45 85 ED 78 60 48 8B 4D 08 44 3B 69 08 7D 56 48 8B 5C 24 60 48 8D 87 38 06 00 00";

int g_ready = 0;
AtomicPatch8 g_patch_copy{};
std::atomic<bool> g_active{false};
std::atomic<bool> g_verify{false};
std::atomic<std::int64_t> g_partial{0}, g_full{0};

void* hook_copy(void* dst, const void* src, std::size_t n, std::uint8_t* dyn,
                ue::TArray<std::uint8_t*>* rd, ue::TArray<std::uint16_t>* ex) {
  if (!g_active.load(std::memory_order_relaxed) || !dst || !src || (n % 0x60u) != 0) {
    g_full.fetch_add(1, std::memory_order_relaxed);
    return std::memcpy(dst, src, n);
  }
  auto* out = reinterpret_cast<ue::TArray<ue::FTransform3d>*>(dyn + 0x50);
  if (out->data != dst || out->num <= 0 || static_cast<std::size_t>(out->num) != n / 0x60u) {
    g_full.fetch_add(1, std::memory_order_relaxed);
    return std::memcpy(dst, src, n);
  }
  auto nb = static_cast<unsigned>(out->num);
  std::int32_t lod = *reinterpret_cast<const std::int32_t*>(dyn + 0x60);
  if (!rd || lod < 0 || lod >= rd->num || !rd->data) {
    g_full.fetch_add(1, std::memory_order_relaxed);
    return std::memcpy(dst, src, n);
  }
  std::uint8_t* L = rd->data[lod];
  auto* req = L ? reinterpret_cast<ue::TArray<std::uint16_t>*>(L + 0x448) : nullptr;
  if (!req || !req->data || req->num <= 0 || req->num > static_cast<std::int32_t>(nb) ||
      (ex && (ex->num < 0 || ex->num > static_cast<std::int32_t>(nb) || (ex->num && !ex->data)))) {
    g_full.fetch_add(1, std::memory_order_relaxed);
    return std::memcpy(dst, src, n);
  }

  if (g_verify.load(std::memory_order_relaxed)) std::memset(dst, 0xff, n);
  for (std::int32_t j = 0; j < req->num; ++j) {
    std::uint16_t idx = req->data[j];
    if (idx < nb) {
      std::memcpy(static_cast<std::uint8_t*>(dst) + static_cast<std::size_t>(idx) * 0x60u,
                  static_cast<const std::uint8_t*>(src) + static_cast<std::size_t>(idx) * 0x60u, 0x60);
    }
  }
  if (ex && ex->data) {
    for (std::int32_t j = 0; j < ex->num; ++j) {
      std::uint16_t idx = ex->data[j];
      if (idx < nb) {
        std::memcpy(static_cast<std::uint8_t*>(dst) + static_cast<std::size_t>(idx) * 0x60u,
                    static_cast<const std::uint8_t*>(src) + static_cast<std::size_t>(idx) * 0x60u, 0x60);
      }
    }
  }
  g_partial.fetch_add(1, std::memory_order_relaxed);
  return dst;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t l = find_unique(kTag, kPatLodReq);
  if (!l) return false;

  std::uintptr_t disp = 0;
  bool steam_layout = false;
  std::uintptr_t hits[2]{};
  if (find_all(kPatCopy, hits, 2) == 1) {
    std::uintptr_t c = hits[0];
    std::uintptr_t e = find_unique(kTag, kPatExtra);
    std::uintptr_t k = find_unique(kTag, kPatCall);
    std::uintptr_t frame = find_unique(kTag, kPatFrame);
    std::uintptr_t lod = find_unique(kTag, kPatLod);
    if (!e || !k || !frame || !lod ||
        lod != frame + 0x7b || e != frame + 0x46c || k != frame + 0x636 ||
        rel32_target(c + 66) != e + 64 || rel32_target(k + 96) + 0x6d != l) {
      log_msg(kTag, "GOG copy/stack/LOD linkage differs");
      return false;
    }
    disp = c + 61;
  } else if (find_all(kPatSteamBlock, hits, 2) == 1) {
    std::uintptr_t sb = hits[0];
    std::uintptr_t sc = find_unique_in(sb + 0x200, 0x160, kPatSteamCallCheck);
    if (!sc) {
      log_msg(kTag, "Steam RD/EX linkage check failed");
      return false;
    }
    disp = sb + 123;
    steam_layout = true;
  } else {
    log_msg(kTag, "copy site not found");
    return false;
  }

  // Verify the original call targets the native memcpy IAT thunk (rejects pre-existing foreign hooks).
  std::uintptr_t memcpy_thunk = rel32_target(disp);
  if (!in_text(memcpy_thunk) || !match_bytes(memcpy_thunk, "FF 25 ?? ?? ?? ??") ||
      !in_rdata(rel32_target(memcpy_thunk + 2))) {
    log_msg(kTag, "memcpy call target %p is not the native IAT thunk (possible foreign hook)",
            reinterpret_cast<void*>(memcpy_thunk));
    return false;
  }

  // Callers allocate >= 0x38 bytes of outgoing arg space (caller passes up to 10 args to UpdateRefToLocal).
  // After `call stub`, caller's stack slots shift by +8 bytes.
  // GOG: dyn=rdi, rd=[rsp+0x78], ex=[rsp+0x90] -> write to [rsp+0x28] and [rsp+0x30]
  // Steam: dyn=rsi, rd=[rbp+0x08], ex=[rsp+0x68] -> write to [rsp+0x28] and [rsp+0x30]
  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, disp, 64);
  if (!cave) return false;
  std::uint8_t* w = cave;
  auto emit = [&](std::initializer_list<std::uint8_t> b) {
    for (std::uint8_t v : b) *w++ = v;
  };
  if (!steam_layout) {
    emit({0x49, 0x89, 0xF9});                         // mov r9, rdi (dyn)
    emit({0x48, 0x8B, 0x44, 0x24, 0x78});             // mov rax, [rsp+0x78] (rd)
    emit({0x48, 0x89, 0x44, 0x24, 0x28});             // mov [rsp+0x28], rax
    emit({0x48, 0x8B, 0x84, 0x24, 0x90, 0, 0, 0});    // mov rax, [rsp+0x90] (ex)
    emit({0x48, 0x89, 0x44, 0x24, 0x30});             // mov [rsp+0x30], rax
  } else {
    emit({0x49, 0x89, 0xF1});                         // mov r9, rsi (dyn)
    emit({0x48, 0x8B, 0x45, 0x08});                   // mov rax, [rbp+0x08] (rd)
    emit({0x48, 0x89, 0x44, 0x24, 0x28});             // mov [rsp+0x28], rax
    emit({0x48, 0x8B, 0x44, 0x24, 0x68});             // mov rax, [rsp+0x68] (ex)
    emit({0x48, 0x89, 0x44, 0x24, 0x30});             // mov [rsp+0x30], rax
  }
  emit({0xFF, 0x25, 0, 0, 0, 0});                     // jmp [rip+0] -> hook_copy
  auto fn = reinterpret_cast<std::uintptr_t>(&hook_copy);
  std::memcpy(w, &fn, 8);
  w += 8;

  if (!NearCodeSlab::seal_rx(cave, static_cast<std::size_t>(w - cave)) ||
      !prepare_call_redirect(disp, cave, g_patch_copy)) {
    return false;
  }

  g_ready = 1;
  log_msg(kTag, "ready site=%p variant=%s", reinterpret_cast<void*>(disp - 1), steam_layout ? "steam" : "gog");
  return true;
}

void poll_config() {
  g_verify.store(config_int("SkinCSCopyRequired", "Verify", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_active.store(true, std::memory_order_release);
    if (!apply_patch8(kTag, g_patch_copy)) {
      g_active.store(false, std::memory_order_release);
      return 0;
    }
    return 1;
  }
  restore_patch8(kTag, g_patch_copy);
  g_active.store(false, std::memory_order_release);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "SkinCSCopyRequired",
        .subsystem = "Animation",
        .summary = "Copy only LOD-required component-space bone transforms in GPUSkin dynamic data",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    poll_config,
    nullptr,
};

} // namespace

void register_skin_cscopy() { register_patch(&g_patch); }

} // namespace ep::patches
