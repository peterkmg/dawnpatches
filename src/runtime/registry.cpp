#include "runtime/registry.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/platform.hpp"
#include <windows.h>
#include <cstring>

namespace ep {

namespace {
constexpr std::size_t kMaxPatches = 96;
Patch* g_patches[kMaxPatches]{};
std::size_t g_patch_count = 0;
} // namespace

const char* section_name(IniSection s) {
  switch (s) {
    case IniSection::General: return "General";
    case IniSection::Optional: return "Optional";
    case IniSection::Platform: return "Platform";
    case IniSection::Diagnostics: return "Diagnostics";
  }
  return "General";
}

bool register_patch(Patch* patch) {
  if (!patch || !patch->meta.key || !patch->set || g_patch_count >= kMaxPatches) return false;
  for (std::size_t i = 0; i < g_patch_count; ++i) {
    if (std::strcmp(g_patches[i]->meta.key, patch->meta.key) == 0) return false;
  }
  g_patches[g_patch_count++] = patch;
  return true;
}

std::size_t patch_count() { return g_patch_count; }
Patch* patch_at(std::size_t idx) { return idx < g_patch_count ? g_patches[idx] : nullptr; }

Patch* find_patch(const char* key) {
  if (!key) return nullptr;
  for (std::size_t i = 0; i < g_patch_count; ++i) {
    if (std::strcmp(g_patches[i]->meta.key, key) == 0) return g_patches[i];
  }
  return nullptr;
}

bool is_patch_eligible(const PatchMeta& meta, const char** reason_out) {
  const auto& p = platform();
  if (meta.platform == PlatformScope::WineOnly && !p.is_wine) {
    if (reason_out) *reason_out = "Wine/Proton only";
    return false;
  }
  if (meta.platform == PlatformScope::WindowsOnly && p.is_wine) {
    if (reason_out) *reason_out = "native Windows only";
    return false;
  }
  if (meta.cpu_req.sse41 && !p.cpu.sse41) {
    if (reason_out) *reason_out = "requires SSE4.1";
    return false;
  }
  if (meta.cpu_req.aes && !p.cpu.aes) {
    if (reason_out) *reason_out = "requires AES-NI";
    return false;
  }
  if (meta.cpu_req.avx && !p.cpu.avx) {
    if (reason_out) *reason_out = "requires AVX + OSXSAVE";
    return false;
  }
  if (meta.cpu_req.avx2 && !p.cpu.avx2) {
    if (reason_out) *reason_out = "requires AVX2 + OSXSAVE";
    return false;
  }
  if (meta.cpu_req.fma && !p.cpu.fma) {
    if (reason_out) *reason_out = "requires FMA + OSXSAVE";
    return false;
  }
  if (meta.cpu_req.erms && !p.cpu.erms) {
    if (reason_out) *reason_out = "requires ERMS";
    return false;
  }
  if (meta.cpu_req.cmpxchg16b && !p.cpu.cmpxchg16b) {
    if (reason_out) *reason_out = "requires CMPXCHG16B";
    return false;
  }
  return true;
}

void apply_all_patches() {
  bool master_enabled = config_toggle("General", "Enabled", ToggleValue::On) != ToggleValue::Off;
  const auto& plat = platform();

  for (std::size_t i = 0; i < g_patch_count; ++i) {
    Patch* p = g_patches[i];
    if (p->poll_config) p->poll_config();

    const char* reason = nullptr;
    bool eligible = is_patch_eligible(p->meta, &reason);
    bool want = false;

    if (master_enabled && eligible) {
      ToggleValue def = p->meta.default_auto_on ? ToggleValue::Auto : ToggleValue::Off;
      ToggleValue cfg = config_toggle(section_name(p->meta.section), p->meta.key, def);
      if (cfg == ToggleValue::On) {
        want = true;
      } else if (cfg == ToggleValue::Auto) {
        if (p->meta.gpu == GpuScope::NvidiaVerified) {
          want = (plat.gpu_vendor == GpuVendor::Nvidia);
        } else {
          want = p->meta.default_auto_on;
        }
      }
    } else if (!eligible && p->last_asked == 0) {
      log_verbose(p->meta.key, "skipped (%s)", reason ? reason : "ineligible");
    }

    int ask_code = want ? 2 : 1;
    if ((want == p->active && !p->draining) || p->last_asked == ask_code) continue;
    p->last_asked = ask_code;

    int res = p->set(want);
    if (res < 0) {
      // Engine state not initialized yet or live teardown still draining; allow retry or re-enable next poll.
      p->draining = !want && p->active;
      p->last_asked = 0;
      continue;
    }
    p->draining = false;
    p->active = (res != 0);
    if (p->active == want) {
      log_msg(p->meta.key, "%s", p->active ? "on" : "off");
    } else {
      log_msg(p->meta.key, "could not switch to %s (remains %s)",
              want ? "on" : "off", p->active ? "on" : "off");
    }
  }
}

void disable_all_patches() {
  for (std::size_t i = g_patch_count; i > 0; --i) {
    Patch* p = g_patches[i - 1];
    if (!p->active) continue;
    int res = p->set(false);
    p->active = (res != 0);
    p->last_asked = 1;
  }
}

void write_state_file(std::uint32_t expected_hash) {
  std::uint32_t now = config_hash();
  if (now != expected_hash) return;

  char path[MAX_PATH]{};
  char tmp_path[MAX_PATH]{};
  std::strncpy(path, log_path(), sizeof(path) - 1);
  if (char* dot = std::strrchr(path, '.')) {
    std::strcpy(dot, ".state");
  } else {
    return;
  }
  std::snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);

  FILE* f = std::fopen(tmp_path, "wb");
  if (!f) return;
  std::fprintf(f, "[Runtime]\nProtocol=2\nPid=%lu\nConfigHash=%08x\n[Applied]\n",
               static_cast<unsigned long>(GetCurrentProcessId()), now);
  for (std::size_t i = 0; i < g_patch_count; ++i) {
    std::fprintf(f, "%s=%d\n", g_patches[i]->meta.key, g_patches[i]->active ? 1 : 0);
  }
  for (std::size_t i = 0; i < g_patch_count; ++i) {
    if (g_patches[i]->report_stats) g_patches[i]->report_stats(f);
  }
  if (std::fclose(f) == 0) {
    MoveFileExA(tmp_path, path, MOVEFILE_REPLACE_EXISTING);
  }
}

} // namespace ep
