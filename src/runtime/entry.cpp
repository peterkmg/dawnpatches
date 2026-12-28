#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/diagnostics.hpp"
#include "runtime/log.hpp"
#include "runtime/platform.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <cstdio>
#include <cstring>

namespace ep {
// Defined by patch registration translation unit
void register_builtin_patches();
} // namespace ep

namespace {
HMODULE g_self_module = nullptr;
DWORD g_attach_tid = 0;
volatile LONG g_init_state = 0; // 0 = uninitialized, 1 = initializing/done

const char* gpu_vendor_str(ep::GpuVendor v) {
  switch (v) {
    case ep::GpuVendor::Nvidia: return "NVIDIA";
    case ep::GpuVendor::Amd: return "AMD";
    case ep::GpuVendor::Intel: return "Intel";
    default: return "Unknown";
  }
}

DWORD WINAPI live_reload_thread(LPVOID) {
  for (;;) {
    Sleep(1000);
    std::uint32_t h = ep::config_hash();
    ep::poll_diagnostics();
    ep::apply_all_patches();
    ep::write_state_file(h);
  }
  return 0;
}

void run_initialization() {
  if (InterlockedCompareExchange(&g_init_state, 1, 0) != 0) return;

  ep::detect_platform();
  const auto& plat = ep::platform();
  ep::init_log(g_self_module, plat.is_wine);

  // Pin our DLL for process lifetime before installing code redirects or spawning background threads
  // so external FreeLibrary cannot unmap active trampolines or hook handlers.
  HMODULE pinned = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                          reinterpret_cast<LPCWSTR>(&run_initialization), &pinned)) {
    ep::log_msg("core", "failed to pin module (%lu); staying inactive", GetLastError());
    return;
  }

  // Refuse duplicate ownership if legacy DawnwalkerPerfFix.asi is also loaded
  if (GetModuleHandleA("DawnwalkerPerfFix.asi") != nullptr) {
    ep::log_msg("core", "legacy DawnwalkerPerfFix.asi detected; EnginePatches staying inactive to prevent conflicts");
    return;
  }

  // Locate EnginePatches.ini next to EnginePatches.asi
  char ini_path[MAX_PATH]{};
  if (g_self_module && GetModuleFileNameA(g_self_module, ini_path, MAX_PATH) > 0) {
    if (char* dot = std::strrchr(ini_path, '.')) {
      std::strcpy(dot, ".ini");
    }
  }
  ep::init_config(ini_path);
  ep::init_diagnostics(g_attach_tid);
  ep::poll_diagnostics();

  if (!ep::init_target_image()) {
    ep::log_msg("core", "failed to inspect game executable PE header; no patches applied");
    return;
  }

  const auto& img = ep::target_image();
  ep::log_msg("core",
              "Dawnwalker Engine Patches 0.1.0 | build=%s (ts=%08x size=%08x) | os=%s%s | cpu=%ucores ram=%llu/%lluMiB avx2=%d fma=%d aes=%d erms=%d | gpu=%s (%s) | ini=%s",
              ep::build_name(img.build), img.timestamp, img.size_of_image,
              plat.is_wine ? "Wine " : "Windows", plat.is_wine ? plat.wine_version : "",
              plat.logical_cores,
              static_cast<unsigned long long>(plat.avail_ram_mib),
              static_cast<unsigned long long>(plat.total_ram_mib),
              plat.cpu.avx2 ? 1 : 0, plat.cpu.fma ? 1 : 0, plat.cpu.aes ? 1 : 0, plat.cpu.erms ? 1 : 0,
              gpu_vendor_str(plat.gpu_vendor), plat.gpu_name[0] ? plat.gpu_name : "n/a",
              ep::config_path());

  if (img.build == ep::BuildId::Unknown) {
    ep::log_msg("core", "unsupported executable build %08x/%08x; no patches applied",
                img.timestamp, img.size_of_image);
    return;
  }

  ep::register_builtin_patches();
  std::uint32_t h = ep::config_hash();
  ep::apply_all_patches();

  bool live_reload = ep::config_toggle("Diagnostics", "LiveReload", ep::ToggleValue::Off) == ep::ToggleValue::On;
  if (live_reload) {
    ep::write_state_file(h);
    ep::log_msg("core", "LiveReload enabled; starting 1s monitor thread");
    CreateThread(nullptr, 0, live_reload_thread, nullptr, 0, nullptr);
  }
}

DWORD WINAPI fallback_bootstrap_thread(LPVOID) {
  // Give Ultimate ASI Loader a brief window to invoke InitializeASI directly first
  Sleep(50);
  run_initialization();
  return 0;
}
} // namespace

extern "C" __declspec(dllexport) void InitializeASI() {
  run_initialization();
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID) {
  if (reason == DLL_PROCESS_ATTACH) {
    g_self_module = hinst;
    g_attach_tid = GetCurrentThreadId();
    DisableThreadLibraryCalls(hinst);
    // Pin our own module before spawning the bootstrap thread so an immediate external FreeLibrary
    // cannot unmap the fallback thread entry point or active code caves.
    HMODULE pinned = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&DllMain), &pinned)) {
      return TRUE;
    }
    // Do not run pattern scanning or I/O under the Windows loader lock.
    // Ultimate ASI Loader calls InitializeASI() directly; older loaders use the fallback thread.
    HANDLE th = CreateThread(nullptr, 0, fallback_bootstrap_thread, nullptr, 0, nullptr);
    if (th) CloseHandle(th);
  }
  return TRUE;
}
