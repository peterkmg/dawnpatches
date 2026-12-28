#include "runtime/log.hpp"
#include <cstring>

namespace ep {

namespace {
CRITICAL_SECTION g_log_cs;
bool g_log_cs_ready = false;
bool g_verbose = false;
bool g_log_stderr = false;
FILE* g_log_file = nullptr;
char g_log_path[MAX_PATH]{};

void ensure_dir_chain(const char* path) {
  char buf[MAX_PATH];
  std::strncpy(buf, path, sizeof(buf) - 1);
  buf[sizeof(buf) - 1] = '\0';
  for (char* p = buf + 3; *p; ++p) {
    if (*p == '\\' || *p == '/') {
      char saved = *p;
      *p = '\0';
      CreateDirectoryA(buf, nullptr);
      *p = saved;
    }
  }
}

void write_v(const char* tag, const char* fmt, va_list args) {
  if (!g_log_cs_ready) return;
  EnterCriticalSection(&g_log_cs);
  if (g_log_file) {
    SYSTEMTIME st{};
    GetLocalTime(&st);
    va_list copy;
    va_copy(copy, args);
    std::fprintf(g_log_file, "%02u:%02u:%02u.%03u [%s] ",
                 st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, tag);
    std::vfprintf(g_log_file, fmt, copy);
    std::fputc('\n', g_log_file);
    std::fflush(g_log_file);
    va_end(copy);
  }
  if (g_log_stderr) {
    std::fprintf(stderr, "  [%s] ", tag);
    std::vfprintf(stderr, fmt, args);
    std::fputc('\n', stderr);
  }
  LeaveCriticalSection(&g_log_cs);
}
} // namespace

void init_log(HMODULE self_module, bool /*is_wine*/) {
  if (!g_log_cs_ready) {
    InitializeCriticalSection(&g_log_cs);
    g_log_cs_ready = true;
  }
  EnterCriticalSection(&g_log_cs);
  if (g_log_file) {
    LeaveCriticalSection(&g_log_cs);
    return;
  }

  // Primary location: %LOCALAPPDATA%\Dawnwalker\Saved\Logs\EnginePatches.log (UAC-safe on Windows)
  char local_app[MAX_PATH]{};
  DWORD n = GetEnvironmentVariableA("LOCALAPPDATA", local_app, static_cast<DWORD>(sizeof(local_app)));
  if (n > 0 && n < MAX_PATH - 48) {
    std::snprintf(g_log_path, sizeof(g_log_path), "%s\\Dawnwalker\\Saved\\Logs\\EnginePatches.log", local_app);
    ensure_dir_chain(g_log_path);
    g_log_file = std::fopen(g_log_path, "w");
  }

  // Fallback: next to EnginePatches.asi
  if (!g_log_file && self_module) {
    char mod[MAX_PATH]{};
    if (GetModuleFileNameA(self_module, mod, MAX_PATH) > 0) {
      if (char* dot = std::strrchr(mod, '.')) {
        std::strcpy(dot, ".log");
        std::snprintf(g_log_path, sizeof(g_log_path), "%s", mod);
        g_log_file = std::fopen(g_log_path, "w");
      }
    }
  }

  // Last resort: %TEMP%\EnginePatches.log
  if (!g_log_file) {
    char tmp[MAX_PATH]{};
    DWORD tn = GetTempPathA(MAX_PATH, tmp);
    if (tn > 0 && tn < MAX_PATH - 24) {
      std::snprintf(g_log_path, sizeof(g_log_path), "%sEnginePatches.log", tmp);
      g_log_file = std::fopen(g_log_path, "w");
    }
  }
  LeaveCriticalSection(&g_log_cs);
}

void set_verbose_logging(bool enabled) { g_verbose = enabled; }
void set_log_stderr(bool enabled) { g_log_stderr = enabled; }
bool verbose_logging() { return g_verbose; }
const char* log_path() { return g_log_path; }

void log_msg(const char* tag, const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  write_v(tag, fmt, args);
  va_end(args);
}

void log_verbose(const char* tag, const char* fmt, ...) {
  if (!g_verbose) return;
  va_list args;
  va_start(args, fmt);
  write_v(tag, fmt, args);
  va_end(args);
}

void flush_log() {
  if (!g_log_cs_ready) return;
  EnterCriticalSection(&g_log_cs);
  if (g_log_file) std::fflush(g_log_file);
  LeaveCriticalSection(&g_log_cs);
}

} // namespace ep
