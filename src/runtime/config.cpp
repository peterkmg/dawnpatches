#include "runtime/config.hpp"
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ep {

namespace {
char g_ini_path[MAX_PATH]{};

bool eq_ci(const char* a, const char* b) {
  while (*a && *b) {
    char ca = *a >= 'A' && *a <= 'Z' ? static_cast<char>(*a - 'A' + 'a') : *a;
    char cb = *b >= 'A' && *b <= 'Z' ? static_cast<char>(*b - 'A' + 'a') : *b;
    if (ca != cb) return false;
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}
} // namespace

void init_config(const char* ini_path) {
  if (!ini_path) {
    g_ini_path[0] = '\0';
    return;
  }
  std::strncpy(g_ini_path, ini_path, sizeof(g_ini_path) - 1);
  g_ini_path[sizeof(g_ini_path) - 1] = '\0';
}

const char* config_path() { return g_ini_path; }

std::uint32_t config_hash() {
  if (g_ini_path[0] == '\0') return 0;
  FILE* f = std::fopen(g_ini_path, "rb");
  if (!f) return 0;
  std::uint32_t h = 2166136261u;
  int c = 0;
  while ((c = std::fgetc(f)) != EOF) {
    h = (h ^ static_cast<std::uint8_t>(c)) * 16777619u;
  }
  std::fclose(f);
  return h;
}

ToggleValue config_toggle(const char* section, const char* key, ToggleValue fallback) {
  if (g_ini_path[0] == '\0') return fallback;
  char buf[64]{};
  DWORD n = GetPrivateProfileStringA(section, key, "", buf, static_cast<DWORD>(sizeof(buf)), g_ini_path);
  if (n == 0) return fallback;
  // Trim leading/trailing whitespace and inline ';' comments
  char* s = buf;
  while (*s == ' ' || *s == '\t') ++s;
  if (char* semi = std::strchr(s, ';')) *semi = '\0';
  char* end = s + std::strlen(s);
  while (end > s && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
  *end = '\0';
  if (*s == '\0') return fallback;

  if (eq_ci(s, "auto")) return ToggleValue::Auto;
  if (eq_ci(s, "1") || eq_ci(s, "true") || eq_ci(s, "on") || eq_ci(s, "yes")) return ToggleValue::On;
  if (eq_ci(s, "0") || eq_ci(s, "false") || eq_ci(s, "off") || eq_ci(s, "no")) return ToggleValue::Off;
  return fallback;
}

int config_int(const char* section, const char* key, int fallback) {
  if (g_ini_path[0] == '\0') return fallback;
  return static_cast<int>(GetPrivateProfileIntA(section, key, fallback, g_ini_path));
}

double config_double(const char* section, const char* key, double fallback) {
  if (g_ini_path[0] == '\0') return fallback;
  char buf[64]{};
  DWORD n = GetPrivateProfileStringA(section, key, "", buf, static_cast<DWORD>(sizeof(buf)), g_ini_path);
  if (n == 0) return fallback;
  char* end = nullptr;
  double val = std::strtod(buf, &end);
  return (end != buf) ? val : fallback;
}

} // namespace ep
