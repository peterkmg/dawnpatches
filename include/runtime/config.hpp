#pragma once
#include <cstdint>
#include <string_view>

namespace ep {

enum class ToggleValue : std::uint8_t {
  Auto = 0,
  Off,
  On,
};

void init_config(const char* ini_path);
const char* config_path();
std::uint32_t config_hash();

// Reads Auto / 0 / 1 (also accepts true/false/yes/no/on/off).
ToggleValue config_toggle(const char* section, const char* key, ToggleValue fallback);
int config_int(const char* section, const char* key, int fallback);
double config_double(const char* section, const char* key, double fallback);

} // namespace ep
