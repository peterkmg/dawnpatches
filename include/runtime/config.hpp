#pragma once
#include <cstdint>

namespace ep {

void init_config(const char* ini_path);
const char* config_path();
std::uint32_t config_hash();

// Missing or unrecognized values use the setting's default.
bool config_toggle(const char* section, const char* key, bool fallback);
int config_int(const char* section, const char* key, int fallback);
double config_double(const char* section, const char* key, double fallback);

} // namespace ep
