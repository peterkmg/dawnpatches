#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ep {

inline constexpr std::size_t kMaxPatternBytes = 256;

struct ParsedPattern {
  std::array<std::uint8_t, kMaxPatternBytes> bytes{};
  std::array<std::uint8_t, kMaxPatternBytes> mask{};
  std::size_t length = 0;
  bool valid = false;
};

constexpr int hex_nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

constexpr ParsedPattern parse_pattern(std::string_view hex) {
  ParsedPattern out{};
  std::size_t i = 0;
  while (i < hex.size()) {
    while (i < hex.size() && (hex[i] == ' ' || hex[i] == '\t')) ++i;
    if (i >= hex.size()) break;
    if (out.length >= kMaxPatternBytes) return {};
    if (hex[i] == '?') {
      out.bytes[out.length] = 0;
      out.mask[out.length] = 0;
      ++out.length;
      ++i;
      if (i < hex.size() && hex[i] == '?') ++i;
      continue;
    }
    if (i + 1 >= hex.size()) return {};
    int hi = hex_nibble(hex[i]);
    int lo = hex_nibble(hex[i + 1]);
    if (hi < 0 || lo < 0) return {};
    out.bytes[out.length] = static_cast<std::uint8_t>((hi << 4) | lo);
    out.mask[out.length] = 1;
    ++out.length;
    i += 2;
  }
  out.valid = (out.length > 0);
  return out;
}

// Unique match in the target executable's .text section, or 0 (logged).
std::uintptr_t find_unique(const char* tag, std::string_view hex);

// Collect up to `max_out` matches in .text, returning total matches found.
std::size_t find_all(std::string_view hex, std::uintptr_t* out, std::size_t max_out);

// Unique match in an arbitrary memory range, or 0.
std::uintptr_t find_unique_in(std::uintptr_t start, std::size_t size, std::string_view hex);

// Verify exact/masked bytes at an address.
bool match_bytes(std::uintptr_t addr, std::string_view hex);

// Resolve a RIP-relative 32-bit displacement starting at `disp_addr`.
inline std::uintptr_t rel32_target(std::uintptr_t disp_addr) {
  std::int32_t disp = 0;
  __builtin_memcpy(&disp, reinterpret_cast<const void*>(disp_addr), sizeof(disp));
  return static_cast<std::uintptr_t>(static_cast<std::intptr_t>(disp_addr + 4) + disp);
}

// Check whether a signed rel32 jump/call from `next_ip` to `dst` fits in int32.
inline bool fits_rel32(std::uintptr_t next_ip, std::uintptr_t dst) {
  std::int64_t delta = static_cast<std::int64_t>(dst) - static_cast<std::int64_t>(next_ip);
  return delta >= INT32_MIN && delta <= INT32_MAX;
}

} // namespace ep
