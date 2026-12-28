#include "runtime/pattern.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include <cstring>

namespace ep {

namespace {
bool match_at(const std::uint8_t* ptr, const ParsedPattern& pat) {
  for (std::size_t i = 0; i < pat.length; ++i) {
    if (pat.mask[i] && ptr[i] != pat.bytes[i]) return false;
  }
  return true;
}
} // namespace

bool match_bytes(std::uintptr_t addr, std::string_view hex) {
  ParsedPattern pat = parse_pattern(hex);
  if (!pat.valid || !addr) return false;
  return match_at(reinterpret_cast<const std::uint8_t*>(addr), pat);
}

std::uintptr_t find_unique_in(std::uintptr_t start, std::size_t size, std::string_view hex) {
  ParsedPattern pat = parse_pattern(hex);
  if (!pat.valid || !start || size < pat.length) return 0;

  // Pick first non-wildcard byte for fast anchor scanning
  std::size_t anchor_off = 0;
  while (anchor_off < pat.length && pat.mask[anchor_off] == 0) ++anchor_off;
  if (anchor_off >= pat.length) return 0;
  std::uint8_t anchor = pat.bytes[anchor_off];

  const auto* base = reinterpret_cast<const std::uint8_t*>(start);
  const std::size_t limit = size - pat.length;
  std::uintptr_t hit = 0;
  int hits = 0;

  std::size_t pos = 0;
  while (pos <= limit) {
    const void* found = std::memchr(base + pos + anchor_off, anchor, (limit - pos) + 1);
    if (!found) break;
    std::size_t candidate = static_cast<std::size_t>(static_cast<const std::uint8_t*>(found) - base) - anchor_off;
    if (match_at(base + candidate, pat)) {
      hit = start + candidate;
      ++hits;
      if (hits > 1) return 0;
    }
    pos = candidate + 1;
  }
  return hits == 1 ? hit : 0;
}

std::size_t find_all(std::string_view hex, std::uintptr_t* out, std::size_t max_out) {
  const auto& img = target_image();
  if (!img.text.base || img.text.size == 0) return 0;
  ParsedPattern pat = parse_pattern(hex);
  if (!pat.valid || img.text.size < pat.length) return 0;

  std::size_t anchor_off = 0;
  while (anchor_off < pat.length && pat.mask[anchor_off] == 0) ++anchor_off;
  if (anchor_off >= pat.length) return 0;
  std::uint8_t anchor = pat.bytes[anchor_off];

  const auto* base = reinterpret_cast<const std::uint8_t*>(img.text.base);
  const std::size_t limit = img.text.size - pat.length;
  std::size_t hits = 0;
  std::size_t pos = 0;
  while (pos <= limit) {
    const void* found = std::memchr(base + pos + anchor_off, anchor, (limit - pos) + 1);
    if (!found) break;
    std::size_t candidate = static_cast<std::size_t>(static_cast<const std::uint8_t*>(found) - base) - anchor_off;
    if (match_at(base + candidate, pat)) {
      if (out && hits < max_out) out[hits] = img.text.base + candidate;
      ++hits;
    }
    pos = candidate + 1;
  }
  return hits;
}

std::uintptr_t find_unique(const char* tag, std::string_view hex) {
  std::uintptr_t hit = 0;
  std::size_t hits = find_all(hex, &hit, 1);
  if (hits != 1) {
    log_msg(tag, "pattern found %zu times (expected 1): disabled", hits);
    return 0;
  }
  return hit;
}

} // namespace ep
