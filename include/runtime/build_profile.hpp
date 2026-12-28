#pragma once
#include <cstddef>
#include <cstdint>

namespace ep {

enum class BuildId : std::uint8_t {
  Unknown = 0,
  Gog_1_2_1,
  Steam_1_2_1,
};

struct SectionSpan {
  std::uintptr_t base = 0;
  std::size_t size = 0;
};

struct ImageInfo {
  std::uintptr_t base = 0;
  std::uintptr_t opt_image_base = 0;
  std::uint32_t timestamp = 0;
  std::uint32_t size_of_image = 0;
  BuildId build = BuildId::Unknown;
  SectionSpan text{};
  SectionSpan rdata{};
  SectionSpan data{};
  bool is_mapped_fixture = false;
};

bool init_target_image(std::uintptr_t base_override = 0, bool mapped_fixture = false);
const ImageInfo& target_image();
const char* build_name(BuildId id);
bool in_image(std::uintptr_t addr);
bool in_text(std::uintptr_t addr);
bool in_rdata(std::uintptr_t addr);
bool in_data(std::uintptr_t addr);

} // namespace ep
