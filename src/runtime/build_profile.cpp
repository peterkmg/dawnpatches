#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include <windows.h>
#include <cstring>

namespace ep {

namespace {
ImageInfo g_image{};
} // namespace

const char* build_name(BuildId id) {
  switch (id) {
    case BuildId::Gog_1_2_1: return "GOG 1.2.1 (CL 276474)";
    case BuildId::Steam_1_2_1: return "Steam 1.2.1 (CL 276474)";
    default: return "Unknown";
  }
}

bool init_target_image(std::uintptr_t base_override, bool mapped_fixture) {
  g_image = {};
  std::uintptr_t base = base_override ? base_override
                                      : reinterpret_cast<std::uintptr_t>(GetModuleHandleA(nullptr));
  if (!base) return false;

  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
  if (nt->Signature != IMAGE_NT_SIGNATURE || nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64) {
    return false;
  }

  g_image.base = base;
  g_image.opt_image_base = static_cast<std::uintptr_t>(nt->OptionalHeader.ImageBase);
  g_image.timestamp = nt->FileHeader.TimeDateStamp;
  g_image.size_of_image = nt->OptionalHeader.SizeOfImage;
  g_image.is_mapped_fixture = mapped_fixture;

  if (g_image.timestamp == 0x8d3eb168u && g_image.size_of_image == 0xaf25000u) {
    g_image.build = BuildId::Gog_1_2_1;
  } else if (g_image.timestamp == 0x6c93de8eu && g_image.size_of_image == 0xafdd000u) {
    g_image.build = BuildId::Steam_1_2_1;
  } else {
    g_image.build = BuildId::Unknown;
  }

  const IMAGE_SECTION_HEADER* sect = IMAGE_FIRST_SECTION(nt);
  for (std::uint16_t i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++sect) {
    if (std::memcmp(sect->Name, ".text", 6) == 0) {
      g_image.text = {base + sect->VirtualAddress, sect->Misc.VirtualSize};
    } else if (std::memcmp(sect->Name, ".rdata", 7) == 0) {
      g_image.rdata = {base + sect->VirtualAddress, sect->Misc.VirtualSize};
    } else if (std::memcmp(sect->Name, ".data", 6) == 0) {
      g_image.data = {base + sect->VirtualAddress, sect->Misc.VirtualSize};
    }
  }
  return g_image.text.base != 0 && g_image.text.size > 0;
}

const ImageInfo& target_image() { return g_image; }

bool in_image(std::uintptr_t addr) {
  return g_image.base != 0 && addr >= g_image.base && addr < g_image.base + g_image.size_of_image;
}

bool in_text(std::uintptr_t addr) {
  return g_image.text.base != 0 && addr >= g_image.text.base && addr < g_image.text.base + g_image.text.size;
}

bool in_rdata(std::uintptr_t addr) {
  return g_image.rdata.base != 0 && addr >= g_image.rdata.base && addr < g_image.rdata.base + g_image.rdata.size;
}

bool in_data(std::uintptr_t addr) {
  return g_image.data.base != 0 && addr >= g_image.data.base && addr < g_image.data.base + g_image.data.size;
}

} // namespace ep
