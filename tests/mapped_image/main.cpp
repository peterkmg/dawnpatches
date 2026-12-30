#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/platform.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ep {
void register_builtin_patches();
}

namespace {

bool load_pe_image(const char* path, std::uint8_t*& base_out, std::uint32_t& img_size_out) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    return false;
  }
  IMAGE_DOS_HEADER dos{};
  if (std::fread(&dos, 1, sizeof(dos), f) != sizeof(dos) || dos.e_magic != IMAGE_DOS_SIGNATURE) {
    std::fclose(f);
    return false;
  }
  std::fseek(f, dos.e_lfanew, SEEK_SET);
  IMAGE_NT_HEADERS64 nt{};
  if (std::fread(&nt, 1, sizeof(nt), f) != sizeof(nt) || nt.Signature != IMAGE_NT_SIGNATURE) {
    std::fclose(f);
    return false;
  }
  img_size_out = nt.OptionalHeader.SizeOfImage;
  auto* base = static_cast<std::uint8_t*>(
      VirtualAlloc(nullptr, img_size_out, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
  if (!base) {
    std::fclose(f);
    return false;
  }

  std::fseek(f, 0, SEEK_SET);
  std::fread(base, 1, nt.OptionalHeader.SizeOfHeaders, f);

  const auto* nt_mem = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos.e_lfanew);
  const IMAGE_SECTION_HEADER* sect = IMAGE_FIRST_SECTION(nt_mem);
  for (std::uint16_t i = 0; i < nt_mem->FileHeader.NumberOfSections; ++i, ++sect) {
    if (sect->SizeOfRawData == 0) continue;
    std::fseek(f, static_cast<long>(sect->PointerToRawData), SEEK_SET);
    std::size_t to_read = sect->SizeOfRawData;
    if (sect->VirtualAddress + to_read > img_size_out) to_read = img_size_out - sect->VirtualAddress;
    std::fread(base + sect->VirtualAddress, 1, to_read, f);
  }
  std::fclose(f);
  base_out = base;
  return true;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: mapped_image_test <path-to-Dawnwalker.exe>\n");
    return 2;
  }

  ep::detect_platform();
  ep::init_log(nullptr, ep::platform().is_wine);
  ep::set_verbose_logging(true);
  ep::set_log_stderr(true);

  std::uint8_t* base = nullptr;
  std::uint32_t img_size = 0;
  if (!load_pe_image(argv[1], base, img_size)) {
    std::fprintf(stderr, "FAIL: could not load PE image %s\n", argv[1]);
    return 1;
  }

  if (!ep::init_target_image(reinterpret_cast<std::uintptr_t>(base), true)) {
    std::fprintf(stderr, "FAIL: init_target_image failed\n");
    return 1;
  }

  const auto& img = ep::target_image();
  std::printf("Mapped %s: build=%s ts=%08x size=%08x text=%p+%zu rdata=%p+%zu\n",
              argv[1], ep::build_name(img.build), img.timestamp, img.size_of_image,
              reinterpret_cast<void*>(img.text.base), img.text.size,
              reinterpret_cast<void*>(img.rdata.base), img.rdata.size);

  if (img.build == ep::BuildId::Unknown) {
    std::fprintf(stderr, "FAIL: unrecognized build profile\n");
    return 1;
  }

  // Snapshot original .text and .rdata for exact rollback verification
  std::vector<std::uint8_t> orig_text(img.text.size);
  std::memcpy(orig_text.data(), reinterpret_cast<const void*>(img.text.base), img.text.size);
  std::vector<std::uint8_t> orig_rdata(img.rdata.size);
  if (img.rdata.size > 0) {
    std::memcpy(orig_rdata.data(), reinterpret_cast<const void*>(img.rdata.base), img.rdata.size);
  }

  ep::register_builtin_patches();
  std::size_t n = ep::patch_count();
  std::printf("Registered patches: %zu\n", n);

  int failures = 0;

  // Phase 1: Individual install + rollback check
  for (std::size_t i = 0; i < n; ++i) {
    ep::Patch* p = ep::patch_at(i);
    int r1 = p->set(true);
    if (r1 == 0) {
      std::fprintf(stderr, "FAIL: individual install failed for %s\n", p->meta.key);
      ++failures;
      continue;
    }
    if (r1 > 0) {
      const bool incremental = std::strcmp(p->meta.key, "GCIncrementalReachability") == 0;
      const bool gog = img.build == ep::BuildId::Gog_1_2_1;
      const auto* cleanup = base + (gog ? 0x1422E0E : 0x1ACDAB4);
      auto* retirement = base + (gog ? 0x1706822 : 0x1816436);
      const auto* original = orig_text.data() + (reinterpret_cast<std::uintptr_t>(retirement) - img.text.base);
      if (incremental) {
        const auto cave = ep::rel32_target(reinterpret_cast<std::uintptr_t>(retirement + 1));
        MEMORY_BASIC_INFORMATION info{};
        if (std::memcmp(retirement - 16, original - 16, 18) != 0 ||
            std::memcmp(retirement + 5, original + 5, 12) != 0 ||
            !VirtualQuery(reinterpret_cast<void*>(cave), &info, sizeof(info)) ||
            info.Protect != PAGE_EXECUTE_READ || ep::in_image(cave) ||
            !ep::match_bytes(cave, "48 8D 55 B0 48 B8 ?? ?? ?? ?? ?? ?? ?? ?? FF E0")) {
          std::fprintf(stderr, "FAIL: expected a near retirement stub with the stock gate intact\n");
          ++failures;
        }
      }
      if (incremental && std::memcmp(cleanup, "\x41\xB9\x10\x00\x00\x40", 6) != 0) {
        std::fprintf(stderr, "FAIL: cleanup does not exclude garbage worlds\n");
        ++failures;
      }
      int r0 = p->set(false);
      if (r0 != 0) {
        std::fprintf(stderr, "FAIL: individual restore failed for %s (returned %d)\n", p->meta.key, r0);
        ++failures;
      }
      if (incremental) {
        // Reject interference at the redirect itself, then at the final branch
        // after installing both guards and changing the GC globals.
        auto& branch = base[gog ? 0x1421F8B : 0x1ACCEBF];
        auto* allow = base + (gog ? 0xA47050C : 0xA4F058C);
        auto* limit = base + (gog ? 0xA0C6604 : 0xA146624);
        std::uint8_t globals[8];
        std::memcpy(globals, allow, 4);
        std::memcpy(globals + 4, limit, 4);
        for (auto* conflict : {retirement + 1, retirement + 4, &branch}) {
          *conflict ^= 1;
          int retry = p->set(true);
          *conflict ^= 1;
          if (retry != 0 || std::memcmp(cleanup, "\x41\xB9\x10\x00\x00\x00", 6) != 0 ||
              std::memcmp(retirement, original, 5) != 0 ||
              std::memcmp(allow, globals, 4) != 0 || std::memcmp(limit, globals + 4, 4) != 0 ||
              std::memcmp(orig_text.data(), reinterpret_cast<const void*>(img.text.base), img.text.size) ||
              std::memcmp(orig_rdata.data(), reinterpret_cast<const void*>(img.rdata.base), img.rdata.size)) {
            std::fprintf(stderr, "FAIL: incomplete incremental reachability rollback\n");
            ++failures;
          }
        }
      }
      if (std::memcmp(orig_text.data(), reinterpret_cast<const void*>(img.text.base), img.text.size) != 0) {
        std::fprintf(stderr, "FAIL: .text mismatch after restoring %s\n", p->meta.key);
        ++failures;
        std::memcpy(reinterpret_cast<void*>(img.text.base), orig_text.data(), img.text.size);
        ep::reset_patch_registry_for_tests();
      }
      if (img.rdata.size > 0 &&
          std::memcmp(orig_rdata.data(), reinterpret_cast<const void*>(img.rdata.base), img.rdata.size) != 0) {
        std::fprintf(stderr, "FAIL: .rdata mismatch after restoring %s\n", p->meta.key);
        ++failures;
        std::memcpy(reinterpret_cast<void*>(img.rdata.base), orig_rdata.data(), img.rdata.size);
      }
    } else {
      std::printf("  [deferred-ok] %s (requires runtime engine init)\n", p->meta.key);
    }
  }

  // Phase 2: Combined simultaneous install (checks zero overlaps across all patches) + full rollback
  std::vector<ep::Patch*> active_list;
  for (std::size_t i = 0; i < n; ++i) {
    ep::Patch* p = ep::patch_at(i);
    int r = p->set(true);
    if (r > 0) active_list.push_back(p);
    else if (r == 0) {
      std::fprintf(stderr, "FAIL: combined install failed for %s\n", p->meta.key);
      ++failures;
    }
  }
  for (std::size_t i = active_list.size(); i > 0; --i) {
    ep::Patch* p = active_list[i - 1];
    if (p->set(false) != 0) {
      std::fprintf(stderr, "FAIL: combined restore failed for %s\n", p->meta.key);
      ++failures;
    }
  }

  if (std::memcmp(orig_text.data(), reinterpret_cast<const void*>(img.text.base), img.text.size) != 0) {
    std::fprintf(stderr, "FAIL: .text mismatch after full combined rollback\n");
    ++failures;
  }
  if (img.rdata.size > 0 &&
      std::memcmp(orig_rdata.data(), reinterpret_cast<const void*>(img.rdata.base), img.rdata.size) != 0) {
    std::fprintf(stderr, "FAIL: .rdata mismatch after full combined rollback\n");
    ++failures;
  }

  VirtualFree(base, 0, MEM_RELEASE);
  if (failures == 0) {
    std::printf("PASS: %zu/%zu patches verified cleanly on %s (%zu active, exact .text/.rdata restore)\n",
                n, n, ep::build_name(img.build), active_list.size());
    return 0;
  }
  std::fprintf(stderr, "FAIL: %d error(s) on %s\n", failures, ep::build_name(img.build));
  return 1;
}
