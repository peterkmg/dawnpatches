#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ep {

// Up-to-16-byte atomic (or startup-safe) code/data patch record with checked VirtualProtect and overlap guard.
// Uses InterlockedExchange64 when fitting inside one aligned 8-byte block, LOCK CMPXCHG16B when fitting
// inside one aligned 16-byte block, and checked VirtualProtect+memcpy when straddling a 16-byte boundary.
struct AtomicPatch8 {
  std::uintptr_t block_addr = 0;  // aligned 8B or 16B base, or exact site if size==0 fallback
  std::uint8_t width = 0;         // 8, 16, or raw length (<=16)
  bool is_atomic = true;          // false only when straddling a 16-byte boundary (safe at startup)
  std::array<std::uint8_t, 16> orig{};
  std::array<std::uint8_t, 16> patched{};
  bool installed = false;
};

struct IatPatch {
  void** slot = nullptr;
  void* orig = nullptr;
  void* replacement = nullptr;
  bool installed = false;
};

// Prepare an aligned 8-byte patch replacing `len` bytes starting at `site`.
// Rejects writes that cross an 8-byte boundary.
bool prepare_inline8(std::uintptr_t site, std::span<const std::uint8_t> new_bytes, AtomicPatch8& out);

// Prepare an E9 rel32 jump at `site` to `dst` (must fit within one aligned 8-byte block).
bool prepare_jmp5(std::uintptr_t site, const void* dst, AtomicPatch8& out);

// Prepare an E8 rel32 call displacement redirect where `disp_addr` points to the 4-byte displacement
// immediately following opcode 0xE8. Allows crossing an 8-byte boundary when the low unchanged bytes match.
bool prepare_call_redirect(std::uintptr_t disp_addr, const void* dst, AtomicPatch8& out);

// Apply or restore an AtomicPatch8 with checked VirtualProtect, overlap tracking, and I-cache flush.
bool apply_patch8(const char* tag, AtomicPatch8& patch);
bool restore_patch8(const char* tag, AtomicPatch8& patch);

// Apply or restore a verified IAT slot using atomic compare-exchange and checked PAGE_READWRITE.
bool apply_iat_patch(const char* tag, IatPatch& patch);
bool restore_iat_patch(const char* tag, IatPatch& patch);

// W^X near-image code cave allocator (allocated within +-1 GiB of target image).
// Each allocation starts on a fresh 4 KiB page so sealed RX pages never revert to RW.
class NearCodeSlab {
public:
  static void* emit(const char* tag, std::uintptr_t near_addr, std::span<const std::uint8_t> code);
  static std::uint8_t* reserve_rw(const char* tag, std::uintptr_t near_addr, std::size_t size, std::size_t align = 16);
  static bool seal_rx(void* ptr, std::size_t size);
};

// Near-image strictly PAGE_READWRITE data allocator (never executable) for RIP-relative state.
class NearDataSlab {
public:
  static void* alloc_rw(const char* tag, std::uintptr_t near_addr, std::size_t size, std::size_t align = 64);
};

// Transactional helper for multi-site patches: rolls back all applied writes if any step fails.
class PatchTransaction {
public:
  static constexpr std::size_t kMaxOps = 32;

  bool apply(const char* tag, AtomicPatch8& patch);
  bool apply_iat(const char* tag, IatPatch& patch);
  void commit() { committed_ = true; }
  void rollback(const char* tag);

  ~PatchTransaction() {
    if (!committed_) rollback("tx-rollback");
  }

private:
  AtomicPatch8* ops8_[kMaxOps]{};
  std::size_t count8_ = 0;
  IatPatch* iats_[kMaxOps]{};
  std::size_t count_iat_ = 0;
  bool committed_ = false;
};

// Reset overlap tracking table (for offline mapped_image tests only).
void reset_patch_registry_for_tests();

} // namespace ep
