#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ep::dxil {

constexpr std::uint32_t make_fourcc(char a, char b, char c, char d) {
  return static_cast<std::uint32_t>(static_cast<std::uint8_t>(a)) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b)) << 8) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c)) << 16) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(d)) << 24);
}

constexpr std::uint32_t kFourccDxbc = make_fourcc('D', 'X', 'B', 'C');
constexpr std::uint32_t kFourccDxil = make_fourcc('D', 'X', 'I', 'L');
constexpr std::uint32_t kFourccPsv0 = make_fourcc('P', 'S', 'V', '0');
constexpr std::uint32_t kFourccHash = make_fourcc('H', 'A', 'S', 'H');
constexpr std::uint32_t kFourccSfi0 = make_fourcc('S', 'F', 'I', '0');

struct DxilProgramHeader {
  std::uint32_t program_version = 0; // (shader_kind << 16) | (major << 4) | minor
  std::uint32_t size_in_uint32 = 0;  // total DXIL part size in 32-bit words
  std::uint32_t dxil_magic = 0;      // 'DXIL'
  std::uint32_t dxil_version = 0;
  std::uint32_t bitcode_offset = 0;  // offset from dxil_magic (+8 in part)
  std::uint32_t bitcode_size = 0;
};

struct DxbcChunk {
  std::uint32_t fourcc = 0;
  std::vector<std::uint8_t> data;
};

struct DxbcContainer {
  std::uint32_t version = 1;
  std::array<std::uint8_t, 16> digest{};
  std::vector<DxbcChunk> chunks;

  DxbcChunk* find_chunk(std::uint32_t fourcc);
  const DxbcChunk* find_chunk(std::uint32_t fourcc) const;
};

// Standard RFC-1321 MD5 (used for DFCC_ShaderHash / HASH chunk).
std::array<std::uint8_t, 16> compute_md5(std::span<const std::uint8_t> data);

// Retail D3D12 DXBC/DXIL container validator hash (modified MD5 over bytes [20..size)).
std::array<std::uint8_t, 16> compute_dxbc_retail_hash(std::span<const std::uint8_t> container_bytes);

// Fast zero-allocation peek of PSV0 compute shader metadata directly from raw DXBC bytes.
// Returns true if valid compute DXBC with PSVRuntimeInfo3; fills entry_name and num_threads.
struct PsvQuickInfo {
  std::string_view entry_name;
  std::uint32_t num_threads_x = 0;
  std::uint32_t num_threads_y = 0;
  std::uint32_t num_threads_z = 0;
  std::uint8_t shader_stage = 0; // 5 = Compute
};
bool peek_dxbc_psv_info(std::span<const std::uint8_t> dxbc_bytes, PsvQuickInfo& out);

// Full DXBC container parse / serialize.
bool parse_dxbc(std::span<const std::uint8_t> bytes, DxbcContainer& out);

// Extracts raw LLVM-3.7 bitcode slice and program header from DXIL chunk.
bool extract_dxil_bitcode(const DxbcContainer& c, std::span<const std::uint8_t>& out_bc,
                          DxilProgramHeader& out_hdr);

// Replaces the LLVM-3.7 bitcode inside the DXIL chunk and updates the HASH chunk (if present).
bool replace_dxil_bitcode(DxbcContainer& c, std::span<const std::uint8_t> new_bc);

// Updates PSVRuntimeInfo2::NumThreadsX/Y/Z inside PSV0 chunk (if present and >= 48B RuntimeInfo).
bool update_psv0_num_threads(DxbcContainer& c, std::uint32_t x, std::uint32_t y, std::uint32_t z);

// Serializes container and signs header digest [4..20) with compute_dxbc_retail_hash.
bool serialize_dxbc(const DxbcContainer& c, std::vector<std::uint8_t>& out);

} // namespace ep::dxil
