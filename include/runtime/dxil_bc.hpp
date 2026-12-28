#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ep::dxil {

// Standard LLVM 3.7 Bitcode Block IDs (DXIL).
enum BcBlockId : std::uint32_t {
  kBlockInfo = 0,
  kModule = 8,
  kParamAttr = 9,
  kParamAttrGroup = 10,
  kConstants = 11,
  kFunction = 12,
  kValueSymtab = 14,
  kMetadata = 15,
  kMetadataAttachment = 16,
  kTypeNew = 17,
  kUselist = 18,
};

struct BcRecord {
  std::uint32_t code = 0;
  std::vector<std::uint64_t> ops;
  std::vector<std::uint8_t> blob;
  bool has_blob = false;

  std::string as_string(std::size_t start_op = 0) const;
};

struct BcNode {
  bool is_block = false;
  std::uint32_t id = 0; // block ID when is_block == true
  std::vector<BcNode> children;
  BcRecord rec;

  static BcNode make_block(std::uint32_t block_id);
  static BcNode make_record(std::uint32_t code, std::vector<std::uint64_t> ops);

  BcNode* find_block(std::uint32_t block_id);
  const BcNode* find_block(std::uint32_t block_id) const;
};

// Decodes an LLVM 3.7 bitcode stream into a lossless Block/Record tree (all abbrevs expanded).
// BLOCKINFO_BLOCKs are consumed during decoding and omitted from out_blocks.
bool decode_bitcode(std::span<const std::uint8_t> bytes, std::vector<BcNode>& out_blocks);

// Encodes a Block/Record tree back into a valid 4-byte-aligned LLVM 3.7 bitcode stream.
bool encode_bitcode(const std::vector<BcNode>& blocks, std::vector<std::uint8_t>& out);

// LLVM bitcode signed VBR encoding helpers (zigzag: positive -> 2*v, negative -> (-2*v)|1).
inline std::int64_t decode_svbr(std::uint64_t v) {
  if (v & 1ULL) {
    std::uint64_t mag = v >> 1;
    if (mag == 0) return static_cast<std::int64_t>(1ULL << 63); // INT64_MIN
    return -static_cast<std::int64_t>(mag);
  }
  return static_cast<std::int64_t>(v >> 1);
}

inline std::uint64_t encode_svbr(std::int64_t v) {
  if (v >= 0) return static_cast<std::uint64_t>(v) << 1;
  if (v == static_cast<std::int64_t>(1ULL << 63)) return 1ULL;
  return (static_cast<std::uint64_t>(-v) << 1) | 1ULL;
}

} // namespace ep::dxil
