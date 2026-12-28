#include "runtime/dxil_bc.hpp"
#include <cstring>
#include <unordered_map>

namespace ep::dxil {

namespace {

constexpr std::uint32_t kBcMagic = 0xdec04342u; // 'B', 'C', 0xC0, 0xDE

enum AbbrevId : std::uint32_t {
  kEndBlock = 0,
  kEnterSubblock = 1,
  kDefineAbbrev = 2,
  kUnabbrevRecord = 3,
  kFirstAppAbbrev = 4,
};

enum class AbbrevEnc : std::uint8_t {
  Fixed = 1,
  Vbr = 2,
  Array = 3,
  Char6 = 4,
  Blob = 5,
  Literal = 8,
};

struct AbbrevOp {
  AbbrevEnc enc = AbbrevEnc::Fixed;
  std::uint64_t val = 0;
};

struct AbbrevDef {
  std::vector<AbbrevOp> ops;
};

constexpr char kChar6Table[64] = {
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
    'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D', 'E', 'F',
    'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
    'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.', '_',
};

class BitReader {
 public:
  explicit BitReader(std::span<const std::uint8_t> buf)
      : data_(buf.data()), size_bytes_(buf.size()), size_bits_(buf.size() * 8u) {}

  bool ok() const { return ok_; }
  bool at_end() const { return bit_pos_ >= size_bits_; }
  std::size_t bit_pos() const { return bit_pos_; }

  std::uint64_t read_fixed(std::uint32_t width) {
    if (width == 0) return 0;
    if (width > 64 || bit_pos_ + width > size_bits_) {
      ok_ = false;
      return 0;
    }
    std::uint64_t res = 0;
    std::uint32_t shift = 0;
    std::uint32_t rem = width;
    while (rem > 0) {
      std::size_t byte_idx = bit_pos_ >> 3;
      std::uint32_t bit_off = static_cast<std::uint32_t>(bit_pos_ & 7u);
      std::uint32_t avail = 8u - bit_off;
      std::uint32_t take = rem < avail ? rem : avail;
      std::uint64_t mask = (1ULL << take) - 1ULL;
      std::uint64_t chunk = (static_cast<std::uint64_t>(data_[byte_idx]) >> bit_off) & mask;
      res |= (chunk << shift);
      bit_pos_ += take;
      shift += take;
      rem -= take;
    }
    return res;
  }

  std::uint64_t read_vbr(std::uint32_t width) {
    if (width < 2 || width > 32) {
      ok_ = false;
      return 0;
    }
    std::uint64_t res = 0;
    std::uint32_t shift = 0;
    std::uint64_t cont_bit = 1ULL << (width - 1u);
    std::uint64_t val_mask = cont_bit - 1ULL;
    for (int iter = 0; iter < 16; ++iter) {
      std::uint64_t piece = read_fixed(width);
      if (!ok_) return 0;
      res |= (piece & val_mask) << shift;
      if ((piece & cont_bit) == 0) return res;
      shift += (width - 1u);
      if (shift >= 64) {
        ok_ = false;
        return 0;
      }
    }
    ok_ = false;
    return 0;
  }

  void align32() {
    std::size_t rem = bit_pos_ & 31u;
    if (rem != 0) {
      std::size_t adv = 32u - rem;
      if (bit_pos_ + adv > size_bits_) {
        ok_ = false;
        return;
      }
      bit_pos_ += adv;
    }
  }

  bool read_blob(std::vector<std::uint8_t>& out) {
    std::uint64_t len = read_vbr(6);
    if (!ok_) return false;
    align32();
    if (!ok_) return false;
    std::size_t byte_off = bit_pos_ >> 3;
    if (len > size_bytes_ || byte_off + len > size_bytes_) {
      ok_ = false;
      return false;
    }
    out.assign(data_ + byte_off, data_ + byte_off + len);
    bit_pos_ += static_cast<std::size_t>(len) * 8u;
    align32();
    return ok_;
  }

 private:
  const std::uint8_t* data_ = nullptr;
  std::size_t size_bytes_ = 0;
  std::size_t size_bits_ = 0;
  std::size_t bit_pos_ = 0;
  bool ok_ = true;
};

class BitWriter {
 public:
  void write_fixed(std::uint64_t val, std::uint32_t width) {
    if (width == 0) return;
    std::uint32_t rem = width;
    while (rem > 0) {
      if (cur_bits_ == 0) {
        buf_.push_back(0);
      }
      std::uint32_t avail = 8u - cur_bits_;
      std::uint32_t put = rem < avail ? rem : avail;
      std::uint8_t mask = static_cast<std::uint8_t>((1u << put) - 1u);
      buf_.back() |= static_cast<std::uint8_t>((val & mask) << cur_bits_);
      val >>= put;
      cur_bits_ += put;
      if (cur_bits_ == 8u) cur_bits_ = 0;
      rem -= put;
    }
  }

  void write_vbr(std::uint64_t val, std::uint32_t width) {
    std::uint64_t cont_bit = 1ULL << (width - 1u);
    std::uint64_t mask = cont_bit - 1ULL;
    for (;;) {
      std::uint64_t piece = val & mask;
      val >>= (width - 1u);
      if (val != 0) {
        write_fixed(piece | cont_bit, width);
      } else {
        write_fixed(piece, width);
        break;
      }
    }
  }

  void align32() {
    std::size_t total_bits = bit_pos();
    std::size_t rem = total_bits & 31u;
    if (rem != 0) {
      write_fixed(0, static_cast<std::uint32_t>(32u - rem));
    }
  }

  std::size_t bit_pos() const {
    if (cur_bits_ == 0) return buf_.size() * 8u;
    return (buf_.size() - 1u) * 8u + cur_bits_;
  }

  std::size_t reserve_dword() {
    align32();
    std::size_t byte_off = buf_.size();
    write_fixed(0, 32);
    return byte_off;
  }

  void patch_dword(std::size_t byte_off, std::uint32_t v) {
    std::memcpy(buf_.data() + byte_off, &v, 4);
  }

  void write_bytes_aligned(const std::vector<std::uint8_t>& blob) {
    write_vbr(blob.size(), 6);
    align32();
    buf_.insert(buf_.end(), blob.begin(), blob.end());
    align32();
  }

  std::vector<std::uint8_t> take() {
    align32();
    return std::move(buf_);
  }

 private:
  std::vector<std::uint8_t> buf_;
  std::uint32_t cur_bits_ = 0;
};

struct DecodeState {
  BitReader br;
  std::unordered_map<std::uint32_t, std::vector<AbbrevDef>> blockinfo;
  std::size_t total_records = 0;
  std::size_t total_ops = 0;
  static constexpr std::size_t kMaxTotalRecords = 512u * 1024u;
  static constexpr std::size_t kMaxTotalOps = 4u * 1024u * 1024u;

  explicit DecodeState(std::span<const std::uint8_t> bytes) : br(bytes) {}

  std::uint64_t decode_scalar(const AbbrevOp& op) {
    switch (op.enc) {
      case AbbrevEnc::Literal: return op.val;
      case AbbrevEnc::Fixed: return br.read_fixed(static_cast<std::uint32_t>(op.val));
      case AbbrevEnc::Vbr: return br.read_vbr(static_cast<std::uint32_t>(op.val));
      case AbbrevEnc::Char6: {
        std::uint64_t idx = br.read_fixed(6);
        return static_cast<std::uint64_t>(static_cast<std::uint8_t>(kChar6Table[idx & 63u]));
      }
      default:
        return 0;
    }
  }

  bool decode_block(BcNode& blk, int depth) {
    if (depth > 32) return false;
    blk.is_block = true;
    blk.id = static_cast<std::uint32_t>(br.read_vbr(8));
    std::uint32_t abbrev_width = static_cast<std::uint32_t>(br.read_vbr(4));
    if (!br.ok() || abbrev_width < 2 || abbrev_width > 32) return false;
    br.align32();
    std::uint32_t dword_len = static_cast<std::uint32_t>(br.read_fixed(32));
    if (!br.ok()) return false;
    std::size_t block_start_bits = br.bit_pos();
    std::size_t declared_end_bits = block_start_bits + static_cast<std::size_t>(dword_len) * 32u;
    if (static_cast<std::size_t>(dword_len) > (1u << 26) || declared_end_bits < block_start_bits) {
      return false;
    }

    std::vector<AbbrevDef> local_abbrevs;
    std::uint32_t cur_bid = 0;
    bool has_cur_bid = false;

    for (;;) {
      if (br.bit_pos() > declared_end_bits) return false;
      std::uint32_t aid = static_cast<std::uint32_t>(br.read_fixed(abbrev_width));
      if (!br.ok()) return false;

      if (aid == kEndBlock) {
        br.align32();
        return br.ok() && br.bit_pos() == declared_end_bits;
      }
      if (aid == kEnterSubblock) {
        BcNode sub{};
        if (!decode_block(sub, depth + 1)) return false;
        if (sub.id != kBlockInfo) {
          blk.children.push_back(std::move(sub));
        }
        continue;
      }
      if (aid == kDefineAbbrev) {
        std::uint32_t num_ops = static_cast<std::uint32_t>(br.read_vbr(5));
        if (!br.ok() || num_ops == 0 || num_ops > 1024) return false;
        AbbrevDef def{};
        def.ops.reserve(num_ops);
        for (std::uint32_t i = 0; i < num_ops; ++i) {
          bool is_lit = br.read_fixed(1) != 0;
          AbbrevOp op{};
          if (is_lit) {
            op.enc = AbbrevEnc::Literal;
            op.val = br.read_vbr(8);
          } else {
            auto enc = static_cast<AbbrevEnc>(br.read_fixed(3));
            op.enc = enc;
            if (enc == AbbrevEnc::Fixed || enc == AbbrevEnc::Vbr) {
              op.val = br.read_vbr(5);
            }
          }
          if (!br.ok()) return false;
          def.ops.push_back(op);
        }
        if (blk.id == kBlockInfo && has_cur_bid) {
          blockinfo[cur_bid].push_back(std::move(def));
        } else {
          local_abbrevs.push_back(std::move(def));
        }
        continue;
      }
      if (aid == kUnabbrevRecord) {
        if (++total_records > kMaxTotalRecords) return false;
        BcNode rn{};
        rn.is_block = false;
        rn.rec.code = static_cast<std::uint32_t>(br.read_vbr(6));
        std::uint32_t nops = static_cast<std::uint32_t>(br.read_vbr(6));
        if (!br.ok() || nops > 1024u * 1024u || total_ops + nops > kMaxTotalOps) return false;
        total_ops += nops;
        rn.rec.ops.resize(nops);
        for (std::uint32_t i = 0; i < nops; ++i) {
          rn.rec.ops[i] = br.read_vbr(6);
        }
        if (!br.ok()) return false;
        if (blk.id == kBlockInfo) {
          if (rn.rec.code == 1 && !rn.rec.ops.empty()) { // SETBID
            cur_bid = static_cast<std::uint32_t>(rn.rec.ops[0]);
            has_cur_bid = true;
          }
        } else {
          blk.children.push_back(std::move(rn));
        }
        continue;
      }

      // Application abbrev
      if (aid < kFirstAppAbbrev) return false;
      std::size_t idx = aid - kFirstAppAbbrev;
      const AbbrevDef* def = nullptr;
      auto it = blockinfo.find(blk.id);
      if (it != blockinfo.end()) {
        if (idx < it->second.size()) {
          def = &it->second[idx];
        } else {
          idx -= it->second.size();
        }
      }
      if (!def) {
        if (idx >= local_abbrevs.size()) return false;
        def = &local_abbrevs[idx];
      }
      if (def->ops.empty()) return false;
      if (++total_records > kMaxTotalRecords) return false;

      BcNode rn{};
      rn.is_block = false;
      rn.rec.code = static_cast<std::uint32_t>(decode_scalar(def->ops[0]));
      for (std::size_t i = 1; i < def->ops.size(); ++i) {
        const auto& op = def->ops[i];
        if (op.enc == AbbrevEnc::Array) {
          if (i + 1 != def->ops.size() - 1) return false;
          const auto& elem_op = def->ops[i + 1];
          std::uint64_t arr_len = br.read_vbr(6);
          if (!br.ok() || arr_len > 1024u * 1024u || total_ops + arr_len > kMaxTotalOps) {
            return false;
          }
          total_ops += static_cast<std::size_t>(arr_len);
          rn.rec.ops.reserve(rn.rec.ops.size() + static_cast<std::size_t>(arr_len));
          for (std::uint64_t k = 0; k < arr_len; ++k) {
            rn.rec.ops.push_back(decode_scalar(elem_op));
          }
          break;
        } else if (op.enc == AbbrevEnc::Blob) {
          if (i != def->ops.size() - 1) return false;
          rn.rec.has_blob = true;
          if (!br.read_blob(rn.rec.blob)) return false;
          break;
        } else {
          if (++total_ops > kMaxTotalOps) return false;
          rn.rec.ops.push_back(decode_scalar(op));
        }
      }
      if (!br.ok()) return false;
      if (blk.id != kBlockInfo) {
        blk.children.push_back(std::move(rn));
      }
    }
  }
};

bool encode_block(BitWriter& bw, const BcNode& blk, std::uint32_t parent_abbrev_width) {
  if (!blk.is_block) return false;
  // Count blob records to size abbrev_width cleanly.
  std::uint32_t blob_count = 0;
  for (const auto& ch : blk.children) {
    if (!ch.is_block && ch.rec.has_blob) ++blob_count;
  }
  std::uint32_t abbrev_width = 2;
  std::uint32_t max_aid = 3u + blob_count;
  while ((1u << abbrev_width) <= max_aid) ++abbrev_width;

  bw.write_fixed(kEnterSubblock, parent_abbrev_width);
  bw.write_vbr(blk.id, 8);
  bw.write_vbr(abbrev_width, 4);
  std::size_t len_off = bw.reserve_dword();
  std::size_t body_start_bits = bw.bit_pos();

  std::uint32_t next_aid = kFirstAppAbbrev;
  for (const auto& ch : blk.children) {
    if (ch.is_block) {
      if (!encode_block(bw, ch, abbrev_width)) return false;
    } else if (!ch.rec.has_blob) {
      bw.write_fixed(kUnabbrevRecord, abbrev_width);
      bw.write_vbr(ch.rec.code, 6);
      bw.write_vbr(ch.rec.ops.size(), 6);
      for (std::uint64_t op : ch.rec.ops) {
        bw.write_vbr(op, 6);
      }
    } else {
      // Define a one-off abbrev: [Literal(code), VBR(6) * ops.size(), Blob]
      std::uint32_t num_ops = static_cast<std::uint32_t>(2u + ch.rec.ops.size());
      bw.write_fixed(kDefineAbbrev, abbrev_width);
      bw.write_vbr(num_ops, 5);
      // op 0: Literal(code)
      bw.write_fixed(1, 1);
      bw.write_vbr(ch.rec.code, 8);
      // ops: VBR(6)
      for (std::size_t i = 0; i < ch.rec.ops.size(); ++i) {
        bw.write_fixed(0, 1);
        bw.write_fixed(static_cast<std::uint32_t>(AbbrevEnc::Vbr), 3);
        bw.write_vbr(6, 5);
      }
      // last: Blob
      bw.write_fixed(0, 1);
      bw.write_fixed(static_cast<std::uint32_t>(AbbrevEnc::Blob), 3);

      // Emit the abbreviated record
      bw.write_fixed(next_aid++, abbrev_width);
      for (std::uint64_t op : ch.rec.ops) {
        bw.write_vbr(op, 6);
      }
      bw.write_bytes_aligned(ch.rec.blob);
    }
  }

  bw.write_fixed(kEndBlock, abbrev_width);
  bw.align32();
  std::size_t body_end_bits = bw.bit_pos();
  std::uint32_t dwords = static_cast<std::uint32_t>((body_end_bits - body_start_bits) / 32u);
  bw.patch_dword(len_off, dwords);
  return true;
}

} // namespace

std::string BcRecord::as_string(std::size_t start_op) const {
  if (has_blob && start_op == 0 && ops.empty()) {
    return std::string(reinterpret_cast<const char*>(blob.data()), blob.size());
  }
  if (start_op >= ops.size()) return {};
  std::string s;
  s.reserve(ops.size() - start_op);
  for (std::size_t i = start_op; i < ops.size(); ++i) {
    s.push_back(static_cast<char>(ops[i] & 0xffu));
  }
  return s;
}

BcNode BcNode::make_block(std::uint32_t block_id) {
  BcNode n{};
  n.is_block = true;
  n.id = block_id;
  return n;
}

BcNode BcNode::make_record(std::uint32_t code, std::vector<std::uint64_t> ops) {
  BcNode n{};
  n.is_block = false;
  n.rec.code = code;
  n.rec.ops = std::move(ops);
  return n;
}

BcNode* BcNode::find_block(std::uint32_t block_id) {
  for (auto& ch : children) {
    if (ch.is_block && ch.id == block_id) return &ch;
  }
  return nullptr;
}

const BcNode* BcNode::find_block(std::uint32_t block_id) const {
  for (const auto& ch : children) {
    if (ch.is_block && ch.id == block_id) return &ch;
  }
  return nullptr;
}

bool decode_bitcode(std::span<const std::uint8_t> bytes, std::vector<BcNode>& out_blocks) {
  out_blocks.clear();
  if (bytes.size() < 8) return false;
  std::uint32_t magic = 0;
  std::memcpy(&magic, bytes.data(), 4);
  if (magic != kBcMagic) return false;

  DecodeState st(bytes);
  st.br.read_fixed(32); // consume magic

  while (!st.br.at_end()) {
    // Allow trailing zero padding bytes inside the 4-byte aligned DXIL part
    if (st.br.bit_pos() + 2 > bytes.size() * 8u) break;
    std::uint32_t aid = static_cast<std::uint32_t>(st.br.read_fixed(2));
    if (!st.br.ok()) return false;
    if (aid == 0) {
      // Zero padding at EOF
      break;
    }
    if (aid != kEnterSubblock) return false;
    BcNode top{};
    if (!st.decode_block(top, 0)) return false;
    if (top.id != kBlockInfo) {
      out_blocks.push_back(std::move(top));
    }
  }
  return !out_blocks.empty();
}

bool encode_bitcode(const std::vector<BcNode>& blocks, std::vector<std::uint8_t>& out) {
  if (blocks.empty()) return false;
  BitWriter bw;
  bw.write_fixed(kBcMagic, 32);
  for (const auto& blk : blocks) {
    if (!encode_block(bw, blk, 2)) return false;
  }
  out = bw.take();
  return true;
}

} // namespace ep::dxil
