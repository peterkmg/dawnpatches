#include "runtime/dxbc.hpp"
#include <cstring>

namespace ep::dxil {

namespace {

inline std::uint32_t rd32(const std::uint8_t* p) {
  std::uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
}

inline void wr32(std::uint8_t* p, std::uint32_t v) {
  std::memcpy(p, &v, 4);
}

constexpr std::uint32_t kMd5K[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
    0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
    0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
    0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
    0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
    0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u,
};

constexpr std::uint8_t kMd5S[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
};

inline std::uint32_t rol32(std::uint32_t x, std::uint32_t n) {
  return (x << n) | (x >> (32u - n));
}

struct Md5State {
  std::uint32_t a = 0x67452301u;
  std::uint32_t b = 0xefcdab89u;
  std::uint32_t c = 0x98badcfeu;
  std::uint32_t d = 0x10325476u;

  void transform(const std::uint8_t block[64]) {
    std::uint32_t m[16];
    for (int i = 0; i < 16; ++i) {
      m[i] = rd32(block + i * 4);
    }
    std::uint32_t aa = a;
    std::uint32_t bb = b;
    std::uint32_t cc = c;
    std::uint32_t dd = d;
    for (int i = 0; i < 64; ++i) {
      std::uint32_t f = 0;
      int g = 0;
      if (i < 16) {
        f = (bb & cc) | ((~bb) & dd);
        g = i;
      } else if (i < 32) {
        f = (dd & bb) | ((~dd) & cc);
        g = (5 * i + 1) & 15;
      } else if (i < 48) {
        f = bb ^ cc ^ dd;
        g = (3 * i + 5) & 15;
      } else {
        f = cc ^ (bb | (~dd));
        g = (7 * i) & 15;
      }
      std::uint32_t tmp = dd;
      dd = cc;
      cc = bb;
      bb = bb + rol32(aa + f + kMd5K[i] + m[g], kMd5S[i]);
      aa = tmp;
    }
    a += aa;
    b += bb;
    c += cc;
    d += dd;
  }

  std::array<std::uint8_t, 16> finalize_raw() const {
    std::array<std::uint8_t, 16> out{};
    wr32(out.data() + 0, a);
    wr32(out.data() + 4, b);
    wr32(out.data() + 8, c);
    wr32(out.data() + 12, d);
    return out;
  }
};

} // namespace

DxbcChunk* DxbcContainer::find_chunk(std::uint32_t fourcc) {
  for (auto& ch : chunks) {
    if (ch.fourcc == fourcc) return &ch;
  }
  return nullptr;
}

const DxbcChunk* DxbcContainer::find_chunk(std::uint32_t fourcc) const {
  for (const auto& ch : chunks) {
    if (ch.fourcc == fourcc) return &ch;
  }
  return nullptr;
}

std::array<std::uint8_t, 16> compute_md5(std::span<const std::uint8_t> data) {
  Md5State st{};
  std::size_t off = 0;
  while (off + 64 <= data.size()) {
    st.transform(data.data() + off);
    off += 64;
  }
  std::uint8_t tail[128]{};
  std::size_t rem = data.size() - off;
  if (rem > 0) std::memcpy(tail, data.data() + off, rem);
  tail[rem] = 0x80u;
  std::size_t pad_blocks = (rem >= 56) ? 2 : 1;
  std::uint64_t bit_len = static_cast<std::uint64_t>(data.size()) * 8ULL;
  std::memcpy(tail + pad_blocks * 64 - 8, &bit_len, 8);
  st.transform(tail);
  if (pad_blocks == 2) st.transform(tail + 64);
  return st.finalize_raw();
}

std::array<std::uint8_t, 16> compute_dxbc_retail_hash(std::span<const std::uint8_t> container_bytes) {
  if (container_bytes.size() <= 20) return {};
  const std::uint8_t* data = container_bytes.data() + 20;
  std::size_t length = container_bytes.size() - 20;

  Md5State st{};
  std::uint32_t num_bits = static_cast<std::uint32_t>(length * 8u);
  std::uint32_t num_bits2 = (num_bits >> 2) | 1u;

  std::size_t rem = length & 63u;
  std::size_t full = length - rem;
  for (std::size_t off = 0; off < full; off += 64) {
    st.transform(data + off);
  }

  std::uint8_t block[64]{};
  if (rem >= 56) {
    std::memcpy(block, data + full, rem);
    block[rem] = 0x80u;
    st.transform(block);

    std::memset(block, 0, sizeof(block));
    wr32(block + 0, num_bits);
    wr32(block + 60, num_bits2);
    st.transform(block);
  } else {
    wr32(block + 0, num_bits);
    if (rem > 0) std::memcpy(block + 4, data + full, rem);
    block[4 + rem] = 0x80u;
    wr32(block + 60, num_bits2);
    st.transform(block);
  }
  return st.finalize_raw();
}

bool peek_dxbc_psv_info(std::span<const std::uint8_t> dxbc_bytes, PsvQuickInfo& out) {
  out = {};
  if (dxbc_bytes.size() < 32) return false;
  if (rd32(dxbc_bytes.data()) != kFourccDxbc) return false;
  std::size_t total = rd32(dxbc_bytes.data() + 24);
  std::size_t nchunks = rd32(dxbc_bytes.data() + 28);
  if (total < 32 || total > dxbc_bytes.size() || nchunks == 0 || nchunks > 64) return false;
  if (32u + nchunks * 4u > total) return false;

  for (std::size_t i = 0; i < nchunks; ++i) {
    std::size_t off = rd32(dxbc_bytes.data() + 32 + i * 4);
    if (off > total || total - off < 8u) return false;
    std::uint32_t fourcc = rd32(dxbc_bytes.data() + off);
    std::size_t sz = rd32(dxbc_bytes.data() + off + 4);
    if (sz > total - off - 8u) return false;
    if (fourcc != kFourccPsv0) continue;

    const std::uint8_t* p = dxbc_bytes.data() + off + 8;
    if (sz < 56) return false;
    std::size_t rt_sz = rd32(p);
    if (rt_sz < 52 || rt_sz > sz - 4u || sz - 4u - rt_sz < 8u) return false;

    out.shader_stage = p[4 + 24];
    out.num_threads_x = rd32(p + 4 + 36);
    out.num_threads_y = rd32(p + 4 + 40);
    out.num_threads_z = rd32(p + 4 + 44);
    std::size_t ef_off = rd32(p + 4 + 48);

    std::size_t pos = 4u + rt_sz;
    if (pos > sz || sz - pos < 4u) return false;
    std::size_t res_cnt = rd32(p + pos);
    pos += 4u;
    if (res_cnt > 0) {
      if (sz - pos < 4u) return false;
      std::size_t bind_sz = rd32(p + pos);
      pos += 4u;
      if (bind_sz > 256 || res_cnt > (sz - pos) / (bind_sz ? bind_sz : 1u)) return false;
      pos += res_cnt * bind_sz;
    }
    if (sz - pos < 4u) return false;
    std::size_t str_sz = rd32(p + pos);
    pos += 4u;
    if (str_sz > sz - pos || ef_off >= str_sz) return false;

    const char* stbl = reinterpret_cast<const char*>(p + pos);
    std::size_t len = 0;
    while (ef_off + len < str_sz && stbl[ef_off + len] != '\0') ++len;
    if (ef_off + len >= str_sz) return false;
    out.entry_name = std::string_view(stbl + ef_off, len);
    return true;
  }
  return false;
}

bool parse_dxbc(std::span<const std::uint8_t> bytes, DxbcContainer& out) {
  out = {};
  if (bytes.size() < 32) return false;
  if (rd32(bytes.data()) != kFourccDxbc) return false;

  std::memcpy(out.digest.data(), bytes.data() + 4, 16);
  out.version = rd32(bytes.data() + 20);
  std::size_t total = rd32(bytes.data() + 24);
  std::size_t nchunks = rd32(bytes.data() + 28);
  if (total < 32 || total > bytes.size() || nchunks == 0 || nchunks > 64) return false;
  std::size_t hdr_end = 32u + nchunks * 4u;
  if (hdr_end > total) return false;

  bool seen_dxil = false, seen_psv0 = false, seen_hash = false;
  out.chunks.reserve(nchunks);
  for (std::size_t i = 0; i < nchunks; ++i) {
    std::size_t off = rd32(bytes.data() + 32 + i * 4);
    if (off < hdr_end || off > total || total - off < 8u) return false;
    std::uint32_t fourcc = rd32(bytes.data() + off);
    std::size_t sz = rd32(bytes.data() + off + 4);
    if (sz > total - off - 8u) return false;
    if (fourcc == kFourccDxil) {
      if (seen_dxil) return false;
      seen_dxil = true;
    } else if (fourcc == kFourccPsv0) {
      if (seen_psv0) return false;
      seen_psv0 = true;
    } else if (fourcc == kFourccHash) {
      if (seen_hash) return false;
      seen_hash = true;
    }
    DxbcChunk ch{};
    ch.fourcc = fourcc;
    ch.data.assign(bytes.data() + off + 8, bytes.data() + off + 8 + sz);
    out.chunks.push_back(std::move(ch));
  }
  return true;
}

bool extract_dxil_bitcode(const DxbcContainer& c, std::span<const std::uint8_t>& out_bc,
                          DxilProgramHeader& out_hdr) {
  const DxbcChunk* ch = c.find_chunk(kFourccDxil);
  if (!ch || ch->data.size() < 24) return false;
  const std::uint8_t* p = ch->data.data();
  out_hdr.program_version = rd32(p + 0);
  out_hdr.size_in_uint32 = rd32(p + 4);
  out_hdr.dxil_magic = rd32(p + 8);
  out_hdr.dxil_version = rd32(p + 12);
  out_hdr.bitcode_offset = rd32(p + 16);
  out_hdr.bitcode_size = rd32(p + 20);
  if (out_hdr.dxil_magic != kFourccDxil) return false;
  std::size_t bc_start = 8u + static_cast<std::size_t>(out_hdr.bitcode_offset);
  if (bc_start < 24u || bc_start + out_hdr.bitcode_size > ch->data.size()) return false;
  out_bc = std::span<const std::uint8_t>(p + bc_start, out_hdr.bitcode_size);
  return true;
}

bool replace_dxil_bitcode(DxbcContainer& c, std::span<const std::uint8_t> new_bc) {
  DxbcChunk* ch = c.find_chunk(kFourccDxil);
  if (!ch || ch->data.size() < 24 || new_bc.empty()) return false;
  DxilProgramHeader hdr{};
  std::span<const std::uint8_t> old_bc{};
  if (!extract_dxil_bitcode(c, old_bc, hdr)) return false;

  std::size_t padded_bc = (new_bc.size() + 3u) & ~std::size_t{3u};
  std::size_t part_bytes = 24u + padded_bc;
  hdr.bitcode_offset = 16u;
  hdr.bitcode_size = static_cast<std::uint32_t>(new_bc.size());
  hdr.size_in_uint32 = static_cast<std::uint32_t>(part_bytes / 4u);

  std::vector<std::uint8_t> next(part_bytes, 0);
  wr32(next.data() + 0, hdr.program_version);
  wr32(next.data() + 4, hdr.size_in_uint32);
  wr32(next.data() + 8, hdr.dxil_magic);
  wr32(next.data() + 12, hdr.dxil_version);
  wr32(next.data() + 16, hdr.bitcode_offset);
  wr32(next.data() + 20, hdr.bitcode_size);
  std::memcpy(next.data() + 24, new_bc.data(), new_bc.size());
  ch->data = std::move(next);

  if (DxbcChunk* hash_ch = c.find_chunk(kFourccHash); hash_ch && hash_ch->data.size() == 20) {
    wr32(hash_ch->data.data(), 0u); // DxilShaderHashFlags::None (target bitcode only)
    auto md5 = compute_md5(new_bc);
    std::memcpy(hash_ch->data.data() + 4, md5.data(), 16);
  }
  return true;
}

bool update_psv0_num_threads(DxbcContainer& c, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
  DxbcChunk* ch = c.find_chunk(kFourccPsv0);
  if (!ch || ch->data.size() < 52) return false;
  std::size_t rt_sz = rd32(ch->data.data());
  if (rt_sz < 48 || rt_sz > ch->data.size() - 4u) return false;
  wr32(ch->data.data() + 4 + 36, x);
  wr32(ch->data.data() + 4 + 40, y);
  wr32(ch->data.data() + 4 + 44, z);
  return true;
}

bool serialize_dxbc(const DxbcContainer& c, std::vector<std::uint8_t>& out) {
  if (c.chunks.empty()) return false;
  std::size_t n = c.chunks.size();
  std::size_t hdr_size = 32u + n * 4u;
  std::size_t total = hdr_size;
  for (const auto& ch : c.chunks) {
    total += 8u + ch.data.size();
  }
  if (total > 64u * 1024u * 1024u) return false;

  out.assign(total, 0);
  wr32(out.data() + 0, kFourccDxbc);
  wr32(out.data() + 20, c.version);
  wr32(out.data() + 24, static_cast<std::uint32_t>(total));
  wr32(out.data() + 28, static_cast<std::uint32_t>(n));

  std::size_t cursor = hdr_size;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& ch = c.chunks[i];
    wr32(out.data() + 32 + i * 4, static_cast<std::uint32_t>(cursor));
    wr32(out.data() + cursor + 0, ch.fourcc);
    wr32(out.data() + cursor + 4, static_cast<std::uint32_t>(ch.data.size()));
    if (!ch.data.empty()) {
      std::memcpy(out.data() + cursor + 8, ch.data.data(), ch.data.size());
    }
    cursor += 8u + ch.data.size();
  }

  auto digest = compute_dxbc_retail_hash(out);
  std::memcpy(out.data() + 4, digest.data(), 16);
  return true;
}

} // namespace ep::dxil
