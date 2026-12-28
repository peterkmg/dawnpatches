// SkinLodBones: update NPC skinning matrices only for bones required by the active LOD.
// Redirects loops C (OutCSTransforms) and D (RefBasesInv * ReferenceToLocal) in
// UpdateRefToLocalMatricesInner to iterate only over the deduplicated LOD required + extra bones.

#include "engine/core.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "SkinLodBones";

constexpr std::string_view kPatC = "83 7F 08 00 45 8B FE 0F 8E ?? ?? ?? ?? 49 8B F6 49 8B DE";
constexpr std::string_view kPatD = "0F 8C ?? ?? ?? ?? 83 7F 08 00 7E 63 49 8B DE";
constexpr std::string_view kMulHead = "48 8B C4 48 83 EC 58 0F 10 12 0F 10 62 10";

using MulFn = void (*)(ue::FMatrix44f*, const ue::FMatrix44f*, const ue::FMatrix44f*);

int g_ready = 0;
MulFn g_mul = nullptr;
AtomicPatch8 g_patch_c{}, g_patch_d{};

void process_bone(ue::FMatrix44f* m, const ue::FMatrix44f* iv, ue::FTransform3d* o, unsigned i) {
  if (o) {
    ue::FTransform3d& x = o[i];
    x.rotation = {0.0, 0.0, 0.0, 1.0};
    x.translation = {m[i].m[3][0], m[i].m[3][1], m[i].m[3][2]};
    x.pad0 = 0.0;
    x.scale3d = {1.0, 1.0, 1.0};
    x.pad1 = 0.0;
  }
  ue::FMatrix44f t{};
  g_mul(&t, &iv[i], &m[i]);
  m[i] = t;
}

void update_required_bones(ue::TArray<ue::FMatrix44f>* r2l, const ue::TArray<ue::FMatrix44f>* inv,
                           ue::TArray<std::uint16_t>** lists, ue::TArray<ue::FTransform3d>* out) {
  ue::FMatrix44f* m = r2l->data;
  const ue::FMatrix44f* iv = inv->data;
  ue::FTransform3d* o = out ? out->data : nullptr;
  std::int32_t n = r2l->num < inv->num ? r2l->num : inv->num;
  if (n > 4096) {
    for (std::int32_t i = 0; i < n; ++i) process_bone(m, iv, o, static_cast<unsigned>(i));
    return;
  }
  std::uint64_t seen[64]{};
  for (auto** l = lists; *l; ++l) {
    const std::uint16_t* b = (*l)->data;
    for (std::int32_t j = 0; j < (*l)->num; ++j) {
      unsigned i = b[j];
      if (i >= static_cast<unsigned>(n) || ((seen[i >> 6] >> (i & 63)) & 1u)) continue;
      seen[i >> 6] |= 1ULL << (i & 63);
      process_bone(m, iv, o, i);
    }
  }
}

std::uint8_t* emit_stub(std::uint8_t* p, const std::uint8_t r9[3], std::uintptr_t done) {
  constexpr std::uint8_t kHead[] = {
      0x48, 0x89, 0xf9,                         // mov rcx, rdi
      0x48, 0x8b, 0x95, 0x40, 0x01, 0x00, 0x00, // mov rdx, [rbp+0x140]
      0x4c, 0x8d, 0x45, 0x30,                   // lea r8, [rbp+0x30]
  };
  std::memcpy(p, kHead, sizeof(kHead));
  p += sizeof(kHead);
  std::memcpy(p, r9, 3);
  p += 3;
  p[0] = 0x48;
  p[1] = 0xb8;
  auto f = reinterpret_cast<std::uintptr_t>(&update_required_bones);
  std::memcpy(p + 2, &f, 8);
  p += 10;
  p[0] = 0xff;
  p[1] = 0xd0;
  p += 2;
  auto next = reinterpret_cast<std::uintptr_t>(p + 5);
  auto rel = static_cast<std::int32_t>(static_cast<std::int64_t>(done) - static_cast<std::int64_t>(next));
  p[0] = 0xe9;
  std::memcpy(p + 1, &rel, 4);
  return p + 5;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t c = find_unique(kTag, kPatC);
  std::uintptr_t d = find_unique(kTag, kPatD);
  if (!c || !d) return false;

  std::uintptr_t site_c = c + 13;
  std::uintptr_t site_d = d + 6;
  std::uintptr_t done = rel32_target(c + 9);
  if (site_d + 6 + 0x63 != done) {
    log_msg(kTag, "loop C and D exits differ");
    return false;
  }
  if (*reinterpret_cast<const std::uint8_t*>(site_d + 0x2d) != 0xe8) {
    log_msg(kTag, "missing multiply call in loop D");
    return false;
  }
  std::uintptr_t m = rel32_target(site_d + 0x2e);
  if (!match_bytes(m, kMulHead)) {
    log_msg(kTag, "multiply prologue mismatch at %p", reinterpret_cast<void*>(m));
    return false;
  }

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, site_c, 128);
  if (!cave) return false;
  constexpr std::uint8_t kR9Out[3] = {0x4d, 0x89, 0xe1};  // mov r9, r12
  constexpr std::uint8_t kR9Null[3] = {0x45, 0x31, 0xc9}; // xor r9d, r9d
  std::uint8_t* stub_d = emit_stub(cave, kR9Out, done);
  std::uint8_t* end = emit_stub(stub_d, kR9Null, done);
  if (!fits_rel32(reinterpret_cast<std::uintptr_t>(stub_d), done) ||
      !fits_rel32(reinterpret_cast<std::uintptr_t>(end), done) ||
      !NearCodeSlab::seal_rx(cave, static_cast<std::size_t>(end - cave))) {
    return false;
  }

  if (!prepare_jmp5(site_c, cave, g_patch_c) || !prepare_jmp5(site_d, stub_d, g_patch_d)) {
    log_msg(kTag, "jmp5 preparation failed");
    return false;
  }

  g_mul = reinterpret_cast<MulFn>(m);
  g_ready = 1;
  log_msg(kTag, "ready c=%p d=%p", reinterpret_cast<void*>(site_c), reinterpret_cast<void*>(site_d));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_d) || !tx.apply(kTag, g_patch_c)) return 0;
    tx.commit();
    return 1;
  }
  restore_patch8(kTag, g_patch_c);
  restore_patch8(kTag, g_patch_d);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "SkinLodBones",
        .subsystem = "Animation",
        .summary = "Update NPC skinning matrices only for LOD-required bones instead of full skeleton",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    nullptr,
};

} // namespace

void register_skin_lodbones() { register_patch(&g_patch); }

} // namespace ep::patches
