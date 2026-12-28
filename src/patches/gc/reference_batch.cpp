#include "engine/d3d12_gc_gdf.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {
// Wildcarded rel32 displacements for GOG 1.2.1 + Steam 1.2.1 compatibility.
constexpr std::string_view kPatBatch =
    "4C 8B DC 49 89 5B 10 49 89 6B 18 56 57 41 56 48 83 EC 50 48 8B 05 ?? ?? ?? ?? "
    "48 33 C4 48 89 44 24 40 0F 10 41 08 33 C0 4C 8D 91 C8 03 00 00 45 33 C0 49 89 43 C8 "
    "49 89 43 D0 48 8B F9 F3 0F 7F 44 24 20 45 33 C9 4D 8B DA 49 8B 03 33 D2 4D 8D 5B 08 "
    "48 8B 08 49 8B C1 48 2B 4C 24 20 48 3B 4C 24 28 41 8B C8 0F 93 C2 48 C1 E8 06 83 E1 3F "
    "41 FF C0 48 D3 E2 49 FF C1 48 09 54 C4 30 41 83 F8 20 72 C6 45 33 C9 45 33 DB 49 8B 02 "
    "33 D2 4D 8B C3 4D 8D 52 08 49 C1 E8 06 41 8B C9 48 39 10 0F 95 C2 83 E1 3F 48 D3 E2 "
    "41 FF C1 4A 09 54 C4 38 49 FF C3 41 83 F9 20 72 D0 48 8B 5C 24 38 48 B9";

constexpr std::string_view kPatMiddle =
    "55 55 55 55 55 55 55 55 48 23 5C 24 30 48 BA 33 33 33 33 33 33 33 33 48 8B C3 33 ED "
    "48 D1 E8 41 BE 00 04 00 00 48 23 C1 48 8B CB 48 2B C8 48 8B C1 48 23 CA 48 C1 E8 02 "
    "48 23 C2 48 03 C1 48 8B F0 48 C1 EE 04 48 03 F0 48 B8 0F 0F 0F 0F 0F 0F 0F 0F 48 23 F0 "
    "48 B8 01 01 01 01 01 01 01 01 48 0F AF F0 48 C1 EE 38 44 2B B7 00 05 00 00 "
    "44 8B 8F 00 05 00 00 48 89 5C 24 30 41 3B F6 73 7C 45 8D 14 31 EB 42 8B C5 48 C1 E8 06 "
    "41 8B D1 48 03 D2 4C 8B 44 C4 30 48 8B 84 EF C8 03 00 00 48 8B 08 48 89 8C D7 08 05 00 00 "
    "48 89 84 D7 10 05 00 00 8B C5 83 E0 3F 0F B6 C8 33 C0 49 0F A3 C8 0F";

constexpr std::string_view kPatTail =
    "92 C0 44 03 C8 FF C5 45 3B CA 72 B9 01 B7 00 05 00 00 83 A7 C0 03 00 00 00 "
    "48 8B 4C 24 40 48 33 CC E8 ?? ?? ?? ?? 4C 8D 5C 24 50 49 8B 5B 28 49 8B 6B 30 49 8B E3 "
    "41 5E 5F 5E C3 47 8D 14 31 45 3B CA 72 1D 44 01 B7 00 05 00 00 48 8B CF E8 ?? ?? ?? ?? "
    "41 2B F6 41 BE 00 04 00 00 E9 4D FF FF FF 8B C5 48 C1 E8 06 41 8B D1 48 03 D2 "
    "4C 8B 44 C4 30 48 8B 84 EF C8 03 00 00 48 8B 08 48 89 8C D7 08 05 00 00 "
    "48 89 84 D7 10 05 00 00 8B C5 83 E0 3F 0F B6 C8 33 C0 49 0F A3 C8 0F 92 C0 44 03 C8 FF C5 EB 9A";

constexpr std::string_view kPatProcess =
    "48 89 5C 24 10 48 89 74 24 18 55 57 41 56 48 8D AC 24 B0 AC FF FF B8 50 54 00 00 "
    "E8 ?? ?? ?? ?? 48 2B E0 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 85 40 53 00 00 4C 8D 81 08 05 00 00 BB";

AtomicPatch8 g_patch{};
bool g_prepared = false;
void (*g_process)(ue::FGCReferenceBatchContextRaw*) = nullptr;
std::atomic<bool> g_bad_layout{false};

extern "C" __attribute__((noinline)) int ep_gc_reference_batch(ue::FGCReferenceBatchContextRaw* ctx) {
  std::uint32_t n = ctx->validated_count;
  if (g_bad_layout.load(std::memory_order_relaxed) || n > 1024u) {
    if (!g_bad_layout.exchange(true, std::memory_order_relaxed)) {
      log_msg("GCReferenceBatch", "unexpected batch count %u; falling back to native path", n);
    }
    return 1;
  }

  std::uintptr_t base = ctx->permanent_pool_base;
  std::uintptr_t size = ctx->permanent_pool_size;
  std::uintptr_t objs[32];
  std::uint32_t mask = 0;

  for (unsigned i = 0; i < 32u; ++i) {
    std::uintptr_t obj = *ctx->unvalidated_slots[i];
    objs[i] = obj;
    mask |= static_cast<std::uint32_t>((obj != 0) & ((obj - base) >= size)) << i;
  }

  if (n == 1024u) {
    g_process(ctx);
    n = ctx->validated_count;
  }

  std::uintptr_t* out = ctx->validated_pairs;
  if (n <= 1024u - 32u) {
    while (mask) {
      unsigned i = static_cast<unsigned>(std::countr_zero(mask));
      mask &= mask - 1u;
      out[static_cast<std::size_t>(n) * 2] = objs[i];
      out[static_cast<std::size_t>(n) * 2 + 1] = reinterpret_cast<std::uintptr_t>(ctx->unvalidated_slots[i]);
      ++n;
    }
    ctx->validated_count = n;
    if (n == 1024u) {
      g_process(ctx);
    }
  } else {
    while (mask) {
      unsigned i = static_cast<unsigned>(std::countr_zero(mask));
      mask &= mask - 1u;
      out[static_cast<std::size_t>(n) * 2] = objs[i];
      out[static_cast<std::size_t>(n) * 2 + 1] = reinterpret_cast<std::uintptr_t>(ctx->unvalidated_slots[i]);
      if (++n == 1024u) {
        ctx->validated_count = 1024u;
        g_process(ctx);
        n = ctx->validated_count;
      }
    }
    ctx->validated_count = n;
  }
  ctx->unvalidated_count = 0;
  return 0;
}

bool prepare() {
  if (g_prepared) return g_patch.block_addr != 0;
  g_prepared = true;

  std::uintptr_t batches[8]{};
  std::size_t nb = find_all(kPatBatch, batches, 8);
  std::uintptr_t consumers[8]{};
  std::size_t nc = find_all(kPatProcess, consumers, 8);
  if (nb == 0 || nc == 0 || nb > 8 || nc > 8) {
    log_msg("GCReferenceBatch", "DrainUnvalidatedFull (%zu) or ProcessBatch (%zu) unexpected count", nb, nc);
    return false;
  }

  // Pick the first specialization whose body matches and whose consumer call matches one of ProcessBatch*
  std::uintptr_t p = 0;
  std::uintptr_t q = 0;
  for (std::size_t i = 0; i < nb && !p; ++i) {
    std::uintptr_t cand = batches[i];
    if (!match_bytes(cand + 192, kPatMiddle) || !match_bytes(cand + 384, kPatTail)) continue;
    std::uintptr_t target = rel32_target(cand + 0x1cf);
    for (std::size_t j = 0; j < nc; ++j) {
      if (consumers[j] == target) {
        p = cand;
        q = target;
        break;
      }
    }
  }
  if (!p || !q) {
    log_msg("GCReferenceBatch", "no verified DrainUnvalidatedFull -> ProcessBatch pair found");
    return false;
  }

  std::uintptr_t site = p + 19; // single 7-byte `mov rax, [rip+cookie]`

  std::uintptr_t cookie = rel32_target(site + 3);
  std::uintptr_t epilogue = p + 0x1a6;
  std::uintptr_t resume = site + 7;

  std::uint8_t* cv = NearCodeSlab::reserve_rw("GCReferenceBatch", site, 0x40);
  if (!cv) return false;

  std::uintptr_t epi_next = reinterpret_cast<std::uintptr_t>(cv) + 0x1a;
  std::uintptr_t cook_next = reinterpret_cast<std::uintptr_t>(cv) + 0x2b;
  std::uintptr_t res_next = reinterpret_cast<std::uintptr_t>(cv) + 0x30;
  if (!fits_rel32(epi_next, epilogue) || !fits_rel32(cook_next, cookie) || !fits_rel32(res_next, resume)) {
    return false;
  }

  std::uint8_t code[0x30] = {
      0x48, 0x89, 0x4C, 0x24, 0x20,             // mov [rsp+0x20], rcx
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,       // mov rax, ep_gc_reference_batch
      0xFF, 0xD0,                               // call rax
      0x85, 0xC0,                               // test eax, eax
      0x75, 0x05,                               // jnz fallback
      0xE9, 0, 0, 0, 0,                         // jmp epilogue
      0x48, 0x8B, 0x4C, 0x24, 0x20,             // mov rcx, [rsp+0x20]
      0x4C, 0x8D, 0x5C, 0x24, 0x68,             // lea r11, [rsp+0x68] (restore frame pointer clobbered by call)
      0x48, 0x8B, 0x05, 0, 0, 0, 0,             // mov rax, [rip+cookie]
      0xE9, 0, 0, 0, 0,                         // jmp resume
  };
  void* fn = reinterpret_cast<void*>(&ep_gc_reference_batch);
  std::int32_t d_epi = static_cast<std::int32_t>(static_cast<std::int64_t>(epilogue) - static_cast<std::int64_t>(epi_next));
  std::int32_t d_cook = static_cast<std::int32_t>(static_cast<std::int64_t>(cookie) - static_cast<std::int64_t>(cook_next));
  std::int32_t d_res = static_cast<std::int32_t>(static_cast<std::int64_t>(resume) - static_cast<std::int64_t>(res_next));
  std::memcpy(code + 7, &fn, 8);
  std::memcpy(code + 0x16, &d_epi, 4);
  std::memcpy(code + 0x27, &d_cook, 4);
  std::memcpy(code + 0x2c, &d_res, 4);
  std::memcpy(cv, code, sizeof(code));
  if (!NearCodeSlab::seal_rx(cv, sizeof(code))) return false;

  g_process = reinterpret_cast<void (*)(ue::FGCReferenceBatchContextRaw*)>(q);
  if (!prepare_jmp5(site, cv, g_patch)) {
    log_msg("GCReferenceBatch", "patch site crosses qword");
    return false;
  }
  return true;
}

int set_gc_reference_batch(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8("GCReferenceBatch", g_patch) ? 1 : 0;
  return restore_patch8("GCReferenceBatch", g_patch) ? 0 : 1;
}

Patch g_gc_batch_patch{
    PatchMeta{
        .key = "GCReferenceBatch",
        .subsystem = "gc",
        .summary = "Single-pass register bitmask validation and set-bit pack for GC reference batches",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_gc_reference_batch,
    nullptr,
    nullptr,
};

} // namespace

// Exposed for offline differential tests
int run_gc_reference_batch_for_test(ue::FGCReferenceBatchContextRaw* ctx,
                                    void (*process_cb)(ue::FGCReferenceBatchContextRaw*)) {
  auto saved = g_process;
  g_process = process_cb;
  int r = ep_gc_reference_batch(ctx);
  g_process = saved;
  return r;
}

void register_gc_reference_batch() { register_patch(&g_gc_batch_patch); }

} // namespace ep::patches
