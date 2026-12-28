#include "engine/cloth_chaos_lumen.hpp"
#include "engine/d3d12_gc_gdf.hpp"
#include "engine/nanite_pixel_shade_allowlist.hpp"
#include "runtime/config.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/platform.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ep {
void register_builtin_patches();
namespace patches {
int run_gc_reference_batch_for_test(ue::FGCReferenceBatchContextRaw* ctx,
                                    void (*process_cb)(ue::FGCReferenceBatchContextRaw*));
}
} // namespace ep

namespace {
int g_fails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fails;
  }
}

inline std::uint64_t rdtsc_now() {
  std::uint32_t lo = 0, hi = 0;
  __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return (static_cast<std::uint64_t>(hi) << 32) | lo;
}

void test_pattern_parser() {
  constexpr auto p1 = ep::parse_pattern("48 8B ?? 10 ? E8");
  static_assert(p1.valid && p1.length == 6);
  static_assert(p1.bytes[0] == 0x48 && p1.mask[0] == 1);
  static_assert(p1.mask[2] == 0 && p1.mask[4] == 0);
  static_assert(p1.bytes[5] == 0xe8 && p1.mask[5] == 1);

  constexpr auto bad = ep::parse_pattern("48 GG");
  static_assert(!bad.valid);

  alignas(16) std::uint8_t buf[32]{
      0x90, 0x48, 0x8b, 0xaa, 0x10, 0xbb, 0xe8, 0x01, 0x02, 0x03, 0x04, 0xc3};
  auto hit = ep::find_unique_in(reinterpret_cast<std::uintptr_t>(buf), sizeof(buf), "48 8B ?? 10 ? E8");
  check(hit == reinterpret_cast<std::uintptr_t>(buf + 1), "find_unique_in exact match");
  check(ep::match_bytes(hit, "48 8B ?? 10 ?? E8"), "match_bytes wildcard");
}

void test_patch_transactions() {
  auto* mem = static_cast<std::uint8_t*>(
      VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
  check(mem != nullptr, "VirtualAlloc test page");
  if (!mem) return;
  std::memset(mem, 0x90, 64);

  ep::AtomicPatch8 p1{}, p2{}, overlap{}, p16{}, cross16{};
  std::uint8_t b1[2]{0xeb, 0x05};
  std::uint8_t b2[2]{0x31, 0xc0};
  std::uint8_t b5[5]{0xe9, 0x11, 0x22, 0x33, 0x44};
  check(ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 0), b1, p1), "prepare_inline8 p1");
  check(p1.width == 8, "p1 uses 8-byte atomic width");
  check(ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 8), b2, p2), "prepare_inline8 p2");
  check(ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 2), b2, overlap), "prepare_inline8 overlap");

  // Crossing an 8-byte boundary inside one 16-byte block uses LOCK CMPXCHG16B
  check(ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 22), b5, p16), "prepare_inline8 8B-cross -> 16B");
  check(p16.width == 16 && p16.block_addr == reinterpret_cast<std::uintptr_t>(mem + 16), "p16 aligned to 16B");

  // Crossing a 16-byte boundary MUST be rejected (zero non-atomic memcpy fallback)
  check(!ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 44), b5, cross16), "reject 16B-crossing write");

  // Commit transaction succeeds and restores cleanly
  {
    ep::PatchTransaction tx;
    check(tx.apply("test", p1), "tx apply p1");
    check(tx.apply("test", p2), "tx apply p2");
    check(tx.apply("test", p16), "tx apply p16");
    check(!tx.apply("test", overlap), "tx rejects overlapping block");
    tx.commit();
  }
  check(mem[0] == 0xeb && mem[1] == 0x05 && mem[8] == 0x31 && mem[9] == 0xc0 && mem[22] == 0xe9 && mem[26] == 0x44,
        "tx committed 8B and 16B bytes");

  // Already-installed patch inside a failing transaction must NOT be rolled back
  {
    ep::PatchTransaction tx;
    check(tx.apply("test", p1), "tx idempotent on pre-installed p1");
    check(!tx.apply("test", overlap), "tx fails on overlap");
  }
  check(p1.installed && mem[0] == 0xeb, "pre-installed p1 preserved on tx rollback");

  check(ep::restore_patch8("test", p16), "restore p16");
  check(ep::restore_patch8("test", p2), "restore p2");
  check(ep::restore_patch8("test", p1), "restore p1");
  check(mem[0] == 0x90 && mem[8] == 0x90 && mem[22] == 0x90, "restored original bytes");

  // Single-shot CAS rejects foreign modification instead of overwriting
  mem[0] = 0xcc;
  check(!ep::apply_patch8("test", p1), "single-shot CAS rejects foreign bytes");
  check(mem[0] == 0xcc && !p1.installed, "foreign bytes preserved");
  mem[0] = 0x90;

  // Uncommitted transaction rolls back automatically
  {
    ep::PatchTransaction tx;
    check(tx.apply("test", p1), "tx2 apply p1");
    check(mem[0] == 0xeb, "tx2 wrote p1");
  }
  check(mem[0] == 0x90 && !p1.installed, "tx2 auto-rolled back p1");

  // W^X near slab test
  std::uint8_t stub[4]{0xb8, 0x2a, 0x00, 0x00};
  void* cave = ep::NearCodeSlab::emit("test", reinterpret_cast<std::uintptr_t>(mem), stub);
  check(cave != nullptr, "NearCodeSlab emit");
  if (cave) {
    MEMORY_BASIC_INFORMATION mbi{};
    VirtualQuery(cave, &mbi, sizeof(mbi));
    check(mbi.Protect == PAGE_EXECUTE_READ, "NearCodeSlab sealed as PAGE_EXECUTE_READ (W^X)");
  }

  VirtualFree(mem, 0, MEM_RELEASE);
}

// --- Differential test: GCReferenceBatch vs scalar DrainUnvalidatedFull ---
struct GcFlushLog {
  int flushes = 0;
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> drained;
};
GcFlushLog* g_cur_gc_log = nullptr;

void gc_test_process_cb(ep::ue::FGCReferenceBatchContextRaw* ctx) {
  g_cur_gc_log->flushes++;
  for (std::uint32_t i = 0; i < ctx->validated_count; ++i) {
    g_cur_gc_log->drained.emplace_back(ctx->validated_pairs[i * 2], ctx->validated_pairs[i * 2 + 1]);
  }
  ctx->validated_count = 0;
}

void gc_ref_drain(ep::ue::FGCReferenceBatchContextRaw* ctx, GcFlushLog& log) {
  std::uint32_t n = ctx->validated_count;
  if (n == 1024u) {
    log.flushes++;
    for (std::uint32_t i = 0; i < n; ++i) log.drained.emplace_back(ctx->validated_pairs[i * 2], ctx->validated_pairs[i * 2 + 1]);
    n = 0;
  }
  for (unsigned i = 0; i < 32u; ++i) {
    std::uintptr_t obj = *ctx->unvalidated_slots[i];
    if (obj != 0 && (obj - ctx->permanent_pool_base) >= ctx->permanent_pool_size) {
      ctx->validated_pairs[n * 2] = obj;
      ctx->validated_pairs[n * 2 + 1] = reinterpret_cast<std::uintptr_t>(ctx->unvalidated_slots[i]);
      if (++n == 1024u) {
        log.flushes++;
        for (std::uint32_t j = 0; j < n; ++j) log.drained.emplace_back(ctx->validated_pairs[j * 2], ctx->validated_pairs[j * 2 + 1]);
        n = 0;
      }
    }
  }
  ctx->validated_count = n;
  ctx->unvalidated_count = 0;
}

void test_gc_reference_batch_differential() {
  std::uintptr_t slot_storage[32]{};
  auto setup_ctx = [&](ep::ue::FGCReferenceBatchContextRaw& ctx, std::uint32_t init_n, std::uint32_t seed) {
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.permanent_pool_base = 0x10000000ULL;
    ctx.permanent_pool_size = 0x01000000ULL;
    ctx.validated_count = init_n;
    ctx.unvalidated_count = 32;
    for (std::uint32_t i = 0; i < init_n; ++i) {
      ctx.validated_pairs[i * 2] = 0x20000000ULL + i * 8;
      ctx.validated_pairs[i * 2 + 1] = 0x30000000ULL + i * 8;
    }
    std::uint32_t rng = seed;
    for (unsigned i = 0; i < 32; ++i) {
      rng = rng * 1664525u + 1013904223u;
      unsigned kind = rng % 3u;
      if (kind == 0) slot_storage[i] = 0;
      else if (kind == 1) slot_storage[i] = ctx.permanent_pool_base + (rng & 0x00fffff8u);
      else slot_storage[i] = 0x40000000ULL + (rng & 0x00fffff8u);
      ctx.unvalidated_slots[i] = &slot_storage[i];
    }
  };

  // Explicit 992 + 32 boundary flush test (all 32 accepted -> must immediately flush at 1024!)
  {
    ep::ue::FGCReferenceBatchContextRaw ctx_opt{}, ctx_ref{};
    setup_ctx(ctx_opt, 992, 1);
    for (unsigned i = 0; i < 32; ++i) slot_storage[i] = 0x50000000ULL + i * 16;
    ctx_ref = ctx_opt;
    GcFlushLog log_opt{}, log_ref{};
    g_cur_gc_log = &log_opt;
    int r = ep::patches::run_gc_reference_batch_for_test(&ctx_opt, gc_test_process_cb);
    gc_ref_drain(&ctx_ref, log_ref);
    check(r == 0 && log_opt.flushes == 1 && log_ref.flushes == 1 && ctx_opt.validated_count == 0,
          "GCReferenceBatch 992+32 exact boundary flush");
    check(log_opt.drained == log_ref.drained, "GCReferenceBatch 992+32 drained pairs match");
  }

  // Randomized differential sweep across edge counts (0, 991, 992, 1000, 1023, 1024)
  constexpr std::uint32_t kInitCounts[] = {0, 1, 512, 991, 992, 993, 1000, 1023, 1024};
  bool all_ok = true;
  for (std::uint32_t ic : kInitCounts) {
    for (std::uint32_t t = 0; t < 40; ++t) {
      ep::ue::FGCReferenceBatchContextRaw ctx_opt{}, ctx_ref{};
      setup_ctx(ctx_opt, ic, ic * 997u + t * 31u + 7u);
      ctx_ref = ctx_opt;
      GcFlushLog log_opt{}, log_ref{};
      g_cur_gc_log = &log_opt;
      int r = ep::patches::run_gc_reference_batch_for_test(&ctx_opt, gc_test_process_cb);
      gc_ref_drain(&ctx_ref, log_ref);
      if (r != 0 || log_opt.flushes != log_ref.flushes || log_opt.drained != log_ref.drained ||
          ctx_opt.validated_count != ctx_ref.validated_count ||
          ctx_opt.unvalidated_count != ctx_ref.unvalidated_count ||
          std::memcmp(ctx_opt.validated_pairs, ctx_ref.validated_pairs,
                      static_cast<std::size_t>(ctx_opt.validated_count) * 16) != 0) {
        all_ok = false;
        break;
      }
    }
  }
  check(all_ok, "GCReferenceBatch 360-case differential sweep");

  // RDTSC microbenchmark
  ep::ue::FGCReferenceBatchContextRaw bench{};
  setup_ctx(bench, 0, 42);
  GcFlushLog bench_log{};
  g_cur_gc_log = &bench_log;
  constexpr int kIters = 10000;
  std::uint64_t t0 = rdtsc_now();
  for (int i = 0; i < kIters; ++i) {
    bench.validated_count = 0;
    bench.unvalidated_count = 32;
    ep::patches::run_gc_reference_batch_for_test(&bench, gc_test_process_cb);
  }
  std::uint64_t dt = rdtsc_now() - t0;
  std::printf("BENCH GCReferenceBatch: %.1f cycles/batch (32 slots)\n", static_cast<double>(dt) / kIters);
}

// --- Differential test: Chaos SSE2 sweep & raycast slabs vs exact stock IEEE-754 ---
bool scalar_sweep_ref(const double bmin[3], const double bmax[3],
                      const double start[3], const double half[3],
                      const double inv[3], const int par[3],
                      double cur_len, double& out_toi) {
  double t_enter = 0.0;
  double t_exit = DBL_MAX;
  for (int k = 0; k < 3; ++k) {
    double dmin = (bmin[k] - half[k]) - start[k];
    double dmax = (bmax[k] + half[k]) - start[k];
    if (par[k]) {
      if (dmin > 0.0 || 0.0 > dmax) return false;
    } else {
      double t1 = dmin * inv[k];
      double t2 = dmax * inv[k];
      double lo = t1 < t2 ? t1 : t2;
      double hi = t1 > t2 ? t1 : t2;
      if (lo > t_enter) t_enter = lo;
      if (hi < t_exit) t_exit = hi;
    }
  }
  if (t_enter > t_exit || t_enter > cur_len || t_exit < 0.0) return false;
  out_toi = t_enter;
  return true;
}

bool scalar_raycast_ref(const double bmin[3], const double bmax[3],
                        const double start[3], const double inv[3], const int par[3],
                        double cur_len, double& out_toi) {
  double t_enter = 0.0;
  double t_exit = DBL_MAX;
  for (int k = 0; k < 3; ++k) {
    double dmin = bmin[k] - start[k];
    double dmax = bmax[k] - start[k];
    if (par[k]) {
      if (dmin > 0.0 || 0.0 > dmax) return false;
    } else {
      double t1 = static_cast<double>(static_cast<float>(dmin * inv[k]));
      double t2 = static_cast<double>(static_cast<float>(dmax * inv[k]));
      double lo = t1 < t2 ? t1 : t2;
      double hi = t1 > t2 ? t1 : t2;
      if (lo > t_enter) t_enter = lo;
      if (hi < t_exit) t_exit = hi;
    }
  }
  if (t_enter > t_exit || t_enter > cur_len || t_exit < 0.0) return false;
  out_toi = t_enter;
  return true;
}

void test_chaos_slab_differential() {
  __m128d v_zero = _mm_setzero_pd();
  __m128d v_dblmax = _mm_set1_pd(DBL_MAX);

  // Explicit audit regression test 1: Sweep subtraction associativity (min=32.2, half=start=1.1, len=30.0)
  {
    double bmin[3] = {32.2, -5.0, -5.0}, bmax[3] = {40.0, 5.0, 5.0};
    double start[3] = {1.1, 0.0, 0.0}, half[3] = {1.1, 0.0, 0.0};
    double inv[3] = {1.0, 0.0, 0.0};
    int par[3] = {0, 1, 1};
    double toi_ref = -1.0, toi_simd = -1.0;
    bool h_ref = scalar_sweep_ref(bmin, bmax, start, half, inv, par, 30.0, toi_ref);
    bool h_simd = ep::ue::chaos::sse2_slab_test_sweep(
        bmin, bmax, _mm_loadu_pd(start), _mm_loadu_pd(half), _mm_set_pd(0.0, 1.0),
        _mm_castsi128_pd(_mm_set_epi64x(-1LL, 0LL)), v_zero, v_dblmax,
        start[2], half[2], 0.0, 1, 30.0, toi_simd);
    check(h_ref && h_simd && toi_simd == 30.0, "ChaosSweep exact (min-half)-start associativity edge case");
  }

  // Explicit audit regression test 2: Raycast float32 round-trip (min=1.00000001, start=0, inv=1, len=1.0)
  {
    double bmin[3] = {1.00000001, -1.0, -1.0}, bmax[3] = {2.0, 1.0, 1.0};
    double start[3] = {0.0, 0.0, 0.0}, inv[3] = {1.0, 0.0, 0.0};
    int par[3] = {0, 1, 1};
    double toi_ref = -1.0, toi_simd = -1.0;
    bool h_ref = scalar_raycast_ref(bmin, bmax, start, inv, par, 1.0, toi_ref);
    bool h_simd = ep::ue::chaos::sse2_slab_test_raycast(
        bmin, bmax, _mm_loadu_pd(start), _mm_set_pd(0.0, 1.0),
        _mm_castsi128_pd(_mm_set_epi64x(-1LL, 0LL)), v_zero, v_dblmax,
        start[2], 0.0, 1, 1.0, toi_simd);
    check(h_ref && h_simd && toi_simd == 1.0, "ChaosRaycast exact cvtpd2ps/cvtps2pd rounding edge case");
  }

  std::uint64_t rng = 0x123456789abcdef0ULL;
  auto next_dbl = [&]() -> double {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    std::uint64_t v = rng * 2685821657736338717ULL;
    return (static_cast<double>(v >> 11) / static_cast<double>(1ULL << 53)) * 2000.0 - 1000.0;
  };

  constexpr int kTrials = 20000;
  int mismatches_sw = 0, mismatches_rc = 0, hits = 0;

  for (int i = 0; i < kTrials; ++i) {
    double bmin[3], bmax[3], start[3], dir[3], half_ext[3];
    for (int k = 0; k < 3; ++k) {
      double a = next_dbl(), b = next_dbl();
      bmin[k] = a < b ? a : b;
      bmax[k] = a < b ? b : a;
      start[k] = next_dbl();
      dir[k] = ((i + k) % 7 == 0) ? 0.0 : next_dbl() * 0.01;
      half_ext[k] = (i & 1) ? std::fabs(next_dbl()) * 0.05 : 0.0;
    }
    int par[3] = {std::fabs(dir[0]) < 1e-8, std::fabs(dir[1]) < 1e-8, std::fabs(dir[2]) < 1e-8};
    double inv[3] = {par[0] ? 0.0 : 1.0 / dir[0], par[1] ? 0.0 : 1.0 / dir[1], par[2] ? 0.0 : 1.0 / dir[2]};
    double cur_len = std::fabs(next_dbl()) + 1.0;

    __m128d v_start_xy = _mm_loadu_pd(start);
    __m128d v_half_xy = _mm_loadu_pd(half_ext);
    __m128d v_inv_xy = _mm_set_pd(inv[1], inv[0]);
    std::uint64_t pm_bits[2] = {par[0] ? ~0ULL : 0ULL, par[1] ? ~0ULL : 0ULL};
    __m128d v_pm_xy;
    std::memcpy(&v_pm_xy, pm_bits, 16);

    double toi_ref = -1.0, toi_simd = -1.0;
    bool h_ref = scalar_sweep_ref(bmin, bmax, start, half_ext, inv, par, cur_len, toi_ref);
    bool h_simd = ep::ue::chaos::sse2_slab_test_sweep(
        bmin, bmax, v_start_xy, v_half_xy, v_inv_xy, v_pm_xy, v_zero, v_dblmax,
        start[2], half_ext[2], inv[2], par[2], cur_len, toi_simd);
    if (h_ref != h_simd || (h_ref && std::memcmp(&toi_ref, &toi_simd, sizeof(double)) != 0)) {
      ++mismatches_sw;
    }
    if (h_simd) ++hits;

    toi_ref = -1.0;
    toi_simd = -1.0;
    h_ref = scalar_raycast_ref(bmin, bmax, start, inv, par, cur_len, toi_ref);
    h_simd = ep::ue::chaos::sse2_slab_test_raycast(
        bmin, bmax, v_start_xy, v_inv_xy, v_pm_xy, v_zero, v_dblmax,
        start[2], inv[2], par[2], cur_len, toi_simd);
    if (h_ref != h_simd || (h_ref && std::memcmp(&toi_ref, &toi_simd, sizeof(double)) != 0)) {
      ++mismatches_rc;
    }
  }
  check(mismatches_sw == 0 && hits > 100, "ChaosSweep SSE2 slab 20,000-case bit-exact differential");
  check(mismatches_rc == 0, "ChaosRaycast SSE2 slab 20,000-case bit-exact differential");

  // RDTSC benchmark for SSE2 sweep slab
  double bmin[3] = {-10.0, -10.0, -10.0}, bmax[3] = {10.0, 10.0, 10.0};
  __m128d v_st = _mm_set_pd(-20.0, -20.0), v_hlf = _mm_set_pd(0.5, 0.5);
  __m128d v_inv = _mm_set_pd(1.0, 1.0), v_pm = _mm_setzero_pd();
  volatile double sink = 0.0;
  std::uint64_t t0 = rdtsc_now();
  for (int i = 0; i < 100000; ++i) {
    double toi = 0.0;
    if (ep::ue::chaos::sse2_slab_test_sweep(bmin, bmax, v_st, v_hlf, v_inv, v_pm, v_zero, v_dblmax,
                                            -20.0, 0.5, 1.0, 0, 100.0, toi)) {
      sink = toi;
    }
  }
  std::uint64_t dt = rdtsc_now() - t0;
  (void)sink;
  std::printf("BENCH ChaosSSE2SweepSlab: %.2f cycles/AABB (hits=%d/%d)\n",
              static_cast<double>(dt) / 100000.0, hits, kTrials);
}

void test_allowlist_integrity() {
  const auto& al = ep::engine::kNanitePixelShadeAllowlist;
  check(al.size() == 3692, "NanitePixelShade allowlist has 3692 audited entries");
  bool sorted_unique = true;
  for (std::size_t i = 1; i < al.size(); ++i) {
    if (al[i] <= al[i - 1]) {
      sorted_unique = false;
      break;
    }
  }
  check(sorted_unique, "NanitePixelShade allowlist strictly sorted & unique");

  constexpr std::uint64_t kDeniedQuad[4] = {
      0x27123cd11b834adeULL, 0x3128f40d586412aeULL,
      0x93b7ea4a00f85ea5ULL, 0xc4892cd7d8cd049dULL};
  for (std::uint64_t h : kDeniedQuad) {
    check(!std::binary_search(al.begin(), al.end(), h), "GroupNonUniformQuad hash excluded from allowlist");
  }
}

void test_platform_and_registry() {
  ep::detect_platform();
  const auto& plat = ep::platform();
  check(plat.logical_cores >= 1, "logical_cores >= 1");
  check(plat.cpu.sse2, "x64 SSE2 detected");

  ep::PatchMeta wine_only{};
  wine_only.platform = ep::PlatformScope::WineOnly;
  check(ep::is_patch_eligible(wine_only) == plat.is_wine, "WineOnly eligibility matches runtime");

  ep::register_builtin_patches();
  check(ep::patch_count() == 41, "all 41 patches registered");
  std::size_t n_gen = 0, n_opt = 0, n_plat = 0;
  for (std::size_t i = 0; i < ep::patch_count(); ++i) {
    const auto* p = ep::patch_at(i);
    check(p && p->meta.key && p->meta.key[0] && p->meta.summary && p->meta.summary[0], "valid patch metadata");
    if (p->meta.section == ep::IniSection::General) ++n_gen;
    else if (p->meta.section == ep::IniSection::Optional) ++n_opt;
    else if (p->meta.section == ep::IniSection::Platform) ++n_plat;
  }
  std::printf("Registry sections: General=%zu Optional=%zu Platform=%zu (total=%zu)\n",
              n_gen, n_opt, n_plat, ep::patch_count());
  check(n_gen + n_opt + n_plat == 41, "every patch assigned to General/Optional/Platform");
}
} // namespace

int main() {
  ep::detect_platform();
  test_pattern_parser();
  test_patch_transactions();
  test_gc_reference_batch_differential();
  test_chaos_slab_differential();
  test_allowlist_integrity();
  test_platform_and_registry();
  if (g_fails == 0) {
    std::printf("PASS: all unit & differential tests succeeded\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: %d unit test failure(s)\n", g_fails);
  return 1;
}
