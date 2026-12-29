// ClothPointNormalsFast: bit-exact (0 ULP) single-pass fused 128-bit FMA cloth face+vertex normal
// computation inside FClothingSimulationCloth::FLODData::UpdateNormals, eliminating temporary
// FaceNormals heap malloc/free and MPointToTriangleMap pointer chasing.
// Exact Y^2 -> X^2 -> Z^2 FMA accumulation order + 2-step FMA rsqrt Newton-Raphson refinement
// matches compiled AVX2 ISPC bit-for-bit without 256-bit YMM turbo downclocking.

#include "engine/cloth_chaos_lumen.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <emmintrin.h>
#include <immintrin.h>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "ClothPointNormalsFast";

constexpr std::string_view kPatUpdateNormals =
    "48 8D 8F D0 02 00 00 83 65 D8 00 4C 8D 45 F0 83 65 DC 00 48 8D 55 D0 48 8D 5D E0 "
    "E8 ?? ?? ?? ?? 8B 87 14 04 00 00 45 33 C9 4C 8B 87 E0 02 00 00 48 8B 55 D0 48 8B 0B "
    "89 44 24 28 8B 45 D8 89 44 24 20 E8 ?? ?? ?? ?? 48 8B 4D D0 48 85 C9 75 1E";

struct ConstVec3View {
  const float* data;
  std::int32_t num;
};

using GetFaceNormalsFn = void (*)(const void* mesh, ue::TArray<float>* face_normals,
                                  const ConstVec3View* points, std::uint8_t unused_r9b);
using GetPointNormalsFn = void (*)(float* point_normals, const float* face_normals,
                                   const void* point_to_tri_map, std::int32_t start_index,
                                   std::int32_t num_face_normals, std::int32_t num_indices);

struct PendingNormals {
  bool active = false;
  bool validate_mode = false;
  const float* points = nullptr;
  const std::int32_t* elements = nullptr;
  std::int32_t num_tris = 0;
  std::int32_t num_indices = 0;
  const void* map_data = nullptr;
};

int g_ready = 0;
std::atomic<bool> g_enabled{false};
std::atomic<bool> g_stats{false};
std::atomic<bool> g_validate{false};
std::atomic<std::int32_t> g_face_entered{0};
std::atomic<std::int32_t> g_inflight{0};
thread_local PendingNormals t_pending{};

AtomicPatch8 g_patch_face{}, g_patch_point{};
GetFaceNormalsFn g_orig_get_face = nullptr;
GetPointNormalsFn g_orig_get_point = nullptr;

std::atomic<std::int64_t> g_st_fused{0}, g_st_fallbacks{0}, g_st_val_checked{0}, g_st_val_bad_bit{0}, g_st_val_bad_eps{0};

bool validate_elements_bounds(const std::int32_t* elements, std::int32_t num_tris, std::int32_t limit) {
  if (num_tris == 0) return true;
  if (!elements || limit <= 0) return false;
  std::int32_t n = num_tris * 3;
  auto ulim = static_cast<std::uint32_t>(limit);
  std::int32_t i = 0;
  __m128i v_zero = _mm_setzero_si128();
  __m128i v_lim_m1 = _mm_set1_epi32(limit - 1);
  __m128i b0 = v_zero, b1 = v_zero;
  for (; i + 16 <= n; i += 16) {
    __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(elements + i));
    __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(elements + i + 4));
    __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(elements + i + 8));
    __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(elements + i + 12));
    b0 = _mm_or_si128(b0, _mm_or_si128(_mm_cmpgt_epi32(v_zero, v0), _mm_cmpgt_epi32(v0, v_lim_m1)));
    b1 = _mm_or_si128(b1, _mm_or_si128(_mm_cmpgt_epi32(v_zero, v1), _mm_cmpgt_epi32(v1, v_lim_m1)));
    b0 = _mm_or_si128(b0, _mm_or_si128(_mm_cmpgt_epi32(v_zero, v2), _mm_cmpgt_epi32(v2, v_lim_m1)));
    b1 = _mm_or_si128(b1, _mm_or_si128(_mm_cmpgt_epi32(v_zero, v3), _mm_cmpgt_epi32(v3, v_lim_m1)));
  }
  for (; i + 4 <= n; i += 4) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(elements + i));
    b0 = _mm_or_si128(b0, _mm_or_si128(_mm_cmpgt_epi32(v_zero, v), _mm_cmpgt_epi32(v, v_lim_m1)));
  }
  if (_mm_movemask_epi8(_mm_or_si128(b0, b1)) != 0) return false;
  for (; i < n; ++i) {
    if (static_cast<std::uint32_t>(elements[i]) >= ulim) return false;
  }
  return true;
}

// Disable implicit FP contraction so vertex squared-length uses separate mul+add matching
// stock AVX2 ISPC (0x43DFB7/C6/CB), while explicit _mm_fmadd/_mm_fmsub intrinsics emit exact FMAs.
__attribute__((target("avx,fma")))
void compute_point_normals_fused_fma(float* out_normals, const float* points,
                                     const std::int32_t* elements, std::int32_t num_tris,
                                     std::int32_t num_indices) {
  std::memset(out_normals, 0, static_cast<std::size_t>(num_indices) * 12);

  const __m128 v_flt_min = _mm_set1_ps(FLT_MIN);
  const __m128 v_one = _mm_set1_ps(1.0f);

  std::int32_t t = 0;
  for (; t + 4 <= num_tris; t += 4) {
    const std::int32_t* e = elements + static_cast<std::size_t>(t) * 3;
    const float *a0 = points + static_cast<std::size_t>(e[0]) * 3, *b0 = points + static_cast<std::size_t>(e[1]) * 3, *c0 = points + static_cast<std::size_t>(e[2]) * 3;
    const float *a1 = points + static_cast<std::size_t>(e[3]) * 3, *b1 = points + static_cast<std::size_t>(e[4]) * 3, *c1 = points + static_cast<std::size_t>(e[5]) * 3;
    const float *a2 = points + static_cast<std::size_t>(e[6]) * 3, *b2 = points + static_cast<std::size_t>(e[7]) * 3, *c2 = points + static_cast<std::size_t>(e[8]) * 3;
    const float *a3 = points + static_cast<std::size_t>(e[9]) * 3, *b3 = points + static_cast<std::size_t>(e[10]) * 3, *c3 = points + static_cast<std::size_t>(e[11]) * 3;

    __m128 x10 = _mm_set_ps(b3[0] - a3[0], b2[0] - a2[0], b1[0] - a1[0], b0[0] - a0[0]);
    __m128 y10 = _mm_set_ps(b3[1] - a3[1], b2[1] - a2[1], b1[1] - a1[1], b0[1] - a0[1]);
    __m128 z10 = _mm_set_ps(b3[2] - a3[2], b2[2] - a2[2], b1[2] - a1[2], b0[2] - a0[2]);
    __m128 x20 = _mm_set_ps(c3[0] - a3[0], c2[0] - a2[0], c1[0] - a1[0], c0[0] - a0[0]);
    __m128 y20 = _mm_set_ps(c3[1] - a3[1], c2[1] - a2[1], c1[1] - a1[1], c0[1] - a0[1]);
    __m128 z20 = _mm_set_ps(c3[2] - a3[2], c2[2] - a2[2], c1[2] - a1[2], c0[2] - a0[2]);

    __m128 cx = _mm_fmsub_ps(y20, z10, _mm_mul_ps(z20, y10));
    __m128 cy = _mm_fmsub_ps(z20, x10, _mm_mul_ps(x20, z10));
    __m128 cz = _mm_fmsub_ps(x20, y10, _mm_mul_ps(y20, x10));

    // Exact stock AVX2 ISPC order: cy*cy + cx*cx + cz*cz
    __m128 s2 = _mm_mul_ps(cy, cy);
    s2 = _mm_fmadd_ps(cx, cx, s2);
    s2 = _mm_fmadd_ps(cz, cz, s2);

    __m128 len = _mm_sqrt_ps(s2);
    __m128 nx = _mm_div_ps(cx, len);
    __m128 ny = _mm_div_ps(cy, len);
    __m128 nz = _mm_div_ps(cz, len);

    __m128 degen = _mm_cmple_ps(s2, v_flt_min);
    nx = _mm_blendv_ps(nx, v_one, degen);
    ny = _mm_andnot_ps(degen, ny);
    nz = _mm_andnot_ps(degen, nz);

    float fx[4], fy[4], fz[4];
    _mm_storeu_ps(fx, nx);
    _mm_storeu_ps(fy, ny);
    _mm_storeu_ps(fz, nz);

    for (int lane = 0; lane < 4; ++lane) {
      for (int c = 0; c < 3; ++c) {
        float* d = out_normals + static_cast<std::size_t>(e[lane * 3 + c]) * 3;
        d[0] += fx[lane];
        d[1] += fy[lane];
        d[2] += fz[lane];
      }
    }
  }

  for (; t < num_tris; ++t) {
    const std::int32_t* e = elements + static_cast<std::size_t>(t) * 3;
    const float *a = points + static_cast<std::size_t>(e[0]) * 3, *b = points + static_cast<std::size_t>(e[1]) * 3, *c = points + static_cast<std::size_t>(e[2]) * 3;
    __m128 x10 = _mm_set_ss(b[0] - a[0]), y10 = _mm_set_ss(b[1] - a[1]), z10 = _mm_set_ss(b[2] - a[2]);
    __m128 x20 = _mm_set_ss(c[0] - a[0]), y20 = _mm_set_ss(c[1] - a[1]), z20 = _mm_set_ss(c[2] - a[2]);
    __m128 cx = _mm_fmsub_ss(y20, z10, _mm_mul_ss(z20, y10));
    __m128 cy = _mm_fmsub_ss(z20, x10, _mm_mul_ss(x20, z10));
    __m128 cz = _mm_fmsub_ss(x20, y10, _mm_mul_ss(y20, x10));
    __m128 s2 = _mm_mul_ss(cy, cy);
    s2 = _mm_fmadd_ss(cx, cx, s2);
    s2 = _mm_fmadd_ss(cz, cz, s2);
    float rx, ry, rz;
    if (_mm_cvtss_f32(s2) <= FLT_MIN) {
      rx = 1.0f; ry = 0.0f; rz = 0.0f;
    } else {
      __m128 len = _mm_sqrt_ss(s2);
      rx = _mm_cvtss_f32(_mm_div_ss(cx, len));
      ry = _mm_cvtss_f32(_mm_div_ss(cy, len));
      rz = _mm_cvtss_f32(_mm_div_ss(cz, len));
    }
    for (int k = 0; k < 3; ++k) {
      float* d = out_normals + static_cast<std::size_t>(e[k]) * 3;
      d[0] += rx; d[1] += ry; d[2] += rz;
    }
  }

  const __m128 v_small = _mm_set1_ps(1e-8f);
  const __m128 v_half = _mm_set1_ps(0.5f);
  std::int32_t v = 0;
  for (; v + 4 <= num_indices; v += 4) {
    float* n0 = out_normals + static_cast<std::size_t>(v) * 3;
    __m128 vx = _mm_set_ps(n0[9], n0[6], n0[3], n0[0]);
    __m128 vy = _mm_set_ps(n0[10], n0[7], n0[4], n0[1]);
    __m128 vz = _mm_set_ps(n0[11], n0[8], n0[5], n0[2]);
    __m128 s2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(vx, vx), _mm_mul_ps(vy, vy)), _mm_mul_ps(vz, vz));

    __m128 is_one = _mm_cmpeq_ps(s2, v_one);
    __m128 is_small = _mm_cmplt_ps(s2, v_small);

    __m128 y0 = _mm_rsqrt_ps(s2);
    __m128 h = _mm_mul_ps(s2, v_half);
    __m128 r1 = _mm_fnmadd_ps(h, _mm_mul_ps(y0, y0), v_half);
    __m128 y1 = _mm_fmadd_ps(y0, r1, y0);
    __m128 r2 = _mm_fnmadd_ps(h, _mm_mul_ps(y1, y1), v_half);
    __m128 y2 = _mm_fmadd_ps(y1, r2, y1);

    __m128 sx = _mm_blendv_ps(_mm_andnot_ps(is_small, _mm_mul_ps(vx, y2)), vx, is_one);
    __m128 sy = _mm_blendv_ps(_mm_andnot_ps(is_small, _mm_mul_ps(vy, y2)), vy, is_one);
    __m128 sz = _mm_blendv_ps(_mm_andnot_ps(is_small, _mm_mul_ps(vz, y2)), vz, is_one);

    float rx[4], ry[4], rz[4];
    _mm_storeu_ps(rx, sx);
    _mm_storeu_ps(ry, sy);
    _mm_storeu_ps(rz, sz);
    for (int k = 0; k < 4; ++k) {
      n0[k * 3 + 0] = rx[k];
      n0[k * 3 + 1] = ry[k];
      n0[k * 3 + 2] = rz[k];
    }
  }
  for (; v < num_indices; ++v) {
    float* n = out_normals + static_cast<std::size_t>(v) * 3;
    float x = n[0], y = n[1], z = n[2];
    __m128 vx = _mm_set_ss(x), vy = _mm_set_ss(y), vz = _mm_set_ss(z);
    __m128 s2v = _mm_add_ss(_mm_add_ss(_mm_mul_ss(vx, vx), _mm_mul_ss(vy, vy)), _mm_mul_ss(vz, vz));
    float s2 = _mm_cvtss_f32(s2v);
    if (s2 == 1.0f) continue;
    if (s2 < 1e-8f) {
      n[0] = 0.0f; n[1] = 0.0f; n[2] = 0.0f;
    } else {
      __m128 y0 = _mm_rsqrt_ss(s2v);
      __m128 h = _mm_mul_ss(s2v, v_half);
      __m128 r1 = _mm_fnmadd_ss(h, _mm_mul_ss(y0, y0), v_half);
      __m128 y1 = _mm_fmadd_ss(y0, r1, y0);
      __m128 r2 = _mm_fnmadd_ss(h, _mm_mul_ss(y1, y1), v_half);
      __m128 y2 = _mm_fmadd_ss(y1, r2, y1);
      float inv = _mm_cvtss_f32(y2);
      n[0] = x * inv; n[1] = y * inv; n[2] = z * inv;
    }
  }
}

void hook_get_face_normals(const void* mesh_v, ue::TArray<float>* face_normals,
                           const ConstVec3View* points, std::uint8_t) {
  g_face_entered.fetch_add(1, std::memory_order_acq_rel);
  if (!g_enabled.load(std::memory_order_acquire)) {
    g_face_entered.fetch_sub(1, std::memory_order_release);
    g_orig_get_face(mesh_v, face_normals, points, 0);
    return;
  }

  if (mesh_v && face_normals && points && !t_pending.active) {
    const auto* mesh = static_cast<const ue::FTriangleMeshView*>(mesh_v);
    std::int32_t limit = points->num < mesh->m_num_indices ? points->num : mesh->m_num_indices;
    if (mesh->m_start_idx == 0 && mesh->m_num_indices > 0 && mesh->num_tris >= 0 &&
        (mesh->num_tris == 0 || points->data) &&
        validate_elements_bounds(mesh->elements, mesh->num_tris, limit)) {
      bool val = g_validate.load(std::memory_order_relaxed);
      t_pending = {true, val, points->data, mesh->elements, mesh->num_tris, mesh->m_num_indices, mesh->point_to_tri_map};
      g_inflight.fetch_add(1, std::memory_order_acq_rel);
      g_face_entered.fetch_sub(1, std::memory_order_release);
      if (val) {
        g_orig_get_face(mesh_v, face_normals, points, 0);
      } else {
        face_normals->data = nullptr;
        face_normals->num = 0;
        face_normals->max = 0;
      }
      return;
    }
    if (g_stats.load(std::memory_order_relaxed)) g_st_fallbacks.fetch_add(1, std::memory_order_relaxed);
  }

  g_face_entered.fetch_sub(1, std::memory_order_release);
  g_orig_get_face(mesh_v, face_normals, points, 0);
}

void hook_get_point_normals(float* point_normals, const float* face_normals, const void* point_to_tri_map,
                            std::int32_t start_index, std::int32_t num_face_normals, std::int32_t num_indices) {
  if (t_pending.active) {
    PendingNormals p = t_pending;
    t_pending.active = false;
    g_inflight.fetch_sub(1, std::memory_order_release);

    if (p.validate_mode) {
      g_orig_get_point(point_normals, face_normals, point_to_tri_map, start_index, num_face_normals, num_indices);
      if (start_index == 0 && num_indices == p.num_indices && point_normals && p.map_data == point_to_tri_map) {
        auto* cmp = static_cast<float*>(std::malloc(static_cast<std::size_t>(num_indices) * 12));
        if (cmp) {
          compute_point_normals_fused_fma(cmp, p.points, p.elements, p.num_tris, num_indices);
          g_st_val_checked.fetch_add(1, std::memory_order_relaxed);
          if (std::memcmp(cmp, point_normals, static_cast<std::size_t>(num_indices) * 12) != 0) {
            g_st_val_bad_bit.fetch_add(1, std::memory_order_relaxed);
            for (std::int32_t i = 0; i < num_indices * 3; ++i) {
              if (!(std::fabs(cmp[i] - point_normals[i]) <= 1e-6f)) {
                g_st_val_bad_eps.fetch_add(1, std::memory_order_relaxed);
                break;
              }
            }
          }
          std::free(cmp);
        }
      }
      return;
    }

    if (!face_normals && num_face_normals == 0 && start_index == 0 &&
        num_indices == p.num_indices && point_normals && p.map_data == point_to_tri_map) {
      compute_point_normals_fused_fma(point_normals, p.points, p.elements, p.num_tris, num_indices);
      if (g_stats.load(std::memory_order_relaxed)) g_st_fused.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (g_stats.load(std::memory_order_relaxed)) g_st_fallbacks.fetch_add(1, std::memory_order_relaxed);
  }
  g_orig_get_point(point_normals, face_normals, point_to_tri_map, start_index, num_face_normals, num_indices);
}

bool self_test() {
  std::int32_t good_e[6] = {0, 1, 2, 2, 1, 0};
  std::int32_t neg_e[3] = {0, -1, 2};
  std::int32_t hi_e[3] = {0, 1, 3};
  if (!validate_elements_bounds(good_e, 2, 3) ||
      validate_elements_bounds(neg_e, 1, 3) ||
      validate_elements_bounds(hi_e, 1, 3)) {
    return false;
  }

  float pts[9] = {0.0f, 0.0f, 0.0f, 1.1f, 1.1f, 0.0f, 2.2f, 2.2f, 0.0f};
  std::int32_t tri[3] = {0, 1, 2};
  float out[9]{};
  compute_point_normals_fused_fma(out, pts, tri, 1, 3);
  if (std::fabs(out[0]) > 1e-6f || std::fabs(out[1]) > 1e-6f || std::fabs(std::fabs(out[2]) - 1.0f) > 1e-6f) {
    return false;
  }

  // Exact Y^2 -> X^2 -> Z^2 FMA order test on asymmetric triangle (scalar tail)
  float apts[9] = {0.0f, 0.0f, 0.0f, -6.7f, 0.0f, 1.0f, -0.1f, 1.0f, 0.0f};
  compute_point_normals_fused_fma(out, apts, tri, 1, 3);
  std::uint32_t ux = 0, uy = 0, uz = 0;
  std::memcpy(&ux, &out[0], 4);
  std::memcpy(&uy, &out[1], 4);
  std::memcpy(&uz, &out[2], 4);
  if (ux != 0x3e17251bu || uy != 0x3c71d4f8u || uz != 0x3f7d2af3u) return false;

  // 4-triangle, 6-vertex mesh exercising BOTH the 4-wide triangle AND 4-wide vertex vector loops
  float vpts[18] = {
      0.0f, 0.0f, 0.0f,   -6.7f, 0.0f, 1.0f,   -0.1f, 1.0f, 0.0f, // asymmetric tri 0
      0.0f, 0.0f, 0.0f,    1.1f, 1.1f, 0.0f,    2.2f, 2.2f, 0.0f  // collinear tri 1
  };
  std::int32_t vtris[12] = {0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0};
  float vout[18]{};
  compute_point_normals_fused_fma(vout, vpts, vtris, 4, 6);
  std::memcpy(&ux, &vout[3], 4);  // vertex 1 (only in asymmetric tri 0 -> 4-wide vertex lane 1!)
  std::memcpy(&uy, &vout[4], 4);
  std::memcpy(&uz, &vout[5], 4);
  if (ux != 0x3e17251bu || uy != 0x3c71d4f8u || uz != 0x3f7d2af3u) return false;
  if (std::fabs(vout[9]) > 1e-6f || std::fabs(vout[10]) > 1e-6f || std::fabs(std::fabs(vout[11]) - 1.0f) > 1e-6f) {
    return false;
  }

  // Two identical faces per vertex. Contracting the vertex length calculation
  // can shift the four-wide result by one ULP relative to the scalar tail.
  const float repeat_pts[18] = {
      0, 0, 0, -6, -4, 2, 7, 4, -4,
      0, 0, 0, -6, -4, 2, 7, 4, -4,
  };
  const std::int32_t repeat_tris[12] = {0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5};
  compute_point_normals_fused_fma(vout, repeat_pts, repeat_tris, 4, 6);
  if (std::memcmp(vout, vout + 15, 3 * sizeof(float)) != 0) return false;

  float zpts[9]{};
  compute_point_normals_fused_fma(out, zpts, tri, 1, 3);
  return out[0] == 1.0f && out[1] == 0.0f && out[2] == 0.0f;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  if (!self_test()) {
    log_msg(kTag, "self-test failed");
    return false;
  }

  std::uintptr_t p = find_unique(kTag, kPatUpdateNormals);
  if (!p) return false;

  std::uintptr_t disp_face = p + 0x1c;
  std::uintptr_t disp_point = p + 0x43;
  std::uintptr_t tgt_face = rel32_target(disp_face);
  std::uintptr_t tgt_point = rel32_target(disp_point);
  if (!in_text(tgt_face) || !in_text(tgt_point) ||
      !match_bytes(tgt_face, "48 89 5C 24 08 48 89 74 24 10 44 88") ||
      !match_bytes(tgt_point, "41 57 41 56 56 57 55 53 48 83 EC 38")) {
    log_msg(kTag, "target prologue mismatch");
    return false;
  }

  std::uint8_t stub_face[14]{0xff, 0x25, 0, 0, 0, 0};
  auto f1 = reinterpret_cast<std::uintptr_t>(&hook_get_face_normals);
  std::memcpy(stub_face + 6, &f1, 8);
  void* cave_face = NearCodeSlab::emit(kTag, disp_face, stub_face);

  std::uint8_t stub_point[14]{0xff, 0x25, 0, 0, 0, 0};
  auto f2 = reinterpret_cast<std::uintptr_t>(&hook_get_point_normals);
  std::memcpy(stub_point + 6, &f2, 8);
  void* cave_point = NearCodeSlab::emit(kTag, disp_point, stub_point);

  if (!cave_face || !cave_point ||
      !prepare_call_redirect(disp_face, cave_face, g_patch_face) ||
      !prepare_call_redirect(disp_point, cave_point, g_patch_point)) {
    log_msg(kTag, "call redirect preparation failed");
    return false;
  }

  g_orig_get_face = reinterpret_cast<GetFaceNormalsFn>(tgt_face);
  g_orig_get_point = reinterpret_cast<GetPointNormalsFn>(tgt_point);
  g_ready = 1;
  log_msg(kTag, "ready face=%p point=%p",
          reinterpret_cast<void*>(disp_face - 1), reinterpret_cast<void*>(disp_point - 1));
  return true;
}

void poll_config() {
  g_stats.store(config_int("ClothPointNormalsFast", "Stats", 0) != 0, std::memory_order_relaxed);
  g_validate.store(config_int("ClothPointNormalsFast", "Validate", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_point)) return 0;
    g_enabled.store(true, std::memory_order_release);
    if (!tx.apply(kTag, g_patch_face)) {
      g_enabled.store(false, std::memory_order_release);
      return 0;
    }
    tx.commit();
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  restore_patch8(kTag, g_patch_face);
  for (int i = 0; i < 500; ++i) {
    if (g_face_entered.load(std::memory_order_acquire) == 0 &&
        g_inflight.load(std::memory_order_acquire) == 0) {
      restore_patch8(kTag, g_patch_point);
      return 0;
    }
    Sleep(1);
  }
  g_enabled.store(true, std::memory_order_release);
  apply_patch8(kTag, g_patch_face);
  return -1;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[ClothPointNormalsFast]\nFused=%lld\nFallbacks=%lld\nValChecked=%lld\nValBadBit=%lld\nValBadEps=%lld\n",
               static_cast<long long>(g_st_fused.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_fallbacks.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_val_checked.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_val_bad_bit.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_val_bad_eps.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "ClothPointNormalsFast",
        .subsystem = "Cloth",
        .summary = "Bit-exact single-pass 128-bit FMA cloth face+vertex normals without heap allocation",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {.avx = true, .fma = true},
        .default_on = true,
    },
    set_enabled,
    poll_config,
    report_stats,
};

} // namespace

void register_cloth_point_normals() { register_patch(&g_patch); }

bool test_cloth_point_normals() { return self_test(); }

} // namespace ep::patches
