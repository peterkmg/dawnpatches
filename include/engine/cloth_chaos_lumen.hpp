#pragma once
#include "engine/core.hpp"
#include <emmintrin.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ep::ue {

// Verified UE 5.5.4 Cloth, Chaos BVH, and Lumen Scene layouts (CL 276474).

// --- Chaos TAABBTree ---
struct FChaosBvhNode {
  double bmin0[3];        // +0x00
  double bmax0[3];        // +0x18
  double bmin1[3];        // +0x30
  double bmax1[3];        // +0x48
  std::int32_t child0;    // +0x60 (also leaf_idx when is_leaf)
  std::int32_t child1;    // +0x64
  std::uint8_t pad0[4];   // +0x68
  std::uint8_t flags;     // +0x6c (bit 0 = bLeaf)
  std::uint8_t pad1[3];
};
static_assert(sizeof(FChaosBvhNode) == 0x70);
static_assert(offsetof(FChaosBvhNode, child0) == 0x60);
static_assert(offsetof(FChaosBvhNode, flags) == 0x6c);

struct FChaosBvhElem {
  std::uint8_t payload[56]; // +0x00..0x37 (includes query/sim filter words at +0x18,+0x1c,+0x28,+0x30 and flag at +0x34)
  double bmin[3];           // +0x38
  double bmax[3];           // +0x50
};
static_assert(sizeof(FChaosBvhElem) == 0x68);
static_assert(offsetof(FChaosBvhElem, bmin) == 0x38);
static_assert(offsetof(FChaosBvhElem, bmax) == 0x50);

struct FChaosBvhLeaf {
  std::uint8_t pad0[0x30];
  const FChaosBvhElem* elems_data; // +0x30
  std::int32_t elems_num;          // +0x38
  std::uint8_t pad1[0x0c];
};
static_assert(sizeof(FChaosBvhLeaf) == 0x48);
static_assert(offsetof(FChaosBvhLeaf, elems_data) == 0x30);
static_assert(offsetof(FChaosBvhLeaf, elems_num) == 0x38);

struct FChaosAABBTreeView {
  std::uint8_t pad0[0x10];
  const FChaosBvhNode* nodes_data; // +0x10
  std::int32_t nodes_num;          // +0x18
  std::uint8_t pad1[0x04];
  const FChaosBvhLeaf* leaves_data;// +0x20
  std::uint8_t pad2[0x18];
  std::int32_t dirty_num;          // +0x40
  std::uint8_t pad3[0x04];
  std::uint8_t has_root_override;  // +0x48
  std::uint8_t pad4[0x03];
  std::int32_t root_override;      // +0x4c
  std::uint8_t pad5[0x78];
  const FChaosAABBTreeView* dirty_tree; // +0xc8
  std::uint8_t pad6[0x40];
  const FChaosBvhElem* global_data;// +0x110
  std::int32_t global_num;         // +0x118
};
static_assert(offsetof(FChaosAABBTreeView, nodes_data) == 0x10);
static_assert(offsetof(FChaosAABBTreeView, leaves_data) == 0x20);
static_assert(offsetof(FChaosAABBTreeView, dirty_num) == 0x40);
static_assert(offsetof(FChaosAABBTreeView, has_root_override) == 0x48);
static_assert(offsetof(FChaosAABBTreeView, dirty_tree) == 0xc8);
static_assert(offsetof(FChaosAABBTreeView, global_data) == 0x110);
static_assert(offsetof(FChaosAABBTreeView, global_num) == 0x118);

// Shared inline helpers for ChaosSweepSIMD and ChaosRaycastSIMD.
namespace chaos {

inline __attribute__((always_inline)) bool is_noop_false_fn(const void* fn) {
  const auto* b = static_cast<const std::uint8_t*>(fn);
  return b[2] == 0xc3 && b[1] == 0xc0 && (b[0] == 0x32 || b[0] == 0x30 || b[0] == 0x33 || b[0] == 0x31);
}

inline __attribute__((always_inline)) bool elem_filter_reject(const FChaosBvhElem* elem,
                                                              std::uint32_t q_bit,
                                                              const std::uint32_t* sim_data) {
  const std::uint8_t* p = elem->payload;
  if (q_bit) {
    if (p[0x34] != 0) {
      std::uint32_t mask = *reinterpret_cast<const std::uint32_t*>(p + 0x18) |
                           *reinterpret_cast<const std::uint32_t*>(p + 0x1c);
      if ((mask & q_bit) == 0u) return true;
    }
    return false;
  }
  if (__builtin_expect(sim_data != nullptr, 0)) {
    if (p[0x34] != 0) {
      std::uint32_t ch1 = (sim_data[3] >> 21) & 0x1fu;
      if (((*reinterpret_cast<const std::uint32_t*>(p + 0x28) >> ch1) & 1u) == 0u) return true;
      std::uint32_t ch2 = (*reinterpret_cast<const std::uint32_t*>(p + 0x30) >> 21) & 0x1fu;
      if (((sim_data[1] >> ch2) & 1u) == 0u) return true;
    }
  }
  return false;
}

// Exact sweep slab test matching stock `(bmin - half) - start` and `(bmax + half) - start` double rounding.
inline __attribute__((always_inline)) bool sse2_slab_test_sweep(const double* bmin, const double* bmax,
                                                                __m128d v_start_xy, __m128d v_half_xy,
                                                                __m128d v_inv_xy, __m128d v_pm_xy,
                                                                __m128d v_zero, __m128d v_dblmax,
                                                                double start_z, double half_z,
                                                                double inv_z, int par_z,
                                                                double cur_len, double& out_toi) {
  __m128d dmin_xy = _mm_sub_pd(_mm_sub_pd(_mm_loadu_pd(bmin), v_half_xy), v_start_xy);
  __m128d dmax_xy = _mm_sub_pd(_mm_add_pd(_mm_loadu_pd(bmax), v_half_xy), v_start_xy);

  __m128d pout_xy = _mm_and_pd(_mm_or_pd(_mm_cmpgt_pd(dmin_xy, v_zero), _mm_cmpgt_pd(v_zero, dmax_xy)), v_pm_xy);
  if (__builtin_expect(_mm_movemask_pd(pout_xy) != 0, 0)) return false;

  __m128d raw1_xy = _mm_mul_pd(dmin_xy, v_inv_xy);
  __m128d raw2_xy = _mm_mul_pd(dmax_xy, v_inv_xy);
  __m128d t1_xy = _mm_andnot_pd(v_pm_xy, raw1_xy);
  __m128d t2_xy = _mm_or_pd(_mm_andnot_pd(v_pm_xy, raw2_xy), _mm_and_pd(v_pm_xy, v_dblmax));

  __m128d lo_xy = _mm_min_pd(t1_xy, t2_xy);
  __m128d hi_xy = _mm_max_pd(t1_xy, t2_xy);

  __m128d te_v = _mm_max_sd(_mm_max_sd(lo_xy, _mm_unpackhi_pd(lo_xy, lo_xy)), v_zero);
  __m128d tx_v = _mm_min_sd(_mm_min_sd(hi_xy, _mm_unpackhi_pd(hi_xy, hi_xy)), v_dblmax);

  double dmin_z = (bmin[2] - half_z) - start_z;
  double dmax_z = (bmax[2] + half_z) - start_z;
  if (__builtin_expect(par_z, 0)) {
    if (dmin_z > 0.0 || 0.0 > dmax_z) return false;
  } else {
    __m128d z1 = _mm_set_sd(dmin_z * inv_z);
    __m128d z2 = _mm_set_sd(dmax_z * inv_z);
    te_v = _mm_max_sd(te_v, _mm_min_sd(z1, z2));
    tx_v = _mm_min_sd(tx_v, _mm_max_sd(z1, z2));
  }

  double t_enter = _mm_cvtsd_f64(te_v);
  double t_exit = _mm_cvtsd_f64(tx_v);
  if (t_enter > t_exit || t_enter > cur_len || t_exit < 0.0) return false;
  out_toi = t_enter;
  return true;
}

// Exact raycast slab test matching stock cvtpd2ps -> cvtps2pd VectorSelect float32 rounding.
inline __attribute__((always_inline)) bool sse2_slab_test_raycast(const double* bmin, const double* bmax,
                                                                  __m128d v_start_xy,
                                                                  __m128d v_inv_xy, __m128d v_pm_xy,
                                                                  __m128d v_zero, __m128d v_dblmax,
                                                                  double start_z, double inv_z, int par_z,
                                                                  double cur_len, double& out_toi) {
  __m128d dmin_xy = _mm_sub_pd(_mm_loadu_pd(bmin), v_start_xy);
  __m128d dmax_xy = _mm_sub_pd(_mm_loadu_pd(bmax), v_start_xy);

  __m128d pout_xy = _mm_and_pd(_mm_or_pd(_mm_cmpgt_pd(dmin_xy, v_zero), _mm_cmpgt_pd(v_zero, dmax_xy)), v_pm_xy);
  if (__builtin_expect(_mm_movemask_pd(pout_xy) != 0, 0)) return false;

  __m128d raw1_xy = _mm_cvtps_pd(_mm_cvtpd_ps(_mm_mul_pd(dmin_xy, v_inv_xy)));
  __m128d raw2_xy = _mm_cvtps_pd(_mm_cvtpd_ps(_mm_mul_pd(dmax_xy, v_inv_xy)));
  __m128d t1_xy = _mm_andnot_pd(v_pm_xy, raw1_xy);
  __m128d t2_xy = _mm_or_pd(_mm_andnot_pd(v_pm_xy, raw2_xy), _mm_and_pd(v_pm_xy, v_dblmax));

  __m128d lo_xy = _mm_min_pd(t1_xy, t2_xy);
  __m128d hi_xy = _mm_max_pd(t1_xy, t2_xy);

  __m128d te_v = _mm_max_sd(_mm_max_sd(lo_xy, _mm_unpackhi_pd(lo_xy, lo_xy)), v_zero);
  __m128d tx_v = _mm_min_sd(_mm_min_sd(hi_xy, _mm_unpackhi_pd(hi_xy, hi_xy)), v_dblmax);

  double dmin_z = bmin[2] - start_z;
  double dmax_z = bmax[2] - start_z;
  if (__builtin_expect(par_z, 0)) {
    if (dmin_z > 0.0 || 0.0 > dmax_z) return false;
  } else {
    __m128d z1 = _mm_set_sd(static_cast<double>(static_cast<float>(dmin_z * inv_z)));
    __m128d z2 = _mm_set_sd(static_cast<double>(static_cast<float>(dmax_z * inv_z)));
    te_v = _mm_max_sd(te_v, _mm_min_sd(z1, z2));
    tx_v = _mm_min_sd(tx_v, _mm_max_sd(z1, z2));
  }

  double t_enter = _mm_cvtsd_f64(te_v);
  double t_exit = _mm_cvtsd_f64(tx_v);
  if (t_enter > t_exit || t_enter > cur_len || t_exit < 0.0) return false;
  out_toi = t_enter;
  return true;
}

} // namespace chaos

// --- Cloth ---
struct FTriangleMeshView {
  const std::int32_t* elements;    // +0x00
  std::int32_t num_tris;           // +0x08
  std::int32_t max_tris;           // +0x0c
  const void* point_to_tri_map;    // +0x10
  std::uint8_t pad0[0x128];
  std::int32_t m_start_idx;        // +0x140
  std::int32_t m_num_indices;      // +0x144
};
static_assert(offsetof(FTriangleMeshView, point_to_tri_map) == 0x10);
static_assert(offsetof(FTriangleMeshView, m_start_idx) == 0x140);
static_assert(offsetof(FTriangleMeshView, m_num_indices) == 0x144);

} // namespace ep::ue
