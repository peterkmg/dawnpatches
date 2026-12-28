#pragma once
#include "engine/core.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ep::ue {

// FPrecacheComputePipelineCache layout verified on CL 276474 (GOG & Steam 1.2.1).
struct FPrecacheComputePipelineCacheRaw {
  std::byte pad_00[0x28];
  std::int32_t elements_num;      // +0x28: TSet/TMap Elements.Data.Num
  std::byte pad_2c[0x28];
  std::int32_t num_free_indices;  // +0x54: TSparseArray NumFreeIndices
};
static_assert(std::is_standard_layout_v<FPrecacheComputePipelineCacheRaw>);
static_assert(offsetof(FPrecacheComputePipelineCacheRaw, elements_num) == 0x28);
static_assert(offsetof(FPrecacheComputePipelineCacheRaw, num_free_indices) == 0x54);

// FDistanceFieldSceneData asset entry (stride 0xe8) and scene container (+0x158).
struct FDistanceFieldAssetStateRaw {
  std::byte pad_00[0xd8];
  std::int32_t resident_mips;     // +0xd8
  std::byte pad_dc[0x0c];
};
static_assert(std::is_standard_layout_v<FDistanceFieldAssetStateRaw>);
static_assert(sizeof(FDistanceFieldAssetStateRaw) == 0xe8);
static_assert(offsetof(FDistanceFieldAssetStateRaw, resident_mips) == 0xd8);

struct FDistanceFieldSceneDataRaw {
  std::byte pad_00[0x158];
  FDistanceFieldAssetStateRaw* assets; // +0x158
  std::int32_t asset_count;            // +0x160
  std::int32_t asset_capacity;         // +0x164
  std::uint32_t inline_valid_bits[4];  // +0x168
  std::uint32_t* external_valid_bits;  // +0x178

  const std::uint32_t* valid_bits() const {
    return external_valid_bits ? external_valid_bits : inline_valid_bits;
  }
};
static_assert(std::is_standard_layout_v<FDistanceFieldSceneDataRaw>);
static_assert(offsetof(FDistanceFieldSceneDataRaw, assets) == 0x158);
static_assert(offsetof(FDistanceFieldSceneDataRaw, asset_count) == 0x160);
static_assert(offsetof(FDistanceFieldSceneDataRaw, inline_valid_bits) == 0x168);
static_assert(offsetof(FDistanceFieldSceneDataRaw, external_valid_bits) == 0x178);

// FReferenceBatchContext layout inside UE 5.5.4 GC DrainUnvalidatedFull.
struct FGCReferenceBatchContextRaw {
  std::byte pad_00[0x08];
  std::uintptr_t permanent_pool_base; // +0x08
  std::uintptr_t permanent_pool_size; // +0x10
  std::byte pad_18[0x3a8];
  std::uint32_t unvalidated_count;    // +0x3c0
  std::uint32_t pad_3c4;
  std::uintptr_t* unvalidated_slots[32]; // +0x3c8
  std::byte pad_4c8[0x38];
  std::uint32_t validated_count;      // +0x500
  std::uint32_t pad_504;
  std::uintptr_t validated_pairs[1024 * 2]; // +0x508: (object, slot_ptr)
};
static_assert(std::is_standard_layout_v<FGCReferenceBatchContextRaw>);
static_assert(offsetof(FGCReferenceBatchContextRaw, permanent_pool_base) == 0x08);
static_assert(offsetof(FGCReferenceBatchContextRaw, permanent_pool_size) == 0x10);
static_assert(offsetof(FGCReferenceBatchContextRaw, unvalidated_count) == 0x3c0);
static_assert(offsetof(FGCReferenceBatchContextRaw, unvalidated_slots) == 0x3c8);
static_assert(offsetof(FGCReferenceBatchContextRaw, validated_count) == 0x500);
static_assert(offsetof(FGCReferenceBatchContextRaw, validated_pairs) == 0x508);

} // namespace ep::ue
