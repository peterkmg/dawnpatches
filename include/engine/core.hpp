#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ep::ue {

// Standard Unreal Engine 5.5.4 core containers and math layouts verified against Dawnwalker CL 276474.

template <typename T>
struct TArray {
  T* data;
  std::int32_t num;
  std::int32_t max;

  bool empty() const { return num <= 0 || data == nullptr; }
};
static_assert(std::is_standard_layout_v<TArray<void*>>);
static_assert(sizeof(TArray<void*>) == 16);
static_assert(offsetof(TArray<void*>, data) == 0x00);
static_assert(offsetof(TArray<void*>, num) == 0x08);
static_assert(offsetof(TArray<void*>, max) == 0x0c);

struct FVector3f {
  float x, y, z;
};
static_assert(sizeof(FVector3f) == 12);

struct FVector3d {
  double x, y, z;
};
static_assert(sizeof(FVector3d) == 24);

struct FVector4d {
  double x, y, z, w;
};
static_assert(sizeof(FVector4d) == 32);

struct alignas(16) FQuat4d {
  double x, y, z, w;
};
static_assert(sizeof(FQuat4d) == 32);

struct alignas(16) FTransform3d {
  FQuat4d rotation;      // +0x00
  FVector3d translation; // +0x20
  double pad0;           // +0x38
  FVector3d scale3d;     // +0x40
  double pad1;           // +0x58
};
static_assert(std::is_standard_layout_v<FTransform3d>);
static_assert(sizeof(FTransform3d) == 0x60);
static_assert(offsetof(FTransform3d, translation) == 0x20);
static_assert(offsetof(FTransform3d, scale3d) == 0x40);

struct FMatrix44f {
  float m[4][4];
};
static_assert(sizeof(FMatrix44f) == 0x40);

struct FBox3d {
  FVector3d min;
  FVector3d max;
  std::uint8_t is_valid;
  std::uint8_t pad[7];
};
static_assert(sizeof(FBox3d) == 0x38);
static_assert(offsetof(FBox3d, max) == 0x18);
static_assert(offsetof(FBox3d, is_valid) == 0x30);

struct FBitArrayInline4 {
  std::uint32_t inline_words[4]; // +0x00
  std::uint32_t* secondary_data; // +0x10
  std::int32_t num_bits;         // +0x18
  std::int32_t max_bits;         // +0x1c

  const std::uint32_t* words() const {
    return secondary_data ? secondary_data : inline_words;
  }
};
static_assert(std::is_standard_layout_v<FBitArrayInline4>);
static_assert(sizeof(FBitArrayInline4) == 0x20);
static_assert(offsetof(FBitArrayInline4, secondary_data) == 0x10);
static_assert(offsetof(FBitArrayInline4, num_bits) == 0x18);

struct FBitArrayHeader {
  std::uint32_t* data;   // +0x00 (when external) or inline at same offset in TSparseArray
  std::uint32_t inline_words[4];
};

// TSparseArray allocation flags at +0x10 inside TSparseArray (TArray Data at +0x00, FBitArray at +0x10)
struct TSparseArrayRaw {
  void* data;                     // +0x00
  std::int32_t num_allocated;     // +0x08
  std::int32_t max_allocated;     // +0x0c
  FBitArrayInline4 alloc_flags;   // +0x10
  std::int32_t first_free_index;  // +0x30
  std::int32_t num_free_indices;  // +0x34

  std::int32_t live_count() const { return num_allocated - num_free_indices; }
};
static_assert(std::is_standard_layout_v<TSparseArrayRaw>);
static_assert(offsetof(TSparseArrayRaw, alloc_flags) == 0x10);
static_assert(offsetof(TSparseArrayRaw, num_free_indices) == 0x34);

} // namespace ep::ue
