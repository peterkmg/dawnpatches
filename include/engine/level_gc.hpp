#pragma once
#include "engine/core.hpp"

namespace ep::ue {

struct UObjectHeader {
  void* vtable;
  std::uint32_t flags;
  std::int32_t index;
  void* object_class;
  std::uint64_t name;
  UObjectHeader* outer;
};
static_assert(sizeof(UObjectHeader) == 0x28);
static_assert(offsetof(UObjectHeader, name) == 0x18);

struct RetiredPackage {
  UObjectHeader object;
  std::uint32_t state;
  std::uint32_t package_flags;
};
static_assert(offsetof(RetiredPackage, package_flags) == 0x2c);

struct PackageSlot {
  RetiredPackage* package;
  std::int32_t hash_next, hash_index;
};
static_assert(sizeof(PackageSlot) == 0x10);

struct ObjectItem {
  void* object;
  volatile std::uint32_t flags;
  std::int32_t cluster, serial, refs;
};
static_assert(sizeof(ObjectItem) == 0x18);

struct ObjectChunks {
  ObjectItem** chunks;
  ObjectItem* preallocated;
  std::int32_t capacity, count, max_chunks, num_chunks;

  const ObjectItem* lookup(const UObjectHeader& object) const {
    const auto index = object.index;
    if (index < 0 || index >= count || !chunks || (index >> 16) >= num_chunks) return nullptr;
    auto* chunk = chunks[index >> 16];
    if (!chunk) return nullptr;
    auto* item = chunk + (index & 0xffff);
    return item->object == &object ? item : nullptr;
  }
};
static_assert(offsetof(ObjectChunks, count) == 0x14);

struct StreamingContext {
  std::byte pad[0x2c0];
  UObjectHeader* world;
};
struct StreamingEngine {
  std::byte pad[0x10f0];
  TArray<StreamingContext*> contexts;
};
static_assert(offsetof(StreamingContext, world) == 0x2c0);
static_assert(offsetof(StreamingEngine, contexts) == 0x10f0);

inline bool can_retire(const RetiredPackage& package, std::uint32_t internal, const StreamingEngine* engine) {
  constexpr unsigned garbage = 1u << 21;
  constexpr unsigned async = (1u << 22) | (1u << 26) | (1u << 27);
  constexpr unsigned rooted = 1u << 30;
  constexpr unsigned mirrored = 0x40000000, transient = 0x40;
  const auto& obj = package.object;
  if ((internal & (garbage | async | rooted)) != garbage ||
      (obj.flags & (mirrored | transient)) != mirrored || obj.outer || !obj.name) return false;

  // Mirror the world-context walk at entry. A persistent world can share
  // PKG_ContainsMap with a streamed level, so check the active package by identity.
  if (!engine) return false;
  const auto& contexts = engine->contexts;
  if (contexts.empty() || contexts.num > contexts.max) return false;
  for (int i = 0; i < contexts.num; ++i) {
    if (!contexts.data[i]) return false;
    const auto* world = contexts.data[i]->world;
    if (world && world->outer == &obj) return false;
  }
  return true;
}

} // namespace ep::ue
