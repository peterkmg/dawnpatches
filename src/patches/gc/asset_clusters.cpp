#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>

namespace ep::patches {

namespace {
constexpr std::string_view kPatCanCreate =
    "33 C0 39 05 ?? ?? ?? ?? 75 01 C3 38 05 ?? ?? ?? ?? 75 F7 E9";
constexpr std::string_view kPatInlAsset =
    "45 33 E4 44 38 25 ?? ?? ?? ?? 75 46 44 39 25 ?? ?? ?? ?? 74 3D "
    "44 39 25 ?? ?? ?? ?? 74 34 44 38 25 ?? ?? ?? ?? 75 2B";
constexpr std::string_view kPatLvlCreate =
    "48 8B EC 48 83 EC 40 83 3D ?? ?? ?? ?? 00 48 8B F9 0F 85 ?? ?? ?? ?? 48 8B 5C 24 60";
constexpr std::string_view kPatLvlAro =
    "83 3D ?? ?? ?? ?? 00 74 18 8A 81 42 02 00 00 24 60 3C 60 75 0C "
    "48 8B 02 48 8D 91 B0 00 00 00 EB 0A 48 8B 02 48 8D 91 A0 00 00 00";

AtomicPatch8 g_patches[4]{};
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patches[0].block_addr != 0;
  g_prepared = true;

  std::uintptr_t p_can = find_unique("GCAssetClusters", kPatCanCreate);
  std::uintptr_t p_inl = find_unique("GCAssetClusters", kPatInlAsset);
  std::uintptr_t p_lcr = find_unique("GCAssetClusters", kPatLvlCreate);
  std::uintptr_t p_aro = find_unique("GCAssetClusters", kPatLvlAro);
  if (!p_can || !p_inl || !p_lcr || !p_aro) return false;

  std::uintptr_t g_asset1 = rel32_target(p_can + 4);
  std::uintptr_t g_asset2 = rel32_target(p_inl + 24);
  std::uintptr_t g_actor1 = rel32_target(p_lcr + 9) + 1;
  std::uintptr_t g_actor2 = rel32_target(p_aro + 2) + 1;
  if (g_asset1 != g_asset2 || g_actor1 != g_actor2 || (g_asset1 & 3u) != 0 || (g_actor1 & 3u) != 0) {
    log_msg("GCAssetClusters", "clustering global mismatch");
    return false;
  }

  constexpr std::uint8_t kRep0[2] = {0xEB, 0x01};
  constexpr std::uint8_t kRep1[2] = {0x90, 0x90};
  constexpr std::uint8_t kRep2[1] = {0xFF};
  constexpr std::uint8_t kRep3[2] = {0x90, 0x90};
  if (!prepare_inline8(p_can + 8, kRep0, g_patches[0]) ||
      !prepare_inline8(p_inl + 28, kRep1, g_patches[1]) ||
      !prepare_inline8(p_lcr + 13, kRep2, g_patches[2]) ||
      !prepare_inline8(p_aro + 7, kRep3, g_patches[3])) {
    log_msg("GCAssetClusters", "patch alignment check failed");
    return false;
  }
  return true;
}

int set_gc_asset_clusters(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    // Enable AddReferencedObjects first, then cluster creation sites
    if (!tx.apply("GCAssetClusters", g_patches[3]) ||
        !tx.apply("GCAssetClusters", g_patches[2]) ||
        !tx.apply("GCAssetClusters", g_patches[1]) ||
        !tx.apply("GCAssetClusters", g_patches[0])) {
      return 0;
    }
    tx.commit();
    return 1;
  }
  bool ok0 = restore_patch8("GCAssetClusters", g_patches[0]);
  bool ok1 = restore_patch8("GCAssetClusters", g_patches[1]);
  bool ok2 = restore_patch8("GCAssetClusters", g_patches[2]);
  bool ok3 = restore_patch8("GCAssetClusters", g_patches[3]);
  return (ok0 && ok1 && ok2 && ok3) ? 0 : 1;
}

Patch g_gc_clust_patch{
    PatchMeta{
        .key = "GCAssetClusters",
        .subsystem = "gc",
        .summary = "Enable UE native GC clustering for cooked assets and static level actors",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Tradeoff,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_gc_asset_clusters,
    nullptr,
    nullptr,
};

} // namespace

void register_gc_asset_clusters() { register_patch(&g_gc_clust_patch); }

} // namespace ep::patches
