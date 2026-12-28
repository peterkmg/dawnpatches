// AkSwitchAsyncPreload:
// UCinematicSubsystem holds a TMap<FName, TSoftObjectPtr<UAkSwitchValue>> at +0x470 (combat/crowd
// voice grunt switches). Crowd NPC BeginPlay looks up an entry and calls LoadSynchronous() on a
// stack copy, which invokes FSoftObjectPath::TryLoad -> StaticLoadObject -> FlushAsyncLoading()
// on the GameThread whenever a switch asset is not yet in memory (measured 31-45 ms single-frame
// freezes on village1).
//
// This patch hooks GetSubsystem<UCinematicSubsystem>(World) with a single aligned 5-byte jmp
// replacing the single 5-byte prologue instruction `mov [rsp+8], rbx`. When a populated
// UCinematicSubsystem+0x470 map is observed on UE's initialized GameThread (verified via
// GIsGameThreadIdInitialized and GGameThreadId), unseen valid FSoftObjectPaths in the map are
// queued asynchronously via UAssetManager::Get()->StreamableManager.RequestAsyncLoadInternal with
// patch-owned TSharedPtr<FStreamableHandle> retention (bManageActiveHandle = false).
//
// Trade-off: preloading invokes UAkSwitchValue::PostLoad and its Wwise switch resource loading
// earlier (at world load instead of lazily on first crowd NPC spawn) and retains those handles
// until world transition or live disable, so this patch is [Optional] and OFF by default.

#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace ep::patches {
namespace {

constexpr const char* kTag = "AkSwitchAsyncPreload";

constexpr std::uintptr_t kSwitchMapOffset = 0x470;
constexpr std::size_t kMapElemStride = 0x38;       // 8B key + 40B TSoftObjectPtr + 8B hash chain
constexpr std::size_t kSoftPathInElem = 0x10;      // +0x08 TSoftObjectPtr, +0x10 FSoftObjectPath
constexpr std::uintptr_t kAssetManagerOffset = 0x338;
constexpr std::uintptr_t kStreamableMgrOffset = 0x1e8;
constexpr std::int32_t kMaxMapEntries = 1024;
constexpr std::size_t kMaxSeenKeys = 512;
constexpr std::size_t kMaxHandles = 64;

// 1. GetSubsystem<UCinematicSubsystem>(UWorld*) prologue + StaticClass call
constexpr std::string_view kPatGetSubsystem =
    "48 89 5C 24 08 57 48 83 EC 20 48 8D B9 60 08 00 00 E8 ?? ?? ?? ?? 80 3D ?? ?? ?? ?? 00 48 8B D8";

// 2. UAssetManager::Get() -> extracts GEngine pointer safely without calling check(CurrentManager)
constexpr std::string_view kPatAssetManagerGet =
    "48 83 EC 28 48 8B 05 ?? ?? ?? ?? 48 8B 80 38 03 00 00 48 85 C0 0F 84 ?? ?? ?? ?? 48 83 C4 28 C3";

// 3. FStreamableManager::RequestAsyncLoadInternal (and extracts FMemory::Malloc helper from call at +0x44)
constexpr std::string_view kPatRequestAsyncLoad =
    "40 55 53 56 57 41 54 41 55 41 56 41 57 48 8D 6C 24 D8 48 81 EC 28 01 00 00 "
    "48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 10 4C 8B BD A8 00 00 00 4C 8B E9 48 89 4C 24 30 "
    "4D 8B F1 B9 B0 00 00 00 49 8B F0 4C 8B E2 E8 ?? ?? ?? ??";

// 4. FMemory::Free
constexpr std::string_view kPatFMemoryFree =
    "48 85 C9 0F 84 ?? ?? ?? ?? 4C 8B DC 57 48 83 EC 60 49 89 73 E8 48 8B F9 "
    "48 8B 35 ?? ?? ?? ?? 48 85 F6 0F 84 ?? ?? ?? ?? 48 8B 06 4C 8B 40 48";

// 5. UE GameThread ID initialization sequence -> extracts GIsGameThreadIdInitialized (+10) & GGameThreadId (+16)
constexpr std::string_view kPatGameThreadIdInit =
    "48 8D 0D ?? ?? ?? ?? 40 88 35 ?? ?? ?? ?? 89 05 ?? ?? ?? ?? E8 ?? ?? ?? ?? "
    "45 33 C0 44 88 7C 24 32 49 8B D6";

// Expected prologue of UE's 1-arg FMemory::Malloc helper (passes 16B alignment internally).
constexpr std::uint8_t kMallocHelperPrologue[23] = {
    0x48, 0x89, 0x5c, 0x24, 0x18, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55,
    0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xec, 0x30, 0x4c, 0x8b, 0x3d,
};

struct FStringPod {
  void* data = nullptr;
  std::int32_t num = 0;
  std::int32_t max = 0;
};
static_assert(sizeof(FStringPod) == 16);

struct FSoftObjectPathPod {
  std::uint64_t package_name = 0; // FName
  std::uint64_t asset_name = 0;   // FName
  FStringPod sub_path{};
};
static_assert(sizeof(FSoftObjectPathPod) == 32);

struct TArraySoftPathPod {
  FSoftObjectPathPod* data = nullptr;
  std::int32_t num = 0;
  std::int32_t max = 0;
};
static_assert(sizeof(TArraySoftPathPod) == 16);

struct FStreamableDelegatePod {
  std::uint64_t words[4]{};
};

struct FReferenceControllerBase {
  void** vtable;
  volatile LONG shared_refs; // +0x08
  volatile LONG weak_refs;   // +0x0c
};

struct TSharedPtrPod {
  void* object = nullptr;
  FReferenceControllerBase* ref_ctrl = nullptr;
};

struct TSparseArrayMapHeader {
  std::uint8_t* data;            // +0x00
  std::int32_t num;              // +0x08
  std::int32_t max;              // +0x0c
  std::uint32_t inline_bits[4];  // +0x10 (TBitArray InlineData)
  std::uint32_t* secondary_bits; // +0x20 (TBitArray SecondaryData)
  std::int32_t num_bits;         // +0x28
  std::int32_t max_bits;         // +0x2c
  std::int32_t first_free;       // +0x30
  std::int32_t num_free;         // +0x34
};
static_assert(offsetof(TSparseArrayMapHeader, num) == 0x08);
static_assert(offsetof(TSparseArrayMapHeader, secondary_bits) == 0x20);
static_assert(offsetof(TSparseArrayMapHeader, num_bits) == 0x28);
static_assert(offsetof(TSparseArrayMapHeader, num_free) == 0x34);

struct SeenKey {
  std::uint64_t pkg = 0;
  std::uint64_t asset = 0;
};

using FnGetSub = void* (*)(void*);
using FnMalloc = void* (*)(std::size_t);
using FnFree = void (*)(void*);
using FnRequestAsyncLoad = void (*)(void* streamable_mgr, TSharedPtrPod* out_handle,
                                    TArraySoftPathPod* targets, FStreamableDelegatePod* deleg,
                                    std::int32_t priority, std::uint8_t manage_active,
                                    std::uint8_t start_stalled, FStringPod* debug_name);

FnGetSub g_orig_get_sub = nullptr;
void** g_engine_ptr = nullptr;
FnRequestAsyncLoad g_req_async = nullptr;
FnMalloc g_fmalloc = nullptr;
FnFree g_ffree = nullptr;
const volatile std::uint8_t* g_game_tid_init = nullptr;
const volatile std::uint32_t* g_game_tid = nullptr;

AtomicPatch8 g_patch_entry{};
bool g_prepared = false;
std::atomic<bool> g_enabled{false};
std::atomic<bool> g_pending_release{false};
std::atomic<void*> g_last_sub{nullptr};
std::atomic<std::size_t> g_handle_count{0};

SRWLOCK g_lock = SRWLOCK_INIT;
SeenKey g_seen[kMaxSeenKeys]{};
std::size_t g_seen_count = 0;
TSharedPtrPod g_handles[kMaxHandles]{};

std::atomic<std::uint64_t> g_preload_batches{0};
std::atomic<std::uint64_t> g_preload_assets{0};
std::atomic<std::uint64_t> g_released_handles{0};

thread_local bool t_in_preload = false;

bool is_in_image_rdata(std::uintptr_t va, std::size_t len) {
  const auto& img = target_image();
  return va >= img.rdata.base && va + len <= img.rdata.base + img.rdata.size;
}

bool is_in_image(std::uintptr_t va, std::size_t len) {
  const auto& img = target_image();
  return va >= img.base && va + len <= img.base + img.size_of_image;
}

bool is_on_ue_game_thread() {
  if (!g_game_tid_init || !g_game_tid) return false;
  if (*g_game_tid_init == 0) return false;
  std::uint32_t gt = *g_game_tid;
  return gt != 0 && GetCurrentThreadId() == gt;
}

bool verify_cinematic_static_class(std::uintptr_t fn_addr) {
  const auto& img = target_image();
  if (fn_addr < img.text.base || fn_addr + 0x100 > img.text.base + img.text.size) return false;

  static constexpr wchar_t kName[] = L"CinematicSubsystem";
  constexpr std::size_t kNameBytes = sizeof(kName); // includes NUL (38 bytes)
  bool found_name = false;
  bool found_size = false;

  const auto* bytes = reinterpret_cast<const std::uint8_t*>(fn_addr);
  for (std::size_t i = 0; i + 8 <= 0x100; ++i) {
    // lea rdx, [rip+disp32]: 48 8D 15 disp32
    if (bytes[i] == 0x48 && bytes[i + 1] == 0x8d && bytes[i + 2] == 0x15) {
      std::uintptr_t str_va = rel32_target(fn_addr + i + 3);
      if (is_in_image_rdata(str_va, kNameBytes) &&
          std::memcmp(reinterpret_cast<const void*>(str_va), kName, kNameBytes) == 0) {
        found_name = true;
      }
    }
    // mov dword ptr [rsp+0x20], 0x5d8: C7 44 24 20 D8 05 00 00
    if (bytes[i] == 0xc7 && bytes[i + 1] == 0x44 && bytes[i + 2] == 0x24 && bytes[i + 3] == 0x20 &&
        bytes[i + 4] == 0xd8 && bytes[i + 5] == 0x05 && bytes[i + 6] == 0x00 && bytes[i + 7] == 0x00) {
      found_size = true;
    }
  }
  return found_name && found_size;
}

void release_shared_ptr(TSharedPtrPod& sp) {
  FReferenceControllerBase* ctrl = sp.ref_ctrl;
  sp.object = nullptr;
  sp.ref_ctrl = nullptr;
  if (!ctrl) return;
  if (InterlockedDecrement(&ctrl->shared_refs) == 0) {
    using FnDestroyObj = void (*)(void*);
    reinterpret_cast<FnDestroyObj>(ctrl->vtable[0])(ctrl);
    if (InterlockedDecrement(&ctrl->weak_refs) == 0) {
      using FnDestroySelf = void (*)(void*, std::int32_t);
      reinterpret_cast<FnDestroySelf>(ctrl->vtable[1])(ctrl, 1);
    }
  }
}

void release_retained_handles_on_gt() {
  TSharedPtrPod local[kMaxHandles]{};
  std::size_t count = 0;

  AcquireSRWLockExclusive(&g_lock);
  count = g_handle_count.load(std::memory_order_relaxed);
  if (count > kMaxHandles) count = kMaxHandles;
  for (std::size_t i = 0; i < count; ++i) {
    local[i] = g_handles[i];
    g_handles[i] = {};
  }
  g_handle_count.store(0, std::memory_order_release);
  g_seen_count = 0;
  g_last_sub.store(nullptr, std::memory_order_release);
  g_pending_release.store(false, std::memory_order_release);
  ReleaseSRWLockExclusive(&g_lock);

  for (std::size_t i = 0; i < count; ++i) {
    release_shared_ptr(local[i]);
  }
  if (count > 0) {
    g_released_handles.fetch_add(count, std::memory_order_relaxed);
    log_msg(kTag, "released %zu retained preload handle(s) on GameThread", count);
  }
}

bool is_seen_locked(std::uint64_t pkg, std::uint64_t asset) {
  for (std::size_t i = 0; i < g_seen_count; ++i) {
    if (g_seen[i].pkg == pkg && g_seen[i].asset == asset) return true;
  }
  return false;
}

void maybe_preload(void* sub) {
  if (t_in_preload) return;
  if (!is_on_ue_game_thread()) return;

  t_in_preload = true;

  if (g_pending_release.load(std::memory_order_acquire)) {
    release_retained_handles_on_gt();
    if (!g_enabled.load(std::memory_order_acquire)) {
      t_in_preload = false;
      return;
    }
  }

  // On world transition (new UCinematicSubsystem instance), release prior world's handles and cache.
  void* prev_sub = g_last_sub.load(std::memory_order_acquire);
  if (prev_sub != nullptr && prev_sub != sub) {
    release_retained_handles_on_gt();
  }

  if (!g_enabled.load(std::memory_order_acquire)) {
    t_in_preload = false;
    return;
  }

  AcquireSRWLockExclusive(&g_lock);

  if (g_handle_count.load(std::memory_order_relaxed) >= kMaxHandles) {
    ReleaseSRWLockExclusive(&g_lock);
    t_in_preload = false;
    return;
  }

  void* engine = g_engine_ptr ? *g_engine_ptr : nullptr;
  void* asset_mgr = engine
                        ? *reinterpret_cast<void**>(reinterpret_cast<std::uintptr_t>(engine) + kAssetManagerOffset)
                        : nullptr;
  if (!asset_mgr) {
    ReleaseSRWLockExclusive(&g_lock);
    t_in_preload = false;
    return;
  }

  const auto* map = reinterpret_cast<const TSparseArrayMapHeader*>(
      reinterpret_cast<std::uintptr_t>(sub) + kSwitchMapOffset);
  if (!map->data || map->num <= 0 || map->num > kMaxMapEntries ||
      map->max < map->num || map->max > kMaxMapEntries ||
      map->num_free < 0 || map->num_free > map->num ||
      map->num_bits < map->num || map->num_bits > kMaxMapEntries ||
      map->max_bits < map->num_bits) {
    ReleaseSRWLockExclusive(&g_lock);
    t_in_preload = false;
    return;
  }

  const std::uint32_t* bits = map->secondary_bits ? map->secondary_bits : map->inline_bits;

  // Gather unseen valid top-level FSoftObjectPath entries.
  FSoftObjectPathPod pending[kMaxSeenKeys]{};
  std::int32_t pending_count = 0;

  for (std::int32_t i = 0; i < map->num && pending_count < static_cast<std::int32_t>(kMaxSeenKeys); ++i) {
    if (((bits[i >> 5] >> (i & 31)) & 1u) == 0) continue;
    const auto* path = reinterpret_cast<const FSoftObjectPathPod*>(
        map->data + static_cast<std::size_t>(i) * kMapElemStride + kSoftPathInElem);
    if (path->package_name == 0 || path->asset_name == 0) continue;
    if (path->sub_path.data != nullptr || path->sub_path.num != 0) continue;
    if (is_seen_locked(path->package_name, path->asset_name)) continue;

    bool dup = false;
    for (std::int32_t j = 0; j < pending_count; ++j) {
      if (pending[j].package_name == path->package_name && pending[j].asset_name == path->asset_name) {
        dup = true;
        break;
      }
    }
    if (dup) continue;

    pending[pending_count].package_name = path->package_name;
    pending[pending_count].asset_name = path->asset_name;
    pending[pending_count].sub_path = {};
    ++pending_count;
  }

  if (pending_count == 0) {
    ReleaseSRWLockExclusive(&g_lock);
    t_in_preload = false;
    return;
  }

  ReleaseSRWLockExclusive(&g_lock);

  // Re-check enabled right before issuing allocation/request.
  if (!g_enabled.load(std::memory_order_acquire)) {
    t_in_preload = false;
    return;
  }

  auto* ue_buf = static_cast<FSoftObjectPathPod*>(
      g_fmalloc(static_cast<std::size_t>(pending_count) * sizeof(FSoftObjectPathPod)));
  if (!ue_buf) {
    t_in_preload = false;
    return;
  }
  std::memcpy(ue_buf, pending, static_cast<std::size_t>(pending_count) * sizeof(FSoftObjectPathPod));

  TArraySoftPathPod arr{ue_buf, pending_count, pending_count};
  FStreamableDelegatePod deleg{};
  FStringPod dbg{};
  TSharedPtrPod handle{};
  void* streamable_mgr = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(asset_mgr) + kStreamableMgrOffset);

  g_req_async(streamable_mgr, &handle, &arr, &deleg,
              0 /*DefaultAsyncLoadPriority*/,
              0 /*bManageActiveHandle=false; patch owns handle*/,
              0 /*bStartStalled*/,
              &dbg);

  if (arr.data != nullptr) {
    g_ffree(arr.data);
  }

  // Only retain handle and mark keys seen if the request succeeded AND patch is still enabled.
  bool stored = false;
  if (handle.object != nullptr && handle.ref_ctrl != nullptr &&
      g_enabled.load(std::memory_order_acquire) &&
      !g_pending_release.load(std::memory_order_acquire)) {
    AcquireSRWLockExclusive(&g_lock);
    std::size_t idx = g_handle_count.load(std::memory_order_relaxed);
    if (idx < kMaxHandles && g_enabled.load(std::memory_order_acquire) &&
        !g_pending_release.load(std::memory_order_acquire)) {
      g_handles[idx] = handle;
      handle = {};
      g_handle_count.store(idx + 1, std::memory_order_release);
      for (std::int32_t i = 0; i < pending_count && g_seen_count < kMaxSeenKeys; ++i) {
        if (!is_seen_locked(pending[i].package_name, pending[i].asset_name)) {
          g_seen[g_seen_count++] = {pending[i].package_name, pending[i].asset_name};
        }
      }
      g_last_sub.store(sub, std::memory_order_release);
      stored = true;
    }
    ReleaseSRWLockExclusive(&g_lock);
  }

  if (!stored) {
    release_shared_ptr(handle);
    t_in_preload = false;
    return;
  }

  g_preload_batches.fetch_add(1, std::memory_order_relaxed);
  g_preload_assets.fetch_add(static_cast<std::uint64_t>(pending_count), std::memory_order_relaxed);
  log_msg(kTag, "queued async preload of %d UAkSwitchValue asset(s) from UCinematicSubsystem=%p",
          pending_count, sub);

  t_in_preload = false;
}

void* hook_get_cinematic_sub(void* world) {
  void* sub = g_orig_get_sub(world);
  if (t_in_preload || !is_on_ue_game_thread()) return sub;
  if (g_pending_release.load(std::memory_order_acquire)) {
    t_in_preload = true;
    release_retained_handles_on_gt();
    t_in_preload = false;
    return sub;
  }
  if (sub && g_enabled.load(std::memory_order_acquire)) {
    // Fast path: once this subsystem's map was preloaded and count hasn't grown, skip lock.
    void* last = g_last_sub.load(std::memory_order_acquire);
    if (sub != last) {
      maybe_preload(sub);
    } else {
      const auto* map = reinterpret_cast<const TSparseArrayMapHeader*>(
          reinterpret_cast<std::uintptr_t>(sub) + kSwitchMapOffset);
      if (map->num > 0 && static_cast<std::size_t>(map->num) > g_seen_count) {
        maybe_preload(sub);
      }
    }
  }
  return sub;
}

bool prepare() {
  if (g_prepared) return true;

  constexpr std::size_t kMaxCands = 512;
  std::uintptr_t cands[kMaxCands]{};
  std::size_t n = find_all(kPatGetSubsystem, cands, kMaxCands);
  if (n > kMaxCands) {
    log_msg(kTag, "GetSubsystem candidate overflow (%zu > %zu)", n, kMaxCands);
    return false;
  }
  std::uintptr_t get_sub = 0;
  std::size_t matched = 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::uintptr_t sc = rel32_target(cands[i] + 0x12);
    if (verify_cinematic_static_class(sc)) {
      get_sub = cands[i];
      ++matched;
    }
  }
  if (matched != 1 || !get_sub) {
    log_msg(kTag, "GetSubsystem<UCinematicSubsystem> unique match failed (matched=%zu of %zu)", matched, n);
    return false;
  }
  // Must be aligned so single 5-byte `mov [rsp+8], rbx` fits inside one aligned 8-byte CAS block.
  if ((get_sub & 7ULL) > 3) {
    log_msg(kTag, "GetSubsystem<UCinematicSubsystem> misaligned (%p)", reinterpret_cast<void*>(get_sub));
    return false;
  }

  std::uintptr_t am_get = find_unique(kTag, kPatAssetManagerGet);
  std::uintptr_t ral = find_unique(kTag, kPatRequestAsyncLoad);
  std::uintptr_t ffree = find_unique(kTag, kPatFMemoryFree);
  std::uintptr_t gt_init_site = find_unique(kTag, kPatGameThreadIdInit);
  if (!am_get || !ral || !ffree || !gt_init_site) return false;

  // Verify E8 call to UE's 1-arg FMemory::Malloc helper at ral + 0x44 and check its prologue bytes.
  if (*reinterpret_cast<const std::uint8_t*>(ral + 0x44) != 0xe8) {
    log_msg(kTag, "RequestAsyncLoadInternal +0x44 is not E8 call");
    return false;
  }
  std::uintptr_t fmalloc = rel32_target(ral + 0x45);
  const auto& img = target_image();
  if (fmalloc < img.text.base || fmalloc + sizeof(kMallocHelperPrologue) > img.text.base + img.text.size) {
    return false;
  }
  if (std::memcmp(reinterpret_cast<const void*>(fmalloc), kMallocHelperPrologue,
                  sizeof(kMallocHelperPrologue)) != 0) {
    log_msg(kTag, "FMemory::Malloc helper prologue mismatch at %p", reinterpret_cast<void*>(fmalloc));
    return false;
  }

  std::uintptr_t engine_ptr_va = rel32_target(am_get + 7);
  if (!is_in_image(engine_ptr_va, 8) || (engine_ptr_va & 7ULL) != 0) return false;

  std::uintptr_t gt_init_va = rel32_target(gt_init_site + 10);
  std::uintptr_t gt_tid_va = rel32_target(gt_init_site + 16);
  if (!is_in_image(gt_init_va, 1) || !is_in_image(gt_tid_va, 4) || (gt_tid_va & 3ULL) != 0) {
    log_msg(kTag, "GGameThreadId global validation failed");
    return false;
  }

  // Build orig_stub: executes the displaced 5-byte `mov [rsp+8], rbx`, then jumps to get_sub + 5.
  std::uint8_t orig_stub[19]{
      0x48, 0x89, 0x5c, 0x24, 0x08, // mov [rsp+8], rbx
      0xff, 0x25, 0x00, 0x00, 0x00, 0x00,
      0, 0, 0, 0, 0, 0, 0, 0,
  };
  std::uintptr_t resume_va = get_sub + 5;
  std::memcpy(orig_stub + 11, &resume_va, 8);
  void* orig_cave = NearCodeSlab::emit(kTag, get_sub, orig_stub);
  if (!orig_cave) return false;

  // Build entry_tramp: jumps to hook_get_cinematic_sub (within +-1 GiB of get_sub for rel32 jmp5).
  std::uint8_t tramp[14]{
      0xff, 0x25, 0x00, 0x00, 0x00, 0x00,
      0, 0, 0, 0, 0, 0, 0, 0,
  };
  std::uintptr_t hook_va = reinterpret_cast<std::uintptr_t>(&hook_get_cinematic_sub);
  std::memcpy(tramp + 6, &hook_va, 8);
  void* tramp_cave = NearCodeSlab::emit(kTag, get_sub, tramp);
  if (!tramp_cave) return false;

  if (!prepare_jmp5(get_sub, tramp_cave, g_patch_entry)) return false;

  g_orig_get_sub = reinterpret_cast<FnGetSub>(orig_cave);
  g_engine_ptr = reinterpret_cast<void**>(engine_ptr_va);
  g_req_async = reinterpret_cast<FnRequestAsyncLoad>(ral);
  g_fmalloc = reinterpret_cast<FnMalloc>(fmalloc);
  g_ffree = reinterpret_cast<FnFree>(ffree);
  g_game_tid_init = reinterpret_cast<const volatile std::uint8_t*>(gt_init_va);
  g_game_tid = reinterpret_cast<const volatile std::uint32_t*>(gt_tid_va);
  g_prepared = true;

  log_msg(kTag, "ready get_sub=%p engine=%p req_async=%p malloc=%p free=%p gtid=%p(%p)",
          reinterpret_cast<void*>(get_sub), reinterpret_cast<void*>(engine_ptr_va),
          reinterpret_cast<void*>(ral), reinterpret_cast<void*>(fmalloc),
          reinterpret_cast<void*>(ffree), reinterpret_cast<void*>(gt_tid_va),
          reinterpret_cast<void*>(gt_init_va));
  return true;
}

int set_enabled(bool enable) {
  if (enable) {
    if (!prepare()) return 0;
    g_pending_release.store(false, std::memory_order_release);
    g_enabled.store(true, std::memory_order_release);
    if (!g_patch_entry.installed) {
      if (!apply_patch8(kTag, g_patch_entry)) {
        g_enabled.store(false, std::memory_order_release);
        return 0;
      }
    }
    return 1;
  }

  g_enabled.store(false, std::memory_order_release);
  if (g_handle_count.load(std::memory_order_acquire) > 0) {
    // Request GameThread release before unpatching so no handles remain pinned after disable.
    g_pending_release.store(true, std::memory_order_release);
    return -1;
  }
  if (g_patch_entry.installed) {
    if (!restore_patch8(kTag, g_patch_entry)) return -1;
  }
  return 0;
}

void report_stats(FILE* f) {
  std::fprintf(f, "[%s]\nPreloadBatches=%llu\nPreloadAssets=%llu\nActiveHandles=%zu\nReleasedHandles=%llu\n",
               kTag,
               static_cast<unsigned long long>(g_preload_batches.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_preload_assets.load(std::memory_order_relaxed)),
               g_handle_count.load(std::memory_order_relaxed),
               static_cast<unsigned long long>(g_released_handles.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = kTag,
        .subsystem = "Streaming",
        .summary = "Asynchronously preload UCinematicSubsystem UAkSwitchValue assets at world load to avoid crowd-spawn sync-load freezes",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Tradeoff,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_enabled,
    nullptr,
    report_stats,
};

} // namespace

void register_ak_switch_preload() { register_patch(&g_patch); }

} // namespace ep::patches
