#include "runtime/shader_hook.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include <windows.h>
#include <atomic>
#include <cstring>

namespace ep::dxil {

namespace {

constexpr const char* kTag = "ShaderHook";

// Unique FD3D12DynamicRHI::FD3D12DynamicRHI prologue storing the FD3D12DynamicRHI vtable
// via `lea rax, [rip+disp]` at +16 (`rel32_target(p + 19)`).
constexpr std::string_view kPatD3D12RhiCtor =
    "89 74 24 18 57 41 56 41 57 48 83 EC 40 45 33 FF "
    "48 8D 05 ?? ?? ?? ?? "
    "4C 89 79 08 48 8B F9 4C 89 79 10 4C 8B F2 48 89 01 "
    "4C 89 79 20 4C 89 79 28 41 8D 4F 10 E8";

// Exact 39-byte prologue of FD3D12DynamicRHI::RHICreateComputeShader (slot 20 / +0xa0):
// saves rbx/rbp/rsi/rdi, pushes r14, sub rsp 0x30, allocates 0xe8 bytes for FD3D12ComputeShader.
constexpr std::uint8_t kCsPrologue[39] = {
    0x48, 0x8B, 0xC4, 0x48, 0x89, 0x58, 0x08, 0x48, 0x89, 0x68, 0x10, 0x48, 0x89, 0x70, 0x18, 0x48,
    0x89, 0x78, 0x20, 0x41, 0x56, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8B, 0xE9, 0x49, 0x8B, 0xF0, 0xB9,
    0xE8, 0x00, 0x00, 0x00, 0x48, 0x8B, 0xFA,
};

struct TArrayViewConstU8 {
  const std::uint8_t* data;
  std::int32_t num;
  std::int32_t pad;
};
static_assert(sizeof(TArrayViewConstU8) == 16);

using RhiCreateComputeShaderFn = void* (*)(void* rhi_this, void* out_ret,
                                           const TArrayViewConstU8* code_view, const void* hash);

constexpr std::size_t kMaxPasses = 16;
ComputeShaderPass* g_passes[kMaxPasses]{};
std::atomic<std::size_t> g_pass_count{0};

int g_ready = 0;
IatPatch g_vtable_patch{};
RhiCreateComputeShaderFn g_orig_create_cs = nullptr;
std::atomic<bool> g_hook_active{false};
std::atomic<std::int32_t> g_inflight{0};
SRWLOCK g_ctrl_lock = SRWLOCK_INIT;

bool locate_dxbc_in_ue_shader_code(const std::uint8_t* code, std::int32_t num,
                                   std::size_t& out_dxbc_off, std::size_t& out_dxbc_size,
                                   std::size_t& out_opt_off) {
  if (!code || num < 64 || num > 32 * 1024 * 1024) return false;
  std::int32_t opt_size = 0;
  std::memcpy(&opt_size, code + num - 4, 4);
  if (opt_size < 4 || opt_size >= num - 32) return false;

  std::size_t actual_end = static_cast<std::size_t>(num - opt_size);
  // Scan forward for 'DXBC' whose embedded total size matches `actual_end - pos`.
  // The serialized SRT prefix before DXBC is typically 8..512 bytes.
  for (std::size_t pos = 0; pos + 32 <= actual_end; ++pos) {
    if (code[pos] != 'D' || code[pos + 1] != 'X' || code[pos + 2] != 'B' || code[pos + 3] != 'C') {
      continue;
    }
    std::uint32_t dxbc_total = 0;
    std::memcpy(&dxbc_total, code + pos + 24, 4);
    if (dxbc_total >= 32 && pos + dxbc_total == actual_end) {
      out_dxbc_off = pos;
      out_dxbc_size = dxbc_total;
      out_opt_off = actual_end;
      return true;
    }
  }
  return false;
}

void* hook_rhi_create_compute_shader(void* rhi_this, void* out_ret,
                                     const TArrayViewConstU8* code_view, const void* hash) {
  g_inflight.fetch_add(1, std::memory_order_acq_rel);

  if (g_hook_active.load(std::memory_order_acquire) && code_view && code_view->data &&
      code_view->num >= 64) {
    std::size_t dxbc_off = 0;
    std::size_t dxbc_size = 0;
    std::size_t opt_off = 0;
    if (locate_dxbc_in_ue_shader_code(code_view->data, code_view->num, dxbc_off, dxbc_size,
                                      opt_off)) {
      std::span<const std::uint8_t> cur_dxbc(code_view->data + dxbc_off, dxbc_size);
      PsvQuickInfo psv{};
      if (peek_dxbc_psv_info(cur_dxbc, psv) && psv.shader_stage == 5) {
        std::size_t n = g_pass_count.load(std::memory_order_acquire);
        std::vector<std::uint8_t> owned_dxbc;
        bool modified = false;

        for (std::size_t i = 0; i < n; ++i) {
          ComputeShaderPass* pass = g_passes[i];
          if (!pass || !pass->enabled.load(std::memory_order_acquire) || !pass->transform) continue;
          if (!pass->entry_name.empty() && pass->entry_name != psv.entry_name) continue;

          pass->matched.fetch_add(1, std::memory_order_relaxed);
          std::size_t in_size = cur_dxbc.size();
          std::vector<std::uint8_t> next_dxbc;
          if (pass->transform(cur_dxbc, psv, next_dxbc) && !next_dxbc.empty()) {
            owned_dxbc = std::move(next_dxbc);
            cur_dxbc = owned_dxbc;
            // Refresh PSV quick info if a pass changed NumThreads
            peek_dxbc_psv_info(cur_dxbc, psv);
            modified = true;
            std::int64_t tc = pass->transformed.fetch_add(1, std::memory_order_relaxed) + 1;
            if (tc == 1 || tc == 2 || tc == 12 || tc == 50 || tc == 100 || tc == 147) {
              log_msg(pass->name, "transformed #%lld (%.*s, %zu -> %zu bytes)",
                      static_cast<long long>(tc), static_cast<int>(psv.entry_name.size()),
                      psv.entry_name.data(), in_size, owned_dxbc.size());
            }
          } else {
            pass->skipped.fetch_add(1, std::memory_order_relaxed);
          }
        }

        if (modified) {
          std::size_t trailer_len = static_cast<std::size_t>(code_view->num) - opt_off;
          std::vector<std::uint8_t> patched;
          patched.reserve(dxbc_off + owned_dxbc.size() + trailer_len);
          patched.insert(patched.end(), code_view->data, code_view->data + dxbc_off);
          patched.insert(patched.end(), owned_dxbc.begin(), owned_dxbc.end());
          patched.insert(patched.end(), code_view->data + opt_off,
                         code_view->data + code_view->num);

          TArrayViewConstU8 new_view{};
          new_view.data = patched.data();
          new_view.num = static_cast<std::int32_t>(patched.size());
          new_view.pad = 0;

          void* res = g_orig_create_cs(rhi_this, out_ret, &new_view, hash);
          g_inflight.fetch_sub(1, std::memory_order_acq_rel);
          return res;
        }
      }
    }
  }

  void* res = g_orig_create_cs(rhi_this, out_ret, code_view, hash);
  g_inflight.fetch_sub(1, std::memory_order_acq_rel);
  return res;
}

bool any_pass_enabled() {
  std::size_t n = g_pass_count.load(std::memory_order_acquire);
  for (std::size_t i = 0; i < n; ++i) {
    if (g_passes[i] && g_passes[i]->enabled.load(std::memory_order_acquire)) return true;
  }
  return false;
}

bool prepare_compute_shader_hook_locked() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t ctor = find_unique(kTag, kPatD3D12RhiCtor);
  if (!ctor) return false;

  std::uintptr_t vtable = rel32_target(ctor + 19);
  const auto& img = target_image();
  if ((vtable & 7u) != 0 || !in_rdata(vtable) || !in_rdata(vtable + 22 * 8 - 1)) {
    log_msg(kTag, "FD3D12DynamicRHI vtable %p outside .rdata or unaligned",
            reinterpret_cast<void*>(vtable));
    return false;
  }

  // Verify slot 19 (FlushPendingLogs: ret / ret 0) and slot 20 (RHICreateComputeShader prologue).
  // In offline mapped PE fixtures (.reloc not applied), translate preferred VA -> mapped VA for inspection.
  auto** slots = reinterpret_cast<void**>(vtable);
  auto resolve_vslot = [&](void* raw_ptr) -> std::uintptr_t {
    auto p = reinterpret_cast<std::uintptr_t>(raw_ptr);
    if (img.is_mapped_fixture && p >= img.opt_image_base &&
        p < img.opt_image_base + img.size_of_image) {
      return img.base + (p - img.opt_image_base);
    }
    return p;
  };
  std::uintptr_t fn19 = resolve_vslot(slots[19]);
  std::uintptr_t fn20 = resolve_vslot(slots[20]);
  if (!in_text(fn19) || !in_text(fn19 + 3) || !in_text(fn20) ||
      !in_text(fn20 + sizeof(kCsPrologue))) {
    log_msg(kTag, "vtable slots 19/20 outside .text (%p / %p)", slots[19], slots[20]);
    return false;
  }
  const auto* p19 = reinterpret_cast<const std::uint8_t*>(fn19);
  if (p19[0] != 0xC3 && !(p19[0] == 0xC2 && p19[1] == 0x00 && p19[2] == 0x00)) {
    log_msg(kTag, "slot 19 unexpected opcode %02x", p19[0]);
    return false;
  }
  const auto* p20 = reinterpret_cast<const std::uint8_t*>(fn20);
  if (std::memcmp(p20, kCsPrologue, sizeof(kCsPrologue)) != 0 || p20[sizeof(kCsPrologue)] != 0xE8) {
    log_msg(kTag, "slot 20 RHICreateComputeShader prologue mismatch at %p", slots[20]);
    return false;
  }

  g_orig_create_cs = reinterpret_cast<RhiCreateComputeShaderFn>(slots[20]);
  g_vtable_patch.slot = &slots[20];
  g_vtable_patch.orig = slots[20];
  g_vtable_patch.replacement = reinterpret_cast<void*>(&hook_rhi_create_compute_shader);
  g_vtable_patch.installed = false;

  log_msg(kTag, "ready vtable=%p slot20=%p orig_RHICreateComputeShader=%p",
          reinterpret_cast<void*>(vtable), static_cast<void*>(&slots[20]), slots[20]);
  g_ready = 1;
  return true;
}

} // namespace

bool prepare_compute_shader_hook() {
  AcquireSRWLockExclusive(&g_ctrl_lock);
  bool ok = prepare_compute_shader_hook_locked();
  ReleaseSRWLockExclusive(&g_ctrl_lock);
  return ok;
}

void register_compute_shader_pass(ComputeShaderPass* pass) {
  if (!pass) return;
  AcquireSRWLockExclusive(&g_ctrl_lock);
  std::size_t n = g_pass_count.load(std::memory_order_relaxed);
  for (std::size_t i = 0; i < n; ++i) {
    if (g_passes[i] == pass) {
      ReleaseSRWLockExclusive(&g_ctrl_lock);
      return;
    }
  }
  if (n < kMaxPasses) {
    g_passes[n] = pass;
    g_pass_count.store(n + 1, std::memory_order_release);
  }
  ReleaseSRWLockExclusive(&g_ctrl_lock);
}

int set_compute_shader_pass_enabled(ComputeShaderPass* pass, bool enable) {
  if (!pass) return 0;
  register_compute_shader_pass(pass);

  AcquireSRWLockExclusive(&g_ctrl_lock);
  if (!prepare_compute_shader_hook_locked()) {
    ReleaseSRWLockExclusive(&g_ctrl_lock);
    return 0;
  }
  if (enable) {
    pass->enabled.store(true, std::memory_order_release);
    g_hook_active.store(true, std::memory_order_release);
    if (!g_vtable_patch.installed) {
      if (!apply_iat_patch(kTag, g_vtable_patch)) {
        pass->enabled.store(false, std::memory_order_release);
        if (!any_pass_enabled()) g_hook_active.store(false, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_ctrl_lock);
        return 0;
      }
    }
    ReleaseSRWLockExclusive(&g_ctrl_lock);
    return 1;
  }

  pass->enabled.store(false, std::memory_order_release);
  if (!any_pass_enabled() && g_vtable_patch.installed) {
    g_hook_active.store(false, std::memory_order_release);
    // Wait briefly for in-flight RHICreateComputeShader calls to drain before restoring vtable.
    for (int i = 0; i < 100 && g_inflight.load(std::memory_order_acquire) > 0; ++i) {
      Sleep(1);
    }
    if (g_inflight.load(std::memory_order_acquire) > 0) {
      ReleaseSRWLockExclusive(&g_ctrl_lock);
      return -1; // Keep vtable hook installed while draining
    }
    if (!restore_iat_patch(kTag, g_vtable_patch)) {
      log_msg(kTag, "failed to restore RHICreateComputeShader vtable slot");
      ReleaseSRWLockExclusive(&g_ctrl_lock);
      return -1;
    }
  }
  ReleaseSRWLockExclusive(&g_ctrl_lock);
  return 0;
}

} // namespace ep::dxil
