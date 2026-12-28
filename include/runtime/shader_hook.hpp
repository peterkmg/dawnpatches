#pragma once
#include "runtime/dxbc.hpp"
#include <atomic>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ep::dxil {

// Transform callback invoked on matching compute shader DXBC containers.
// Returns true and writes the complete signed replacement DXBC into dxbc_out when modified.
using ComputeShaderTransformFn = bool (*)(std::span<const std::uint8_t> dxbc_in,
                                          const PsvQuickInfo& psv,
                                          std::vector<std::uint8_t>& dxbc_out);

struct ComputeShaderPass {
  const char* name = nullptr;
  std::string_view entry_name; // exact PSV0 EntryFunctionName filter (empty = match any)
  ComputeShaderTransformFn transform = nullptr;
  std::atomic<bool> enabled{false};
  std::atomic<std::int64_t> matched{0};
  std::atomic<std::int64_t> transformed{0};
  std::atomic<std::int64_t> skipped{0};
};

// Register a static ComputeShaderPass (safe to call from prepare/enable).
void register_compute_shader_pass(ComputeShaderPass* pass);

// Enable or disable a compute shader pass; manages the shared RHICreateComputeShader vtable hook.
// Returns 1 if active, 0 if disabled, -1 if hook drain is still pending.
int set_compute_shader_pass_enabled(ComputeShaderPass* pass, bool enable);

// Verify the RHICreateComputeShader vtable slot and original function prologue (safe to call repeatedly).
bool prepare_compute_shader_hook();

} // namespace ep::dxil
