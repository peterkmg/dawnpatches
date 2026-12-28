#include "patches/shader_transforms.hpp"
#include "runtime/dxbc.hpp"
#include "runtime/dxil_bc.hpp"
#include "runtime/dxil_ir.hpp"
#include <unordered_map>

#ifndef EP_DXIL_STANDALONE_TEST
#include "runtime/registry.hpp"
#include "runtime/shader_hook.hpp"
#include <cstdio>
#endif

namespace ep::dxil {

namespace {

// Updates any PHI incoming block reference in successor blocks after splitting old_bb -> tail_bb.
void redirect_phi_preds(IrFunctionBody& fb, const std::vector<std::uint32_t>& succ_bbs,
                        std::uint32_t old_bb_id, std::uint32_t new_bb_id) {
  for (std::uint32_t sbb : succ_bbs) {
    IrBlock* sb = fb.find_block(sbb);
    if (!sb) continue;
    for (auto& inst : sb->insts) {
      if (inst.code != kFcPhi) break;
      for (auto& pred : inst.bb_ops) {
        if (pred == old_bb_id) pred = new_bb_id;
      }
    }
  }
}

std::vector<std::uint32_t> get_block_succs(const IrBlock& bb) {
  if (bb.insts.empty()) return {};
  const auto& term = bb.insts.back();
  if (term.code == kFcBr || term.code == kFcSwitch) return term.bb_ops;
  return {};
}

} // namespace

bool transform_lumen_pow2_div(std::span<const std::uint8_t> dxbc_in, const PsvQuickInfo& psv,
                              std::vector<std::uint8_t>& dxbc_out) {
  if (psv.shader_stage != 5 || psv.entry_name != "ScreenProbeIntegrateCS") return false;

  DxbcContainer c{};
  if (!parse_dxbc(dxbc_in, c)) return false;
  std::span<const std::uint8_t> bc{};
  DxilProgramHeader hdr{};
  if (!extract_dxil_bitcode(c, bc, hdr)) return false;

  std::vector<BcNode> bc_blocks;
  if (!decode_bitcode(bc, bc_blocks)) return false;

  DxilModule mod{};
  if (!mod.parse_from_bc(bc_blocks) || mod.bodies.size() != 1) return false;

  std::uint32_t i32_ty = mod.find_int_ty(32);
  std::uint32_t i1_ty = mod.find_int_ty(1);
  if (i32_ty == kInvalidId || i1_ty == kInvalidId) return false;

  // Quick check: ensure the function actually has i32 udiv or urem instructions.
  auto& fb = mod.bodies[0];
  std::size_t target_count = 0;
  for (const auto& bb : fb.blocks) {
    for (const auto& inst : bb.insts) {
      if (inst.code == kFcBinop && inst.type_id == i32_ty && !inst.imm_ops.empty() &&
          (inst.imm_ops[0] == kBinUDiv || inst.imm_ops[0] == kBinURem)) {
        ++target_count;
      }
    }
  }
  if (target_count == 0) return false;

  // Copy readnone/nounwind attribute index from an existing pure dx.op.binary.i32 if present.
  std::uint64_t pure_attr = 0;
  if (auto bin_i32 = mod.find_func_by_name("dx.op.binary.i32"); bin_i32 != kInvalidId) {
    for (const auto& fn : mod.funcs) {
      if (fn.val_id == bin_i32 && fn.raw_ops.size() > 4) {
        pure_attr = fn.raw_ops[4];
        break;
      }
    }
  }
  // Lazily declare dx.op.unaryBits.i32 only when emitting a udiv fast path so remainder-only
  // permutations never carry an unused external declaration (rejected by Microsoft DxilValidation).
  std::uint32_t unary_bits_fn = kInvalidId;
  auto get_unary_bits_fn = [&]() -> std::uint32_t {
    if (unary_bits_fn == kInvalidId) {
      unary_bits_fn =
          mod.get_or_add_dxop_decl("dx.op.unaryBits.i32", i32_ty, {i32_ty, i32_ty}, pure_attr);
    }
    return unary_bits_fn;
  };
  std::uint32_t c_zero = mod.get_or_add_const_i32(0);
  std::uint32_t c_one = mod.get_or_add_const_i32(1);
  std::uint32_t c_firstbit_lo = kInvalidId;

  // Transform every i32 udiv/urem (pairing adjacent urem+udiv with identical (num, den) into one branch).
  // Iterate by block index; newly appended blocks are pushed at the end and skipped by tracking original count
  // plus splitting tail blocks cleanly.
  std::size_t transformed_ops = 0;
  std::size_t bb_idx = 0;
  while (bb_idx < fb.blocks.size()) {
    // Find first i32 udiv/urem in this block that has not yet been guarded
    std::size_t hit = fb.blocks[bb_idx].insts.size();
    for (std::size_t ii = 0; ii < fb.blocks[bb_idx].insts.size(); ++ii) {
      const auto& inst = fb.blocks[bb_idx].insts[ii];
      if (inst.code == kFcBinop && inst.type_id == i32_ty && !inst.imm_ops.empty() &&
          (inst.imm_ops[0] == kBinUDiv || inst.imm_ops[0] == kBinURem)) {
        // Skip if already inside one of our generated slow blocks (marker: single binop + br)
        if (fb.blocks[bb_idx].insts.size() <= 3 && ii == 0) {
          // Only skip if it is literally a generated slow block (tracked via bb_idx >= orig? No, track set!)
        }
        hit = ii;
        break;
      }
    }
    if (hit == fb.blocks[bb_idx].insts.size()) {
      ++bb_idx;
      continue;
    }

    // Check if the next instruction is the complementary udiv/urem with identical (num, den)
    bool paired = false;
    IrInst first_op = fb.blocks[bb_idx].insts[hit];
    IrInst second_op{};
    std::size_t consume = 1;
    if (hit + 1 < fb.blocks[bb_idx].insts.size()) {
      const auto& nxt = fb.blocks[bb_idx].insts[hit + 1];
      if (nxt.code == kFcBinop && nxt.type_id == i32_ty && !nxt.imm_ops.empty() &&
          ((first_op.imm_ops[0] == kBinURem && nxt.imm_ops[0] == kBinUDiv) ||
           (first_op.imm_ops[0] == kBinUDiv && nxt.imm_ops[0] == kBinURem)) &&
          nxt.val_ops == first_op.val_ops) {
        paired = true;
        second_op = nxt;
        consume = 2;
      }
    }

    std::uint32_t num = first_op.val_ops[0];
    std::uint32_t den = first_op.val_ops[1];
    std::uint32_t cur_bb_id = fb.blocks[bb_idx].id;
    auto old_succs = get_block_succs(fb.blocks[bb_idx]);

    // Extract tail instructions after the consumed udiv/urem(s)
    std::vector<IrInst> tail_insts(
        std::make_move_iterator(fb.blocks[bb_idx].insts.begin() + static_cast<std::ptrdiff_t>(hit + consume)),
        std::make_move_iterator(fb.blocks[bb_idx].insts.end()));
    fb.blocks[bb_idx].insts.erase(
        fb.blocks[bb_idx].insts.begin() + static_cast<std::ptrdiff_t>(hit),
        fb.blocks[bb_idx].insts.end());

    // Allocate 3 new blocks: fast_bb, slow_bb, merge_bb.
    // Insert them immediately after bb_idx so CFG stays in clean RPO order and merge_bb gets processed next!
    std::uint32_t fast_bb_id = fb.next_bb_id++;
    std::uint32_t slow_bb_id = fb.next_bb_id++;
    std::uint32_t merge_bb_id = fb.next_bb_id++;

    // Emit pow2 check at end of cur_bb:
    //   dm1 = sub den, 1
    //   andv = and den, dm1
    //   is_p2 = icmp eq andv, 0
    //   is_nz = icmp ne den, 0
    //   take_fast = and is_p2, is_nz
    //   br take_fast, fast_bb, slow_bb
    IrInst dm1 = mod.make_binop(kBinSub, i32_ty, den, c_one);
    IrInst andv = mod.make_binop(kBinAnd, i32_ty, den, dm1.val_id);
    IrInst is_p2 = mod.make_icmp(kIcmpEq, andv.val_id, c_zero);
    IrInst is_nz = mod.make_icmp(kIcmpNe, den, c_zero);
    IrInst take_fast = mod.make_binop(kBinAnd, i1_ty, is_p2.val_id, is_nz.val_id);
    IrInst br_chk = mod.make_cond_br(take_fast.val_id, fast_bb_id, slow_bb_id);
    std::uint32_t dm1_val = dm1.val_id;

    fb.blocks[bb_idx].insts.push_back(std::move(dm1));
    fb.blocks[bb_idx].insts.push_back(std::move(andv));
    fb.blocks[bb_idx].insts.push_back(std::move(is_p2));
    fb.blocks[bb_idx].insts.push_back(std::move(is_nz));
    fb.blocks[bb_idx].insts.push_back(std::move(take_fast));
    fb.blocks[bb_idx].insts.push_back(std::move(br_chk));

    IrBlock fast_bb{};
    fast_bb.id = fast_bb_id;
    IrBlock slow_bb{};
    slow_bb.id = slow_bb_id;
    IrBlock merge_bb{};
    merge_bb.id = merge_bb_id;

    auto emit_one = [&](const IrInst& orig_op, std::uint32_t& lsb_cache) {
      bool is_div = (orig_op.imm_ops[0] == kBinUDiv);
      std::uint32_t fast_val = kInvalidId;
      if (is_div) {
        if (lsb_cache == kInvalidId) {
          if (c_firstbit_lo == kInvalidId) c_firstbit_lo = mod.get_or_add_const_i32(32);
          IrInst lsb = mod.make_call(get_unary_bits_fn(), {c_firstbit_lo, den}, 0, 0);
          lsb_cache = lsb.val_id;
          fast_bb.insts.push_back(std::move(lsb));
        }
        IrInst shr = mod.make_binop(kBinLShr, i32_ty, num, lsb_cache);
        fast_val = shr.val_id;
        fast_bb.insts.push_back(std::move(shr));
      } else {
        IrInst rem = mod.make_binop(kBinAnd, i32_ty, num, dm1_val);
        fast_val = rem.val_id;
        fast_bb.insts.push_back(std::move(rem));
      }

      IrInst slow_op = mod.make_binop(is_div ? kBinUDiv : kBinURem, i32_ty, num, den);
      std::uint32_t slow_val = slow_op.val_id;
      slow_bb.insts.push_back(std::move(slow_op));

      // Reuse orig_op.val_id on the merge PHI so all existing uses stay valid without scanning!
      IrInst phi{};
      phi.code = kFcPhi;
      phi.type_id = i32_ty;
      phi.val_id = orig_op.val_id;
      phi.val_ops = {fast_val, slow_val};
      phi.bb_ops = {fast_bb_id, slow_bb_id};
      phi.imm_ops = {i32_ty};
      merge_bb.insts.push_back(std::move(phi));
      ++transformed_ops;
    };

    std::uint32_t lsb_cache = kInvalidId;
    emit_one(first_op, lsb_cache);
    if (paired) emit_one(second_op, lsb_cache);

    fast_bb.insts.push_back(mod.make_br(merge_bb_id));
    slow_bb.insts.push_back(mod.make_br(merge_bb_id));
    for (auto& ti : tail_insts) merge_bb.insts.push_back(std::move(ti));

    // Insert [fast_bb, slow_bb, merge_bb] right after bb_idx
    auto ins_pos = fb.blocks.begin() + static_cast<std::ptrdiff_t>(bb_idx + 1);
    std::vector<IrBlock> added;
    added.reserve(3);
    added.push_back(std::move(fast_bb));
    added.push_back(std::move(slow_bb));
    added.push_back(std::move(merge_bb));
    fb.blocks.insert(ins_pos, std::make_move_iterator(added.begin()),
                     std::make_move_iterator(added.end()));

    // Redirect successor PHIs from cur_bb_id -> merge_bb_id
    redirect_phi_preds(fb, old_succs, cur_bb_id, merge_bb_id);

    // Advance straight to merge_bb (skipping fast_bb and slow_bb so we don't re-transform slow_bb!)
    bb_idx += 3;
  }

  if (transformed_ops == 0) return false;

  std::vector<BcNode> out_bc_blocks;
  if (!mod.serialize_to_bc(out_bc_blocks)) return false;
  std::vector<std::uint8_t> new_bc;
  if (!encode_bitcode(out_bc_blocks, new_bc)) return false;
  if (!replace_dxil_bitcode(c, new_bc)) return false;
  return serialize_dxbc(c, dxbc_out);
}

} // namespace ep::dxil

#ifndef EP_DXIL_STANDALONE_TEST
namespace ep::patches {
namespace {

ep::dxil::ComputeShaderPass g_pass{
    .name = "ShaderLumenPow2Div",
    .entry_name = "ScreenProbeIntegrateCS",
    .transform = &ep::dxil::transform_lumen_pow2_div,
};

int set_enabled(bool enable) {
  return ep::dxil::set_compute_shader_pass_enabled(&g_pass, enable);
}

void report_stats(FILE* f) {
  std::fprintf(f, "[ShaderLumenPow2Div]\nMatched=%lld\nTransformed=%lld\nSkipped=%lld\n",
               static_cast<long long>(g_pass.matched.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.transformed.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.skipped.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "ShaderLumenPow2Div",
        .subsystem = "Shaders",
        .summary = "Runtime DXIL pow2 fast-path for udiv/urem in Lumen ScreenProbeIntegrateCS",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    report_stats,
};

} // namespace

void register_shader_lumen_pow2_div() { register_patch(&g_patch); }

} // namespace ep::patches
#endif
