#include "patches/shader_transforms.hpp"
#include "runtime/dxbc.hpp"
#include "runtime/dxil_bc.hpp"
#include "runtime/dxil_ir.hpp"
#include <algorithm>
#include <queue>
#include <unordered_set>

#ifndef EP_DXIL_STANDALONE_TEST
#include "runtime/registry.hpp"
#include "runtime/shader_hook.hpp"
#include <cstdio>
#endif

namespace ep::dxil {

namespace {

constexpr std::uint32_t kF32PosInf = 0x7f800000u;
constexpr std::uint32_t kF32NegInf = 0xff800000u;

bool is_dxop_call(const DxilModule& mod, const IrInst& inst, std::string_view fn_name,
                  std::uint32_t op_code) {
  if (inst.code != kFcCall || inst.val_ops.size() < 2) return false;
  std::uint32_t fn_vid = mod.find_func_by_name(fn_name);
  if (fn_vid == kInvalidId || inst.val_ops[0] != fn_vid) return false;
  std::uint32_t c = 0;
  return mod.get_const_i32(inst.val_ops[1], c) && c == op_code;
}

} // namespace

bool transform_scene_culling_bounds(std::span<const std::uint8_t> dxbc_in, const PsvQuickInfo& psv,
                                    std::vector<std::uint8_t>& dxbc_out,
                                    std::uint32_t chunk_lanes) {
  if (psv.shader_stage != 5 || psv.entry_name != "ComputeExplicitCellBounds") return false;
  if (psv.num_threads_x != 64 || psv.num_threads_y != 1 || psv.num_threads_z != 1) return false;
  if (chunk_lanes != 8 && chunk_lanes != 16) return false;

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
  std::uint32_t f32_ty = mod.find_float_ty();
  std::uint32_t barrier_fn = mod.find_func_by_name("dx.op.barrier");
  std::uint32_t bin_f32_fn = mod.find_func_by_name("dx.op.binary.f32");
  if (i32_ty == kInvalidId || f32_ty == kInvalidId || barrier_fn == kInvalidId ||
      bin_f32_fn == kInvalidId) {
    return false;
  }

  // 1. Verify exactly one groupshared [128 x i32] global variable.
  std::uint32_t lds_gv = kInvalidId;
  for (const auto& gv : mod.globals) {
    if (gv.addrspace != 3) continue;
    if (gv.pointee_ty < mod.types.size() && mod.types[gv.pointee_ty].kind == kTyArray &&
        mod.types[gv.pointee_ty].elem_ty == i32_ty && mod.types[gv.pointee_ty].count == 128) {
      if (lds_gv != kInvalidId) return false;
      lds_gv = gv.val_id;
    }
  }
  if (lds_gv == kInvalidId) return false;

  auto& fb = mod.bodies[0];

  // 2. Find flattenedThreadIdInGroup.i32 (opcode 96).
  std::uint32_t tid_val = kInvalidId;
  for (const auto& bb : fb.blocks) {
    for (const auto& inst : bb.insts) {
      if (is_dxop_call(mod, inst, "dx.op.flattenedThreadIdInGroup.i32", 96)) {
        if (tid_val != kInvalidId) return false;
        tid_val = inst.val_id;
      }
    }
  }
  if (tid_val == kInvalidId) return false;

  // 3. Locate the chunk loop header: 6 float PHIs (inf,inf,inf,-inf,-inf,-inf from prehdr) + 1 i32 PHI (0 from prehdr).
  std::uint32_t loop_hdr_bb = kInvalidId;
  std::uint32_t prehdr_bb = kInvalidId;
  std::uint32_t loop_latch_bb = kInvalidId;
  std::uint32_t chunk_phi_val = kInvalidId;
  std::uint32_t axis_inits[6]{};
  std::uint32_t axis_latch_vals[6]{};

  for (const auto& bb : fb.blocks) {
    std::vector<const IrInst*> fphis;
    const IrInst* iphi = nullptr;
    for (const auto& inst : bb.insts) {
      if (inst.code != kFcPhi) break;
      if (inst.type_id == f32_ty) fphis.push_back(&inst);
      else if (inst.type_id == i32_ty && !iphi) iphi = &inst;
    }
    if (fphis.size() != 6 || !iphi || iphi->val_ops.size() != 2) continue;

    // Identify which incoming edge of iphi is constant 0 (prehdr) vs backedge (latch).
    int pre_slot = -1;
    for (int s = 0; s < 2; ++s) {
      std::uint32_t cv = 0;
      if (mod.get_const_i32(iphi->val_ops[s], cv) && cv == 0) {
        pre_slot = s;
        break;
      }
    }
    if (pre_slot < 0) continue;
    std::uint32_t cand_pre = iphi->bb_ops[pre_slot];
    std::uint32_t cand_latch = iphi->bb_ops[1 - pre_slot];

    bool all_inf_ok = true;
    for (int j = 0; j < 6; ++j) {
      if (fphis[j]->val_ops.size() != 2) {
        all_inf_ok = false;
        break;
      }
      int fs = (fphis[j]->bb_ops[0] == cand_pre) ? 0 : ((fphis[j]->bb_ops[1] == cand_pre) ? 1 : -1);
      if (fs < 0 || fphis[j]->bb_ops[1 - fs] != cand_latch) {
        all_inf_ok = false;
        break;
      }
      std::uint32_t fbits = 0;
      std::uint32_t expect = (j < 3) ? kF32PosInf : kF32NegInf;
      if (!mod.get_const_f32_bits(fphis[j]->val_ops[fs], fbits) || fbits != expect) {
        all_inf_ok = false;
        break;
      }
      axis_inits[j] = fphis[j]->val_ops[fs];
      axis_latch_vals[j] = fphis[j]->val_ops[1 - fs];
    }
    if (!all_inf_ok) continue;

    loop_hdr_bb = bb.id;
    prehdr_bb = cand_pre;
    loop_latch_bb = cand_latch;
    chunk_phi_val = iphi->val_id;
    break;
  }
  if (loop_hdr_bb == kInvalidId) return false;

  // 4. Verify prehdr ends with unconditional `br label %loop_hdr_bb` and latch ends with:
  //    next_idx = add chunk_phi, 1 ; done = icmp eq next_idx, num_chunks ; br done, loop_exit, loop_hdr
  IrBlock* prehdr = fb.find_block(prehdr_bb);
  IrBlock* latch = fb.find_block(loop_latch_bb);
  if (!prehdr || !latch || prehdr->insts.empty() || latch->insts.size() < 3) return false;
  if (prehdr->insts.back().code != kFcBr || prehdr->insts.back().bb_ops.size() != 1 ||
      prehdr->insts.back().bb_ops[0] != loop_hdr_bb) {
    return false;
  }

  const IrInst& latch_br = latch->insts.back();
  if (latch_br.code != kFcBr || latch_br.bb_ops.size() != 2 || latch_br.bb_ops[1] != loop_hdr_bb) {
    return false;
  }
  std::uint32_t loop_exit_bb = latch_br.bb_ops[0];
  std::uint32_t cmp_val = latch_br.val_ops[0];

  IrInst* latch_cmp = nullptr;
  IrInst* latch_add = nullptr;
  for (auto& inst : latch->insts) {
    if (inst.val_id == cmp_val && (inst.code == kFcCmp2 || inst.code == kFcCmp) &&
        !inst.imm_ops.empty() && inst.imm_ops[0] == kIcmpEq) {
      latch_cmp = &inst;
    }
  }
  if (!latch_cmp) return false;
  std::uint32_t next_idx_val = latch_cmp->val_ops[0];
  std::uint32_t num_chunks_val = latch_cmp->val_ops[1];
  for (auto& inst : latch->insts) {
    if (inst.val_id == next_idx_val && inst.code == kFcBinop && !inst.imm_ops.empty() &&
        inst.imm_ops[0] == kBinAdd && inst.val_ops[0] == chunk_phi_val) {
      std::uint32_t step = 0;
      if (mod.get_const_i32(inst.val_ops[1], step) && step == 1) {
        latch_add = &inst;
      }
    }
  }
  if (!latch_add) return false;

  // 5. Verify loop_exit -> post_loop -> (empty ? write_blk : red_start), and red_end -> write_blk.
  IrBlock* loop_exit = fb.find_block(loop_exit_bb);
  if (!loop_exit || loop_exit->insts.size() != 1 || loop_exit->insts[0].code != kFcBr ||
      loop_exit->insts[0].bb_ops.size() != 1) {
    return false;
  }
  std::uint32_t post_loop_bb = loop_exit->insts[0].bb_ops[0];
  IrBlock* post_loop = fb.find_block(post_loop_bb);
  if (!post_loop || post_loop->insts.size() != 7) return false;
  if (post_loop->insts[6].code != kFcBr || post_loop->insts[6].bb_ops.size() != 2) return false;

  std::uint32_t post_axes[6]{};
  for (int j = 0; j < 6; ++j) {
    const auto& p = post_loop->insts[j];
    if (p.code != kFcPhi || p.type_id != f32_ty || p.val_ops.size() != 2) return false;
    post_axes[j] = p.val_id;
  }
  std::uint32_t write_blk_bb = post_loop->insts[6].bb_ops[0];
  std::uint32_t red_start_bb = post_loop->insts[6].bb_ops[1];

  IrBlock* write_blk = fb.find_block(write_blk_bb);
  if (!write_blk || write_blk->insts.size() < 7) return false;
  std::uint32_t old_red_end_bb = kInvalidId;
  for (int j = 0; j < 6; ++j) {
    const auto& p = write_blk->insts[j];
    if (p.code != kFcPhi || p.type_id != f32_ty || p.val_ops.size() != 2) return false;
    int from_post = (p.bb_ops[0] == post_loop_bb) ? 0 : ((p.bb_ops[1] == post_loop_bb) ? 1 : -1);
    if (from_post < 0 || p.val_ops[from_post] != post_axes[j]) return false;
    std::uint32_t red_pred = p.bb_ops[1 - from_post];
    if (j == 0) old_red_end_bb = red_pred;
    else if (old_red_end_bb != red_pred) return false;
  }
  if (old_red_end_bb == kInvalidId) return false;

  // Verify write_blk checks `icmp eq tid, 0` right after the 6 PHIs.
  bool found_tid0_cmp = false;
  for (std::size_t ii = 6; ii < write_blk->insts.size(); ++ii) {
    const auto& inst = write_blk->insts[ii];
    if ((inst.code == kFcCmp2 || inst.code == kFcCmp) && !inst.imm_ops.empty() &&
        inst.imm_ops[0] == kIcmpEq && inst.val_ops[0] == tid_val) {
      std::uint32_t z = 1;
      if (mod.get_const_i32(inst.val_ops[1], z) && z == 0) {
        found_tid0_cmp = true;
        break;
      }
    }
  }
  if (!found_tid0_cmp) return false;

  // Collect all blocks inside the chunk loop (BFS from loop_hdr_bb stopping at loop_exit_bb).
  std::unordered_set<std::uint32_t> loop_bbs;
  {
    std::queue<std::uint32_t> q;
    q.push(loop_hdr_bb);
    loop_bbs.insert(loop_hdr_bb);
    while (!q.empty()) {
      std::uint32_t b = q.front();
      q.pop();
      IrBlock* blk = fb.find_block(b);
      if (!blk || blk->insts.empty()) continue;
      const auto& term = blk->insts.back();
      if (term.code == kFcBr || term.code == kFcSwitch) {
        for (std::uint32_t s : term.bb_ops) {
          if (s == loop_exit_bb) continue;
          if (loop_bbs.insert(s).second) q.push(s);
        }
      }
    }
  }

  // Collect all old reduction blocks (BFS from red_start_bb stopping at write_blk_bb).
  std::unordered_set<std::uint32_t> old_red_bbs;
  {
    std::queue<std::uint32_t> q;
    q.push(red_start_bb);
    old_red_bbs.insert(red_start_bb);
    while (!q.empty()) {
      std::uint32_t b = q.front();
      q.pop();
      IrBlock* blk = fb.find_block(b);
      if (!blk || blk->insts.empty()) continue;
      const auto& term = blk->insts.back();
      if (term.code == kFcBr || term.code == kFcSwitch) {
        for (std::uint32_t s : term.bb_ops) {
          if (s == write_blk_bb) continue;
          if (old_red_bbs.insert(s).second) q.push(s);
        }
      }
    }
  }
  if (!old_red_bbs.contains(old_red_end_bb)) return false;

  // Verify the removed old reduction region contains only pure reduction ops (FMin/FMax, barrier,
  // groupshared loads/stores, arithmetic, casts, comparisons, PHIs, branches) and zero external UAV stores.
  int old_fmin = 0, old_fmax = 0, old_bar = 0;
  for (std::uint32_t b : old_red_bbs) {
    const IrBlock* blk = fb.find_block(b);
    if (!blk) return false;
    for (const auto& inst : blk->insts) {
      if (inst.code == kFcCall) {
        if (is_dxop_call(mod, inst, "dx.op.barrier", 80)) {
          ++old_bar;
        } else if (is_dxop_call(mod, inst, "dx.op.binary.f32", 36)) {
          ++old_fmin;
        } else if (is_dxop_call(mod, inst, "dx.op.binary.f32", 35)) {
          ++old_fmax;
        } else {
          return false; // Unexpected side-effecting or unknown call in reduction region!
        }
      } else if (inst.code == kFcStore || inst.code == kFcLoad) {
        std::uint32_t pty = mod.val_type(inst.val_ops[0]);
        if (pty >= mod.types.size() || mod.types[pty].kind != kTyPointer ||
            mod.types[pty].width_or_space != 3) {
          return false;
        }
      } else if (inst.code == kFcAtomicRmw || inst.code == kFcCmpXchg || inst.code == kFcFence) {
        return false;
      }
    }
  }
  if (old_fmin != 3 || old_fmax != 3 || old_bar < 12) return false;

  // ===== Apply the lossless DXIL transformation =====
  const std::uint32_t num_threads = 64u * chunk_lanes;
  const std::uint64_t lds_elems = 6ULL * num_threads;

  if (!mod.resize_global_array(lds_gv, lds_elems)) return false;
  if (!mod.set_entry_num_threads(num_threads, 1, 1)) return false;

  std::uint32_t lds_arr_ty = mod.find_array_ty(i32_ty, lds_elems);
  std::uint32_t ptr_i32_lds_ty = mod.get_or_add_ptr_ty(i32_ty, 3);
  std::uint32_t c0 = mod.get_or_add_const_i32(0);
  std::uint32_t c1 = mod.get_or_add_const_i32(1);
  std::uint32_t c6 = mod.get_or_add_const_i32(6);
  std::uint32_t c63 = mod.get_or_add_const_i32(63);
  std::uint32_t c_step = mod.get_or_add_const_i32(chunk_lanes);
  std::uint32_t c_half = mod.get_or_add_const_i32(num_threads / 2u);
  std::uint32_t c_bar_op = mod.get_or_add_const_i32(80);
  std::uint32_t c_bar_mode = mod.get_or_add_const_i32(9); // ThreadGroup | GroupShared
  std::uint32_t c_fmin_op = mod.get_or_add_const_i32(36);
  std::uint32_t c_fmax_op = mod.get_or_add_const_i32(35);

  // A. In prehdr: compute lane = tid & 63, clane = tid >> 6, skip loop if clane >= num_chunks.
  prehdr = fb.find_block(prehdr_bb);
  prehdr->insts.pop_back(); // remove unconditional br loop_hdr_bb
  IrInst lane_inst = mod.make_binop(kBinAnd, i32_ty, tid_val, c63);
  IrInst clane_inst = mod.make_binop(kBinLShr, i32_ty, tid_val, c6);
  IrInst enter_cmp = mod.make_icmp(kIcmpUlt, clane_inst.val_id, num_chunks_val);
  std::uint32_t lane_val = lane_inst.val_id;
  std::uint32_t clane_val = clane_inst.val_id;
  prehdr->insts.push_back(std::move(lane_inst));
  prehdr->insts.push_back(std::move(clane_inst));
  prehdr->insts.push_back(std::move(enter_cmp));
  prehdr->insts.push_back(mod.make_cond_br(prehdr->insts.back().val_id, loop_hdr_bb, loop_exit_bb));

  // B. Inside all chunk-loop blocks, replace tid_val with lane_val.
  for (std::uint32_t b : loop_bbs) {
    IrBlock* blk = fb.find_block(b);
    if (!blk) continue;
    for (auto& inst : blk->insts) {
      for (auto& op : inst.val_ops) {
        if (op == tid_val) op = lane_val;
      }
    }
  }

  // C. Update loop_hdr chunk_idx PHI init 0 -> clane_val.
  IrBlock* loop_hdr = fb.find_block(loop_hdr_bb);
  for (auto& inst : loop_hdr->insts) {
    if (inst.val_id == chunk_phi_val) {
      for (std::size_t s = 0; s < inst.bb_ops.size(); ++s) {
        if (inst.bb_ops[s] == prehdr_bb) inst.val_ops[s] = clane_val;
      }
      break;
    }
  }

  // D. Update latch step 1 -> chunk_lanes, and exit comparison eq -> uge.
  latch = fb.find_block(loop_latch_bb);
  for (auto& inst : latch->insts) {
    if (inst.val_id == next_idx_val) inst.val_ops[1] = c_step;
    if (inst.val_id == cmp_val) inst.imm_ops[0] = kIcmpUge;
  }

  // E. In loop_exit: insert 6 float PHIs merging (prehdr_bb: inf/-inf) and (loop_latch_bb: axis_latch_vals).
  loop_exit = fb.find_block(loop_exit_bb);
  IrInst exit_br = std::move(loop_exit->insts[0]);
  loop_exit->insts.clear();
  std::uint32_t exit_axes[6]{};
  for (int j = 0; j < 6; ++j) {
    IrInst p = mod.make_phi(f32_ty, {{axis_inits[j], prehdr_bb}, {axis_latch_vals[j], loop_latch_bb}});
    exit_axes[j] = p.val_id;
    loop_exit->insts.push_back(std::move(p));
  }
  loop_exit->insts.push_back(std::move(exit_br));

  // Update post_loop PHIs from loop_exit_bb to read exit_axes[j].
  post_loop = fb.find_block(post_loop_bb);
  for (int j = 0; j < 6; ++j) {
    auto& p = post_loop->insts[j];
    for (std::size_t s = 0; s < p.bb_ops.size(); ++s) {
      if (p.bb_ops[s] == loop_exit_bb) p.val_ops[s] = exit_axes[j];
    }
  }

  // F. Build fused 6-plane reduction blocks: red_init -> red_loop -> (red_body | red_latch) -> red_done -> write_blk.
  std::uint32_t red_init_bb = fb.next_bb_id++;
  std::uint32_t red_loop_bb = fb.next_bb_id++;
  std::uint32_t red_body_bb = fb.next_bb_id++;
  std::uint32_t red_latch_bb = fb.next_bb_id++;
  std::uint32_t red_done_bb = fb.next_bb_id++;

  // Update post_loop branch target red_start_bb -> red_init_bb.
  post_loop->insts[6].bb_ops[1] = red_init_bb;

  IrBlock red_init{};
  red_init.id = red_init_bb;
  std::uint32_t plane_gep_self[6]{};
  for (int j = 0; j < 6; ++j) {
    std::uint32_t idx_v = tid_val;
    if (j > 0) {
      IrInst add_off = mod.make_binop(kBinAdd, i32_ty, tid_val,
                                      mod.get_or_add_const_i32(static_cast<std::uint32_t>(j) * num_threads));
      idx_v = add_off.val_id;
      red_init.insts.push_back(std::move(add_off));
    }
    IrInst gep = mod.make_gep(true, lds_arr_ty, ptr_i32_lds_ty, lds_gv, {c0, idx_v});
    plane_gep_self[j] = gep.val_id;
    IrInst bc_u = mod.make_cast(kCastBitCast, i32_ty, post_axes[j]);
    IrInst st = mod.make_store(gep.val_id, bc_u.val_id, 3, false);
    red_init.insts.push_back(std::move(gep));
    red_init.insts.push_back(std::move(bc_u));
    red_init.insts.push_back(std::move(st));
  }
  red_init.insts.push_back(mod.make_br(red_loop_bb));

  IrBlock red_loop{};
  red_loop.id = red_loop_bb;
  std::uint32_t next_stride_val = mod.alloc_val(i32_ty, ValKind::Instruction);
  IrInst stride_phi = mod.make_phi(i32_ty, {{c_half, red_init_bb}, {next_stride_val, red_latch_bb}});
  std::uint32_t stride_val = stride_phi.val_id;
  red_loop.insts.push_back(std::move(stride_phi));
  red_loop.insts.push_back(mod.make_call(barrier_fn, {c_bar_op, c_bar_mode}, 0, 0));
  IrInst active_cmp = mod.make_icmp(kIcmpUlt, tid_val, stride_val);
  red_loop.insts.push_back(std::move(active_cmp));
  red_loop.insts.push_back(mod.make_cond_br(red_loop.insts.back().val_id, red_body_bb, red_latch_bb));

  IrBlock red_body{};
  red_body.id = red_body_bb;
  IrInst partner = mod.make_binop(kBinAdd, i32_ty, tid_val, stride_val);
  std::uint32_t partner_val = partner.val_id;
  red_body.insts.push_back(std::move(partner));
  for (int j = 0; j < 6; ++j) {
    std::uint32_t p_idx = partner_val;
    if (j > 0) {
      IrInst add_p = mod.make_binop(kBinAdd, i32_ty, partner_val,
                                    mod.get_or_add_const_i32(static_cast<std::uint32_t>(j) * num_threads));
      p_idx = add_p.val_id;
      red_body.insts.push_back(std::move(add_p));
    }
    IrInst gep_p = mod.make_gep(true, lds_arr_ty, ptr_i32_lds_ty, lds_gv, {c0, p_idx});
    IrInst ld_a = mod.make_load(i32_ty, plane_gep_self[j], 3, false);
    IrInst ld_b = mod.make_load(i32_ty, gep_p.val_id, 3, false);
    IrInst fa = mod.make_cast(kCastBitCast, f32_ty, ld_a.val_id);
    IrInst fb_v = mod.make_cast(kCastBitCast, f32_ty, ld_b.val_id);
    IrInst comb = mod.make_call(bin_f32_fn, {j < 3 ? c_fmin_op : c_fmax_op, fa.val_id, fb_v.val_id}, 0, 0);
    IrInst ru = mod.make_cast(kCastBitCast, i32_ty, comb.val_id);
    IrInst st = mod.make_store(plane_gep_self[j], ru.val_id, 3, false);
    red_body.insts.push_back(std::move(gep_p));
    red_body.insts.push_back(std::move(ld_a));
    red_body.insts.push_back(std::move(ld_b));
    red_body.insts.push_back(std::move(fa));
    red_body.insts.push_back(std::move(fb_v));
    red_body.insts.push_back(std::move(comb));
    red_body.insts.push_back(std::move(ru));
    red_body.insts.push_back(std::move(st));
  }
  red_body.insts.push_back(mod.make_br(red_latch_bb));

  IrBlock red_latch{};
  red_latch.id = red_latch_bb;
  IrInst next_s{};
  next_s.code = kFcBinop;
  next_s.type_id = i32_ty;
  next_s.val_id = next_stride_val;
  next_s.val_ops = {stride_val, c1};
  next_s.imm_ops = {kBinLShr};
  IrInst done_cmp = mod.make_icmp(kIcmpEq, next_stride_val, c0);
  red_latch.insts.push_back(std::move(next_s));
  red_latch.insts.push_back(std::move(done_cmp));
  red_latch.insts.push_back(mod.make_cond_br(red_latch.insts.back().val_id, red_done_bb, red_loop_bb));

  IrBlock red_done{};
  red_done.id = red_done_bb;
  red_done.insts.push_back(mod.make_call(barrier_fn, {c_bar_op, c_bar_mode}, 0, 0));
  std::uint32_t red_res[6]{};
  for (int j = 0; j < 6; ++j) {
    std::uint32_t c_base = mod.get_or_add_const_i32(static_cast<std::uint32_t>(j) * num_threads);
    IrInst gep0 = mod.make_gep(true, lds_arr_ty, ptr_i32_lds_ty, lds_gv, {c0, c_base});
    IrInst ld0 = mod.make_load(i32_ty, gep0.val_id, 3, false);
    IrInst f0 = mod.make_cast(kCastBitCast, f32_ty, ld0.val_id);
    red_res[j] = f0.val_id;
    red_done.insts.push_back(std::move(gep0));
    red_done.insts.push_back(std::move(ld0));
    red_done.insts.push_back(std::move(f0));
  }
  red_done.insts.push_back(mod.make_br(write_blk_bb));

  // Update write_blk's 6 PHIs: replace old_red_end_bb -> red_done_bb with red_res[j].
  write_blk = fb.find_block(write_blk_bb);
  for (int j = 0; j < 6; ++j) {
    auto& p = write_blk->insts[j];
    for (std::size_t s = 0; s < p.bb_ops.size(); ++s) {
      if (p.bb_ops[s] == old_red_end_bb) {
        p.bb_ops[s] = red_done_bb;
        p.val_ops[s] = red_res[j];
      }
    }
  }

  // Remove old reduction blocks and insert the 5 new fused reduction blocks right before write_blk!
  std::vector<IrBlock> rebuilt;
  rebuilt.reserve(fb.blocks.size() - old_red_bbs.size() + 5);
  for (auto& blk : fb.blocks) {
    if (old_red_bbs.contains(blk.id)) continue;
    if (blk.id == write_blk_bb) {
      rebuilt.push_back(std::move(red_init));
      rebuilt.push_back(std::move(red_loop));
      rebuilt.push_back(std::move(red_body));
      rebuilt.push_back(std::move(red_latch));
      rebuilt.push_back(std::move(red_done));
    }
    rebuilt.push_back(std::move(blk));
  }
  fb.blocks = std::move(rebuilt);

  // Update any stale ConstantExpr GEPs into old [128 x i32] @1 (in module or function-local constants).
  auto fix_gep_consts = [&](std::vector<IrConstant>& list) {
    for (auto& cs : list) {
      if ((cs.code == 12 || cs.code == 20) && !cs.val_refs.empty() && cs.val_refs[0] == lds_gv) {
        if (cs.raw_ops.size() & 1u) {
          cs.raw_ops[0] = lds_arr_ty;
          if (cs.raw_ops.size() >= 3) cs.raw_ops[1] = mod.val_type(lds_gv);
        } else if (cs.raw_ops.size() >= 2) {
          cs.raw_ops[0] = mod.val_type(lds_gv);
        }
      }
    }
  };
  fix_gep_consts(mod.consts);
  fix_gep_consts(fb.local_consts);

  std::vector<BcNode> out_bc_blocks;
  if (!mod.serialize_to_bc(out_bc_blocks)) return false;
  std::vector<std::uint8_t> new_bc;
  if (!encode_bitcode(out_bc_blocks, new_bc)) return false;
  if (!replace_dxil_bitcode(c, new_bc)) return false;
  if (!update_psv0_num_threads(c, num_threads, 1, 1)) return false;
  return serialize_dxbc(c, dxbc_out);
}

} // namespace ep::dxil

#ifndef EP_DXIL_STANDALONE_TEST
namespace ep::patches {
namespace {

bool transform_entry(std::span<const std::uint8_t> dxbc_in, const ep::dxil::PsvQuickInfo& psv,
                     std::vector<std::uint8_t>& dxbc_out) {
  return ep::dxil::transform_scene_culling_bounds(dxbc_in, psv, dxbc_out, 16);
}

ep::dxil::ComputeShaderPass g_pass{
    .name = "ShaderSceneCullingBounds",
    .entry_name = "ComputeExplicitCellBounds",
    .transform = &transform_entry,
};

int set_enabled(bool enable) {
  return ep::dxil::set_compute_shader_pass_enabled(&g_pass, enable);
}

void report_stats(FILE* f) {
  std::fprintf(f, "[ShaderSceneCullingBounds]\nMatched=%lld\nTransformed=%lld\nSkipped=%lld\n",
               static_cast<long long>(g_pass.matched.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.transformed.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.skipped.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "ShaderSceneCullingBounds",
        .subsystem = "Shaders",
        .summary = "Runtime DXIL 16-lane chunk parallelism and fused 6-axis reduction in SceneCulling",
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

void register_shader_scene_culling_bounds() { register_patch(&g_patch); }

} // namespace ep::patches
#endif
