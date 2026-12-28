#include "patches/shader_transforms.hpp"
#include "runtime/dxbc.hpp"
#include "runtime/dxil_bc.hpp"
#include "runtime/dxil_ir.hpp"
#include <algorithm>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#ifndef EP_DXIL_STANDALONE_TEST
#include "runtime/registry.hpp"
#include "runtime/shader_hook.hpp"
#include <cstdio>
#endif

namespace ep::dxil {

namespace {

bool is_dxop(const DxilModule& mod, const IrInst& inst, std::string_view fn_name,
             std::uint32_t op_code) {
  if (inst.code != kFcCall || inst.val_ops.size() < 2) return false;
  std::uint32_t fn_vid = mod.find_func_by_name(fn_name);
  if (fn_vid == kInvalidId || inst.val_ops[0] != fn_vid) return false;
  std::uint32_t c = 0;
  return mod.get_const_i32(inst.val_ops[1], c) && c == op_code;
}

bool is_barrier_inst(const DxilModule& mod, const IrInst& inst) {
  if (!is_dxop(mod, inst, "dx.op.barrier", 80) || inst.val_ops.size() < 3) return false;
  std::uint32_t mode = 0;
  // Require ThreadGroup sync + GroupShared fence (mode 9 = 1 | 8)
  return mod.get_const_i32(inst.val_ops[2], mode) && (mode & 9u) == 9u;
}

std::string_view callee_name_of(const DxilModule& mod, const IrInst& inst) {
  if (inst.code != kFcCall || inst.val_ops.empty()) return {};
  std::uint32_t cv = inst.val_ops[0];
  for (const auto& fn : mod.funcs) {
    if (fn.val_id == cv) return fn.name;
  }
  return {};
}

// Conservative purity check for hoisting loop-invariant instructions from B0 into loop_prehdr.
// Explicitly excludes integer division/remainder, memory loads/stores, atomics, barriers, PHIs.
bool is_safe_hoistable_pure(const DxilModule& mod, const IrInst& inst) {
  switch (inst.code) {
    case kFcBinop: {
      if (inst.imm_ops.empty()) return false;
      auto op = static_cast<std::uint32_t>(inst.imm_ops[0]);
      // Allow integer/fp add, sub, mul, shl, lshr, ashr, and, or, xor, and fp fdiv/frem (sdiv/srem on float)
      if (op == kBinUDiv || op == kBinURem) return false;
      if ((op == kBinSDiv || op == kBinSRem) &&
          (inst.type_id >= mod.types.size() || mod.types[inst.type_id].kind != kTyFloat)) {
        return false;
      }
      return true;
    }
    case kFcCast:
    case kFcSelect:
    case kFcVSelect:
    case kFcCmp:
    case kFcCmp2:
    case kFcExtractVal:
      return true;
    case kFcCall: {
      auto nm = callee_name_of(mod, inst);
      return nm.starts_with("dx.op.unary.") || nm.starts_with("dx.op.binary.") ||
             nm.starts_with("dx.op.tertiary.") || nm.starts_with("dx.op.unaryBits.") ||
             nm.starts_with("dx.op.makeDouble") || nm.starts_with("dx.op.splitDouble") ||
             nm == "dx.op.annotateHandle" || nm == "dx.op.createHandleFromBinding";
    }
    default:
      return false;
  }
}

// Check if a resource binding struct constant represents a read-only resource (SRV=0 or CBV=2, never UAV=1).
bool is_readonly_binding_const(const DxilModule& mod, std::uint32_t val_id) {
  auto check_list = [&](const std::vector<IrConstant>& list) -> int {
    for (const auto& c : list) {
      if (c.val_id != val_id) continue;
      // Zeroinitialized binding struct => [0, 0, 0, 0] => resource_class = 0 (SRV)!
      if (c.code == 2) return 1; // kCstNull
      // Aggregate [range_id, lower, upper, resource_class(i8)] => op[3] is resource_class (0=SRV, 2=CBV)
      if (c.code == 7 && c.val_refs.size() == 4) {
        std::uint32_t rclass = 99;
        if (mod.get_const_i32(c.val_refs[3], rclass) && (rclass == 0 || rclass == 2)) return 1;
        return 0;
      }
      return 0;
    }
    return -1;
  };
  int r = check_list(mod.consts);
  if (r >= 0) return r == 1;
  for (const auto& b : mod.bodies) {
    r = check_list(b.local_consts);
    if (r >= 0) return r == 1;
  }
  return false;
}

// Conservative workgroup-uniformity check for staging pre-loop values to groupshared LDS.
// Only marks read-only SRV/CBV handle creation and loads from read-only handles as uniform!
bool is_uniform_op(const DxilModule& mod, const IrInst& inst,
                   const std::unordered_set<std::uint32_t>& uniform_vals,
                   const std::unordered_set<std::uint32_t>& readonly_handles) {
  auto all_ops_uniform = [&](std::size_t start_idx) -> bool {
    for (std::size_t i = start_idx; i < inst.val_ops.size(); ++i) {
      std::uint32_t v = inst.val_ops[i];
      if (v < mod.val_kinds.size() && mod.val_kinds[v] == ValKind::Constant) continue;
      if (!uniform_vals.contains(v)) return false;
    }
    return true;
  };

  switch (inst.code) {
    case kFcBinop:
    case kFcCast:
    case kFcSelect:
    case kFcVSelect:
    case kFcCmp:
    case kFcCmp2:
    case kFcExtractVal:
    case kFcInsertVal:
    case kFcExtractElt:
    case kFcInsertElt:
    case kFcShuffleVec:
      return all_ops_uniform(0);
    case kFcCall: {
      auto nm = callee_name_of(mod, inst);
      if (nm == "dx.op.groupId.i32") {
        return true;
      }
      if (nm == "dx.op.createHandleFromBinding") {
        // Require uniform index AND read-only (SRV/CBV) binding class
        return inst.val_ops.size() >= 5 && all_ops_uniform(1) &&
               is_readonly_binding_const(mod, inst.val_ops[2]);
      }
      if (nm == "dx.op.annotateHandle") {
        return inst.val_ops.size() >= 4 && readonly_handles.contains(inst.val_ops[2]) &&
               all_ops_uniform(1);
      }
      if (nm.starts_with("dx.op.cbufferLoadLegacy.") || nm.starts_with("dx.op.rawBufferLoad.") ||
          nm.starts_with("dx.op.bufferLoad.") || nm.starts_with("dx.op.textureLoad.")) {
        return inst.val_ops.size() >= 3 && readonly_handles.contains(inst.val_ops[2]) &&
               all_ops_uniform(1);
      }
      if (nm.starts_with("dx.op.unary.") || nm.starts_with("dx.op.binary.") ||
          nm.starts_with("dx.op.tertiary.") || nm.starts_with("dx.op.unaryBits.") ||
          nm.starts_with("dx.op.dot") || nm.starts_with("dx.op.isSpecialFloat.") ||
          nm.starts_with("dx.op.makeDouble") || nm.starts_with("dx.op.splitDouble")) {
        return all_ops_uniform(1);
      }
      return false;
    }
    default:
      return false;
  }
}

bool compute_type_bytes(const DxilModule& mod, std::uint32_t ty_id, std::uint64_t& out_bytes,
                        int depth = 0) {
  if (depth > 8 || ty_id >= mod.types.size()) return false;
  const auto& t = mod.types[ty_id];
  switch (t.kind) {
    case kTyHalf: out_bytes = 2; return true;
    case kTyFloat: out_bytes = 4; return true;
    case kTyDouble: out_bytes = 8; return true;
    case kTyInt:
      if (t.width_or_space == 0 || t.width_or_space > 64) return false;
      out_bytes = (t.width_or_space + 7u) / 8u;
      return true;
    case kTyArray:
    case kTyVector: {
      std::uint64_t elem = 0;
      if (!compute_type_bytes(mod, t.elem_ty, elem, depth + 1)) return false;
      if (elem > 0 && t.count > (1ULL << 20) / elem) return false;
      out_bytes = elem * t.count;
      return true;
    }
    case kTyStruct: {
      std::uint64_t sum = 0;
      for (std::uint32_t m : t.members) {
        std::uint64_t mb = 0;
        if (!compute_type_bytes(mod, m, mb, depth + 1)) return false;
        sum += mb;
      }
      out_bytes = sum;
      return true;
    }
    default:
      return false;
  }
}

// Computes dominators for a CFG (entry = blocks[0].id).
// Returns map bb_id -> set of bb_ids that dominate it (sufficient for ~50-200 blocks).
std::unordered_map<std::uint32_t, std::unordered_set<std::uint32_t>>
compute_dominators(const IrFunctionBody& fb) {
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> preds;
  std::vector<std::uint32_t> order;
  std::unordered_set<std::uint32_t> visited;

  // Reachable BFS order from entry block
  if (fb.blocks.empty()) return {};
  std::queue<std::uint32_t> q;
  q.push(fb.blocks[0].id);
  visited.insert(fb.blocks[0].id);
  while (!q.empty()) {
    std::uint32_t b = q.front();
    q.pop();
    order.push_back(b);
    const IrBlock* blk = fb.find_block(b);
    if (!blk || blk->insts.empty()) continue;
    const auto& t = blk->insts.back();
    if (t.code == kFcBr || t.code == kFcSwitch) {
      for (std::uint32_t s : t.bb_ops) {
        preds[s].push_back(b);
        if (visited.insert(s).second) q.push(s);
      }
    }
  }

  std::unordered_set<std::uint32_t> all_set(order.begin(), order.end());
  std::unordered_map<std::uint32_t, std::unordered_set<std::uint32_t>> dom;
  dom[order[0]] = {order[0]};
  for (std::size_t i = 1; i < order.size(); ++i) dom[order[i]] = all_set;

  bool changed = true;
  while (changed) {
    changed = false;
    for (std::size_t i = 1; i < order.size(); ++i) {
      std::uint32_t b = order[i];
      const auto& ps = preds[b];
      if (ps.empty()) continue;
      std::unordered_set<std::uint32_t> next = dom[ps[0]];
      for (std::size_t k = 1; k < ps.size(); ++k) {
        const auto& dp = dom[ps[k]];
        for (auto it = next.begin(); it != next.end();) {
          if (!dp.contains(*it)) it = next.erase(it);
          else ++it;
        }
      }
      next.insert(b);
      if (next != dom[b]) {
        dom[b] = std::move(next);
        changed = true;
      }
    }
  }
  return dom;
}

// Computes exact post-dominators for reachable blocks using a virtual exit sentinel (kInvalidId).
// Returns map bb_id -> set of bb_ids (plus kInvalidId if all paths reach a terminator/ret) that post-dominate it.
std::unordered_map<std::uint32_t, std::unordered_set<std::uint32_t>>
compute_post_dominators(const IrFunctionBody& fb) {
  if (fb.blocks.empty()) return {};
  std::vector<std::uint32_t> order;
  std::unordered_set<std::uint32_t> visited;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> succs;

  std::queue<std::uint32_t> q;
  q.push(fb.blocks[0].id);
  visited.insert(fb.blocks[0].id);
  while (!q.empty()) {
    std::uint32_t b = q.front();
    q.pop();
    order.push_back(b);
    const IrBlock* blk = fb.find_block(b);
    if (!blk || blk->insts.empty()) {
      succs[b].push_back(kInvalidId);
      continue;
    }
    const auto& t = blk->insts.back();
    if ((t.code == kFcBr || t.code == kFcSwitch) && !t.bb_ops.empty()) {
      for (std::uint32_t s : t.bb_ops) {
        succs[b].push_back(s);
        if (visited.insert(s).second) q.push(s);
      }
    } else {
      succs[b].push_back(kInvalidId);
    }
  }

  std::unordered_set<std::uint32_t> all_set(order.begin(), order.end());
  all_set.insert(kInvalidId);
  std::unordered_map<std::uint32_t, std::unordered_set<std::uint32_t>> pdom;
  pdom[kInvalidId] = {kInvalidId};
  for (std::uint32_t b : order) pdom[b] = all_set;

  bool changed = true;
  while (changed) {
    changed = false;
    for (std::size_t idx = order.size(); idx-- > 0;) {
      std::uint32_t b = order[idx];
      const auto& ss = succs[b];
      if (ss.empty()) continue;
      std::unordered_set<std::uint32_t> next = pdom[ss[0]];
      for (std::size_t k = 1; k < ss.size(); ++k) {
        const auto& ds = pdom[ss[k]];
        for (auto it = next.begin(); it != next.end();) {
          if (!ds.contains(*it)) it = next.erase(it);
          else ++it;
        }
      }
      next.insert(b);
      if (next != pdom[b]) {
        pdom[b] = std::move(next);
        changed = true;
      }
    }
  }
  return pdom;
}

// Collect blocks reachable from start_bb without crossing stop_a or stop_b.
std::unordered_set<std::uint32_t> collect_region(const IrFunctionBody& fb, std::uint32_t start_bb,
                                                 std::uint32_t stop_a, std::uint32_t stop_b) {
  std::unordered_set<std::uint32_t> reg;
  std::queue<std::uint32_t> q;
  if (start_bb == stop_a || start_bb == stop_b) return reg;
  reg.insert(start_bb);
  q.push(start_bb);
  while (!q.empty()) {
    std::uint32_t b = q.front();
    q.pop();
    const IrBlock* blk = fb.find_block(b);
    if (!blk || blk->insts.empty()) continue;
    const auto& t = blk->insts.back();
    if (t.code == kFcBr || t.code == kFcSwitch) {
      for (std::uint32_t s : t.bb_ops) {
        if (s == stop_a || s == stop_b) continue;
        if (reg.insert(s).second) q.push(s);
      }
    }
  }
  return reg;
}

bool match_tail_check(const DxilModule& mod, const IrBlock& blk, std::uint32_t tid_val,
                      std::uint32_t expected_off, std::uint32_t expected_num_verts,
                      std::uint32_t barrier_bb, std::uint32_t& out_vidx_val,
                      std::uint32_t& out_next_entry) {
  if (blk.insts.size() < 3) return false;
  const auto& br = blk.insts[blk.insts.size() - 1];
  const auto& cmp = blk.insts[blk.insts.size() - 2];
  const auto& add = blk.insts[blk.insts.size() - 3];
  if (br.code != kFcBr || br.bb_ops.size() != 2 || br.bb_ops[1] != barrier_bb) return false;
  if ((cmp.code != kFcCmp2 && cmp.code != kFcCmp) || cmp.val_id != br.val_ops[0]) return false;
  if (cmp.imm_ops.empty() || cmp.imm_ops[0] != kIcmpUlt) return false;
  if (cmp.val_ops[1] != expected_num_verts) return false;
  if (add.code != kFcBinop || add.val_id != cmp.val_ops[0] || add.imm_ops.empty() ||
      add.imm_ops[0] != kBinAdd) {
    return false;
  }
  std::uint32_t c_off = 0;
  if (add.val_ops[0] == tid_val && mod.get_const_i32(add.val_ops[1], c_off) &&
      c_off == expected_off) {
    out_vidx_val = add.val_id;
    out_next_entry = br.bb_ops[0];
    return true;
  }
  if (add.val_ops[1] == tid_val && mod.get_const_i32(add.val_ops[0], c_off) &&
      c_off == expected_off) {
    out_vidx_val = add.val_id;
    out_next_entry = br.bb_ops[0];
    return true;
  }
  return false;
}

} // namespace

bool transform_nanite_wpo_loop_lds(std::span<const std::uint8_t> dxbc_in, const PsvQuickInfo& psv,
                                   std::vector<std::uint8_t>& dxbc_out) {
  if (psv.shader_stage != 5 || psv.entry_name != "MicropolyRasterize") return false;
  if (psv.num_threads_x != 64 || psv.num_threads_y != 1 || psv.num_threads_z != 1) return false;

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
  std::uint32_t i1_ty = mod.find_int_ty(1);
  std::uint32_t barrier_fn = mod.find_func_by_name("dx.op.barrier");
  if (i32_ty == kInvalidId || f32_ty == kInvalidId || i1_ty == kInvalidId ||
      barrier_fn == kInvalidId) {
    return false;
  }

  auto& fb = mod.bodies[0];
  if (fb.blocks.size() < 10) return false;

  // 1. Locate single flattenedThreadIdInGroup.i32 (opcode 96).
  std::uint32_t tid_val = kInvalidId;
  for (const auto& bb : fb.blocks) {
    for (const auto& inst : bb.insts) {
      if (is_dxop(mod, inst, "dx.op.flattenedThreadIdInGroup.i32", 96)) {
        if (tid_val != kInvalidId) return false;
        tid_val = inst.val_id;
      }
    }
  }
  if (tid_val == kInvalidId) return false;

  // 2. Locate the vertex-to-triangle barrier_bb and check0:
  //    check0 ends with: c0 = icmp ult tid, num_verts ; br c0, entry0, barrier_bb
  //    where barrier_bb starts with dx.op.barrier(80, 9) and has no PHIs.
  std::uint32_t check0_bb = kInvalidId;
  std::uint32_t entry_bb[4]{kInvalidId, kInvalidId, kInvalidId, kInvalidId};
  std::uint32_t tail_bb[4]{kInvalidId, kInvalidId, kInvalidId, kInvalidId};
  std::uint32_t vidx_vals[4]{tid_val, kInvalidId, kInvalidId, kInvalidId};
  std::uint32_t barrier_bb = kInvalidId;
  std::uint32_t num_verts_val = kInvalidId;

  for (const auto& bb : fb.blocks) {
    if (bb.insts.size() < 2) continue;
    const auto& br = bb.insts.back();
    const auto& cmp = bb.insts[bb.insts.size() - 2];
    if (br.code != kFcBr || br.bb_ops.size() != 2) continue;
    if ((cmp.code != kFcCmp2 && cmp.code != kFcCmp) || cmp.val_id != br.val_ops[0]) continue;
    if (cmp.imm_ops.empty() || cmp.imm_ops[0] != kIcmpUlt) continue;
    if (cmp.val_ops[0] != tid_val) continue;

    std::uint32_t cand_entry0 = br.bb_ops[0];
    std::uint32_t cand_bar = br.bb_ops[1];
    const IrBlock* bar_blk = fb.find_block(cand_bar);
    if (!bar_blk || bar_blk->insts.empty() || !is_barrier_inst(mod, bar_blk->insts[0])) continue;

    // Verify we can chain tail0 (+64) -> entry1 -> tail1 (+128) -> entry2 -> tail2 (+192) -> entry3 -> tail3 (br barrier_bb).
    std::uint32_t cand_nv = cmp.val_ops[1];
    std::uint32_t t0 = kInvalidId, e1 = kInvalidId, v1 = kInvalidId;
    auto r0_all = collect_region(fb, cand_entry0, cand_bar, kInvalidId);
    for (std::uint32_t b : r0_all) {
      const IrBlock* blk = fb.find_block(b);
      if (blk && match_tail_check(mod, *blk, tid_val, 64, cand_nv, cand_bar, v1, e1)) {
        if (t0 != kInvalidId) {
          t0 = kInvalidId;
          break;
        }
        t0 = b;
      }
    }
    if (t0 == kInvalidId) continue;

    std::uint32_t t1 = kInvalidId, e2 = kInvalidId, v2 = kInvalidId;
    auto r1_all = collect_region(fb, e1, cand_bar, kInvalidId);
    for (std::uint32_t b : r1_all) {
      const IrBlock* blk = fb.find_block(b);
      if (blk && match_tail_check(mod, *blk, tid_val, 128, cand_nv, cand_bar, v2, e2)) {
        if (t1 != kInvalidId) {
          t1 = kInvalidId;
          break;
        }
        t1 = b;
      }
    }
    if (t1 == kInvalidId) continue;

    std::uint32_t t2 = kInvalidId, e3 = kInvalidId, v3 = kInvalidId;
    auto r2_all = collect_region(fb, e2, cand_bar, kInvalidId);
    for (std::uint32_t b : r2_all) {
      const IrBlock* blk = fb.find_block(b);
      if (blk && match_tail_check(mod, *blk, tid_val, 192, cand_nv, cand_bar, v3, e3)) {
        if (t2 != kInvalidId) {
          t2 = kInvalidId;
          break;
        }
        t2 = b;
      }
    }
    if (t2 == kInvalidId) continue;

    // Collect exact disjoint regions B0, B1, B2, B3
    auto b0 = collect_region(fb, cand_entry0, cand_bar, e1);
    auto b1 = collect_region(fb, e1, cand_bar, e2);
    auto b2 = collect_region(fb, e2, cand_bar, e3);
    auto b3 = collect_region(fb, e3, cand_bar, kInvalidId);

    // Find unique tail3 in b3 ending with `br label %cand_bar`
    std::uint32_t t3 = kInvalidId;
    for (std::uint32_t b : b3) {
      const IrBlock* blk = fb.find_block(b);
      if (blk && !blk->insts.empty() && blk->insts.back().code == kFcBr &&
          blk->insts.back().bb_ops.size() == 1 && blk->insts.back().bb_ops[0] == cand_bar) {
        if (t3 != kInvalidId) {
          t3 = kInvalidId;
          break;
        }
        t3 = b;
      }
    }
    if (t3 == kInvalidId) continue;

    check0_bb = bb.id;
    barrier_bb = cand_bar;
    num_verts_val = cand_nv;
    entry_bb[0] = cand_entry0;
    entry_bb[1] = e1;
    entry_bb[2] = e2;
    entry_bb[3] = e3;
    tail_bb[0] = t0;
    tail_bb[1] = t1;
    tail_bb[2] = t2;
    tail_bb[3] = t3;
    vidx_vals[1] = v1;
    vidx_vals[2] = v2;
    vidx_vals[3] = v3;
    break;
  }
  if (check0_bb == kInvalidId) return false;

  // 3. Verify exact block partitioning: B0, B1, B2, B3 pairwise disjoint, equal sizes, single entry.
  std::unordered_set<std::uint32_t> regs[4];
  regs[0] = collect_region(fb, entry_bb[0], barrier_bb, entry_bb[1]);
  regs[1] = collect_region(fb, entry_bb[1], barrier_bb, entry_bb[2]);
  regs[2] = collect_region(fb, entry_bb[2], barrier_bb, entry_bb[3]);
  regs[3] = collect_region(fb, entry_bb[3], barrier_bb, kInvalidId);

  std::size_t reg_sz = regs[0].size();
  if (reg_sz == 0 || regs[1].size() != reg_sz || regs[2].size() != reg_sz ||
      regs[3].size() != reg_sz) {
    return false;
  }
  std::unordered_set<std::uint32_t> all_body_bbs;
  for (int k = 0; k < 4; ++k) {
    if (!regs[k].contains(tail_bb[k])) return false;
    for (std::uint32_t b : regs[k]) {
      if (!all_body_bbs.insert(b).second) return false; // overlap!
    }
  }

  // Verify no external block jumps into any interior block of B0..B3, and no block in B_k jumps outside B_k U {exit}.
  for (const auto& blk : fb.blocks) {
    if (blk.insts.empty()) continue;
    const auto& term = blk.insts.back();
    if (term.code != kFcBr && term.code != kFcSwitch) continue;
    int src_k = -1;
    for (int k = 0; k < 4; ++k) {
      if (regs[k].contains(blk.id)) {
        src_k = k;
        break;
      }
    }
    for (std::uint32_t s : term.bb_ops) {
      if (src_k < 0) {
        if (all_body_bbs.contains(s) && !(blk.id == check0_bb && s == entry_bb[0])) return false;
      } else {
        bool ok_edge = regs[src_k].contains(s);
        if (blk.id == tail_bb[src_k]) {
          if (src_k < 3 && (s == entry_bb[src_k + 1] || s == barrier_bb)) ok_edge = true;
          if (src_k == 3 && s == barrier_bb) ok_edge = true;
        }
        if (!ok_edge) return false;
      }
    }
  }

  // 4. Compute dominators & map every instruction val_id -> defining bb_id.
  auto doms = compute_dominators(fb);
  // Require check0_bb to dominate barrier_bb (mandatory control-flow path!).
  if (!doms.contains(check0_bb) || !doms.contains(barrier_bb) ||
      !doms[barrier_bb].contains(check0_bb)) {
    return false;
  }

  std::unordered_map<std::uint32_t, std::uint32_t> def_bb;
  for (const auto& blk : fb.blocks) {
    for (const auto& inst : blk.insts) {
      if (inst.val_id != kInvalidId) def_bb[inst.val_id] = blk.id;
    }
  }

  // Verify ZERO values defined in B0..B3 escape to blocks outside all_body_bbs!
  for (const auto& blk : fb.blocks) {
    if (all_body_bbs.contains(blk.id)) continue;
    for (const auto& inst : blk.insts) {
      for (std::uint32_t op : inst.val_ops) {
        auto it = def_bb.find(op);
        if (it != def_bb.end() && all_body_bbs.contains(it->second)) return false;
      }
    }
  }

  // 5. Find all loop-invariant B0 definitions used by B1|B2|B3 (+ transitive B0 deps) to hoist!
  std::unordered_set<std::uint32_t> hoist_vals;
  std::queue<std::uint32_t> hq;
  for (int k = 1; k < 4; ++k) {
    for (std::uint32_t b : regs[k]) {
      const IrBlock* blk = fb.find_block(b);
      for (const auto& inst : blk->insts) {
        for (std::uint32_t op : inst.val_ops) {
          if (op == vidx_vals[k]) continue; // v_k is defined in tail_{k-1}
          auto it = def_bb.find(op);
          if (it != def_bb.end() && all_body_bbs.contains(it->second)) {
            if (regs[k].contains(it->second)) continue;
            if (!regs[0].contains(it->second)) return false; // B2/B3 using B1/B2!
            if (hoist_vals.insert(op).second) hq.push(op);
          }
        }
      }
    }
  }
  while (!hq.empty()) {
    std::uint32_t v = hq.front();
    hq.pop();
    std::uint32_t b = def_bb[v];
    // Must be on mandatory path of B0 (dominating tail_bb[0])
    if (!doms[tail_bb[0]].contains(b)) return false;
    const IrBlock* blk = fb.find_block(b);
    const IrInst* found = nullptr;
    for (const auto& inst : blk->insts) {
      if (inst.val_id == v) {
        found = &inst;
        break;
      }
    }
    if (!found || !is_safe_hoistable_pure(mod, *found)) return false;
    for (std::uint32_t op : found->val_ops) {
      if (op == tid_val) return false; // depends on lane!
      auto it = def_bb.find(op);
      if (it != def_bb.end() && regs[0].contains(it->second)) {
        if (hoist_vals.insert(op).second) hq.push(op);
      } else if (it != def_bb.end() && !doms[check0_bb].contains(it->second)) {
        return false; // must be defined before check0_bb!
      }
    }
  }

  // 6. Strict 4-way structural isomorphism check across B0 (minus hoisted) == B1 == B2 == B3!
  // Synchronized BFS over the 4 regions verifying identical CFG, opcodes, types, imm_ops, md_attachments, and SSA operands!
  std::unordered_map<std::uint32_t, std::uint32_t> bb_map[3]; // B0 bb -> B1/B2/B3 bb
  std::unordered_map<std::uint32_t, std::uint32_t> val_map[3]; // B0 val -> B1/B2/B3 val
  for (int k = 0; k < 3; ++k) {
    bb_map[k][entry_bb[0]] = entry_bb[k + 1];
    val_map[k][tid_val] = vidx_vals[k + 1];
  }

  std::vector<std::uint32_t> bfs_b0;
  bfs_b0.push_back(entry_bb[0]);
  std::unordered_set<std::uint32_t> seen_b0{entry_bb[0]};

  // First discover block correspondence in deterministic BFS order
  for (std::size_t qi = 0; qi < bfs_b0.size(); ++qi) {
    std::uint32_t b0 = bfs_b0[qi];
    const IrBlock* blk0 = fb.find_block(b0);
    const auto& t0 = blk0->insts.back();
    if (b0 == tail_bb[0]) {
      for (int k = 0; k < 3; ++k) {
        if (bb_map[k][b0] != tail_bb[k + 1]) return false;
      }
      continue;
    }
    for (int k = 0; k < 3; ++k) {
      const IrBlock* blkk = fb.find_block(bb_map[k][b0]);
      const auto& tk = blkk->insts.back();
      if (tk.code != t0.code || tk.bb_ops.size() != t0.bb_ops.size()) return false;
      for (std::size_t si = 0; si < t0.bb_ops.size(); ++si) {
        std::uint32_t s0 = t0.bb_ops[si];
        std::uint32_t sk = tk.bb_ops[si];
        auto it = bb_map[k].find(s0);
        if (it != bb_map[k].end()) {
          if (it->second != sk) return false;
        } else {
          bb_map[k][s0] = sk;
        }
      }
    }
    for (std::uint32_t s0 : t0.bb_ops) {
      if (seen_b0.insert(s0).second) bfs_b0.push_back(s0);
    }
  }
  if (bfs_b0.size() != reg_sz) return false;

  // Build canonical annotateHandle map across the entire function:
  // val_id -> (raw_handle_val_id, resource_props_val_id) so duplicate annotateHandle calls emitted
  // in B1/B2/B3 match pre-loop or B0 annotateHandle calls with identical (handle, props).
  struct HandleKey {
    std::uint32_t handle = kInvalidId;
    std::uint32_t props = kInvalidId;
    bool operator==(const HandleKey&) const = default;
  };
  std::unordered_map<std::uint32_t, HandleKey> handle_annot;
  for (const auto& blk : fb.blocks) {
    for (const auto& inst : blk.insts) {
      if (is_dxop(mod, inst, "dx.op.annotateHandle", 216) && inst.val_ops.size() == 4 &&
          inst.val_id != kInvalidId) {
        handle_annot[inst.val_id] = {inst.val_ops[2], inst.val_ops[3]};
      }
    }
  }

  // Build filtered instruction lists for each block in B0..B3 (excluding hoisted ops from B0,
  // redundant pure annotateHandle calls, and tail checks).
  auto get_body_insts = [&](int region_idx, std::uint32_t bb_id) -> std::vector<const IrInst*> {
    const IrBlock* blk = fb.find_block(bb_id);
    std::size_t end_n = blk->insts.size();
    if (bb_id == tail_bb[region_idx]) {
      end_n = (region_idx < 3) ? (end_n - 3) : (end_n - 1);
    }
    std::vector<const IrInst*> out;
    out.reserve(end_n);
    for (std::size_t i = 0; i < end_n; ++i) {
      const auto& inst = blk->insts[i];
      if (region_idx == 0 && inst.val_id != kInvalidId && hoist_vals.contains(inst.val_id)) {
        continue;
      }
      if (inst.val_id != kInvalidId && handle_annot.contains(inst.val_id)) {
        continue;
      }
      out.push_back(&inst);
    }
    return out;
  };

  // Pass 6a: verify instruction counts, opcodes, types, imm_ops, md_attachments and record SSA val_map!
  for (std::uint32_t b0 : bfs_b0) {
    auto list0 = get_body_insts(0, b0);
    for (int k = 0; k < 3; ++k) {
      auto listk = get_body_insts(k + 1, bb_map[k][b0]);
      if (listk.size() != list0.size()) return false;
      for (std::size_t i = 0; i < list0.size(); ++i) {
        const IrInst* a = list0[i];
        const IrInst* b = listk[i];
        if (a->code != b->code || a->type_id != b->type_id || a->imm_ops != b->imm_ops ||
            a->md_attachments != b->md_attachments || a->val_ops.size() != b->val_ops.size() ||
            a->bb_ops.size() != b->bb_ops.size()) {
          return false;
        }
        if ((a->val_id == kInvalidId) != (b->val_id == kInvalidId)) return false;
        if (a->val_id != kInvalidId) val_map[k][a->val_id] = b->val_id;
      }
    }
  }

  // Pass 6b: verify every operand and PHI predecessor matches across all 4 bodies!
  for (std::uint32_t b0 : bfs_b0) {
    auto list0 = get_body_insts(0, b0);
    for (int k = 0; k < 3; ++k) {
      auto listk = get_body_insts(k + 1, bb_map[k][b0]);
      for (std::size_t i = 0; i < list0.size(); ++i) {
        const IrInst* a = list0[i];
        const IrInst* b = listk[i];
        for (std::size_t oi = 0; oi < a->val_ops.size(); ++oi) {
          std::uint32_t oa = a->val_ops[oi];
          std::uint32_t ob = b->val_ops[oi];
          auto it = val_map[k].find(oa);
          std::uint32_t expected = (it != val_map[k].end()) ? it->second : oa;
          if (ob != expected) {
            auto ha = handle_annot.find(oa);
            auto hb = handle_annot.find(ob);
            if (ha == handle_annot.end() || hb == handle_annot.end() || !(ha->second == hb->second)) {
              return false;
            }
          }
        }
        for (std::size_t bi = 0; bi < a->bb_ops.size(); ++bi) {
          std::uint32_t p0 = a->bb_ops[bi];
          std::uint32_t pk = b->bb_ops[bi];
          auto it = bb_map[k].find(p0);
          if (it == bb_map[k].end() || it->second != pk) return false;
        }
      }
    }
  }

  // ===== 4-WAY ISOMORPHISM 100% VERIFIED! =====

  // 7. Extract hoisted instructions from B0 in original program order (topologically valid).
  std::vector<IrInst> hoisted_insts;
  for (auto& blk : fb.blocks) {
    if (!regs[0].contains(blk.id)) continue;
    std::vector<IrInst> kept;
    kept.reserve(blk.insts.size());
    for (auto& inst : blk.insts) {
      if (inst.val_id != kInvalidId && hoist_vals.contains(inst.val_id)) {
        hoisted_insts.push_back(std::move(inst));
      } else {
        kept.push_back(std::move(inst));
      }
    }
    blk.insts = std::move(kept);
  }

  // 8. Re-roll loop:
  //    check0: remove `icmp ult tid, num_verts; br ...`, emit:
  //      nz = icmp ne num_verts, 0
  //      br nz, loop_prehdr, barrier_bb
  //    loop_prehdr:
  //      <hoisted_insts>
  //      lt256 = icmp ult num_verts, 256
  //      vmax = select lt256, num_verts, 256
  //      br loop_hdr
  //    loop_hdr:
  //      vidx = phi [ tid, loop_prehdr ], [ vidx_next, tail0 ]
  //      in_b = icmp ult vidx, vmax
  //      br in_b, entry0, barrier_bb
  //    B0: replace tid_val -> vidx everywhere; in tail0 remove (add64, icmp, br) and emit:
  //      vidx_next = add vidx, 64
  //      br loop_hdr !llvm.loop !dont_unroll
  //    Remove B1, B2, B3!
  std::uint32_t c0 = mod.get_or_add_const_i32(0);
  std::uint32_t c64 = mod.get_or_add_const_i32(64);
  std::uint32_t c256 = mod.get_or_add_const_i32(256);

  std::uint32_t loop_hdr_bb = fb.next_bb_id++;

  // Place pure hoisted instructions that only depend on values dominating pre-loop into check0
  // right before check0's terminator so uniform analysis & LDS staging can cover them too,
  // eliminating ~10-16 live GPRs across the WPO vertex loop!
  IrBlock* check0 = fb.find_block(check0_bb);
  check0->insts.pop_back(); // br
  check0->insts.pop_back(); // icmp ult tid, num_verts
  for (auto& hi : hoisted_insts) check0->insts.push_back(std::move(hi));
  IrInst lt256 = mod.make_icmp(kIcmpUlt, num_verts_val, c256);
  IrInst vmax = mod.make_select(i32_ty, num_verts_val, c256, lt256.val_id);
  std::uint32_t vmax_val = vmax.val_id;
  check0->insts.push_back(std::move(lt256));
  check0->insts.push_back(std::move(vmax));
  check0->insts.push_back(mod.make_br(loop_hdr_bb));

  IrBlock loop_hdr{};
  loop_hdr.id = loop_hdr_bb;
  std::uint32_t vidx_next_val = mod.alloc_val(i32_ty, ValKind::Instruction);
  IrInst vidx_phi = mod.make_phi(i32_ty, {{tid_val, check0_bb}, {vidx_next_val, tail_bb[0]}});
  std::uint32_t vidx_val = vidx_phi.val_id;
  IrInst in_b = mod.make_icmp(kIcmpUlt, vidx_val, vmax_val);
  loop_hdr.insts.push_back(std::move(vidx_phi));
  loop_hdr.insts.push_back(std::move(in_b));
  loop_hdr.insts.push_back(mod.make_cond_br(loop_hdr.insts.back().val_id, entry_bb[0], barrier_bb));

  // Replace tid_val -> vidx_val inside all B0 blocks, and patch tail0 backedge with !llvm.loop.unroll.disable.
  for (std::uint32_t b : regs[0]) {
    IrBlock* blk = fb.find_block(b);
    if (b == tail_bb[0]) {
      blk->insts.pop_back(); // br
      blk->insts.pop_back(); // icmp
      blk->insts.pop_back(); // add tid, 64
    }
    for (auto& inst : blk->insts) {
      for (auto& op : inst.val_ops) {
        if (op == tid_val) op = vidx_val;
      }
    }
    if (b == tail_bb[0]) {
      IrInst vn{};
      vn.code = kFcBinop;
      vn.type_id = i32_ty;
      vn.val_id = vidx_next_val;
      vn.val_ops = {vidx_val, c64};
      vn.imm_ops = {kBinAdd};
      IrInst back_br = mod.make_br(loop_hdr_bb);
      std::uint32_t loop_kind = mod.get_or_add_md_kind("llvm.loop");
      std::uint32_t loop_md = mod.create_loop_dont_unroll_md();
      back_br.md_attachments.emplace_back(loop_kind, loop_md);
      blk->insts.push_back(std::move(vn));
      blk->insts.push_back(std::move(back_br));
    }
  }

  // Rebuild block list: remove B1, B2, B3; insert loop_hdr right before entry_bb[0].
  std::vector<IrBlock> new_blocks;
  new_blocks.reserve(fb.blocks.size() - 3 * reg_sz + 1);
  for (auto& blk : fb.blocks) {
    if (regs[1].contains(blk.id) || regs[2].contains(blk.id) || regs[3].contains(blk.id)) continue;
    if (blk.id == entry_bb[0]) {
      new_blocks.push_back(std::move(loop_hdr));
    }
    new_blocks.push_back(std::move(blk));
  }
  fb.blocks = std::move(new_blocks);

  // ===== 9. Workgroup-Uniform LDS Staging (UE 5.8.4 register pressure reduction) =====
  // Recompute dominators & classify pre-loop mandatory blocks vs B0 blocks vs post-barrier blocks.
  auto doms2 = compute_dominators(fb);
  std::unordered_set<std::uint32_t> post_bbs = collect_region(fb, barrier_bb, kInvalidId, kInvalidId);
  std::unordered_set<std::uint32_t> loop_bbs = regs[0];
  loop_bbs.insert(loop_hdr_bb);

  // Check if a pre-loop barrier already exists on the mandatory path dominating check0_bb!
  std::uint32_t pre_bar_bb = kInvalidId;
  std::size_t pre_bar_inst_idx = 0;
  for (const auto& blk : fb.blocks) {
    if (!doms2[check0_bb].contains(blk.id)) continue;
    for (std::size_t ii = 0; ii < blk.insts.size(); ++ii) {
      if (is_barrier_inst(mod, blk.insts[ii])) {
        pre_bar_bb = blk.id;
        pre_bar_inst_idx = ii;
      }
    }
  }

  // Determine the exact barrier point where thread 0 stores uniform values into @lds_u:
  //   - If pre_bar_bb exists: store right before pre_bar_bb[pre_bar_inst_idx] (0 extra barriers!).
  //   - Otherwise: store + emit ONE new barrier right before check0's `lt256, vmax, br loop_hdr`!
  std::uint32_t store_anchor_bb = (pre_bar_bb != kInvalidId) ? pre_bar_bb : check0_bb;
  std::size_t store_anchor_idx =
      (pre_bar_bb != kInvalidId) ? pre_bar_inst_idx : (fb.find_block(check0_bb)->insts.size() - 3);
  bool need_new_barrier = (pre_bar_bb == kInvalidId);

  // Trace workgroup-uniform values with sound uniform-control-flow + SESE reconvergence + uniform-PHI propagation!
  // - exec_uniform_bbs: blocks reached by ALL active lanes together (uniform branches OR exact post-dominator
  //   reconvergence where u dominates s and s post-dominates u). Safe for uniform ops, lane-0 stores, and barriers.
  // - phi_uniform_bbs: subset of exec_uniform_bbs whose predecessors ALL end in uniform branches (safe for PHIs).
  auto pdoms2 = compute_post_dominators(fb);
  std::unordered_set<std::uint32_t> uniform_vals;
  std::unordered_set<std::uint32_t> readonly_handles;
  std::unordered_set<std::uint32_t> exec_uniform_bbs;
  std::unordered_set<std::uint32_t> phi_uniform_bbs;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> pre_preds;
  std::unordered_set<std::uint32_t> pre_region_bbs;
  {
    std::queue<std::uint32_t> q;
    q.push(fb.blocks[0].id);
    pre_region_bbs.insert(fb.blocks[0].id);
    while (!q.empty()) {
      std::uint32_t b = q.front();
      q.pop();
      if (b == store_anchor_bb) continue;
      const IrBlock* blk = fb.find_block(b);
      if (!blk || blk->insts.empty()) continue;
      const auto& t = blk->insts.back();
      if (t.code == kFcBr || t.code == kFcSwitch) {
        for (std::uint32_t s : t.bb_ops) {
          if (loop_bbs.contains(s) || post_bbs.contains(s)) continue;
          pre_preds[s].push_back(b);
          if (pre_region_bbs.insert(s).second) q.push(s);
        }
      }
    }
  }
  exec_uniform_bbs.insert(fb.blocks[0].id);
  phi_uniform_bbs.insert(fb.blocks[0].id);

  auto is_term_uniform = [&](const IrInst& t) -> bool {
    if (t.code == kFcBr) {
      if (t.bb_ops.size() == 1) return true;
      if (t.val_ops.empty()) return false;
      std::uint32_t cv = t.val_ops[0];
      return (cv < mod.val_kinds.size() && mod.val_kinds[cv] == ValKind::Constant) ||
             uniform_vals.contains(cv);
    }
    if (t.code == kFcSwitch && !t.val_ops.empty()) {
      std::uint32_t cv = t.val_ops[0];
      return (cv < mod.val_kinds.size() && mod.val_kinds[cv] == ValKind::Constant) ||
             uniform_vals.contains(cv);
    }
    return false;
  };

  bool u_changed = true;
  while (u_changed) {
    u_changed = false;
    // Propagate exact SESE post-dominator reconvergence into exec_uniform_bbs (NOT phi_uniform_bbs)
    for (std::uint32_t s : pre_region_bbs) {
      if (exec_uniform_bbs.contains(s)) continue;
      auto d_it = doms2.find(s);
      if (d_it == doms2.end()) continue;
      for (std::uint32_t u : d_it->second) {
        if (u == s || !exec_uniform_bbs.contains(u)) continue;
        auto p_it = pdoms2.find(u);
        if (p_it != pdoms2.end() && p_it->second.contains(kInvalidId) && p_it->second.contains(s)) {
          exec_uniform_bbs.insert(s);
          u_changed = true;
          break;
        }
      }
    }
    for (const auto& blk : fb.blocks) {
      if (!pre_region_bbs.contains(blk.id) || !exec_uniform_bbs.contains(blk.id)) continue;
      std::size_t limit = (blk.id == store_anchor_bb) ? store_anchor_idx : blk.insts.size();
      for (std::size_t ii = 0; ii < limit; ++ii) {
        const auto& inst = blk.insts[ii];
        if (inst.val_id == kInvalidId || uniform_vals.contains(inst.val_id)) continue;
        bool is_u = false;
        if (inst.code == kFcPhi) {
          is_u = phi_uniform_bbs.contains(blk.id) && !inst.val_ops.empty();
          for (std::size_t pi = 0; is_u && pi < inst.val_ops.size(); ++pi) {
            std::uint32_t pv = inst.val_ops[pi];
            std::uint32_t pb = inst.bb_ops[pi];
            bool pv_u = (pv < mod.val_kinds.size() && mod.val_kinds[pv] == ValKind::Constant) ||
                        uniform_vals.contains(pv);
            if (!pv_u || !exec_uniform_bbs.contains(pb)) {
              is_u = false;
              break;
            }
          }
        } else {
          is_u = is_uniform_op(mod, inst, uniform_vals, readonly_handles);
        }
        if (is_u) {
          uniform_vals.insert(inst.val_id);
          auto nm = callee_name_of(mod, inst);
          if (nm == "dx.op.createHandleFromBinding" || nm == "dx.op.annotateHandle") {
            readonly_handles.insert(inst.val_id);
          }
          u_changed = true;
        }
      }
      if (blk.id != store_anchor_bb && !blk.insts.empty() && is_term_uniform(blk.insts.back())) {
        for (std::uint32_t s : blk.insts.back().bb_ops) {
          if (!pre_region_bbs.contains(s)) continue;
          if (exec_uniform_bbs.contains(s) && phi_uniform_bbs.contains(s)) continue;
          bool all_p_u = true;
          for (std::uint32_t p : pre_preds[s]) {
            const IrBlock* pblk = fb.find_block(p);
            if (!exec_uniform_bbs.contains(p) || !pblk || pblk->insts.empty() ||
                !is_term_uniform(pblk->insts.back())) {
              all_p_u = false;
              break;
            }
          }
          if (all_p_u) {
            if (exec_uniform_bbs.insert(s).second) u_changed = true;
            if (phi_uniform_bbs.insert(s).second) u_changed = true;
          }
        }
      }
    }
  }

  // Require store_anchor_bb to be on a guaranteed uniform-control-flow / reconverged path before emitting
  // any LDS stores or barriers so no divergent lane can skip a barrier.
  bool anchor_uniform_cf = exec_uniform_bbs.contains(store_anchor_bb);

  std::vector<std::uint32_t> uniform_order;
  std::unordered_set<std::uint32_t> stageable_set;
  if (anchor_uniform_cf) {
    for (const auto& blk : fb.blocks) {
      if (!doms2[store_anchor_bb].contains(blk.id) || !exec_uniform_bbs.contains(blk.id)) continue;
      std::size_t limit = (blk.id == store_anchor_bb) ? store_anchor_idx : blk.insts.size();
      for (std::size_t ii = 0; ii < limit; ++ii) {
        const auto& inst = blk.insts[ii];
        if (inst.val_id == kInvalidId || !uniform_vals.contains(inst.val_id)) continue;
        if ((inst.type_id == i32_ty || inst.type_id == f32_ty) && inst.val_id != num_verts_val) {
          uniform_order.push_back(inst.val_id);
          stageable_set.insert(inst.val_id);
        }
      }
    }
  }

  // Classify uses of stageable uniform scalars in B0 (excluding loop_prehdr/hdr) and post_bbs!
  std::unordered_set<std::uint32_t> used_in_b0;
  std::unordered_set<std::uint32_t> used_in_post;
  for (const auto& blk : fb.blocks) {
    bool in_b0 = regs[0].contains(blk.id);
    bool in_post = post_bbs.contains(blk.id);
    if (!in_b0 && !in_post) continue;
    for (const auto& inst : blk.insts) {
      for (std::uint32_t op : inst.val_ops) {
        if (!stageable_set.contains(op)) continue;
        if (in_b0) used_in_b0.insert(op);
        if (in_post) used_in_post.insert(op);
      }
    }
  }

  // Compute exact existing groupshared byte size across all addrspace(3) globals; fail closed on unknown layouts.
  std::uint64_t existing_lds_bytes = 0;
  bool lds_size_ok = true;
  for (const auto& gv : mod.globals) {
    if (gv.addrspace != 3) continue;
    std::uint64_t gb = 0;
    if (!compute_type_bytes(mod, gv.pointee_ty, gb)) {
      lds_size_ok = false;
      break;
    }
    existing_lds_bytes += gb;
  }
  std::vector<std::uint32_t> staged_vals;
  if (lds_size_ok && anchor_uniform_cf) {
    for (std::uint32_t v : uniform_order) {
      if (!used_in_b0.contains(v) && !used_in_post.contains(v)) continue;
      if (existing_lds_bytes + (staged_vals.size() + 1) * 4ULL > 28672ULL) break;
      staged_vals.push_back(v);
    }
  }

  // Also do not stage values referenced by PHI instructions in B0 or post_bbs (since loads cannot precede PHIs).
  {
    std::unordered_set<std::uint32_t> phi_used;
    for (const auto& blk : fb.blocks) {
      if (!regs[0].contains(blk.id) && !post_bbs.contains(blk.id)) continue;
      for (const auto& inst : blk.insts) {
        if (inst.code != kFcPhi) break;
        for (std::uint32_t op : inst.val_ops) phi_used.insert(op);
      }
    }
    staged_vals.erase(std::remove_if(staged_vals.begin(), staged_vals.end(),
                                     [&](std::uint32_t v) { return phi_used.contains(v); }),
                      staged_vals.end());
  }

  if (!staged_vals.empty()) {
    std::uint64_t k_cnt = staged_vals.size();
    std::uint32_t lds_u_gv = mod.add_groupshared_array(i32_ty, k_cnt, 4);
    std::uint32_t lds_u_arr_ty = mod.find_array_ty(i32_ty, k_cnt);
    std::uint32_t ptr_i32_lds_ty = mod.get_or_add_ptr_ty(i32_ty, 3);
    std::uint32_t c_bar_op = mod.get_or_add_const_i32(80);
    std::uint32_t c_bar_mode = mod.get_or_add_const_i32(9);

    std::unordered_map<std::uint32_t, std::uint32_t> val_to_slot;
    for (std::uint32_t k = 0; k < staged_vals.size(); ++k) val_to_slot[staged_vals[k]] = k;

    // Determine the last pre-loop instruction index in mandatory blocks where each staged value is used
    // (or defined, if unused before store_anchor_bb), so we can flush staged uniforms in batches of 20
    // early during pre-loop setup to keep pre-loop register pressure low!
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::size_t>> ready_pos;
    std::unordered_map<std::uint32_t, std::size_t> blk_order;
    for (std::size_t i = 0; i < fb.blocks.size(); ++i) blk_order[fb.blocks[i].id] = i;

    for (const auto& blk : fb.blocks) {
      if (!pre_region_bbs.contains(blk.id)) continue;
      bool is_dom = doms2[store_anchor_bb].contains(blk.id) && exec_uniform_bbs.contains(blk.id);
      std::size_t limit = (blk.id == store_anchor_bb) ? store_anchor_idx : blk.insts.size();
      for (std::size_t ii = 0; ii < limit; ++ii) {
        const auto& inst = blk.insts[ii];
        if (is_dom && inst.val_id != kInvalidId && val_to_slot.contains(inst.val_id)) {
          ready_pos[inst.val_id] = {blk.id, ii};
        }
        for (std::uint32_t op : inst.val_ops) {
          if (!val_to_slot.contains(op)) continue;
          if (is_dom) {
            ready_pos[op] = {blk.id, ii};
          } else {
            // Used in a non-mandatory pre-loop branch: defer flush to store_anchor_bb!
            ready_pos[op] = {store_anchor_bb, store_anchor_idx};
          }
        }
      }
    }

    // Build map (bb_id, inst_idx) -> list of staged vals ready to flush after that instruction.
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> flush_triggers;
    for (std::uint32_t v : staged_vals) {
      auto it = ready_pos.find(v);
      if (it == ready_pos.end()) continue;
      if (it->second.first == store_anchor_bb && it->second.second == store_anchor_idx) continue;
      std::uint64_t key = (static_cast<std::uint64_t>(it->second.first) << 32) | it->second.second;
      flush_triggers[key].push_back(v);
    }

    std::unordered_set<std::uint32_t> flushed;
    std::vector<std::uint32_t> pending;

    auto emit_flush_split = [&](std::vector<IrBlock>& out_bbs, IrBlock& cur_blk,
                                const std::vector<std::uint32_t>& batch,
                                std::unordered_map<std::uint32_t, std::uint32_t>& blk_exit_rename,
                                std::uint32_t orig_bb_id, bool insert_barrier_after) {
      std::uint32_t store_bb_id = fb.next_bb_id++;
      std::uint32_t cont_bb_id = fb.next_bb_id++;
      IrInst is_t0 = mod.make_icmp(kIcmpEq, tid_val, c0);
      cur_blk.insts.push_back(std::move(is_t0));
      cur_blk.insts.push_back(
          mod.make_cond_br(cur_blk.insts.back().val_id, store_bb_id, cont_bb_id));
      out_bbs.push_back(std::move(cur_blk));

      IrBlock store_bb{};
      store_bb.id = store_bb_id;
      for (std::uint32_t v : batch) {
        std::uint32_t to_store = v;
        if (mod.val_type(v) == f32_ty) {
          IrInst bc_u = mod.make_cast(kCastBitCast, i32_ty, v);
          to_store = bc_u.val_id;
          store_bb.insts.push_back(std::move(bc_u));
        }
        IrInst gep = mod.make_gep(true, lds_u_arr_ty, ptr_i32_lds_ty, lds_u_gv,
                                  {c0, mod.get_or_add_const_i32(val_to_slot[v])});
        IrInst st = mod.make_store(gep.val_id, to_store, 3, false);
        store_bb.insts.push_back(std::move(gep));
        store_bb.insts.push_back(std::move(st));
        flushed.insert(v);
      }
      store_bb.insts.push_back(mod.make_br(cont_bb_id));
      out_bbs.push_back(std::move(store_bb));

      cur_blk = IrBlock{};
      cur_blk.id = cont_bb_id;
      if (insert_barrier_after) {
        cur_blk.insts.push_back(mod.make_call(barrier_fn, {c_bar_op, c_bar_mode}, 0, 0));
      }
      blk_exit_rename[orig_bb_id] = cont_bb_id;
    };

    // Walk blocks, inserting batched flushes in mandatory pre-loop blocks and final flush + barrier at store_anchor_bb!
    std::vector<IrBlock> built_bbs;
    built_bbs.reserve(fb.blocks.size() + 16);
    std::unordered_map<std::uint32_t, std::uint32_t> blk_exit_rename;

    for (auto& orig_blk : fb.blocks) {
      std::uint32_t orig_id = orig_blk.id;
      if (!doms2[store_anchor_bb].contains(orig_id)) {
        built_bbs.push_back(std::move(orig_blk));
        continue;
      }

      IrBlock cur_blk{};
      cur_blk.id = orig_id;
      std::size_t n_insts = orig_blk.insts.size();
      for (std::size_t ii = 0; ii < n_insts; ++ii) {
        if (orig_id == store_anchor_bb && ii == store_anchor_idx) {
          // Final flush of all remaining un-flushed staged uniforms right before the barrier!
          std::vector<std::uint32_t> rem;
          for (std::uint32_t v : staged_vals) {
            if (!flushed.contains(v)) rem.push_back(v);
          }
          if (!rem.empty()) {
            emit_flush_split(built_bbs, cur_blk, rem, blk_exit_rename, orig_id, need_new_barrier);
          } else if (need_new_barrier) {
            cur_blk.insts.push_back(mod.make_call(barrier_fn, {c_bar_op, c_bar_mode}, 0, 0));
          }
          pending.clear();
        }

        bool is_phi = (orig_blk.insts[ii].code == kFcPhi);
        bool is_term = (ii + 1 == n_insts);
        cur_blk.insts.push_back(std::move(orig_blk.insts[ii]));

        if (!is_term && (orig_id != store_anchor_bb || ii < store_anchor_idx)) {
          std::uint64_t key = (static_cast<std::uint64_t>(orig_id) << 32) | ii;
          auto fit = flush_triggers.find(key);
          if (fit != flush_triggers.end()) {
            for (std::uint32_t v : fit->second) {
              if (!flushed.contains(v)) pending.push_back(v);
            }
          }
          bool next_is_phi = (ii + 1 < n_insts && orig_blk.insts[ii + 1].code == kFcPhi);
          if (!is_phi && !next_is_phi && pending.size() >= 20) {
            emit_flush_split(built_bbs, cur_blk, pending, blk_exit_rename, orig_id, false);
            pending.clear();
          }
        }
      }
      built_bbs.push_back(std::move(cur_blk));
    }

    fb.blocks = std::move(built_bbs);

    // Update any PHI predecessor references whose source block was split by a flush.
    if (!blk_exit_rename.empty()) {
      for (auto& blk : fb.blocks) {
        for (auto& inst : blk.insts) {
          if (inst.code != kFcPhi) break;
          for (auto& pred : inst.bb_ops) {
            auto rit = blk_exit_rename.find(pred);
            if (rit != blk_exit_rename.end()) pred = rit->second;
          }
        }
      }
    }

    // Reload staged uniforms lazily per basic block across BOTH B0 AND post_bbs!
    // (Lazy per-block reload in post_bbs avoids keeping 50+ post-barrier uniforms live across triangle raster!)
    auto rewrite_lazy_reloads = [&](const std::unordered_set<std::uint32_t>& target_bbs) {
      for (std::uint32_t b : target_bbs) {
        IrBlock* blk = fb.find_block(b);
        if (!blk) continue;
        std::unordered_map<std::uint32_t, std::uint32_t> local_reloads;
        std::vector<IrInst> rewritten;
        rewritten.reserve(blk->insts.size() + 8);
        for (auto& inst : blk->insts) {
          if (inst.code == kFcPhi) {
            rewritten.push_back(std::move(inst));
            continue;
          }
          for (auto& op : inst.val_ops) {
            auto sit = val_to_slot.find(op);
            if (sit == val_to_slot.end()) continue;
            auto rit = local_reloads.find(op);
            if (rit != local_reloads.end()) {
              op = rit->second;
              continue;
            }
            std::uint32_t slot = sit->second;
            IrInst gep = mod.make_gep(true, lds_u_arr_ty, ptr_i32_lds_ty, lds_u_gv,
                                      {c0, mod.get_or_add_const_i32(slot)});
            IrInst ld = mod.make_load(i32_ty, gep.val_id, 3, false);
            std::uint32_t rel_v = ld.val_id;
            rewritten.push_back(std::move(gep));
            rewritten.push_back(std::move(ld));
            if (mod.val_type(op) == f32_ty) {
              IrInst bc_f = mod.make_cast(kCastBitCast, f32_ty, rel_v);
              rel_v = bc_f.val_id;
              rewritten.push_back(std::move(bc_f));
            }
            local_reloads[op] = rel_v;
            op = rel_v;
          }
          rewritten.push_back(std::move(inst));
        }
        blk->insts = std::move(rewritten);
      }
    };
    rewrite_lazy_reloads(regs[0]);
    rewrite_lazy_reloads(post_bbs);
  }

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
    .name = "ShaderNaniteWPOLoopLDS",
    .entry_name = "MicropolyRasterize",
    .transform = &ep::dxil::transform_nanite_wpo_loop_lds,
};

int set_enabled(bool enable) {
  return ep::dxil::set_compute_shader_pass_enabled(&g_pass, enable);
}

void report_stats(FILE* f) {
  std::fprintf(f, "[ShaderNaniteWPOLoopLDS]\nMatched=%lld\nTransformed=%lld\nSkipped=%lld\n",
               static_cast<long long>(g_pass.matched.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.transformed.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.skipped.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "ShaderNaniteWPOLoopLDS",
        .subsystem = "Shaders",
        .summary = "Runtime DXIL UE 5.8.4 loop re-roll and LDS uniform staging in Nanite WPO SW raster",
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

void register_shader_nanite_wpo_loop_lds() { register_patch(&g_patch); }

} // namespace ep::patches
#endif
