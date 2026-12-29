// ShaderLumenGdfNormalHoist:
// Lumen Global Distance Field voxel-tracing shaders (ScreenProbeTraceVoxelsCS,
// ReflectionTraceVoxelsCS, TraceFromProbesCS, RadiosityTraceVoxelsCS) compute hit normals via
// 6-tap central differences (+X, -X, +Y, -Y, +Z, -Z). Stock HLSL/DXC emits 6 sequential
// diamonds:
//   L_k = textureLoad(PageTable, coord_k);
//   if (L_k != 0xFFFFFFFF) s_k = sampleLevel(PageAtlas, atlas_uv_k, 0); else s_k = 1.0;
// This serializes 6 independent page-table fetches and 6 independent 3D atlas samples into
// 12 back-to-back memory-latency stalls.
//
// This pass matches any chain of 6 independent page-table/atlas diamonds, hoists all 6
// coordinate calculations and page-table textureLoad.i32 calls into the common hit block so
// the GPU issues all 6 page-table loads in parallel, and adds an all-6-valid straight-line
// fast path issuing all 6 sampleLevel.f32 atlas samples back-to-back with an exact fallback
// to the original per-tap guarded diamonds when any tap hits an invalid page (0xFFFFFFFF).
// Strictly bit-exact (0 ULP), zero new memory writes or barriers, pure SM 6.6 DXIL.

#include "patches/shader_transforms.hpp"
#include "runtime/dxbc.hpp"
#include "runtime/dxil_bc.hpp"
#include "runtime/dxil_ir.hpp"
#include <unordered_map>
#include <unordered_set>

#ifndef EP_DXIL_STANDALONE_TEST
#include "runtime/registry.hpp"
#include "runtime/shader_hook.hpp"
#include <cstdio>
#endif

namespace ep::dxil {

namespace {

bool is_dxop_prefix(const DxilModule& mod, const IrInst& inst, std::string_view prefix,
                    std::uint32_t op_code) {
  if (inst.code != kFcCall || inst.val_ops.size() < 2) return false;
  std::uint32_t fv = inst.val_ops[0];
  std::string_view nm;
  for (const auto& fn : mod.funcs) {
    if (fn.val_id == fv) {
      nm = fn.name;
      break;
    }
  }
  if (!nm.starts_with(prefix)) return false;
  std::uint32_t c = 0;
  return mod.get_const_i32(inst.val_ops[1], c) && c == op_code;
}

bool is_pure_or_readonly_sample_inst(const DxilModule& mod, const IrInst& inst) {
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
      return true;
    case kFcCall: {
      if (inst.val_ops.empty()) return false;
      std::uint32_t fv = inst.val_ops[0];
      std::string_view nm;
      for (const auto& fn : mod.funcs) {
        if (fn.val_id == fv) {
          nm = fn.name;
          break;
        }
      }
      if (nm.starts_with("dx.op.unary.")) {
        std::uint32_t op = 0;
        if (inst.val_ops.size() < 2 || !mod.get_const_i32(inst.val_ops[1], op)) return false;
        // Pure scalar math only (explicitly excludes derivative ops 83..86)
        return (op >= 6u && op <= 34u);
      }
      if (nm.starts_with("dx.op.binary.")) {
        std::uint32_t op = 0;
        if (inst.val_ops.size() < 2 || !mod.get_const_i32(inst.val_ops[1], op)) return false;
        return (op >= 35u && op <= 42u);
      }
      if (nm.starts_with("dx.op.tertiary.")) {
        std::uint32_t op = 0;
        if (inst.val_ops.size() < 2 || !mod.get_const_i32(inst.val_ops[1], op)) return false;
        return (op >= 46u && op <= 53u);
      }
      return nm.starts_with("dx.op.cbufferLoadLegacy.") ||
             nm.starts_with("dx.op.sampleLevel.") || nm.starts_with("dx.op.textureLoad.") ||
             nm == "dx.op.annotateHandle" || nm == "dx.op.createHandleFromBinding";
    }
    default:
      return false;
  }
}

struct GdfTap {
  std::uint32_t hdr_bb = kInvalidId;    // block ending with textureLoad + icmp eq -1 + br
  std::uint32_t sample_bb = kInvalidId; // taken when page != -1
  std::uint32_t merge_bb = kInvalidId;  // merge block (also next hdr_bb for taps 0..4)
  std::uint32_t tex_handle = kInvalidId;
  std::uint32_t cmp_val = kInvalidId;      // i1: page == 0xFFFFFFFF
  std::uint32_t phi_val = kInvalidId;      // merged float result in merge_bb
  std::uint32_t sample_val = kInvalidId;   // value from sample_bb
  std::uint32_t fallback_val = kInvalidId; // value from hdr_bb (1.0f)
  bool cmp_true_skips = true;              // true if br cmp ? merge : sample
};

bool match_tap_header(const DxilModule& mod, const IrBlock& blk, GdfTap& tap) {
  if (blk.insts.size() < 4) return false;
  const auto& br = blk.insts.back();
  if (br.code != kFcBr || br.bb_ops.size() != 2 || br.val_ops.size() != 1) return false;
  const auto& cmp = blk.insts[blk.insts.size() - 2];
  if ((cmp.code != kFcCmp && cmp.code != kFcCmp2) || cmp.val_ops.size() != 2 ||
      cmp.imm_ops.empty() || cmp.val_id != br.val_ops[0]) {
    return false;
  }
  auto pred = static_cast<std::uint32_t>(cmp.imm_ops[0]);
  if (pred != kIcmpEq && pred != kIcmpNe) return false;

  std::uint32_t c_inv = 0;
  std::uint32_t page_val = kInvalidId;
  if (mod.get_const_i32(cmp.val_ops[1], c_inv) && c_inv == 0xffffffffu) {
    page_val = cmp.val_ops[0];
  } else if (mod.get_const_i32(cmp.val_ops[0], c_inv) && c_inv == 0xffffffffu) {
    page_val = cmp.val_ops[1];
  } else {
    return false;
  }

  const auto& ext = blk.insts[blk.insts.size() - 3];
  if (ext.code != kFcExtractVal || ext.val_id != page_val || ext.val_ops.size() != 1 ||
      ext.imm_ops.empty() || ext.imm_ops[0] != 0) {
    return false;
  }
  const auto& tload = blk.insts[blk.insts.size() - 4];
  if (!is_dxop_prefix(mod, tload, "dx.op.textureLoad.", 66) || tload.val_id != ext.val_ops[0] ||
      tload.val_ops.size() < 6) {
    return false;
  }

  tap.hdr_bb = blk.id;
  tap.tex_handle = tload.val_ops[2];
  tap.cmp_val = cmp.val_id;
  if (pred == kIcmpEq) {
    tap.merge_bb = br.bb_ops[0];
    tap.sample_bb = br.bb_ops[1];
    tap.cmp_true_skips = true;
  } else {
    tap.sample_bb = br.bb_ops[0];
    tap.merge_bb = br.bb_ops[1];
    tap.cmp_true_skips = false;
  }
  return tap.merge_bb != tap.sample_bb;
}

bool verify_sample_and_merge(const DxilModule& mod, const IrFunctionBody& fb,
                             const std::unordered_map<std::uint32_t, std::size_t>& pred_cnt,
                             GdfTap& tap) {
  const IrBlock* sblk = fb.find_block(tap.sample_bb);
  const IrBlock* mblk = fb.find_block(tap.merge_bb);
  if (!sblk || !mblk || sblk->insts.size() < 2 || mblk->insts.empty()) return false;
  if (auto it = pred_cnt.find(tap.sample_bb); it == pred_cnt.end() || it->second != 1) return false;
  if (auto it = pred_cnt.find(tap.merge_bb); it == pred_cnt.end() || it->second != 2) return false;

  const auto& sbr = sblk->insts.back();
  if (sbr.code != kFcBr || sbr.bb_ops.size() != 1 || sbr.bb_ops[0] != tap.merge_bb) return false;

  bool saw_sample = false;
  for (std::size_t i = 0; i + 1 < sblk->insts.size(); ++i) {
    const auto& inst = sblk->insts[i];
    if (!is_pure_or_readonly_sample_inst(mod, inst)) return false;
    if (is_dxop_prefix(mod, inst, "dx.op.sampleLevel.", 62)) saw_sample = true;
  }
  if (!saw_sample) return false;

  // merge_bb must begin with exactly one PHI merging [sample_val, sample_bb] and [fallback, hdr_bb]
  std::size_t phi_count = 0;
  for (const auto& inst : mblk->insts) {
    if (inst.code == kFcPhi) ++phi_count;
    else break;
  }
  if (phi_count != 1) return false;
  const auto& phi = mblk->insts[0];
  if (phi.bb_ops.size() != 2 || phi.val_ops.size() != 2) return false;

  if (phi.bb_ops[0] == tap.sample_bb && phi.bb_ops[1] == tap.hdr_bb) {
    tap.sample_val = phi.val_ops[0];
    tap.fallback_val = phi.val_ops[1];
  } else if (phi.bb_ops[1] == tap.sample_bb && phi.bb_ops[0] == tap.hdr_bb) {
    tap.sample_val = phi.val_ops[1];
    tap.fallback_val = phi.val_ops[0];
  } else {
    return false;
  }
  // Require sample_val to be defined inside tap.sample_bb and fallback_val to be a module constant
  // (prevents invalid PHI-to-PHI chains across taps).
  bool sample_def_local = false;
  for (std::size_t i = 0; i + 1 < sblk->insts.size(); ++i) {
    if (sblk->insts[i].val_id == tap.sample_val) {
      sample_def_local = true;
      break;
    }
  }
  if (!sample_def_local) return false;
  std::uint32_t fb_bits = 0;
  if (!mod.get_const_f32_bits(tap.fallback_val, fb_bits) || fb_bits != 0x3f800000u) {
    return false;
  }
  tap.phi_val = phi.val_id;
  return true;
}

bool is_lumen_trace_entry(std::string_view name) {
  return name == "ScreenProbeTraceVoxelsCS" || name == "ReflectionTraceVoxelsCS" ||
         name == "TraceFromProbesCS" || name == "LumenRadiosityDistanceFieldTracingCS" ||
         name == "TranslucencyVolumeTraceVoxelsCS";
}

} // namespace

bool transform_lumen_gdf_normal_hoist(std::span<const std::uint8_t> dxbc_in,
                                      const PsvQuickInfo& psv,
                                      std::vector<std::uint8_t>& dxbc_out) {
  if (!is_lumen_trace_entry(psv.entry_name)) return false;
  DxbcContainer container;
  if (!parse_dxbc(dxbc_in, container)) return false;
  std::span<const std::uint8_t> bc;
  DxilProgramHeader hdr{};
  if (!extract_dxil_bitcode(container, bc, hdr)) return false;

  std::vector<BcNode> roots;
  if (!decode_bitcode(bc, roots)) return false;

  DxilModule mod;
  if (!mod.parse_from_bc(roots)) return false;
  if (mod.bodies.empty()) return false;
  auto& fb = mod.bodies[0];
  if (fb.blocks.size() < 14) return false;

  // Build predecessor counts
  std::unordered_map<std::uint32_t, std::size_t> pred_cnt;
  for (const auto& blk : fb.blocks) {
    if (blk.insts.empty()) continue;
    const auto& t = blk.insts.back();
    if (t.code == kFcBr || t.code == kFcSwitch) {
      for (std::uint32_t dst : t.bb_ops) pred_cnt[dst]++;
    }
  }

  // Find a chain of 6 independent GDF normal taps
  GdfTap taps[6]{};
  bool found = false;
  for (const auto& blk : fb.blocks) {
    GdfTap cand[6]{};
    if (!match_tap_header(mod, blk, cand[0])) continue;
    if (!verify_sample_and_merge(mod, fb, pred_cnt, cand[0])) continue;

    bool chain_ok = true;
    std::unordered_set<std::uint32_t> seen_bbs{cand[0].hdr_bb, cand[0].sample_bb, cand[0].merge_bb};
    std::unordered_set<std::uint32_t> phi_vals{cand[0].phi_val};

    for (int k = 1; k < 6; ++k) {
      const IrBlock* cur = fb.find_block(cand[k - 1].merge_bb);
      if (!cur) {
        chain_ok = false;
        break;
      }
      // Verify all non-PHI, non-terminator instructions in cur are pure/readonly and do NOT use earlier PHIs
      for (std::size_t i = 1; i + 1 < cur->insts.size(); ++i) {
        const auto& inst = cur->insts[i];
        if (!is_pure_or_readonly_sample_inst(mod, inst)) {
          chain_ok = false;
          break;
        }
        for (std::uint32_t op : inst.val_ops) {
          if (phi_vals.contains(op)) {
            chain_ok = false;
            break;
          }
        }
        if (!chain_ok) break;
      }
      if (!chain_ok) break;

      if (!match_tap_header(mod, *cur, cand[k]) || cand[k].tex_handle != cand[0].tex_handle) {
        chain_ok = false;
        break;
      }
      if (seen_bbs.contains(cand[k].sample_bb) || seen_bbs.contains(cand[k].merge_bb)) {
        chain_ok = false;
        break;
      }
      if (!verify_sample_and_merge(mod, fb, pred_cnt, cand[k])) {
        chain_ok = false;
        break;
      }
      seen_bbs.insert(cand[k].sample_bb);
      seen_bbs.insert(cand[k].merge_bb);
      phi_vals.insert(cand[k].phi_val);
    }
    if (!chain_ok) continue;

    // Also verify no sample_bb uses any earlier tap's phi_val (or any value defined in another sample_bb)
    std::unordered_set<std::uint32_t> sample_defs;
    for (int k = 0; k < 6; ++k) {
      const IrBlock* sb = fb.find_block(cand[k].sample_bb);
      for (const auto& inst : sb->insts) {
        if (inst.val_id != kInvalidId) sample_defs.insert(inst.val_id);
      }
    }
    for (int k = 0; k < 6 && chain_ok; ++k) {
      const IrBlock* sb = fb.find_block(cand[k].sample_bb);
      std::unordered_set<std::uint32_t> local_defs;
      for (const auto& inst : sb->insts) {
        for (std::uint32_t op : inst.val_ops) {
          if (phi_vals.contains(op)) chain_ok = false;
          if (sample_defs.contains(op) && !local_defs.contains(op)) chain_ok = false;
        }
        if (inst.val_id != kInvalidId) local_defs.insert(inst.val_id);
      }
      // Check sample_val is not used directly outside merge_bb's PHI
      // (guaranteed since sample_bb is dominated only by hdr_bb and only branches to merge_bb)
    }
    // Verify no value defined inside any sample_bb escapes outside its own merge_bb PHI
    for (const auto& b2 : fb.blocks) {
      bool is_sb = false;
      for (int k = 0; k < 6; ++k) {
        if (b2.id == cand[k].sample_bb) is_sb = true;
      }
      if (is_sb) continue;
      for (const auto& inst : b2.insts) {
        bool is_tap_phi = false;
        for (int k = 0; k < 6; ++k) {
          if (b2.id == cand[k].merge_bb && inst.val_id == cand[k].phi_val) is_tap_phi = true;
        }
        if (is_tap_phi) continue;
        for (std::uint32_t op : inst.val_ops) {
          if (sample_defs.contains(op)) {
            chain_ok = false;
            break;
          }
        }
        if (!chain_ok) break;
      }
      if (!chain_ok) break;
    }

    if (chain_ok) {
      for (int k = 0; k < 6; ++k) taps[k] = cand[k];
      found = true;
      break;
    }
  }

  if (!found) return false;

  // ===== Transform: Hoist all 6 page-table loads into taps[0].hdr_bb + all-6-valid fast path =====
  std::uint32_t i1_ty = mod.get_or_add_int_ty(1);
  std::uint32_t c_true = mod.get_or_add_const_i1(true);

  std::uint32_t fast_bb_id = fb.next_bb_id++;
  std::uint32_t slow_entry_bb_id = fb.next_bb_id++;
  std::uint32_t slow_end_bb_id = fb.next_bb_id++;

  // 1. Collect hoisted coordinate + textureLoad + cmp instructions from taps[1..5].hdr_bb
  //    (which are taps[0..4].merge_bb), leaving only their PHI in those blocks.
  std::vector<IrInst> hoisted;
  for (int k = 1; k < 6; ++k) {
    IrBlock* mb = fb.find_block(taps[k].hdr_bb);
    // insts[0] is the PHI for tap k-1; insts[1..size-2] are hoisted; insts.back() is the branch
    for (std::size_t i = 1; i + 1 < mb->insts.size(); ++i) {
      hoisted.push_back(std::move(mb->insts[i]));
    }
    IrInst keep_phi = std::move(mb->insts[0]);
    IrInst keep_br = std::move(mb->insts.back());
    mb->insts.clear();
    mb->insts.push_back(std::move(keep_phi));
    mb->insts.push_back(std::move(keep_br));
  }

  // 2. Patch taps[0].hdr_bb: append hoisted instructions, compute `any_inv = inv0|inv1|...|inv5`,
  //    and branch `any_inv ? slow_entry_bb : fast_bb`.
  IrBlock* h0 = fb.find_block(taps[0].hdr_bb);
  IrInst h0_orig_br = std::move(h0->insts.back());
  h0->insts.pop_back();
  for (auto& hi : hoisted) h0->insts.push_back(std::move(hi));

  std::uint32_t inv_bits[6]{};
  for (int k = 0; k < 6; ++k) {
    if (taps[k].cmp_true_skips) {
      inv_bits[k] = taps[k].cmp_val;
    } else {
      // invert i1 via xor with true
      IrInst inv{};
      inv.code = kFcBinop;
      inv.type_id = i1_ty;
      inv.val_id = mod.alloc_val(i1_ty, ValKind::Instruction);
      inv.val_ops = {taps[k].cmp_val, c_true};
      inv.imm_ops = {kBinXor};
      inv_bits[k] = inv.val_id;
      h0->insts.push_back(std::move(inv));
    }
  }
  std::uint32_t any_inv = inv_bits[0];
  for (int k = 1; k < 6; ++k) {
    IrInst o{};
    o.code = kFcBinop;
    o.type_id = i1_ty;
    o.val_id = mod.alloc_val(i1_ty, ValKind::Instruction);
    o.val_ops = {any_inv, inv_bits[k]};
    o.imm_ops = {kBinOr};
    any_inv = o.val_id;
    h0->insts.push_back(std::move(o));
  }
  h0->insts.push_back(mod.make_cond_br(any_inv, slow_entry_bb_id, fast_bb_id));

  // 3. Build slow_entry_bb: executes tap 0's original branch (and update tap 0's merge PHI pred h0 -> slow_entry_bb)
  IrBlock slow_entry{};
  slow_entry.id = slow_entry_bb_id;
  slow_entry.insts.push_back(std::move(h0_orig_br));

  {
    IrBlock* m0 = fb.find_block(taps[0].merge_bb);
    auto& phi0 = m0->insts[0];
    for (auto& bb : phi0.bb_ops) {
      if (bb == taps[0].hdr_bb) bb = slow_entry_bb_id;
    }
  }

  // 4. Redirect tap 5's merge: create slow_end_bb holding tap 5's original PHI and jumping to taps[5].merge_bb
  //    Update taps[5].hdr_bb (which is taps[4].merge_bb) and taps[5].sample_bb to branch to slow_end_bb!
  IrBlock* m5 = fb.find_block(taps[5].merge_bb);
  IrBlock slow_end{};
  slow_end.id = slow_end_bb_id;
  IrInst slow_phi5 = std::move(m5->insts[0]);
  slow_end.insts.push_back(std::move(slow_phi5));
  slow_end.insts.push_back(mod.make_br(taps[5].merge_bb));

  {
    IrBlock* h5 = fb.find_block(taps[5].hdr_bb);
    for (auto& dst : h5->insts.back().bb_ops) {
      if (dst == taps[5].merge_bb) dst = slow_end_bb_id;
    }
    IrBlock* s5 = fb.find_block(taps[5].sample_bb);
    for (auto& dst : s5->insts.back().bb_ops) {
      if (dst == taps[5].merge_bb) dst = slow_end_bb_id;
    }
  }

  // 5. Build fast_bb: straight-line clone of taps[0..5].sample_bb (all 6 sampleLevel.f32 back-to-back!)
  IrBlock fast_blk{};
  fast_blk.id = fast_bb_id;
  std::uint32_t fast_vals[6]{};
  for (int k = 0; k < 6; ++k) {
    const IrBlock* sb = fb.find_block(taps[k].sample_bb);
    std::unordered_map<std::uint32_t, std::uint32_t> remap;
    for (std::size_t i = 0; i + 1 < sb->insts.size(); ++i) {
      IrInst cloned = sb->insts[i];
      for (auto& op : cloned.val_ops) {
        if (auto it = remap.find(op); it != remap.end()) op = it->second;
      }
      if (cloned.val_id != kInvalidId) {
        std::uint32_t nv = mod.alloc_val(cloned.type_id, ValKind::Instruction);
        remap[cloned.val_id] = nv;
        cloned.val_id = nv;
      }
      fast_blk.insts.push_back(std::move(cloned));
    }
    auto it = remap.find(taps[k].sample_val);
    fast_vals[k] = (it != remap.end()) ? it->second : taps[k].sample_val;
  }
  fast_blk.insts.push_back(mod.make_br(taps[5].merge_bb));

  // 6. Replace taps[5].merge_bb's head with 6 join PHIs merging [fast_vals[k], fast_bb] vs [taps[k].phi_val, slow_end_bb]
  std::uint32_t join_phis[6]{};
  std::vector<IrInst> m5_new_insts;
  m5_new_insts.reserve(m5->insts.size() + 5);
  for (int k = 0; k < 6; ++k) {
    std::uint32_t ty = mod.val_type(taps[k].phi_val);
    IrInst jp = mod.make_phi(ty, {{fast_vals[k], fast_bb_id}, {taps[k].phi_val, slow_end_bb_id}});
    join_phis[k] = jp.val_id;
    m5_new_insts.push_back(std::move(jp));
  }
  for (std::size_t i = 1; i < m5->insts.size(); ++i) {
    m5_new_insts.push_back(std::move(m5->insts[i]));
  }
  m5->insts = std::move(m5_new_insts);

  // Replace all uses of taps[0..5].phi_val strictly outside the slow-path region and join PHIs.
  std::unordered_set<std::uint32_t> slow_region_bbs{slow_entry_bb_id, slow_end_bb_id, fast_bb_id};
  for (int k = 0; k < 6; ++k) {
    slow_region_bbs.insert(taps[k].sample_bb);
    if (k > 0) slow_region_bbs.insert(taps[k].hdr_bb);
  }
  for (auto& blk : fb.blocks) {
    if (slow_region_bbs.contains(blk.id)) continue;
    for (auto& inst : blk.insts) {
      bool is_join_phi = false;
      if (blk.id == taps[5].merge_bb) {
        for (int k = 0; k < 6; ++k) {
          if (inst.val_id == join_phis[k]) is_join_phi = true;
        }
      }
      if (is_join_phi) continue;
      for (auto& op : inst.val_ops) {
        for (int k = 0; k < 6; ++k) {
          if (op == taps[k].phi_val) {
            op = join_phis[k];
            break;
          }
        }
      }
    }
  }

  // 7. Insert fast_blk and slow_entry right after taps[0].hdr_bb, and slow_end right before taps[5].merge_bb
  std::vector<IrBlock> new_blocks;
  new_blocks.reserve(fb.blocks.size() + 3);
  for (auto& blk : fb.blocks) {
    if (blk.id == taps[5].merge_bb) {
      new_blocks.push_back(std::move(slow_end));
    }
    bool is_h0 = (blk.id == taps[0].hdr_bb);
    new_blocks.push_back(std::move(blk));
    if (is_h0) {
      new_blocks.push_back(std::move(fast_blk));
      new_blocks.push_back(std::move(slow_entry));
    }
  }
  fb.blocks = std::move(new_blocks);

  // 8. Serialize back to DXBC with retail modified-MD5 hash
  std::vector<BcNode> out_roots;
  if (!mod.serialize_to_bc(out_roots)) return false;
  std::vector<std::uint8_t> out_bc;
  if (!encode_bitcode(out_roots, out_bc)) return false;
  if (!replace_dxil_bitcode(container, out_bc)) return false;
  return serialize_dxbc(container, dxbc_out);
}

} // namespace ep::dxil

#ifndef EP_DXIL_STANDALONE_TEST
namespace ep::patches {
namespace {

constexpr const char* kTag = "ShaderLumenGdfNormalHoist";

ep::dxil::ComputeShaderPass g_pass{
    .name = kTag,
    .entry_name = {},
    .transform = &ep::dxil::transform_lumen_gdf_normal_hoist,
};

int set_enabled(bool enable) {
  return ep::dxil::set_compute_shader_pass_enabled(&g_pass, enable);
}

void report_stats(FILE* out) {
  std::fprintf(out, "[%s]\nMatched=%lld\nTransformed=%lld\nSkipped=%lld\n", kTag,
               static_cast<long long>(g_pass.matched.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.transformed.load(std::memory_order_relaxed)),
               static_cast<long long>(g_pass.skipped.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = kTag,
        .subsystem = "Shaders",
        .summary = "Hoist Lumen GDF 6-tap central-difference page-table loads and parallelize all-valid 3D atlas samples",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Lossless,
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

void register_shader_lumen_gdf_normal_hoist() { register_patch(&g_patch); }

} // namespace ep::patches
#endif
