// ShaderAllocaScalarize:
// DXC frequently lowers small fixed-size local HLSL arrays (such as uint[4] / uint[6] in Lumen
// voxel/probe object-grid tracing and float[4] in Nanite MainCS material evaluation) into stack
// `alloca [N x T]` allocations whenever indexed dynamically, even when all N elements are written
// once in a single dominating block. On NVIDIA GPUs, those small allocas force local memory
// (LMEM) stack frames and load/store latency.
//
// This pass matches any small `alloca [N x i32/f32]` (2 <= N <= 8) where:
//   - Every use is a 2-index GEP `gep alloca, 0, idx` (zero pointer escapes, calls, or atomics)
//   - All stores occur in a single basic block S, writing every slot 0..N-1 exactly once
//   - Every load occurs in a block L dominated by S (and after all stores if L == S)
// and replaces every load with an exact SSA `icmp eq` + `select` chain over the stored values
// (handling 32-bit `i32* <-> f32*` pointer bitcasts via value `bitcast`), then removes the dead
// stores, GEPs, bitcasts, and `alloca`. Strictly bit-exact (0 ULP), zero new memory or barriers.

#include "patches/shader_transforms.hpp"
#include "runtime/dxbc.hpp"
#include "runtime/dxil_bc.hpp"
#include "runtime/dxil_ir.hpp"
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

std::unordered_map<std::uint32_t, std::unordered_set<std::uint32_t>> compute_dominators(
    const IrFunctionBody& fb) {
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> preds;
  std::vector<std::uint32_t> order;
  std::unordered_set<std::uint32_t> reachable;
  if (!fb.blocks.empty()) {
    std::queue<std::uint32_t> q;
    q.push(fb.blocks[0].id);
    reachable.insert(fb.blocks[0].id);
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
          if (reachable.insert(s).second) q.push(s);
        }
      }
    }
  }

  std::unordered_map<std::uint32_t, std::unordered_set<std::uint32_t>> dom;
  if (order.empty()) return dom;
  dom[order[0]] = {order[0]};
  for (std::size_t i = 1; i < order.size(); ++i) dom[order[i]] = reachable;

  bool changed = true;
  while (changed) {
    changed = false;
    for (std::size_t i = 1; i < order.size(); ++i) {
      std::uint32_t b = order[i];
      const auto& ps = preds[b];
      if (ps.empty()) continue;
      std::unordered_set<std::uint32_t> next = dom[ps[0]];
      for (std::size_t pi = 1; pi < ps.size(); ++pi) {
        const auto& dp = dom[ps[pi]];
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

bool is_gep_code(std::uint32_t code) {
  return code == kFcGep || code == kFcGepOld || code == kFcInboundsGepOld;
}

bool is_store_code(std::uint32_t code) { return code == kFcStore || code == kFcStoreOld; }

bool is_32bit_scalar(const DxilModule& mod, std::uint32_t ty_id) {
  if (ty_id >= mod.types.size()) return false;
  const auto& t = mod.types[ty_id];
  return (t.kind == kTyFloat) || (t.kind == kTyInt && t.width_or_space == 32);
}

struct AllocaCandidate {
  std::uint32_t alloca_val = kInvalidId;
  std::uint32_t alloca_bb = kInvalidId;
  std::uint32_t elem_ty = kInvalidId;
  std::uint32_t count = 0;

  std::uint32_t store_bb = kInvalidId;
  std::size_t last_store_idx = 0;
  std::vector<std::uint32_t> slot_val;    // raw stored value per slot 0..N-1
  std::vector<std::uint32_t> slot_val_ty; // type of stored value (elem_ty or bitcast-32)

  struct LoadSite {
    std::uint32_t bb = kInvalidId;
    std::uint32_t load_val = kInvalidId;
    std::uint32_t load_ty = kInvalidId;
    std::uint32_t idx_val = kInvalidId;
  };
  std::vector<LoadSite> loads;
  std::unordered_set<std::uint32_t> dead_vals; // alloca, geps, ptr bitcasts
  std::unordered_set<std::uint32_t> dead_store_ptrs;
};

bool is_lumen_trace_entry(std::string_view name) {
  return name == "ScreenProbeTraceVoxelsCS" || name == "ReflectionTraceVoxelsCS" ||
         name == "TraceFromProbesCS" || name == "LumenRadiosityDistanceFieldTracingCS" ||
         name == "TranslucencyVolumeTraceVoxelsCS";
}

} // namespace

bool transform_alloca_scalarize(std::span<const std::uint8_t> dxbc_in,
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

  // Quick check: any small [N x i32/f32] alloca?
  std::vector<std::pair<std::uint32_t, std::uint32_t>> cand_allocas; // (val_id, bb_id)
  for (const auto& blk : fb.blocks) {
    for (const auto& inst : blk.insts) {
      if (inst.code != kFcAlloca || inst.val_id == kInvalidId) continue;
      if (inst.type_id >= mod.types.size()) continue;
      const auto& pty = mod.types[inst.type_id];
      if (pty.kind != kTyPointer || pty.width_or_space != 0) continue;
      if (pty.elem_ty >= mod.types.size()) continue;
      const auto& aty = mod.types[pty.elem_ty];
      if (aty.kind != kTyArray || aty.count < 2 || aty.count > 8) continue;
      if (!is_32bit_scalar(mod, aty.elem_ty)) continue;
      cand_allocas.emplace_back(inst.val_id, blk.id);
    }
  }
  if (cand_allocas.empty()) return false;

  auto doms = compute_dominators(fb);

  // Build use map: val_id -> list of (bb_id, inst_idx)
  struct UseRef {
    std::uint32_t bb;
    std::size_t idx;
  };
  std::unordered_map<std::uint32_t, std::vector<UseRef>> uses;
  for (const auto& blk : fb.blocks) {
    for (std::size_t i = 0; i < blk.insts.size(); ++i) {
      for (std::uint32_t op : blk.insts[i].val_ops) {
        uses[op].push_back({blk.id, i});
      }
    }
  }

  std::vector<AllocaCandidate> approved;
  for (auto [aid, abb] : cand_allocas) {
    const IrBlock* ablk = fb.find_block(abb);
    if (!ablk) continue;
    const IrInst* ainst = nullptr;
    for (const auto& inst : ablk->insts) {
      if (inst.val_id == aid) {
        ainst = &inst;
        break;
      }
    }
    if (!ainst) continue;
    const auto& aty = mod.types[mod.types[ainst->type_id].elem_ty];
    std::uint32_t N = static_cast<std::uint32_t>(aty.count);
    std::uint32_t elem_ty = aty.elem_ty;

    AllocaCandidate ac{};
    ac.alloca_val = aid;
    ac.alloca_bb = abb;
    ac.elem_ty = elem_ty;
    ac.count = N;
    ac.slot_val.assign(N, kInvalidId);
    ac.slot_val_ty.assign(N, kInvalidId);
    ac.dead_vals.insert(aid);

    bool ok = true;
    std::vector<int> slot_writes(N, 0);
    std::vector<std::pair<std::uint32_t, std::size_t>> load_locs;

    auto process_ptr_users = [&](std::uint32_t ptr_val, std::uint32_t idx_val, bool idx_is_const,
                                 std::uint32_t const_idx, bool allow_bitcast) -> bool {
      auto it = uses.find(ptr_val);
      if (it == uses.end()) return true;
      for (const auto& u : it->second) {
        const IrBlock* ublk = fb.find_block(u.bb);
        const auto& ui = ublk->insts[u.idx];
        if (allow_bitcast && ui.code == kFcCast && !ui.imm_ops.empty() &&
            ui.imm_ops.back() == kCastBitCast && ui.val_ops.size() == 1 &&
            ui.val_ops[0] == ptr_val && ui.val_id != kInvalidId) {
          // Verify bitcast target is pointer to 32-bit scalar in addrspace 0
          if (ui.type_id >= mod.types.size()) return false;
          const auto& bpty = mod.types[ui.type_id];
          if (bpty.kind != kTyPointer || bpty.width_or_space != 0 ||
              !is_32bit_scalar(mod, bpty.elem_ty)) {
            return false;
          }
          ac.dead_vals.insert(ui.val_id);
          // Process users of this bitcast (no nested bitcasts)
          auto bit = uses.find(ui.val_id);
          if (bit == uses.end()) continue;
          for (const auto& bu : bit->second) {
            const IrBlock* bblk = fb.find_block(bu.bb);
            const auto& bui = bblk->insts[bu.idx];
            if (is_store_code(bui.code) && bui.val_ops.size() == 2 && bui.val_ops[0] == ui.val_id) {
              // Check non-volatile: store imm_ops = [align, is_volatile] (or [ty, align, is_volatile])
              if (!bui.imm_ops.empty() && bui.imm_ops.back() != 0) return false;
              if (!idx_is_const || const_idx >= N) return false;
              if (ac.store_bb == kInvalidId) ac.store_bb = bu.bb;
              else if (ac.store_bb != bu.bb) return false;
              if (bu.idx > ac.last_store_idx) ac.last_store_idx = bu.idx;
              slot_writes[const_idx]++;
              ac.slot_val[const_idx] = bui.val_ops[1];
              ac.slot_val_ty[const_idx] = mod.val_type(bui.val_ops[1]);
              ac.dead_store_ptrs.insert(ui.val_id);
            } else if (bui.code == kFcLoad && bui.val_ops.size() == 1 && bui.val_ops[0] == ui.val_id) {
              if (bui.imm_ops.size() >= 3 && bui.imm_ops[2] != 0) return false;
              if (bui.val_id == kInvalidId || !is_32bit_scalar(mod, bui.type_id)) return false;
              ac.loads.push_back({bu.bb, bui.val_id, bui.type_id, idx_val});
              load_locs.emplace_back(bu.bb, bu.idx);
            } else {
              return false;
            }
          }
          continue;
        }
        if (is_store_code(ui.code) && ui.val_ops.size() == 2 && ui.val_ops[0] == ptr_val) {
          if (!ui.imm_ops.empty() && ui.imm_ops.back() != 0) return false;
          if (!idx_is_const || const_idx >= N) return false;
          if (ac.store_bb == kInvalidId) ac.store_bb = u.bb;
          else if (ac.store_bb != u.bb) return false;
          if (u.idx > ac.last_store_idx) ac.last_store_idx = u.idx;
          slot_writes[const_idx]++;
          ac.slot_val[const_idx] = ui.val_ops[1];
          ac.slot_val_ty[const_idx] = mod.val_type(ui.val_ops[1]);
          ac.dead_store_ptrs.insert(ptr_val);
        } else if (ui.code == kFcLoad && ui.val_ops.size() == 1 && ui.val_ops[0] == ptr_val) {
          if (ui.imm_ops.size() >= 3 && ui.imm_ops[2] != 0) return false;
          if (ui.val_id == kInvalidId || !is_32bit_scalar(mod, ui.type_id)) return false;
          ac.loads.push_back({u.bb, ui.val_id, ui.type_id, idx_val});
          load_locs.emplace_back(u.bb, u.idx);
        } else {
          return false;
        }
      }
      return true;
    };

    auto uit = uses.find(aid);
    if (uit == uses.end() || uit->second.empty()) continue;
    for (const auto& u : uit->second) {
      const IrBlock* ublk = fb.find_block(u.bb);
      const auto& ui = ublk->insts[u.idx];
      if (!is_gep_code(ui.code) || ui.val_ops.size() != 3 || ui.val_ops[0] != aid ||
          ui.val_id == kInvalidId) {
        ok = false;
        break;
      }
      std::uint32_t z = 0;
      if (!mod.get_const_i32(ui.val_ops[1], z) || z != 0) {
        ok = false;
        break;
      }
      std::uint32_t idx_val = ui.val_ops[2];
      std::uint32_t cidx = 0;
      bool is_c = mod.get_const_i32(idx_val, cidx);
      ac.dead_vals.insert(ui.val_id);
      if (!process_ptr_users(ui.val_id, idx_val, is_c, cidx, true)) {
        ok = false;
        break;
      }
    }
    if (!ok || ac.store_bb == kInvalidId || ac.loads.empty()) continue;

    // Require every slot 0..N-1 written exactly once in store_bb
    for (std::uint32_t k = 0; k < N; ++k) {
      if (slot_writes[k] != 1 || ac.slot_val[k] == kInvalidId ||
          !is_32bit_scalar(mod, ac.slot_val_ty[k])) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;

    // Require store_bb dominates every load block (and if load is in store_bb, it occurs after last_store_idx).
    // Also require at least one cross-block load: same-block allocas are already scalarized by GPU drivers,
    // whereas cross-block allocas (e.g. Lumen object-grid uint4/uint6 arrays loaded inside trace loops)
    // spill to GPU local memory (LMEM).
    bool has_cross_block_load = false;
    for (auto [lbb, lidx] : load_locs) {
      if (lbb == ac.store_bb) {
        if (lidx <= ac.last_store_idx) {
          ok = false;
          break;
        }
      } else {
        has_cross_block_load = true;
        auto dit = doms.find(lbb);
        if (dit == doms.end() || !dit->second.contains(ac.store_bb)) {
          ok = false;
          break;
        }
      }
    }
    if (!ok || !has_cross_block_load) continue;

    // Verify every load index is an i32 (or integer)
    for (const auto& ls : ac.loads) {
      std::uint32_t ity = mod.val_type(ls.idx_val);
      if (ity >= mod.types.size() || mod.types[ity].kind != kTyInt ||
          mod.types[ity].width_or_space != 32) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;

    approved.push_back(std::move(ac));
  }

  if (approved.empty()) return false;

  // ===== Apply scalarization for all approved allocas =====
  std::unordered_set<std::uint32_t> all_dead_vals;
  std::unordered_set<std::uint32_t> all_dead_store_ptrs;
  // Map load_val -> (AllocaCandidate*, LoadSite*)
  struct LoadReplace {
    const AllocaCandidate* ac;
    std::uint32_t load_ty;
    std::uint32_t idx_val;
  };
  std::unordered_map<std::uint32_t, LoadReplace> load_map;
  // Canonicalized slot values per candidate (bitcasted to elem_ty immediately after that
  // candidate's own final store so interleaved store/load blocks always preserve SSA dominance).
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> cand_canon_vals;
  auto make_loc_key = [](std::uint32_t bb, std::size_t idx) -> std::uint64_t {
    return (static_cast<std::uint64_t>(bb) << 32) | static_cast<std::uint32_t>(idx);
  };
  std::unordered_map<std::uint64_t, std::vector<IrInst>> bitcasts_at_loc;

  for (const auto& ac : approved) {
    for (std::uint32_t v : ac.dead_vals) all_dead_vals.insert(v);
    for (std::uint32_t p : ac.dead_store_ptrs) all_dead_store_ptrs.insert(p);

    std::vector<std::uint32_t> cvals(ac.count);
    for (std::uint32_t k = 0; k < ac.count; ++k) {
      if (ac.slot_val_ty[k] == ac.elem_ty) {
        cvals[k] = ac.slot_val[k];
      } else {
        IrInst bc_inst = mod.make_cast(kCastBitCast, ac.elem_ty, ac.slot_val[k]);
        cvals[k] = bc_inst.val_id;
        bitcasts_at_loc[make_loc_key(ac.store_bb, ac.last_store_idx)].push_back(std::move(bc_inst));
      }
    }
    cand_canon_vals[ac.alloca_val] = std::move(cvals);

    for (const auto& ls : ac.loads) {
      load_map[ls.load_val] = {&ac, ls.load_ty, ls.idx_val};
    }
  }

  // Rewrite instructions block by block
  std::unordered_map<std::uint32_t, std::uint32_t> val_remap;
  for (auto& blk : fb.blocks) {
    std::vector<IrInst> out;
    out.reserve(blk.insts.size() + 16);

    for (std::size_t i = 0; i < blk.insts.size(); ++i) {
      auto& inst = blk.insts[i];
      bool drop = false;
      if (inst.val_id != kInvalidId && all_dead_vals.contains(inst.val_id)) {
        drop = true;
      } else if (is_store_code(inst.code) && !inst.val_ops.empty() &&
                 all_dead_store_ptrs.contains(inst.val_ops[0])) {
        drop = true;
      } else if (inst.code == kFcLoad && inst.val_id != kInvalidId) {
        if (auto lit = load_map.find(inst.val_id); lit != load_map.end()) {
          const auto& lr = lit->second;
          const auto& cvals = cand_canon_vals[lr.ac->alloca_val];
          // Check if index is a constant in [0..N-1]
          std::uint32_t cidx = 0;
          std::uint32_t res_v = kInvalidId;
          if (mod.get_const_i32(lr.idx_val, cidx) && cidx < lr.ac->count) {
            res_v = cvals[cidx];
          } else {
            res_v = cvals[0];
            for (std::uint32_t k = 1; k < lr.ac->count; ++k) {
              std::uint32_t ck = mod.get_or_add_const_i32(k);
              IrInst eq = mod.make_icmp(kIcmpEq, lr.idx_val, ck);
              std::uint32_t eq_v = eq.val_id;
              out.push_back(std::move(eq));
              IrInst sel = mod.make_select(lr.ac->elem_ty, cvals[k], res_v, eq_v);
              res_v = sel.val_id;
              out.push_back(std::move(sel));
            }
          }
          if (lr.load_ty != lr.ac->elem_ty) {
            IrInst bc_out = mod.make_cast(kCastBitCast, lr.load_ty, res_v);
            res_v = bc_out.val_id;
            out.push_back(std::move(bc_out));
          }
          val_remap[inst.val_id] = res_v;
          drop = true;
        }
      }

      if (!drop) out.push_back(std::move(inst));

      if (auto bit = bitcasts_at_loc.find(make_loc_key(blk.id, i)); bit != bitcasts_at_loc.end()) {
        for (auto& bci : bit->second) {
          out.push_back(std::move(bci));
        }
      }
    }
    blk.insts = std::move(out);
  }

  // Remap all uses of replaced loads with full chain resolution and cycle guard
  auto resolve_remap = [&](std::uint32_t v) -> std::uint32_t {
    std::unordered_set<std::uint32_t> visited;
    while (true) {
      auto it = val_remap.find(v);
      if (it == val_remap.end() || !visited.insert(v).second) break;
      v = it->second;
    }
    return v;
  };
  for (auto& blk : fb.blocks) {
    for (auto& inst : blk.insts) {
      for (auto& op : inst.val_ops) {
        op = resolve_remap(op);
      }
    }
  }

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

constexpr const char* kTag = "ShaderAllocaScalarize";

ep::dxil::ComputeShaderPass g_pass{
    .name = kTag,
    .entry_name = {},
    .transform = &ep::dxil::transform_alloca_scalarize,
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
        .summary = "Scalarize write-once small local DXIL array allocas into SSA selects to eliminate GPU local-memory spills",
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

void register_shader_alloca_scalarize() { register_patch(&g_patch); }

} // namespace ep::patches
#endif
