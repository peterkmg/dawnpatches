#include "runtime/dxil_ir.hpp"
#include <algorithm>
#include <cstring>

namespace ep::dxil {

namespace {

enum ModuleCode : std::uint32_t {
  kMcVersion = 1,
  kMcGlobalVar = 7,
  kMcFunction = 8,
  kMcAlias = 9,
};

enum TypeCode : std::uint32_t {
  kTcNumEntry = 1,
  kTcVoid = 2,
  kTcFloat = 3,
  kTcDouble = 4,
  kTcLabel = 5,
  kTcOpaque = 6,
  kTcInteger = 7,
  kTcPointer = 8,
  kTcHalf = 10,
  kTcArray = 11,
  kTcVector = 12,
  kTcMetadata = 16,
  kTcStructAnon = 18,
  kTcStructName = 19,
  kTcStructNamed = 20,
  kTcFunction = 21,
};

enum CstCode : std::uint32_t {
  kCstSetType = 1,
  kCstNull = 2,
  kCstUndef = 3,
  kCstInteger = 4,
  kCstWideInteger = 5,
  kCstFloat = 6,
  kCstAggregate = 7,
  kCstString = 8,
  kCstCString = 9,
  kCstCeBinop = 10,
  kCstCeCast = 11,
  kCstCeGep = 12,
  kCstCeSelect = 13,
  kCstCeExtractElt = 14,
  kCstCeInsertElt = 15,
  kCstCeShuffleVec = 16,
  kCstCeCmp = 17,
  kCstCeShufVecEx = 19,
  kCstCeInboundsGep = 20,
  kCstBlockAddress = 21,
  kCstData = 22,
};

enum MdCode : std::uint32_t {
  kMdString = 1,
  kMdValue = 2,
  kMdNode = 3,
  kMdName = 4,
  kMdDistinctNode = 5,
  kMdKind = 6,
  kMdNamedNode = 10,
  kMdAttachment = 11,
};

constexpr std::uint64_t kCallExplicitTypeBit = 1ULL << 15;

bool is_terminator_code(std::uint32_t code) {
  return code == kFcRet || code == kFcBr || code == kFcSwitch || code == kFcUnreachable;
}

bool md_record_has_index(std::uint32_t code) {
  // In LLVM 3.7 METADATA_BLOCK, NAME (4), KIND (6), and NAMED_NODE (10) do NOT consume a metadata ID!
  // WAIT: Verify against bc/module.cpp! In bc/module.cpp:
  //   parse_metadata_block increments index for EVERY child!
  //   WAIT A SECOND! Let's check LLVM 3.7 BitcodeReader.cpp vs dxil-spirv!
  return code != kMdName && code != kMdKind && code != kMdNamedNode;
}

} // namespace

IrBlock* IrFunctionBody::find_block(std::uint32_t bb_id) {
  for (auto& bb : blocks) {
    if (bb.id == bb_id) return &bb;
  }
  return nullptr;
}

const IrBlock* IrFunctionBody::find_block(std::uint32_t bb_id) const {
  for (const auto& bb : blocks) {
    if (bb.id == bb_id) return &bb;
  }
  return nullptr;
}

IrBlock& IrFunctionBody::append_block() {
  IrBlock bb{};
  bb.id = next_bb_id++;
  blocks.push_back(std::move(bb));
  return blocks.back();
}

void IrFunctionBody::replace_all_uses(std::uint32_t old_v, std::uint32_t new_v) {
  for (auto& bb : blocks) {
    for (auto& inst : bb.insts) {
      for (auto& op : inst.val_ops) {
        if (op == old_v) op = new_v;
      }
    }
  }
}

std::uint32_t DxilModule::alloc_val(std::uint32_t type_id, ValKind kind) {
  auto id = static_cast<std::uint32_t>(val_types.size());
  val_types.push_back(type_id);
  val_kinds.push_back(kind);
  return id;
}

std::uint32_t DxilModule::val_type(std::uint32_t val_id) const {
  if (val_id >= val_types.size()) return kInvalidId;
  return val_types[val_id];
}

std::uint32_t DxilModule::find_void_ty() const {
  for (std::uint32_t i = 0; i < types.size(); ++i) {
    if (types[i].kind == kTyVoid) return i;
  }
  return kInvalidId;
}

std::uint32_t DxilModule::find_int_ty(std::uint32_t bits) const {
  for (std::uint32_t i = 0; i < types.size(); ++i) {
    if (types[i].kind == kTyInt && types[i].width_or_space == bits) return i;
  }
  return kInvalidId;
}

std::uint32_t DxilModule::find_float_ty() const {
  for (std::uint32_t i = 0; i < types.size(); ++i) {
    if (types[i].kind == kTyFloat) return i;
  }
  return kInvalidId;
}

std::uint32_t DxilModule::find_ptr_ty(std::uint32_t elem_ty, std::uint32_t addrspace) const {
  for (std::uint32_t i = 0; i < types.size(); ++i) {
    if (types[i].kind == kTyPointer && types[i].elem_ty == elem_ty &&
        types[i].width_or_space == addrspace) {
      return i;
    }
  }
  return kInvalidId;
}

std::uint32_t DxilModule::find_array_ty(std::uint32_t elem_ty, std::uint64_t count) const {
  for (std::uint32_t i = 0; i < types.size(); ++i) {
    if (types[i].kind == kTyArray && types[i].elem_ty == elem_ty && types[i].count == count) {
      return i;
    }
  }
  return kInvalidId;
}

std::uint32_t DxilModule::find_func_ty(std::uint32_t ret_ty,
                                       const std::vector<std::uint32_t>& params) const {
  for (std::uint32_t i = 0; i < types.size(); ++i) {
    if (types[i].kind == kTyFunction && !types[i].is_vararg && types[i].elem_ty == ret_ty &&
        types[i].members == params) {
      return i;
    }
  }
  return kInvalidId;
}

std::uint32_t DxilModule::get_or_add_int_ty(std::uint32_t bits) {
  if (auto id = find_int_ty(bits); id != kInvalidId) return id;
  IrType t{};
  t.kind = kTyInt;
  t.width_or_space = bits;
  types.push_back(std::move(t));
  return static_cast<std::uint32_t>(types.size() - 1);
}

std::uint32_t DxilModule::get_or_add_float_ty() {
  if (auto id = find_float_ty(); id != kInvalidId) return id;
  IrType t{};
  t.kind = kTyFloat;
  types.push_back(std::move(t));
  return static_cast<std::uint32_t>(types.size() - 1);
}

std::uint32_t DxilModule::get_or_add_ptr_ty(std::uint32_t elem_ty, std::uint32_t addrspace) {
  if (auto id = find_ptr_ty(elem_ty, addrspace); id != kInvalidId) return id;
  IrType t{};
  t.kind = kTyPointer;
  t.elem_ty = elem_ty;
  t.width_or_space = addrspace;
  types.push_back(std::move(t));
  return static_cast<std::uint32_t>(types.size() - 1);
}

std::uint32_t DxilModule::get_or_add_array_ty(std::uint32_t elem_ty, std::uint64_t count) {
  if (auto id = find_array_ty(elem_ty, count); id != kInvalidId) return id;
  IrType t{};
  t.kind = kTyArray;
  t.elem_ty = elem_ty;
  t.count = count;
  types.push_back(std::move(t));
  return static_cast<std::uint32_t>(types.size() - 1);
}

std::uint32_t DxilModule::get_or_add_func_ty(std::uint32_t ret_ty,
                                             const std::vector<std::uint32_t>& params) {
  if (auto id = find_func_ty(ret_ty, params); id != kInvalidId) return id;
  IrType t{};
  t.kind = kTyFunction;
  t.elem_ty = ret_ty;
  t.members = params;
  types.push_back(std::move(t));
  return static_cast<std::uint32_t>(types.size() - 1);
}

std::uint32_t DxilModule::get_or_add_const_i32(std::uint32_t v) {
  std::uint32_t i32_ty = get_or_add_int_ty(32);
  for (const auto& c : consts) {
    if (c.type_id != i32_ty) continue;
    if (v == 0 && c.code == kCstNull) return c.val_id;
    if (c.code == kCstInteger && !c.raw_ops.empty()) {
      auto dec = static_cast<std::uint32_t>(decode_svbr(c.raw_ops[0]));
      if (dec == v) return c.val_id;
    }
  }
  IrConstant c{};
  c.type_id = i32_ty;
  c.val_id = alloc_val(i32_ty, ValKind::Constant);
  if (v == 0) {
    c.code = kCstNull;
  } else {
    c.code = kCstInteger;
    // Sign-extend 32-bit value for LLVM SVBR encoding
    auto sv = static_cast<std::int64_t>(static_cast<std::int32_t>(v));
    c.raw_ops.push_back(encode_svbr(sv));
  }
  consts.push_back(std::move(c));
  return consts.back().val_id;
}

std::uint32_t DxilModule::get_or_add_const_i1(bool v) {
  std::uint32_t i1_ty = get_or_add_int_ty(1);
  for (const auto& c : consts) {
    if (c.type_id != i1_ty) continue;
    if (!v && c.code == kCstNull) return c.val_id;
    if (c.code == kCstInteger && !c.raw_ops.empty()) {
      bool b = (decode_svbr(c.raw_ops[0]) & 1) != 0;
      if (b == v) return c.val_id;
    }
  }
  IrConstant c{};
  c.type_id = i1_ty;
  c.val_id = alloc_val(i1_ty, ValKind::Constant);
  if (!v) {
    c.code = kCstNull;
  } else {
    c.code = kCstInteger;
    c.raw_ops.push_back(encode_svbr(1));
  }
  consts.push_back(std::move(c));
  return consts.back().val_id;
}

std::uint32_t DxilModule::get_or_add_const_f32_bits(std::uint32_t bits) {
  std::uint32_t f32_ty = get_or_add_float_ty();
  for (const auto& c : consts) {
    if (c.type_id != f32_ty) continue;
    if (bits == 0 && c.code == kCstNull) return c.val_id;
    if (c.code == kCstFloat && !c.raw_ops.empty() && static_cast<std::uint32_t>(c.raw_ops[0]) == bits) {
      return c.val_id;
    }
  }
  IrConstant c{};
  c.type_id = f32_ty;
  c.val_id = alloc_val(f32_ty, ValKind::Constant);
  if (bits == 0) {
    c.code = kCstNull;
  } else {
    c.code = kCstFloat;
    c.raw_ops.push_back(bits);
  }
  consts.push_back(std::move(c));
  return consts.back().val_id;
}

std::uint32_t DxilModule::get_or_add_undef(std::uint32_t type_id) {
  for (const auto& c : consts) {
    if (c.type_id == type_id && c.code == kCstUndef) return c.val_id;
  }
  IrConstant c{};
  c.type_id = type_id;
  c.val_id = alloc_val(type_id, ValKind::Constant);
  c.code = kCstUndef;
  consts.push_back(std::move(c));
  return consts.back().val_id;
}

bool DxilModule::get_const_i32(std::uint32_t val_id, std::uint32_t& out) const {
  if (val_id >= val_kinds.size() || val_kinds[val_id] != ValKind::Constant) return false;
  auto check = [&](const std::vector<IrConstant>& list) -> bool {
    for (const auto& c : list) {
      if (c.val_id != val_id) continue;
      if (c.type_id >= types.size() || types[c.type_id].kind != kTyInt) return false;
      if (c.code == kCstNull) {
        out = 0;
        return true;
      }
      if (c.code == kCstInteger && !c.raw_ops.empty()) {
        out = static_cast<std::uint32_t>(decode_svbr(c.raw_ops[0]));
        return true;
      }
      return false;
    }
    return false;
  };
  if (check(consts)) return true;
  for (const auto& b : bodies) {
    if (check(b.local_consts)) return true;
  }
  return false;
}

bool DxilModule::get_const_f32_bits(std::uint32_t val_id, std::uint32_t& out) const {
  if (val_id >= val_kinds.size() || val_kinds[val_id] != ValKind::Constant) return false;
  auto check = [&](const std::vector<IrConstant>& list) -> bool {
    for (const auto& c : list) {
      if (c.val_id != val_id) continue;
      if (c.type_id >= types.size() || types[c.type_id].kind != kTyFloat) return false;
      if (c.code == kCstNull) {
        out = 0;
        return true;
      }
      if (c.code == kCstFloat && !c.raw_ops.empty()) {
        out = static_cast<std::uint32_t>(c.raw_ops[0]);
        return true;
      }
      return false;
    }
    return false;
  };
  if (check(consts)) return true;
  for (const auto& b : bodies) {
    if (check(b.local_consts)) return true;
  }
  return false;
}

std::uint32_t DxilModule::find_func_by_name(std::string_view name) const {
  for (const auto& fn : funcs) {
    if (fn.name == name) return fn.val_id;
  }
  return kInvalidId;
}

std::uint32_t DxilModule::get_or_add_dxop_decl(std::string_view name, std::uint32_t ret_ty,
                                               const std::vector<std::uint32_t>& param_tys,
                                               std::uint64_t param_attr) {
  if (auto existing = find_func_by_name(name); existing != kInvalidId) return existing;
  std::uint32_t fty = get_or_add_func_ty(ret_ty, param_tys);
  std::uint32_t pty = get_or_add_ptr_ty(fty, 0);

  IrFuncDecl fn{};
  fn.func_ty = fty;
  fn.ptr_ty = pty;
  fn.is_proto = true;
  fn.name = std::string(name);
  fn.val_id = alloc_val(pty, ValKind::Function);
  // MODULE_CODE_FUNCTION: [type(ptr_ty), cc=0, isproto=1, linkage=0(external), paramattr, align=0, sec=0, vis=0]
  fn.raw_ops = {pty, 0, 1, 0, param_attr, 0, 0, 0};
  funcs.push_back(std::move(fn));
  symtab.emplace_back(funcs.back().val_id, std::string(name));
  return funcs.back().val_id;
}

std::uint32_t DxilModule::add_groupshared_array(std::uint32_t elem_ty, std::uint64_t count,
                                                std::uint32_t align_bytes) {
  std::uint32_t arr_ty = get_or_add_array_ty(elem_ty, count);
  std::uint32_t ptr_ty = get_or_add_ptr_ty(arr_ty, 3);
  std::uint32_t undef_init = get_or_add_undef(arr_ty);

  std::uint64_t align_enc = 0;
  if (align_bytes > 0) {
    std::uint32_t lg = 0;
    std::uint32_t v = align_bytes;
    while (v > 1) {
      v >>= 1;
      ++lg;
    }
    align_enc = lg + 1;
  }

  IrGlobalVar gv{};
  gv.pointee_ty = arr_ty;
  gv.ptr_ty = ptr_ty;
  gv.addrspace = 3;
  gv.is_const = false;
  gv.explicit_type = true;
  gv.init_val = undef_init;
  gv.linkage = 3; // InternalLinkage in LLVM 3.7 bitcode
  gv.alignment = align_enc;
  // LLVM 3.7 BitcodeReader::ParseModule requires >= 6 operands for GLOBALVAR (op5 = section index 0).
  gv.extra_ops = {0};
  gv.val_id = alloc_val(ptr_ty, ValKind::GlobalVar);
  globals.push_back(std::move(gv));
  return globals.back().val_id;
}

bool DxilModule::resize_global_array(std::uint32_t global_val_id, std::uint64_t new_count) {
  for (auto& gv : globals) {
    if (gv.val_id != global_val_id) continue;
    if (gv.pointee_ty >= types.size() || types[gv.pointee_ty].kind != kTyArray) return false;
    std::uint32_t elem_ty = types[gv.pointee_ty].elem_ty;
    std::uint32_t new_arr_ty = get_or_add_array_ty(elem_ty, new_count);
    std::uint32_t new_ptr_ty = get_or_add_ptr_ty(new_arr_ty, gv.addrspace);
    gv.pointee_ty = new_arr_ty;
    gv.ptr_ty = new_ptr_ty;
    val_types[gv.val_id] = new_ptr_ty;
    if (gv.init_val != kInvalidId) {
      gv.init_val = get_or_add_undef(new_arr_ty);
    }
    return true;
  }
  return false;
}

std::uint32_t DxilModule::get_or_add_md_kind(std::string_view name) {
  std::uint32_t max_id = 0;
  for (const auto& [k, v] : md_kinds) {
    if (v == name) return k;
    if (k > max_id) max_id = k;
  }
  std::uint32_t new_id = max_id + 1;
  md_kinds[new_id] = std::string(name);
  IrMetadata m{};
  m.code = kMdKind;
  m.ops.push_back(new_id);
  for (char ch : name) m.ops.push_back(static_cast<std::uint8_t>(ch));
  // Insert METADATA_KIND at the end of METADATA_BLOCK (LLVM accepts METADATA_KIND anywhere in METADATA_BLOCK,
  // wait: bc/module.cpp assigns sequential record index to EVERY record in METADATA_BLOCK!
  // Let's keep md_records index == LLVM metadata index by placing KIND at end where no node references it!)
  md_records.push_back(std::move(m));
  return new_id;
}

std::uint32_t DxilModule::add_md_string(std::string_view s) {
  // Count existing indexed metadata records (Wait: verify how LLVM 3.7 indexes metadata!)
  // In LLVM 3.7 BitcodeReader: NextMDValueNo increments ONLY for STRING/VALUE/NODE/DISTINCT_NODE/OLD_NODE/DEBUG!
  // Wait: in dxil-spirv bc/module.cpp:1084:
  //   unsigned index = 0; for (auto& child : entry.children) parse_metadata_record(child, index++);
  // WHOA!! STOP AND CHECK THIS!!
  // Why did dxil-spirv use `index++` for EVERY child in METADATA_BLOCK?
  // Because in LLVM 3.7 BitcodeWriter, METADATA_KIND and METADATA_NAME/NAMED_NODE are ALWAYS emitted
  // AT THE VERY END of METADATA_BLOCK (after all indexed metadata nodes)!
  // So inserting new indexed metadata nodes BEFORE the trailing NAME/NAMED_NODE/KIND records keeps
  // BOTH LLVM 3.7 BitcodeReader AND dxil-spirv 100% in agreement on metadata indices!!
  std::size_t insert_pos = md_records.size();
  while (insert_pos > 0 && !md_record_has_index(md_records[insert_pos - 1].code)) {
    --insert_pos;
  }
  IrMetadata m{};
  m.code = kMdString;
  for (char ch : s) m.ops.push_back(static_cast<std::uint8_t>(ch));
  md_records.insert(md_records.begin() + static_cast<std::ptrdiff_t>(insert_pos), std::move(m));
  return static_cast<std::uint32_t>(insert_pos);
}

std::uint32_t DxilModule::add_md_value(std::uint32_t val_id) {
  std::size_t insert_pos = md_records.size();
  while (insert_pos > 0 && !md_record_has_index(md_records[insert_pos - 1].code)) {
    --insert_pos;
  }
  IrMetadata m{};
  m.code = kMdValue;
  m.ops = {val_type(val_id), val_id};
  m.val_ref = val_id;
  md_records.insert(md_records.begin() + static_cast<std::ptrdiff_t>(insert_pos), std::move(m));
  return static_cast<std::uint32_t>(insert_pos);
}

std::uint32_t DxilModule::add_md_node(const std::vector<std::uint32_t>& md_indices, bool distinct) {
  std::size_t insert_pos = md_records.size();
  while (insert_pos > 0 && !md_record_has_index(md_records[insert_pos - 1].code)) {
    --insert_pos;
  }
  IrMetadata m{};
  m.code = distinct ? kMdDistinctNode : kMdNode;
  m.ops.reserve(md_indices.size());
  for (std::uint32_t idx : md_indices) {
    // METADATA_NODE operands are 1-based (0 = null)
    m.ops.push_back(idx == kInvalidId ? 0ULL : static_cast<std::uint64_t>(idx + 1));
  }
  md_records.insert(md_records.begin() + static_cast<std::ptrdiff_t>(insert_pos), std::move(m));
  return static_cast<std::uint32_t>(insert_pos);
}

std::uint32_t DxilModule::create_loop_dont_unroll_md() {
  // Emit a 2-operand DXIL-compliant distinct loop node: !L = distinct !{!L, !{!"llvm.loop.unroll.count", i32 1}}.
  // Microsoft DxilValidation rejects > 2 operands on loop metadata, and unroll.count=1 is honored by
  // both Windows D3D12 drivers and default vkd3d-proton (dxil-spirv emits OpLoopMerge DontUnroll).
  std::uint32_t cnt_str = add_md_string("llvm.loop.unroll.count");
  std::uint32_t cnt_one = add_md_value(get_or_add_const_i32(1));
  std::uint32_t cnt_md = add_md_node({cnt_str, cnt_one}, false);

  std::size_t insert_pos = md_records.size();
  while (insert_pos > 0 && !md_record_has_index(md_records[insert_pos - 1].code)) {
    --insert_pos;
  }
  auto loop_id = static_cast<std::uint32_t>(insert_pos);
  IrMetadata m{};
  m.code = kMdDistinctNode;
  m.ops = {static_cast<std::uint64_t>(loop_id + 1), static_cast<std::uint64_t>(cnt_md + 1)};
  md_records.insert(md_records.begin() + static_cast<std::ptrdiff_t>(insert_pos), std::move(m));
  return loop_id;
}

bool DxilModule::set_entry_num_threads(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
  // Locate !dx.entryPoints named metadata -> entry node -> tag list (op[4]) -> tag 4 (NumThreads) -> {x,y,z}
  for (std::size_t i = 0; i + 1 < md_records.size(); ++i) {
    if (md_records[i].code != kMdName) continue;
    BcRecord tmp{};
    tmp.ops = md_records[i].ops;
    if (tmp.as_string() != "dx.entryPoints") continue;
    if (md_records[i + 1].code != kMdNamedNode || md_records[i + 1].ops.empty()) return false;
    auto ep_idx = static_cast<std::size_t>(md_records[i + 1].ops[0]);
    if (ep_idx >= md_records.size() || md_records[ep_idx].ops.size() < 5) return false;
    auto props_op = md_records[ep_idx].ops[4];
    if (props_op == 0) return false;
    auto props_idx = static_cast<std::size_t>(props_op - 1);
    if (props_idx >= md_records.size()) return false;
    const auto& props = md_records[props_idx].ops;
    // Tag/value pairs: find tag == i32 4 (kDxilNumThreadsTag)
    for (std::size_t p = 0; p + 1 < props.size(); p += 2) {
      if (props[p] == 0 || props[p + 1] == 0) continue;
      auto tag_md_idx = static_cast<std::size_t>(props[p] - 1);
      if (tag_md_idx >= md_records.size() || md_records[tag_md_idx].code != kMdValue) continue;
      std::uint32_t tag_val = 0;
      if (!get_const_i32(md_records[tag_md_idx].val_ref, tag_val) || tag_val != 4u) continue;
      auto nt_idx = static_cast<std::size_t>(props[p + 1] - 1);
      if (nt_idx >= md_records.size() || md_records[nt_idx].ops.size() != 3) return false;
      // Build fresh backward-referencing metadata chain (values -> numthreads -> props -> ep)
      // so single-pass readers never encounter forward metadata references and shared constants stay intact.
      std::uint32_t mx = add_md_value(get_or_add_const_i32(x));
      std::uint32_t my = add_md_value(get_or_add_const_i32(y));
      std::uint32_t mz = add_md_value(get_or_add_const_i32(z));
      std::uint32_t new_nt = add_md_node({mx, my, mz}, false);

      // Clone props node with updated NumThreads operand
      std::vector<std::uint32_t> new_props_ops;
      new_props_ops.reserve(md_records[props_idx].ops.size());
      for (std::size_t q = 0; q < md_records[props_idx].ops.size(); ++q) {
        if (q == p + 1) {
          new_props_ops.push_back(new_nt);
        } else {
          std::uint64_t op = md_records[props_idx].ops[q];
          new_props_ops.push_back(op == 0 ? kInvalidId : static_cast<std::uint32_t>(op - 1));
        }
      }
      std::uint32_t new_props = add_md_node(new_props_ops, false);

      // Clone entryPoint node with updated props operand
      std::vector<std::uint32_t> new_ep_ops;
      new_ep_ops.reserve(md_records[ep_idx].ops.size());
      for (std::size_t q = 0; q < md_records[ep_idx].ops.size(); ++q) {
        if (q == 4) {
          new_ep_ops.push_back(new_props);
        } else {
          std::uint64_t op = md_records[ep_idx].ops[q];
          new_ep_ops.push_back(op == 0 ? kInvalidId : static_cast<std::uint32_t>(op - 1));
        }
      }
      std::uint32_t new_ep = add_md_node(new_ep_ops, false);

      // Locate !dx.entryPoints NAMED_NODE again (indices shifted only after insert_pos) and point to new_ep.
      for (std::size_t k = 0; k + 1 < md_records.size(); ++k) {
        if (md_records[k].code != kMdName) continue;
        BcRecord t2{};
        t2.ops = md_records[k].ops;
        if (t2.as_string() == "dx.entryPoints" && md_records[k + 1].code == kMdNamedNode &&
            !md_records[k + 1].ops.empty()) {
          md_records[k + 1].ops[0] = new_ep;
          return true;
        }
      }
      return false;
    }
  }
  return false;
}

IrInst DxilModule::make_binop(BinOpCode op, std::uint32_t ty, std::uint32_t lhs, std::uint32_t rhs,
                              std::uint64_t flags, bool has_flags) {
  IrInst inst{};
  inst.code = kFcBinop;
  inst.type_id = ty;
  inst.val_id = alloc_val(ty, ValKind::Instruction);
  inst.val_ops = {lhs, rhs};
  inst.imm_ops.push_back(static_cast<std::uint64_t>(op));
  if (has_flags) inst.imm_ops.push_back(flags);
  return inst;
}

IrInst DxilModule::make_icmp(ICmpPred pred, std::uint32_t lhs, std::uint32_t rhs) {
  std::uint32_t i1_ty = get_or_add_int_ty(1);
  IrInst inst{};
  inst.code = kFcCmp2;
  inst.type_id = i1_ty;
  inst.val_id = alloc_val(i1_ty, ValKind::Instruction);
  inst.val_ops = {lhs, rhs};
  inst.imm_ops = {static_cast<std::uint64_t>(pred)};
  return inst;
}

IrInst DxilModule::make_cast(CastOpCode op, std::uint32_t dst_ty, std::uint32_t src_val) {
  IrInst inst{};
  inst.code = kFcCast;
  inst.type_id = dst_ty;
  inst.val_id = alloc_val(dst_ty, ValKind::Instruction);
  inst.val_ops = {src_val};
  inst.imm_ops = {dst_ty, static_cast<std::uint64_t>(op)};
  return inst;
}

IrInst DxilModule::make_select(std::uint32_t ty, std::uint32_t true_v, std::uint32_t false_v,
                               std::uint32_t cond_v) {
  IrInst inst{};
  inst.code = kFcVSelect;
  inst.type_id = ty;
  inst.val_id = alloc_val(ty, ValKind::Instruction);
  inst.val_ops = {true_v, false_v, cond_v};
  return inst;
}

IrInst DxilModule::make_gep(bool inbounds, std::uint32_t src_elem_ty, std::uint32_t result_ptr_ty,
                            std::uint32_t base_ptr, const std::vector<std::uint32_t>& indices) {
  IrInst inst{};
  inst.code = kFcGep;
  inst.type_id = result_ptr_ty;
  inst.val_id = alloc_val(result_ptr_ty, ValKind::Instruction);
  inst.val_ops.push_back(base_ptr);
  for (std::uint32_t idx : indices) inst.val_ops.push_back(idx);
  inst.imm_ops = {inbounds ? 1ULL : 0ULL, src_elem_ty};
  return inst;
}

IrInst DxilModule::make_load(std::uint32_t loaded_ty, std::uint32_t ptr_val,
                             std::uint32_t align_log2_plus1, bool is_volatile) {
  IrInst inst{};
  inst.code = kFcLoad;
  inst.type_id = loaded_ty;
  inst.val_id = alloc_val(loaded_ty, ValKind::Instruction);
  inst.val_ops = {ptr_val};
  inst.imm_ops = {loaded_ty, align_log2_plus1, is_volatile ? 1ULL : 0ULL, 1ULL}; // imm_ops[3]=1 => explicit type
  return inst;
}

IrInst DxilModule::make_store(std::uint32_t ptr_val, std::uint32_t val,
                              std::uint32_t align_log2_plus1, bool is_volatile) {
  IrInst inst{};
  inst.code = kFcStore;
  inst.type_id = find_void_ty();
  inst.val_id = kInvalidId;
  inst.val_ops = {ptr_val, val};
  inst.imm_ops = {align_log2_plus1, is_volatile ? 1ULL : 0ULL};
  return inst;
}

IrInst DxilModule::make_call(std::uint32_t callee_val_id, const std::vector<std::uint32_t>& args,
                             std::uint64_t attr, std::uint64_t ccinfo) {
  std::uint32_t callee_ty = val_type(callee_val_id);
  std::uint32_t fty = callee_ty;
  if (fty < types.size() && types[fty].kind == kTyPointer) fty = types[fty].elem_ty;
  std::uint32_t ret_ty = (fty < types.size() && types[fty].kind == kTyFunction) ? types[fty].elem_ty : find_void_ty();
  bool is_void = (ret_ty < types.size() && types[ret_ty].kind == kTyVoid);

  IrInst inst{};
  inst.code = kFcCall;
  inst.type_id = ret_ty;
  inst.val_id = is_void ? kInvalidId : alloc_val(ret_ty, ValKind::Instruction);
  inst.val_ops.push_back(callee_val_id);
  for (std::uint32_t a : args) inst.val_ops.push_back(a);
  // imm_ops: [attr, ccinfo, fty] (always emit explicit type flag if set in ccinfo, else implicit)
  inst.imm_ops = {attr, ccinfo, fty};
  return inst;
}

IrInst DxilModule::make_phi(std::uint32_t ty,
                            const std::vector<std::pair<std::uint32_t, std::uint32_t>>& incoming) {
  IrInst inst{};
  inst.code = kFcPhi;
  inst.type_id = ty;
  inst.val_id = alloc_val(ty, ValKind::Instruction);
  for (const auto& [v, bb] : incoming) {
    inst.val_ops.push_back(v);
    inst.bb_ops.push_back(bb);
  }
  inst.imm_ops = {ty};
  return inst;
}

IrInst DxilModule::make_br(std::uint32_t target_bb) {
  IrInst inst{};
  inst.code = kFcBr;
  inst.type_id = find_void_ty();
  inst.val_id = kInvalidId;
  inst.bb_ops = {target_bb};
  return inst;
}

IrInst DxilModule::make_cond_br(std::uint32_t cond_val, std::uint32_t true_bb, std::uint32_t false_bb) {
  IrInst inst{};
  inst.code = kFcBr;
  inst.type_id = find_void_ty();
  inst.val_id = kInvalidId;
  inst.val_ops = {cond_val};
  inst.bb_ops = {true_bb, false_bb};
  return inst;
}

bool DxilModule::parse_from_bc(const std::vector<BcNode>& top_blocks) {
  *this = {};
  const BcNode* mod = nullptr;
  for (const auto& b : top_blocks) {
    if (b.is_block && b.id == kModule) {
      mod = &b;
      break;
    }
  }
  if (!mod) return false;

  // Pass 1: parse TYPE_BLOCK_ID_NEW and MODULE_CODE_VERSION first.
  for (const auto& ch : mod->children) {
    if (!ch.is_block && ch.rec.code == kMcVersion && !ch.rec.ops.empty()) {
      use_relative_id = (ch.rec.ops[0] == 1);
    } else if (ch.is_block && ch.id == kTypeNew) {
      std::string cur_struct_name;
      for (const auto& tr : ch.children) {
        if (tr.is_block) continue;
        const auto& r = tr.rec;
        if (r.code == kTcNumEntry) continue;
        if (r.code == kTcStructName) {
          cur_struct_name = r.as_string();
          continue;
        }
        IrType t{};
        t.raw_rec = r;
        switch (r.code) {
          case kTcVoid: t.kind = kTyVoid; break;
          case kTcHalf: t.kind = kTyHalf; break;
          case kTcFloat: t.kind = kTyFloat; break;
          case kTcDouble: t.kind = kTyDouble; break;
          case kTcLabel: t.kind = kTyLabel; break;
          case kTcMetadata: t.kind = kTyMetadata; break;
          case kTcOpaque: t.kind = kTyOpaque; break;
          case kTcInteger:
            if (r.ops.empty()) return false;
            t.kind = kTyInt;
            t.width_or_space = static_cast<std::uint32_t>(r.ops[0]);
            break;
          case kTcPointer:
            if (r.ops.empty()) return false;
            t.kind = kTyPointer;
            t.elem_ty = static_cast<std::uint32_t>(r.ops[0]);
            t.width_or_space = r.ops.size() >= 2 ? static_cast<std::uint32_t>(r.ops[1]) : 0;
            break;
          case kTcArray:
            if (r.ops.size() < 2) return false;
            t.kind = kTyArray;
            t.count = r.ops[0];
            t.elem_ty = static_cast<std::uint32_t>(r.ops[1]);
            break;
          case kTcVector:
            if (r.ops.size() < 2) return false;
            t.kind = kTyVector;
            t.count = r.ops[0];
            t.elem_ty = static_cast<std::uint32_t>(r.ops[1]);
            break;
          case kTcStructAnon:
          case kTcStructNamed:
            if (r.ops.empty()) return false;
            t.kind = kTyStruct;
            t.width_or_space = static_cast<std::uint32_t>(r.ops[0]);
            t.is_named_struct = (r.code == kTcStructNamed);
            if (t.is_named_struct) {
              t.struct_name = cur_struct_name;
              cur_struct_name.clear();
            }
            for (std::size_t i = 1; i < r.ops.size(); ++i) {
              t.members.push_back(static_cast<std::uint32_t>(r.ops[i]));
            }
            break;
          case kTcFunction:
            if (r.ops.size() < 2) return false;
            t.kind = kTyFunction;
            t.is_vararg = r.ops[0] != 0;
            t.elem_ty = static_cast<std::uint32_t>(r.ops[1]);
            for (std::size_t i = 2; i < r.ops.size(); ++i) {
              t.members.push_back(static_cast<std::uint32_t>(r.ops[i]));
            }
            break;
          default:
            t.kind = kTyRaw;
            break;
        }
        types.push_back(std::move(t));
      }
    }
  }

  // Pass 2: parse globals, functions, module constants (building the module value table in exact bitcode order).
  std::vector<std::uint32_t> mod_val_order; // maps original bitcode value id -> stable ValId
  std::vector<std::pair<std::size_t, std::uint32_t>> pending_gv_inits;
  std::vector<std::uint32_t> funcs_with_bodies;

  auto parse_const_block = [&](const BcNode& cb, std::vector<IrConstant>& dst,
                               std::vector<std::uint32_t>& val_map, bool is_local) -> bool {
    std::uint32_t cur_ty = find_int_ty(32);
    for (const auto& cr : cb.children) {
      if (cr.is_block) continue;
      const auto& r = cr.rec;
      if (r.code == kCstSetType) {
        if (r.ops.empty() || r.ops[0] >= types.size()) return false;
        cur_ty = static_cast<std::uint32_t>(r.ops[0]);
        continue;
      }
      IrConstant c{};
      c.type_id = cur_ty;
      c.code = r.code;
      c.raw_ops = r.ops;
      c.blob = r.blob;
      c.has_blob = r.has_blob;
      c.is_func_local = is_local;
      c.val_id = alloc_val(cur_ty, ValKind::Constant);
      val_map.push_back(c.val_id);
      dst.push_back(std::move(c));
    }
    return true;
  };

  for (const auto& ch : mod->children) {
    if (!ch.is_block) {
      if (ch.rec.code == kMcGlobalVar) {
        if (ch.rec.ops.size() < 4) return false;
        IrGlobalVar gv{};
        auto raw_ty = static_cast<std::uint32_t>(ch.rec.ops[0]);
        if (raw_ty >= types.size()) return false;
        std::uint64_t flags = ch.rec.ops[1];
        gv.is_const = (flags & 1ULL) != 0;
        gv.explicit_type = (flags & 2ULL) != 0;
        if (gv.explicit_type) {
          gv.pointee_ty = raw_ty;
          gv.addrspace = static_cast<std::uint32_t>(flags >> 2);
          gv.ptr_ty = get_or_add_ptr_ty(gv.pointee_ty, gv.addrspace);
        } else {
          if (types[raw_ty].kind != kTyPointer) return false;
          gv.ptr_ty = raw_ty;
          gv.pointee_ty = types[raw_ty].elem_ty;
          gv.addrspace = types[raw_ty].width_or_space;
        }
        std::uint32_t init_raw = static_cast<std::uint32_t>(ch.rec.ops[2]);
        gv.linkage = ch.rec.ops[3];
        gv.alignment = ch.rec.ops.size() >= 5 ? ch.rec.ops[4] : 0;
        for (std::size_t i = 5; i < ch.rec.ops.size(); ++i) gv.extra_ops.push_back(ch.rec.ops[i]);
        gv.val_id = alloc_val(gv.ptr_ty, ValKind::GlobalVar);
        mod_val_order.push_back(gv.val_id);
        if (init_raw > 0) {
          pending_gv_inits.emplace_back(globals.size(), init_raw - 1);
        }
        globals.push_back(std::move(gv));
        continue;
      }
      if (ch.rec.code == kMcFunction) {
        if (ch.rec.ops.size() < 3) return false;
        auto raw_ty = static_cast<std::uint32_t>(ch.rec.ops[0]);
        if (raw_ty >= types.size()) return false;
        IrFuncDecl fn{};
        fn.raw_ops = ch.rec.ops;
        fn.is_proto = ch.rec.ops[2] != 0;
        if (types[raw_ty].kind == kTyPointer) {
          fn.ptr_ty = raw_ty;
          fn.func_ty = types[raw_ty].elem_ty;
        } else {
          fn.func_ty = raw_ty;
          fn.ptr_ty = get_or_add_ptr_ty(raw_ty, 0);
        }
        fn.val_id = alloc_val(fn.ptr_ty, ValKind::Function);
        mod_val_order.push_back(fn.val_id);
        if (!fn.is_proto) funcs_with_bodies.push_back(fn.val_id);
        funcs.push_back(std::move(fn));
        continue;
      }
      if (ch.rec.code == kMcAlias) {
        return false; // Unexpected in DXIL
      }
      raw_module_children.push_back(ch);
      continue;
    }

    if (ch.id == kConstants) {
      if (!parse_const_block(ch, consts, mod_val_order, false)) return false;
    } else if (ch.id == kTypeNew || ch.id == kValueSymtab || ch.id == kMetadata || ch.id == kFunction) {
      // Handled specifically
    } else {
      raw_module_children.push_back(ch);
    }
  }

  // Resolve global initializers and constant value references using mod_val_order.
  for (const auto& [gi, raw_init_id] : pending_gv_inits) {
    if (raw_init_id >= mod_val_order.size()) return false;
    globals[gi].init_val = mod_val_order[raw_init_id];
  }
  auto resolve_const_refs = [&](std::vector<IrConstant>& clist,
                                const std::vector<std::uint32_t>& vmap) -> bool {
    for (auto& c : clist) {
      if (c.code == kCstAggregate) {
        c.val_refs.reserve(c.raw_ops.size());
        for (std::uint64_t op : c.raw_ops) {
          if (op >= vmap.size()) return false;
          c.val_refs.push_back(vmap[op]);
        }
      } else if (c.code == kCstCeCast) {
        // [opcode, opty, opval]
        if (c.raw_ops.size() < 3 || c.raw_ops[2] >= vmap.size()) return false;
        c.val_refs = {vmap[c.raw_ops[2]]};
      } else if (c.code == kCstCeBinop) {
        // [opcode, opval0, opval1, ...]
        if (c.raw_ops.size() < 3 || c.raw_ops[1] >= vmap.size() || c.raw_ops[2] >= vmap.size()) {
          return false;
        }
        c.val_refs = {vmap[c.raw_ops[1]], vmap[c.raw_ops[2]]};
      } else if (c.code == kCstCeGep || c.code == kCstCeInboundsGep) {
        // Optional leading pointee_ty if odd number of ops: [pointee_ty?, ty0, val0, ty1, val1, ...]
        std::size_t start = (c.raw_ops.size() & 1u) ? 1u : 0u;
        for (std::size_t i = start; i + 1 < c.raw_ops.size(); i += 2) {
          if (c.raw_ops[i + 1] >= vmap.size()) return false;
          c.val_refs.push_back(vmap[c.raw_ops[i + 1]]);
        }
      }
    }
    return true;
  };
  if (!resolve_const_refs(consts, mod_val_order)) return false;

  // Pass 3: parse VALUE_SYMTAB_BLOCK and METADATA_BLOCK.
  for (const auto& ch : mod->children) {
    if (!ch.is_block) continue;
    if (ch.id == kValueSymtab) {
      for (const auto& sr : ch.children) {
        if (sr.is_block || sr.rec.code != 1 || sr.rec.ops.empty()) continue;
        auto raw_vid = static_cast<std::size_t>(sr.rec.ops[0]);
        if (raw_vid >= mod_val_order.size()) continue;
        std::uint32_t stable_vid = mod_val_order[raw_vid];
        std::string name = sr.rec.as_string(1);
        symtab.emplace_back(stable_vid, name);
        for (auto& fn : funcs) {
          if (fn.val_id == stable_vid) fn.name = name;
        }
      }
    } else if (ch.id == kMetadata) {
      bool seen_non_indexed = false;
      for (const auto& mr : ch.children) {
        if (mr.is_block) continue;
        // Require all indexed metadata records to precede trailing NAME/KIND/NAMED_NODE records
        // so md_records index strictly equals LLVM metadata ID.
        if (!md_record_has_index(mr.rec.code)) {
          seen_non_indexed = true;
        } else if (seen_non_indexed) {
          return false;
        }
        IrMetadata m{};
        m.code = mr.rec.code;
        m.ops = mr.rec.ops;
        m.blob = mr.rec.blob;
        m.has_blob = mr.rec.has_blob;
        if (m.code == kMdValue && m.ops.size() >= 2) {
          auto raw_vid = static_cast<std::size_t>(m.ops[1]);
          if (raw_vid >= mod_val_order.size()) return false;
          m.val_ref = mod_val_order[raw_vid];
        } else if (m.code == kMdKind && !m.ops.empty()) {
          md_kinds[static_cast<std::uint32_t>(m.ops[0])] = mr.rec.as_string(1);
        }
        md_records.push_back(std::move(m));
      }
    }
  }

  // Pass 4: parse FUNCTION_BLOCK(s).
  std::size_t body_idx = 0;
  for (const auto& ch : mod->children) {
    if (!ch.is_block || ch.id != kFunction) continue;
    if (body_idx >= funcs_with_bodies.size()) return false;

    IrFunctionBody fb{};
    fb.func_val_id = funcs_with_bodies[body_idx++];
    std::vector<std::uint32_t> vmap = mod_val_order;
    std::vector<std::pair<std::size_t, std::size_t>> inst_ordinals; // inst_ordinal -> (bb_idx, inst_idx)
    std::size_t cur_bb_idx = 0;

    // Resolve forward references within this function body (e.g., PHIs referencing later loop instructions)
    struct FwdFix {
      std::size_t bb_idx;
      std::size_t inst_idx;
      std::size_t op_idx;
      std::size_t raw_target_vid;
    };
    std::vector<FwdFix> fwd_fixes;

    auto read_val = [&](const std::vector<std::uint64_t>& ops, std::size_t& idx, bool with_type,
                        bool signed_rel, bool abs_id, std::size_t bb_i, std::size_t inst_i,
                        std::size_t val_op_slot, std::uint32_t& out_ty) -> std::uint32_t {
      if (idx >= ops.size()) return kInvalidId;
      std::uint64_t raw = ops[idx++];
      std::size_t ut = 0;
      if (abs_id || !use_relative_id) {
        ut = static_cast<std::size_t>(raw);
      } else if (signed_rel) {
        std::int64_t target = static_cast<std::int64_t>(vmap.size()) - decode_svbr(raw);
        if (target < 0) return kInvalidId;
        ut = static_cast<std::size_t>(target);
      } else {
        ut = static_cast<std::size_t>(static_cast<std::uint32_t>(vmap.size()) -
                                      static_cast<std::uint32_t>(raw));
      }
      if (ut < vmap.size()) {
        std::uint32_t sid = vmap[ut];
        out_ty = val_type(sid);
        return sid;
      }
      if (with_type) {
        if (idx >= ops.size() || ops[idx] >= types.size()) return kInvalidId;
        out_ty = static_cast<std::uint32_t>(ops[idx++]);
      }
      fwd_fixes.push_back({bb_i, inst_i, val_op_slot, ut});
      return kInvalidId;
    };

    for (const auto& fc : ch.children) {
      if (fc.is_block) {
        if (fc.id == kConstants) {
          if (!parse_const_block(fc, fb.local_consts, vmap, true)) return false;
          if (!resolve_const_refs(fb.local_consts, vmap)) return false;
        } else if (fc.id == kMetadataAttachment) {
          for (const auto& ma : fc.children) {
            if (ma.is_block || ma.rec.code != kMdAttachment || ma.rec.ops.empty()) continue;
            auto ord = static_cast<std::size_t>(ma.rec.ops[0]);
            if (ord >= inst_ordinals.size()) return false;
            auto [bi, ii] = inst_ordinals[ord];
            for (std::size_t p = 1; p + 1 < ma.rec.ops.size(); p += 2) {
              fb.blocks[bi].insts[ii].md_attachments.emplace_back(
                  static_cast<std::uint32_t>(ma.rec.ops[p]),
                  static_cast<std::uint32_t>(ma.rec.ops[p + 1]));
            }
          }
        }
        continue;
      }

      const auto& r = fc.rec;
      if (r.code == kFcDeclareBlocks) {
        if (r.ops.empty() || r.ops[0] == 0 || r.ops[0] > 100000) return false;
        std::size_t nb = static_cast<std::size_t>(r.ops[0]);
        fb.blocks.resize(nb);
        for (std::size_t i = 0; i < nb; ++i) fb.blocks[i].id = static_cast<std::uint32_t>(i);
        fb.next_bb_id = static_cast<std::uint32_t>(nb);
        cur_bb_idx = 0;
        continue;
      }

      if (cur_bb_idx >= fb.blocks.size()) return false;
      std::size_t bi = cur_bb_idx;
      std::size_t ii = fb.blocks[bi].insts.size();

      IrInst inst{};
      inst.code = r.code;
      std::size_t idx = 0;
      std::uint32_t res_ty = find_void_ty();
      bool produces_val = true;

      switch (r.code) {
        case kFcBinop: {
          std::uint32_t lhs_ty = kInvalidId, rhs_ty = kInvalidId;
          std::uint32_t lhs = read_val(r.ops, idx, true, false, false, bi, ii, 0, lhs_ty);
          std::uint32_t rhs = read_val(r.ops, idx, false, false, false, bi, ii, 1, rhs_ty);
          if (idx >= r.ops.size() || lhs_ty == kInvalidId) return false;
          inst.val_ops = {lhs, rhs};
          while (idx < r.ops.size()) inst.imm_ops.push_back(r.ops[idx++]);
          res_ty = lhs_ty;
          break;
        }
        case kFcCast: {
          std::uint32_t src_ty = kInvalidId;
          std::uint32_t src = read_val(r.ops, idx, true, false, false, bi, ii, 0, src_ty);
          if (idx + 2 > r.ops.size()) return false;
          auto dst_ty = static_cast<std::uint32_t>(r.ops[idx++]);
          std::uint64_t cast_op = r.ops[idx++];
          inst.val_ops = {src};
          inst.imm_ops = {dst_ty, cast_op};
          res_ty = dst_ty;
          break;
        }
        case kFcSelect:
        case kFcVSelect: {
          std::uint32_t tv_ty = kInvalidId, fv_ty = kInvalidId, cv_ty = kInvalidId;
          std::uint32_t tv = read_val(r.ops, idx, true, false, false, bi, ii, 0, tv_ty);
          std::uint32_t fv = read_val(r.ops, idx, false, false, false, bi, ii, 1, fv_ty);
          std::uint32_t cv = read_val(r.ops, idx, r.code == kFcVSelect, false, false, bi, ii, 2, cv_ty);
          if (tv_ty == kInvalidId) return false;
          inst.val_ops = {tv, fv, cv};
          res_ty = tv_ty;
          break;
        }
        case kFcCmp:
        case kFcCmp2: {
          std::uint32_t lhs_ty = kInvalidId, rhs_ty = kInvalidId;
          std::uint32_t lhs = read_val(r.ops, idx, true, false, false, bi, ii, 0, lhs_ty);
          std::uint32_t rhs = read_val(r.ops, idx, false, false, false, bi, ii, 1, rhs_ty);
          if (idx >= r.ops.size()) return false;
          inst.val_ops = {lhs, rhs};
          inst.imm_ops = {r.ops[idx++]};
          if (idx < r.ops.size()) {
            inst.imm_ops.push_back(r.ops[idx++]); // optional fast-math flags on kFcCmp2
          }
          res_ty = get_or_add_int_ty(1);
          if (lhs_ty < types.size() && types[lhs_ty].kind == kTyVector) {
            // Vector icmp/fcmp
            IrType vt{};
            vt.kind = kTyVector;
            vt.count = types[lhs_ty].count;
            vt.elem_ty = res_ty;
            // Find existing vector i1 type
            for (std::uint32_t ti = 0; ti < types.size(); ++ti) {
              if (types[ti].kind == kTyVector && types[ti].count == vt.count &&
                  types[ti].elem_ty == vt.elem_ty) {
                res_ty = ti;
                break;
              }
            }
          }
          break;
        }
        case kFcPhi: {
          if (r.ops.empty() || r.ops[0] >= types.size()) return false;
          auto pty = static_cast<std::uint32_t>(r.ops[idx++]);
          inst.imm_ops = {pty};
          std::size_t slot = 0;
          while (idx + 1 < r.ops.size()) {
            std::uint32_t dummy_ty = pty;
            std::uint32_t v = read_val(r.ops, idx, false, true, false, bi, ii, slot++, dummy_ty);
            auto bb = static_cast<std::uint32_t>(r.ops[idx++]);
            inst.val_ops.push_back(v);
            inst.bb_ops.push_back(bb);
          }
          res_ty = pty;
          break;
        }
        case kFcBr: {
          produces_val = false;
          if (r.ops.size() == 1) {
            inst.bb_ops = {static_cast<std::uint32_t>(r.ops[0])};
          } else if (r.ops.size() == 3) {
            inst.bb_ops = {static_cast<std::uint32_t>(r.ops[0]), static_cast<std::uint32_t>(r.ops[1])};
            idx = 2;
            std::uint32_t cty = kInvalidId;
            std::uint32_t cond = read_val(r.ops, idx, false, false, false, bi, ii, 0, cty);
            inst.val_ops = {cond};
          } else {
            return false;
          }
          break;
        }
        case kFcSwitch: {
          produces_val = false;
          if (r.ops.size() < 3) return false;
          inst.imm_ops = {r.ops[0]}; // cond type
          idx = 1;
          std::uint32_t cty = kInvalidId;
          std::uint32_t cond = read_val(r.ops, idx, false, false, false, bi, ii, 0, cty);
          inst.val_ops.push_back(cond);
          inst.bb_ops.push_back(static_cast<std::uint32_t>(r.ops[idx++])); // default bb
          std::size_t slot = 1;
          while (idx + 1 < r.ops.size()) {
            std::uint32_t case_ty = kInvalidId;
            std::uint32_t cv = read_val(r.ops, idx, false, false, true, bi, ii, slot++, case_ty);
            inst.val_ops.push_back(cv);
            inst.bb_ops.push_back(static_cast<std::uint32_t>(r.ops[idx++]));
          }
          break;
        }
        case kFcRet: {
          produces_val = false;
          if (!r.ops.empty()) {
            std::uint32_t rty = kInvalidId;
            std::uint32_t rv = read_val(r.ops, idx, true, false, false, bi, ii, 0, rty);
            inst.val_ops = {rv};
          }
          break;
        }
        case kFcUnreachable: {
          produces_val = false;
          break;
        }
        case kFcAlloca: {
          if (r.ops.size() < 4) return false;
          auto alloc_ty = static_cast<std::uint32_t>(r.ops[0]);
          inst.imm_ops = {r.ops[0], r.ops[1], r.ops[3]}; // alloc_ty, size_ty, align_flags
          idx = 2;
          std::uint32_t sty = kInvalidId;
          std::uint32_t szv = read_val(r.ops, idx, false, false, true, bi, ii, 0, sty);
          inst.val_ops = {szv};
          res_ty = get_or_add_ptr_ty(alloc_ty, 0);
          break;
        }
        case kFcGep:
        case kFcGepOld:
        case kFcInboundsGepOld: {
          bool is_new = (r.code == kFcGep);
          std::uint64_t inbounds = (r.code == kFcInboundsGepOld) ? 1ULL : 0ULL;
          std::uint32_t src_elem_ty = kInvalidId;
          if (is_new) {
            if (r.ops.size() < 3) return false;
            inbounds = r.ops[idx++];
            src_elem_ty = static_cast<std::uint32_t>(r.ops[idx++]);
          }
          std::uint32_t base_ty = kInvalidId;
          std::uint32_t base = read_val(r.ops, idx, true, false, false, bi, ii, 0, base_ty);
          if (base_ty >= types.size() || types[base_ty].kind != kTyPointer) return false;
          std::uint32_t aspace = types[base_ty].width_or_space;
          if (!is_new) src_elem_ty = types[base_ty].elem_ty;
          inst.val_ops.push_back(base);
          std::size_t slot = 1;
          while (idx < r.ops.size()) {
            std::uint32_t ity = kInvalidId;
            std::uint32_t iv = read_val(r.ops, idx, true, false, false, bi, ii, slot++, ity);
            inst.val_ops.push_back(iv);
          }
          // Resolve GEP resulting element type
          std::uint32_t cur_elem = src_elem_ty;
          for (std::size_t k = 2; k < inst.val_ops.size(); ++k) {
            if (cur_elem >= types.size()) return false;
            const auto& ct = types[cur_elem];
            if (ct.kind == kTyArray || ct.kind == kTyVector) {
              cur_elem = ct.elem_ty;
            } else if (ct.kind == kTyStruct) {
              std::uint32_t fld = 0;
              if (!get_const_i32(inst.val_ops[k], fld) || fld >= ct.members.size()) return false;
              cur_elem = ct.members[fld];
            } else {
              return false;
            }
          }
          res_ty = get_or_add_ptr_ty(cur_elem, aspace);
          inst.code = kFcGep;
          inst.imm_ops = {inbounds, src_elem_ty};
          break;
        }
        case kFcLoad: {
          std::uint32_t pty = kInvalidId;
          std::uint32_t ptr = read_val(r.ops, idx, true, false, false, bi, ii, 0, pty);
          if (pty >= types.size() || types[pty].kind != kTyPointer) return false;
          std::uint32_t loaded_ty = types[pty].elem_ty;
          bool explicit_ty = (idx + 3 == r.ops.size());
          if (explicit_ty) {
            loaded_ty = static_cast<std::uint32_t>(r.ops[idx++]);
          }
          if (idx + 2 != r.ops.size()) return false;
          std::uint64_t align = r.ops[idx++];
          std::uint64_t vol = r.ops[idx++];
          inst.val_ops = {ptr};
          inst.imm_ops = {loaded_ty, align, vol, explicit_ty ? 1ULL : 0ULL};
          res_ty = loaded_ty;
          break;
        }
        case kFcStore:
        case kFcStoreOld: {
          produces_val = false;
          std::uint32_t pty = kInvalidId, vty = kInvalidId;
          std::uint32_t ptr = read_val(r.ops, idx, true, false, false, bi, ii, 0, pty);
          std::uint32_t val = read_val(r.ops, idx, r.code == kFcStore, false, false, bi, ii, 1, vty);
          if (idx + 2 != r.ops.size()) return false;
          inst.code = kFcStore;
          inst.val_ops = {ptr, val};
          inst.imm_ops = {r.ops[idx], r.ops[idx + 1]};
          break;
        }
        case kFcExtractVal: {
          std::uint32_t aty = kInvalidId;
          std::uint32_t agg = read_val(r.ops, idx, true, false, false, bi, ii, 0, aty);
          if (idx >= r.ops.size() || aty >= types.size()) return false;
          inst.val_ops = {agg};
          std::uint32_t cur = aty;
          while (idx < r.ops.size()) {
            auto e = static_cast<std::uint32_t>(r.ops[idx++]);
            inst.imm_ops.push_back(e);
            if (cur >= types.size()) return false;
            if (types[cur].kind == kTyStruct && e < types[cur].members.size()) {
              cur = types[cur].members[e];
            } else if (types[cur].kind == kTyArray || types[cur].kind == kTyVector) {
              cur = types[cur].elem_ty;
            } else {
              return false;
            }
          }
          res_ty = cur;
          break;
        }
        case kFcInsertVal: {
          std::uint32_t aty = kInvalidId, vty = kInvalidId;
          std::uint32_t agg = read_val(r.ops, idx, true, false, false, bi, ii, 0, aty);
          std::uint32_t val = read_val(r.ops, idx, true, false, false, bi, ii, 1, vty);
          inst.val_ops = {agg, val};
          while (idx < r.ops.size()) inst.imm_ops.push_back(r.ops[idx++]);
          res_ty = aty;
          break;
        }
        case kFcExtractElt: {
          std::uint32_t vty = kInvalidId, ity = kInvalidId;
          std::uint32_t vec = read_val(r.ops, idx, true, false, false, bi, ii, 0, vty);
          std::uint32_t el = read_val(r.ops, idx, true, false, false, bi, ii, 1, ity);
          if (vty >= types.size() || types[vty].kind != kTyVector) return false;
          inst.val_ops = {vec, el};
          res_ty = types[vty].elem_ty;
          break;
        }
        case kFcInsertElt: {
          std::uint32_t vty = kInvalidId, ety = kInvalidId, ity = kInvalidId;
          std::uint32_t vec = read_val(r.ops, idx, true, false, false, bi, ii, 0, vty);
          std::uint32_t val = read_val(r.ops, idx, false, false, false, bi, ii, 1, ety);
          std::uint32_t el = read_val(r.ops, idx, true, false, false, bi, ii, 2, ity);
          inst.val_ops = {vec, val, el};
          res_ty = vty;
          break;
        }
        case kFcShuffleVec: {
          std::uint32_t aty = kInvalidId, bty = kInvalidId, mty = kInvalidId;
          std::uint32_t a = read_val(r.ops, idx, true, false, false, bi, ii, 0, aty);
          std::uint32_t b = read_val(r.ops, idx, false, false, false, bi, ii, 1, bty);
          std::uint32_t m = read_val(r.ops, idx, true, false, false, bi, ii, 2, mty);
          if (aty >= types.size() || mty >= types.size()) return false;
          inst.val_ops = {a, b, m};
          res_ty = aty; // Same count/elem usually; refine if needed
          if (types[aty].count != types[mty].count) {
            for (std::uint32_t ti = 0; ti < types.size(); ++ti) {
              if (types[ti].kind == kTyVector && types[ti].count == types[mty].count &&
                  types[ti].elem_ty == types[aty].elem_ty) {
                res_ty = ti;
                break;
              }
            }
          }
          break;
        }
        case kFcCall: {
          if (r.ops.size() < 3) return false;
          std::uint64_t attr = r.ops[idx++];
          std::uint64_t ccinfo = r.ops[idx++];
          std::uint32_t fty = kInvalidId;
          if (ccinfo & kCallExplicitTypeBit) {
            if (idx >= r.ops.size()) return false;
            fty = static_cast<std::uint32_t>(r.ops[idx++]);
          }
          std::uint32_t callee_ty = kInvalidId;
          std::uint32_t callee = read_val(r.ops, idx, false, false, false, bi, ii, 0, callee_ty);
          if (fty == kInvalidId) {
            if (callee_ty < types.size() && types[callee_ty].kind == kTyPointer) {
              fty = types[callee_ty].elem_ty;
            } else {
              fty = callee_ty;
            }
          }
          if (fty >= types.size() || types[fty].kind != kTyFunction) return false;
          inst.val_ops.push_back(callee);
          std::size_t slot = 1;
          for (std::size_t pi = 0; pi < types[fty].members.size(); ++pi) {
            std::uint32_t arg_ty = types[fty].members[pi];
            std::uint32_t arg = read_val(r.ops, idx, false, false, false, bi, ii, slot++, arg_ty);
            inst.val_ops.push_back(arg);
          }
          inst.imm_ops = {attr, ccinfo, fty};
          res_ty = types[fty].elem_ty;
          if (res_ty < types.size() && types[res_ty].kind == kTyVoid) produces_val = false;
          break;
        }
        case kFcAtomicRmw: {
          std::uint32_t pty = kInvalidId, vty = kInvalidId;
          std::uint32_t ptr = read_val(r.ops, idx, true, false, false, bi, ii, 0, pty);
          std::uint32_t val = read_val(r.ops, idx, false, false, false, bi, ii, 1, vty);
          if (pty >= types.size() || types[pty].kind != kTyPointer) return false;
          inst.val_ops = {ptr, val};
          while (idx < r.ops.size()) inst.imm_ops.push_back(r.ops[idx++]);
          res_ty = types[pty].elem_ty;
          break;
        }
        case kFcCmpXchg: {
          std::uint32_t pty = kInvalidId, cty = kInvalidId, nty = kInvalidId;
          std::uint32_t ptr = read_val(r.ops, idx, true, false, false, bi, ii, 0, pty);
          std::uint32_t cmp = read_val(r.ops, idx, true, false, false, bi, ii, 1, cty);
          std::uint32_t nw = read_val(r.ops, idx, false, false, false, bi, ii, 2, nty);
          inst.val_ops = {ptr, cmp, nw};
          while (idx < r.ops.size()) inst.imm_ops.push_back(r.ops[idx++]);
          res_ty = cty;
          break;
        }
        case kFcFence: {
          produces_val = false;
          inst.imm_ops = r.ops;
          break;
        }
        default:
          return false;
      }

      inst.type_id = res_ty;
      if (produces_val) {
        inst.val_id = alloc_val(res_ty, ValKind::Instruction);
        vmap.push_back(inst.val_id);
      } else {
        inst.val_id = kInvalidId;
      }
      fb.blocks[bi].insts.push_back(std::move(inst));
      inst_ordinals.emplace_back(bi, ii);

      if (is_terminator_code(r.code)) {
        ++cur_bb_idx;
      }
    }

    // Patch forward references
    for (const auto& f : fwd_fixes) {
      if (f.raw_target_vid >= vmap.size()) return false;
      fb.blocks[f.bb_idx].insts[f.inst_idx].val_ops[f.op_idx] = vmap[f.raw_target_vid];
    }
    bodies.push_back(std::move(fb));
  }

  return !bodies.empty();
}

bool DxilModule::serialize_to_bc(std::vector<BcNode>& out_blocks) const {
  out_blocks.clear();
  BcNode mod = BcNode::make_block(kModule);

  // 1. MODULE_CODE_VERSION = 1 (relative value IDs)
  mod.children.push_back(BcNode::make_record(kMcVersion, {1}));

  // 2. Preserve leading raw records/blocks (TRIPLE, DATALAYOUT, PARAMATTR_GROUP, PARAMATTR, etc.)
  for (const auto& ch : raw_module_children) {
    if (!ch.is_block && ch.rec.code == kMcVersion) continue;
    mod.children.push_back(ch);
  }

  // 3. Emit TYPE_BLOCK_ID_NEW
  BcNode tb = BcNode::make_block(kTypeNew);
  tb.children.push_back(BcNode::make_record(kTcNumEntry, {types.size()}));
  for (const auto& t : types) {
    switch (t.kind) {
      case kTyVoid: tb.children.push_back(BcNode::make_record(kTcVoid, {})); break;
      case kTyHalf: tb.children.push_back(BcNode::make_record(kTcHalf, {})); break;
      case kTyFloat: tb.children.push_back(BcNode::make_record(kTcFloat, {})); break;
      case kTyDouble: tb.children.push_back(BcNode::make_record(kTcDouble, {})); break;
      case kTyLabel: tb.children.push_back(BcNode::make_record(kTcLabel, {})); break;
      case kTyMetadata: tb.children.push_back(BcNode::make_record(kTcMetadata, {})); break;
      case kTyOpaque: tb.children.push_back(BcNode::make_record(kTcOpaque, {})); break;
      case kTyInt: tb.children.push_back(BcNode::make_record(kTcInteger, {t.width_or_space})); break;
      case kTyPointer:
        tb.children.push_back(BcNode::make_record(kTcPointer, {t.elem_ty, t.width_or_space}));
        break;
      case kTyArray: tb.children.push_back(BcNode::make_record(kTcArray, {t.count, t.elem_ty})); break;
      case kTyVector: tb.children.push_back(BcNode::make_record(kTcVector, {t.count, t.elem_ty})); break;
      case kTyStruct: {
        if (t.is_named_struct) {
          std::vector<std::uint64_t> nops;
          nops.reserve(t.struct_name.size());
          for (char c : t.struct_name) nops.push_back(static_cast<std::uint8_t>(c));
          tb.children.push_back(BcNode::make_record(kTcStructName, std::move(nops)));
        }
        std::vector<std::uint64_t> sops;
        sops.push_back(t.width_or_space);
        for (std::uint32_t m : t.members) sops.push_back(m);
        tb.children.push_back(
            BcNode::make_record(t.is_named_struct ? kTcStructNamed : kTcStructAnon, std::move(sops)));
        break;
      }
      case kTyFunction: {
        std::vector<std::uint64_t> fops;
        fops.push_back(t.is_vararg ? 1ULL : 0ULL);
        fops.push_back(t.elem_ty);
        for (std::uint32_t p : t.members) fops.push_back(p);
        tb.children.push_back(BcNode::make_record(kTcFunction, std::move(fops)));
        break;
      }
      case kTyRaw: {
        BcNode rn{};
        rn.is_block = false;
        rn.rec = t.raw_rec;
        tb.children.push_back(std::move(rn));
        break;
      }
    }
  }
  mod.children.push_back(std::move(tb));

  // 4. Assign sequential module-level bitcode Value IDs: globals -> functions -> module constants.
  std::unordered_map<std::uint32_t, std::uint32_t> stable_to_bc;
  std::uint32_t next_mod_bc_id = 0;
  for (const auto& gv : globals) stable_to_bc[gv.val_id] = next_mod_bc_id++;
  for (const auto& fn : funcs) stable_to_bc[fn.val_id] = next_mod_bc_id++;
  for (const auto& c : consts) stable_to_bc[c.val_id] = next_mod_bc_id++;

  // Emit GLOBALVAR records
  for (const auto& gv : globals) {
    std::uint64_t init_enc = 0;
    if (gv.init_val != kInvalidId) {
      auto it = stable_to_bc.find(gv.init_val);
      if (it == stable_to_bc.end()) return false;
      init_enc = static_cast<std::uint64_t>(it->second) + 1ULL;
    }
    std::uint64_t ty_op = gv.explicit_type ? gv.pointee_ty : gv.ptr_ty;
    std::uint64_t flags = (gv.is_const ? 1ULL : 0ULL) |
                          (gv.explicit_type ? (2ULL | (static_cast<std::uint64_t>(gv.addrspace) << 2)) : 0ULL);
    std::vector<std::uint64_t> ops = {ty_op, flags, init_enc, gv.linkage, gv.alignment};
    for (std::uint64_t ex : gv.extra_ops) ops.push_back(ex);
    if (ops.size() < 6) ops.push_back(0); // Minimum 6 operands required by LLVM 3.7 BitcodeReader
    mod.children.push_back(BcNode::make_record(kMcGlobalVar, std::move(ops)));
  }

  // Emit FUNCTION records
  for (const auto& fn : funcs) {
    mod.children.push_back(BcNode::make_record(kMcFunction, fn.raw_ops));
  }

  auto emit_const_block = [&](const std::vector<IrConstant>& clist,
                              const std::unordered_map<std::uint32_t, std::uint32_t>& vmap,
                              BcNode& cb_out) -> bool {
    cb_out = BcNode::make_block(kConstants);
    std::uint32_t cur_ty = kInvalidId;
    for (const auto& c : clist) {
      if (c.type_id != cur_ty) {
        cb_out.children.push_back(BcNode::make_record(kCstSetType, {c.type_id}));
        cur_ty = c.type_id;
      }
      BcNode rn{};
      rn.is_block = false;
      rn.rec.code = c.code;
      rn.rec.ops = c.raw_ops;
      rn.rec.blob = c.blob;
      rn.rec.has_blob = c.has_blob;
      if (c.code == kCstAggregate) {
        rn.rec.ops.clear();
        for (std::uint32_t r : c.val_refs) {
          auto it = vmap.find(r);
          if (it == vmap.end()) return false;
          rn.rec.ops.push_back(it->second);
        }
      } else if (c.code == kCstCeCast && rn.rec.ops.size() >= 3 && !c.val_refs.empty()) {
        auto it = vmap.find(c.val_refs[0]);
        if (it == vmap.end()) return false;
        rn.rec.ops[2] = it->second;
      } else if (c.code == kCstCeBinop && rn.rec.ops.size() >= 3 && c.val_refs.size() >= 2) {
        auto it0 = vmap.find(c.val_refs[0]);
        auto it1 = vmap.find(c.val_refs[1]);
        if (it0 == vmap.end() || it1 == vmap.end()) return false;
        rn.rec.ops[1] = it0->second;
        rn.rec.ops[2] = it1->second;
      } else if ((c.code == kCstCeGep || c.code == kCstCeInboundsGep) && !c.val_refs.empty()) {
        std::size_t start = (rn.rec.ops.size() & 1u) ? 1u : 0u;
        for (std::size_t k = 0; k < c.val_refs.size(); ++k) {
          auto it = vmap.find(c.val_refs[k]);
          if (it == vmap.end() || start + k * 2 + 1 >= rn.rec.ops.size()) return false;
          rn.rec.ops[start + k * 2 + 1] = it->second;
        }
      }
      cb_out.children.push_back(std::move(rn));
    }
    return true;
  };

  // Emit module CONSTANTS_BLOCK
  if (!consts.empty()) {
    BcNode cb{};
    if (!emit_const_block(consts, stable_to_bc, cb)) return false;
    mod.children.push_back(std::move(cb));
  }

  // Emit METADATA_BLOCK
  if (!md_records.empty()) {
    BcNode mb = BcNode::make_block(kMetadata);
    for (const auto& m : md_records) {
      BcNode rn{};
      rn.is_block = false;
      rn.rec.code = m.code;
      rn.rec.ops = m.ops;
      rn.rec.blob = m.blob;
      rn.rec.has_blob = m.has_blob;
      if (m.code == kMdValue && m.ops.size() >= 2 && m.val_ref != kInvalidId) {
        auto it = stable_to_bc.find(m.val_ref);
        if (it == stable_to_bc.end()) return false;
        rn.rec.ops[1] = it->second;
      }
      mb.children.push_back(std::move(rn));
    }
    mod.children.push_back(std::move(mb));
  }

  // Emit VALUE_SYMTAB_BLOCK
  if (!symtab.empty()) {
    BcNode sb = BcNode::make_block(kValueSymtab);
    for (const auto& [vid, name] : symtab) {
      auto it = stable_to_bc.find(vid);
      if (it == stable_to_bc.end()) continue;
      std::vector<std::uint64_t> ops;
      ops.reserve(1 + name.size());
      ops.push_back(it->second);
      for (char ch : name) ops.push_back(static_cast<std::uint8_t>(ch));
      sb.children.push_back(BcNode::make_record(1, std::move(ops)));
    }
    mod.children.push_back(std::move(sb));
  }

  // Emit FUNCTION_BLOCK(s)
  for (const auto& fb : bodies) {
    BcNode fn_blk = BcNode::make_block(kFunction);
    fn_blk.children.push_back(BcNode::make_record(kFcDeclareBlocks, {fb.blocks.size()}));

    // Map stable bb_id -> dense 0..N-1 block index
    std::unordered_map<std::uint32_t, std::uint32_t> bb_map;
    for (std::uint32_t i = 0; i < fb.blocks.size(); ++i) bb_map[fb.blocks[i].id] = i;

    // Pre-assign ALL bitcode value IDs for this function (so forward refs in PHIs/branches work cleanly!)
    auto vmap = stable_to_bc;
    std::uint32_t cur_vid = next_mod_bc_id;
    for (const auto& lc : fb.local_consts) vmap[lc.val_id] = cur_vid++;
    if (!fb.local_consts.empty()) {
      BcNode lcb{};
      if (!emit_const_block(fb.local_consts, vmap, lcb)) return false;
      fn_blk.children.push_back(std::move(lcb));
    }
    std::uint32_t inst_start_vid = cur_vid;
    for (const auto& bb : fb.blocks) {
      for (const auto& inst : bb.insts) {
        if (inst.val_id != kInvalidId) vmap[inst.val_id] = cur_vid++;
      }
    }

    // Emit instructions in order, tracking live cur_bc_vid for relative ID encoding!
    std::uint32_t live_vid = inst_start_vid;
    std::uint32_t inst_ordinal = 0;
    BcNode md_att = BcNode::make_block(kMetadataAttachment);

    auto push_val = [&](std::vector<std::uint64_t>& ops, std::uint32_t sid, bool allow_fwd_type) -> bool {
      auto it = vmap.find(sid);
      if (it == vmap.end()) return false;
      std::uint32_t target = it->second;
      if (target < live_vid) {
        ops.push_back(static_cast<std::uint64_t>(live_vid - target));
      } else {
        // Forward ref (unsigned wrapping delta + explicit type if allow_fwd_type)
        std::uint32_t rel = live_vid - target; // wraps mod 2^32, matches dxil-spirv `uint32_t(values.size() - op)`
        ops.push_back(rel);
        if (allow_fwd_type) ops.push_back(val_type(sid));
      }
      return true;
    };

    for (const auto& bb : fb.blocks) {
      for (const auto& inst : bb.insts) {
        std::vector<std::uint64_t> ops;
        switch (inst.code) {
          case kFcBinop:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], false)) return false;
            for (std::uint64_t im : inst.imm_ops) ops.push_back(im);
            break;
          case kFcCast:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            ops.push_back(inst.imm_ops[0]);
            ops.push_back(inst.imm_ops[1]);
            break;
          case kFcSelect:
          case kFcVSelect:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], false)) return false;
            if (!push_val(ops, inst.val_ops[2], inst.code == kFcVSelect)) return false;
            break;
          case kFcCmp:
          case kFcCmp2:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], false)) return false;
            ops.push_back(inst.imm_ops[0]);
            if (inst.imm_ops.size() > 1) ops.push_back(inst.imm_ops[1]);
            break;
          case kFcPhi:
            ops.push_back(inst.imm_ops[0]); // type
            for (std::size_t k = 0; k < inst.val_ops.size(); ++k) {
              auto vit = vmap.find(inst.val_ops[k]);
              auto bit = bb_map.find(inst.bb_ops[k]);
              if (vit == vmap.end() || bit == bb_map.end()) return false;
              std::int64_t delta = static_cast<std::int64_t>(live_vid) - static_cast<std::int64_t>(vit->second);
              ops.push_back(encode_svbr(delta));
              ops.push_back(bit->second);
            }
            break;
          case kFcBr: {
            if (inst.bb_ops.size() == 1) {
              auto b0 = bb_map.find(inst.bb_ops[0]);
              if (b0 == bb_map.end()) return false;
              ops.push_back(b0->second);
            } else if (inst.bb_ops.size() == 2 && !inst.val_ops.empty()) {
              auto b0 = bb_map.find(inst.bb_ops[0]);
              auto b1 = bb_map.find(inst.bb_ops[1]);
              if (b0 == bb_map.end() || b1 == bb_map.end()) return false;
              ops.push_back(b0->second);
              ops.push_back(b1->second);
              if (!push_val(ops, inst.val_ops[0], false)) return false;
            } else {
              return false;
            }
            break;
          }
          case kFcSwitch: {
            if (inst.imm_ops.empty() || inst.val_ops.empty() || inst.bb_ops.size() != inst.val_ops.size()) {
              return false;
            }
            ops.push_back(inst.imm_ops[0]);
            if (!push_val(ops, inst.val_ops[0], false)) return false;
            auto bdef = bb_map.find(inst.bb_ops[0]);
            if (bdef == bb_map.end()) return false;
            ops.push_back(bdef->second);
            for (std::size_t k = 1; k < inst.val_ops.size(); ++k) {
              auto vit = vmap.find(inst.val_ops[k]);
              auto bit = bb_map.find(inst.bb_ops[k]);
              if (vit == vmap.end() || bit == bb_map.end()) return false;
              ops.push_back(vit->second); // absolute ID!
              ops.push_back(bit->second);
            }
            break;
          }
          case kFcRet:
            if (!inst.val_ops.empty()) {
              if (!push_val(ops, inst.val_ops[0], true)) return false;
            }
            break;
          case kFcUnreachable:
            break;
          case kFcAlloca: {
            if (inst.imm_ops.size() < 3 || inst.val_ops.empty()) return false;
            auto vit = vmap.find(inst.val_ops[0]);
            if (vit == vmap.end()) return false;
            ops.push_back(inst.imm_ops[0]);
            ops.push_back(inst.imm_ops[1]);
            ops.push_back(vit->second); // absolute ID!
            ops.push_back(inst.imm_ops[2]);
            break;
          }
          case kFcGep:
            ops.push_back(inst.imm_ops[0]);
            ops.push_back(inst.imm_ops[1]);
            for (std::uint32_t vo : inst.val_ops) {
              if (!push_val(ops, vo, true)) return false;
            }
            break;
          case kFcLoad:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (inst.imm_ops.size() >= 4 && inst.imm_ops[3] != 0) ops.push_back(inst.imm_ops[0]);
            ops.push_back(inst.imm_ops[1]);
            ops.push_back(inst.imm_ops[2]);
            break;
          case kFcStore:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], true)) return false;
            ops.push_back(inst.imm_ops[0]);
            ops.push_back(inst.imm_ops[1]);
            break;
          case kFcExtractVal:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            for (std::uint64_t im : inst.imm_ops) ops.push_back(im);
            break;
          case kFcInsertVal:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], true)) return false;
            for (std::uint64_t im : inst.imm_ops) ops.push_back(im);
            break;
          case kFcExtractElt:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], true)) return false;
            break;
          case kFcInsertElt:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], false)) return false;
            if (!push_val(ops, inst.val_ops[2], true)) return false;
            break;
          case kFcShuffleVec:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], false)) return false;
            if (!push_val(ops, inst.val_ops[2], true)) return false;
            break;
          case kFcCall:
            ops.push_back(inst.imm_ops[0]);
            ops.push_back(inst.imm_ops[1]);
            if (inst.imm_ops[1] & kCallExplicitTypeBit) ops.push_back(inst.imm_ops[2]);
            for (std::uint32_t vo : inst.val_ops) {
              if (!push_val(ops, vo, false)) return false;
            }
            break;
          case kFcAtomicRmw:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], false)) return false;
            for (std::uint64_t im : inst.imm_ops) ops.push_back(im);
            break;
          case kFcCmpXchg:
            if (!push_val(ops, inst.val_ops[0], true)) return false;
            if (!push_val(ops, inst.val_ops[1], true)) return false;
            if (!push_val(ops, inst.val_ops[2], false)) return false;
            for (std::uint64_t im : inst.imm_ops) ops.push_back(im);
            break;
          case kFcFence:
            for (std::uint64_t im : inst.imm_ops) ops.push_back(im);
            break;
          default:
            return false;
        }
        fn_blk.children.push_back(BcNode::make_record(inst.code, std::move(ops)));
        if (!inst.md_attachments.empty()) {
          std::vector<std::uint64_t> mops;
          mops.push_back(inst_ordinal);
          for (const auto& [kid, mid] : inst.md_attachments) {
            mops.push_back(kid);
            mops.push_back(mid);
          }
          md_att.children.push_back(BcNode::make_record(kMdAttachment, std::move(mops)));
        }
        if (inst.val_id != kInvalidId) ++live_vid;
        ++inst_ordinal;
      }
    }

    if (!md_att.children.empty()) {
      fn_blk.children.push_back(std::move(md_att));
    }
    mod.children.push_back(std::move(fn_blk));
  }

  out_blocks.push_back(std::move(mod));
  return true;
}

} // namespace ep::dxil
