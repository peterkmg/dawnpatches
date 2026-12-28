#pragma once
#include "runtime/dxil_bc.hpp"
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ep::dxil {

constexpr std::uint32_t kInvalidId = 0xffffffffu;

// LLVM 3.7 FunctionCodes subset used in DXIL.
enum FuncCode : std::uint32_t {
  kFcDeclareBlocks = 1,
  kFcBinop = 2,
  kFcCast = 3,
  kFcGepOld = 4,
  kFcSelect = 5,
  kFcExtractElt = 6,
  kFcInsertElt = 7,
  kFcShuffleVec = 8,
  kFcCmp = 9,
  kFcRet = 10,
  kFcBr = 11,
  kFcSwitch = 12,
  kFcUnreachable = 15,
  kFcPhi = 16,
  kFcAlloca = 19,
  kFcLoad = 20,
  kFcStoreOld = 24,
  kFcExtractVal = 26,
  kFcInsertVal = 27,
  kFcCmp2 = 28,
  kFcVSelect = 29,
  kFcInboundsGepOld = 30,
  kFcCall = 34,
  kFcFence = 36,
  kFcAtomicRmw = 38,
  kFcLoadAtomic = 41,
  kFcStoreAtomicOld = 42,
  kFcGep = 43,
  kFcStore = 44,
  kFcStoreAtomic = 45,
  kFcCmpXchg = 46,
};

enum BinOpCode : std::uint32_t {
  kBinAdd = 0,
  kBinSub = 1,
  kBinMul = 2,
  kBinUDiv = 3,
  kBinSDiv = 4,
  kBinURem = 5,
  kBinSRem = 6,
  kBinShl = 7,
  kBinLShr = 8,
  kBinAShr = 9,
  kBinAnd = 10,
  kBinOr = 11,
  kBinXor = 12,
};

enum CastOpCode : std::uint32_t {
  kCastTrunc = 0,
  kCastZExt = 1,
  kCastSExt = 2,
  kCastFPToUI = 3,
  kCastFPToSI = 4,
  kCastUIToFP = 5,
  kCastSIToFP = 6,
  kCastFPTrunc = 7,
  kCastFPExt = 8,
  kCastPtrToInt = 9,
  kCastIntToPtr = 10,
  kCastBitCast = 11,
  kCastAddrSpaceCast = 12,
};

enum ICmpPred : std::uint32_t {
  kIcmpEq = 32,
  kIcmpNe = 33,
  kIcmpUgt = 34,
  kIcmpUge = 35,
  kIcmpUlt = 36,
  kIcmpUle = 37,
  kIcmpSgt = 38,
  kIcmpSge = 39,
  kIcmpSlt = 40,
  kIcmpSle = 41,
};

enum TypeKind : std::uint8_t {
  kTyVoid,
  kTyHalf,
  kTyFloat,
  kTyDouble,
  kTyLabel,
  kTyMetadata,
  kTyOpaque,
  kTyInt,
  kTyPointer,
  kTyArray,
  kTyVector,
  kTyStruct,
  kTyFunction,
  kTyRaw,
};

struct IrType {
  TypeKind kind = kTyRaw;
  std::uint32_t width_or_space = 0; // bitwidth for Int, addrspace for Pointer, is_packed for Struct
  std::uint64_t count = 0;          // num_elems for Array/Vector
  std::uint32_t elem_ty = kInvalidId; // pointee/element/ret type
  std::vector<std::uint32_t> members; // struct fields or function param types
  std::string struct_name;
  bool is_named_struct = false;
  bool is_vararg = false;
  BcRecord raw_rec; // fallback for uncommon types
};

enum class ValKind : std::uint8_t {
  GlobalVar,
  Function,
  Constant,
  Instruction,
};

struct IrGlobalVar {
  std::uint32_t val_id = kInvalidId;
  std::uint32_t pointee_ty = kInvalidId;
  std::uint32_t ptr_ty = kInvalidId; // synthetic or existing pointer type
  std::uint32_t addrspace = 0;
  bool is_const = false;
  bool explicit_type = true;
  std::uint32_t init_val = kInvalidId; // kInvalidId if no initializer
  std::uint64_t linkage = 0;
  std::uint64_t alignment = 0;
  std::vector<std::uint64_t> extra_ops; // ops[5..]
};

struct IrFuncDecl {
  std::uint32_t val_id = kInvalidId;
  std::uint32_t func_ty = kInvalidId;
  std::uint32_t ptr_ty = kInvalidId;
  bool is_proto = true;
  std::vector<std::uint64_t> raw_ops; // full MODULE_CODE_FUNCTION record ops
  std::string name;
};

struct IrConstant {
  std::uint32_t val_id = kInvalidId;
  std::uint32_t type_id = kInvalidId;
  std::uint32_t code = 0; // CST_CODE_*
  std::vector<std::uint64_t> raw_ops;
  std::vector<std::uint32_t> val_refs; // resolved module ValIds for AGGREGATE/CE_*
  std::vector<std::uint8_t> blob;
  bool has_blob = false;
  bool is_func_local = false;
};

struct IrInst {
  std::uint32_t val_id = kInvalidId;  // kInvalidId for void instructions
  std::uint32_t type_id = kInvalidId; // result type (void_ty if void)
  std::uint32_t code = 0;             // FuncCode
  std::vector<std::uint32_t> val_ops; // ALL value operands as stable ValIds
  std::vector<std::uint32_t> bb_ops;  // block IDs for BR, SWITCH, PHI
  std::vector<std::uint64_t> imm_ops; // opcode-specific immediates
  std::vector<std::pair<std::uint32_t, std::uint32_t>> md_attachments; // (kind_id, md_idx)
};

struct IrBlock {
  std::uint32_t id = 0;
  std::vector<IrInst> insts;
};

struct IrFunctionBody {
  std::uint32_t func_val_id = kInvalidId;
  std::vector<IrConstant> local_consts;
  std::vector<IrBlock> blocks;
  std::uint32_t next_bb_id = 0;

  IrBlock* find_block(std::uint32_t bb_id);
  const IrBlock* find_block(std::uint32_t bb_id) const;
  IrBlock& append_block();
  void replace_all_uses(std::uint32_t old_v, std::uint32_t new_v);
};

struct IrMetadata {
  std::uint32_t code = 0; // METADATA_*
  std::vector<std::uint64_t> ops;
  std::vector<std::uint8_t> blob;
  bool has_blob = false;
  // For METADATA_VALUE (code == 2): val_ref holds the stable ValId of ops[1].
  std::uint32_t val_ref = kInvalidId;
};

struct DxilModule {
  std::vector<BcNode> raw_module_children; // preserves non-rebuilt module records/blocks
  bool use_relative_id = true;

  std::vector<IrType> types;
  std::vector<IrGlobalVar> globals;
  std::vector<IrFuncDecl> funcs;
  std::vector<IrConstant> consts;
  std::vector<IrFunctionBody> bodies;

  // Value symbol table (val_id -> name)
  std::vector<std::pair<std::uint32_t, std::string>> symtab;

  // Metadata block (linearized; each entry corresponds to one child record of METADATA_BLOCK)
  // Note: LLVM 3.7 assigns metadata indices sequentially to value/node/string entries
  // (excluding METADATA_NAME, METADATA_KIND, METADATA_NAMED_NODE? Wait: let's track exact md_idx!).
  std::vector<IrMetadata> md_records;
  std::unordered_map<std::uint32_t, std::string> md_kinds;

  // Stable ValId registry: val_types[val_id] = type_id, val_kinds[val_id] = ValKind
  std::vector<std::uint32_t> val_types;
  std::vector<ValKind> val_kinds;

  std::uint32_t alloc_val(std::uint32_t type_id, ValKind kind);
  std::uint32_t val_type(std::uint32_t val_id) const;

  // Type helpers
  std::uint32_t find_void_ty() const;
  std::uint32_t find_int_ty(std::uint32_t bits) const;
  std::uint32_t find_float_ty() const;
  std::uint32_t find_ptr_ty(std::uint32_t elem_ty, std::uint32_t addrspace) const;
  std::uint32_t find_array_ty(std::uint32_t elem_ty, std::uint64_t count) const;
  std::uint32_t find_func_ty(std::uint32_t ret_ty, const std::vector<std::uint32_t>& params) const;

  std::uint32_t get_or_add_int_ty(std::uint32_t bits);
  std::uint32_t get_or_add_float_ty();
  std::uint32_t get_or_add_ptr_ty(std::uint32_t elem_ty, std::uint32_t addrspace);
  std::uint32_t get_or_add_array_ty(std::uint32_t elem_ty, std::uint64_t count);
  std::uint32_t get_or_add_func_ty(std::uint32_t ret_ty, const std::vector<std::uint32_t>& params);

  // Constant helpers
  std::uint32_t get_or_add_const_i32(std::uint32_t v);
  std::uint32_t get_or_add_const_i1(bool v);
  std::uint32_t get_or_add_const_f32_bits(std::uint32_t bits);
  std::uint32_t get_or_add_undef(std::uint32_t type_id);
  bool get_const_i32(std::uint32_t val_id, std::uint32_t& out) const;
  bool get_const_f32_bits(std::uint32_t val_id, std::uint32_t& out) const;

  // Global & function helpers
  std::uint32_t find_func_by_name(std::string_view name) const;
  std::uint32_t get_or_add_dxop_decl(std::string_view name, std::uint32_t ret_ty,
                                     const std::vector<std::uint32_t>& param_tys,
                                     std::uint64_t param_attr = 0);
  std::uint32_t add_groupshared_array(std::uint32_t elem_ty, std::uint64_t count, std::uint32_t align_bytes);
  bool resize_global_array(std::uint32_t global_val_id, std::uint64_t new_count);

  // Metadata helpers
  std::uint32_t get_or_add_md_kind(std::string_view name);
  std::uint32_t add_md_string(std::string_view s);
  std::uint32_t add_md_value(std::uint32_t val_id);
  std::uint32_t add_md_node(const std::vector<std::uint32_t>& md_indices, bool distinct = false);
  std::uint32_t create_loop_dont_unroll_md();
  bool set_entry_num_threads(std::uint32_t x, std::uint32_t y, std::uint32_t z);

  // Instruction builders (allocate ValId automatically if non-void)
  IrInst make_binop(BinOpCode op, std::uint32_t ty, std::uint32_t lhs, std::uint32_t rhs,
                    std::uint64_t flags = 0, bool has_flags = false);
  IrInst make_icmp(ICmpPred pred, std::uint32_t lhs, std::uint32_t rhs);
  IrInst make_cast(CastOpCode op, std::uint32_t dst_ty, std::uint32_t src_val);
  IrInst make_select(std::uint32_t ty, std::uint32_t true_v, std::uint32_t false_v, std::uint32_t cond_v);
  IrInst make_gep(bool inbounds, std::uint32_t src_elem_ty, std::uint32_t result_ptr_ty,
                  std::uint32_t base_ptr, const std::vector<std::uint32_t>& indices);
  IrInst make_load(std::uint32_t loaded_ty, std::uint32_t ptr_val, std::uint32_t align_log2_plus1 = 3,
                   bool is_volatile = false);
  IrInst make_store(std::uint32_t ptr_val, std::uint32_t val, std::uint32_t align_log2_plus1 = 3,
                    bool is_volatile = false);
  IrInst make_call(std::uint32_t callee_val_id, const std::vector<std::uint32_t>& args,
                   std::uint64_t attr = 0, std::uint64_t ccinfo = 0);
  IrInst make_phi(std::uint32_t ty, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& incoming);
  IrInst make_br(std::uint32_t target_bb);
  IrInst make_cond_br(std::uint32_t cond_val, std::uint32_t true_bb, std::uint32_t false_bb);

  // Parse / serialize against BcNode(kModule)
  bool parse_from_bc(const std::vector<BcNode>& top_blocks);
  bool serialize_to_bc(std::vector<BcNode>& out_blocks) const;
};

} // namespace ep::dxil
