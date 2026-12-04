#!/usr/bin/env python3
"""Zero-dependency SPIR-V 1.0 emitter for WarpGrid's portable Vulkan compute backend.

Emits pure SPIR-V 1.0 Core compute shaders (Shader capability, Uniform+BufferBlock
storage buffers, PushConstant blocks, Workgroup shared memory, GLSL.std.450) so the
same bytecode runs on every Vulkan 1.1+ driver: Intel ANV (UHD/Arc), AMD RADV,
NVIDIA, Apple MoltenVK and Mesa Lavapipe. No glslc/glslang/shaderc/spirv-tools needed.

Usage:
  python3 scripts/gen_vulkan_spirv.py --out src/vulkan/spirv_shaders.hpp   # (re)generate
  python3 scripts/gen_vulkan_spirv.py --check src/vulkan/spirv_shaders.hpp # verify committed header
  python3 scripts/gen_vulkan_spirv.py --dump gemv_q4_0                     # disassemble one shader
  python3 scripts/gen_vulkan_spirv.py --selftest                           # emitter/validator self-tests

Kernels (all workgroups are LOCAL x 1 x 1 invocations, LOCAL = 128, the Vulkan
guaranteed minimum of maxComputeWorkGroupInvocations):
  rmsnorm_f32      y[r,i] = x[r,i] * rsqrt(mean(x[r,:]^2) + eps) * w[i]   (1 workgroup / row)
  silu_mul_f32     out[i] = gate[i] / (1 + exp(-gate[i])) * up[i]
  rope_f32         NeoX-style rotary embedding in place over (num_heads, head_dim); host-supplied
                   double inv_freq as fp32 hi/lo, double-float angle, Cody-Waite reduction
  gemv_f32         y[m] (+)= dot(W[m,:], x)  (vec4 loads, 1 workgroup / row, shared reduction)
  gemv_q4_0        same with Q4_0 weights: 20-byte block = f32 scale + 16 nibble bytes
                   (Q4_0_ROWS rows / workgroup, x reused across rows, 2-stage shared reduction)
  softmax_f32      row-wise numerically stable softmax
  attn_decode_f32  single-token GQA decode attention with online (flash-decoding) softmax
"""
from __future__ import annotations

import argparse
import contextlib
import math
import struct
import sys
from dataclasses import dataclass

LOCAL = 128  # workgroup size; 128 is guaranteed by the Vulkan spec on every device

# ----------------------------------------------------------------------------
# SPIR-V enums (only what we use). Values from the SPIR-V 1.0 unified spec.
# ----------------------------------------------------------------------------
MAGIC = 0x07230203
VERSION_1_0 = 0x00010000
GENERATOR = 0  # unregistered tool

class Op:
    Name = 5
    MemberName = 6
    ExtInstImport = 11
    ExtInst = 12
    MemoryModel = 14
    EntryPoint = 15
    ExecutionMode = 16
    Capability = 17
    TypeVoid = 19
    TypeBool = 20
    TypeInt = 21
    TypeFloat = 22
    TypeVector = 23
    TypeArray = 28
    TypeRuntimeArray = 29
    TypeStruct = 30
    TypePointer = 32
    TypeFunction = 33
    ConstantTrue = 41
    ConstantFalse = 42
    Constant = 43
    ConstantComposite = 44
    Function = 54
    FunctionEnd = 56
    Variable = 59
    Load = 61
    Store = 62
    AccessChain = 65
    Decorate = 71
    MemberDecorate = 72
    CompositeConstruct = 80
    CompositeExtract = 81
    ConvertUToF = 112
    Bitcast = 124
    FNegate = 127
    IAdd = 128
    FAdd = 129
    ISub = 130
    FSub = 131
    IMul = 132
    FMul = 133
    UDiv = 134
    FDiv = 136
    UMod = 137
    VectorTimesScalar = 142
    Dot = 148
    LogicalOr = 166
    LogicalAnd = 167
    LogicalNot = 168
    Select = 169
    IEqual = 170
    INotEqual = 171
    UGreaterThan = 172
    UGreaterThanEqual = 174
    ULessThan = 176
    ULessThanEqual = 178
    FOrdLessThan = 184
    FOrdGreaterThan = 186
    ShiftRightLogical = 194
    ShiftLeftLogical = 196
    BitwiseOr = 197
    BitwiseAnd = 199
    ControlBarrier = 224
    LoopMerge = 246
    SelectionMerge = 247
    Label = 248
    Branch = 249
    BranchConditional = 250
    Return = 253

OP_NAMES = {v: k for k, v in vars(Op).items() if not k.startswith("_")}
TERMINATORS = {Op.Branch, Op.BranchConditional, Op.Return}

# Opcodes whose operand 0 is <result type> and operand 1 is <result id>.
RESULT_TYPED = {
    Op.ExtInst, Op.ConstantTrue, Op.ConstantFalse, Op.Constant, Op.ConstantComposite,
    Op.Function, Op.Variable, Op.Load, Op.AccessChain, Op.CompositeConstruct,
    Op.CompositeExtract, Op.ConvertUToF, Op.Bitcast, Op.FNegate, Op.IAdd, Op.FAdd,
    Op.ISub, Op.FSub, Op.IMul, Op.FMul, Op.UDiv, Op.FDiv, Op.UMod, Op.VectorTimesScalar,
    Op.Dot, Op.LogicalOr, Op.LogicalAnd, Op.LogicalNot, Op.Select, Op.IEqual, Op.INotEqual,
    Op.UGreaterThan, Op.UGreaterThanEqual, Op.ULessThan, Op.ULessThanEqual,
    Op.FOrdLessThan, Op.FOrdGreaterThan, Op.ShiftRightLogical, Op.ShiftLeftLogical,
    Op.BitwiseOr, Op.BitwiseAnd,
}
# Opcodes whose operand 0 is <result id> (no result type).
RESULT_ONLY = {
    Op.ExtInstImport, Op.TypeVoid, Op.TypeBool, Op.TypeInt, Op.TypeFloat, Op.TypeVector,
    Op.TypeArray, Op.TypeRuntimeArray, Op.TypeStruct, Op.TypePointer, Op.TypeFunction,
    Op.Label,
}

class Cap:
    Shader = 1

class SC:  # storage classes
    Input = 1
    Uniform = 2
    Workgroup = 4
    Function = 7
    PushConstant = 9

class Dec:  # decorations
    Block = 2
    BufferBlock = 3
    ArrayStride = 6
    BuiltIn = 11
    NonWritable = 24
    NoContraction = 42
    Binding = 33
    DescriptorSet = 34
    Offset = 35

class BuiltIn:
    NumWorkgroups = 24
    WorkgroupId = 26
    LocalInvocationId = 27
    GlobalInvocationId = 28

EXEC_MODEL_GLCOMPUTE = 5
EXEC_MODE_LOCALSIZE = 17
ADDRESSING_LOGICAL = 0
MEMORY_MODEL_GLSL450 = 1
SCOPE_WORKGROUP = 2
SEM_ACQREL_WORKGROUP = 0x8 | 0x100  # AcquireRelease | WorkgroupMemory

class GLSL:  # GLSL.std.450 extended instruction numbers
    Floor = 8
    Sin = 13
    Cos = 14
    Pow = 26
    Exp = 27
    Exp2 = 29
    Log2 = 30
    Sqrt = 31
    InverseSqrt = 32
    FMin = 37
    UMin = 38
    FMax = 40
    UMax = 41
    Fma = 50

def encode_string(s: str) -> list[int]:
    """SPIR-V literal string: UTF-8, nul-terminated, zero-padded to a word boundary."""
    b = s.encode("utf-8") + b"\0"
    b += b"\0" * ((4 - len(b) % 4) % 4)
    return list(struct.unpack(f"<{len(b) // 4}I", b))

def decode_string(words: list[int]) -> tuple[str, int]:
    """Inverse of encode_string; returns (string, words consumed)."""
    raw = b""
    for i, w in enumerate(words):
        chunk = struct.pack("<I", w)
        raw += chunk
        if 0 in chunk:
            return raw.split(b"\0", 1)[0].decode("utf-8"), i + 1
    raise ValueError("unterminated SPIR-V string")

def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]

# ----------------------------------------------------------------------------
# Typed value DSL
# ----------------------------------------------------------------------------
SCALAR_TAGS = {"u32", "f32", "bool"}
VEC_TAGS = {"v3u": ("u32", 3), "v4u": ("u32", 4), "v4f": ("f32", 4)}

@dataclass(frozen=True)
class Ptr:
    id: int
    tag: str        # pointee value tag
    sc: int         # storage class

class Val:
    """An SSA value with a type tag. Python operators emit SPIR-V instructions."""
    __slots__ = ("m", "id", "tag")

    def __init__(self, m: "Module", id_: int, tag: str):
        self.m, self.id, self.tag = m, id_, tag

    def _coerce(self, other) -> "Val":
        if isinstance(other, Val):
            if other.tag != self.tag:
                raise TypeError(f"type mismatch {self.tag} vs {other.tag}")
            return other
        return self.m.const(self.tag, other)

    def _bin(self, other, ops: dict[str, int], swap=False) -> "Val":
        o = self._coerce(other)
        a, b = (o, self) if swap else (self, o)
        base = self.tag if self.tag in SCALAR_TAGS else VEC_TAGS[self.tag][0]
        if base not in ops:
            raise TypeError(f"op not defined for {self.tag}")
        return self.m.op(ops[base], self.tag, a, b)

    def __add__(self, o): return self._bin(o, {"u32": Op.IAdd, "f32": Op.FAdd})
    def __radd__(self, o): return self._bin(o, {"u32": Op.IAdd, "f32": Op.FAdd}, swap=True)
    def __sub__(self, o): return self._bin(o, {"u32": Op.ISub, "f32": Op.FSub})
    def __rsub__(self, o): return self._bin(o, {"u32": Op.ISub, "f32": Op.FSub}, swap=True)
    def __mul__(self, o):
        if self.tag == "v4f" and (isinstance(o, float) or (isinstance(o, Val) and o.tag == "f32")):
            s = o if isinstance(o, Val) else self.m.const("f32", o)
            return self.m.op(Op.VectorTimesScalar, "v4f", self, s)
        return self._bin(o, {"u32": Op.IMul, "f32": Op.FMul})
    def __rmul__(self, o): return self._bin(o, {"u32": Op.IMul, "f32": Op.FMul}, swap=True)
    def __truediv__(self, o): return self._bin(o, {"f32": Op.FDiv})
    def __rtruediv__(self, o): return self._bin(o, {"f32": Op.FDiv}, swap=True)
    def __floordiv__(self, o): return self._bin(o, {"u32": Op.UDiv})
    def __mod__(self, o): return self._bin(o, {"u32": Op.UMod})
    def __and__(self, o): return self._bin(o, {"u32": Op.BitwiseAnd, "bool": Op.LogicalAnd})
    def __or__(self, o): return self._bin(o, {"u32": Op.BitwiseOr, "bool": Op.LogicalOr})
    def __rshift__(self, o): return self._bin(o, {"u32": Op.ShiftRightLogical})
    def __lshift__(self, o): return self._bin(o, {"u32": Op.ShiftLeftLogical})
    def __neg__(self):
        assert self.tag in ("f32", "v4f")
        return self.m.op(Op.FNegate, self.tag, self)
    def __invert__(self):
        assert self.tag == "bool"
        return self.m.op(Op.LogicalNot, "bool", self)

    def _cmp(self, other, ops: dict[str, int]) -> "Val":
        o = self._coerce(other)
        return self.m.op(ops[self.tag], "bool", self, o)
    def __lt__(self, o): return self._cmp(o, {"u32": Op.ULessThan, "f32": Op.FOrdLessThan})
    def __gt__(self, o): return self._cmp(o, {"u32": Op.UGreaterThan, "f32": Op.FOrdGreaterThan})
    def __le__(self, o): return self._cmp(o, {"u32": Op.ULessThanEqual})
    def __ge__(self, o): return self._cmp(o, {"u32": Op.UGreaterThanEqual})
    def eq(self, o): return self._cmp(o, {"u32": Op.IEqual})
    def ne(self, o): return self._cmp(o, {"u32": Op.INotEqual})
    def __getitem__(self, i: int) -> "Val":
        comp, n = VEC_TAGS[self.tag]
        assert 0 <= i < n
        return self.m.op_lit(Op.CompositeExtract, comp, [self.id, i])
    __hash__ = None  # values are not hashable (== is not overloaded on purpose)

class Var:
    """Function-scope mutable variable (lowered to OpVariable Function + load/store)."""

    def __init__(self, m: "Module", ptr: Ptr):
        self.m, self.ptr = m, ptr

    def get(self) -> Val:
        return self.m.load(self.ptr)

    def set(self, v) -> None:
        self.m.store(self.ptr, v)

class Buffer:
    def __init__(self, m: "Module", var_id: int, tag: str, binding: int, name: str):
        self.m, self.var, self.tag, self.binding, self.name = m, var_id, tag, binding, name

    def __getitem__(self, idx) -> Ptr:
        idx = self.m.as_u32(idx)
        return self.m.access_chain(self.var, SC.Uniform, self.tag, [self.m.const("u32", 0), idx])

class Shared:
    def __init__(self, m: "Module", var_id: int, tag: str, n: int):
        self.m, self.var, self.tag, self.n = m, var_id, tag, n

    def __getitem__(self, idx) -> Ptr:
        return self.m.access_chain(self.var, SC.Workgroup, self.tag, [self.m.as_u32(idx)])

# ----------------------------------------------------------------------------
# Module builder (one GLCompute entry point "main" per module)
# ----------------------------------------------------------------------------
class Module:
    def __init__(self, name: str, local_size=(LOCAL, 1, 1)):
        self.name = name
        self.local_size = local_size
        self.bound = 1
        self.debug: list[list[int]] = []
        self.annotations: list[list[int]] = []
        self.globals: list[list[int]] = []   # types, constants, global variables (in order)
        self.func_vars: list[list[int]] = []
        self.body: list[list[int]] = []
        self._types: dict = {}
        self._consts: dict = {}
        self._ptr_types: dict = {}
        self.interface: list[int] = []
        self.bindings: list[tuple[int, str, str]] = []  # (binding, tag, name)
        self.push_fields: list[tuple[str, str]] = []
        self._push_var = None
        self.terminated = False
        self.glsl = self.new_id()
        self.void = self.type_id("void")
        self.fn_type = self._type(("fn", self.void), Op.TypeFunction, self.void)
        self.main = self.new_id()
        self.debug.append([Op.Name, self.main, *encode_string("main")])
        self._builtin_cache: dict[int, Val] = {}
        self._exact = False  # inside no_contraction(): decorate every arithmetic result NoContraction
        self.entry_label = self.new_id()

    # ---- ids / types -------------------------------------------------------
    def new_id(self) -> int:
        i = self.bound
        self.bound += 1
        return i

    def _type(self, key, op, *operands) -> int:
        if key not in self._types:
            rid = self.new_id()
            self.globals.append([op, rid, *operands])
            self._types[key] = rid
        return self._types[key]

    def type_id(self, tag: str) -> int:
        if tag == "void":
            return self._type("void", Op.TypeVoid)
        if tag == "bool":
            return self._type("bool", Op.TypeBool)
        if tag == "u32":
            return self._type("u32", Op.TypeInt, 32, 0)
        if tag == "f32":
            return self._type("f32", Op.TypeFloat, 32)
        if tag in VEC_TAGS:
            comp, n = VEC_TAGS[tag]
            return self._type(tag, Op.TypeVector, self.type_id(comp), n)
        raise KeyError(tag)

    def ptr_type(self, sc: int, type_id: int) -> int:
        return self._type(("ptr", sc, type_id), Op.TypePointer, sc, type_id)

    def const(self, tag: str, value) -> Val:
        key = (tag, value if not isinstance(value, list) else tuple(value))
        if key in self._consts:
            return Val(self, self._consts[key], tag)
        t = self.type_id(tag)
        rid = self.new_id()
        if tag == "u32":
            assert isinstance(value, int) and 0 <= value < 2**32, value
            self.globals.append([Op.Constant, t, rid, value])
        elif tag == "f32":
            self.globals.append([Op.Constant, t, rid, f32_bits(float(value))])
        elif tag == "bool":
            self.globals.append([Op.ConstantTrue if value else Op.ConstantFalse, t, rid])
        elif tag in VEC_TAGS:
            comp, n = VEC_TAGS[tag]
            vals = list(value) if isinstance(value, (list, tuple)) else [value] * n
            assert len(vals) == n
            comps = [self.const(comp, v).id for v in vals]
            self.globals.append([Op.ConstantComposite, t, rid, *comps])
        else:
            raise KeyError(tag)
        self._consts[key] = rid
        return Val(self, rid, tag)

    def as_u32(self, x) -> Val:
        if isinstance(x, Val):
            assert x.tag == "u32", x.tag
            return x
        return self.const("u32", x)

    def as_f32(self, x) -> Val:
        if isinstance(x, Val):
            assert x.tag == "f32", x.tag
            return x
        return self.const("f32", float(x))

    # ---- emission ----------------------------------------------------------
    def emit(self, words: list[int]) -> None:
        if self.terminated:
            raise RuntimeError(f"{self.name}: emitting {OP_NAMES.get(words[0])} into terminated block")
        self.body.append(words)

    def op(self, opcode: int, tag: str, *args: Val) -> Val:
        rid = self.new_id()
        self.emit([opcode, self.type_id(tag), rid, *[a.id for a in args]])
        if self._exact and opcode in (Op.FAdd, Op.FSub, Op.FMul, Op.FNegate):
            self.annotations.append([Op.Decorate, rid, Dec.NoContraction])
        return Val(self, rid, tag)

    @contextlib.contextmanager
    def no_contraction(self):
        """GLSL `precise`: forbid the driver from fusing mul+add into fma or reassociating.
        Needed for error-free transformations (Dekker TwoProduct, Cody-Waite)."""
        prev, self._exact = self._exact, True
        try:
            yield
        finally:
            self._exact = prev

    def op_lit(self, opcode: int, tag: str, operands: list[int]) -> Val:
        rid = self.new_id()
        self.emit([opcode, self.type_id(tag), rid, *operands])
        return Val(self, rid, tag)

    def ext(self, inst: int, tag: str, *args) -> Val:
        vals = [a if isinstance(a, Val) else self.const(tag if tag in SCALAR_TAGS else VEC_TAGS[tag][0], a) for a in args]
        rid = self.new_id()
        self.emit([Op.ExtInst, self.type_id(tag), rid, self.glsl, inst, *[v.id for v in vals]])
        return Val(self, rid, tag)

    def label(self, lid: int) -> None:
        self.body.append([Op.Label, lid])
        self.terminated = False

    def branch(self, target: int) -> None:
        self.emit([Op.Branch, target])
        self.terminated = True

    def branch_cond(self, cond: Val, t: int, f: int) -> None:
        assert cond.tag == "bool"
        self.emit([Op.BranchConditional, cond.id, t, f])
        self.terminated = True

    # ---- memory ------------------------------------------------------------
    def access_chain(self, base: int, sc: int, tag: str, idxs: list[Val]) -> Ptr:
        rid = self.new_id()
        self.emit([Op.AccessChain, self.ptr_type(sc, self.type_id(tag)), rid, base, *[i.id for i in idxs]])
        return Ptr(rid, tag, sc)

    def load(self, ptr: Ptr) -> Val:
        rid = self.new_id()
        self.emit([Op.Load, self.type_id(ptr.tag), rid, ptr.id])
        return Val(self, rid, ptr.tag)

    def store(self, ptr: Ptr, v) -> None:
        if not isinstance(v, Val):
            v = self.const(ptr.tag, v)
        assert v.tag == ptr.tag, (v.tag, ptr.tag)
        self.emit([Op.Store, ptr.id, v.id])

    def var(self, tag: str, init=None) -> Var:
        rid = self.new_id()
        self.func_vars.append([Op.Variable, self.ptr_type(SC.Function, self.type_id(tag)), rid, SC.Function])
        v = Var(self, Ptr(rid, tag, SC.Function))
        if init is not None:
            v.set(init)
        return v

    def buffer(self, binding: int, tag: str, name: str, readonly: bool = False) -> Buffer:
        """Storage buffer `layout(std430, set=0, binding=N) buffer { tag data[]; }` (SPIR-V 1.0 BufferBlock)."""
        elem = self.type_id(tag)
        stride = {"f32": 4, "u32": 4, "v4f": 16, "v4u": 16}[tag]
        rta = self._type(("rta", tag), Op.TypeRuntimeArray, elem)
        if ("rta_dec", tag) not in self._types:
            self._types[("rta_dec", tag)] = True
            self.annotations.append([Op.Decorate, rta, Dec.ArrayStride, stride])
        # one struct per (tag, readonly) so NonWritable member decorations never conflict
        skey = ("ssbo", tag, readonly)
        if skey not in self._types:
            st = self._type(skey, Op.TypeStruct, rta)
            self.annotations.append([Op.Decorate, st, Dec.BufferBlock])
            self.annotations.append([Op.MemberDecorate, st, 0, Dec.Offset, 0])
            if readonly:
                self.annotations.append([Op.MemberDecorate, st, 0, Dec.NonWritable])
        st = self._types[skey]
        var = self.new_id()
        self.globals.append([Op.Variable, self.ptr_type(SC.Uniform, st), var, SC.Uniform])
        self.annotations.append([Op.Decorate, var, Dec.DescriptorSet, 0])
        self.annotations.append([Op.Decorate, var, Dec.Binding, binding])
        self.debug.append([Op.Name, var, *encode_string(name)])
        self.bindings.append((binding, tag, name))
        return Buffer(self, var, tag, binding, name)

    def push_constants(self, fields: list[tuple[str, str]]) -> dict[str, Val]:
        """`layout(push_constant) uniform PC { ... }` with 4-byte scalar members at 4*i."""
        assert self._push_var is None
        member_types = [self.type_id(t) for _, t in fields]
        st = self.new_id()
        self.globals.append([Op.TypeStruct, st, *member_types])
        self.annotations.append([Op.Decorate, st, Dec.Block])
        for i, (nm, _) in enumerate(fields):
            self.annotations.append([Op.MemberDecorate, st, i, Dec.Offset, 4 * i])
            self.debug.append([Op.MemberName, st, i, *encode_string(nm)])
        var = self.new_id()
        self.globals.append([Op.Variable, self.ptr_type(SC.PushConstant, st), var, SC.PushConstant])
        self.debug.append([Op.Name, var, *encode_string("pc")])
        self._push_var = var
        self.push_fields = fields
        # Loads are emitted lazily (at first use) inside the function body.
        out = {}
        for i, (nm, tag) in enumerate(fields):
            ptr = self.access_chain(var, SC.PushConstant, tag, [self.const("u32", i)])
            out[nm] = self.load(ptr)
        return out

    def shared(self, tag: str, n: int, name: str) -> Shared:
        arr = self._type(("arr", tag, n), Op.TypeArray, self.type_id(tag), self.const("u32", n).id)
        var = self.new_id()
        self.globals.append([Op.Variable, self.ptr_type(SC.Workgroup, arr), var, SC.Workgroup])
        self.debug.append([Op.Name, var, *encode_string(name)])
        return Shared(self, var, tag, n)

    def builtin(self, which: int) -> Val:
        if which not in self._builtin_cache:
            var = self.new_id()
            self.globals.append([Op.Variable, self.ptr_type(SC.Input, self.type_id("v3u")), var, SC.Input])
            self.annotations.append([Op.Decorate, var, Dec.BuiltIn, which])
            self.interface.append(var)
            self._builtin_cache[which] = self.load(Ptr(var, "v3u", SC.Input))
        return self._builtin_cache[which]

    # ---- helpers -----------------------------------------------------------
    def select(self, cond: Val, a, b) -> Val:
        tag = a.tag if isinstance(a, Val) else b.tag
        a = a if isinstance(a, Val) else self.const(tag, a)
        b = b if isinstance(b, Val) else self.const(tag, b)
        return self.op(Op.Select, tag, cond, a, b)

    def to_f32(self, u: Val) -> Val:
        assert u.tag in ("u32", "v4u")
        return self.op(Op.ConvertUToF, "f32" if u.tag == "u32" else "v4f", u)

    def bitcast_f32(self, u: Val) -> Val:
        assert u.tag == "u32"
        return self.op(Op.Bitcast, "f32", u)

    def dot(self, a: Val, b: Val) -> Val:
        assert a.tag == b.tag == "v4f"
        return self.op(Op.Dot, "f32", a, b)

    def vec(self, tag: str, comps: list[Val]) -> Val:
        return self.op(Op.CompositeConstruct, tag, *comps)

    def barrier(self) -> None:
        s = self.const("u32", SCOPE_WORKGROUP)
        sem = self.const("u32", SEM_ACQREL_WORKGROUP)
        self.emit([Op.ControlBarrier, s.id, s.id, sem.id])

    @contextlib.contextmanager
    def if_(self, cond: Val):
        then_l, merge_l = self.new_id(), self.new_id()
        self.emit([Op.SelectionMerge, merge_l, 0])
        self.branch_cond(cond, then_l, merge_l)
        self.label(then_l)
        yield
        self.branch(merge_l)
        self.label(merge_l)

    @contextlib.contextmanager
    def for_range(self, start, end, step=1):
        """for (i = start; i < end; i += step) { body }  (unsigned). Yields the loaded i."""
        i = self.var("u32", self.as_u32(start))
        end = self.as_u32(end)
        step = self.as_u32(step)
        header, body, cont, merge = self.new_id(), self.new_id(), self.new_id(), self.new_id()
        self.branch(header)
        self.label(header)
        iv = i.get()
        c = iv < end
        self.emit([Op.LoopMerge, merge, cont, 0])
        self.branch_cond(c, body, merge)
        self.label(body)
        yield iv
        self.branch(cont)
        self.label(cont)
        i.set(i.get() + step)
        self.branch(header)
        self.label(merge)

    def reduce(self, sh: Shared, lid: Val, value: Val, kind: str) -> Val:
        """Workgroup tree reduction of `value` across LOCAL invocations. Every invocation gets the result.
        Ends with a barrier so `sh` may be reused immediately."""
        self.store(sh[lid], value)
        self.barrier()
        s = LOCAL // 2
        while s > 0:
            with self.if_(lid < s):
                a = self.load(sh[lid])
                b = self.load(sh[lid + s])
                r = a + b if kind == "sum" else self.ext(GLSL.FMax, "f32", a, b)
                self.store(sh[lid], r)
            self.barrier()
            s //= 2
        out = self.load(sh[self.const("u32", 0)])
        self.barrier()
        return out

    # ---- finalisation --------------------------------------------------------
    def finish(self) -> list[int]:
        if not self.terminated:
            self.emit([Op.Return])
            self.terminated = True
        insts: list[list[int]] = [
            [Op.Capability, Cap.Shader],
            [Op.ExtInstImport, self.glsl, *encode_string("GLSL.std.450")],
            [Op.MemoryModel, ADDRESSING_LOGICAL, MEMORY_MODEL_GLSL450],
            [Op.EntryPoint, EXEC_MODEL_GLCOMPUTE, self.main, *encode_string("main"), *self.interface],
            [Op.ExecutionMode, self.main, EXEC_MODE_LOCALSIZE, *self.local_size],
            *self.debug,
            *self.annotations,
            *self.globals,
            [Op.Function, self.void, self.main, 0, self.fn_type],
            [Op.Label, self.entry_label],
            *self.func_vars,
            *self.body,
            [Op.FunctionEnd],
        ]
        words = [MAGIC, VERSION_1_0, GENERATOR, self.bound, 0]
        for ins in insts:
            n = len(ins)
            assert n < 0x10000
            words.append((n << 16) | ins[0])
            words.extend(ins[1:])
        for w in words:
            assert 0 <= w < 2**32, w
        return words

# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------
NEG_BIG = -1.0e30  # "minus infinity" that never produces inf-inf = NaN

def k_rmsnorm_f32() -> Module:
    m = Module("rmsnorm_f32")
    x = m.buffer(0, "f32", "x", readonly=True)
    w = m.buffer(1, "f32", "w", readonly=True)
    y = m.buffer(2, "f32", "y")
    pc = m.push_constants([("n", "u32"), ("eps", "f32")])
    sh = m.shared("f32", LOCAL, "red")
    lid = m.builtin(BuiltIn.LocalInvocationId)[0]
    row = m.builtin(BuiltIn.WorkgroupId)[0]
    n = pc["n"]
    base = row * n
    acc = m.var("f32", 0.0)
    with m.for_range(lid, n, LOCAL) as i:
        v = m.load(x[base + i])
        acc.set(m.ext(GLSL.Fma, "f32", v, v, acc.get()))
    total = m.reduce(sh, lid, acc.get(), "sum")
    inv = m.ext(GLSL.InverseSqrt, "f32", total / m.to_f32(n) + pc["eps"])
    with m.for_range(lid, n, LOCAL) as i:
        m.store(y[base + i], m.load(x[base + i]) * inv * m.load(w[i]))
    return m

def k_silu_mul_f32() -> Module:
    m = Module("silu_mul_f32")
    gate = m.buffer(0, "f32", "gate", readonly=True)
    up = m.buffer(1, "f32", "up", readonly=True)
    out = m.buffer(2, "f32", "out")
    pc = m.push_constants([("n", "u32")])
    gid = m.builtin(BuiltIn.GlobalInvocationId)
    nwg = m.builtin(BuiltIn.NumWorkgroups)
    idx = gid[0] + gid[1] * (nwg[0] * LOCAL)  # 2D grid for > 65535 workgroups
    with m.if_(idx < pc["n"]):
        g = m.load(gate[idx])
        s = g / (m.ext(GLSL.Exp, "f32", -g) + 1.0)
        m.store(out[idx], s * m.load(up[idx]))
    return m

TWO_PI = 6.283185307179586
TWO_PI_C1 = 6.25                       # 25/4: 5 significant bits -> k*C1 exact for k < 2^19
TWO_PI_C2 = 0.033203125                # 17/512: 5 significant bits -> k*C2 exact for k < 2^19
TWO_PI_C3 = TWO_PI - TWO_PI_C1 - TWO_PI_C2  # ~ -1.78e-5, its fp32 rounding costs < 1e-12 * k
TWO_PI_INV = 1.0 / TWO_PI
ROPE_MAX_POS = 1 << 21                 # k = pos / 2pi < 2^19 keeps the reduction exact
VELTKAMP = 4097.0                      # 2^12 + 1 splits a 24-bit significand into 12 + 12 bits

def k_rope_f32() -> Module:
    """NeoX/HF rotate_half RoPE, in place. x[h*hd + i] pairs with x[h*hd + i + hd/2].

    angle_i = pos * inv_freq_i with inv_freq_i = theta^(-2i/hd). A GPU `pow` is only a few-ulp
    accurate, and one ulp of inv_freq times pos = 32k is already ~2e-3 rad, so the host computes
    inv_freq in double and passes it as an fp32 (hi, lo) pair (`freqs[2i]`, `freqs[2i+1]`).
    The shader forms pos * (hi + lo) in double-float (Dekker TwoProduct, Veltkamp split) and
    reduces it to [-pi, pi] with a 3-constant Cody-Waite step before Sin/Cos (which Vulkan only
    specifies inside [-pi, pi]). No Fma (Vulkan gives it only FMul+FAdd precision) and every
    arithmetic op in the chain is NoContraction so drivers cannot fuse or reassociate it.
    Accurate to ~1e-6 rad for pos < 2^21."""
    m = Module("rope_f32")
    x = m.buffer(0, "f32", "x")
    fr = m.buffer(1, "f32", "freqs", readonly=True)
    pc = m.push_constants([("pos", "u32"), ("head_dim", "u32"), ("num_heads", "u32")])
    gid = m.builtin(BuiltIn.GlobalInvocationId)
    nwg = m.builtin(BuiltIn.NumWorkgroups)
    idx = gid[0] + gid[1] * (nwg[0] * LOCAL)
    half = pc["head_dim"] >> 1
    with m.if_(idx < pc["num_heads"] * half):
        h = idx // half
        i = idx % half
        base = h * pc["head_dim"] + i
        hi = m.load(fr[i << 1])
        lo = m.load(fr[(i << 1) + 1])
        p = m.to_f32(pc["pos"])  # exact: pos < 2^24
        with m.no_contraction():
            def split(a: Val) -> tuple[Val, Val]:
                c = a * VELTKAMP
                ah = c - (c - a)
                return ah, a - ah
            ph = p * hi
            p_h, p_l = split(p)
            f_h, f_l = split(hi)
            pe = (((p_h * f_h - ph) + p_h * f_l) + p_l * f_h) + p_l * f_l  # p*hi == ph + pe exactly
            ang_lo = pe + p * lo
            def reduce(k: Val) -> Val:
                return ((ph - k * TWO_PI_C1) - k * TWO_PI_C2) + (ang_lo - k * TWO_PI_C3)
            # fp32 ph * (1/2pi) is off by up to ~1/64 of a period near 2^21, so floor() can pick
            # the adjacent k and leave |r| up to ~0.1 rad past pi: step k once and reduce again.
            k = m.ext(GLSL.Floor, "f32", ph * TWO_PI_INV + 0.5)
            r0 = reduce(k)
            k = m.select(r0 > math.pi, k + 1.0, k)
            k = m.select(r0 < -math.pi, k - 1.0, k)
            r = reduce(k)
        c = m.ext(GLSL.Cos, "f32", r)
        s = m.ext(GLSL.Sin, "f32", r)
        x0 = m.load(x[base])
        x1 = m.load(x[base + half])
        m.store(x[base], x0 * c - x1 * s)
        m.store(x[base + half], x0 * s + x1 * c)
    return m

def _gemv_row(m: Module, pc) -> tuple[Val, Val, Val, Val]:
    lid = m.builtin(BuiltIn.LocalInvocationId)[0]
    wg = m.builtin(BuiltIn.WorkgroupId)
    nwg = m.builtin(BuiltIn.NumWorkgroups)
    row = wg[0] + wg[1] * nwg[0]
    valid = row < pc["M"]
    rowc = m.select(valid, row, 0)  # keep the whole workgroup in uniform control flow
    return lid, row, rowc, valid

def _gemv_store(m: Module, y: Buffer, pc, lid, row, valid, total) -> None:
    with m.if_(lid.eq(0) & valid):
        prev = m.select(pc["accumulate"].ne(0), m.load(y[row]), 0.0)
        m.store(y[row], total + prev)

def k_gemv_f32() -> Module:
    """y[M] (+)= W[M,K] x[K]; K % 4 == 0. One workgroup per row, vec4 loads, shared tree reduction."""
    m = Module("gemv_f32")
    W = m.buffer(0, "v4f", "W", readonly=True)
    x = m.buffer(1, "v4f", "x", readonly=True)
    y = m.buffer(2, "f32", "y")
    pc = m.push_constants([("M", "u32"), ("K", "u32"), ("accumulate", "u32")])
    sh = m.shared("f32", LOCAL, "red")
    lid, row, rowc, valid = _gemv_row(m, pc)
    k4 = pc["K"] >> 2
    base = rowc * k4
    acc = m.var("f32", 0.0)
    with m.for_range(lid, k4, LOCAL) as j:
        acc.set(acc.get() + m.dot(m.load(W[base + j]), m.load(x[j])))
    total = m.reduce(sh, lid, acc.get(), "sum")
    _gemv_store(m, y, pc, lid, row, valid, total)
    return m

Q4_0_BLOCK = 32
Q4_0_WORDS = 5  # f32 scale + 4 words of 8 nibbles
Q4_0_ROWS = 8   # gemv_q4_0 output rows per workgroup (power of two, <= LOCAL)
Q4_0_LPB = 2    # gemv_q4_0 lanes per Q4_0 block (1, 2 or 4); each lane owns 4 / LPB qs words

def k_gemv_q4_0() -> Module:
    """y[M] (+)= dequant(Wq)[M,K] x[K]; K % 32 == 0.
    Block (20 bytes = 5 u32): word0 = f32 scale d, words 1..4 = 16 bytes qs[16];
    element j (0..15) = (qs[j] & 15) - 8, element j+16 = (qs[j] >> 4) - 8, times d
    (identical nibble order to llama.cpp Q4_0, with an f32 instead of f16 scale).

    One workgroup computes R = Q4_0_ROWS consecutive rows. LPB lanes share a block, each owning
    4/LPB qs words, so a warp/SIMD reads contiguous qs words, one broadcast scale per block and
    contiguous x. Each lane loads its x slice once per block and reuses it, in registers, for all
    R rows (R accumulators). The R x LOCAL partials are then summed in shared memory in two
    stages (2 barriers instead of the 7-step tree of a one-row-per-workgroup kernel)."""
    m = Module("gemv_q4_0")
    W = m.buffer(0, "u32", "Wq", readonly=True)
    x = m.buffer(1, "v4f", "x", readonly=True)
    y = m.buffer(2, "f32", "y")
    pc = m.push_constants([("M", "u32"), ("K", "u32"), ("accumulate", "u32")])
    R, T = Q4_0_ROWS, LOCAL // Q4_0_ROWS  # rows per workgroup, reduction lanes per row
    # Row partials live at sh[r*STRIDE + lid]; the +T pad puts the T lanes of each of the
    # rows a 32-wide warp/SIMD reads in stage 1 on distinct banks.
    STRIDE = LOCAL + T
    sh = m.shared("f32", R * STRIDE, "part")
    sh2 = m.shared("f32", LOCAL, "part2")
    lid = m.builtin(BuiltIn.LocalInvocationId)[0]
    wg = m.builtin(BuiltIn.WorkgroupId)
    nwg = m.builtin(BuiltIn.NumWorkgroups)
    row0 = (wg[0] + wg[1] * nwg[0]) * R
    nb = pc["K"] >> 5
    # Lane `sub` of a block owns qs words w0..w0+WPL-1, i.e. elements 4w..4w+3 (low nibbles,
    # x vec4 8b+w) and 16+4w..16+4w+3 (high nibbles, x vec4 8b+4+w). LOCAL/LPB blocks per pass.
    LPB = Q4_0_LPB
    WPL = 4 // LPB
    sub = lid & (LPB - 1)
    blk = lid >> (LPB.bit_length() - 1)
    w0 = sub * WPL
    sh_lo = m.const("v4u", [0, 8, 16, 24])
    sh_hi = m.const("v4u", [4, 12, 20, 28])
    mask = m.const("v4u", [15, 15, 15, 15])
    eight = m.const("v4f", [8.0, 8.0, 8.0, 8.0])
    last = pc["M"] - 1
    rbase = []
    for r in range(R):
        rowc = m.ext(GLSL.UMin, "u32", row0 + r, last)  # tail rows re-read the last row; never stored
        rbase.append(rowc * nb * Q4_0_WORDS)
    accs = [m.var("f32", 0.0) for _ in range(R)]
    with m.for_range(blk, nb, LOCAL // LPB) as b:
        xb = (b << 3) + w0
        xs = [(m.load(x[xb + j]), m.load(x[xb + (4 + j)])) for j in range(WPL)]
        bw = b * Q4_0_WORDS
        qo = bw + 1 + w0
        for r in range(R):
            d = m.bitcast_f32(m.load(W[rbase[r] + bw]))
            t = None
            for j in range(WPL):
                q = m.load(W[rbase[r] + qo + j])
                qv = m.vec("v4u", [q, q, q, q])
                lo = m.to_f32((qv >> sh_lo) & mask) - eight
                hi = m.to_f32((qv >> sh_hi) & mask) - eight
                tj = m.dot(lo, xs[j][0]) + m.dot(hi, xs[j][1])
                t = tj if t is None else t + tj
            accs[r].set(m.ext(GLSL.Fma, "f32", d, t, accs[r].get()))
    for r in range(R):
        m.store(sh[r * STRIDE + lid], accs[r].get())
    m.barrier()
    # stage 1: lane t sums row t/T's partials p, p+T, ..., p+(R-1)T (p = t%T) -> sh2[t]
    rr = lid >> (T.bit_length() - 1)
    p = lid & (T - 1)
    base = rr * STRIDE + p
    s = m.load(sh[base])
    for i in range(1, R):
        s = s + m.load(sh[base + i * T])
    m.store(sh2[lid], s)
    m.barrier()
    # stage 2: lane r < R sums the T stage-1 sums of row row0 + r
    row = row0 + lid
    with m.if_((lid < R) & (row < pc["M"])):
        b2 = lid * T
        tot = m.load(sh2[b2])
        for i in range(1, T):
            tot = tot + m.load(sh2[b2 + i])
        prev = m.select(pc["accumulate"].ne(0), m.load(y[row]), 0.0)
        m.store(y[row], tot + prev)
    return m

def k_softmax_f32() -> Module:
    m = Module("softmax_f32")
    x = m.buffer(0, "f32", "x", readonly=True)
    y = m.buffer(1, "f32", "y")
    pc = m.push_constants([("ncols", "u32")])
    sh = m.shared("f32", LOCAL, "red")
    lid = m.builtin(BuiltIn.LocalInvocationId)[0]
    row = m.builtin(BuiltIn.WorkgroupId)[0]
    n = pc["ncols"]
    base = row * n
    mx = m.var("f32", NEG_BIG)
    with m.for_range(lid, n, LOCAL) as i:
        mx.set(m.ext(GLSL.FMax, "f32", mx.get(), m.load(x[base + i])))
    gmax = m.reduce(sh, lid, mx.get(), "max")
    sm = m.var("f32", 0.0)
    with m.for_range(lid, n, LOCAL) as i:
        sm.set(sm.get() + m.ext(GLSL.Exp, "f32", m.load(x[base + i]) - gmax))
    total = m.reduce(sh, lid, sm.get(), "sum")
    inv = 1.0 / total
    with m.for_range(lid, n, LOCAL) as i:
        m.store(y[base + i], m.ext(GLSL.Exp, "f32", m.load(x[base + i]) - gmax) * inv)
    return m

ATTN_MAX_HEAD_DIM = 2 * LOCAL

def k_attn_decode_f32() -> Module:
    """Single-token GQA decode attention, one workgroup per query head, online softmax over
    tiles of LOCAL cached positions (one KV pass).
      Q[n_heads, D], K/V[seq_len, n_kv_heads, D], O[n_heads, D]; D % 4 == 0, D <= 256.
      kv_head = h / (n_heads / n_kv_heads)."""
    m = Module("attn_decode_f32")
    Q = m.buffer(0, "v4f", "Q", readonly=True)
    K = m.buffer(1, "v4f", "K", readonly=True)
    V = m.buffer(2, "f32", "V", readonly=True)
    O = m.buffer(3, "f32", "O")
    pc = m.push_constants([("seq_len", "u32"), ("n_heads", "u32"), ("n_kv_heads", "u32"),
                           ("head_dim", "u32"), ("scale", "f32")])
    qsh = m.shared("v4f", ATTN_MAX_HEAD_DIM // 4, "q_sh")
    psh = m.shared("f32", LOCAL, "p_sh")
    red = m.shared("f32", LOCAL, "red")
    lid = m.builtin(BuiltIn.LocalInvocationId)[0]
    h = m.builtin(BuiltIn.WorkgroupId)[0]
    D = pc["head_dim"]
    S = pc["seq_len"]
    nkv = pc["n_kv_heads"]
    d4 = D >> 2
    kvh = h // (pc["n_heads"] // nkv)
    with m.for_range(lid, d4, LOCAL) as i:
        m.store(qsh[i], m.load(Q[h * d4 + i]) * pc["scale"])
    m.barrier()
    m_run = m.var("f32", NEG_BIG)
    l_run = m.var("f32", 0.0)
    acc0 = m.var("f32", 0.0)
    acc1 = m.var("f32", 0.0)
    d0 = lid
    d1 = lid + LOCAL
    with m.for_range(0, S, LOCAL) as t0:
        s = t0 + lid
        valid = s < S
        sc = m.var("f32", NEG_BIG)
        with m.if_(valid):
            kb = (s * nkv + kvh) * d4
            dsum = m.var("f32", 0.0)
            with m.for_range(0, d4, 1) as j:
                dsum.set(dsum.get() + m.dot(m.load(K[kb + j]), m.load(qsh[j])))
            sc.set(dsum.get())
        score = sc.get()
        tile_max = m.reduce(red, lid, score, "max")
        m_old = m_run.get()
        m_new = m.ext(GLSL.FMax, "f32", m_old, tile_max)
        p = m.select(valid, m.ext(GLSL.Exp, "f32", score - m_new), 0.0)
        m.store(psh[lid], p)
        tile_sum = m.reduce(red, lid, p, "sum")  # its barriers also publish psh
        corr = m.ext(GLSL.Exp, "f32", m_old - m_new)
        l_run.set(m.ext(GLSL.Fma, "f32", l_run.get(), corr, tile_sum))
        acc0.set(acc0.get() * corr)
        acc1.set(acc1.get() * corr)
        cnt = m.ext(GLSL.UMin, "u32", S - t0, LOCAL)
        with m.for_range(0, cnt, 1) as jj:
            pj = m.load(psh[jj])
            vb = ((t0 + jj) * nkv + kvh) * D
            with m.if_(d0 < D):
                acc0.set(m.ext(GLSL.Fma, "f32", pj, m.load(V[vb + d0]), acc0.get()))
            with m.if_(d1 < D):
                acc1.set(m.ext(GLSL.Fma, "f32", pj, m.load(V[vb + d1]), acc1.get()))
        m_run.set(m_new)
        m.barrier()  # psh is rewritten by the next tile
    inv_l = 1.0 / l_run.get()
    with m.if_(d0 < D):
        m.store(O[h * D + d0], acc0.get() * inv_l)
    with m.if_(d1 < D):
        m.store(O[h * D + d1], acc1.get() * inv_l)
    return m

KERNELS = [
    ("rmsnorm_f32", k_rmsnorm_f32),
    ("silu_mul_f32", k_silu_mul_f32),
    ("rope_f32", k_rope_f32),
    ("gemv_f32", k_gemv_f32),
    ("gemv_q4_0", k_gemv_q4_0),
    ("softmax_f32", k_softmax_f32),
    ("attn_decode_f32", k_attn_decode_f32),
]

# ----------------------------------------------------------------------------
# Structural validator (subset of spirv-val that matters for these modules)
# ----------------------------------------------------------------------------
class SpirvError(Exception):
    pass

def parse(words: list[int]) -> list[tuple[int, list[int]]]:
    if len(words) < 5:
        raise SpirvError("module shorter than header")
    if words[0] != MAGIC:
        raise SpirvError(f"bad magic {words[0]:#x}")
    if words[1] != VERSION_1_0:
        raise SpirvError(f"version {words[1]:#x} != SPIR-V 1.0")
    if words[4] != 0:
        raise SpirvError("schema must be 0")
    insts = []
    i = 5
    while i < len(words):
        wc, op = words[i] >> 16, words[i] & 0xFFFF
        if wc == 0:
            raise SpirvError(f"zero word count at word {i}")
        if i + wc > len(words):
            raise SpirvError(f"instruction {OP_NAMES.get(op, op)} at word {i} overruns module")
        insts.append((op, words[i + 1:i + wc]))
        i += wc
    if i != len(words):
        raise SpirvError("trailing words")
    return insts

LAYOUT_ORDER = [  # logical layout sections (SPIR-V spec 2.4)
    {Op.Capability}, {Op.ExtInstImport}, {Op.MemoryModel}, {Op.EntryPoint},
    {Op.ExecutionMode}, {Op.Name, Op.MemberName}, {Op.Decorate, Op.MemberDecorate},
]

def validate(words: list[int], name: str = "?") -> dict:
    """Validate structure. Returns a summary dict. Raises SpirvError on any problem."""
    insts = parse(words)
    bound = words[3]
    defined: dict[int, int] = {}
    info = {"bound": bound, "words": len(words), "glsl_ops": set(), "decorations": set(),
            "bindings": {}, "local_size": None, "entry": None, "push_offsets": [],
            "n_insts": len(insts)}

    def define(rid: int, op: int):
        if not (0 < rid < bound):
            raise SpirvError(f"{name}: id {rid} out of bound {bound}")
        if rid in defined:
            raise SpirvError(f"{name}: id {rid} defined twice")
        defined[rid] = op

    # logical layout
    section = 0
    in_function = False
    fn_seen = False
    for op, ops in insts:
        if op == Op.Function:
            in_function = True
            fn_seen = True
            continue
        if in_function:
            if op == Op.FunctionEnd:
                in_function = False
            continue
        if fn_seen:
            raise SpirvError(f"{name}: {OP_NAMES.get(op, op)} after function")
        placed = False
        for idx in range(section, len(LAYOUT_ORDER)):
            if op in LAYOUT_ORDER[idx]:
                section = idx
                placed = True
                break
        if not placed:
            if any(op in s for s in LAYOUT_ORDER):
                raise SpirvError(f"{name}: {OP_NAMES.get(op, op)} out of logical layout order")
            section = len(LAYOUT_ORDER)  # types/constants/global variables
    if in_function:
        raise SpirvError(f"{name}: function without OpFunctionEnd")
    if not fn_seen:
        raise SpirvError(f"{name}: no OpFunction")
    caps =[ops for op, ops in insts if op == Op.Capability]
    if [Cap.Shader] not in caps:
        raise SpirvError(f"{name}: missing Capability Shader")

    glsl_id = None
    fn_types = {}
    for op, ops in insts:
        if op in RESULT_ONLY:
            define(ops[0], op)
            if op == Op.ExtInstImport:
                s, _ = decode_string(ops[1:])
                if s != "GLSL.std.450":
                    raise SpirvError(f"{name}: unexpected ext import {s}")
                glsl_id = ops[0]
        elif op in RESULT_TYPED:
            if ops[0] not in defined:
                raise SpirvError(f"{name}: result type {ops[0]} of {OP_NAMES.get(op)} not defined before use")
            define(ops[1], op)
        if op == Op.TypeFunction:
            fn_types[ops[0]] = ops
        if op == Op.ExtInst:
            if ops[2] != glsl_id:
                raise SpirvError(f"{name}: ExtInst set {ops[2]} is not GLSL.std.450")
            info["glsl_ops"].add(ops[3])
        if op == Op.EntryPoint:
            if ops[0] != EXEC_MODEL_GLCOMPUTE:
                raise SpirvError(f"{name}: entry point model {ops[0]} != GLCompute")
            ep_name, used = decode_string(ops[2:])
            info["entry"] = (ops[1], ep_name, ops[2 + used:])
        if op == Op.ExecutionMode and ops[1] == EXEC_MODE_LOCALSIZE:
            info["local_size"] = tuple(ops[2:5])
        if op == Op.Decorate:
            info["decorations"].add(ops[1])
            if ops[1] == Dec.Binding:
                info["bindings"].setdefault(ops[0], {})["binding"] = ops[2]
            if ops[1] == Dec.DescriptorSet:
                info["bindings"].setdefault(ops[0], {})["set"] = ops[2]
        if op == Op.MemberDecorate:
            info["decorations"].add(ops[2])
    if glsl_id is None:
        raise SpirvError(f"{name}: missing OpExtInstImport GLSL.std.450")
    if info["entry"] is None:
        raise SpirvError(f"{name}: missing OpEntryPoint")
    if info["local_size"] is None:
        raise SpirvError(f"{name}: missing OpExecutionMode LocalSize")
    if [ADDRESSING_LOGICAL, MEMORY_MODEL_GLSL450] not in [ops for op, ops in insts if op == Op.MemoryModel]:
        raise SpirvError(f"{name}: memory model must be Logical GLSL450")

    # forward references are allowed only for labels / the function / variables in branches & names
    all_ids = set(defined)
    for op, ops in insts:
        refs: list[int] = []
        if op in (Op.Name, Op.MemberName, Op.Decorate, Op.MemberDecorate):
            refs = [ops[0]]
        elif op == Op.EntryPoint:
            refs = [ops[1], *info["entry"][2]]
        elif op == Op.ExecutionMode:
            refs = [ops[0]]
        elif op in (Op.Branch,):
            refs = [ops[0]]
        elif op == Op.BranchConditional:
            refs = ops[:3]
        elif op == Op.LoopMerge:
            refs = ops[:2]
        elif op == Op.SelectionMerge:
            refs = ops[:1]
        elif op in (Op.Load,):
            refs = [ops[2]]
        elif op == Op.Store:
            refs = ops[:2]
        elif op == Op.ControlBarrier:
            refs = ops[:3]
        elif op == Op.CompositeExtract:
            refs = [ops[2]]
        elif op == Op.ExtInst:
            refs = ops[4:]
        elif op == Op.Function:
            refs = [ops[3]]
        elif op in RESULT_TYPED and op not in (Op.Constant, Op.ConstantTrue, Op.ConstantFalse, Op.Variable):
            refs = ops[2:]
        elif op == Op.TypePointer:
            refs = [ops[2]]
        elif op in (Op.TypeVector, Op.TypeRuntimeArray):
            refs = [ops[1]]
        elif op == Op.TypeArray:
            refs = ops[1:3]
        elif op in (Op.TypeStruct, Op.TypeFunction):
            refs = ops[1:]
        for r in refs:
            if r not in all_ids:
                raise SpirvError(f"{name}: {OP_NAMES.get(op, op)} references undefined id {r}")

    # function body: block structure, terminators, Function variables only in the entry block
    body = []
    in_fn = False
    for op, ops in insts:
        if op == Op.Function:
            in_fn = True
            continue
        if op == Op.FunctionEnd:
            in_fn = False
            continue
        if in_fn:
            body.append((op, ops))
    if not body or body[0][0] != Op.Label:
        raise SpirvError(f"{name}: function must start with OpLabel")
    open_block = False
    block_idx = -1
    seen_non_var = False
    labels_defined = set()
    branch_targets = set()
    for k, (op, ops) in enumerate(body):
        if op == Op.Label:
            if open_block:
                raise SpirvError(f"{name}: OpLabel inside an unterminated block")
            open_block = True
            block_idx += 1
            labels_defined.add(ops[0])
            continue
        if not open_block:
            raise SpirvError(f"{name}: {OP_NAMES.get(op, op)} outside any block")
        if op == Op.Variable:
            if block_idx != 0 or seen_non_var or ops[2] != SC.Function:
                raise SpirvError(f"{name}: function OpVariable must lead the entry block")
        else:
            seen_non_var = True
        if op in (Op.LoopMerge, Op.SelectionMerge):
            nxt = body[k + 1][0] if k + 1 < len(body) else None
            if nxt not in (Op.Branch, Op.BranchConditional):
                raise SpirvError(f"{name}: merge instruction not followed by a branch")
            if op == Op.SelectionMerge and nxt != Op.BranchConditional:
                raise SpirvError(f"{name}: OpSelectionMerge must precede OpBranchConditional")
        if op == Op.Branch:
            branch_targets.add(ops[0])
        if op == Op.BranchConditional:
            branch_targets.update(ops[1:3])
        if op in TERMINATORS:
            open_block = False
    if open_block:
        raise SpirvError(f"{name}: last block not terminated")
    missing = branch_targets - labels_defined
    if missing:
        raise SpirvError(f"{name}: branch to undefined labels {sorted(missing)}")
    if max(defined) >= bound:
        raise SpirvError(f"{name}: id >= bound")
    if max(defined) != bound - 1:
        raise SpirvError(f"{name}: bound {bound} is not tight (max id {max(defined)})")
    return info

EXPECTED_GLSL_OPS = {
    "rmsnorm_f32": {GLSL.Fma, GLSL.InverseSqrt},
    "silu_mul_f32": {GLSL.Exp},
    "rope_f32": {GLSL.Cos, GLSL.Sin, GLSL.Floor},
    "gemv_f32": set(),
    "gemv_q4_0": {GLSL.Fma, GLSL.UMin},
    "softmax_f32": {GLSL.FMax, GLSL.Exp},
    "attn_decode_f32": {GLSL.FMax, GLSL.Exp, GLSL.Fma, GLSL.UMin},
}

REQUIRED_DECORATIONS = {Dec.BufferBlock, Dec.Block, Dec.ArrayStride, Dec.Offset, Dec.DescriptorSet, Dec.Binding, Dec.BuiltIn}

def check_kernel(name: str, words: list[int], m: Module | None = None) -> dict:
    info = validate(words, name)
    if info["local_size"] != (LOCAL, 1, 1):
        raise SpirvError(f"{name}: LocalSize {info['local_size']} != ({LOCAL},1,1)")
    ep_id, ep_name, iface = info["entry"]
    if ep_name != "main":
        raise SpirvError(f"{name}: entry point name {ep_name!r}")
    if not iface:
        raise SpirvError(f"{name}: entry point has empty interface (builtins must be listed)")
    missing = REQUIRED_DECORATIONS - info["decorations"]
    if missing:
        raise SpirvError(f"{name}: missing decorations {sorted(missing)}")
    for var, b in info["bindings"].items():
        if b.get("set") != 0 or "binding" not in b:
            raise SpirvError(f"{name}: variable {var} lacks DescriptorSet 0 / Binding")
    nb = sorted(b["binding"] for b in info["bindings"].values())
    if nb != list(range(len(nb))):
        raise SpirvError(f"{name}: bindings {nb} are not dense 0..N-1")
    if m is not None and len(nb) != len(m.bindings):
        raise SpirvError(f"{name}: binding count mismatch")
    want = EXPECTED_GLSL_OPS.get(name)
    if want is not None and info["glsl_ops"] != want:
        raise SpirvError(f"{name}: GLSL.std.450 ops {sorted(info['glsl_ops'])} != expected {sorted(want)}")
    return info

# ----------------------------------------------------------------------------
# Disassembler (debug aid)
# ----------------------------------------------------------------------------
def disassemble(words: list[int]) -> str:
    lines = [f"; magic {words[0]:#010x} version {words[1]:#010x} bound {words[3]}"]
    for op, ops in parse(words):
        nm = OP_NAMES.get(op, str(op))
        if op in (Op.Name, Op.MemberName, Op.ExtInstImport, Op.EntryPoint):
            lines.append(f"Op{nm} {ops}")
        elif op in RESULT_TYPED:
            lines.append(f"%{ops[1]} = Op{nm} %{ops[0]} {' '.join(map(str, ops[2:]))}")
        elif op in RESULT_ONLY:
            lines.append(f"%{ops[0]} = Op{nm} {' '.join(map(str, ops[1:]))}")
        else:
            lines.append(f"Op{nm} {' '.join(map(str, ops))}")
    return "\n".join(lines)

# ----------------------------------------------------------------------------
# Header emission
# ----------------------------------------------------------------------------
def build_all() -> list[tuple[str, Module, list[int]]]:
    out = []
    for name, fn in KERNELS:
        m = fn()
        words = m.finish()
        check_kernel(name, words, m)
        out.append((name, m, words))
    return out

def render_header(mods) -> str:
    L = []
    L.append("// AUTO-GENERATED by scripts/gen_vulkan_spirv.py -- DO NOT EDIT.")
    L.append("// Regenerate: python3 scripts/gen_vulkan_spirv.py --out src/vulkan/spirv_shaders.hpp")
    L.append("// Pure SPIR-V 1.0 Core compute shaders (Shader capability, BufferBlock SSBOs,")
    L.append("// PushConstant blocks, GLSL.std.450). Runs on any Vulkan 1.1+ device.")
    L.append("#pragma once")
    L.append("#include <cstddef>")
    L.append("#include <cstdint>")
    L.append("")
    L.append("namespace warpgrid::vulkan::spirv {")
    L.append("")
    L.append(f"inline constexpr uint32_t kLocalSize = {LOCAL};")
    L.append(f"inline constexpr uint32_t kAttnMaxHeadDim = {ATTN_MAX_HEAD_DIM};")
    L.append(f"inline constexpr uint32_t kRopeMaxPos = {ROPE_MAX_POS};")
    L.append(f"inline constexpr uint32_t kQ4_0BlockElems = {Q4_0_BLOCK};")
    L.append(f"inline constexpr uint32_t kQ4_0BlockWords = {Q4_0_WORDS};")
    L.append(f"inline constexpr uint32_t kQ4_0RowsPerGroup = {Q4_0_ROWS};")
    L.append("")
    for name, m, words in mods:
        push = ", ".join(f"{t} {n}" for n, t in m.push_fields)
        binds = ", ".join(f"{b}:{t} {n}" for b, t, n in sorted(m.bindings))
        L.append(f"// {name}: {len(words)} words, bound {words[3]}; bindings [{binds}]; push {{{push}}}")
        L.append(f"inline constexpr uint32_t k_{name}[{len(words)}] = {{")
        for i in range(0, len(words), 8):
            L.append("    " + ", ".join(f"0x{w:08x}u" for w in words[i:i + 8]) + ",")
        L.append("};")
        L.append("")
    L.append("struct ShaderInfo {")
    L.append("    const char* name;")
    L.append("    const uint32_t* code;")
    L.append("    size_t words;")
    L.append("    uint32_t num_bindings;")
    L.append("    uint32_t push_constant_bytes;")
    L.append("};")
    L.append("")
    L.append("enum class Kernel : uint32_t {")
    for i, (name, _, _) in enumerate(mods):
        L.append(f"    {name} = {i},")
    L.append(f"    count = {len(mods)},")
    L.append("};")
    L.append("")
    L.append(f"inline constexpr ShaderInfo kShaders[{len(mods)}] = {{")
    for name, m, words in mods:
        L.append(f'    {{"{name}", k_{name}, {len(words)}, {len(m.bindings)}, {4 * len(m.push_fields)}}},')
    L.append("};")
    L.append("")
    L.append("}  // namespace warpgrid::vulkan::spirv")
    L.append("")
    return "\n".join(L)

def selftest() -> int:
    """Checks the emitter + validator on golden facts and on deliberately corrupted modules."""
    fails = 0

    def expect(cond: bool, what: str) -> None:
        nonlocal fails
        print(f"  [{'PASS' if cond else 'FAIL'}] {what}", file=sys.stderr)
        fails += 0 if cond else 1

    def rejects(words: list[int], what: str) -> None:
        try:
            check_kernel("gemv_f32", words)
        except SpirvError:
            expect(True, f"validator rejects {what}")
        else:
            expect(False, f"validator rejects {what}")

    expect(encode_string("main") == [0x6E69616D, 0], "string 'main' encodes as 2 words (nul in its own word)")
    expect(decode_string(encode_string("GLSL.std.450")) == ("GLSL.std.450", 4), "GLSL.std.450 round-trips in 4 words")
    expect(f32_bits(1.0) == 0x3F800000, "f32 1.0 bit pattern")
    mods = build_all()
    for name, _, words in mods:
        expect(words[0] == MAGIC and words[1] == VERSION_1_0 and words[4] == 0, f"{name}: header magic/version/schema")
        expect(words[5] == ((2 << 16) | Op.Capability) and words[6] == Cap.Shader, f"{name}: first inst OpCapability Shader")
    rope = dict((n, w) for n, _, w in mods)["rope_f32"]
    n_nc = sum(1 for op, ops in parse(rope) if op == Op.Decorate and ops[1] == Dec.NoContraction)
    expect(n_nc >= 20, f"rope_f32: double-float angle ops decorated NoContraction ({n_nc})")
    expect(GLSL.Pow not in validate(rope, "rope_f32")["glsl_ops"], "rope_f32: no fp32 Pow (host double inv_freq)")
    rope_ops = [op for op, _ in parse(rope)]
    expect(rope_ops.count(Op.Select) == 2 and Op.FOrdGreaterThan in rope_ops and Op.FOrdLessThan in rope_ops,
           "rope_f32: k wrap-corrected so Sin/Cos see |r| <= pi (2 OpSelect on FOrdGreaterThan/FOrdLessThan)")
    good = dict((n, w) for n, _, w in mods)["gemv_f32"]
    bad = list(good); bad[0] = 0x03022307
    rejects(bad, "byte-swapped magic")
    bad = list(good); bad[1] = 0x00010300
    rejects(bad, "SPIR-V version != 1.0")
    bad = list(good); bad[3] += 7
    rejects(bad, "non-tight bound")
    bad = list(good); bad[3] -= 1
    rejects(bad, "id beyond bound")
    bad = list(good); bad[5] = (3 << 16) | Op.Capability
    rejects(bad, "wrong instruction word count")
    bad = good[:-1]
    rejects(bad, "truncated module (missing OpFunctionEnd)")
    # LocalSize operand: find OpExecutionMode and change x
    i = 5
    while i < len(good):
        wc, op = good[i] >> 16, good[i] & 0xFFFF
        if op == Op.ExecutionMode:
            bad = list(good); bad[i + 3] = 64
            rejects(bad, "LocalSize != kLocalSize")
            break
        i += wc
    print(f"selftest: {'OK' if fails == 0 else f'{fails} FAILED'}", file=sys.stderr)
    return 1 if fails else 0

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write the C++ header here")
    ap.add_argument("--check", help="verify an existing header matches the generator output")
    ap.add_argument("--dump", help="print a disassembly of one kernel")
    ap.add_argument("--spv-dir", help="also write <kernel>.spv binaries into this directory")
    ap.add_argument("--selftest", action="store_true", help="run emitter/validator self-tests and exit")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    mods = build_all()
    for name, _, words in mods:
        info = validate(words, name)
        print(f"  {name:<16} {len(words):5d} words  bound {words[3]:4d}  insts {info['n_insts']:4d}  "
              f"GLSL.std.450 ops {sorted(info['glsl_ops'])}", file=sys.stderr)
    hdr = render_header(mods)
    if args.dump:
        for name, _, words in mods:
            if name == args.dump:
                print(disassemble(words))
                break
        else:
            print(f"unknown kernel {args.dump}", file=sys.stderr)
            return 2
    if args.spv_dir:
        import os
        os.makedirs(args.spv_dir, exist_ok=True)
        for name, _, words in mods:
            with open(os.path.join(args.spv_dir, f"{name}.spv"), "wb") as f:
                f.write(struct.pack(f"<{len(words)}I", *words))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(hdr)
        print(f"wrote {args.out} ({len(mods)} kernels)", file=sys.stderr)
    if args.check:
        with open(args.check, encoding="utf-8") as f:
            cur = f.read()
        if cur != hdr:
            print(f"STALE: {args.check} differs from generator output; rerun with --out", file=sys.stderr)
            return 1
        print(f"OK: {args.check} is up to date", file=sys.stderr)
    return 0

if __name__ == "__main__":
    sys.exit(main())
