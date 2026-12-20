use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cranelift::codegen::Context;
use cranelift::codegen::ir::{AbiParam, Block, BlockArg, Function, Signature, StackSlot, Type};
use cranelift::frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift::prelude::{MemFlags, Value, types};
use cranelift_control::ControlPlane;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};

use naga::ir::{ArraySize, Expression, ScalarKind, TypeInner, VectorSize};
use naga::{Arena, Handle, Module as NagaModule};

use crate::interp::{CaptureKey, Val, half_to_f32};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lane {
    F32,
    F64,
    S8,
    S16,
    S32,
    S64,
    U8,
    U16,
    U32,
    U64,
    Bool,
}

impl Lane {
    pub fn batch_type(self) -> Option<Type> {
        Some(match self {
            Lane::F32 => types::F32.by(4)?,
            Lane::S32 | Lane::U32 | Lane::Bool => types::I32.by(4)?,
            _ => return None,
        })
    }
    pub fn crtype(self) -> Type {
        match self {
            Lane::F32 => types::F32,
            Lane::F64 => types::F64,
            Lane::S8 | Lane::U8 => types::I8,
            Lane::S16 | Lane::U16 => types::I16,
            Lane::S32 | Lane::U32 | Lane::Bool => types::I32,
            Lane::S64 | Lane::U64 => types::I64,
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, Lane::F32 | Lane::F64)
    }
    pub fn is_signed_int(self) -> bool {
        matches!(self, Lane::S8 | Lane::S16 | Lane::S32 | Lane::S64)
    }
    pub fn is_unsigned_int(self) -> bool {
        matches!(self, Lane::U8 | Lane::U16 | Lane::U32 | Lane::U64)
    }
    pub fn width_bits(self) -> u32 {
        match self {
            Lane::F32 => 32,
            Lane::F64 => 64,
            Lane::S8 | Lane::U8 => 8,
            Lane::S16 | Lane::U16 => 16,
            Lane::S32 | Lane::U32 | Lane::Bool => 32,
            Lane::S64 | Lane::U64 => 64,
        }
    }
    pub(crate) fn from_scalar(s: &naga::ir::Scalar) -> Option<Lane> {
        Some(match s.kind {
            ScalarKind::Float => match s.width {
                4 => Lane::F32,
                8 => Lane::F64,
                _ => return None,
            },
            ScalarKind::Sint => match s.width {
                1 => Lane::S8,
                2 => Lane::S16,
                4 => Lane::S32,
                8 => Lane::S64,
                _ => return None,
            },
            ScalarKind::Uint => match s.width {
                1 => Lane::U8,
                2 => Lane::U16,
                4 => Lane::U32,
                8 => Lane::U64,
                _ => return None,
            },
            ScalarKind::Bool => Lane::Bool,
            ScalarKind::AbstractInt => Lane::S32,
            ScalarKind::AbstractFloat => Lane::F32,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum JType {
    Scalar(Lane),
    Vector(u8, Lane),
    Matrix { cols: u8, rows: u8, lane: Lane },
    Struct(Vec<JType>),
    Array(Box<JType>, u32),
    Pointer(Box<JType>),
}

impl JType {
    pub fn lane_kinds(&self) -> Vec<Lane> {
        match self {
            JType::Scalar(l) => vec![*l],
            JType::Vector(n, l) => vec![*l; *n as usize],
            JType::Matrix { cols, rows, lane } => vec![*lane; (*cols as usize) * (*rows as usize)],
            JType::Struct(members) => members.iter().flat_map(|m| m.lane_kinds()).collect(),
            JType::Array(elem, n) => elem.lane_kinds().repeat(*n as usize),
            JType::Pointer(_) => vec![Lane::S64],
        }
    }
    pub fn lane_count(&self) -> usize {
        match self {
            JType::Scalar(_) => 1,
            JType::Vector(n, _) => *n as usize,
            JType::Matrix { cols, rows, .. } => (*cols as usize) * (*rows as usize),
            JType::Struct(members) => members.iter().map(|m| m.lane_count()).sum(),
            JType::Array(elem, n) => elem.lane_count() * (*n as usize),
            JType::Pointer(_) => 1,
        }
    }
    pub fn packed_size(&self) -> usize {
        self.lane_count() * 8
    }
    fn contains_pointer(&self) -> bool {
        match self {
            JType::Pointer(_) => true,
            JType::Struct(m) => m.iter().any(|x| x.contains_pointer()),
            JType::Array(e, _) => e.contains_pointer(),
            _ => false,
        }
    }
    fn scalar_lane(&self) -> Option<Lane> {
        match self {
            JType::Scalar(l) => Some(*l),
            JType::Vector(_, l) => Some(*l),
            JType::Matrix { lane, .. } => Some(*lane),
            _ => None,
        }
    }
    fn with_lane(self, lane: Lane) -> JType {
        match self {
            JType::Scalar(_) => JType::Scalar(lane),
            JType::Vector(n, _) => JType::Vector(n, lane),
            JType::Matrix { cols, rows, .. } => JType::Matrix { cols, rows, lane },
            other => other,
        }
    }
}

pub(crate) fn jtype_of(module: &NagaModule, ty: Handle<naga::ir::Type>) -> Option<JType> {
    match &module.types[ty].inner {
        TypeInner::Scalar(s) => Some(JType::Scalar(Lane::from_scalar(s)?)),
        TypeInner::Vector { size, scalar } => {
            let n = match size {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            Some(JType::Vector(n, Lane::from_scalar(scalar)?))
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let cn = match columns {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            let rn = match rows {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            Some(JType::Matrix {
                cols: cn,
                rows: rn,
                lane: Lane::from_scalar(scalar)?,
            })
        }
        TypeInner::Struct { members, .. } => {
            let mut out = Vec::with_capacity(members.len());
            for m in members {
                out.push(jtype_of(module, m.ty)?);
            }
            Some(JType::Struct(out))
        }
        TypeInner::Array { base, size, .. } => match size {
            ArraySize::Constant(n) => {
                Some(JType::Array(Box::new(jtype_of(module, *base)?), n.get()))
            }
            ArraySize::Dynamic | ArraySize::Pending(_) => None,
        },
        TypeInner::Pointer { base, .. } => {
            Some(JType::Pointer(Box::new(pointee_jtype(module, *base)?)))
        }
        TypeInner::ValuePointer { size, scalar, .. } => {
            let lane = Lane::from_scalar(scalar)?;
            let inner = match size {
                None => JType::Scalar(lane),
                Some(s) => {
                    let n = match s {
                        VectorSize::Bi => 2,
                        VectorSize::Tri => 3,
                        VectorSize::Quad => 4,
                    };
                    JType::Vector(n, lane)
                }
            };
            Some(JType::Pointer(Box::new(inner)))
        }
        TypeInner::Atomic(s) => Some(JType::Scalar(Lane::from_scalar(s)?)),
        _ => None,
    }
}

fn pointee_jtype(module: &NagaModule, ty: Handle<naga::ir::Type>) -> Option<JType> {
    match &module.types[ty].inner {
        TypeInner::ValuePointer { size, scalar, .. } => {
            let lane = Lane::from_scalar(scalar)?;
            Some(match size {
                None => JType::Scalar(lane),
                Some(s) => {
                    let n = match s {
                        VectorSize::Bi => 2,
                        VectorSize::Tri => 3,
                        VectorSize::Quad => 4,
                    };
                    JType::Vector(n, lane)
                }
            })
        }
        _ => jtype_of(module, ty),
    }
}

pub(crate) fn val_to_slots_into(v: &Val, ty: &JType, dst: &mut [u64]) -> usize {
    if let JType::Scalar(lane) = ty {
        if !dst.is_empty() {
            dst[0] = scalar_slot(v, *lane);
        }
        return 1;
    }
    if let JType::Vector(n, lane) = ty {
        if let Val::Vec(elems) = v {
            for i in 0..*n as usize {
                if i < dst.len() {
                    dst[i] = elems.get(i).map(|e| scalar_slot(e, *lane)).unwrap_or(0);
                }
            }
            return *n as usize;
        }
    }
    match ty {
        JType::Pointer(_) => {
            if !dst.is_empty() {
                dst[0] = 0;
            }
            1
        }
        JType::Scalar(lane) => {
            if !dst.is_empty() {
                dst[0] = scalar_slot(v, *lane);
            }
            1
        }
        JType::Vector(n, lane) => {
            let elems = v.flat_scalars();
            for i in 0..*n as usize {
                if i < dst.len() {
                    dst[i] = elems.get(i).map(|e| scalar_slot(e, *lane)).unwrap_or(0);
                }
            }
            *n as usize
        }
        JType::Matrix { cols, rows, lane } => {
            let elems = v.flat_scalars();
            let total = (*cols as usize) * (*rows as usize);
            for i in 0..total {
                if i < dst.len() {
                    dst[i] = elems.get(i).map(|e| scalar_slot(e, *lane)).unwrap_or(0);
                }
            }
            total
        }
        JType::Struct(members) => {
            let fields = match v {
                Val::Struct(f) => f,
                _ => {
                    let count = ty.lane_count();
                    for s in dst.iter_mut().take(count) {
                        *s = 0;
                    }
                    return count;
                }
            };
            let mut pos = 0usize;
            for (i, m) in members.iter().enumerate() {
                let zero = Val::U32(0);
                let f = fields.get(i).unwrap_or(&zero);
                pos += val_to_slots_into(f, m, &mut dst[pos..]);
            }
            pos
        }
        JType::Array(elem, n) => {
            let elems = match v {
                Val::Arr(f) => f,
                _ => {
                    let count = ty.lane_count();
                    for s in dst.iter_mut().take(count) {
                        *s = 0;
                    }
                    return count;
                }
            };
            let mut pos = 0usize;
            for i in 0..*n as usize {
                let zero = Val::U32(0);
                let f = elems.get(i).unwrap_or(&zero);
                pos += val_to_slots_into(f, elem, &mut dst[pos..]);
            }
            pos
        }
    }
}

fn val_to_slots(v: &Val, ty: &JType, out: &mut Vec<u64>) {
    match ty {
        JType::Pointer(_) => out.push(0),
        JType::Scalar(lane) => out.push(scalar_slot(v, *lane)),
        JType::Vector(n, lane) => {
            let elems = v.flat_scalars();
            for i in 0..*n as usize {
                out.push(elems.get(i).map(|e| scalar_slot(e, *lane)).unwrap_or(0));
            }
        }
        JType::Matrix { cols, rows, lane } => {
            let elems = v.flat_scalars();
            for i in 0..(*cols as usize) * (*rows as usize) {
                out.push(elems.get(i).map(|e| scalar_slot(e, *lane)).unwrap_or(0));
            }
        }
        JType::Struct(members) => {
            let fields = match v {
                Val::Struct(f) => f.clone(),
                _ => vec![Val::U32(0); members.len()],
            };
            for (i, m) in members.iter().enumerate() {
                let f = fields.get(i).unwrap_or(&Val::U32(0));
                val_to_slots(f, m, out);
            }
        }
        JType::Array(elem, n) => {
            let elems = match v {
                Val::Arr(f) => f.clone(),
                _ => vec![Val::U32(0); *n as usize],
            };
            for i in 0..*n as usize {
                let f = elems.get(i).unwrap_or(&Val::U32(0));
                val_to_slots(f, elem, out);
            }
        }
    }
}

fn scalar_slot(v: &Val, lane: Lane) -> u64 {
    match lane {
        Lane::F32 => v.as_f32().to_bits() as u64,
        Lane::F64 => v.as_f64().to_bits(),
        Lane::Bool => {
            if v.as_bool() {
                1
            } else {
                0
            }
        }
        Lane::S8 => (v.as_i64() as i8) as u64,
        Lane::S16 => (v.as_i64() as i16) as u64,
        Lane::S32 => (v.as_i64() as i32) as u64,
        Lane::S64 => v.as_i64() as u64,
        Lane::U8 => (v.as_u64() as u8) as u64,
        Lane::U16 => (v.as_u64() as u16) as u64,
        Lane::U32 => (v.as_u64() as u32) as u64,
        Lane::U64 => v.as_u64(),
    }
}

pub(crate) fn slots_to_val(slots: &[u64], ty: &JType) -> Val {
    fn scalar(slot: u64, lane: Lane) -> Val {
        match lane {
            Lane::F32 => Val::F32(f32::from_bits(slot as u32)),
            Lane::F64 => Val::F64(f64::from_bits(slot)),
            Lane::Bool => Val::Bool(slot != 0),
            Lane::S8 => Val::I32(slot as i8 as i32),
            Lane::S16 => Val::I32(slot as i16 as i32),
            Lane::S32 => Val::I32(slot as i32),
            Lane::S64 => Val::I64(slot as i64),
            Lane::U8 => Val::U32(slot as u8 as u32),
            Lane::U16 => Val::U32(slot as u16 as u32),
            Lane::U32 => Val::U32(slot as u32),
            Lane::U64 => Val::U64(slot),
        }
    }
    fn go(slots: &[u64], ty: &JType, pos: &mut usize) -> Val {
        match ty {
            JType::Pointer(_) => {
                let v = slots.get(*pos).copied().unwrap_or(0);
                *pos += 1;
                Val::U64(v)
            }
            JType::Scalar(lane) => {
                let slot = slots.get(*pos).copied().unwrap_or(0);
                *pos += 1;
                scalar(slot, *lane)
            }
            JType::Vector(n, lane) => {
                let mut elems = Vec::with_capacity(*n as usize);
                for _ in 0..*n {
                    let slot = slots.get(*pos).copied().unwrap_or(0);
                    *pos += 1;
                    elems.push(scalar(slot, *lane));
                }
                Val::Vec(elems)
            }
            JType::Matrix { cols, rows, lane } => {
                let mut elems = Vec::with_capacity((*cols as usize) * (*rows as usize));
                for _ in 0..(*cols as usize) * (*rows as usize) {
                    let slot = slots.get(*pos).copied().unwrap_or(0);
                    *pos += 1;
                    elems.push(scalar(slot, *lane));
                }
                Val::Mat {
                    cols: *cols,
                    rows: *rows,
                    elems,
                }
            }
            JType::Struct(members) => {
                let mut fields = Vec::with_capacity(members.len());
                for m in members {
                    fields.push(go(slots, m, pos));
                }
                Val::Struct(fields)
            }
            JType::Array(elem, n) => {
                let mut elems = Vec::with_capacity(*n as usize);
                for _ in 0..*n {
                    elems.push(go(slots, elem, pos));
                }
                Val::Arr(elems)
            }
        }
    }
    go(slots, ty, &mut 0)
}

#[derive(Clone)]
pub struct CaptureSpec {
    pub key: CaptureKey,
    pub ty: JType,
}

#[derive(Clone)]
pub struct DerivSpec {
    pub operand_expr: usize,
    pub ty: JType,
}

impl std::fmt::Debug for CompiledEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompiledEntry(ptr={:#x})", self.func_ptr)
    }
}

#[derive(Clone, Debug)]
pub enum OutputSlot {
    Color {
        location: u32,
        second: bool,
        offset: usize,
        lanes: Vec<Lane>,
    },
    FragDepth {
        offset: usize,
        lane: Lane,
    },
}

pub struct JitOutcome {
    pub killed: bool,
    pub colors: Vec<(u32, [f32; 4])>,
    pub second: Vec<(u32, [f32; 4])>,
    pub frag_depth: Option<f32>,
    pub captures: Vec<(CaptureKey, Val)>,
}

fn slot_as_f32(slot: u64, lane: Lane) -> f32 {
    match lane {
        Lane::F32 => f32::from_bits(slot as u32),
        Lane::F64 => f64::from_bits(slot) as f32,
        Lane::S8 => slot as i8 as f32,
        Lane::S16 => slot as i16 as f32,
        Lane::S32 => slot as i32 as f32,
        Lane::S64 => slot as i64 as f32,
        Lane::U8 => slot as u8 as f32,
        Lane::U16 => slot as u16 as f32,
        Lane::U32 => slot as u32 as f32,
        Lane::U64 => slot as u64 as f32,
        Lane::Bool => (slot != 0) as u32 as f32,
    }
}

#[derive(Clone, Debug)]
pub struct HandleRegion {
    pub group: u32,
    pub binding: u32,
    pub byte_offset: usize,
    pub slot_offset: usize,
}

#[derive(Clone, Debug)]
pub struct StorageRegion {
    pub group: u32,
    pub binding: u32,
    pub byte_offset: usize,
    pub slot_offset: usize,
    pub pointee: JType,
}

#[derive(Clone, Debug)]
pub struct UniformRegion {
    pub group: u32,
    pub binding: u32,
    pub byte_len: usize,
    pub byte_offset: usize,
    pub slot_offset: usize,
    pub pointee: JType,
    pub pointee_handle: Handle<naga::ir::Type>,
    /// Address space the region's data lives in, which selects the layout rules.
    pub space: crate::interp::Space,
    /// Storage region the shader writes: copied back after each invocation.
    pub writable: bool,
}

pub struct CompiledEntry {
    func_ptr: usize,
    arg_tys: Vec<JType>,
    result_ty: Option<JType>,
    captures: Vec<CaptureSpec>,
    deriv_sites: Vec<DerivSpec>,
    in_slots: usize,
    out_slots: usize,
    entry_idx: usize,
    outputs: Vec<OutputSlot>,
    uniform_regions: Vec<UniformRegion>,
    handle_regions: Vec<HandleRegion>,
    storage_regions: Vec<StorageRegion>,
    arg_slots: usize,
    deriv_presence_base: usize,
    deriv_site_lanes: Vec<usize>,
    result_lanes: usize,
    capture_lanes: Vec<usize>,
    capture_func_ptr: usize,
    batch_func_ptr: usize,
    batch_in_slots: usize,
    batch_out_slots: usize,
}

type JitFn = unsafe extern "C" fn(*const u64, *mut u64) -> i32;

impl CompiledEntry {
    pub fn invoke(
        &self,
        args: &[Val],
        deriv: Option<(&[(CaptureKey, Val)], &[(CaptureKey, Val)])>,
    ) -> (Option<Val>, bool, Vec<(CaptureKey, Val)>) {
        let mut in_packet = vec![0u64; self.in_slots];
        let mut pos = 0usize;
        for (i, ty) in self.arg_tys.iter().enumerate() {
            let zero = Val::U32(0);
            let v = args.get(i).unwrap_or(&zero);
            let mut tmp = Vec::new();
            val_to_slots(v, ty, &mut tmp);
            in_packet[pos..pos + tmp.len()].copy_from_slice(&tmp);
            pos += ty.lane_count();
        }
        self.invoke_packet(&mut in_packet, deriv)
    }

    pub fn total_in_slots(&self) -> usize {
        self.in_slots
    }

    pub fn arg_slots_total(&self) -> usize {
        self.arg_slots
    }

    pub fn result_ty(&self) -> Option<&JType> {
        self.result_ty.as_ref()
    }

    pub fn arg_tys(&self) -> &[JType] {
        &self.arg_tys
    }

    pub fn out_slots(&self) -> usize {
        self.out_slots
    }

    pub fn invoke_packet(
        &self,
        in_packet: &mut [u64],
        deriv: Option<(&[(CaptureKey, Val)], &[(CaptureKey, Val)])>,
    ) -> (Option<Val>, bool, Vec<(CaptureKey, Val)>) {
        let mut out_packet = vec![0u64; self.out_slots];
        self.invoke_packet_buf(in_packet, &mut out_packet, deriv)
    }

    pub fn invoke_packet_buf(
        &self,
        in_packet: &mut [u64],
        out_packet: &mut [u64],
        deriv: Option<(&[(CaptureKey, Val)], &[(CaptureKey, Val)])>,
    ) -> (Option<Val>, bool, Vec<(CaptureKey, Val)>) {
        let mut pos = self.arg_slots;
        let presence_base = self.deriv_presence_base;
        for (site_idx, site) in self.deriv_sites.iter().enumerate() {
            let n = self.deriv_site_lanes[site_idx];
            let key_x = (0u8, self.entry_idx, site.operand_expr);
            let key_y = (0u8, self.entry_idx, site.operand_expr);
            let mut present = false;
            if let Some((xm, ym)) = &deriv {
                if let Some(v) = xm.iter().find(|(k, _)| *k == key_x).map(|(_, v)| v) {
                    val_to_slots_into(v, &site.ty, &mut in_packet[pos..pos + n]);
                    present = true;
                }
                pos += n;
                if let Some(v) = ym.iter().find(|(k, _)| *k == key_y).map(|(_, v)| v) {
                    val_to_slots_into(v, &site.ty, &mut in_packet[pos..pos + n]);
                    present = true;
                }
                pos += n;
            } else {
                pos += 2 * n;
            }
            in_packet[presence_base + site_idx] = if present { 1u64 } else { 0 };
        }
        pos = presence_base + self.deriv_sites.len();
        let use_neighbour = deriv.is_some() as u64;
        in_packet[pos] = use_neighbour;
        let killed = self.run_jit(in_packet, out_packet);
        let result = self
            .result_ty
            .as_ref()
            .map(|ty| slots_to_val(&out_packet, ty));
        let mut captures: Vec<(CaptureKey, Val)> = Vec::with_capacity(self.captures.len());
        let mut cpos = self.result_lanes;
        for (i, spec) in self.captures.iter().enumerate() {
            let v = slots_to_val(&out_packet[cpos..], &spec.ty);
            captures.push((spec.key, v));
            cpos += self.capture_lanes[i];
        }
        (result, killed, captures)
    }

    pub fn run_jit(&self, in_packet: &[u64], out_packet: &mut [u64]) -> bool {
        if self.func_ptr == 0 {
            return false;
        }
        let f: JitFn = unsafe { std::mem::transmute(self.func_ptr) };
        (unsafe { f(in_packet.as_ptr(), out_packet.as_mut_ptr()) }) != 0
    }

    pub fn run_jit_capture(&self, in_packet: &[u64], out_packet: &mut [u64]) -> bool {
        let ptr = if self.capture_func_ptr != 0 {
            self.capture_func_ptr
        } else {
            self.func_ptr
        };
        let f: JitFn = unsafe { std::mem::transmute(ptr) };
        (unsafe { f(in_packet.as_ptr(), out_packet.as_mut_ptr()) }) != 0
    }

    pub fn lane_slots(&self) -> usize {
        let uniform_first = self.uniform_regions.iter().map(|r| r.slot_offset).min();
        let handle_first = self.handle_regions.iter().map(|r| r.slot_offset).min();
        let storage_first = self.storage_regions.iter().map(|r| r.slot_offset).min();
        [uniform_first, handle_first, storage_first]
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(self.in_slots)
    }

    pub fn uniform_slot_range(&self) -> (usize, usize) {
        let Some(first) = self.uniform_regions.iter().map(|r| r.slot_offset).min() else {
            return (self.in_slots, 0);
        };
        let end = self
            .uniform_regions
            .iter()
            .map(|r| r.slot_offset + (r.byte_len + 7) / 8)
            .max()
            .unwrap_or(first);
        (first, end - first)
    }

    pub fn deriv_site_count(&self) -> usize {
        self.deriv_sites.len()
    }

    pub fn batch_in_slots(&self) -> usize {
        self.batch_in_slots
    }

    pub fn batch_out_slots(&self) -> usize {
        self.batch_out_slots
    }

    pub fn run_batch4(&self, in_packet: &[u64], out_packet: &mut [u64]) -> bool {
        if self.batch_func_ptr == 0 {
            return false;
        }
        let f: JitFn = unsafe { std::mem::transmute(self.batch_func_ptr) };
        (unsafe { f(in_packet.as_ptr(), out_packet.as_mut_ptr()) }) != 0
    }

    pub fn has_batch_capture(&self) -> bool {
        self.capture_func_ptr != 0
    }

    pub fn run_batch4_capture(&self, in_packet: &[u64], out_packet: &mut [u64]) -> bool {
        let ptr = if self.capture_func_ptr != 0 {
            self.capture_func_ptr
        } else {
            self.batch_func_ptr
        };
        if ptr == 0 {
            return false;
        }
        let f: JitFn = unsafe { std::mem::transmute(ptr) };
        (unsafe { f(in_packet.as_ptr(), out_packet.as_mut_ptr()) }) != 0
    }

    pub fn outcome_from_packet_batch(&self, out_packet: &[u64]) -> [JitOutcome; 4] {
        fn batch_word(out: &[u64], scalar_slot: usize, px: usize) -> u64 {
            let w = out.get(scalar_slot * 4 + px / 2).copied().unwrap_or(0);
            (w >> ((px % 2) * 32)) & 0xffff_ffff
        }
        let mut outcomes: Vec<JitOutcome> = (0..4)
            .map(|_| JitOutcome {
                killed: false,
                colors: Vec::new(),
                second: Vec::new(),
                frag_depth: None,
                captures: Vec::new(),
            })
            .collect();
        for slot in &self.outputs {
            match slot {
                OutputSlot::Color {
                    location,
                    second: is_second,
                    offset,
                    lanes,
                } => {
                    for px in 0..4 {
                        let mut c = [0.0f32, 0.0, 0.0, 1.0];
                        for (i, lane) in lanes.iter().enumerate() {
                            if i < 4 {
                                c[i] = slot_as_f32(batch_word(out_packet, offset + i, px), *lane);
                            }
                        }
                        if *is_second {
                            outcomes[px].second.push((*location, c));
                        } else {
                            outcomes[px].colors.push((*location, c));
                        }
                    }
                }
                OutputSlot::FragDepth { offset, lane } => {
                    for px in 0..4 {
                        outcomes[px].frag_depth =
                            Some(slot_as_f32(batch_word(out_packet, *offset, px), *lane));
                    }
                }
            }
        }
        let mut cpos = self.result_lanes;
        for (si, spec) in self.captures.iter().enumerate() {
            for px in 0..4 {
                let words: Vec<u64> = (0..spec.ty.lane_count())
                    .map(|i| batch_word(out_packet, cpos + i, px))
                    .collect();
                let val = slots_to_val(&words, &spec.ty);
                outcomes[px].captures.push((spec.key, val));
            }
            cpos += self.capture_lanes[si];
        }
        for px in 0..4 {
            outcomes[px].killed = batch_word(out_packet, self.out_slots, px) != 0;
        }
        match outcomes.try_into() {
            Ok(arr) => arr,
            Err(_) => unreachable!(),
        }
    }

    pub fn snapshot_uniforms(
        &self,
        module: &NagaModule,
        bindings: &crate::interp::Bindings,
    ) -> (usize, Vec<u64>) {
        if self.uniform_regions.is_empty() {
            return (0, Vec::new());
        }
        let base = self
            .uniform_regions
            .iter()
            .map(|r| r.slot_offset)
            .min()
            .unwrap_or(0);
        let end = self
            .uniform_regions
            .iter()
            .map(|r| r.slot_offset + (r.byte_len + 7) / 8)
            .max()
            .unwrap_or(base);
        let mut words = vec![0u64; end - base];
        for region in &self.uniform_regions {
            let Some(crate::types::BoundResource::Buffer { buffer, offset, .. }) =
                bindings.get(region.group, region.binding)
            else {
                continue;
            };
            let backing = crate::interp::Backing::Buffer(buffer.clone(), *offset);
            let val = crate::interp::decode_value(
                module,
                crate::interp::Declar::Handle(region.pointee_handle),
                &backing,
                0,
                region.space,
            );
            let rel = region.slot_offset - base;
            let n = region.pointee.lane_count();
            val_to_slots_into(&val, &region.pointee, &mut words[rel..rel + n]);
        }
        (base, words)
    }

    pub fn write_uniform_snapshot(&self, packet: &mut [u64], base: usize, words: &[u64]) {
        for (i, w) in words.iter().enumerate() {
            let slot = base + i;
            if slot < packet.len() {
                packet[slot] = *w;
            }
        }
    }

    pub fn snapshot_handles(&self, bindings: &crate::interp::Bindings) -> Vec<usize> {
        self.handle_regions
            .iter()
            .map(|r| match bindings.get(r.group, r.binding) {
                Some(crate::types::BoundResource::TextureView(v)) => Arc::as_ptr(v) as usize,
                Some(crate::types::BoundResource::Sampler(s)) => Arc::as_ptr(s) as usize,
                _ => 0,
            })
            .collect()
    }

    pub fn write_handles(&self, packet: &mut [u64], ptrs: &[usize]) {
        for (i, region) in self.handle_regions.iter().enumerate() {
            if region.slot_offset < packet.len() {
                packet[region.slot_offset] = ptrs.get(i).copied().unwrap_or(0) as u64;
            }
        }
    }

    /// Host pointers for atomic storage globals, taken from the bound buffers.
    pub fn snapshot_storage_pointers(&self, bindings: &crate::interp::Bindings) -> Vec<usize> {
        self.storage_regions
            .iter()
            .map(|r| match bindings.get(r.group, r.binding) {
                Some(crate::types::BoundResource::Buffer { buffer, offset, .. }) => {
                    let data = buffer.data.lock().unwrap();
                    data.as_ptr() as usize + *offset as usize
                }
                _ => 0,
            })
            .collect()
    }

    pub fn write_storage_pointers(&self, packet: &mut [u64], ptrs: &[usize]) {
        for (i, region) in self.storage_regions.iter().enumerate() {
            if region.slot_offset < packet.len() {
                packet[region.slot_offset] = ptrs.get(i).copied().unwrap_or(0) as u64;
            }
        }
    }

    /// Copy every writable storage region of `packet` back into its bound buffer.
    pub fn write_back_storage(
        &self,
        module: &NagaModule,
        bindings: &crate::interp::Bindings,
        packet: &[u64],
    ) {
        for region in self.uniform_regions.iter().filter(|r| r.writable) {
            let Some(crate::types::BoundResource::Buffer { buffer, offset, .. }) =
                bindings.get(region.group, region.binding)
            else {
                continue;
            };
            let count = region.pointee.lane_count();
            let words: Vec<u64> = (0..count)
                .map(|i| packet.get(region.slot_offset + i).copied().unwrap_or(0))
                .collect();
            let val = slots_to_val(&words, &region.pointee);
            let backing = crate::interp::Backing::Buffer(buffer.clone(), *offset);
            crate::interp::encode_value(
                module,
                crate::interp::Declar::Handle(region.pointee_handle),
                &val,
                &backing,
                0,
                region.space,
            );
        }
    }

    pub fn fills_deriv_packets(
        &self,
        in_packet: &mut [u64],
        deriv: Option<(&[(CaptureKey, Val)], &[(CaptureKey, Val)])>,
    ) {
        let mut pos = self.arg_slots;
        let presence_base = self.deriv_presence_base;
        for (site_idx, site) in self.deriv_sites.iter().enumerate() {
            let n = self.deriv_site_lanes[site_idx];
            let key_x = (0u8, self.entry_idx, site.operand_expr);
            let key_y = (0u8, self.entry_idx, site.operand_expr);
            let mut present = false;
            if let Some((xm, ym)) = &deriv {
                if let Some(v) = xm.iter().find(|(k, _)| *k == key_x).map(|(_, v)| v) {
                    val_to_slots_into(v, &site.ty, &mut in_packet[pos..pos + n]);
                    present = true;
                }
                pos += n;
                if let Some(v) = ym.iter().find(|(k, _)| *k == key_y).map(|(_, v)| v) {
                    val_to_slots_into(v, &site.ty, &mut in_packet[pos..pos + n]);
                    present = true;
                }
                pos += n;
            } else {
                pos += 2 * n;
            }
            in_packet[presence_base + site_idx] = if present { 1u64 } else { 0 };
        }
        in_packet[presence_base + self.deriv_sites.len()] = deriv.is_some() as u64;
    }

    pub fn outcome_from_packet(&self, out_packet: &[u64]) -> JitOutcome {
        let mut colors: Vec<(u32, [f32; 4])> = Vec::new();
        let mut second: Vec<(u32, [f32; 4])> = Vec::new();
        let mut frag_depth: Option<f32> = None;
        for slot in &self.outputs {
            match slot {
                OutputSlot::Color {
                    location,
                    second: is_second,
                    offset,
                    lanes,
                } => {
                    let mut c = [0.0f32, 0.0, 0.0, 1.0];
                    for (i, lane) in lanes.iter().enumerate() {
                        if i < 4 {
                            c[i] = slot_as_f32(
                                out_packet.get(offset + i).copied().unwrap_or(0),
                                *lane,
                            );
                        }
                    }
                    if *is_second {
                        second.push((*location, c));
                    } else {
                        colors.push((*location, c));
                    }
                }
                OutputSlot::FragDepth { offset, lane } => {
                    frag_depth = Some(slot_as_f32(
                        out_packet.get(*offset).copied().unwrap_or(0),
                        *lane,
                    ));
                }
            }
        }
        let mut captures: Vec<(CaptureKey, Val)> = Vec::with_capacity(self.captures.len());
        let mut cpos = self.result_lanes;
        for (i, spec) in self.captures.iter().enumerate() {
            let v = slots_to_val(&out_packet[cpos..], &spec.ty);
            captures.push((spec.key, v));
            cpos += self.capture_lanes[i];
        }
        JitOutcome {
            killed: false,
            colors,
            second,
            frag_depth,
            captures,
        }
    }

    pub fn outputs(&self) -> &[OutputSlot] {
        &self.outputs
    }
}

fn collect_outputs(
    module: &NagaModule,
    ty: Handle<naga::ir::Type>,
    jt: &JType,
    binding: Option<&naga::ir::Binding>,
    offset: usize,
    out: &mut Vec<OutputSlot>,
) {
    if let Some(b) = binding {
        match b {
            naga::ir::Binding::Location {
                location,
                blend_src,
                ..
            } => {
                out.push(OutputSlot::Color {
                    location: *location,
                    second: *blend_src == Some(1),
                    offset,
                    lanes: jt.lane_kinds(),
                });
            }
            naga::ir::Binding::BuiltIn(naga::ir::BuiltIn::FragDepth) => {
                if let Some(lane) = jt.lane_kinds().first().copied() {
                    out.push(OutputSlot::FragDepth { offset, lane });
                }
            }
            _ => {}
        }
        return;
    }
    if let naga::ir::TypeInner::Struct { members, .. } = &module.types[ty].inner {
        if let JType::Struct(jmembers) = jt {
            if jmembers.len() == members.len() {
                let mut off = offset;
                for (m, jm) in members.iter().zip(jmembers.iter()) {
                    collect_outputs(module, m.ty, jm, m.binding.as_ref(), off, out);
                    off += jm.lane_count();
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[link(name = "m")]
unsafe extern "C" {
    fn sin(x: f64) -> f64;
    fn cos(x: f64) -> f64;
    fn tan(x: f64) -> f64;
    fn asin(x: f64) -> f64;
    fn acos(x: f64) -> f64;
    fn atan(x: f64) -> f64;
    fn atan2(y: f64, x: f64) -> f64;
    fn sinh(x: f64) -> f64;
    fn cosh(x: f64) -> f64;
    fn tanh(x: f64) -> f64;
    fn asinh(x: f64) -> f64;
    fn acosh(x: f64) -> f64;
    fn atanh(x: f64) -> f64;
    fn exp(x: f64) -> f64;
    fn exp2(x: f64) -> f64;
    fn log(x: f64) -> f64;
    fn log2(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
    fn powf(x: f32, y: f32) -> f32;
    fn floor(x: f64) -> f64;
    fn ceil(x: f64) -> f64;
    fn round(x: f64) -> f64;
    fn trunc(x: f64) -> f64;
    fn fmod(x: f64, y: f64) -> f64;
    fn ldexp(x: f64, e: i32) -> f64;
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" {
    fn sin(x: f64) -> f64;
    fn cos(x: f64) -> f64;
    fn tan(x: f64) -> f64;
    fn asin(x: f64) -> f64;
    fn acos(x: f64) -> f64;
    fn atan(x: f64) -> f64;
    fn atan2(y: f64, x: f64) -> f64;
    fn sinh(x: f64) -> f64;
    fn cosh(x: f64) -> f64;
    fn tanh(x: f64) -> f64;
    fn asinh(x: f64) -> f64;
    fn acosh(x: f64) -> f64;
    fn atanh(x: f64) -> f64;
    fn exp(x: f64) -> f64;
    fn exp2(x: f64) -> f64;
    fn log(x: f64) -> f64;
    fn log2(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
    fn powf(x: f32, y: f32) -> f32;
    fn floor(x: f64) -> f64;
    fn ceil(x: f64) -> f64;
    fn round(x: f64) -> f64;
    fn trunc(x: f64) -> f64;
    fn fmod(x: f64, y: f64) -> f64;
    fn ldexp(x: f64, e: i32) -> f64;
    fn fmodf(x: f32, y: f32) -> f32;
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn fmodf(x: f32, y: f32) -> f32;
}

extern "C" fn recwgpu_half_roundtrip(x: f32) -> f32 {
    crate::interp::half_to_f32(crate::interp::f32_to_half(x))
}

const LIBM_F64_UNARY: &[(&str, unsafe extern "C" fn(f64) -> f64)] = &[
    ("sin", sin),
    ("cos", cos),
    ("tan", tan),
    ("asin", asin),
    ("acos", acos),
    ("atan", atan),
    ("sinh", sinh),
    ("cosh", cosh),
    ("tanh", tanh),
    ("asinh", asinh),
    ("acosh", acosh),
    ("atanh", atanh),
    ("exp", exp),
    ("exp2", exp2),
    ("log", log),
    ("log2", log2),
    ("floor", floor),
    ("ceil", ceil),
    ("round", round),
    ("trunc", trunc),
];

use cranelift::prelude::*;

const PACKET_SIG_PARAMS: [Type; 2] = [types::I64, types::I64];

#[derive(Clone)]
struct JVal {
    ty: JType,
    lanes: Vec<Value>,
}

#[derive(Clone)]
struct FnInfo {
    arg_tys: Vec<JType>,
    result_ty: Option<JType>,
}

struct LoopCtx {
    continuing: Block,
    end: Block,
}

struct CaptureSlot {
    spec_idx: usize,
    slot: StackSlot,
    ty: JType,
}

struct DerivLoaded {
    x: Vec<Value>,
    y: Vec<Value>,
    present: Value,
}

struct Compiler<'m> {
    module: &'m NagaModule,
    entry_idx: usize,
    func_ids: HashMap<usize, cranelift_module::FuncId>,
    fn_infos: HashMap<usize, FnInfo>,
    libcalls: HashMap<&'static str, cranelift_module::FuncId>,
    captures: Vec<CaptureSpec>,
    deriv_sites: Vec<DerivSpec>,
    capture_keys: HashSet<CaptureKey>,
    uniform_regions: Vec<UniformRegion>,
    uniform_by_handle: HashMap<usize, usize>,
    uniform_total_bytes: usize,
    handle_regions: Vec<HandleRegion>,
    handle_by_handle: HashMap<usize, usize>,
    handle_total_slots: usize,
    storage_regions: Vec<StorageRegion>,
    storage_by_handle: HashMap<usize, usize>,
    storage_total_slots: usize,
}

impl<'m> Compiler<'m> {
    fn libcall_ref(
        &mut self,
        jit: &mut JITModule,
        func: &mut Function,
        name: &'static str,
    ) -> cranelift::codegen::ir::FuncRef {
        let id = self.libcalls[name];
        jit.declare_func_in_func(id, func)
    }
}

fn lane_zero(b: &mut FunctionBuilder, lane: Lane) -> Value {
    match lane {
        Lane::F32 => b.ins().f32const(0.0),
        Lane::F64 => b.ins().f64const(0.0),
        _ => b.ins().iconst(lane.crtype(), 0),
    }
}

fn load_lane(b: &mut FunctionBuilder, addr: Value, offset: u32, lane: Lane) -> Value {
    let flags = MemFlags::new();
    match lane {
        Lane::F32 => {
            let v = b.ins().load(types::I32, flags, addr, offset as i32);
            b.ins().bitcast(types::F32, MemFlags::new(), v)
        }
        Lane::F64 => {
            let v = b.ins().load(types::I64, flags, addr, offset as i32);
            b.ins().bitcast(types::F64, MemFlags::new(), v)
        }
        Lane::S64 | Lane::U64 => b.ins().load(types::I64, flags, addr, offset as i32),
        Lane::S32 | Lane::U32 | Lane::Bool => b.ins().load(types::I32, flags, addr, offset as i32),
        Lane::S16 | Lane::U16 => b.ins().load(types::I16, flags, addr, offset as i32),
        Lane::S8 | Lane::U8 => b.ins().load(types::I8, flags, addr, offset as i32),
    }
}

fn store_lane(b: &mut FunctionBuilder, addr: Value, offset: u32, lane: Lane, val: Value) {
    let flags = MemFlags::new();
    let stored = match lane {
        Lane::F32 => b.ins().bitcast(types::I32, MemFlags::new(), val),
        Lane::F64 => b.ins().bitcast(types::I64, MemFlags::new(), val),
        _ => val,
    };
    let _ = b.ins().store(flags, stored, addr, offset as i32);
}

fn to_f64(b: &mut FunctionBuilder, v: Value, from: Lane) -> Value {
    match from {
        Lane::F64 => v,
        Lane::F32 => b.ins().fpromote(types::F64, v),
        Lane::S8 | Lane::S16 | Lane::S32 | Lane::S64 => b.ins().fcvt_from_sint(types::F64, v),
        Lane::U8 | Lane::U16 | Lane::U32 | Lane::U64 => b.ins().fcvt_from_uint(types::F64, v),
        Lane::Bool => b.ins().fcvt_from_sint(types::F64, v),
    }
}

fn from_f64(b: &mut FunctionBuilder, v: Value, to: Lane) -> Value {
    match to {
        Lane::F64 => v,
        Lane::F32 => b.ins().fdemote(types::F32, v),
        Lane::S8 | Lane::S16 | Lane::S32 | Lane::S64 => b.ins().fcvt_to_sint_sat(to.crtype(), v),
        Lane::U8 | Lane::U16 | Lane::U32 | Lane::U64 => b.ins().fcvt_to_uint_sat(to.crtype(), v),
        Lane::Bool => {
            let zero = b.ins().f64const(0.0);
            let c = b.ins().fcmp(FloatCC::NotEqual, v, zero);
            b.ins().uextend(types::I32, c)
        }
    }
}

fn convert_lane_b(b: &mut FunctionBuilder, v: Value, from: Lane, to: Lane) -> Option<Value> {
    if from == to {
        return Some(v);
    }
    let f32x4 = types::F32.by(4).unwrap();
    let i32x4 = types::I32.by(4).unwrap();
    Some(match (from, to) {
        (Lane::F32, Lane::S32) => b.ins().fcvt_to_sint_sat(i32x4, v),
        (Lane::F32, Lane::U32) => b.ins().fcvt_to_uint_sat(i32x4, v),
        (Lane::S32, Lane::F32) => b.ins().fcvt_from_sint(f32x4, v),
        (Lane::U32, Lane::F32) => b.ins().fcvt_from_uint(f32x4, v),
        (Lane::S32, Lane::U32) | (Lane::U32, Lane::S32) => v,
        _ => return None,
    })
}

fn literal_usize(lit: &naga::ir::Literal) -> Option<usize> {
    use naga::ir::Literal;
    Some(match lit {
        Literal::F32(f) => *f as usize,
        Literal::AbstractFloat(f) => *f as usize,
        Literal::I32(i) => *i as usize,
        Literal::U32(u) => *u as usize,
        Literal::I64(i) => *i as usize,
        Literal::U64(u) => *u as usize,
        Literal::AbstractInt(i) => *i as usize,
        _ => return None,
    })
}

fn convert_lane(b: &mut FunctionBuilder, v: Value, from: Lane, to: Lane) -> Value {
    if from == to {
        return v;
    }
    if from.is_float() && to.is_float() {
        return if to == Lane::F64 {
            b.ins().fpromote(types::F64, v)
        } else {
            b.ins().fdemote(types::F32, v)
        };
    }
    if from.is_float() {
        let f = to_f64(b, v, from);
        return from_f64(b, f, to);
    }
    if to.is_float() {
        return match to {
            Lane::F32 => match from {
                Lane::S8 | Lane::S16 | Lane::S32 | Lane::S64 | Lane::Bool => {
                    b.ins().fcvt_from_sint(types::F32, v)
                }
                _ => b.ins().fcvt_from_uint(types::F32, v),
            },
            _ => to_f64(b, v, from),
        };
    }
    if to == Lane::Bool {
        if from == Lane::Bool {
            return v;
        }
        let zero = b.ins().iconst(from.crtype(), 0);
        let c = b.ins().icmp(IntCC::NotEqual, v, zero);
        return b.ins().uextend(types::I32, c);
    }
    let from_bits = from.width_bits();
    let to_bits = to.width_bits();
    if to_bits == from_bits {
        return v;
    }
    if to_bits > from_bits {
        if from.is_signed_int() || from == Lane::Bool {
            b.ins().sextend(to.crtype(), v)
        } else {
            b.ins().uextend(to.crtype(), v)
        }
    } else {
        b.ins().ireduce(to.crtype(), v)
    }
}

fn bool_i8(b: &mut FunctionBuilder, lane_val: Value) -> Value {
    b.ins().ireduce(types::I8, lane_val)
}

fn make_bool(b: &mut FunctionBuilder, i8val: Value) -> Value {
    b.ins().uextend(types::I32, i8val)
}

fn int_min_guard<const DIV: bool>(
    b: &mut FunctionBuilder,
    lane: Lane,
    x: Value,
    y: Value,
    result: Value,
) -> Value {
    if lane.width_bits() >= 64 {
        return result;
    }
    let minv = b
        .ins()
        .iconst(lane.crtype(), if DIV { i64::MIN } else { 0 });
    let is_min_signed = lane.is_signed_int();
    if !is_min_signed {
        return result;
    }
    let minus_one = b.ins().iconst(lane.crtype(), -1);
    let c1 = b.ins().icmp(IntCC::Equal, x, minv);
    let c2 = b.ins().icmp(IntCC::Equal, y, minus_one);
    let both = b.ins().band(c1, c2);
    let overflow_val = if DIV {
        x
    } else {
        b.ins().iconst(lane.crtype(), 0)
    };
    b.ins().select(both, overflow_val, result)
}

struct FnTranslator<'a, 'm> {
    comp: &'a mut Compiler<'m>,
    jit: &'a mut JITModule,
    builder: FunctionBuilder<'a>,
    module: &'m NagaModule,
    arena: &'m Arena<Expression>,
    is_entry: bool,
    entry_idx: usize,
    arg_tys: Vec<JType>,
    arg_vals: Vec<JVal>,
    local_map: HashMap<usize, (StackSlot, JType)>,
    cache: HashMap<usize, JVal>,
    type_cache: HashMap<usize, JType>,
    call_result_tys: HashMap<usize, JType>,
    call_results: HashMap<usize, JVal>,
    exit_block: Block,
    exit_result_lanes: Vec<Lane>,
    capture_slots: Vec<CaptureSlot>,
    capture_by_expr: HashMap<usize, usize>,
    deriv_loaded: Vec<DerivLoaded>,
    deriv_by_operand: HashMap<usize, usize>,
    use_neighbour: Value,
    loop_stack: Vec<LoopCtx>,
    temp_in: Option<StackSlot>,
    temp_out: Option<StackSlot>,
    atomic_results: HashMap<usize, JVal>,
    in_ptr: Value,
    uniform_base_bytes: i64,
    handle_base_bytes: i64,
    storage_base_bytes: i64,
    early_exit: bool,
    batch: bool,
    pred_conds: Vec<JVal>,
    loop_break_stack: Vec<Vec<Value>>,
    pred_ret_slot: Option<StackSlot>,
    pred_kill_slot: Option<StackSlot>,
    pred_ret_mask_slot: Option<StackSlot>,
}

impl<'a, 'm> FnTranslator<'a, 'm> {
    fn zero_jval(&mut self, ty: &JType) -> JVal {
        let lanes = ty
            .lane_kinds()
            .iter()
            .map(|l| lane_zero(&mut self.builder, *l))
            .collect();
        JVal {
            ty: ty.clone(),
            lanes,
        }
    }

    fn ty_of(&mut self, arena: &Arena<Expression>, h: Handle<Expression>) -> Option<JType> {
        let use_cache = std::ptr::eq(arena, self.arena);
        if use_cache {
            if let Some(t) = self.type_cache.get(&h.index()) {
                return Some(t.clone());
            }
        }
        let t = self.ty_of_inner(arena, h)?;
        if use_cache {
            self.type_cache.insert(h.index(), t.clone());
        }
        Some(t)
    }

    fn ty_of_inner(&mut self, arena: &Arena<Expression>, h: Handle<Expression>) -> Option<JType> {
        use naga::ir::{BinaryOperator, MathFunction, RelationalFunction, UnaryOperator};
        let expr = &arena[h];
        let module = self.module;
        let t = match expr {
            Expression::Literal(lit) => {
                use naga::ir::Literal;
                let lane = match lit {
                    Literal::F32(_) => Lane::F32,
                    Literal::F64(_) => Lane::F64,
                    Literal::I32(_) => Lane::S32,
                    Literal::I16(_) => Lane::S16,
                    Literal::U16(_) => Lane::U16,
                    Literal::U32(_) => Lane::U32,
                    Literal::I64(_) => Lane::S64,
                    Literal::U64(_) => Lane::U64,
                    Literal::Bool(_) => Lane::Bool,
                    Literal::F16(_) => Lane::F32,
                    Literal::AbstractInt(_) => Lane::S32,
                    Literal::AbstractFloat(_) => Lane::F32,
                };
                JType::Scalar(lane)
            }
            Expression::Constant(c) => {
                let init = module.constants[*c].init;
                self.ty_of(&module.global_expressions, init)?
            }
            Expression::ZeroValue(ty) => jtype_of(module, *ty)?,
            Expression::Compose { ty, .. } => jtype_of(module, *ty)?,
            Expression::Access { base, .. } => {
                let bt = self.ty_of(arena, *base)?;
                elem_type(&bt)?
            }
            Expression::AccessIndex { base, index } => {
                let bt = self.ty_of(arena, *base)?;
                match &bt {
                    JType::Struct(members) => members.get(*index as usize)?.clone(),
                    JType::Pointer(inner) => match &**inner {
                        JType::Struct(members) => {
                            JType::Pointer(Box::new(members.get(*index as usize)?.clone()))
                        }
                        _ => elem_type(&bt)?,
                    },
                    _ => elem_type(&bt)?,
                }
            }
            Expression::Splat { size, value } => {
                let vt = self.ty_of(arena, *value)?;
                let lane = vt.scalar_lane()?;
                let n = match size {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                JType::Vector(n, lane)
            }
            Expression::Swizzle { size, vector, .. } => {
                let vt = self.ty_of(arena, *vector)?;
                let lane = vt.scalar_lane()?;
                let n = match size {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                JType::Vector(n, lane)
            }
            Expression::FunctionArgument(i) => self.arg_tys.get(*i as usize)?.clone(),
            Expression::LocalVariable(l) => {
                let (_, pointee) = self.local_map.get(&l.index())?;
                JType::Pointer(Box::new(pointee.clone()))
            }
            Expression::Load { pointer } => {
                let pt = self.ty_of(arena, *pointer)?;
                match pt {
                    JType::Pointer(inner) => *inner,
                    _ => return None,
                }
            }
            Expression::Unary { expr, .. } => self.ty_of(arena, *expr)?,
            Expression::Binary { op, left, right } => {
                let lt = self.ty_of(arena, *left)?;
                let rt = self.ty_of(arena, *right)?;
                if matches!(
                    op,
                    BinaryOperator::Equal
                        | BinaryOperator::NotEqual
                        | BinaryOperator::Less
                        | BinaryOperator::LessEqual
                        | BinaryOperator::Greater
                        | BinaryOperator::GreaterEqual
                ) {
                    bool_shape(&lt, &rt)?
                } else if matches!(op, BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight) {
                    lt
                } else {
                    result_shape(&lt, &rt)
                }
            }
            Expression::Select { accept, .. } => self.ty_of(arena, *accept)?,
            Expression::Derivative { expr, .. } => self.ty_of(arena, *expr)?,
            Expression::Relational { fun, argument } => {
                let at = self.ty_of(arena, *argument)?;
                match fun {
                    RelationalFunction::All | RelationalFunction::Any => JType::Scalar(Lane::Bool),
                    RelationalFunction::IsNan | RelationalFunction::IsInf => bool_shape1(&at)?,
                }
            }
            Expression::Math { fun, arg, arg1, .. } => {
                let at = self.ty_of(arena, *arg)?;
                match fun {
                    MathFunction::Dot => at.scalar_lane().map(JType::Scalar)?,
                    MathFunction::Cross => at,
                    MathFunction::Length | MathFunction::Distance | MathFunction::Determinant => {
                        at.scalar_lane().map(JType::Scalar)?
                    }
                    MathFunction::Normalize
                    | MathFunction::FaceForward
                    | MathFunction::Reflect
                    | MathFunction::Refract => at,
                    MathFunction::Outer => {
                        let bt = self.ty_of(arena, (*arg1)?)?;
                        let al = at.scalar_lane()?;
                        let (mut ac, mut ar) = (1u8, 1u8);
                        if let JType::Vector(n, _) = &at {
                            ar = *n;
                        }
                        if let JType::Vector(n, _) = &bt {
                            ac = *n;
                        }
                        if let JType::Scalar(_) = &at {
                            ar = 1;
                        }
                        if let JType::Scalar(_) = &bt {
                            ac = 1;
                        }
                        JType::Matrix {
                            cols: ac,
                            rows: ar,
                            lane: al,
                        }
                    }
                    MathFunction::Transpose => match &at {
                        JType::Matrix { cols, rows, lane } => JType::Matrix {
                            cols: *rows,
                            rows: *cols,
                            lane: *lane,
                        },
                        _ => at,
                    },
                    MathFunction::Modf => JType::Struct(vec![at.clone(), at]),
                    MathFunction::Frexp => {
                        let second = shape_with_lane(&at, Lane::S32);
                        JType::Struct(vec![at, second])
                    }
                    MathFunction::Pack4x8snorm
                    | MathFunction::Pack4xU8
                    | MathFunction::Pack4xU8Clamp
                    | MathFunction::Pack2x16snorm
                    | MathFunction::Pack2x16unorm
                    | MathFunction::Pack2x16float => JType::Scalar(Lane::U32),
                    MathFunction::Pack4xI8 | MathFunction::Pack4xI8Clamp => {
                        JType::Scalar(Lane::S32)
                    }
                    MathFunction::Unpack4x8snorm
                    | MathFunction::Unpack4x8unorm
                    | MathFunction::Unpack2x16float => JType::Vector(4, Lane::F32),
                    MathFunction::Unpack2x16snorm | MathFunction::Unpack2x16unorm => {
                        JType::Vector(2, Lane::F32)
                    }
                    MathFunction::Unpack4xI8 => JType::Vector(4, Lane::S32),
                    MathFunction::Unpack4xU8 => JType::Vector(4, Lane::U32),
                    MathFunction::CountTrailingZeros
                    | MathFunction::CountLeadingZeros
                    | MathFunction::CountOneBits
                    | MathFunction::ReverseBits => shape_with_lane(&at, Lane::U32),
                    MathFunction::FirstTrailingBit | MathFunction::FirstLeadingBit => {
                        shape_with_lane(&at, Lane::S32)
                    }
                    MathFunction::Step => {
                        let lane = at.scalar_lane()?;
                        if !lane.is_float() {
                            return None;
                        }
                        at
                    }
                    _ => at,
                }
            }
            Expression::As { expr, target } => {
                let ot = self.ty_of(arena, *expr)?;
                let lane = Lane::from_scalar(target)?;
                shape_with_lane(&ot, lane)
            }
            Expression::Bitcast { ty, .. } => jtype_of(module, *ty)?,
            Expression::ImageSample { image, .. } => texture_result_ty(module, arena, *image)?,
            Expression::ImageLoad { image, .. } => texture_result_ty(module, arena, *image)?,
            Expression::ImageQuery { image, query } => match query {
                naga::ir::ImageQuery::Size { .. } => {
                    let dim = image_dim_of(module, arena, *image)?;
                    match dim {
                        naga::ir::ImageDimension::D1 => JType::Scalar(Lane::U32),
                        naga::ir::ImageDimension::D3 => JType::Vector(3, Lane::U32),
                        _ => JType::Vector(2, Lane::U32),
                    }
                }
                _ => JType::Scalar(Lane::U32),
            },
            Expression::CallResult(f) => self.call_result_tys.get(&f.index())?.clone(),
            Expression::AtomicResult { ty, .. } => jtype_of(module, *ty)?,
            Expression::GlobalVariable(g) => {
                if let Some(region) = self
                    .comp
                    .uniform_by_handle
                    .get(&g.index())
                    .and_then(|i| self.comp.uniform_regions.get(*i))
                {
                    JType::Pointer(Box::new(region.pointee.clone()))
                } else if self.comp.handle_by_handle.contains_key(&g.index()) {
                    JType::Scalar(Lane::U64)
                } else if let Some(region) = self
                    .comp
                    .storage_by_handle
                    .get(&g.index())
                    .and_then(|i| self.comp.storage_regions.get(*i))
                {
                    JType::Pointer(Box::new(region.pointee.clone()))
                } else {
                    return None;
                }
            }
            Expression::ArrayLength(ptr) => {
                let pt = self.ty_of(arena, *ptr)?;
                match pt {
                    JType::Pointer(inner) => match *inner {
                        JType::Array(_, n) => JType::Scalar(Lane::U32),
                        _ => return None,
                    },
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(t)
    }
}

fn image_dim_of(
    module: &NagaModule,
    arena: &Arena<Expression>,
    image_h: Handle<Expression>,
) -> Option<naga::ir::ImageDimension> {
    let g = match &arena[image_h] {
        Expression::GlobalVariable(g) => *g,
        _ => return None,
    };
    let global = &module.global_variables[g];
    let pointee = crate::interp::pointee_handle(module, global.ty);
    match &module.types[pointee].inner {
        TypeInner::Image { dim, .. } => Some(*dim),
        _ => None,
    }
}

pub(crate) fn texture_result_ty(
    module: &NagaModule,
    arena: &Arena<Expression>,
    image_h: Handle<Expression>,
) -> Option<JType> {
    let g = match &arena[image_h] {
        Expression::GlobalVariable(g) => *g,
        _ => return None,
    };
    let global = &module.global_variables[g];
    let pointee = crate::interp::pointee_handle(module, global.ty);
    match &module.types[pointee].inner {
        TypeInner::Image { class, .. } => match class {
            naga::ir::ImageClass::Depth { .. } => Some(JType::Scalar(Lane::F32)),
            naga::ir::ImageClass::Sampled { kind, .. } => {
                let lane = match kind {
                    ScalarKind::Float => Lane::F32,
                    ScalarKind::Sint => Lane::S32,
                    ScalarKind::Uint => Lane::U32,
                    _ => return None,
                };
                Some(JType::Vector(4, lane))
            }
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn elem_type(bt: &JType) -> Option<JType> {
    match bt {
        JType::Pointer(inner) => match &**inner {
            JType::Array(elem, _) => Some(JType::Pointer(elem.clone())),
            JType::Vector(_, lane) => Some(JType::Pointer(Box::new(JType::Scalar(*lane)))),
            JType::Matrix { rows, lane, .. } => {
                Some(JType::Pointer(Box::new(JType::Vector(*rows, *lane))))
            }
            JType::Scalar(_) => Some(bt.clone()),
            JType::Struct(_) => None,
            other => Some(JType::Pointer(Box::new(other.clone()))),
        },
        JType::Array(elem, _) => Some((**elem).clone()),
        JType::Vector(_, lane) => Some(JType::Scalar(*lane)),
        JType::Matrix { rows, lane, .. } => Some(JType::Vector(*rows, *lane)),
        JType::Struct(_) => None,
        JType::Scalar(lane) => Some(JType::Scalar(*lane)),
    }
}

fn bool_shape(a: &JType, b: &JType) -> Option<JType> {
    let shape = if a.lane_count() >= b.lane_count() {
        a
    } else {
        b
    };
    Some(shape_with_lane(shape, Lane::Bool))
}

fn bool_shape1(a: &JType) -> Option<JType> {
    Some(shape_with_lane(a, Lane::Bool))
}

fn shape_with_lane(ty: &JType, lane: Lane) -> JType {
    match ty {
        JType::Scalar(_) => JType::Scalar(lane),
        JType::Vector(n, _) => JType::Vector(*n, lane),
        JType::Matrix { cols, rows, .. } => JType::Matrix {
            cols: *cols,
            rows: *rows,
            lane,
        },
        other => other.clone(),
    }
}

fn result_shape(a: &JType, b: &JType) -> JType {
    if a.lane_count() >= b.lane_count() {
        a.clone()
    } else {
        b.clone()
    }
}

impl<'a, 'm> FnTranslator<'a, 'm> {
    fn lz(&mut self, lane: Lane) -> Value {
        let z = lane_zero(&mut self.builder, lane);
        if self.batch {
            let vt = lane.batch_type().expect("batch lane");
            self.builder.ins().splat(vt, z)
        } else {
            z
        }
    }

    fn ld(&mut self, addr: Value, off: u32, lane: Lane) -> Value {
        if self.batch {
            let vt = lane.batch_type().expect("batch lane");
            self.builder
                .ins()
                .load(vt, MemFlags::new(), addr, (off * 4) as i32)
        } else {
            load_lane(&mut self.builder, addr, off, lane)
        }
    }

    fn st(&mut self, addr: Value, off: u32, lane: Lane, val: Value) {
        if self.batch {
            self.builder
                .ins()
                .store(MemFlags::new(), val, addr, (off * 4) as i32);
        } else {
            store_lane(&mut self.builder, addr, off, lane, val);
        }
    }

    fn zero_vec_of(&mut self, ty: Type) -> Value {
        let scalar_zero = if ty.is_float() {
            if ty.lane_bits() == 64 {
                self.builder.ins().f64const(0.0)
            } else {
                self.builder.ins().f32const(0.0)
            }
        } else if ty.lane_bits() == 64 {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            self.builder.ins().iconst(types::I32, 0)
        };
        self.builder.ins().splat(ty, scalar_zero)
    }

    fn extract_jval(&mut self, v: &JVal, px: u8) -> JVal {
        let lanes = v
            .lanes
            .iter()
            .map(|x| self.builder.ins().extractlane(*x, px))
            .collect();
        JVal {
            ty: v.ty.clone(),
            lanes,
        }
    }

    fn insert_jval(&mut self, ty: &JType, parts: &[JVal]) -> JVal {
        let mut lanes = Vec::with_capacity(ty.lane_kinds().len());
        for (i, lane) in ty.lane_kinds().iter().enumerate() {
            let mut acc = self.lz(*lane);
            for (px, part) in parts.iter().enumerate() {
                let scalar = part.lanes[i];
                acc = self.builder.ins().insertlane(acc, scalar, px as u8);
            }
            lanes.push(acc);
        }
        JVal {
            ty: ty.clone(),
            lanes,
        }
    }

    fn zero_lanes(&mut self, ty: &JType) -> Vec<Value> {
        ty.lane_kinds().iter().map(|l| self.lz(*l)).collect()
    }

    fn record_capture(&mut self, spec_idx: usize, v: &JVal) {
        let cs = match self.capture_slots.iter().find(|c| c.spec_idx == spec_idx) {
            Some(c) => c,
            None => return,
        };
        let slot = cs.slot;
        let ty = cs.ty.clone();
        let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
        if self.batch {
            let flag_base = (ty.lane_count() * 32) as u32;
            for px in 0..4u32 {
                let vp = self.extract_jval(v, px as u8);
                let flag = load_lane(&mut self.builder, addr, flag_base + px * 4, Lane::S32);
                let zero = self.builder.ins().iconst(types::I32, 0);
                let cond = self.builder.ins().icmp(IntCC::Equal, flag, zero);
                for (i, lane) in ty.lane_kinds().iter().enumerate() {
                    let off = (i * 32) as u32 + px * 4;
                    let old = load_lane(&mut self.builder, addr, off, *lane);
                    let nv = self.builder.ins().select(cond, vp.lanes[i], old);
                    store_lane(&mut self.builder, addr, off, *lane, nv);
                }
                let one = self.builder.ins().iconst(types::I32, 1);
                store_lane(&mut self.builder, addr, flag_base + px * 4, Lane::S32, one);
            }
            return;
        }
        let flag_off = (ty.lane_count() * 8) as u32;
        let flag = load_lane(&mut self.builder, addr, flag_off, Lane::S32);
        let zero = self.builder.ins().iconst(types::I32, 0);
        let cond = self.builder.ins().icmp(IntCC::Equal, flag, zero);
        for (i, lane) in ty.lane_kinds().iter().enumerate() {
            let old = load_lane(&mut self.builder, addr, (i * 8) as u32, *lane);
            let nv = self.builder.ins().select(cond, v.lanes[i], old);
            store_lane(&mut self.builder, addr, (i * 8) as u32, *lane, nv);
        }
        let one = self.builder.ins().iconst(types::I32, 1);
        store_lane(&mut self.builder, addr, flag_off, Lane::S32, one);
    }

    fn eval(&mut self, arena: &Arena<Expression>, h: Handle<Expression>) -> Option<JVal> {
        let use_cache = std::ptr::eq(arena, self.arena);
        if use_cache {
            if let Some(v) = self.cache.get(&h.index()) {
                return Some(v.clone());
            }
        }
        let v = self.eval_inner(arena, h)?;
        if use_cache {
            self.cache.insert(h.index(), v.clone());
            if self.is_entry {
                if let Some(&si) = self.capture_by_expr.get(&h.index()) {
                    self.record_capture(si, &v);
                }
            }
        }
        Some(v)
    }

    fn addr_of(&mut self, ptr: &JVal) -> Option<Value> {
        ptr.lanes.first().copied()
    }

    fn load_from(&mut self, addr: Value, ty: &JType) -> JVal {
        let lanes = ty
            .lane_kinds()
            .iter()
            .enumerate()
            .map(|(i, l)| self.ld(addr, (i * 8) as u32, *l))
            .collect();
        JVal {
            ty: ty.clone(),
            lanes,
        }
    }

    fn store_to(&mut self, addr: Value, v: &JVal) {
        for (i, (lane, val)) in v.ty.lane_kinds().iter().zip(v.lanes.iter()).enumerate() {
            let val = *val;
            self.st(addr, (i * 8) as u32, *lane, val);
        }
    }

    #[allow(clippy::type_complexity)]
    fn image_write_operands(
        &mut self,
        image: Handle<Expression>,
        coordinate: Handle<Expression>,
        array_index: Option<Handle<Expression>>,
        value: Handle<Expression>,
    ) -> Option<(Value, [Value; 3], Value, [Value; 4], i64, u32)> {
        let iv = self.eval(self.arena, image)?;
        let tex_ptr = iv.lanes[0];
        let cv = self.eval(self.arena, coordinate)?;
        let vv = self.eval(self.arena, value)?;
        let kind = match vv.ty.scalar_lane()? {
            Lane::F32 => 0i64,
            Lane::S32 => 1,
            Lane::U32 => 2,
            _ => return None,
        };
        let zero = self.builder.ins().iconst(types::I32, 0);
        let x = cv.lanes.first().copied().unwrap_or(zero);
        let y = cv.lanes.get(1).copied().unwrap_or(zero);
        let z = cv.lanes.get(2).copied().unwrap_or(zero);
        let layer = match array_index {
            Some(h) => self.eval(self.arena, h)?.lanes[0],
            None => zero,
        };
        let mut raw = [self.builder.ins().iconst(types::I64, 0); 4];
        for (i, lane) in vv.ty.lane_kinds().iter().take(4).enumerate() {
            raw[i] = match lane {
                Lane::F32 => {
                    let t = self.builder.ins().bitcast(types::I32, MemFlags::new(), vv.lanes[i]);
                    self.builder.ins().uextend(types::I64, t)
                }
                Lane::S32 => self.builder.ins().sextend(types::I64, vv.lanes[i]),
                Lane::U32 => self.builder.ins().uextend(types::I64, vv.lanes[i]),
                _ => return None,
            };
        }
        Some((tex_ptr, [x, y, z], layer, raw, kind, vv.ty.lane_count().min(4) as u32))
    }

    fn ptr_offset(&mut self, base: &JVal, offset_bytes: Value) -> Option<JVal> {
        let inner = match &base.ty {
            JType::Pointer(inner) => (**inner).clone(),
            _ => return None,
        };
        let addr = self.builder.ins().iadd(base.lanes[0], offset_bytes);
        Some(JVal {
            ty: JType::Pointer(Box::new(inner)),
            lanes: vec![addr],
        })
    }

    fn index_i64(&mut self, v: &JVal) -> Option<Value> {
        let lane = v.ty.scalar_lane()?;
        Some(convert_lane(&mut self.builder, v.lanes[0], lane, Lane::S64))
    }

    fn const_offset(&mut self, bytes: i64) -> Value {
        self.builder.ins().iconst(types::I64, bytes)
    }

    fn eval_access_pointer(
        &mut self,
        base: JVal,
        index_v: Option<Value>,
        static_index: Option<usize>,
    ) -> Option<JVal> {
        let inner = match &base.ty {
            JType::Pointer(inner) => (**inner).clone(),
            _ => return None,
        };
        let addr = base.lanes[0];
        match &inner {
            JType::Array(elem, _) => {
                let stride = elem.packed_size() as i64;
                let off = match (index_v, static_index) {
                    (Some(iv), _) => {
                        let s = self.builder.ins().iconst(types::I64, stride);
                        self.builder.ins().imul(iv, s)
                    }
                    (_, Some(i)) => self.const_offset(stride * i as i64),
                    _ => return None,
                };
                let a = if self.batch {
                    let four = self.builder.ins().iconst(types::I64, 4);
                    let off = self.builder.ins().imul(off, four);
                    self.builder.ins().iadd(addr, off)
                } else {
                    self.builder.ins().iadd(addr, off)
                };
                Some(JVal {
                    ty: JType::Pointer(Box::new((**elem).clone())),
                    lanes: vec![a],
                })
            }
            JType::Vector(_, lane) => {
                let off = match (index_v, static_index) {
                    (Some(iv), _) => {
                        let s = self.builder.ins().iconst(types::I64, 8);
                        self.builder.ins().imul(iv, s)
                    }
                    (_, Some(i)) => self.const_offset(8 * i as i64),
                    _ => return None,
                };
                let a = if self.batch {
                    let four = self.builder.ins().iconst(types::I64, 4);
                    let off = self.builder.ins().imul(off, four);
                    self.builder.ins().iadd(addr, off)
                } else {
                    self.builder.ins().iadd(addr, off)
                };
                Some(JVal {
                    ty: JType::Pointer(Box::new(JType::Scalar(*lane))),
                    lanes: vec![a],
                })
            }
            JType::Matrix { rows, lane, .. } => {
                let stride = (*rows as i64) * 8;
                let off = match (index_v, static_index) {
                    (Some(iv), _) => {
                        let s = self.builder.ins().iconst(types::I64, stride);
                        self.builder.ins().imul(iv, s)
                    }
                    (_, Some(i)) => self.const_offset(stride * i as i64),
                    _ => return None,
                };
                let a = if self.batch {
                    let four = self.builder.ins().iconst(types::I64, 4);
                    let off = self.builder.ins().imul(off, four);
                    self.builder.ins().iadd(addr, off)
                } else {
                    self.builder.ins().iadd(addr, off)
                };
                Some(JVal {
                    ty: JType::Pointer(Box::new(JType::Vector(*rows, *lane))),
                    lanes: vec![a],
                })
            }
            JType::Struct(members) => {
                let i = static_index?;
                let mut off: i64 = 0;
                for (mi, m) in members.iter().enumerate() {
                    if mi == i {
                        let a = if self.batch {
                            let four = self.builder.ins().iconst(types::I64, 4);
                            let off_v = self.const_offset(off);
                            let scaled = self.builder.ins().imul(off_v, four);
                            self.builder.ins().iadd(addr, scaled)
                        } else {
                            let off_v = self.const_offset(off);
                            self.builder.ins().iadd(addr, off_v)
                        };
                        return Some(JVal {
                            ty: JType::Pointer(Box::new(m.clone())),
                            lanes: vec![a],
                        });
                    }
                    off += m.packed_size() as i64;
                }
                None
            }
            JType::Scalar(lane) => {
                let off = match (index_v, static_index) {
                    (Some(iv), _) => {
                        let s = self.builder.ins().iconst(types::I64, 8);
                        self.builder.ins().imul(iv, s)
                    }
                    (_, Some(i)) => self.const_offset(8 * i as i64),
                    _ => return None,
                };
                let a = if self.batch {
                    let four = self.builder.ins().iconst(types::I64, 4);
                    let off = self.builder.ins().imul(off, four);
                    self.builder.ins().iadd(addr, off)
                } else {
                    self.builder.ins().iadd(addr, off)
                };
                Some(JVal {
                    ty: JType::Pointer(Box::new(JType::Scalar(*lane))),
                    lanes: vec![a],
                })
            }
            _ => None,
        }
    }

    fn select_chain(
        &mut self,
        chunks: &[Vec<Value>],
        idx: Value,
        elem_lane_kinds: &[Lane],
    ) -> Vec<Value> {
        let elem_len = elem_lane_kinds.len();
        let mut out = Vec::with_capacity(elem_len);
        for j in 0..elem_len {
            let mut acc = lane_zero(&mut self.builder, elem_lane_kinds[j]);
            for (e, chunk) in chunks.iter().enumerate().rev() {
                let c = self.builder.ins().iconst(types::I64, e as i64);
                let cond = self.builder.ins().icmp(IntCC::Equal, idx, c);
                acc = self.builder.ins().select(cond, chunk[j], acc);
            }
            out.push(acc);
        }
        out
    }

    fn binary_scalarized(
        &mut self,
        op: naga::ir::BinaryOperator,
        a: &JVal,
        b: &JVal,
    ) -> Option<JVal> {
        let mut parts = Vec::with_capacity(4);
        for px in 0..4u8 {
            let ap = self.extract_jval(a, px);
            let bp = self.extract_jval(b, px);
            parts.push(self.eval_binary(op, ap, bp)?);
        }
        let ty = parts[0].ty.clone();
        Some(self.insert_jval(&ty, &parts))
    }

    fn eval_binary_batch(
        &mut self,
        op: naga::ir::BinaryOperator,
        a: JVal,
        b: JVal,
    ) -> Option<JVal> {
        use naga::ir::BinaryOperator::*;
        let a_lane = a.ty.scalar_lane()?;
        let b_lane = b.ty.scalar_lane()?;
        let result_ty = result_shape(&a.ty, &b.ty);
        let lane = result_ty.scalar_lane()?;
        let vectorizable = matches!(op, Add | Subtract | Multiply)
            || (op == Divide && (a_lane == Lane::F32 || b_lane == Lane::F32))
            || (matches!(op, And | InclusiveOr | ExclusiveOr)
                && !a_lane.is_float()
                && !b_lane.is_float());
        if !vectorizable {
            return self.binary_scalarized(op, &a, &b);
        }
        let n = a.lanes.len().max(b.lanes.len());
        let mut lanes = Vec::with_capacity(n);
        for i in 0..n {
            let x = if a.lanes.len() == 1 {
                a.lanes[0]
            } else {
                a.lanes[i]
            };
            let y_raw = if b.lanes.len() == 1 {
                b.lanes[0]
            } else {
                b.lanes[i]
            };
            let x = convert_lane_b(&mut self.builder, x, a_lane, lane)?;
            let y = convert_lane_b(&mut self.builder, y_raw, b_lane, lane)?;
            let v = match op {
                Add => {
                    if lane.is_float() {
                        self.builder.ins().fadd(x, y)
                    } else {
                        self.builder.ins().iadd(x, y)
                    }
                }
                Subtract => {
                    if lane.is_float() {
                        self.builder.ins().fsub(x, y)
                    } else {
                        self.builder.ins().isub(x, y)
                    }
                }
                Multiply => {
                    if lane.is_float() {
                        self.builder.ins().fmul(x, y)
                    } else {
                        self.builder.ins().imul(x, y)
                    }
                }
                Divide => self.builder.ins().fdiv(x, y),
                And => self.builder.ins().band(x, y),
                InclusiveOr => self.builder.ins().bor(x, y),
                ExclusiveOr => self.builder.ins().bxor(x, y),
                _ => return self.binary_scalarized(op, &a, &b),
            };
            lanes.push(v);
        }
        Some(JVal {
            ty: result_ty,
            lanes,
        })
    }

    fn batch_uniform_load(
        &mut self,
        arena: &Arena<Expression>,
        expr_h: Handle<Expression>,
    ) -> Option<JVal> {
        let mut steps: Vec<usize> = Vec::new();
        let mut cur = expr_h;
        let region_idx = loop {
            match &arena[cur] {
                Expression::GlobalVariable(g) => {
                    break *self.comp.uniform_by_handle.get(&g.index())?;
                }
                Expression::AccessIndex { base, index } => {
                    steps.push(*index as usize);
                    cur = *base;
                }
                Expression::Access { base, index } => {
                    let idx = match &arena[*index] {
                        Expression::Literal(lit) => literal_usize(lit)?,
                        _ => return None,
                    };
                    steps.push(idx);
                    cur = *base;
                }
                _ => return None,
            }
        };
        steps.reverse();
        let region = self.comp.uniform_regions.get(region_idx)?.clone();
        let mut ty = region.pointee.clone();
        let mut off: i64 = 0;
        for step in steps {
            match &ty {
                JType::Struct(members) => {
                    if step >= members.len() {
                        return None;
                    }
                    for (mi, m) in members.iter().enumerate() {
                        if mi == step {
                            ty = m.clone();
                            break;
                        }
                        off += m.packed_size() as i64;
                    }
                }
                JType::Array(elem, _) => {
                    off += step as i64 * elem.packed_size() as i64;
                    ty = (**elem).clone();
                }
                JType::Vector(_, lane) => {
                    off += step as i64 * 8;
                    ty = JType::Scalar(*lane);
                }
                JType::Matrix { rows, lane, .. } => {
                    off += step as i64 * (*rows as i64) * 8;
                    ty = JType::Vector(*rows, *lane);
                }
                _ => return None,
            }
        }
        let mut parts = Vec::with_capacity(4);
        for px in 0..4u8 {
            let base_off = self.uniform_base_bytes * 4
                + region.byte_offset as i64
                + off
                + px as i64 * self.comp.uniform_total_bytes as i64;
            let base = self.builder.ins().iconst(types::I64, base_off);
            let addr = self.builder.ins().iadd(self.in_ptr, base);
            let lanes = ty
                .lane_kinds()
                .iter()
                .enumerate()
                .map(|(i, l)| load_lane(&mut self.builder, addr, (i * 8) as u32, *l))
                .collect();
            parts.push(JVal {
                ty: ty.clone(),
                lanes,
            });
        }
        Some(self.insert_jval(&ty, &parts))
    }

    fn eval_inner_batch(
        &mut self,
        arena: &Arena<Expression>,
        h: Handle<Expression>,
    ) -> Option<JVal> {
        use naga::ir::{BinaryOperator, Literal, RelationalFunction, UnaryOperator};
        let expr = &arena[h];
        match expr {
            Expression::Literal(lit) => {
                let (value, lane): (Value, Lane) = match lit {
                    Literal::F32(f) => (self.builder.ins().f32const(*f), Lane::F32),
                    Literal::F16(bits) => (
                        self.builder.ins().f32const(half_to_f32(bits.to_bits())),
                        Lane::F32,
                    ),
                    Literal::AbstractFloat(f) => {
                        (self.builder.ins().f32const(*f as f32), Lane::F32)
                    }
                    Literal::I32(i) => {
                        (self.builder.ins().iconst(types::I32, *i as i64), Lane::S32)
                    }
                    Literal::AbstractInt(i) => {
                        (self.builder.ins().iconst(types::I32, *i), Lane::S32)
                    }
                    Literal::U32(u) => {
                        (self.builder.ins().iconst(types::I32, *u as i64), Lane::U32)
                    }
                    Literal::Bool(b) => {
                        (self.builder.ins().iconst(types::I32, *b as i64), Lane::Bool)
                    }
                    _ => return None,
                };
                let vt = lane.batch_type()?;
                let v = self.builder.ins().splat(vt, value);
                Some(JVal {
                    ty: JType::Scalar(lane),
                    lanes: vec![v],
                })
            }
            Expression::Constant(c) => {
                let init = self.module.constants[*c].init;
                self.eval(&self.module.global_expressions, init)
            }
            Expression::ZeroValue(ty) => {
                let jt = jtype_of(self.module, *ty)?;
                let lanes = self.zero_lanes(&jt);
                Some(JVal { ty: jt, lanes })
            }
            Expression::Compose { components, .. } => {
                let ty = self.ty_of(arena, h)?;
                let mut lanes = Vec::new();
                for c in components {
                    lanes.extend(self.eval(arena, *c)?.lanes);
                }
                Some(JVal { ty, lanes })
            }
            Expression::Access { base, index } => {
                if let Some(v) = self.batch_uniform_load(arena, h) {
                    return Some(v);
                }
                let bv = self.eval(arena, *base)?;
                if matches!(bv.ty, JType::Pointer(_)) {
                    let idx = match &arena[*index] {
                        Expression::Literal(lit) => literal_usize(lit)?,
                        _ => return None,
                    };
                    let iv = self.builder.ins().iconst(types::I64, idx as i64);
                    return self.eval_access_pointer(bv, Some(iv), None);
                }
                if let Expression::Literal(lit) = &arena[*index] {
                    let idx = literal_usize(lit)?;
                    let bt = self.ty_of(arena, *base)?;
                    if matches!(bt, JType::Struct(_)) {
                        return None;
                    }
                    let elem = crate::jit::elem_type(&bt)?;
                    let offset = idx * elem.lane_count();
                    let end = offset + elem.lane_count();
                    if end > bv.lanes.len() {
                        return None;
                    }
                    return Some(JVal {
                        ty: elem,
                        lanes: bv.lanes[offset..end].to_vec(),
                    });
                }
                let iv = self.eval(arena, *index)?;
                let ilane = iv.ty.scalar_lane()?;
                if matches!(ilane, Lane::S64 | Lane::U64 | Lane::F32 | Lane::F64) {
                    return None;
                }
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let bp = self.extract_jval(&bv, px);
                    let raw = self.builder.ins().extractlane(iv.lanes[0], px);
                    let idxv = if ilane.is_unsigned_int() {
                        self.builder.ins().uextend(types::I64, raw)
                    } else {
                        self.builder.ins().sextend(types::I64, raw)
                    };
                    parts.push(self.access_value(bp, idxv, None)?);
                }
                let ty = parts[0].ty.clone();
                Some(self.insert_jval(&ty, &parts))
            }
            Expression::AccessIndex { base, index } => {
                if let Some(v) = self.batch_uniform_load(arena, h) {
                    return Some(v);
                }
                let bv = self.eval(arena, *base)?;
                if matches!(bv.ty, JType::Pointer(_)) {
                    return self.eval_access_pointer(bv, None, Some(*index as usize));
                }
                let bt = self.ty_of(arena, *base)?;
                let (n, offset) = match &bt {
                    JType::Struct(members) => {
                        let mut off = 0usize;
                        let mut n = 0usize;
                        for (mi, m) in members.iter().enumerate() {
                            if mi == *index as usize {
                                n = m.lane_count();
                                break;
                            }
                            off += m.lane_count();
                        }
                        if *index as usize >= members.len() {
                            return None;
                        }
                        (n, off)
                    }
                    _ => {
                        let elem = crate::jit::elem_type(&bt)?;
                        let n = elem.lane_count();
                        (n, *index as usize * n)
                    }
                };
                let end = offset + n;
                if end > bv.lanes.len() {
                    return None;
                }
                let ty = match &bt {
                    JType::Struct(members) => members.get(*index as usize)?.clone(),
                    _ => crate::jit::elem_type(&bt)?,
                };
                Some(JVal {
                    ty,
                    lanes: bv.lanes[offset..end].to_vec(),
                })
            }
            Expression::Splat { size, value } => {
                let v = self.eval(arena, *value)?;
                let n = match size {
                    naga::ir::VectorSize::Bi => 2,
                    naga::ir::VectorSize::Tri => 3,
                    naga::ir::VectorSize::Quad => 4,
                };
                Some(JVal {
                    ty: self.ty_of(arena, h)?,
                    lanes: vec![v.lanes[0]; n as usize],
                })
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let v = self.eval(arena, *vector)?;
                let n = match size {
                    naga::ir::VectorSize::Bi => 2,
                    naga::ir::VectorSize::Tri => 3,
                    naga::ir::VectorSize::Quad => 4,
                };
                let mut lanes = Vec::with_capacity(n as usize);
                for i in 0..n as usize {
                    lanes.push(*v.lanes.get(pattern[i] as usize)?);
                }
                Some(JVal {
                    ty: self.ty_of(arena, h)?,
                    lanes,
                })
            }
            Expression::FunctionArgument(i) => self.arg_vals.get(*i as usize).cloned(),
            Expression::Unary { op, expr } => {
                let v = self.eval(arena, *expr)?;
                let lane = v.ty.scalar_lane()?;
                match op {
                    UnaryOperator::Negate => {
                        let lanes = v
                            .lanes
                            .iter()
                            .map(|x| {
                                if lane.is_float() {
                                    self.builder.ins().fneg(*x)
                                } else if lane == Lane::Bool {
                                    *x
                                } else {
                                    let z = self.lz(lane);
                                    self.builder.ins().isub(z, *x)
                                }
                            })
                            .collect();
                        Some(JVal {
                            ty: v.ty.clone(),
                            lanes,
                        })
                    }
                    UnaryOperator::BitwiseNot => {
                        let lanes = v
                            .lanes
                            .iter()
                            .map(|x| self.builder.ins().bnot(*x))
                            .collect();
                        Some(JVal {
                            ty: v.ty.clone(),
                            lanes,
                        })
                    }
                    UnaryOperator::LogicalNot => {
                        let mut parts = Vec::with_capacity(4);
                        for px in 0..4u8 {
                            let vp = self.extract_jval(&v, px);
                            let x = vp.lanes[0];
                            let z = lane_zero(&mut self.builder, lane);
                            let c = self.builder.ins().icmp(IntCC::Equal, x, z);
                            let r = self.builder.ins().uextend(types::I32, c);
                            parts.push(JVal {
                                ty: v.ty.clone(),
                                lanes: vec![r],
                            });
                        }
                        let ty = v.ty.clone();
                        Some(self.insert_jval(&ty, &parts))
                    }
                }
            }
            Expression::Binary { op, left, right } => {
                let _ = BinaryOperator::Add;
                let a = self.eval(arena, *left)?;
                let b = self.eval(arena, *right)?;
                self.eval_binary_batch(*op, a, b)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let cond = self.eval(arena, *condition)?;
                let a = self.eval(arena, *accept)?;
                let r = self.eval(arena, *reject)?;
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let cp = self.extract_jval(&cond, px);
                    let ap = self.extract_jval(&a, px);
                    let rp = self.extract_jval(&r, px);
                    let mut lanes = Vec::with_capacity(ap.lanes.len());
                    for i in 0..ap.lanes.len() {
                        let c = if cp.lanes.len() == 1 {
                            cp.lanes[0]
                        } else {
                            cp.lanes[i]
                        };
                        let ci8 = bool_i8(&mut self.builder, c);
                        lanes.push(self.builder.ins().select(ci8, ap.lanes[i], rp.lanes[i]));
                    }
                    parts.push(JVal {
                        ty: a.ty.clone(),
                        lanes,
                    });
                }
                let ty = a.ty.clone();
                Some(self.insert_jval(&ty, &parts))
            }
            Expression::Relational { fun, argument } => {
                let v = self.eval(arena, *argument)?;
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let vp = self.extract_jval(&v, px);
                    let out = match fun {
                        RelationalFunction::All | RelationalFunction::Any => {
                            let mut acc = bool_i8(&mut self.builder, vp.lanes[0]);
                            for l in &vp.lanes[1..] {
                                let c = bool_i8(&mut self.builder, *l);
                                acc = if *fun == RelationalFunction::All {
                                    self.builder.ins().band(acc, c)
                                } else {
                                    self.builder.ins().bor(acc, c)
                                };
                            }
                            JVal {
                                ty: JType::Scalar(Lane::Bool),
                                lanes: vec![make_bool(&mut self.builder, acc)],
                            }
                        }
                        RelationalFunction::IsNan | RelationalFunction::IsInf => {
                            let lane = vp.ty.scalar_lane()?;
                            if !lane.is_float() {
                                return None;
                            }
                            let lanes = vp
                                .lanes
                                .iter()
                                .map(|x| {
                                    self.is_nan_inf_lane(
                                        *x,
                                        lane,
                                        *fun == RelationalFunction::IsNan,
                                    )
                                })
                                .collect();
                            JVal {
                                ty: shape_with_lane(&vp.ty, Lane::Bool),
                                lanes,
                            }
                        }
                    };
                    parts.push(out);
                }
                let ty = parts[0].ty.clone();
                Some(self.insert_jval(&ty, &parts))
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                let a = self.eval(arena, *arg)?;
                let mut b = match arg1 {
                    Some(hh) => Some(self.eval(arena, *hh)?),
                    None => None,
                };
                let mut c = match arg2 {
                    Some(hh) => Some(self.eval(arena, *hh)?),
                    None => None,
                };
                let d = match arg3 {
                    Some(hh) => Some(self.eval(arena, *hh)?),
                    None => None,
                };
                use naga::ir::MathFunction::*;
                let a_lane = a.ty.scalar_lane()?;
                let vectorized = match fun {
                    Abs => a_lane == Lane::F32,
                    Min | Max => {
                        a_lane == Lane::F32
                            && b.as_ref()
                                .map(|bv| bv.ty.scalar_lane() == Some(Lane::F32))
                                .unwrap_or(false)
                    }
                    Clamp => {
                        a_lane == Lane::F32
                            && b.as_ref()
                                .map(|bv| bv.ty.scalar_lane() == Some(Lane::F32))
                                .unwrap_or(false)
                            && c.as_ref()
                                .map(|cv| cv.ty.scalar_lane() == Some(Lane::F32))
                                .unwrap_or(false)
                    }
                    _ => false,
                };
                if *fun == Abs && a_lane == Lane::F32 {
                    let lanes = a
                        .lanes
                        .iter()
                        .map(|x| self.builder.ins().fabs(*x))
                        .collect();
                    return Some(JVal {
                        ty: a.ty.clone(),
                        lanes,
                    });
                }
                if vectorized {
                    let bv = b.take().unwrap();
                    let n = a.lanes.len().max(bv.lanes.len());
                    let mut lanes = Vec::with_capacity(n);
                    for i in 0..n {
                        let x = if a.lanes.len() == 1 {
                            a.lanes[0]
                        } else {
                            a.lanes[i]
                        };
                        let y = if bv.lanes.len() == 1 {
                            bv.lanes[0]
                        } else {
                            bv.lanes[i]
                        };
                        lanes.push(match fun {
                            Abs => self.builder.ins().fabs(x),
                            Min => self.builder.ins().fmin(x, y),
                            Max => self.builder.ins().fmax(x, y),
                            Clamp => {
                                let cv = c.as_ref().unwrap();
                                let hi = if cv.lanes.len() == 1 {
                                    cv.lanes[0]
                                } else {
                                    cv.lanes[i]
                                };
                                let lo = y;
                                let t = self.builder.ins().fmax(x, lo);
                                self.builder.ins().fmin(t, hi)
                            }
                            _ => unreachable!(),
                        });
                    }
                    let _ = d;
                    return Some(JVal {
                        ty: a.ty.clone(),
                        lanes,
                    });
                }
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let ap = self.extract_jval(&a, px);
                    let bp = b.as_ref().map(|bv| self.extract_jval(bv, px));
                    let cp = c.as_ref().map(|cv| self.extract_jval(cv, px));
                    let dp = d.as_ref().map(|dv| self.extract_jval(dv, px));
                    parts.push(self.eval_math(*fun, ap, bp, cp, dp, arena, h)?);
                }
                let ty = parts[0].ty.clone();
                Some(self.insert_jval(&ty, &parts))
            }
            Expression::As { expr, target } => {
                let v = self.eval(arena, *expr)?;
                let from_lane = v.ty.scalar_lane()?;
                let to_lane = Lane::from_scalar(target)?;
                let result_ty = shape_with_lane(&v.ty.clone(), to_lane);
                let vector_ok = !(from_lane == Lane::Bool || to_lane == Lane::Bool);
                if vector_ok {
                    let mut lanes = Vec::with_capacity(v.lanes.len());
                    let mut ok = true;
                    for x in &v.lanes {
                        match convert_lane_b(&mut self.builder, *x, from_lane, to_lane) {
                            Some(cv) => lanes.push(cv),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        return Some(JVal {
                            ty: result_ty,
                            lanes,
                        });
                    }
                }
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let vp = self.extract_jval(&v, px);
                    let lanes = vp
                        .lanes
                        .iter()
                        .map(|x| convert_lane(&mut self.builder, *x, from_lane, to_lane))
                        .collect();
                    parts.push(JVal {
                        ty: result_ty.clone(),
                        lanes,
                    });
                }
                Some(self.insert_jval(&result_ty, &parts))
            }
            Expression::Bitcast { expr, ty } => {
                let v = self.eval(arena, *expr)?;
                let target_ty = jtype_of(self.module, *ty)?;
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let vp = self.extract_jval(&v, px);
                    parts.push(self.eval_bitcast(vp, target_ty.clone())?);
                }
                Some(self.insert_jval(&target_ty, &parts))
            }
            Expression::LocalVariable(l) => {
                let (slot, pointee) = self.local_slots_map().get(&l.index())?.clone();
                let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
                Some(JVal {
                    ty: JType::Pointer(Box::new(pointee)),
                    lanes: vec![addr],
                })
            }
            Expression::Load { pointer } => {
                if let Some(v) = self.batch_uniform_load(arena, *pointer) {
                    return Some(v);
                }
                let pv = self.eval(arena, *pointer)?;
                let inner = match &pv.ty {
                    JType::Pointer(inner) => (**inner).clone(),
                    _ => return None,
                };
                if self.builder.func.dfg.value_type(pv.lanes[0]).is_vector() {
                    let mut parts = Vec::with_capacity(4);
                    for px in 0..4u8 {
                        let addr = self.builder.ins().extractlane(pv.lanes[0], px);
                        let lanes = inner
                            .lane_kinds()
                            .iter()
                            .enumerate()
                            .map(|(i, l)| load_lane(&mut self.builder, addr, (i * 8) as u32, *l))
                            .collect();
                        parts.push(JVal {
                            ty: inner.clone(),
                            lanes,
                        });
                    }
                    Some(self.insert_jval(&inner, &parts))
                } else {
                    Some(self.load_from(pv.lanes[0], &inner))
                }
            }
            Expression::GlobalVariable(g) => {
                if let Some(region_idx) = self.comp.handle_by_handle.get(&g.index()).copied() {
                    let region = self.comp.handle_regions.get(region_idx)?.clone();
                    let off = (self.handle_base_bytes + region.byte_offset as i64) * 4;
                    let base = self.builder.ins().iconst(types::I64, off);
                    let a = self.builder.ins().iadd(self.in_ptr, base);
                    let ptr = load_lane(&mut self.builder, a, 0, Lane::U64);
                    Some(JVal {
                        ty: JType::Scalar(Lane::U64),
                        lanes: vec![ptr],
                    })
                } else {
                    None
                }
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                if sample.is_some() {
                    return None;
                }
                let result_ty = self.ty_of(arena, h)?;
                let img = self.eval(arena, *image)?;
                let coord = self.eval(arena, *coordinate)?;
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let cp = self.extract_jval(&coord, px);
                    let zero_i = self.builder.ins().iconst(types::I32, 0);
                    let x = self.lane_i32(&cp, 0)?;
                    let y = self.lane_i32(&cp, 1).unwrap_or(zero_i);
                    let z = self.lane_i32(&cp, 2).unwrap_or(zero_i);
                    let layer = match array_index {
                        Some(hh) => {
                            let lv = self.eval(arena, *hh)?;
                            let lp = self.extract_jval(&lv, px);
                            self.lane_i32(&lp, 0)?
                        }
                        None => zero_i,
                    };
                    let mip = match level {
                        Some(hh) => {
                            let lv = self.eval(arena, *hh)?;
                            let lp = self.extract_jval(&lv, px);
                            self.lane_i32(&lp, 0)?
                        }
                        None => zero_i,
                    };
                    let ptr = if self.builder.func.dfg.value_type(img.lanes[0]).is_vector() {
                        self.builder.ins().extractlane(img.lanes[0], px)
                    } else {
                        img.lanes[0]
                    };
                    parts.push(self.call_tex_load(ptr, x, y, z, layer, mip, &result_ty)?);
                }
                Some(self.insert_jval(&result_ty, &parts))
            }
            Expression::ImageSample {
                image,
                sampler,
                gather,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                clamp_to_edge,
            } => {
                if gather.is_some() || offset.is_some() {
                    return None;
                }
                let result_ty = self.ty_of(arena, h)?;
                let img = self.eval(arena, *image)?;
                let samp = self.eval(arena, *sampler)?;
                let coord = self.eval(arena, *coordinate)?;
                let layer_val = match array_index {
                    Some(hh) => Some(self.eval(arena, *hh)?),
                    None => None,
                };
                let depth_val = match depth_ref {
                    Some(hh) => Some(self.eval(arena, *hh)?),
                    None => None,
                };
                let (mode, lod_val, grads_val, bias_val) = match level {
                    naga::ir::SampleLevel::Zero => (0, None, None, None),
                    naga::ir::SampleLevel::Exact(hh) => {
                        (0, Some(self.eval(arena, *hh)?), None, None)
                    }
                    naga::ir::SampleLevel::Bias(hh) => {
                        let bv = self.eval(arena, *hh)?;
                        let g = self.coord_grads(arena, *coordinate, &coord)?;
                        (1, None, Some(g), Some(bv))
                    }
                    naga::ir::SampleLevel::Auto => {
                        let g = self.coord_grads(arena, *coordinate, &coord)?;
                        (1, None, Some(g), None)
                    }
                    naga::ir::SampleLevel::Gradient { x, y } => {
                        let gx = self.eval(arena, *x)?;
                        let gy = self.eval(arena, *y)?;
                        let z = self.lz(Lane::F32);
                        let g = [
                            gx.lanes[0],
                            gx.lanes.get(1).copied().unwrap_or(z),
                            gy.lanes[0],
                            gy.lanes.get(1).copied().unwrap_or(z),
                        ];
                        (2, None, Some(g), None)
                    }
                };
                let mode_v = self.builder.ins().iconst(types::I32, mode as i64);
                let clamp_v = self.builder.ins().iconst(types::I32, *clamp_to_edge as i64);
                let zero_f = self.builder.ins().f32const(0.0);
                let zero_i = self.builder.ins().iconst(types::I32, 0);
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let cp = self.extract_jval(&coord, px);
                    let u = self.lane_f32(&cp, 0)?;
                    let v = self.lane_f32(&cp, 1).unwrap_or(zero_f);
                    let w = self.lane_f32(&cp, 2).unwrap_or(zero_f);
                    let layer = match &layer_val {
                        Some(lv) => {
                            let lp = self.extract_jval(lv, px);
                            self.lane_i32(&lp, 0)?
                        }
                        None => zero_i,
                    };
                    let lod_v = match &lod_val {
                        Some(lv) => {
                            let lp = self.extract_jval(lv, px);
                            self.lane_f32(&lp, 0)?
                        }
                        None => zero_f,
                    };
                    let bias_v = match &bias_val {
                        Some(bv) => {
                            let bp = self.extract_jval(bv, px);
                            self.lane_f32(&bp, 0)?
                        }
                        None => zero_f,
                    };
                    let grads_p = match &grads_val {
                        Some(g) => [
                            self.builder.ins().extractlane(g[0], px),
                            self.builder.ins().extractlane(g[1], px),
                            self.builder.ins().extractlane(g[2], px),
                            self.builder.ins().extractlane(g[3], px),
                        ],
                        None => [zero_f; 4],
                    };
                    let (dr_v, has_dr_v) = match &depth_val {
                        Some(dv) => {
                            let dp = self.extract_jval(dv, px);
                            (
                                self.lane_f32(&dp, 0)?,
                                self.builder.ins().iconst(types::I32, 1),
                            )
                        }
                        None => (zero_f, zero_i),
                    };
                    let ptr = if self.builder.func.dfg.value_type(img.lanes[0]).is_vector() {
                        self.builder.ins().extractlane(img.lanes[0], px)
                    } else {
                        img.lanes[0]
                    };
                    let sptr = if self.builder.func.dfg.value_type(samp.lanes[0]).is_vector() {
                        self.builder.ins().extractlane(samp.lanes[0], px)
                    } else {
                        samp.lanes[0]
                    };
                    parts.push(self.call_tex_sample(
                        ptr, sptr, u, v, w, layer, lod_v, mode_v, grads_p, bias_v, clamp_v, dr_v,
                        has_dr_v, &result_ty,
                    )?);
                }
                Some(self.insert_jval(&result_ty, &parts))
            }
            Expression::CallResult(f) => self
                .call_results
                .get(&f.index())
                .cloned()
                .or_else(|| self.cache.get(&f.index()).cloned()),
            Expression::Derivative {
                axis,
                ctrl: _,
                expr,
            } => {
                if !self.is_entry {
                    return None;
                }
                let site_idx = *self.deriv_by_operand.get(&expr.index())?;
                let cur = self.eval(arena, *expr)?;
                let (lx, ly, present) = {
                    let l = &self.deriv_loaded[site_idx];
                    (l.x.clone(), l.y.clone(), l.present)
                };
                let use_neighbour = self.use_neighbour;
                let lane = cur.ty.scalar_lane()?;
                if lane == Lane::Bool {
                    return None;
                }
                let mut lanes = Vec::with_capacity(cur.lanes.len());
                for i in 0..cur.lanes.len() {
                    let dx = if lane.is_float() {
                        self.builder.ins().fsub(lx[i], cur.lanes[i])
                    } else {
                        self.builder.ins().isub(lx[i], cur.lanes[i])
                    };
                    let dy = if lane.is_float() {
                        self.builder.ins().fsub(ly[i], cur.lanes[i])
                    } else {
                        self.builder.ins().isub(ly[i], cur.lanes[i])
                    };
                    let r = match axis {
                        naga::ir::DerivativeAxis::X => dx,
                        naga::ir::DerivativeAxis::Y => dy,
                        naga::ir::DerivativeAxis::Width => {
                            let adx = self.abs_lane(dx, lane);
                            let ady = self.abs_lane(dy, lane);
                            if lane.is_float() {
                                self.builder.ins().fadd(adx, ady)
                            } else {
                                self.builder.ins().iadd(adx, ady)
                            }
                        }
                    };
                    lanes.push(r);
                }
                let raw = JVal {
                    ty: cur.ty.clone(),
                    lanes,
                };
                let mut parts = Vec::with_capacity(4);
                for px in 0..4u8 {
                    let rp = self.extract_jval(&raw, px);
                    let pres = self.builder.ins().extractlane(present, px);
                    let use_n = self.builder.ins().extractlane(use_neighbour, px);
                    let pres8 = bool_i8(&mut self.builder, pres);
                    let use8 = bool_i8(&mut self.builder, use_n);
                    let both = self.builder.ins().band(pres8, use8);
                    let lanes = rp
                        .lanes
                        .iter()
                        .map(|x| {
                            let z = lane_zero(&mut self.builder, lane);
                            self.builder.ins().select(both, *x, z)
                        })
                        .collect();
                    parts.push(JVal {
                        ty: raw.ty.clone(),
                        lanes,
                    });
                }
                let ty = raw.ty.clone();
                Some(self.insert_jval(&ty, &parts))
            }
            _ => None,
        }
    }

    fn eval_inner(&mut self, arena: &Arena<Expression>, h: Handle<Expression>) -> Option<JVal> {
        if self.batch {
            return self.eval_inner_batch(arena, h);
        }
        use naga::ir::Literal;
        let expr = &arena[h];
        match expr {
            Expression::Literal(lit) => {
                let (value, lane): (Value, Lane) = match lit {
                    Literal::F32(f) => (self.builder.ins().f32const(*f), Lane::F32),
                    Literal::F64(f) => (self.builder.ins().f64const(*f), Lane::F64),
                    Literal::I32(i) => {
                        (self.builder.ins().iconst(types::I32, *i as i64), Lane::S32)
                    }
                    Literal::I16(i) => {
                        (self.builder.ins().iconst(types::I16, *i as i64), Lane::S16)
                    }
                    Literal::U16(u) => {
                        (self.builder.ins().iconst(types::I16, *u as i64), Lane::U16)
                    }
                    Literal::U32(u) => {
                        (self.builder.ins().iconst(types::I32, *u as i64), Lane::U32)
                    }
                    Literal::I64(i) => (self.builder.ins().iconst(types::I64, *i), Lane::S64),
                    Literal::U64(u) => {
                        (self.builder.ins().iconst(types::I64, *u as i64), Lane::U64)
                    }
                    Literal::Bool(b) => {
                        (self.builder.ins().iconst(types::I32, *b as i64), Lane::Bool)
                    }
                    Literal::F16(bits) => (
                        self.builder.ins().f32const(half_to_f32(bits.to_bits())),
                        Lane::F32,
                    ),
                    Literal::AbstractInt(i) => {
                        (self.builder.ins().iconst(types::I32, *i), Lane::S32)
                    }
                    Literal::AbstractFloat(f) => {
                        (self.builder.ins().f32const(*f as f32), Lane::F32)
                    }
                };
                Some(JVal {
                    ty: JType::Scalar(lane),
                    lanes: vec![value],
                })
            }
            Expression::Constant(c) => {
                let init = self.module.constants[*c].init;
                let g = &self.module.global_expressions;
                self.eval(g, init)
            }
            Expression::Override(_) => None,
            Expression::ZeroValue(ty) => {
                let jt = jtype_of(self.module, *ty)?;
                let lanes = self.zero_lanes(&jt);
                Some(JVal { ty: jt, lanes })
            }
            Expression::Compose { ty, components } => {
                let jt = jtype_of(self.module, *ty)?;
                let mut lanes = Vec::new();
                for c in components {
                    let v = self.eval(arena, *c)?;
                    lanes.extend(v.lanes);
                }
                if lanes.len() != jt.lane_count() {
                    return None;
                }
                Some(JVal { ty: jt, lanes })
            }
            Expression::Access { base, index } => {
                let bv = self.eval(arena, *base)?;
                if matches!(bv.ty, JType::Pointer(_)) {
                    let iv = self.eval(arena, *index)?;
                    let idx = self.index_i64(&iv)?;
                    return self.eval_access_pointer(bv, Some(idx), None);
                }
                let idxv = self.eval(arena, *index)?;
                let idx = self.index_i64(&idxv)?;
                self.access_value(bv, idx, None)
            }
            Expression::AccessIndex { base, index } => {
                let bv = self.eval(arena, *base)?;
                if matches!(bv.ty, JType::Pointer(_)) {
                    return self.eval_access_pointer(bv, None, Some(*index as usize));
                }
                let idx_c = self.builder.ins().iconst(types::I64, *index as i64);
                self.access_value(bv, idx_c, Some(*index as usize))
            }
            Expression::Splat { size, value } => {
                let v = self.eval(arena, *value)?;
                let lane = v.ty.scalar_lane()?;
                let n = match size {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                let first = v.lanes[0];
                Some(JVal {
                    ty: JType::Vector(n, lane),
                    lanes: vec![first; n as usize],
                })
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let v = self.eval(arena, *vector)?;
                let lane = v.ty.scalar_lane()?;
                let n = match size {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                let mut lanes = Vec::with_capacity(n as usize);
                for i in 0..n as usize {
                    let p = pattern[i] as usize;
                    let val = v
                        .lanes
                        .get(p)
                        .copied()
                        .unwrap_or_else(|| lane_zero(&mut self.builder, lane));
                    lanes.push(val);
                }
                Some(JVal {
                    ty: JType::Vector(n, lane),
                    lanes,
                })
            }
            Expression::FunctionArgument(i) => self.arg_vals.get(*i as usize).cloned(),
            Expression::GlobalVariable(g) => {
                if let Some(region_idx) = self.comp.uniform_by_handle.get(&g.index()).copied() {
                    let region = self.comp.uniform_regions.get(region_idx)?.clone();
                    let off = self.uniform_base_bytes + region.byte_offset as i64;
                    let base = self.builder.ins().iconst(types::I64, off);
                    let addr = self.builder.ins().iadd(self.in_ptr, base);
                    return Some(JVal {
                        ty: JType::Pointer(Box::new(region.pointee.clone())),
                        lanes: vec![addr],
                    });
                }
                if let Some(region_idx) = self.comp.storage_by_handle.get(&g.index()).copied() {
                    let region = self.comp.storage_regions.get(region_idx)?.clone();
                    let off = (self.storage_base_bytes + region.byte_offset as i64) as u32;
                    let ptr = load_lane(&mut self.builder, self.in_ptr, off, Lane::U64);
                    return Some(JVal {
                        ty: JType::Pointer(Box::new(region.pointee.clone())),
                        lanes: vec![ptr],
                    });
                }
                let region_idx = *self.comp.handle_by_handle.get(&g.index())?;
                let region = self.comp.handle_regions.get(region_idx)?.clone();
                let off = (self.handle_base_bytes + region.byte_offset as i64) as u32;
                let ptr = load_lane(&mut self.builder, self.in_ptr, off, Lane::U64);
                Some(JVal {
                    ty: JType::Scalar(Lane::U64),
                    lanes: vec![ptr],
                })
            }
            Expression::LocalVariable(l) => {
                let (slot, pointee) = self.local_slots_map().get(&l.index())?.clone();
                let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
                Some(JVal {
                    ty: JType::Pointer(Box::new(pointee)),
                    lanes: vec![addr],
                })
            }
            Expression::AtomicResult { .. } => self.atomic_results.get(&h.index()).cloned(),
            Expression::Load { pointer } => {
                let pv = self.eval(arena, *pointer)?;
                let inner = match &pv.ty {
                    JType::Pointer(inner) => (**inner).clone(),
                    _ => return None,
                };
                let addr = pv.lanes[0];
                Some(self.load_from(addr, &inner))
            }
            Expression::Unary { op, expr } => {
                let v = self.eval(arena, *expr)?;
                let lane = v.ty.scalar_lane()?;
                use naga::ir::UnaryOperator;
                let lanes = v
                    .lanes
                    .iter()
                    .map(|x| match op {
                        UnaryOperator::Negate => {
                            if lane.is_float() {
                                self.builder.ins().fneg(*x)
                            } else if lane == Lane::Bool {
                                *x
                            } else {
                                let z = lane_zero(&mut self.builder, lane);
                                self.builder.ins().isub(z, *x)
                            }
                        }
                        UnaryOperator::LogicalNot => {
                            let z = lane_zero(&mut self.builder, lane);
                            let c = self.builder.ins().icmp(IntCC::Equal, *x, z);
                            self.builder.ins().uextend(types::I32, c)
                        }
                        UnaryOperator::BitwiseNot => self.builder.ins().bnot(*x),
                    })
                    .collect();
                Some(JVal {
                    ty: v.ty.clone(),
                    lanes,
                })
            }
            Expression::Binary { op, left, right } => {
                let a = self.eval(arena, *left)?;
                let b = self.eval(arena, *right)?;
                self.eval_binary(*op, a, b)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let cond = self.eval(arena, *condition)?;
                let a = self.eval(arena, *accept)?;
                let r = self.eval(arena, *reject)?;
                let mut lanes = Vec::with_capacity(a.lanes.len());
                for i in 0..a.lanes.len() {
                    let c = if cond.lanes.len() == 1 {
                        cond.lanes[0]
                    } else {
                        cond.lanes[i]
                    };
                    let ci8 = bool_i8(&mut self.builder, c);
                    lanes.push(self.builder.ins().select(ci8, a.lanes[i], r.lanes[i]));
                }
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Expression::Derivative {
                axis,
                ctrl: _,
                expr,
            } => {
                if !self.is_entry {
                    return None;
                }
                let site_idx = *self.deriv_by_operand.get(&expr.index())?;
                let cur = self.eval(arena, *expr)?;
                let (loaded_x, loaded_y, loaded_present) = {
                    let l = &self.deriv_loaded[site_idx];
                    (l.x.clone(), l.y.clone(), l.present)
                };
                let lane = cur.ty.scalar_lane()?;
                if lane == Lane::Bool {
                    return None;
                }
                let sub = |b: &mut FunctionBuilder, x: Value, y: Value| {
                    if lane.is_float() {
                        b.ins().fsub(x, y)
                    } else {
                        b.ins().isub(x, y)
                    }
                };
                let mut lanes = Vec::with_capacity(cur.lanes.len());
                for i in 0..cur.lanes.len() {
                    let mut result = match axis {
                        naga::ir::DerivativeAxis::X => {
                            sub(&mut self.builder, loaded_x[i], cur.lanes[i])
                        }
                        naga::ir::DerivativeAxis::Y => {
                            sub(&mut self.builder, loaded_y[i], cur.lanes[i])
                        }
                        naga::ir::DerivativeAxis::Width => {
                            let dx = sub(&mut self.builder, loaded_x[i], cur.lanes[i]);
                            let dy = sub(&mut self.builder, loaded_y[i], cur.lanes[i]);
                            let adx = self.abs_lane(dx, lane);
                            let ady = self.abs_lane(dy, lane);
                            if lane.is_float() {
                                self.builder.ins().fadd(adx, ady)
                            } else {
                                self.builder.ins().iadd(adx, ady)
                            }
                        }
                    };
                    let c1 = bool_i8(&mut self.builder, loaded_present);
                    let c2 = bool_i8(&mut self.builder, self.use_neighbour);
                    let both = self.builder.ins().band(c1, c2);
                    let zero = lane_zero(&mut self.builder, lane);
                    result = self.builder.ins().select(both, result, zero);
                    lanes.push(result);
                }
                Some(JVal {
                    ty: cur.ty.clone(),
                    lanes,
                })
            }
            Expression::Relational { fun, argument } => {
                let v = self.eval(arena, *argument)?;
                use naga::ir::RelationalFunction;
                match fun {
                    RelationalFunction::All | RelationalFunction::Any => {
                        let mut acc = bool_i8(&mut self.builder, v.lanes[0]);
                        for l in &v.lanes[1..] {
                            let c = bool_i8(&mut self.builder, *l);
                            acc = if *fun == RelationalFunction::All {
                                self.builder.ins().band(acc, c)
                            } else {
                                self.builder.ins().bor(acc, c)
                            };
                        }
                        Some(JVal {
                            ty: JType::Scalar(Lane::Bool),
                            lanes: vec![make_bool(&mut self.builder, acc)],
                        })
                    }
                    RelationalFunction::IsNan | RelationalFunction::IsInf => {
                        let lane = v.ty.scalar_lane()?;
                        if !lane.is_float() {
                            return None;
                        }
                        let lanes = v
                            .lanes
                            .iter()
                            .map(|x| {
                                self.is_nan_inf_lane(*x, lane, *fun == RelationalFunction::IsNan)
                            })
                            .collect();
                        Some(JVal {
                            ty: shape_with_lane(&v.ty, Lane::Bool),
                            lanes,
                        })
                    }
                }
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                let a = self.eval(arena, *arg)?;
                let b = match arg1 {
                    Some(h) => Some(self.eval(arena, *h)?),
                    None => None,
                };
                let c = match arg2 {
                    Some(h) => Some(self.eval(arena, *h)?),
                    None => None,
                };
                let d = match arg3 {
                    Some(h) => Some(self.eval(arena, *h)?),
                    None => None,
                };
                self.eval_math(*fun, a, b, c, d, arena, h)
            }
            Expression::As { expr, target } => {
                let v = self.eval(arena, *expr)?;
                let from_lane = v.ty.scalar_lane()?;
                let to_lane = Lane::from_scalar(target)?;
                let lanes = v
                    .lanes
                    .iter()
                    .map(|x| convert_lane(&mut self.builder, *x, from_lane, to_lane))
                    .collect();
                Some(JVal {
                    ty: shape_with_lane(&v.ty.clone(), to_lane),
                    lanes,
                })
            }
            Expression::Bitcast { expr, ty } => {
                let v = self.eval(arena, *expr)?;
                let target_ty = jtype_of(self.module, *ty)?;
                self.eval_bitcast(v, target_ty)
            }
            Expression::CallResult(f) => self
                .call_results
                .get(&f.index())
                .cloned()
                .or_else(|| self.cache.get(&f.index()).cloned()),
            Expression::ImageQuery { image, query } => {
                let result_ty = self.ty_of(arena, h)?;
                let img = self.eval(arena, *image)?;
                let (kind, level_v) = match query {
                    naga::ir::ImageQuery::Size { level } => {
                        let lv = match level {
                            Some(hh) => {
                                let v = self.eval(arena, *hh)?;
                                self.lane_i32(&v, 0)?
                            }
                            None => self.builder.ins().iconst(types::I32, 0),
                        };
                        (0, lv)
                    }
                    naga::ir::ImageQuery::NumLevels => {
                        (1, self.builder.ins().iconst(types::I32, 0))
                    }
                    naga::ir::ImageQuery::NumLayers => {
                        (2, self.builder.ins().iconst(types::I32, 0))
                    }
                    naga::ir::ImageQuery::NumSamples => {
                        (3, self.builder.ins().iconst(types::I32, 0))
                    }
                };
                let out_slot = self.builder.create_sized_stack_slot(
                    cranelift::codegen::ir::StackSlotData::new(
                        cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                        32,
                        3,
                    ),
                );
                let out_addr = self.builder.ins().stack_addr(types::I64, out_slot, 0);
                let kind_v = self.builder.ins().iconst(types::I32, kind as i64);
                let id = self.comp.libcalls["recwgpu_image_query"];
                let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
                let _ = self
                    .builder
                    .ins()
                    .call(f, &[img.lanes[0], kind_v, level_v, out_addr]);
                let lanes = self.load_out_lanes(out_addr, &result_ty);
                Some(JVal {
                    ty: result_ty,
                    lanes,
                })
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                if sample.is_some() {
                    return None;
                }
                let result_ty = self.ty_of(arena, h)?;
                let img = self.eval(arena, *image)?;
                let coord = self.eval(arena, *coordinate)?;
                let x = self.lane_i32(&coord, 0)?;
                let zero_i = self.builder.ins().iconst(types::I32, 0);
                let y = self.lane_i32(&coord, 1).unwrap_or(zero_i);
                let z = self.lane_i32(&coord, 2).unwrap_or(zero_i);
                let layer = match array_index {
                    Some(hh) => {
                        let lv = self.eval(arena, *hh)?;
                        self.lane_i32(&lv, 0)?
                    }
                    None => zero_i,
                };
                let mip = match level {
                    Some(hh) => {
                        let lv = self.eval(arena, *hh)?;
                        self.lane_i32(&lv, 0)?
                    }
                    None => zero_i,
                };
                self.call_tex_load(img.lanes[0], x, y, z, layer, mip, &result_ty)
            }
            Expression::ImageSample {
                image,
                sampler,
                gather,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                clamp_to_edge,
            } => {
                if gather.is_some() || offset.is_some() {
                    return None;
                }
                let result_ty = self.ty_of(arena, h)?;
                let img = self.eval(arena, *image)?;
                let samp = self.eval(arena, *sampler)?;
                let coord = self.eval(arena, *coordinate)?;
                let zero_f = self.builder.ins().f32const(0.0);
                let zero_i = self.builder.ins().iconst(types::I32, 0);
                let u = self.lane_f32(&coord, 0)?;
                let v = self.lane_f32(&coord, 1).unwrap_or(zero_f);
                let w = self.lane_f32(&coord, 2).unwrap_or(zero_f);
                let layer = match array_index {
                    Some(hh) => {
                        let lv = self.eval(arena, *hh)?;
                        self.lane_i32(&lv, 0)?
                    }
                    None => zero_i,
                };
                let (mode, lod_v, grads, bias_v) = match level {
                    naga::ir::SampleLevel::Zero => (0, zero_f, [zero_f; 4], zero_f),
                    naga::ir::SampleLevel::Exact(hh) => {
                        let lv = self.eval(arena, *hh)?;
                        (0, self.lane_f32(&lv, 0)?, [zero_f; 4], zero_f)
                    }
                    naga::ir::SampleLevel::Bias(hh) => {
                        let bv = self.eval(arena, *hh)?;
                        let bias = self.lane_f32(&bv, 0)?;
                        let g = self.coord_grads(arena, *coordinate, &coord)?;
                        (1, zero_f, g, bias)
                    }
                    naga::ir::SampleLevel::Auto => {
                        let g = self.coord_grads(arena, *coordinate, &coord)?;
                        (1, zero_f, g, zero_f)
                    }
                    naga::ir::SampleLevel::Gradient { x, y } => {
                        let gx = self.eval(arena, *x)?;
                        let gy = self.eval(arena, *y)?;
                        let g = [
                            self.lane_f32(&gx, 0)?,
                            self.lane_f32(&gx, 1).unwrap_or(zero_f),
                            self.lane_f32(&gy, 0)?,
                            self.lane_f32(&gy, 1).unwrap_or(zero_f),
                        ];
                        (2, zero_f, g, zero_f)
                    }
                };
                let (dr_v, has_dr_v) = match depth_ref {
                    Some(hh) => {
                        let dv = self.eval(arena, *hh)?;
                        (
                            self.lane_f32(&dv, 0)?,
                            self.builder.ins().iconst(types::I32, 1),
                        )
                    }
                    None => (zero_f, zero_i),
                };
                let mode_v = self.builder.ins().iconst(types::I32, mode as i64);
                let clamp_v = self.builder.ins().iconst(types::I32, *clamp_to_edge as i64);
                self.call_tex_sample(
                    img.lanes[0],
                    samp.lanes[0],
                    u,
                    v,
                    w,
                    layer,
                    lod_v,
                    mode_v,
                    grads,
                    bias_v,
                    clamp_v,
                    dr_v,
                    has_dr_v,
                    &result_ty,
                )
            }
            Expression::ArrayLength(ptr) => {
                let pv = self.eval(arena, *ptr)?;
                match &pv.ty {
                    JType::Pointer(inner) => match &**inner {
                        JType::Array(_, n) => {
                            let val = self.builder.ins().iconst(types::I32, *n as i64);
                            Some(JVal {
                                ty: JType::Scalar(Lane::U32),
                                lanes: vec![val],
                            })
                        }
                        _ => None,
                    },
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn local_slots_map(&self) -> &HashMap<usize, (StackSlot, JType)> {
        &self.local_map
    }

    fn lane_f32(&mut self, v: &JVal, idx: usize) -> Option<Value> {
        let lane = v.ty.scalar_lane()?;
        let raw = *v.lanes.get(idx)?;
        Some(convert_lane(&mut self.builder, raw, lane, Lane::F32))
    }

    fn lane_i32(&mut self, v: &JVal, idx: usize) -> Option<Value> {
        let lane = v.ty.scalar_lane()?;
        let raw = *v.lanes.get(idx)?;
        Some(convert_lane(&mut self.builder, raw, lane, Lane::S32))
    }

    fn coord_grads(
        &mut self,
        _arena: &Arena<Expression>,
        coord_h: Handle<Expression>,
        coord: &JVal,
    ) -> Option<[Value; 4]> {
        let site_idx = *self.deriv_by_operand.get(&coord_h.index())?;
        let loaded = self
            .deriv_loaded
            .get(site_idx)
            .map(|l| (l.x.clone(), l.y.clone()))?;
        let lane = coord.ty.scalar_lane()?;
        let zero_f = self.builder.ins().f32const(0.0);
        let grad = |tr: &mut Self, neighs: &[Value], i: usize| -> Value {
            match neighs.get(i) {
                Some(n) => {
                    let n = convert_lane(&mut tr.builder, *n, lane, Lane::F32);
                    let c = coord.lanes.get(i).copied().unwrap_or(zero_f);
                    let c = convert_lane(&mut tr.builder, c, lane, Lane::F32);
                    tr.builder.ins().fsub(n, c)
                }
                _ => zero_f,
            }
        };
        let dudx = grad(self, &loaded.0, 0);
        let dvdx = grad(self, &loaded.0, 1);
        let dudy = grad(self, &loaded.1, 0);
        let dvdy = grad(self, &loaded.1, 1);
        Some([dudx, dvdx, dudy, dvdy])
    }

    fn load_out_lanes(&mut self, out_addr: Value, ty: &JType) -> Vec<Value> {
        let mut lanes = Vec::with_capacity(ty.lane_count());
        for (i, lane) in ty.lane_kinds().iter().enumerate() {
            let raw = load_lane(&mut self.builder, out_addr, (i * 8) as u32, Lane::U64);
            let v = match lane {
                Lane::F32 => {
                    let t = self.builder.ins().ireduce(types::I32, raw);
                    self.builder.ins().bitcast(types::F32, MemFlags::new(), t)
                }
                Lane::F64 => self.builder.ins().bitcast(types::F64, MemFlags::new(), raw),
                Lane::S64 | Lane::U64 => raw,
                other => self.builder.ins().ireduce(other.crtype(), raw),
            };
            lanes.push(v);
        }
        lanes
    }

    fn call_tex_load(
        &mut self,
        tex_ptr: Value,
        x: Value,
        y: Value,
        z: Value,
        layer: Value,
        mip: Value,
        result_ty: &JType,
    ) -> Option<JVal> {
        let out_slot =
            self.builder
                .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                    cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                    32,
                    3,
                ));
        let out_addr = self.builder.ins().stack_addr(types::I64, out_slot, 0);
        let id = self.comp.libcalls["recwgpu_tex_load"];
        let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
        let _ = self
            .builder
            .ins()
            .call(f, &[tex_ptr, x, y, z, layer, mip, out_addr]);
        let lanes = self.load_out_lanes(out_addr, result_ty);
        Some(JVal {
            ty: result_ty.clone(),
            lanes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn call_tex_sample(
        &mut self,
        tex_ptr: Value,
        samp_ptr: Value,
        u: Value,
        v: Value,
        w: Value,
        layer: Value,
        lod: Value,
        mode: Value,
        grads: [Value; 4],
        bias: Value,
        clamp_v: Value,
        depth_ref: Value,
        has_dr: Value,
        result_ty: &JType,
    ) -> Option<JVal> {
        let out_slot =
            self.builder
                .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                    cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                    32,
                    3,
                ));
        let out_addr = self.builder.ins().stack_addr(types::I64, out_slot, 0);
        let id = self.comp.libcalls["recwgpu_tex_sample"];
        let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
        let _ = self.builder.ins().call(
            f,
            &[
                tex_ptr, samp_ptr, u, v, w, layer, lod, mode, grads[0], grads[1], grads[2],
                grads[3], bias, clamp_v, depth_ref, has_dr, out_addr,
            ],
        );
        let lanes = self.load_out_lanes(out_addr, result_ty);
        Some(JVal {
            ty: result_ty.clone(),
            lanes,
        })
    }

    fn access_value(&mut self, bv: JVal, idx: Value, static_index: Option<usize>) -> Option<JVal> {
        match &bv.ty {
            JType::Array(elem, n) => {
                let el = elem.lane_count();
                let chunks: Vec<Vec<Value>> = (0..*n as usize)
                    .map(|e| bv.lanes[e * el..(e + 1) * el].to_vec())
                    .collect();
                let kinds = elem.lane_kinds();
                let lanes = match static_index {
                    Some(i) => chunks.get(i)?.clone(),
                    None => self.select_chain(&chunks, idx, &kinds),
                };
                Some(JVal {
                    ty: (**elem).clone(),
                    lanes,
                })
            }
            JType::Vector(n, lane) => {
                let lanes = match static_index {
                    Some(i) => vec![*bv.lanes.get(i)?],
                    None => {
                        let chunks: Vec<Vec<Value>> =
                            (0..*n as usize).map(|i| vec![bv.lanes[i]]).collect();
                        self.select_chain(&chunks, idx, &[*lane])
                    }
                };
                Some(JVal {
                    ty: JType::Scalar(*lane),
                    lanes,
                })
            }
            JType::Matrix { cols, rows, lane } => {
                let rl = *rows as usize;
                let chunks: Vec<Vec<Value>> = (0..*cols as usize)
                    .map(|c| bv.lanes[c * rl..(c + 1) * rl].to_vec())
                    .collect();
                let kinds = vec![*lane; rl];
                let lanes = match static_index {
                    Some(i) => chunks.get(i)?.clone(),
                    None => self.select_chain(&chunks, idx, &kinds),
                };
                Some(JVal {
                    ty: JType::Vector(*rows, *lane),
                    lanes,
                })
            }
            JType::Scalar(lane) => Some(JVal {
                ty: JType::Scalar(*lane),
                lanes: vec![bv.lanes[0]],
            }),
            JType::Struct(members) => {
                let i = static_index?;
                let mut off = 0usize;
                for (mi, m) in members.iter().enumerate() {
                    if mi == i {
                        let n = m.lane_count();
                        return Some(JVal {
                            ty: m.clone(),
                            lanes: bv.lanes[off..off + n].to_vec(),
                        });
                    }
                    off += m.lane_count();
                }
                None
            }
            _ => None,
        }
    }

    fn eval_bitcast(&mut self, v: JVal, target_ty: JType) -> Option<JVal> {
        let from_kinds = v.ty.lane_kinds();
        let to_kinds = target_ty.lane_kinds();
        let from_bytes: usize = from_kinds
            .iter()
            .map(|l| (l.width_bits() / 8) as usize)
            .sum();
        let to_bytes: usize = to_kinds.iter().map(|l| (l.width_bits() / 8) as usize).sum();
        if from_bytes != to_bytes {
            return None;
        }
        let slot =
            self.builder
                .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                    cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                    (from_bytes.max(8)) as u32,
                    3,
                ));
        let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
        let mut off = 0u32;
        for (lane, val) in from_kinds.iter().zip(v.lanes.iter()) {
            let sz = (lane.width_bits() / 8) as u32;
            let stored = match lane {
                Lane::F32 => self
                    .builder
                    .ins()
                    .bitcast(types::I32, MemFlags::new(), *val),
                Lane::F64 => self
                    .builder
                    .ins()
                    .bitcast(types::I64, MemFlags::new(), *val),
                _ => *val,
            };
            let flags = MemFlags::new();
            let _ = self.builder.ins().store(flags, stored, addr, off as i32);
            off += sz;
        }
        let mut lanes = Vec::with_capacity(to_kinds.len());
        let mut off = 0u32;
        for lane in &to_kinds {
            let sz = (lane.width_bits() / 8) as u32;
            let flags = MemFlags::new();
            let raw = match lane {
                Lane::F64 | Lane::S64 | Lane::U64 => {
                    self.builder.ins().load(types::I64, flags, addr, off as i32)
                }
                Lane::S16 | Lane::U16 => {
                    self.builder.ins().load(types::I16, flags, addr, off as i32)
                }
                Lane::S8 | Lane::U8 => self.builder.ins().load(types::I8, flags, addr, off as i32),
                _ => self.builder.ins().load(types::I32, flags, addr, off as i32),
            };
            let val = match lane {
                Lane::F32 => self.builder.ins().bitcast(types::F32, MemFlags::new(), raw),
                Lane::F64 => self.builder.ins().bitcast(types::F64, MemFlags::new(), raw),
                _ => raw,
            };
            lanes.push(val);
            off += sz;
        }
        Some(JVal {
            ty: target_ty,
            lanes,
        })
    }

    fn abs_lane(&mut self, x: Value, lane: Lane) -> Value {
        if lane.is_float() {
            self.builder.ins().fabs(x)
        } else {
            let zero = lane_zero(&mut self.builder, lane);
            let neg = self.builder.ins().ineg(x);
            let cc = IntCC::SignedGreaterThanOrEqual;
            let c = self.builder.ins().icmp(cc, x, zero);
            self.builder.ins().select(c, x, neg)
        }
    }

    fn is_nan_inf_lane(&mut self, x: Value, lane: Lane, want_nan: bool) -> Value {
        let (bits, exp_mask, mant_mask): (Value, i64, i64) = match lane {
            Lane::F32 => {
                let b = self.builder.ins().bitcast(types::I32, MemFlags::new(), x);
                (b, 0x7f80_0000, 0x007f_ffff)
            }
            Lane::F64 => {
                let b = self.builder.ins().bitcast(types::I64, MemFlags::new(), x);
                (b, 0x7ff0_0000_0000_0000u64 as i64, 0x000f_ffff_ffff_ffff)
            }
            _ => return lane_zero(&mut self.builder, Lane::Bool),
        };
        let ty = lane.crtype();
        let em = self.builder.ins().iconst(ty, exp_mask);
        let banded = self.builder.ins().band(bits, em);
        let exp_eq = self.builder.ins().icmp(IntCC::Equal, banded, em);
        let mm = self.builder.ins().iconst(ty, mant_mask);
        let mb = self.builder.ins().band(bits, mm);
        let zero = self.builder.ins().iconst(ty, 0);
        let mant_ne = self.builder.ins().icmp(IntCC::NotEqual, mb, zero);
        let cond = if want_nan {
            self.builder.ins().band(exp_eq, mant_ne)
        } else {
            let mant_eq = self.builder.ins().icmp(IntCC::Equal, mb, zero);
            self.builder.ins().band(exp_eq, mant_eq)
        };
        make_bool(&mut self.builder, cond)
    }

    fn call_lib1_scalar(&mut self, name: &'static str, x: Value) -> Value {
        let id = self.comp.libcalls[name];
        let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
        let inst = self.builder.ins().call(f, &[x]);
        self.builder.func.dfg.first_result(inst)
    }

    fn call_lib1(&mut self, name: &'static str, x: Value) -> Value {
        if !self.batch || !self.builder.func.dfg.value_type(x).is_vector() {
            return self.call_lib1_scalar(name, x);
        }
        let ty = self.builder.func.dfg.value_type(x);
        let mut acc = self.zero_vec_of(ty);
        for px in 0..4u8 {
            let s = self.builder.ins().extractlane(x, px);
            let r = self.call_lib1_scalar(name, s);
            acc = self.builder.ins().insertlane(acc, r, px);
        }
        acc
    }

    fn call_lib2_scalar(&mut self, name: &'static str, x: Value, y: Value) -> Value {
        let id = self.comp.libcalls[name];
        let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
        let inst = self.builder.ins().call(f, &[x, y]);
        self.builder.func.dfg.first_result(inst)
    }

    fn call_lib2(&mut self, name: &'static str, x: Value, y: Value) -> Value {
        if !self.batch || !self.builder.func.dfg.value_type(x).is_vector() {
            return self.call_lib2_scalar(name, x, y);
        }
        let ty = self.builder.func.dfg.value_type(x);
        let mut acc = self.zero_vec_of(ty);
        for px in 0..4u8 {
            let xs = self.builder.ins().extractlane(x, px);
            let ys = self.builder.ins().extractlane(y, px);
            let r = self.call_lib2_scalar(name, xs, ys);
            acc = self.builder.ins().insertlane(acc, r, px);
        }
        acc
    }

    fn eval_binary(&mut self, op: naga::ir::BinaryOperator, a: JVal, b: JVal) -> Option<JVal> {
        use naga::ir::BinaryOperator::*;
        if op == Multiply {
            if let Some(r) = self.eval_mat_mul(&a, &b) {
                return Some(r);
            }
        }
        let a_lane = a.ty.scalar_lane()?;
        let b_lane = b.ty.scalar_lane()?;
        let out_ty = {
            let lt = a.ty.clone();
            let rt = b.ty.clone();
            if matches!(
                op,
                Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual
            ) {
                bool_shape(&lt, &rt)?
            } else if matches!(op, ShiftLeft | ShiftRight) {
                lt
            } else {
                result_shape(&lt, &rt)
            }
        };
        let n = out_ty.lane_count();
        let mut lanes = Vec::with_capacity(n);
        for i in 0..n {
            let x = if a.lanes.len() == 1 {
                a.lanes[0]
            } else {
                a.lanes[i]
            };
            let y = if b.lanes.len() == 1 {
                b.lanes[0]
            } else {
                b.lanes[i]
            };
            let v = self.binop_lane(op, a_lane, b_lane, x, y)?;
            lanes.push(v);
        }
        Some(JVal { ty: out_ty, lanes })
    }

    fn eval_mat_mul(&mut self, a: &JVal, b: &JVal) -> Option<JVal> {
        let (ac, ar, al) = match &a.ty {
            JType::Matrix { cols, rows, lane } => (*cols as usize, *rows as usize, *lane),
            _ => return None,
        };
        let mul_add = |tr: &mut Self, acc: Value, x: Value, y: Value| -> Value {
            let p = if al.is_float() {
                tr.builder.ins().fmul(x, y)
            } else {
                tr.builder.ins().imul(x, y)
            };
            if al.is_float() {
                tr.builder.ins().fadd(acc, p)
            } else {
                tr.builder.ins().iadd(acc, p)
            }
        };
        match &b.ty {
            JType::Matrix {
                cols: bc,
                rows: br,
                lane: bl,
            } if *br as usize == ac && *bl == al => {
                let (bc, br) = (*bc as usize, *br as usize);
                let mut lanes = Vec::with_capacity(bc * ar);
                for c in 0..bc {
                    for r in 0..ar {
                        let mut acc = lane_zero(&mut self.builder, al);
                        for k in 0..ac {
                            let p = mul_add(self, acc, a.lanes[c * ar + k], b.lanes[k * br + r]);
                            acc = p;
                        }
                        lanes.push(acc);
                    }
                }
                Some(JVal {
                    ty: JType::Matrix {
                        cols: bc as u8,
                        rows: ar as u8,
                        lane: al,
                    },
                    lanes,
                })
            }
            JType::Vector(n, bl) if *n as usize == ac && *bl == al => {
                let mut lanes = Vec::with_capacity(ar);
                for r in 0..ar {
                    let mut acc = lane_zero(&mut self.builder, al);
                    for c in 0..ac {
                        acc = mul_add(self, acc, a.lanes[c * ar + r], b.lanes[c]);
                    }
                    lanes.push(acc);
                }
                Some(JVal {
                    ty: JType::Vector(ar as u8, al),
                    lanes,
                })
            }
            _ => None,
        }
    }

    fn binop_lane(
        &mut self,
        op: naga::ir::BinaryOperator,
        a_lane: Lane,
        b_lane: Lane,
        x: Value,
        y: Value,
    ) -> Option<Value> {
        use naga::ir::BinaryOperator::*;
        let float_op = a_lane.is_float() || b_lane.is_float();
        Some(match op {
            Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual => {
                if a_lane.is_float() || b_lane.is_float() {
                    let xf = to_f64(&mut self.builder, x, a_lane);
                    let yf = to_f64(&mut self.builder, y, b_lane);
                    let cc = match op {
                        Equal => FloatCC::Equal,
                        NotEqual => FloatCC::NotEqual,
                        Less => FloatCC::LessThan,
                        LessEqual => FloatCC::LessThanOrEqual,
                        Greater => FloatCC::GreaterThan,
                        _ => FloatCC::GreaterThanOrEqual,
                    };
                    let c = self.builder.ins().fcmp(cc, xf, yf);
                    make_bool(&mut self.builder, c)
                } else if a_lane.is_unsigned_int()
                    || b_lane.is_unsigned_int()
                    || a_lane == Lane::Bool
                {
                    let cc = match op {
                        Equal => IntCC::Equal,
                        NotEqual => IntCC::NotEqual,
                        Less => IntCC::UnsignedLessThan,
                        LessEqual => IntCC::UnsignedLessThanOrEqual,
                        Greater => IntCC::UnsignedGreaterThan,
                        _ => IntCC::UnsignedGreaterThanOrEqual,
                    };
                    let y = if a_lane.crtype() != b_lane.crtype() {
                        convert_lane(&mut self.builder, y, b_lane, a_lane)
                    } else {
                        y
                    };
                    let c = self.builder.ins().icmp(cc, x, y);
                    make_bool(&mut self.builder, c)
                } else {
                    let cc = match op {
                        Equal => IntCC::Equal,
                        NotEqual => IntCC::NotEqual,
                        Less => IntCC::SignedLessThan,
                        LessEqual => IntCC::SignedLessThanOrEqual,
                        Greater => IntCC::SignedGreaterThan,
                        _ => IntCC::SignedGreaterThanOrEqual,
                    };
                    let y = if a_lane.crtype() != b_lane.crtype() {
                        convert_lane(&mut self.builder, y, b_lane, a_lane)
                    } else {
                        y
                    };
                    let c = self.builder.ins().icmp(cc, x, y);
                    make_bool(&mut self.builder, c)
                }
            }
            LogicalAnd | LogicalOr => {
                if a_lane == Lane::Bool || b_lane == Lane::Bool {
                    if op == LogicalAnd {
                        self.builder.ins().band(x, y)
                    } else {
                        self.builder.ins().bor(x, y)
                    }
                } else if op == LogicalAnd {
                    self.builder.ins().band(x, y)
                } else {
                    self.builder.ins().bor(x, y)
                }
            }
            And => self.builder.ins().band(x, y),
            InclusiveOr => self.builder.ins().bor(x, y),
            ExclusiveOr => self.builder.ins().bxor(x, y),
            ShiftLeft | ShiftRight => {
                let amount64 = convert_lane(&mut self.builder, y, b_lane, Lane::S64);
                let mask_bits = if a_lane.width_bits() >= 64 { 63 } else { 31 };
                let m = self.builder.ins().iconst(types::I64, mask_bits);
                let amt64 = self.builder.ins().band(amount64, m);
                let amt = if a_lane.crtype() == types::I64 {
                    amt64
                } else {
                    self.builder.ins().ireduce(a_lane.crtype(), amt64)
                };
                if op == ShiftLeft {
                    self.builder.ins().ishl(x, amt)
                } else if a_lane.is_signed_int() {
                    self.builder.ins().sshr(x, amt)
                } else {
                    self.builder.ins().ushr(x, amt)
                }
            }
            Add | Subtract | Multiply | Divide | Modulo => {
                if float_op {
                    let lane = if a_lane.is_float() { a_lane } else { b_lane };
                    let xf = convert_lane(&mut self.builder, x, a_lane, lane);
                    let yf = convert_lane(&mut self.builder, y, b_lane, lane);
                    match op {
                        Add => self.builder.ins().fadd(xf, yf),
                        Subtract => self.builder.ins().fsub(xf, yf),
                        Multiply => self.builder.ins().fmul(xf, yf),
                        Divide => self.builder.ins().fdiv(xf, yf),
                        _ => {
                            if lane == Lane::F32 {
                                self.call_lib2("fmodf", xf, yf)
                            } else {
                                self.call_lib2("fmod", xf, yf)
                            }
                        }
                    }
                } else {
                    let lane = a_lane;
                    let y = if a_lane.crtype() != b_lane.crtype() {
                        convert_lane(&mut self.builder, y, b_lane, a_lane)
                    } else {
                        y
                    };
                    match op {
                        Add => self.builder.ins().iadd(x, y),
                        Subtract => self.builder.ins().isub(x, y),
                        Multiply => self.builder.ins().imul(x, y),
                        Divide => {
                            let zero = lane_zero(&mut self.builder, lane);
                            let one = self.builder.ins().iconst(lane.crtype(), 1);
                            let is_zero = self.builder.ins().icmp(IntCC::Equal, y, zero);
                            let safe_y = self.builder.ins().select(is_zero, one, y);
                            let r = if lane.is_unsigned_int() {
                                self.builder.ins().udiv(x, safe_y)
                            } else {
                                self.builder.ins().sdiv(x, safe_y)
                            };
                            let r = self.builder.ins().select(is_zero, zero, r);
                            if lane.is_signed_int() {
                                let minv = self.builder.ins().iconst(lane.crtype(), i64::MIN);
                                let cmin = self.builder.ins().icmp(IntCC::Equal, x, minv);
                                let neg1 = self.builder.ins().iconst(lane.crtype(), -1);
                                let cneg = self.builder.ins().icmp(IntCC::Equal, y, neg1);
                                let both = self.builder.ins().band(cmin, cneg);
                                self.builder.ins().select(both, x, r)
                            } else {
                                r
                            }
                        }
                        _ => {
                            let zero = lane_zero(&mut self.builder, lane);
                            let one = self.builder.ins().iconst(lane.crtype(), 1);
                            let is_zero = self.builder.ins().icmp(IntCC::Equal, y, zero);
                            let safe_y = self.builder.ins().select(is_zero, one, y);
                            let r = if lane.is_unsigned_int() {
                                self.builder.ins().urem(x, safe_y)
                            } else {
                                self.builder.ins().srem(x, safe_y)
                            };
                            let r = self.builder.ins().select(is_zero, zero, r);
                            if lane.is_signed_int() {
                                let minv = self.builder.ins().iconst(lane.crtype(), i64::MIN);
                                let cmin = self.builder.ins().icmp(IntCC::Equal, x, minv);
                                let neg1 = self.builder.ins().iconst(lane.crtype(), -1);
                                let cneg = self.builder.ins().icmp(IntCC::Equal, y, neg1);
                                let both = self.builder.ins().band(cmin, cneg);
                                self.builder.ins().select(both, zero, r)
                            } else {
                                r
                            }
                        }
                    }
                }
            }
        })
    }
}

impl<'a, 'm> FnTranslator<'a, 'm> {
    fn f64_unary_lane(&mut self, name: &'static str, x: Value, from: Lane, to: Lane) -> Value {
        let xf = to_f64(&mut self.builder, x, from);
        let r = self.call_lib1(name, xf);
        from_f64(&mut self.builder, r, to)
    }

    fn eval_math(
        &mut self,
        fun: naga::ir::MathFunction,
        a: JVal,
        b: Option<JVal>,
        c: Option<JVal>,
        d: Option<JVal>,
        _arena: &Arena<Expression>,
        _h: Handle<Expression>,
    ) -> Option<JVal> {
        use naga::ir::MathFunction::*;
        let a_lane = a.ty.scalar_lane()?;
        match fun {
            Dot => {
                let bv = b?;
                let mut acc = lane_zero(&mut self.builder, a_lane);
                for (x, y) in a.lanes.iter().zip(bv.lanes.iter()) {
                    let p = if a_lane.is_float() {
                        self.builder.ins().fmul(*x, *y)
                    } else {
                        self.builder.ins().imul(*x, *y)
                    };
                    acc = if a_lane.is_float() {
                        self.builder.ins().fadd(acc, p)
                    } else {
                        self.builder.ins().iadd(acc, p)
                    };
                }
                Some(JVal {
                    ty: JType::Scalar(a_lane),
                    lanes: vec![acc],
                })
            }
            Cross => {
                let bv = b?;
                let pad = |tr: &mut Self, v: &JVal| -> Vec<Value> {
                    let mut l = v.lanes.clone();
                    while l.len() < 3 {
                        l.push(lane_zero(&mut tr.builder, a_lane));
                    }
                    l
                };
                let x = pad(self, &a);
                let y = pad(self, &bv);
                let sub_mul = |tr: &mut Self, x1: Value, y1: Value, x2: Value, y2: Value| {
                    let p1 = if a_lane.is_float() {
                        tr.builder.ins().fmul(x1, y1)
                    } else {
                        tr.builder.ins().imul(x1, y1)
                    };
                    let p2 = if a_lane.is_float() {
                        tr.builder.ins().fmul(x2, y2)
                    } else {
                        tr.builder.ins().imul(x2, y2)
                    };
                    if a_lane.is_float() {
                        tr.builder.ins().fsub(p1, p2)
                    } else {
                        tr.builder.ins().isub(p1, p2)
                    }
                };
                let lanes = vec![
                    sub_mul(self, x[1], y[2], x[2], y[1]),
                    sub_mul(self, x[2], y[0], x[0], y[2]),
                    sub_mul(self, x[0], y[1], x[1], y[0]),
                ];
                Some(JVal {
                    ty: JType::Vector(3, a_lane),
                    lanes,
                })
            }
            Length => {
                let mut acc = self.builder.ins().f64const(0.0);
                for x in &a.lanes {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let p = self.builder.ins().fmul(xf, xf);
                    acc = self.builder.ins().fadd(acc, p);
                }
                let r = self.builder.ins().sqrt(acc);
                let out = from_f64(&mut self.builder, r, a_lane);
                Some(JVal {
                    ty: JType::Scalar(a_lane),
                    lanes: vec![out],
                })
            }
            Distance => {
                let bv = b?;
                let mut acc = self.builder.ins().f64const(0.0);
                for (x, y) in a.lanes.iter().zip(bv.lanes.iter()) {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let yf = to_f64(&mut self.builder, *y, a_lane);
                    let d = self.builder.ins().fsub(xf, yf);
                    let p = self.builder.ins().fmul(d, d);
                    acc = self.builder.ins().fadd(acc, p);
                }
                let r = self.builder.ins().sqrt(acc);
                let out = from_f64(&mut self.builder, r, a_lane);
                Some(JVal {
                    ty: JType::Scalar(a_lane),
                    lanes: vec![out],
                })
            }
            Normalize => {
                let mut acc = self.builder.ins().f64const(0.0);
                for x in &a.lanes {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let p = self.builder.ins().fmul(xf, xf);
                    acc = self.builder.ins().fadd(acc, p);
                }
                let len = self.builder.ins().sqrt(acc);
                let zero = self.builder.ins().f64const(0.0);
                let is_zero = self.builder.ins().fcmp(FloatCC::Equal, len, zero);
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let q = self.builder.ins().fdiv(xf, len);
                        let conv = from_f64(&mut self.builder, q, a_lane);
                        self.builder.ins().select(is_zero, *x, conv)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            FaceForward => {
                let bv = b?;
                let mut ni = self.builder.ins().f64const(0.0);
                for (x, y) in a.lanes.iter().zip(bv.lanes.iter()) {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let yf = to_f64(&mut self.builder, *y, a_lane);
                    let p = self.builder.ins().fmul(xf, yf);
                    ni = self.builder.ins().fadd(ni, p);
                }
                let zero = self.builder.ins().f64const(0.0);
                let neg = self.builder.ins().fcmp(FloatCC::LessThan, ni, zero);
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let nf = self.builder.ins().fneg(xf);
                        let conv = from_f64(&mut self.builder, nf, a_lane);
                        self.builder.ins().select(neg, *x, conv)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Reflect => {
                let bv = b?;
                let mut dot = self.builder.ins().f64const(0.0);
                for (x, y) in a.lanes.iter().zip(bv.lanes.iter()) {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let yf = to_f64(&mut self.builder, *y, a_lane);
                    let p = self.builder.ins().fmul(xf, yf);
                    dot = self.builder.ins().fadd(dot, p);
                }
                let two = self.builder.ins().f64const(2.0);
                let td = self.builder.ins().fmul(two, dot);
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(x, y)| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let yf = to_f64(&mut self.builder, *y, a_lane);
                        let t = self.builder.ins().fmul(td, yf);
                        let r = self.builder.ins().fsub(xf, t);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Refract => {
                let bv = b?;
                let cv = c?;
                let eta = to_f64(&mut self.builder, cv.lanes[0], cv.ty.scalar_lane()?);
                let mut dot = self.builder.ins().f64const(0.0);
                for (x, y) in a.lanes.iter().zip(bv.lanes.iter()) {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let yf = to_f64(&mut self.builder, *y, a_lane);
                    let p = self.builder.ins().fmul(xf, yf);
                    dot = self.builder.ins().fadd(dot, p);
                }
                let one = self.builder.ins().f64const(1.0);
                let dd = self.builder.ins().fmul(dot, dot);
                let ee = self.builder.ins().fmul(eta, eta);
                let inner = self.builder.ins().fsub(one, dd);
                let prod = self.builder.ins().fmul(ee, inner);
                let k = self.builder.ins().fsub(one, prod);
                let zero = self.builder.ins().f64const(0.0);
                let k_neg = self.builder.ins().fcmp(FloatCC::LessThan, k, zero);
                let sqrt_k = self.builder.ins().sqrt(k);
                let ed = self.builder.ins().fmul(eta, dot);
                let f = self.builder.ins().fadd(ed, sqrt_k);
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(x, y)| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let yf = to_f64(&mut self.builder, *y, a_lane);
                        let t1 = self.builder.ins().fmul(eta, xf);
                        let t2 = self.builder.ins().fmul(f, yf);
                        let r = self.builder.ins().fsub(t1, t2);
                        let conv = from_f64(&mut self.builder, r, a_lane);
                        let z = lane_zero(&mut self.builder, a_lane);
                        self.builder.ins().select(k_neg, z, conv)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Outer => {
                let bv = b?;
                let mut lanes = Vec::with_capacity(a.lanes.len() * bv.lanes.len());
                for x in &a.lanes {
                    for y in &bv.lanes {
                        let p = if a_lane.is_float() {
                            self.builder.ins().fmul(*x, *y)
                        } else {
                            self.builder.ins().imul(*x, *y)
                        };
                        lanes.push(p);
                    }
                }
                let cols = bv.lanes.len() as u8;
                let rows = a.lanes.len() as u8;
                Some(JVal {
                    ty: JType::Matrix {
                        cols,
                        rows,
                        lane: a_lane,
                    },
                    lanes,
                })
            }
            Transpose => match &a.ty {
                JType::Matrix { cols, rows, lane } => {
                    let (c, r, l) = (*cols as usize, *rows as usize, *lane);
                    let mut lanes = vec![lane_zero(&mut self.builder, l); c * r];
                    for cc in 0..c {
                        for rr in 0..r {
                            lanes[rr * c + cc] = a.lanes[cc * r + rr];
                        }
                    }
                    Some(JVal {
                        ty: JType::Matrix {
                            cols: r as u8,
                            rows: c as u8,
                            lane: l,
                        },
                        lanes,
                    })
                }
                _ => Some(a),
            },
            Determinant | Inverse | Dot4I8Packed | Dot4U8Packed => None,
            Modf => {
                let mut first = Vec::with_capacity(a.lanes.len());
                let mut second = Vec::with_capacity(a.lanes.len());
                for x in &a.lanes {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let tr = self.call_lib1("trunc", xf);
                    let fr = self.builder.ins().fsub(xf, tr);
                    first.push(from_f64(&mut self.builder, fr, a_lane));
                    second.push(from_f64(&mut self.builder, tr, a_lane));
                }
                let mut lanes = first;
                lanes.extend(second);
                Some(JVal {
                    ty: JType::Struct(vec![a.ty.clone(), a.ty.clone()]),
                    lanes,
                })
            }
            Frexp => {
                let mut first = Vec::with_capacity(a.lanes.len());
                let mut second = Vec::with_capacity(a.lanes.len());
                for x in &a.lanes {
                    let xf = to_f64(&mut self.builder, *x, a_lane);
                    let bits = self.builder.ins().bitcast(types::I64, MemFlags::new(), xf);
                    let shifted = self.builder.ins().ushr_imm(bits, 52);
                    let mask = self.builder.ins().iconst(types::I64, 0x7ff);
                    let expfield = self.builder.ins().band(shifted, mask);
                    let base1022 = self.builder.ins().iconst(types::I64, 1022);
                    let exp64 = self.builder.ins().isub(expfield, base1022);
                    let exp32 = self.builder.ins().ireduce(types::I32, exp64);
                    let neg_exp = self.builder.ins().ineg(exp32);
                    let frac = self.call_lib2_i32("ldexp", xf, neg_exp);
                    let special = {
                        let zero = self.builder.ins().f64const(0.0);
                        let is_zero = self.builder.ins().fcmp(FloatCC::Equal, xf, zero);
                        let maxexp = self.builder.ins().iconst(types::I64, 0x7ff);
                        let is_nonfinite = self.builder.ins().icmp(IntCC::Equal, expfield, maxexp);
                        self.builder.ins().bor(is_zero, is_nonfinite)
                    };
                    let frac = self.builder.ins().select(special, xf, frac);
                    let z32 = zero_i32(&mut self.builder);
                    let exp_out = self.builder.ins().select(special, z32, exp32);
                    first.push(from_f64(&mut self.builder, frac, a_lane));
                    second.push(exp_out);
                }
                let mut lanes = first;
                lanes.extend(second);
                Some(JVal {
                    ty: JType::Struct(vec![a.ty.clone(), shape_with_lane(&a.ty, Lane::S32)]),
                    lanes,
                })
            }
            Pack4x8snorm | Pack4x8unorm | Pack2x16snorm | Pack2x16unorm | Pack2x16float
            | Pack4xI8 | Pack4xU8 | Pack4xI8Clamp | Pack4xU8Clamp => self.eval_pack(fun, &a),
            Unpack4x8snorm | Unpack4x8unorm | Unpack2x16snorm | Unpack2x16unorm
            | Unpack2x16float | Unpack4xI8 | Unpack4xU8 => self.eval_unpack(fun, &a),
            QuantizeToF16 => {
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = convert_lane(&mut self.builder, *x, a_lane, Lane::F32);
                        let r = self.call_lib1("recwgpu_half_roundtrip", xf);
                        convert_lane(&mut self.builder, r, Lane::F32, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            ExtractBits => {
                let off_v = b.as_ref().map(|v| v.lanes[0]);
                let cnt_v = c.as_ref().map(|v| v.lanes[0]);
                let off_lane = b.as_ref().map(|v| v.ty.scalar_lane()).flatten()?;
                let cnt_lane = c.as_ref().map(|v| v.ty.scalar_lane()).flatten()?;
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let bits = self.to_bits64(*x, a_lane);
                        let off64 = off_v
                            .map(|o| self.to_bits64(o, off_lane))
                            .unwrap_or_else(|| self.builder.ins().iconst(types::I64, 0));
                        let cnt64 = cnt_v
                            .map(|o| self.to_bits64(o, cnt_lane))
                            .unwrap_or_else(|| self.builder.ins().iconst(types::I64, 32));
                        self.extract_bits_lane(bits, off64, cnt64, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            InsertBits => {
                let bv = b?;
                let cv = c?;
                let dv = d?;
                let off_lane = cv.ty.scalar_lane()?;
                let cnt_lane = dv.ty.scalar_lane()?;
                let off64 = self.to_bits64(cv.lanes[0], off_lane);
                let cnt64 = self.to_bits64(dv.lanes[0], cnt_lane);
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(base_v, ins_v)| {
                        let base_bits = self.to_bits64(*base_v, a_lane);
                        let ins_bits =
                            self.to_bits64(*ins_v, bv.ty.scalar_lane().unwrap_or(Lane::U32));
                        let m63 = self.builder.ins().iconst(types::I64, 63);
                        let off = self.builder.ins().band(off64, m63);
                        let c64v = self.builder.ins().iconst(types::I64, 64);
                        let cnt_capped = self.builder.ins().umin(cnt64, c64v);
                        let one = self.builder.ins().iconst(types::I64, 1);
                        let sh = self.builder.ins().ishl(one, cnt_capped);
                        let minus1 = self.builder.ins().iconst(types::I64, -1);
                        let mask0 = self.builder.ins().isub(sh, minus1);
                        let c64v = self.builder.ins().iconst(types::I64, 64);
                        let is64 =
                            self.builder
                                .ins()
                                .icmp(IntCC::SignedGreaterThanOrEqual, cnt64, c64v);
                        let mask_base = self.builder.ins().select(is64, minus1, mask0);
                        let mask = self.builder.ins().ishl(mask_base, off);
                        let not_mask = self.builder.ins().bnot(mask);
                        let kept = self.builder.ins().band(base_bits, not_mask);
                        let shifted = self.builder.ins().ishl(ins_bits, off);
                        let ins_masked = self.builder.ins().band(shifted, mask);
                        let joined = self.builder.ins().bor(kept, ins_masked);
                        self.from_bits64(joined, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            _ => self.eval_math_scalar(fun, a, b, c),
        }
    }

    fn to_bits64(&mut self, v: Value, lane: Lane) -> Value {
        match lane {
            Lane::F32 => {
                let i = self.builder.ins().bitcast(types::I32, MemFlags::new(), v);
                self.builder.ins().uextend(types::I64, i)
            }
            Lane::F64 => self.builder.ins().bitcast(types::I64, MemFlags::new(), v),
            Lane::S8 | Lane::S16 | Lane::S32 => self.builder.ins().sextend(types::I64, v),
            Lane::S64 => v,
            Lane::U8 | Lane::U16 | Lane::U32 => self.builder.ins().uextend(types::I64, v),
            Lane::U64 => v,
            Lane::Bool => self.builder.ins().uextend(types::I64, v),
        }
    }

    fn from_bits64(&mut self, v: Value, lane: Lane) -> Value {
        match lane {
            Lane::F32 => {
                let i = self.builder.ins().ireduce(types::I32, v);
                self.builder.ins().bitcast(types::F32, MemFlags::new(), i)
            }
            Lane::F64 => self.builder.ins().bitcast(types::F64, MemFlags::new(), v),
            Lane::S64 | Lane::U64 => v,
            _ => self.builder.ins().ireduce(lane.crtype(), v),
        }
    }

    fn extract_bits_lane(&mut self, bits: Value, off64: Value, cnt64: Value, lane: Lane) -> Value {
        let m63 = self.builder.ins().iconst(types::I64, 63);
        let off = self.builder.ins().band(off64, m63);
        let c64v = self.builder.ins().iconst(types::I64, 64);
        let cnt_capped = self.builder.ins().umin(cnt64, c64v);
        let shifted = self.builder.ins().ushr(bits, off);
        let mask = {
            let one = self.builder.ins().iconst(types::I64, 1);
            let sh = self.builder.ins().ishl(one, cnt_capped);
            let minus1 = self.builder.ins().iconst(types::I64, -1);
            self.builder.ins().isub(sh, minus1)
        };
        let mask = {
            let c64 = self.builder.ins().iconst(types::I64, 64);
            let is64 = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, cnt64, c64);
            let all_ones = self.builder.ins().iconst(types::I64, -1);
            self.builder.ins().select(is64, all_ones, mask)
        };
        let r = self.builder.ins().band(shifted, mask);
        if lane.is_signed_int() {
            let sixtyfour = self.builder.ins().iconst(types::I64, 64);
            let shift_amt = self.builder.ins().isub(sixtyfour, cnt_capped);
            let left = self.builder.ins().ishl(r, shift_amt);
            let signed = self.builder.ins().sshr(left, shift_amt);
            let c64 = self.builder.ins().iconst(types::I64, 64);
            let lt64 = self.builder.ins().icmp(IntCC::SignedLessThan, cnt64, c64);
            let one64 = self.builder.ins().iconst(types::I64, 1);
            let sign_bit_pos = self.builder.ins().isub(cnt_capped, one64);
            let one64b = self.builder.ins().iconst(types::I64, 1);
            let sb = self.builder.ins().ishl(one64b, sign_bit_pos);
            let banded = self.builder.ins().band(r, sb);
            let zero = self.builder.ins().iconst(types::I64, 0);
            let has_sign = self.builder.ins().icmp(IntCC::NotEqual, banded, zero);
            let cond = self.builder.ins().band(lt64, has_sign);
            let chosen = self.builder.ins().select(cond, signed, r);
            self.from_bits64(chosen, lane)
        } else {
            self.from_bits64(r, lane)
        }
    }

    fn eval_pack(&mut self, fun: naga::ir::MathFunction, a: &JVal) -> Option<JVal> {
        use naga::ir::MathFunction::*;
        let a_lane = a.ty.scalar_lane()?;
        let get_f64 = |tr: &mut Self, i: usize| -> Value {
            match a.lanes.get(i) {
                Some(v) => to_f64(&mut tr.builder, *v, a_lane),
                None => tr.builder.ins().f64const(0.0),
            }
        };
        let mut acc = self.builder.ins().iconst(types::I32, 0);
        let pack_lane = |tr: &mut Self, acc: Value, byte_val: Value, shift: u32| -> Value {
            let ext = if tr.builder.func.dfg.value_type(byte_val) == types::I32 {
                byte_val
            } else {
                tr.builder.ins().uextend(types::I32, byte_val)
            };
            let sh = if shift == 0 {
                ext
            } else {
                tr.builder.ins().ishl_imm(ext, shift as i64)
            };
            tr.builder.ins().bor(acc, sh)
        };
        let result_ty = if matches!(fun, Pack4xI8 | Pack4xI8Clamp) {
            JType::Scalar(Lane::S32)
        } else {
            JType::Scalar(Lane::U32)
        };
        if fun == Pack2x16float {
            for i in 0..2 {
                let xf = get_f64(self, i);
                let f32v = from_f64(&mut self.builder, xf, Lane::F32);
                let id = self.comp.libcalls["recwgpu_f32_to_half_bits"];
                let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
                let inst = self.builder.ins().call(f, &[f32v]);
                let bits = self.builder.func.dfg.first_result(inst);
                acc = pack_lane(self, acc, bits, (i * 16) as u32);
            }
            return Some(JVal {
                ty: result_ty,
                lanes: vec![acc],
            });
        }
        if !matches!(
            fun,
            Pack4x8snorm
                | Pack4x8unorm
                | Pack2x16snorm
                | Pack2x16unorm
                | Pack4xI8
                | Pack4xI8Clamp
                | Pack4xU8
                | Pack4xU8Clamp
        ) {
            return None;
        }
        let n = if matches!(fun, Pack2x16snorm | Pack2x16unorm) {
            2
        } else {
            4
        };
        let is_float_pack = matches!(
            fun,
            Pack4x8snorm | Pack4x8unorm | Pack2x16snorm | Pack2x16unorm
        );
        for i in 0..n {
            let byte_val = if is_float_pack {
                let (lo, hi, scale) = match fun {
                    Pack4x8snorm => (-1.0f64, 1.0f64, 127.0f64),
                    Pack4x8unorm => (0.0, 1.0, 255.0),
                    Pack2x16snorm => (-1.0, 1.0, 32767.0),
                    _ => (0.0, 1.0, 65535.0),
                };
                let lo_v = self.builder.ins().f64const(lo);
                let hi_v = self.builder.ins().f64const(hi);
                let x = get_f64(self, i);
                let inner_clamped = self.builder.ins().fmin(hi_v, x);
                let clamped = self.builder.ins().fmax(lo_v, inner_clamped);
                let scale_v = self.builder.ins().f64const(scale);
                let scaled = self.builder.ins().fmul(clamped, scale_v);
                let rounded = self.call_lib1("round", scaled);
                if n == 4 {
                    self.builder.ins().fcvt_to_sint_sat(types::I8, rounded)
                } else {
                    self.builder.ins().fcvt_to_sint_sat(types::I16, rounded)
                }
            } else {
                let v64 = match a.lanes.get(i) {
                    Some(v) => convert_lane(&mut self.builder, *v, a_lane, Lane::S64),
                    None => self.builder.ins().iconst(types::I64, 0),
                };
                if matches!(fun, Pack4xI8 | Pack4xI8Clamp) {
                    let lo = self.builder.ins().iconst(types::I64, -128);
                    let hi = self.builder.ins().iconst(types::I64, 127);
                    let cmax = self.builder.ins().smax(v64, lo);
                    let c = self.builder.ins().smin(cmax, hi);
                    self.builder.ins().ireduce(types::I8, c)
                } else {
                    let hi = self.builder.ins().iconst(types::I64, 255);
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let cmin = self.builder.ins().umax(v64, zero);
                    let c = self.builder.ins().umin(cmin, hi);
                    self.builder.ins().ireduce(types::I8, c)
                }
            };
            let shift = (i * if n == 4 { 8 } else { 16 }) as u32;
            acc = pack_lane(self, acc, byte_val, shift);
        }
        Some(JVal {
            ty: result_ty,
            lanes: vec![acc],
        })
    }

    fn eval_unpack(&mut self, fun: naga::ir::MathFunction, a: &JVal) -> Option<JVal> {
        use naga::ir::MathFunction::*;
        let a_lane = a.ty.scalar_lane()?;
        let u = self.to_bits64(a.lanes[0], a_lane);
        let u32v = self.builder.ins().ireduce(types::I32, u);
        let extract = |tr: &mut Self, shift: u32, ty: Type| -> Value {
            let shifted = if shift == 0 {
                u32v
            } else {
                tr.builder.ins().ushr_imm(u32v, shift as i64)
            };
            tr.builder.ins().ireduce(ty, shifted)
        };
        let lanes: Vec<Value> = match fun {
            Unpack4x8snorm => (0..4)
                .map(|i| {
                    let b = extract(self, (i * 8) as u32, types::I8);
                    let f = self.builder.ins().fcvt_from_sint(types::F32, b);
                    {
                        let kc = self.builder.ins().f32const(127.0);
                        self.builder.ins().fdiv(f, kc)
                    }
                })
                .collect(),
            Unpack4x8unorm => (0..4)
                .map(|i| {
                    let b = extract(self, (i * 8) as u32, types::I8);
                    let f = self.builder.ins().fcvt_from_uint(types::F32, b);
                    {
                        let kc = self.builder.ins().f32const(255.0);
                        self.builder.ins().fdiv(f, kc)
                    }
                })
                .collect(),
            Unpack2x16snorm => (0..2)
                .map(|i| {
                    let b = extract(self, (i * 16) as u32, types::I16);
                    let f = self.builder.ins().fcvt_from_sint(types::F32, b);
                    {
                        let kc = self.builder.ins().f32const(32767.0);
                        self.builder.ins().fdiv(f, kc)
                    }
                })
                .collect(),
            Unpack2x16unorm => (0..2)
                .map(|i| {
                    let b = extract(self, (i * 16) as u32, types::I16);
                    let f = self.builder.ins().fcvt_from_uint(types::F32, b);
                    {
                        let kc = self.builder.ins().f32const(65535.0);
                        self.builder.ins().fdiv(f, kc)
                    }
                })
                .collect(),
            Unpack2x16float => (0..2)
                .map(|i| {
                    let b = extract(self, (i * 16) as u32, types::I16);
                    let ext = self.builder.ins().uextend(types::I32, b);
                    let id = self.comp.libcalls["recwgpu_half_to_f32"];
                    let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
                    let inst = self.builder.ins().call(f, &[ext]);
                    self.builder.func.dfg.first_result(inst)
                })
                .collect(),
            Unpack4xI8 => (0..4)
                .map(|i| {
                    let b = extract(self, (i * 8) as u32, types::I8);
                    self.builder.ins().sextend(types::I32, b)
                })
                .collect(),
            Unpack4xU8 => (0..4)
                .map(|i| {
                    let b = extract(self, (i * 8) as u32, types::I8);
                    self.builder.ins().uextend(types::I32, b)
                })
                .collect(),
            _ => return None,
        };
        let ty = match fun {
            Unpack4x8snorm | Unpack4x8unorm => JType::Vector(4, Lane::F32),
            Unpack2x16snorm | Unpack2x16unorm | Unpack2x16float => JType::Vector(2, Lane::F32),
            Unpack4xI8 => JType::Vector(4, Lane::S32),
            _ => JType::Vector(4, Lane::U32),
        };
        Some(JVal { ty, lanes })
    }

    fn eval_math_scalar(
        &mut self,
        fun: naga::ir::MathFunction,
        a: JVal,
        b: Option<JVal>,
        c: Option<JVal>,
    ) -> Option<JVal> {
        use naga::ir::MathFunction::*;
        let a_lane = a.ty.scalar_lane()?;
        match fun {
            Min | Max => {
                let bv = b?;
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(x, y)| {
                        if a_lane.is_float() {
                            let xf = to_f64(&mut self.builder, *x, a_lane);
                            let yf = to_f64(&mut self.builder, *y, a_lane);
                            let r = if fun == Min {
                                self.builder.ins().fmin(xf, yf)
                            } else {
                                self.builder.ins().fmax(xf, yf)
                            };
                            from_f64(&mut self.builder, r, a_lane)
                        } else if a_lane.is_unsigned_int() {
                            let cc = if fun == Min {
                                IntCC::UnsignedLessThan
                            } else {
                                IntCC::UnsignedGreaterThan
                            };
                            let cond = self.builder.ins().icmp(cc, *x, *y);
                            self.builder.ins().select(cond, *x, *y)
                        } else {
                            let cc = if fun == Min {
                                IntCC::SignedLessThan
                            } else {
                                IntCC::SignedGreaterThan
                            };
                            let cond = self.builder.ins().icmp(cc, *x, *y);
                            self.builder.ins().select(cond, *x, *y)
                        }
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Pow => {
                let bv = b?;
                let b_lane = bv.ty.scalar_lane()?;
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(x, y)| {
                        if a_lane == Lane::F32 {
                            let yf = convert_lane(&mut self.builder, *y, b_lane, Lane::F32);
                            self.call_lib2("powf", *x, yf)
                        } else {
                            let xf = to_f64(&mut self.builder, *x, a_lane);
                            let yf = to_f64(&mut self.builder, *y, b_lane);
                            let r = self.call_lib2("pow", xf, yf);
                            from_f64(&mut self.builder, r, a_lane)
                        }
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Atan2 => {
                let bv = b?;
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(x, y)| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let yf = to_f64(&mut self.builder, *y, a_lane);
                        let r = self.call_lib2("atan2", xf, yf);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Step => {
                let bv = b?;
                if !a_lane.is_float() {
                    return None;
                }
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(x, y)| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let yf = to_f64(&mut self.builder, *y, a_lane);
                        let cond = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, yf, xf);
                        let one = self.builder.ins().f64const(1.0);
                        let zero = self.builder.ins().f64const(0.0);
                        let r = self.builder.ins().select(cond, one, zero);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Ldexp => {
                let bv = b?;
                let b_lane = bv.ty.scalar_lane()?;
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .map(|(x, y)| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let e = convert_lane(&mut self.builder, *y, b_lane, Lane::S32);
                        let r = self.call_lib2_i32("ldexp", xf, e);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Clamp => {
                let bv = b?;
                let cv = c?;
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .zip(cv.lanes.iter())
                    .map(|((x, lo), hi)| {
                        if a_lane.is_float() {
                            let xf = to_f64(&mut self.builder, *x, a_lane);
                            let lof = to_f64(&mut self.builder, *lo, a_lane);
                            let hif = to_f64(&mut self.builder, *hi, a_lane);
                            let mx = self.builder.ins().fmax(lof, xf);
                            let r = self.builder.ins().fmin(hif, mx);
                            from_f64(&mut self.builder, r, a_lane)
                        } else if a_lane.is_unsigned_int() {
                            let c1 = self.builder.ins().icmp(IntCC::UnsignedLessThan, *x, *lo);
                            let t = self.builder.ins().select(c1, *lo, *x);
                            let c2 = self.builder.ins().icmp(IntCC::UnsignedGreaterThan, t, *hi);
                            self.builder.ins().select(c2, *hi, t)
                        } else {
                            let c1 = self.builder.ins().icmp(IntCC::SignedLessThan, *x, *lo);
                            let t = self.builder.ins().select(c1, *lo, *x);
                            let c2 = self.builder.ins().icmp(IntCC::SignedGreaterThan, t, *hi);
                            self.builder.ins().select(c2, *hi, t)
                        }
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Mix => {
                let bv = b?;
                let cv = c?;
                if !a_lane.is_float() {
                    return None;
                }
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .enumerate()
                    .map(|(i, (x, y))| {
                        let z = cv.lanes[i % cv.lanes.len().max(1)];
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let yf = to_f64(&mut self.builder, *y, a_lane);
                        let zf = to_f64(
                            &mut self.builder,
                            z,
                            cv.ty.scalar_lane().unwrap_or(Lane::F32),
                        );
                        let one = self.builder.ins().f64const(1.0);
                        let omz = self.builder.ins().fsub(one, zf);
                        let p1 = self.builder.ins().fmul(xf, omz);
                        let p2 = self.builder.ins().fmul(yf, zf);
                        let r = self.builder.ins().fadd(p1, p2);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Fma => {
                let bv = b?;
                let cv = c?;
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .zip(cv.lanes.iter())
                    .map(|((x, y), z)| {
                        if a_lane.is_float() {
                            let p = self.builder.ins().fmul(*x, *y);
                            self.builder.ins().fadd(p, *z)
                        } else {
                            let p = self.builder.ins().imul(*x, *y);
                            self.builder.ins().iadd(p, *z)
                        }
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            SmoothStep => {
                let bv = b?;
                let cv = c?;
                if !a_lane.is_float() {
                    return None;
                }
                let lanes = a
                    .lanes
                    .iter()
                    .zip(bv.lanes.iter())
                    .zip(cv.lanes.iter())
                    .map(|((e0v, e1v), tv)| {
                        let e0 = to_f64(&mut self.builder, *e0v, a_lane);
                        let e1 = to_f64(&mut self.builder, *e1v, bvTY(&bv));
                        let t = to_f64(
                            &mut self.builder,
                            *tv,
                            cv.ty.scalar_lane().unwrap_or(Lane::F32),
                        );
                        let denom = self.builder.ins().fsub(e1, e0);
                        let numer = self.builder.ins().fsub(t, e0);
                        let q = self.builder.ins().fdiv(numer, denom);
                        let zero = self.builder.ins().f64const(0.0);
                        let one = self.builder.ins().f64const(1.0);
                        let c_lo = self.builder.ins().fcmp(FloatCC::LessThan, q, zero);
                        let c_hi = self.builder.ins().fcmp(FloatCC::GreaterThan, q, one);
                        let t1 = self.builder.ins().select(c_lo, zero, q);
                        let tt = self.builder.ins().select(c_hi, one, t1);
                        let two = self.builder.ins().f64const(2.0);
                        let three = self.builder.ins().f64const(3.0);
                        let prod2 = self.builder.ins().fmul(two, tt);
                        let inner = self.builder.ins().fsub(three, prod2);
                        let sq = self.builder.ins().fmul(tt, tt);
                        let r = self.builder.ins().fmul(sq, inner);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Abs => {
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let r = self.builder.ins().fabs(xf);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Saturate => {
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let zero = self.builder.ins().f64const(0.0);
                        let one = self.builder.ins().f64const(1.0);
                        let c_lo = self.builder.ins().fcmp(FloatCC::LessThan, xf, zero);
                        let c_hi = self.builder.ins().fcmp(FloatCC::GreaterThan, xf, one);
                        let t = self.builder.ins().select(c_lo, zero, xf);
                        let r = self.builder.ins().select(c_hi, one, t);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Sign => {
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        if a_lane.is_float() {
                            let xf = to_f64(&mut self.builder, *x, a_lane);
                            let bits = self.builder.ins().bitcast(types::I64, MemFlags::new(), xf);
                            let sign = self.builder.ins().ushr_imm(bits, 63);
                            let one = self.builder.ins().f64const(1.0);
                            let neg_one = self.builder.ins().f64const(-1.0);
                            let by_sign = self.builder.ins().select(sign, neg_one, one);
                            let isnan_c = self.is_nan_inf_lane(*x, a_lane, true);
                            let isnan_i8 = bool_i8(&mut self.builder, isnan_c);
                            let r = self.builder.ins().select(isnan_i8, xf, by_sign);
                            from_f64(&mut self.builder, r, a_lane)
                        } else {
                            let zero = lane_zero(&mut self.builder, a_lane);
                            let gt = self.builder.ins().icmp(IntCC::SignedGreaterThan, *x, zero);
                            let lt = self.builder.ins().icmp(IntCC::SignedLessThan, *x, zero);
                            let one = self.builder.ins().iconst(types::I32, 1);
                            let neg_one = self.builder.ins().iconst(types::I32, -1);
                            let zero32 = self.builder.ins().iconst(types::I32, 0);
                            let v1 = self.builder.ins().select(gt, one, zero32);
                            let v = self.builder.ins().select(lt, neg_one, v1);
                            convert_lane(&mut self.builder, v, Lane::S32, a_lane)
                        }
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            CountTrailingZeros | CountLeadingZeros | CountOneBits | ReverseBits
            | FirstTrailingBit | FirstLeadingBit => {
                if !(a_lane.is_signed_int() || a_lane.is_unsigned_int()) {
                    return None;
                }
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let bits64 = self.to_bits64(*x, a_lane);
                        let r: Value = match fun {
                            CountTrailingZeros => self.builder.ins().ctz(bits64),
                            CountLeadingZeros => self.builder.ins().clz(bits64),
                            CountOneBits => self.builder.ins().popcnt(bits64),
                            ReverseBits => {
                                let t32 = self.builder.ins().ireduce(types::I32, bits64);
                                let rev = rev_bits32(&mut self.builder, t32);
                                return rev;
                            }
                            FirstTrailingBit => {
                                let tz = self.builder.ins().ctz(bits64);
                                let tz32 = self.builder.ins().ireduce(types::I32, tz);
                                let zero64 = self.builder.ins().iconst(types::I64, 0);
                                let is0 = self.builder.ins().icmp(IntCC::Equal, bits64, zero64);
                                let neg = self.builder.ins().iconst(types::I32, -1);
                                self.builder.ins().select(is0, neg, tz32)
                            }
                            _ => {
                                let lz = self.builder.ins().clz(bits64);
                                let lz32 = self.builder.ins().ireduce(types::I32, lz);
                                let c63 = self.builder.ins().iconst(types::I32, 63);
                                let v = self.builder.ins().isub(c63, lz32);
                                let c64 = self.builder.ins().iconst(types::I32, 64);
                                let c = self.builder.ins().icmp(IntCC::Equal, lz32, c64);
                                let neg1 = self.builder.ins().iconst(types::I32, -1);
                                self.builder.ins().select(c, neg1, v)
                            }
                        };
                        convert_lane(&mut self.builder, r, Lane::U64, Lane::U32)
                    })
                    .collect();
                let out_lane = match fun {
                    CountTrailingZeros | CountLeadingZeros | CountOneBits | ReverseBits => {
                        Lane::U32
                    }
                    _ => Lane::S32,
                };
                Some(JVal {
                    ty: shape_with_lane(&a.ty, out_lane),
                    lanes,
                })
            }
            Sqrt => {
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let r = self.builder.ins().sqrt(xf);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            InverseSqrt => {
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let sq = self.builder.ins().sqrt(xf);
                        let one = self.builder.ins().f64const(1.0);
                        let r = self.builder.ins().fdiv(one, sq);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Fract => {
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let tr = self.call_lib1("trunc", xf);
                        let r = self.builder.ins().fsub(xf, tr);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Cos | Cosh | Sin | Sinh | Tan | Tanh | Acos | Asin | Atan | Asinh | Acosh | Atanh
            | Exp | Exp2 | Log | Log2 | Ceil | Floor | Round | Trunc => {
                let name: &'static str = match fun {
                    Cos => "cos",
                    Cosh => "cosh",
                    Sin => "sin",
                    Sinh => "sinh",
                    Tan => "tan",
                    Tanh => "tanh",
                    Acos => "acos",
                    Asin => "asin",
                    Atan => "atan",
                    Asinh => "asinh",
                    Acosh => "acosh",
                    Atanh => "atanh",
                    Exp => "exp",
                    Exp2 => "exp2",
                    Log => "log",
                    Log2 => "log2",
                    Ceil => "ceil",
                    Floor => "floor",
                    Round => "round",
                    Trunc => "trunc",
                    _ => unreachable!(),
                };
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let r = self.call_lib1(name, xf);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            Radians | Degrees => {
                let k = if fun == Radians {
                    (std::f64::consts::PI / 180.0)
                } else {
                    (180.0 / std::f64::consts::PI)
                };
                let lanes = a
                    .lanes
                    .iter()
                    .map(|x| {
                        let xf = to_f64(&mut self.builder, *x, a_lane);
                        let kc = self.builder.ins().f64const(k);
                        let r = self.builder.ins().fmul(xf, kc);
                        from_f64(&mut self.builder, r, a_lane)
                    })
                    .collect();
                Some(JVal {
                    ty: a.ty.clone(),
                    lanes,
                })
            }
            _ => None,
        }
    }

    fn call_lib2_i32_scalar(&mut self, name: &'static str, x: Value, y: Value) -> Value {
        let id = self.comp.libcalls[name];
        let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
        let inst = self.builder.ins().call(f, &[x, y]);
        self.builder.func.dfg.first_result(inst)
    }

    fn call_lib2_i32(&mut self, name: &'static str, x: Value, y: Value) -> Value {
        if !self.batch || !self.builder.func.dfg.value_type(x).is_vector() {
            return self.call_lib2_i32_scalar(name, x, y);
        }
        let ty = self.builder.func.dfg.value_type(x);
        let mut acc = self.zero_vec_of(ty);
        for px in 0..4u8 {
            let xs = self.builder.ins().extractlane(x, px);
            let ys = self.builder.ins().extractlane(y, px);
            let r = self.call_lib2_i32_scalar(name, xs, ys);
            acc = self.builder.ins().insertlane(acc, r, px);
        }
        acc
    }
}

fn rev_bits32(b: &mut FunctionBuilder, x: Value) -> Value {
    let swap_stage = |b: &mut FunctionBuilder, x: Value, mask: i64, shift: u32| -> Value {
        let m = b.ins().iconst(types::I32, mask);
        let shifted_r = b.ins().ushr_imm(x, shift as i64);
        let lo = b.ins().band(shifted_r, m);
        let shifted_l = b.ins().ishl_imm(x, shift as i64);
        let hi = b.ins().band(shifted_l, m);
        b.ins().bor(lo, hi)
    };
    let x = swap_stage(b, x, 0x5555_5555u32 as i64 as i32 as i64, 1);
    let x = swap_stage(b, x, 0x3333_3333u32 as i64 as i32 as i64, 2);
    let x = swap_stage(b, x, 0x0f0f_0f0fu32 as i64 as i32 as i64, 4);
    let x = swap_stage(b, x, 0x00ff_00ffu32 as i64 as i32 as i64, 8);
    let lo = b.ins().ushr_imm(x, 16);
    let hi = b.ins().ishl_imm(x, 16);
    b.ins().bor(lo, hi)
}

fn zero_i32(b: &mut FunctionBuilder) -> Value {
    b.ins().iconst(types::I32, 0)
}

fn bvTY(bv: &JVal) -> Lane {
    bv.ty.scalar_lane().unwrap_or(Lane::F32)
}

fn d_val(_c: &JVal) -> Option<()> {
    None
}

impl<'a, 'm> FnTranslator<'a, 'm> {
    fn jump_exit(&mut self, killed: i32, lanes: &[Value]) {
        let k = self.builder.ins().iconst(types::I32, killed as i64);
        let mut args = Vec::with_capacity(lanes.len() + 1);
        args.push(BlockArg::Value(k));
        args.extend(lanes.iter().map(|v| BlockArg::Value(*v)));
        self.builder.ins().jump(self.exit_block, &args);
    }

    fn snapshot_locals(&mut self) -> Vec<(usize, JVal)> {
        let mut keys: Vec<usize> = self.local_map.keys().copied().collect();
        keys.sort_unstable();
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            let (slot, pointee) = self.local_map.get(&k).unwrap().clone();
            let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
            let v = self.load_from(addr, &pointee);
            out.push((k, v));
        }
        out
    }

    fn restore_locals(&mut self, snaps: &[(usize, JVal)]) {
        for (k, v) in snaps {
            if let Some((slot, _)) = self.local_map.get(k).cloned() {
                let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
                self.store_to(addr, v);
            }
        }
    }

    fn select_scalarized(&mut self, cond: &JVal, a: &JVal, r: &JVal) -> Option<JVal> {
        let mut parts = Vec::with_capacity(4);
        for px in 0..4u8 {
            let cp = self.extract_jval(cond, px);
            let ap = self.extract_jval(a, px);
            let rp = self.extract_jval(r, px);
            let mut lanes = Vec::with_capacity(ap.lanes.len());
            for i in 0..ap.lanes.len() {
                let c = if cp.lanes.len() == 1 {
                    cp.lanes[0]
                } else {
                    cp.lanes[i]
                };
                let ci8 = bool_i8(&mut self.builder, c);
                lanes.push(self.builder.ins().select(ci8, ap.lanes[i], rp.lanes[i]));
            }
            parts.push(JVal {
                ty: a.ty.clone(),
                lanes,
            });
        }
        Some(self.insert_jval(&a.ty, &parts))
    }

    fn merge_local_states(
        &mut self,
        cond: &JVal,
        a: &[(usize, JVal)],
        b: &[(usize, JVal)],
    ) -> Option<()> {
        for ((k, av), (_, bv)) in a.iter().zip(b.iter()) {
            let merged = self.select_scalarized(cond, av, bv)?;
            let (slot, _) = self.local_map.get(k)?.clone();
            let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
            self.store_to(addr, &merged);
        }
        Some(())
    }

    fn result_jtype(&self) -> Option<JType> {
        let lanes = &self.exit_result_lanes;
        if lanes.len() == 1 {
            return Some(JType::Scalar(lanes[0]));
        }
        let first = lanes[0];
        if lanes.iter().all(|l| *l == first) {
            return Some(JType::Vector(lanes.len() as u8, first));
        }
        None
    }

    fn pred_merge(&mut self, fallback: Vec<Value>) -> Option<Vec<Value>> {
        let ret_slot = self.pred_ret_slot?;
        let mask_slot = self.pred_ret_mask_slot?;
        let raddr = self.builder.ins().stack_addr(types::I64, ret_slot, 0);
        let maddr = self.builder.ins().stack_addr(types::I64, mask_slot, 0);
        let lane_kinds = self.exit_result_lanes.clone();
        let mut lanes = Vec::with_capacity(lane_kinds.len());
        for (i, lane) in lane_kinds.iter().enumerate() {
            let ret_lane = self.ld(raddr, (i * 8) as u32, *lane);
            let mask_lane = self.ld(maddr, (i * 8) as u32, Lane::S32);
            let fb = fallback[i];
            let mut acc = self.lz(*lane);
            for px in 0..4u8 {
                let mv = self.builder.ins().extractlane(mask_lane, px);
                let rv = self.builder.ins().extractlane(ret_lane, px);
                let fv = self.builder.ins().extractlane(fb, px);
                let ci8 = bool_i8(&mut self.builder, mv);
                let sel = self.builder.ins().select(ci8, rv, fv);
                acc = self.builder.ins().insertlane(acc, sel, px);
            }
            lanes.push(acc);
        }
        Some(lanes)
    }

    fn zero_result_lanes(&mut self) -> Vec<Value> {
        let lanes = self.exit_result_lanes.clone();
        lanes.iter().map(|l| self.lz(*l)).collect()
    }

    fn effective_cond(&mut self, nlanes: usize) -> JVal {
        let mut lanes: Vec<Value> = Vec::with_capacity(nlanes);
        for i in 0..nlanes {
            let mut acc: Option<Value> = None;
            for cond in &self.pred_conds {
                let c = if cond.lanes.len() == 1 {
                    cond.lanes[0]
                } else {
                    cond.lanes[i]
                };
                acc = Some(match acc {
                    None => c,
                    Some(a) => self.builder.ins().band(a, c),
                });
            }
            lanes.push(acc.unwrap());
        }
        let ty = if nlanes == 1 {
            JType::Scalar(Lane::Bool)
        } else {
            JType::Vector(nlanes as u8, Lane::Bool)
        };
        JVal { ty, lanes }
    }

    fn tr_block(&mut self, block: &naga::ir::Block) -> Option<bool> {
        let base = self.pred_conds.len();
        let r = self.tr_block_inner(block);
        self.pred_conds.truncate(base);
        r
    }

    fn tr_block_inner(&mut self, block: &naga::ir::Block) -> Option<bool> {
        for stmt in block.iter() {
            if self.tr_stmt(stmt)? {
                return Some(true);
            }
            if self.early_exit && !self.capture_slots.is_empty() {
                self.emit_capture_exit_check()?;
            }
        }
        Some(false)
    }

    fn emit_capture_exit_check(&mut self) -> Option<()> {
        let slots: Vec<(StackSlot, u32)> = self
            .capture_slots
            .iter()
            .map(|cs| (cs.slot, (cs.ty.lane_count() * 8) as u32))
            .collect();
        let mut acc = self.builder.ins().iconst(types::I32, 1);
        if self.batch {
            for cs in &self.capture_slots {
                let addr = self.builder.ins().stack_addr(types::I64, cs.slot, 0);
                let flag_base = (cs.ty.lane_count() * 32) as u32;
                for px in 0..4u32 {
                    let flag = load_lane(&mut self.builder, addr, flag_base + px * 4, Lane::S32);
                    acc = self.builder.ins().band(acc, flag);
                }
            }
        } else {
            for (slot, flag_off) in slots {
                let addr = self.builder.ins().stack_addr(types::I64, slot, 0);
                let flag = load_lane(&mut self.builder, addr, flag_off, Lane::S32);
                acc = self.builder.ins().band(acc, flag);
            }
        }
        let cont = self.builder.create_block();
        let zeros = self.zero_result_lanes();
        let mut args: Vec<BlockArg> =
            vec![BlockArg::Value(self.builder.ins().iconst(types::I32, 0))];
        args.extend(zeros.iter().map(|v| BlockArg::Value(*v)));
        self.builder
            .ins()
            .brif(acc, self.exit_block, &args, cont, &[]);
        self.builder.switch_to_block(cont);
        self.builder.seal_block(cont);
        Some(())
    }

    fn tr_stmt(&mut self, stmt: &naga::ir::Statement) -> Option<bool> {
        use naga::ir::Statement::*;
        match stmt {
            Emit(range) => {
                for h in range.clone() {
                    let _ = self.eval(self.arena, h)?;
                }
                Some(false)
            }
            ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                let (tex_ptr, [x, y, z], layer, raw, kind, count) =
                    self.image_write_operands(*image, *coordinate, *array_index, *value)?;
                let id = self.comp.libcalls["recwgpu_image_store"];
                let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
                let count = self.builder.ins().iconst(types::I32, i64::from(count));
                let kind = self.builder.ins().iconst(types::I32, kind);
                let _ = self.builder.ins().call(
                    f,
                    &[tex_ptr, x, y, z, layer, count, kind, raw[0], raw[1], raw[2], raw[3]],
                );
                self.cache.clear();
                Some(false)
            }
            ImageAtomic {
                image,
                coordinate,
                array_index,
                fun,
                value,
            } => {
                use naga::ir::AtomicFunction as Fun;

                let (tex_ptr, [x, y, z], layer, raw, kind, count) =
                    self.image_write_operands(*image, *coordinate, *array_index, *value)?;
                let fun = match fun {
                    Fun::Add => 0i64,
                    Fun::Subtract => 1,
                    Fun::And => 2,
                    Fun::ExclusiveOr => 3,
                    Fun::InclusiveOr => 4,
                    Fun::Min => 5,
                    Fun::Max => 6,
                    Fun::Exchange { compare: None } => 7,
                    Fun::Exchange { compare: Some(_) } => return None,
                };
                let id = self.comp.libcalls["recwgpu_image_atomic"];
                let f = self.jit.declare_func_in_func(id, &mut self.builder.func);
                let fun = self.builder.ins().iconst(types::I32, fun);
                let count = self.builder.ins().iconst(types::I32, i64::from(count));
                let kind = self.builder.ins().iconst(types::I32, kind);
                let _ = self.builder.ins().call(
                    f,
                    &[tex_ptr, x, y, z, layer, fun, count, kind, raw[0], raw[1], raw[2], raw[3]],
                );
                self.cache.clear();
                Some(false)
            }
            Store { pointer, value } => {
                let pv = self.eval(self.arena, *pointer)?;
                let v = self.eval(self.arena, *value)?;
                let addr = pv.lanes[0];
                if self.batch && !self.pred_conds.is_empty() {
                    let eff = self.effective_cond(v.lanes.len());
                    let old = self.load_from(addr, &v.ty);
                    let merged = self.select_scalarized(&eff, &v, &old)?;
                    self.store_to(addr, &merged);
                } else {
                    self.store_to(addr, &v);
                }
                self.cache.clear();
                Some(false)
            }
            Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                let pv = self.eval(self.arena, *pointer)?;
                let addr = pv.lanes[0];
                let v = self.eval(self.arena, *value)?;
                let lane = v.ty.scalar_lane()?;
                let val = v.lanes[0];
                let flags = cranelift::codegen::ir::MemFlags::new();
                let ty = lane.crtype();
                use cranelift::codegen::ir::AtomicRmwOp as Rmw;
                use naga::ir::AtomicFunction as Fun;

                let old = match fun {
                    Fun::Add => self.builder.ins().atomic_rmw(ty, flags, Rmw::Add, addr, val),
                    Fun::Subtract => self.builder.ins().atomic_rmw(ty, flags, Rmw::Sub, addr, val),
                    Fun::And => self.builder.ins().atomic_rmw(ty, flags, Rmw::And, addr, val),
                    Fun::InclusiveOr => self.builder.ins().atomic_rmw(ty, flags, Rmw::Or, addr, val),
                    Fun::ExclusiveOr => self.builder.ins().atomic_rmw(ty, flags, Rmw::Xor, addr, val),
                    Fun::Min => {
                        let op = if lane == Lane::S32 { Rmw::Smin } else { Rmw::Umin };
                        self.builder.ins().atomic_rmw(ty, flags, op, addr, val)
                    }
                    Fun::Max => {
                        let op = if lane == Lane::S32 { Rmw::Smax } else { Rmw::Umax };
                        self.builder.ins().atomic_rmw(ty, flags, op, addr, val)
                    }
                    Fun::Exchange { compare } => match compare {
                        Some(expected) => {
                            let e = self.eval(self.arena, *expected)?;
                            self.builder.ins().atomic_cas(flags, addr, e.lanes[0], val)
                        }
                        None => self.builder.ins().atomic_rmw(ty, flags, Rmw::Xchg, addr, val),
                    },
                };

                if let Some(result) = result {
                    self.atomic_results.insert(
                        result.index(),
                        JVal {
                            ty: JType::Scalar(lane),
                            lanes: vec![old],
                        },
                    );
                }
                self.cache.clear();
                Some(false)
            }
            Call {
                function,
                arguments,
                result,
            } => {
                let callee_idx = function.index();
                let info = self.comp.fn_infos.get(&callee_idx)?.clone();
                let arg_vals: Vec<JVal> = arguments
                    .iter()
                    .map(|h| self.eval(self.arena, *h))
                    .collect::<Option<Vec<_>>>()?;
                let in_lanes: usize = info.arg_tys.iter().map(|t| t.lane_count()).sum();
                let out_lanes: usize = info.result_ty.as_ref().map(|t| t.lane_count()).unwrap_or(0);
                let in_slot = self.builder.create_sized_stack_slot(
                    cranelift::codegen::ir::StackSlotData::new(
                        cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                        (((in_lanes.max(1) + 1) * 8
                            + self.comp.uniform_total_bytes
                            + self.comp.handle_total_slots * 8
                            + self.comp.storage_total_slots * 8)
                            * if self.batch { 4 } else { 1 }) as u32,
                        3,
                    ),
                );
                let out_slot = self.builder.create_sized_stack_slot(
                    cranelift::codegen::ir::StackSlotData::new(
                        cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                        ((out_lanes.max(1) * 8) * if self.batch { 4 } else { 1 }) as u32,
                        3,
                    ),
                );
                let in_addr = self.builder.ins().stack_addr(types::I64, in_slot, 0);
                let out_addr = self.builder.ins().stack_addr(types::I64, out_slot, 0);
                let mut off = 0u32;
                for (av, aty) in arg_vals.iter().zip(info.arg_tys.iter()) {
                    for (i, lane) in aty.lane_kinds().iter().enumerate() {
                        let val = av.lanes[i];
                        self.st(in_addr, off + (i * 8) as u32, *lane, val);
                    }
                    off += (aty.lane_count() * 8) as u32;
                }
                // Copy uniform regions into the callee packet (after its
                // single use_neighbour slot at `off`).
                if self.batch {
                    let callee_base = off as i64 + 8;
                    let regions: Vec<(usize, usize)> = self
                        .comp
                        .uniform_regions
                        .iter()
                        .map(|r| (r.byte_offset, r.byte_len))
                        .collect();
                    let my_base = self.uniform_base_bytes;
                    let my_in = self.in_ptr;
                    let total = self.comp.uniform_total_bytes as i64;
                    for px in 0..4i64 {
                        for (byte_offset, byte_len) in &regions {
                            let words = byte_len / 8;
                            for w in 0..words {
                                let src_off =
                                    my_base * 4 + px * total + *byte_offset as i64 + w as i64 * 8;
                                let src_base = self.builder.ins().iconst(types::I64, src_off);
                                let src_addr = self.builder.ins().iadd(my_in, src_base);
                                let v = load_lane(&mut self.builder, src_addr, 0, Lane::U64);
                                let dst_off = callee_base * 4
                                    + px * total
                                    + *byte_offset as i64
                                    + w as i64 * 8;
                                let dst_base = self.builder.ins().iconst(types::I64, dst_off);
                                let dst_addr = self.builder.ins().iadd(in_addr, dst_base);
                                store_lane(&mut self.builder, dst_addr, 0, Lane::U64, v);
                            }
                        }
                        let my_handle_base = self.handle_base_bytes;
                        let callee_handle_base = callee_base + self.comp.uniform_total_bytes as i64;
                        for i in 0..self.comp.handle_total_slots {
                            let src_off = my_handle_base * 4 + i as i64 * 32 + px * 8;
                            let src_base = self.builder.ins().iconst(types::I64, src_off);
                            let src_addr = self.builder.ins().iadd(my_in, src_base);
                            let v = load_lane(&mut self.builder, src_addr, 0, Lane::U64);
                            let dst_off = callee_handle_base * 4 + i as i64 * 32 + px * 8;
                            let dst_base = self.builder.ins().iconst(types::I64, dst_off);
                            let dst_addr = self.builder.ins().iadd(in_addr, dst_base);
                            store_lane(&mut self.builder, dst_addr, 0, Lane::U64, v);
                        }
                    }
                } else {
                    let callee_base = off as i64 + 8;
                    let regions: Vec<(usize, usize)> = self
                        .comp
                        .uniform_regions
                        .iter()
                        .map(|r| (r.byte_offset, r.byte_len))
                        .collect();
                    let my_base = self.uniform_base_bytes;
                    let my_in = self.in_ptr;
                    for (byte_offset, byte_len) in regions {
                        let words = byte_len / 8;
                        for w in 0..words {
                            let src_off = (my_base + byte_offset as i64 + (w as i64) * 8) as u32;
                            let v = load_lane(&mut self.builder, my_in, src_off, Lane::U64);
                            let dst_off =
                                (callee_base + byte_offset as i64 + (w as i64) * 8) as u32;
                            store_lane(&mut self.builder, in_addr, dst_off, Lane::U64, v);
                        }
                    }
                    let my_handle_base = self.handle_base_bytes;
                    let callee_handle_base = callee_base + self.comp.uniform_total_bytes as i64;
                    for i in 0..self.comp.handle_total_slots {
                        let src_off = (my_handle_base + (i as i64) * 8) as u32;
                        let v = load_lane(&mut self.builder, my_in, src_off, Lane::U64);
                        let dst_off = (callee_handle_base + (i as i64) * 8) as u32;
                        store_lane(&mut self.builder, in_addr, dst_off, Lane::U64, v);
                    }
                    let my_storage_base = self.storage_base_bytes;
                    let callee_storage_base = callee_handle_base + (self.comp.handle_total_slots * 8) as i64;
                    for i in 0..self.comp.storage_total_slots {
                        let src_off = (my_storage_base + (i as i64) * 8) as u32;
                        let v = load_lane(&mut self.builder, my_in, src_off, Lane::U64);
                        let dst_off = (callee_storage_base + (i as i64) * 8) as u32;
                        store_lane(&mut self.builder, in_addr, dst_off, Lane::U64, v);
                    }
                }
                let fid = *self.comp.func_ids.get(&callee_idx)?;
                let f = self.jit.declare_func_in_func(fid, &mut self.builder.func);
                let inst = self.builder.ins().call(f, &[in_addr, out_addr]);
                let killed_v = self.builder.func.dfg.first_result(inst);
                let zero = self.builder.ins().iconst(types::I32, 0);
                let cond = self.builder.ins().icmp(IntCC::NotEqual, killed_v, zero);
                let cont = self.builder.create_block();
                let zeros = self.zero_result_lanes();
                let mut exit_args: Vec<BlockArg> =
                    vec![BlockArg::Value(self.builder.ins().iconst(types::I32, 1))];
                exit_args.extend(zeros.iter().map(|v| BlockArg::Value(*v)));
                self.builder
                    .ins()
                    .brif(cond, self.exit_block, &exit_args, cont, &[]);
                self.builder.switch_to_block(cont);
                self.builder.seal_block(cont);
                self.cache.clear();
                if let (Some(rh), Some(rty)) = (result, &info.result_ty) {
                    let mut lanes = Vec::with_capacity(out_lanes);
                    for (i, lane) in rty.lane_kinds().iter().enumerate() {
                        lanes.push(self.ld(out_addr, (i * 8) as u32, *lane));
                    }
                    let rv = JVal {
                        ty: rty.clone(),
                        lanes,
                    };
                    self.call_results.insert(callee_idx, rv.clone());
                    self.cache.insert(rh.index(), rv.clone());
                    if self.is_entry {
                        if let Some(&si) = self.capture_by_expr.get(&rh.index()) {
                            self.record_capture(si, &rv);
                        }
                    }
                }
                Some(false)
            }
            Return { value } => {
                if self.batch && !self.pred_conds.is_empty() {
                    let v = match value {
                        Some(h) => self.eval(self.arena, *h)?,
                        None => {
                            let ty = self.result_jtype()?;
                            JVal {
                                ty,
                                lanes: self.zero_result_lanes(),
                            }
                        }
                    };
                    let n = v.lanes.len();
                    let mut mask: Vec<Value> = Vec::with_capacity(n);
                    for i in 0..n {
                        let mut acc: Option<Value> = None;
                        for cond in &self.pred_conds {
                            let c = if cond.lanes.len() == 1 {
                                cond.lanes[0]
                            } else {
                                cond.lanes[i]
                            };
                            acc = Some(match acc {
                                None => c,
                                Some(a) => self.builder.ins().band(a, c),
                            });
                        }
                        mask.push(acc.unwrap());
                    }
                    let (ret_slot, mask_slot) = (self.pred_ret_slot?, self.pred_ret_mask_slot?);
                    let raddr = self.builder.ins().stack_addr(types::I64, ret_slot, 0);
                    let maddr = self.builder.ins().stack_addr(types::I64, mask_slot, 0);
                    let c255 = self.builder.ins().iconst(types::I32, 255);
                    for i in 0..n {
                        let lane = v.ty.lane_kinds()[i];
                        let old_mask = self.ld(maddr, (i * 8) as u32, Lane::S32);
                        let old_ret = self.ld(raddr, (i * 8) as u32, lane);
                        let mut acc = self.lz(lane);
                        for px in 0..4u8 {
                            let mv = self.builder.ins().extractlane(mask[i], px);
                            let om = self.builder.ins().extractlane(old_mask, px);
                            let not_om = self.builder.ins().bxor(om, c255);
                            let eff = self.builder.ins().band(mv, not_om);
                            let nv = self.builder.ins().extractlane(v.lanes[i], px);
                            let ov = self.builder.ins().extractlane(old_ret, px);
                            let ci8 = bool_i8(&mut self.builder, eff);
                            let sel = self.builder.ins().select(ci8, nv, ov);
                            acc = self.builder.ins().insertlane(acc, sel, px);
                        }
                        self.st(raddr, (i * 8) as u32, lane, acc);
                        let joined = self.builder.ins().bor(old_mask, mask[i]);
                        self.st(maddr, (i * 8) as u32, Lane::S32, joined);
                    }
                    return Some(false);
                }
                let lanes = match value {
                    Some(h) => {
                        let v = self.eval(self.arena, *h)?;
                        v.lanes
                    }
                    None => self.zero_result_lanes(),
                };
                let lanes =
                    if self.batch && self.pred_conds.is_empty() && self.pred_ret_slot.is_some() {
                        self.pred_merge(lanes)?
                    } else {
                        lanes
                    };
                self.jump_exit(0, &lanes);
                Some(true)
            }
            Kill => {
                if self.batch && !self.pred_conds.is_empty() {
                    let Some(ks) = self.pred_kill_slot else {
                        return None;
                    };
                    let eff = self.effective_cond(1);
                    let kaddr = self.builder.ins().stack_addr(types::I64, ks, 0);
                    let old = self.ld(kaddr, 0, Lane::S32);
                    let joined = self.builder.ins().bor(old, eff.lanes[0]);
                    self.st(kaddr, 0, Lane::S32, joined);
                    return Some(false);
                }
                let zeros = self.zero_result_lanes();
                self.jump_exit(1, &zeros);
                Some(true)
            }
            If {
                condition,
                accept,
                reject,
            } => {
                if self.batch {
                    let cond_v = self.eval(self.arena, *condition)?;
                    let snaps0 = self.snapshot_locals();
                    let saved_cache = self.cache.clone();
                    let saved_calls = self.call_results.clone();
                    let break_mark = self.loop_break_stack.last().map(|s| s.len()).unwrap_or(0);
                    self.pred_conds.push(cond_v.clone());
                    let _d_accept = self.tr_block(accept)?;
                    let accept_state = self.snapshot_locals();
                    self.pred_conds.pop();
                    let c255 = self.builder.ins().iconst(types::I32, 255);
                    let ones = self.builder.ins().splat(types::I32.by(4).unwrap(), c255);
                    let neg_cond = JVal {
                        ty: cond_v.ty.clone(),
                        lanes: cond_v
                            .lanes
                            .iter()
                            .map(|l| self.builder.ins().bxor(*l, ones))
                            .collect(),
                    };
                    self.pred_conds.push(neg_cond);
                    self.restore_locals(&snaps0);
                    self.cache = saved_cache.clone();
                    self.call_results = saved_calls.clone();
                    let _d_reject = self.tr_block(reject)?;
                    let reject_state = self.snapshot_locals();
                    self.pred_conds.pop();
                    self.merge_local_states(&cond_v, &accept_state, &reject_state)?;
                    if let Some(stack_top) = self.loop_break_stack.last_mut() {
                        if stack_top.len() > break_mark {
                            let c255 = self.builder.ins().iconst(types::I32, 255);
                            let ones = self.builder.ins().splat(types::I32.by(4).unwrap(), c255);
                            let mut combined = self.builder.ins().iconst(types::I32, 0);
                            let czero = self
                                .builder
                                .ins()
                                .splat(types::I32.by(4).unwrap(), combined);
                            combined = czero;
                            for m in stack_top[break_mark..].iter() {
                                combined = self.builder.ins().bor(combined, *m);
                            }
                            let not_break = self.builder.ins().bxor(combined, ones);
                            self.pred_conds.push(JVal {
                                ty: JType::Scalar(Lane::Bool),
                                lanes: vec![not_break],
                            });
                        }
                    }
                    self.cache = saved_cache;
                    self.call_results = saved_calls;
                    return Some(false);
                }
                let cond_v = self.eval(self.arena, *condition)?;
                let c = bool_i8(&mut self.builder, cond_v.lanes[0]);
                let accept_b = self.builder.create_block();
                let reject_b = self.builder.create_block();
                let join_b = self.builder.create_block();
                self.builder.ins().brif(c, accept_b, &[], reject_b, &[]);
                let saved_cache = self.cache.clone();
                let saved_calls = self.call_results.clone();
                self.builder.switch_to_block(accept_b);
                self.builder.seal_block(accept_b);
                let d_accept = self.tr_block(accept)?;
                if !d_accept {
                    self.builder.ins().jump(join_b, &[]);
                }
                self.builder.switch_to_block(reject_b);
                self.builder.seal_block(reject_b);
                self.cache = saved_cache.clone();
                self.call_results = saved_calls.clone();
                let d_reject = self.tr_block(reject)?;
                if !d_reject {
                    self.builder.ins().jump(join_b, &[]);
                }
                if d_accept && d_reject {
                    self.builder.switch_to_block(join_b);
                    self.builder.seal_block(join_b);
                    let zeros = self.zero_result_lanes();
                    self.jump_exit(0, &zeros);
                    return Some(true);
                }
                self.builder.switch_to_block(join_b);
                self.builder.seal_block(join_b);
                self.cache = saved_cache;
                self.call_results = saved_calls;
                Some(false)
            }
            Loop {
                body,
                continuing,
                break_if,
            } => {
                if self.batch {
                    let header = self.builder.create_block();
                    let body_b = self.builder.create_block();
                    let cont_b = self.builder.create_block();
                    let end_b = self.builder.create_block();
                    let act_ty = types::I32.by(4).unwrap();
                    self.builder.append_block_param(header, act_ty);
                    self.builder.append_block_param(body_b, act_ty);
                    self.builder.append_block_param(cont_b, act_ty);
                    let cneg = self.builder.ins().iconst(types::I32, -1);
                    let mut init_active = self.builder.ins().splat(act_ty, cneg);
                    for cond in &self.pred_conds {
                        init_active = self.builder.ins().band(init_active, cond.lanes[0]);
                    }
                    if self.pred_ret_slot.is_some() {
                        let c255 = self.builder.ins().iconst(types::I32, 255);
                        let ones = self.builder.ins().splat(act_ty, c255);
                        let czero = self.builder.ins().iconst(types::I32, 0);
                        let mut ret_any = self.builder.ins().splat(act_ty, czero);
                        let maddr = self.builder.ins().stack_addr(
                            types::I64,
                            self.pred_ret_mask_slot.unwrap(),
                            0,
                        );
                        for i in 0..self.exit_result_lanes.len() {
                            let m = self.ld(maddr, (i * 8) as u32, Lane::S32);
                            ret_any = self.builder.ins().bor(ret_any, m);
                        }
                        let not_ret = self.builder.ins().bxor(ret_any, ones);
                        init_active = self.builder.ins().band(init_active, not_ret);
                    }
                    self.builder
                        .ins()
                        .jump(header, &[BlockArg::Value(init_active)]);
                    self.builder.switch_to_block(header);
                    let header_active = self.builder.block_params(header)[0];
                    self.builder
                        .ins()
                        .jump(body_b, &[BlockArg::Value(header_active)]);
                    self.builder.switch_to_block(body_b);
                    self.builder.seal_block(body_b);
                    let active_v = self.builder.block_params(body_b)[0];
                    let active_cond = JVal {
                        ty: JType::Scalar(Lane::Bool),
                        lanes: vec![active_v],
                    };
                    let snaps = self.snapshot_locals();
                    let saved_cache = self.cache.clone();
                    let saved_calls = self.call_results.clone();
                    self.loop_stack.push(LoopCtx {
                        continuing: cont_b,
                        end: end_b,
                    });
                    self.loop_break_stack.push(Vec::new());
                    self.pred_conds.push(active_cond.clone());
                    let _ = self.tr_block(body)?;
                    self.pred_conds.pop();
                    let break_masks = self.loop_break_stack.pop().unwrap_or_default();
                    self.loop_stack.pop();
                    self.builder
                        .ins()
                        .jump(cont_b, &[BlockArg::Value(active_v)]);
                    self.builder.switch_to_block(cont_b);
                    self.builder.seal_block(cont_b);
                    let cont_active = self.builder.block_params(cont_b)[0];
                    let cont_cond = JVal {
                        ty: JType::Scalar(Lane::Bool),
                        lanes: vec![cont_active],
                    };
                    let after_body = self.snapshot_locals();
                    self.pred_conds.push(cont_cond.clone());
                    let _ = self.tr_block(continuing)?;
                    self.pred_conds.pop();
                    let after_cont = self.snapshot_locals();
                    self.merge_local_states(&active_cond, &after_body, &snaps)?;
                    self.merge_local_states(&cont_cond, &after_cont, &after_body)?;
                    self.cache = saved_cache;
                    self.call_results = saved_calls;
                    let c255 = self.builder.ins().iconst(types::I32, 255);
                    let ones = self.builder.ins().splat(act_ty, c255);
                    let mut new_active = cont_active;
                    if let Some(cond_h) = break_if {
                        let cv = self.eval(self.arena, *cond_h)?;
                        if cv.lanes.len() != 1 {
                            return None;
                        }
                        let not_cv = self.builder.ins().bxor(cv.lanes[0], ones);
                        new_active = self.builder.ins().band(new_active, not_cv);
                    }
                    for m in break_masks {
                        let not_m = self.builder.ins().bxor(m, ones);
                        new_active = self.builder.ins().band(new_active, not_m);
                    }
                    let mut any = self.builder.ins().iconst(types::I32, 0);
                    for px in 0..4u8 {
                        let l = self.builder.ins().extractlane(new_active, px);
                        let b = bool_i8(&mut self.builder, l);
                        let b32 = self.builder.ins().uextend(types::I32, b);
                        any = self.builder.ins().bor(any, b32);
                    }
                    let czero = self.builder.ins().iconst(types::I32, 0);
                    let is_active = self.builder.ins().icmp(IntCC::NotEqual, any, czero);
                    self.builder.ins().brif(
                        is_active,
                        header,
                        &[BlockArg::Value(new_active)],
                        end_b,
                        &[],
                    );
                    self.builder.seal_block(header);
                    self.builder.switch_to_block(end_b);
                    self.builder.seal_block(end_b);
                    return Some(false);
                }
                let saved_cache = self.cache.clone();
                let saved_calls = self.call_results.clone();
                let header = self.builder.create_block();
                let body_b = self.builder.create_block();
                let cont_b = self.builder.create_block();
                let end_b = self.builder.create_block();
                self.builder.ins().jump(header, &[]);
                self.builder.switch_to_block(header);
                self.builder.ins().jump(body_b, &[]);
                self.builder.switch_to_block(body_b);
                self.builder.seal_block(body_b);
                self.loop_stack.push(LoopCtx {
                    continuing: cont_b,
                    end: end_b,
                });
                self.cache = saved_cache.clone();
                self.call_results = saved_calls.clone();
                let d_body = self.tr_block(body)?;
                self.loop_stack.pop();
                if !d_body {
                    self.builder.ins().jump(cont_b, &[]);
                }
                self.builder.switch_to_block(cont_b);
                self.builder.seal_block(cont_b);
                self.cache = saved_cache.clone();
                self.call_results = saved_calls.clone();
                self.loop_stack.push(LoopCtx {
                    continuing: cont_b,
                    end: end_b,
                });
                let d_cont = self.tr_block(continuing)?;
                self.loop_stack.pop();
                if !d_cont {
                    match break_if {
                        Some(cond_h) => {
                            let cv = self.eval(self.arena, *cond_h)?;
                            let c = bool_i8(&mut self.builder, cv.lanes[0]);
                            self.builder.ins().brif(c, end_b, &[], header, &[]);
                        }
                        None => {
                            self.builder.ins().jump(header, &[]);
                        }
                    }
                }
                self.builder.seal_block(header);
                self.builder.switch_to_block(end_b);
                self.builder.seal_block(end_b);
                self.cache = saved_cache;
                self.call_results = saved_calls;
                Some(false)
            }
            Switch { selector, cases } => {
                let sel = self.eval(self.arena, *selector)?;
                let sel_lane = sel.ty.scalar_lane()?;
                let sel64 = convert_lane(&mut self.builder, sel.lanes[0], sel_lane, Lane::S64);
                let saved_cache = self.cache.clone();
                let saved_calls = self.call_results.clone();
                let end_b = self.builder.create_block();
                let case_blocks: Vec<cranelift::codegen::ir::Block> =
                    cases.iter().map(|_| self.builder.create_block()).collect();
                let default_idx = cases
                    .iter()
                    .position(|cs| cs.value == naga::ir::SwitchValue::Default);
                let default_target = default_idx.map(|i| case_blocks[i]).unwrap_or(end_b);
                let mut fallthrough_target = default_target;
                for (i, cs) in cases.iter().enumerate() {
                    let case_val: Option<i64> = match cs.value {
                        naga::ir::SwitchValue::I32(n) => Some(n as i64),
                        naga::ir::SwitchValue::U32(n) => Some(n as i64),
                        naga::ir::SwitchValue::Default => None,
                    };
                    if let Some(n) = case_val {
                        let cmp = self.builder.ins().icmp_imm(IntCC::Equal, sel64, n);
                        let next_check = self.builder.create_block();
                        self.builder
                            .ins()
                            .brif(cmp, case_blocks[i], &[], next_check, &[]);
                        self.builder.switch_to_block(next_check);
                        self.builder.seal_block(next_check);
                        fallthrough_target = next_check;
                    }
                }
                let _ = fallthrough_target;
                self.builder.ins().jump(default_target, &[]);
                let mut pending_diverted = Vec::new();
                for (i, cs) in cases.iter().enumerate() {
                    self.builder.switch_to_block(case_blocks[i]);
                    self.builder.seal_block(case_blocks[i]);
                    self.cache = saved_cache.clone();
                    self.call_results = saved_calls.clone();
                    let d = self.tr_block(&cs.body)?;
                    pending_diverted.push(d);
                    if !d {
                        if cs.fall_through {
                            if i + 1 < cases.len() {
                                self.builder.ins().jump(case_blocks[i + 1], &[]);
                            } else {
                                self.builder.ins().jump(end_b, &[]);
                            }
                        } else {
                            self.builder.ins().jump(end_b, &[]);
                        }
                    }
                }
                let _ = pending_diverted;
                for b in &case_blocks {
                    let _ = b;
                }
                self.builder.switch_to_block(end_b);
                self.builder.seal_block(end_b);
                self.cache = saved_cache;
                self.call_results = saved_calls;
                Some(false)
            }
            Break => {
                if self.batch && !self.pred_conds.is_empty() {
                    let mut acc: Option<Value> = None;
                    for cond in &self.pred_conds {
                        let c = cond.lanes[0];
                        acc = Some(match acc {
                            None => c,
                            Some(a) => self.builder.ins().band(a, c),
                        });
                    }
                    if let Some(stack_top) = self.loop_break_stack.last_mut() {
                        stack_top.push(acc.unwrap());
                    }
                    return Some(false);
                }
                let end = self.loop_stack.last()?.end;
                self.builder.ins().jump(end, &[]);
                Some(true)
            }
            Continue => {
                let cont = self.loop_stack.last()?.continuing;
                self.builder.ins().jump(cont, &[]);
                Some(true)
            }
            Block(b) => self.tr_block(b),
            Emit(_) => Some(false),
            _ => None,
        }
    }
}

fn packet_sig() -> Signature {
    let mut sig = Signature::new(cranelift::codegen::isa::CallConv::Fast);
    for t in PACKET_SIG_PARAMS {
        sig.params.push(AbiParam::new(t));
    }
    sig.returns.push(AbiParam::new(types::I32));
    sig
}

fn collect_call_result_tys(
    module: &NagaModule,
    func: &naga::ir::Function,
    fn_infos: &HashMap<usize, FnInfo>,
) -> HashMap<usize, JType> {
    fn walk_block(
        module: &NagaModule,
        block: &naga::ir::Block,
        fn_infos: &HashMap<usize, FnInfo>,
        out: &mut HashMap<usize, JType>,
    ) {
        use naga::ir::Statement::*;
        for stmt in block.iter() {
            match stmt {
                Call {
                    function, result, ..
                } => {
                    if result.is_some() {
                        if let Some(info) = fn_infos.get(&function.index()) {
                            if let Some(rt) = &info.result_ty {
                                out.insert(function.index(), rt.clone());
                            }
                        }
                    }
                }
                Block(b) => walk_block(module, b, fn_infos, out),
                If { accept, reject, .. } => {
                    walk_block(module, accept, fn_infos, out);
                    walk_block(module, reject, fn_infos, out);
                }
                Loop {
                    body, continuing, ..
                } => {
                    walk_block(module, body, fn_infos, out);
                    walk_block(module, continuing, fn_infos, out);
                }
                Switch { cases, .. } => {
                    for c in cases {
                        walk_block(module, &c.body, fn_infos, out);
                    }
                }
                _ => {}
            }
        }
    }
    let mut out = HashMap::new();
    walk_block(module, &func.body, fn_infos, &mut out);
    out
}

fn reachable_functions(module: &NagaModule, entry_idx: usize) -> Option<Vec<usize>> {
    fn scan_block(
        block: &naga::ir::Block,
        out: &mut Vec<usize>,
        seen: &mut HashSet<usize>,
        state: &mut HashMap<usize, u8>,
        module: &NagaModule,
    ) -> Option<()> {
        use naga::ir::Statement::*;
        for stmt in block.iter() {
            match stmt {
                Call { function, .. } => {
                    let idx = function.index();
                    match state.get(&idx).copied().unwrap_or(0) {
                        1 => return None,
                        2 => {}
                        _ => {
                            state.insert(idx, 1);
                            let f = module
                                .functions
                                .iter()
                                .find(|(h, _)| h.index() == idx)
                                .map(|(_, f)| f)?;
                            scan_block(&f.body, out, seen, state, module)?;
                            state.insert(idx, 2);
                            if seen.insert(idx) {
                                out.push(idx);
                            }
                        }
                    }
                }
                Block(b) => scan_block(b, out, seen, state, module)?,
                If { accept, reject, .. } => {
                    scan_block(accept, out, seen, state, module)?;
                    scan_block(reject, out, seen, state, module)?;
                }
                Loop {
                    body, continuing, ..
                } => {
                    scan_block(body, out, seen, state, module)?;
                    scan_block(continuing, out, seen, state, module)?;
                }
                Switch { cases, .. } => {
                    for c in cases {
                        scan_block(&c.body, out, seen, state, module)?;
                    }
                }
                _ => {}
            }
        }
        Some(())
    }
    let entry = &module.entry_points[entry_idx];
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut state = HashMap::new();
    scan_block(
        &entry.function.body,
        &mut out,
        &mut seen,
        &mut state,
        module,
    )?;
    Some(out)
}

fn scan_bail(
    module: &NagaModule,
    arena: &Arena<Expression>,
    body: &naga::ir::Block,
    is_entry_arena: bool,
    allow_atomics: bool,
) -> Option<()> {
    for (_, e) in arena.iter() {
        match e {
            Expression::ImageSample { gather, offset, .. }
                if gather.is_some() || offset.is_some() =>
            {
                return None;
            }
            Expression::ImageLoad { sample, .. } if sample.is_some() => return None,
            Expression::Override(_) | Expression::WorkGroupUniformLoadResult { .. } => return None,
            Expression::AtomicResult { .. } if !allow_atomics => return None,
            Expression::GlobalVariable(g) => {
                if !jit_global_space(module.global_variables[*g].space) {
                    return None;
                }
            }
            Expression::Derivative { .. } if !is_entry_arena => return None,
            _ => {}
        }
    }
    fn walk(block: &naga::ir::Block, allow_atomics: bool) -> Option<()> {
        use naga::ir::Statement::*;
        for stmt in block.iter() {
            match stmt {
                ImageStore { .. } if !allow_atomics => return None,
                ImageAtomic { .. } if !allow_atomics => return None,
                | WorkGroupUniformLoad { .. }
                | ControlBarrier(_)
                | MemoryBarrier(_) => return None,
                Block(b) => walk(b, allow_atomics)?,
                If { accept, reject, .. } => {
                    walk(accept, allow_atomics)?;
                    walk(reject, allow_atomics)?;
                }
                Loop {
                    body, continuing, ..
                } => {
                    walk(body, allow_atomics)?;
                    walk(continuing, allow_atomics)?;
                }
                Switch { cases, .. } => {
                    for c in cases {
                        walk(&c.body, allow_atomics)?;
                    }
                }
                _ => {}
            }
        }
        Some(())
    }
    walk(body, allow_atomics)
}

pub fn compile_entry(
    module: &NagaModule,
    entry_idx: usize,
    capture_keys: &HashSet<CaptureKey>,
) -> Option<Arc<CompiledEntry>> {
    compile_entry_inner(module, entry_idx, capture_keys, false)
}

pub fn compile_entry_batch(
    module: &NagaModule,
    entry_idx: usize,
    capture_keys: &HashSet<CaptureKey>,
) -> Option<Arc<CompiledEntry>> {
    if !batch_scan_ok(module, entry_idx) {
        return None;
    }
    compile_entry_inner(module, entry_idx, capture_keys, true)
}

fn batch_scan_ok(module: &NagaModule, entry_idx: usize) -> bool {
    fn block_ok(block: &naga::ir::Block, arena: &Arena<Expression>) -> bool {
        let _ = arena;
        use naga::ir::Statement::*;
        block.iter().all(|stmt| match stmt {
            Emit(_) | Store { .. } | Return { .. } | Call { .. } | Kill => true,
            Block(b) => block_ok(b, arena),
            If { accept, reject, .. } => block_ok(accept, arena) && block_ok(reject, arena),
            Loop {
                body, continuing, ..
            } => block_ok(body, arena) && block_ok(continuing, arena),
            _ => false,
        })
    }
    fn lanes_ok(jt: &JType) -> bool {
        !jt.contains_pointer()
            && jt
                .lane_kinds()
                .iter()
                .all(|l| matches!(l, Lane::F32 | Lane::S32 | Lane::U32 | Lane::Bool))
    }
    fn fn_ok(module: &NagaModule, func: &naga::ir::Function) -> bool {
        if !block_ok(&func.body, &func.expressions) {
            return false;
        }
        for arg in &func.arguments {
            match crate::jit::jtype_of(module, arg.ty) {
                Some(jt) if lanes_ok(&jt) => {}
                _ => return false,
            }
        }
        if let Some(result) = &func.result {
            match crate::jit::jtype_of(module, result.ty) {
                Some(jt) if lanes_ok(&jt) => {}
                _ => return false,
            }
        }
        for (_, local) in func.local_variables.iter() {
            match crate::jit::jtype_of(module, local.ty) {
                Some(JType::Pointer(inner)) if lanes_ok(&inner) => {}
                Some(jt) if lanes_ok(&jt) => {}
                _ => return false,
            }
        }
        let arena = &func.expressions;
        for (_, e) in arena.iter() {
            let ok = match e {
                Expression::Literal(_)
                | Expression::Constant(_)
                | Expression::Compose { .. }
                | Expression::AccessIndex { .. }
                | Expression::Splat { .. }
                | Expression::Swizzle { .. }
                | Expression::FunctionArgument(_)
                | Expression::LocalVariable(_)
                | Expression::Load { .. }
                | Expression::Unary { .. }
                | Expression::Binary { .. }
                | Expression::Select { .. }
                | Expression::Derivative { .. }
                | Expression::Relational { .. }
                | Expression::Math { .. }
                | Expression::As { .. }
                | Expression::CallResult(_)
                | Expression::ImageLoad { .. }
                | Expression::ImageSample { .. }
                | Expression::Bitcast { .. } => true,
                Expression::ZeroValue(ty) => crate::jit::jtype_of(module, *ty)
                    .map(|jt| lanes_ok(&jt))
                    .unwrap_or(false),
                Expression::Access { .. } => true,
                Expression::GlobalVariable(g) => jit_global_space(module.global_variables[*g].space),
                _ => false,
            };
            if !ok {
                return false;
            }
            let ty_ok = match e {
                Expression::Compose { ty, .. } => crate::jit::jtype_of(module, *ty)
                    .map(|jt| lanes_ok(&jt))
                    .unwrap_or(false),
                Expression::Bitcast { ty, .. } => crate::jit::jtype_of(module, *ty)
                    .map(|jt| lanes_ok(&jt))
                    .unwrap_or(false),
                _ => true,
            };
            if !ty_ok {
                return false;
            }
        }
        true
    }
    let Some(entry) = module.entry_points.get(entry_idx) else {
        return false;
    };
    if entry.stage != naga::ShaderStage::Fragment {
        return false;
    }
    if !fn_ok(module, &entry.function) {
        return false;
    }
    let Some(reachable) = reachable_functions(module, entry_idx) else {
        return false;
    };
    for fi in reachable {
        let Some((_, f)) = module.functions.iter().find(|(h, _)| h.index() == fi) else {
            return false;
        };
        if !fn_ok(module, f) {
            return false;
        }
    }
    true
}

/// Globals whose data can be snapshotted into the JIT packet: uniform
/// buffers, resources, and read-only storage buffers.
/// Whether a type contains an atomic anywhere, since naga does not always set
/// the storage access bits for atomic operations.
fn type_contains_atomic(module: &NagaModule, ty: Handle<naga::ir::Type>) -> bool {
    match &module.types[ty].inner {
        TypeInner::Atomic(_) => true,
        TypeInner::Pointer { base, .. } => type_contains_atomic(module, *base),
        TypeInner::Array { base, .. } => type_contains_atomic(module, *base),
        TypeInner::Struct { members, .. } => members.iter().any(|m| type_contains_atomic(module, m.ty)),
        _ => false,
    }
}

fn jit_global_space(space: naga::ir::AddressSpace) -> bool {
    match space {
        naga::ir::AddressSpace::Uniform | naga::ir::AddressSpace::Handle => true,
        naga::ir::AddressSpace::Storage { .. } => true,
        _ => false,
    }
}

pub(crate) fn compile_entry_inner(
    module: &NagaModule,
    entry_idx: usize,
    capture_keys: &HashSet<CaptureKey>,
    batch: bool,
) -> Option<Arc<CompiledEntry>> {
    if std::env::var("RECWGPU_DISABLE_JIT").as_deref() == Ok("1") {
        return None;
    }
    if !module.overrides.is_empty() {
        return None;
    }
    // Uniform and read-only storage globals are snapshotted into the packet
    // at invoke time; any other global space bails via scan.
    let mut uniform_regions: Vec<UniformRegion> = Vec::new();
    let mut uniform_by_handle: HashMap<usize, usize> = HashMap::new();
    {
        let mut byte_offset = 0usize;
        for (h, g) in module.global_variables.iter() {
            let (space, writable) = match g.space {
                naga::ir::AddressSpace::Uniform => (crate::interp::Space::Uniform, false),
                naga::ir::AddressSpace::Storage { access }
                    if !access.contains(naga::ir::StorageAccess::ATOMIC)
                        && !type_contains_atomic(module, g.ty) =>
                {
                    (
                        crate::interp::Space::Storage,
                        access.contains(naga::ir::StorageAccess::STORE),
                    )
                }
                _ => continue,
            };
            let Some(binding) = &g.binding else { continue };
            let pointee = pointee_jtype(module, g.ty)?;
            let byte_len = ((pointee.packed_size() + 7) / 8) * 8;
            uniform_by_handle.insert(h.index(), uniform_regions.len());
            uniform_regions.push(UniformRegion {
                group: binding.group,
                binding: binding.binding,
                byte_len,
                byte_offset,
                slot_offset: 0,
                pointee,
                pointee_handle: crate::interp::pointee_handle(module, g.ty),
                space,
                writable,
            });
            byte_offset += byte_len;
        }
    }
    let uniform_total_bytes: usize = uniform_regions.iter().map(|r| r.byte_len).sum();
    if batch && uniform_regions.iter().any(|r| r.writable) {
        return None;
    }
    let mut handle_regions: Vec<HandleRegion> = Vec::new();
    let mut handle_by_handle: HashMap<usize, usize> = HashMap::new();
    for (h, g) in module.global_variables.iter() {
        if g.space != naga::ir::AddressSpace::Handle {
            continue;
        }
        let Some(binding) = &g.binding else { continue };
        handle_by_handle.insert(h.index(), handle_regions.len());
        handle_regions.push(HandleRegion {
            group: binding.group,
            binding: binding.binding,
            byte_offset: handle_regions.len() * 8,
            slot_offset: 0,
        });
    }
    let handle_total_slots = handle_regions.len();
    let mut storage_regions: Vec<StorageRegion> = Vec::new();
    let mut storage_by_handle: HashMap<usize, usize> = HashMap::new();
    for (h, g) in module.global_variables.iter() {
        let naga::ir::AddressSpace::Storage { access } = g.space else {
            continue;
        };
        if !access.contains(naga::ir::StorageAccess::ATOMIC) && !type_contains_atomic(module, g.ty) {
            continue;
        }
        if batch {
            return None;
        }
        let Some(binding) = &g.binding else { continue };
        let pointee = pointee_jtype(module, g.ty)?;
        storage_by_handle.insert(h.index(), storage_regions.len());
        storage_regions.push(StorageRegion {
            group: binding.group,
            binding: binding.binding,
            byte_offset: storage_regions.len() * 8,
            slot_offset: 0,
            pointee,
        });
    }
    let storage_total_slots = storage_regions.len();
    let _ = batch;
    if capture_keys
        .iter()
        .any(|(kind, idx, _)| *kind != 0 || *idx != entry_idx)
    {
        return None;
    }
    let reachable = reachable_functions(module, entry_idx)?;
    let entry = &module.entry_points[entry_idx];
    if scan_bail(
        module,
        &entry.function.expressions,
        &entry.function.body,
        true,
        !batch,
    )
    .is_none()
    {
        return None;
    }
    for &fi in &reachable {
        let f = module
            .functions
            .iter()
            .find(|(h, _)| h.index() == fi)
            .map(|(_, f)| f)?;
        if scan_bail(module, &f.expressions, &f.body, false, !batch).is_none() {
            return None;
        }
    }
    let mut fn_infos: HashMap<usize, FnInfo> = HashMap::new();
    let make_info = |func: &naga::ir::Function| -> Option<FnInfo> {
        let mut arg_tys = Vec::new();
        for a in &func.arguments {
            let t = jtype_of(module, a.ty)?;
            if t.contains_pointer() {
                return None;
            }
            arg_tys.push(t);
        }
        let result_ty = match &func.result {
            Some(r) => {
                let t = jtype_of(module, r.ty)?;
                if t.contains_pointer() {
                    return None;
                }
                Some(t)
            }
            None => None,
        };
        Some(FnInfo { arg_tys, result_ty })
    };
    let entry_info = match make_info(&entry.function) {
        Some(i) => i,
        None => {
            return None;
        }
    };
    for &fi in &reachable {
        let f = module
            .functions
            .iter()
            .find(|(h, _)| h.index() == fi)
            .map(|(_, f)| f)?;
        match make_info(f) {
            Some(info) => {
                fn_infos.insert(fi, info);
            }
            None => {
                return None;
            }
        }
    }
    let mut builder =
        JITBuilder::with_flags(&[], cranelift_module::default_libcall_names()).ok()?;
    for (name, f) in LIBM_F64_UNARY {
        builder.symbol(*name, *f as *const u8);
    }
    builder.symbol("pow", pow as *const u8);
    builder.symbol("powf", powf as *const u8);
    builder.symbol("atan2", atan2 as *const u8);
    builder.symbol("fmod", fmod as *const u8);
    builder.symbol("ldexp", ldexp as *const u8);
    builder.symbol("fmodf", fmodf as *const u8);
    builder.symbol(
        "recwgpu_half_roundtrip",
        recwgpu_half_roundtrip as *const u8,
    );
    builder.symbol("recwgpu_half_to_f32", recwgpu_half_to_f32_host as *const u8);
    builder.symbol(
        "recwgpu_f32_to_half_bits",
        recwgpu_f32_to_half_bits_host as *const u8,
    );
    builder.symbol("recwgpu_tex_load", recwgpu_tex_load_host as *const u8);
    builder.symbol("recwgpu_image_store", recwgpu_image_store_host as *const u8);
    builder.symbol("recwgpu_image_atomic", recwgpu_image_atomic_host as *const u8);
    builder.symbol("recwgpu_tex_sample", recwgpu_tex_sample_host as *const u8);
    builder.symbol("recwgpu_image_query", recwgpu_image_query_host as *const u8);
    let mut jit = JITModule::new(builder);
    let sig = packet_sig();
    let mut libcalls: HashMap<&'static str, cranelift_module::FuncId> = HashMap::new();
    let declare_lib = |jit: &mut JITModule,
                       libcalls: &mut HashMap<&'static str, cranelift_module::FuncId>,
                       name: &'static str,
                       params: &[Type],
                       ret: Type|
     -> Option<()> {
        let mut s = Signature::new(cranelift::codegen::isa::CallConv::Fast);
        for p in params {
            s.params.push(AbiParam::new(*p));
        }
        s.returns.push(AbiParam::new(ret));
        let id = jit.declare_function(name, Linkage::Import, &s).ok()?;
        libcalls.insert(name, id);
        Some(())
    };
    for (name, _) in LIBM_F64_UNARY {
        declare_lib(&mut jit, &mut libcalls, name, &[types::F64], types::F64)?;
    }
    declare_lib(
        &mut jit,
        &mut libcalls,
        "pow",
        &[types::F64, types::F64],
        types::F64,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "powf",
        &[types::F32, types::F32],
        types::F32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "atan2",
        &[types::F64, types::F64],
        types::F64,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "fmod",
        &[types::F64, types::F64],
        types::F64,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "ldexp",
        &[types::F64, types::I32],
        types::F64,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "fmodf",
        &[types::F32, types::F32],
        types::F32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_half_roundtrip",
        &[types::F32],
        types::F32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_half_to_f32",
        &[types::I32],
        types::F32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_f32_to_half_bits",
        &[types::F32],
        types::I32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_tex_load",
        &[
            types::I64,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I64,
        ],
        types::I32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_image_store",
        &[
            types::I64,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I64,
            types::I64,
            types::I64,
            types::I64,
        ],
        types::I32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_image_atomic",
        &[
            types::I64,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I32,
            types::I64,
            types::I64,
            types::I64,
            types::I64,
        ],
        types::I32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_image_query",
        &[types::I64, types::I32, types::I32, types::I64],
        types::I32,
    )?;
    declare_lib(
        &mut jit,
        &mut libcalls,
        "recwgpu_tex_sample",
        &[
            types::I64,
            types::I64,
            types::F32,
            types::F32,
            types::F32,
            types::I32,
            types::F32,
            types::I32,
            types::F32,
            types::F32,
            types::F32,
            types::F32,
            types::F32,
            types::I32,
            types::F32,
            types::I32,
            types::I64,
        ],
        types::I32,
    )?;
    let mut func_ids: HashMap<usize, cranelift_module::FuncId> = HashMap::new();
    for &fi in &reachable {
        let id = jit
            .declare_function(&format!("fn{fi}"), Linkage::Export, &sig)
            .ok()?;
        func_ids.insert(fi, id);
    }
    let entry_id = jit.declare_function("entry", Linkage::Export, &sig).ok()?;
    let mut comp = Compiler {
        module,
        entry_idx,
        func_ids,
        fn_infos,
        libcalls,
        captures: Vec::new(),
        deriv_sites: Vec::new(),
        capture_keys: capture_keys.clone(),
        uniform_regions,
        uniform_by_handle,
        uniform_total_bytes,
        handle_regions,
        handle_by_handle,
        handle_total_slots,
        storage_regions,
        storage_by_handle,
        storage_total_slots,
    };
    let mut ctrl = ControlPlane::default();
    for &fi in &reachable {
        let f = module
            .functions
            .iter()
            .find(|(h, _)| h.index() == fi)
            .map(|(_, f)| f)?;
        let info = comp.fn_infos.get(&fi)?.clone();
        let fid = comp.func_ids[&fi];
        if compile_function(
            &mut comp, &mut jit, fid, f, &info, false, &mut ctrl, false, batch,
        )
        .is_none()
        {
            return None;
        }
    }
    let entry_info_clone = FnInfo {
        arg_tys: entry_info.arg_tys.clone(),
        result_ty: entry_info.result_ty.clone(),
    };
    if compile_function(
        &mut comp,
        &mut jit,
        entry_id,
        &entry.function,
        &entry_info_clone,
        true,
        &mut ctrl,
        false,
        batch,
    )
    .is_none()
    {
        if batch {}
        return None;
    }
    let capture_entry_id = jit
        .declare_function("entry_capture", Linkage::Export, &sig)
        .ok()?;
    if !comp.captures.is_empty()
        && compile_function(
            &mut comp,
            &mut jit,
            capture_entry_id,
            &entry.function,
            &entry_info_clone,
            true,
            &mut ctrl,
            true,
            batch,
        )
        .is_none()
    {
        return None;
    }
    jit.finalize_definitions().ok()?;
    let raw_func_ptr = jit.get_finalized_function(entry_id) as usize;
    let (func_ptr, batch_func_ptr) = if batch {
        (0, raw_func_ptr)
    } else {
        (raw_func_ptr, 0)
    };
    let capture_func_ptr = if comp.captures.is_empty() {
        0
    } else {
        jit.get_finalized_function(capture_entry_id) as usize
    };
    let arg_tys = entry_info.arg_tys.clone();
    let uniform_base_slot: usize = arg_tys.iter().map(|t| t.lane_count()).sum::<usize>()
        + comp
            .deriv_sites
            .iter()
            .map(|s| s.ty.lane_count() * 2)
            .sum::<usize>()
        + comp.deriv_sites.len()
        + 1;
    let mut uniform_regions_final = comp.uniform_regions.clone();
    for r in uniform_regions_final.iter_mut() {
        r.slot_offset = uniform_base_slot + r.byte_offset / 8;
    }
    let handle_base_slot: usize = uniform_base_slot + comp.uniform_total_bytes / 8;
    let mut handle_regions_final = comp.handle_regions.clone();
    for (i, r) in handle_regions_final.iter_mut().enumerate() {
        r.slot_offset = handle_base_slot + i;
    }
    let storage_base_slot: usize = handle_base_slot + comp.handle_total_slots;
    let mut storage_regions_final = comp.storage_regions.clone();
    for (i, r) in storage_regions_final.iter_mut().enumerate() {
        r.slot_offset = storage_base_slot + i;
    }
    let in_slots: usize = storage_base_slot + comp.storage_total_slots;
    let out_slots: usize = entry_info
        .result_ty
        .as_ref()
        .map(|t| t.lane_count())
        .unwrap_or(0)
        + comp
            .captures
            .iter()
            .map(|c| c.ty.lane_count())
            .sum::<usize>();
    let outputs = {
        let mut v: Vec<OutputSlot> = Vec::new();
        if let Some(r) = &entry.function.result {
            if let Some(rt) = &entry_info.result_ty {
                collect_outputs(module, r.ty, rt, r.binding.as_ref(), 0, &mut v);
            }
        }
        v
    };
    let arg_slots: usize = arg_tys.iter().map(|t| t.lane_count()).sum();
    let deriv_site_lanes: Vec<usize> = comp.deriv_sites.iter().map(|s| s.ty.lane_count()).collect();
    let deriv_presence_base = arg_slots + deriv_site_lanes.iter().map(|n| n * 2).sum::<usize>();
    let result_lanes: usize = entry_info
        .result_ty
        .as_ref()
        .map(|t| t.lane_count())
        .unwrap_or(0);
    let capture_lanes: Vec<usize> = comp.captures.iter().map(|c| c.ty.lane_count()).collect();
    Some(Arc::new(CompiledEntry {
        func_ptr,
        arg_tys,
        result_ty: entry_info.result_ty.clone(),
        captures: comp.captures.clone(),
        deriv_sites: comp.deriv_sites.clone(),
        in_slots,
        out_slots,
        entry_idx,
        outputs,
        uniform_regions: uniform_regions_final,
        handle_regions: handle_regions_final,
        storage_regions: storage_regions_final,
        arg_slots,
        deriv_presence_base,
        deriv_site_lanes,
        result_lanes,
        capture_lanes,
        capture_func_ptr,
        batch_func_ptr,
        batch_in_slots: if batch { in_slots * 4 } else { 0 },
        batch_out_slots: if batch { (out_slots + 1) * 4 } else { 0 },
    }))
}

fn val_lane_kind(v: &Val) -> Lane {
    match v {
        Val::F32(_) => Lane::F32,
        Val::F64(_) => Lane::F64,
        Val::I32(_) => Lane::S32,
        Val::U32(_) => Lane::U32,
        Val::I64(_) => Lane::S64,
        Val::U64(_) => Lane::U64,
        Val::Bool(_) => Lane::Bool,
        _ => Lane::U64,
    }
}

fn arc_clone_raw<T>(p: *const T) -> Arc<T> {
    let md = std::mem::ManuallyDrop::new(unsafe { Arc::from_raw(p) });
    (*md).clone()
}

#[allow(clippy::too_many_arguments)]
extern "C" fn recwgpu_image_store_host(
    tex: *const crate::types::TextureViewInner,
    x: i32,
    y: i32,
    z: i32,
    layer: i32,
    count: i32,
    kind: i32,
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
) -> i32 {
    let view = arc_clone_raw(tex);
    let coord = match view.dimension {
        wgpu::TextureViewDimension::D1 => Val::I32(x),
        wgpu::TextureViewDimension::D2 => Val::Vec(vec![Val::I32(x), Val::I32(y)]),
        _ => Val::Vec(vec![Val::I32(x), Val::I32(y), Val::I32(z)]),
    };
    let layer = if matches!(view.dimension, wgpu::TextureViewDimension::D3) {
        None
    } else {
        Some(layer)
    };
    let raw = [v0, v1, v2, v3];
    let comps: Vec<Val> = (0..count.max(1) as usize)
        .map(|i| match kind {
            0 => Val::F32(f32::from_bits(raw[i] as u32)),
            1 => Val::I32(raw[i] as i32),
            _ => Val::U32(raw[i] as u32),
        })
        .collect();
    let value = if comps.len() == 1 {
        comps[0].clone()
    } else {
        Val::Vec(comps)
    };
    crate::texture::image_store_value(&Val::Texture(view), &coord, layer, &value);
    0
}

#[allow(clippy::too_many_arguments)]
extern "C" fn recwgpu_image_atomic_host(
    tex: *const crate::types::TextureViewInner,
    x: i32,
    y: i32,
    z: i32,
    layer: i32,
    fun: i32,
    count: i32,
    kind: i32,
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
) -> i32 {
    use naga::ir::AtomicFunction as Fun;

    let view = arc_clone_raw(tex);
    let coord = match view.dimension {
        wgpu::TextureViewDimension::D1 => Val::I32(x),
        wgpu::TextureViewDimension::D2 => Val::Vec(vec![Val::I32(x), Val::I32(y)]),
        _ => Val::Vec(vec![Val::I32(x), Val::I32(y), Val::I32(z)]),
    };
    let layer = if matches!(view.dimension, wgpu::TextureViewDimension::D3) {
        None
    } else {
        Some(layer)
    };
    let fun = match fun {
        0 => Fun::Add,
        1 => Fun::Subtract,
        2 => Fun::And,
        3 => Fun::ExclusiveOr,
        4 => Fun::InclusiveOr,
        5 => Fun::Min,
        6 => Fun::Max,
        _ => Fun::Exchange { compare: None },
    };
    let raw = [v0, v1, v2, v3];
    let comps: Vec<Val> = (0..count.max(1) as usize)
        .map(|i| match kind {
            0 => Val::F32(f32::from_bits(raw[i] as u32)),
            1 => Val::I32(raw[i] as i32),
            _ => Val::U32(raw[i] as u32),
        })
        .collect();
    let value = if comps.len() == 1 {
        comps[0].clone()
    } else {
        Val::Vec(comps)
    };
    crate::texture::image_atomic(&Val::Texture(view), &coord, layer, fun, &value);
    0
}

#[allow(clippy::too_many_arguments)]
extern "C" fn recwgpu_tex_load_host(
    tex: *const crate::types::TextureViewInner,
    x: i32,
    y: i32,
    z: i32,
    layer: i32,
    mip: i32,
    out: *mut u64,
) -> i32 {
    let view = arc_clone_raw(tex);
    let coord = match view.dimension {
        wgpu::TextureViewDimension::D1 => Val::I32(x),
        wgpu::TextureViewDimension::D2 => Val::Vec(vec![Val::I32(x), Val::I32(y)]),
        _ => Val::Vec(vec![Val::I32(x), Val::I32(y), Val::I32(z)]),
    };
    let layer_opt = if matches!(view.dimension, wgpu::TextureViewDimension::D3) {
        None
    } else {
        Some(layer)
    };
    let result = crate::texture::image_load(
        &Val::Texture(view),
        &coord,
        layer_opt,
        mip.max(0) as u32,
        None,
    );
    for (i, s) in result.flat_scalars().iter().enumerate() {
        unsafe {
            *out.add(i) = scalar_slot(s, val_lane_kind(s));
        }
    }
    0
}

#[allow(clippy::too_many_arguments)]
extern "C" fn recwgpu_tex_sample_host(
    tex: *const crate::types::TextureViewInner,
    samp: *const crate::types::SamplerInner,
    u: f32,
    v: f32,
    w: f32,
    layer: i32,
    lod: f32,
    mode: i32,
    dudx: f32,
    dvdx: f32,
    dudy: f32,
    dvdy: f32,
    bias: f32,
    clamp_to_edge: i32,
    depth_ref: f32,
    has_depth_ref: i32,
    out: *mut u64,
) -> i32 {
    if tex.is_null() || samp.is_null() {
        return 0;
    }
    let view = unsafe { &*tex };
    let sampler = unsafe { &*samp };
    let lod_val = match mode {
        1 => {
            crate::texture::lod_from_grads(
                &view,
                &Val::Vec(vec![Val::F32(dudx), Val::F32(dvdx)]),
                &Val::Vec(vec![Val::F32(dudy), Val::F32(dvdy)]),
            ) + bias
        }
        2 => crate::texture::lod_from_grads(
            &view,
            &Val::Vec(vec![Val::F32(dudx), Val::F32(dvdx)]),
            &Val::Vec(vec![Val::F32(dudy), Val::F32(dvdy)]),
        ),
        _ => lod,
    };
    let sampled = crate::texture::sample_texture_level(
        &view,
        &sampler,
        lod_val,
        [u, v, w],
        layer,
        clamp_to_edge != 0,
    );
    if has_depth_ref != 0 {
        if let Some(cmp) = sampler.compare {
            let pass = crate::texture::compare_fn(cmp, sampled[0], depth_ref);
            unsafe {
                *out = if pass { 1.0f32.to_bits() as u64 } else { 0 };
            }
            return 0;
        }
    }
    for i in 0..4 {
        unsafe {
            *out.add(i) = sampled[i].to_bits() as u64;
        }
    }
    0
}

extern "C" fn recwgpu_image_query_host(
    tex: *const crate::types::TextureViewInner,
    kind: i32,
    level: i32,
    out: *mut u64,
) -> i32 {
    if tex.is_null() {
        return 0;
    }
    let view = unsafe { &*tex };
    let values: [u64; 3] = match kind {
        0 => {
            let mip = level.max(0) as u32;
            let idx = ((view.base_mip_level + mip) as usize)
                .min(view.texture.levels.len().saturating_sub(1));
            let (w, h, d) = view.texture.level_dims(idx as u32);
            [w as u64, h as u64, d as u64]
        }
        1 => [view.texture.mip_level_count as u64, 0, 0],
        2 => [
            view.texture
                .levels
                .first()
                .map(|l| l.depth_layers)
                .unwrap_or(1) as u64,
            0,
            0,
        ],
        _ => [view.texture.sample_count as u64, 0, 0],
    };
    for (i, v) in values.iter().enumerate() {
        unsafe {
            *out.add(i) = *v;
        }
    }
    0
}

extern "C" fn recwgpu_half_to_f32_host(bits: i32) -> f32 {
    half_to_f32(bits as u16)
}

extern "C" fn recwgpu_f32_to_half_bits_host(x: f32) -> i32 {
    crate::interp::f32_to_half(x) as i32
}

#[derive(Clone)]
struct FnInfoClone(FnInfo);

fn local_pointee(module: &NagaModule, ty: Handle<naga::ir::Type>) -> Option<JType> {
    match &module.types[ty].inner {
        TypeInner::Pointer { base, .. } => pointee_jtype(module, *base),
        TypeInner::ValuePointer { .. } => pointee_jtype(module, ty),
        _ => jtype_of(module, ty),
    }
}

fn compile_function<'m>(
    comp: &mut Compiler<'m>,
    jit: &mut JITModule,
    func_id: cranelift_module::FuncId,
    func: &'m naga::ir::Function,
    info: &FnInfo,
    is_entry: bool,
    ctrl: &mut ControlPlane,
    early_exit: bool,
    batch: bool,
) -> Option<()> {
    let mut ctx = Context::new();
    ctx.func = Function::new();
    ctx.func.signature = packet_sig();
    let mut fctx = FunctionBuilderContext::new();
    {
        let module_ref = comp.module;
        let entry_idx_c = comp.entry_idx;
        let mut builder0 = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let entry_block0 = builder0.create_block();
        builder0.append_block_params_for_function_params(entry_block0);
        builder0.switch_to_block(entry_block0);
        builder0.seal_block(entry_block0);
        let dummy_val = builder0.ins().iconst(types::I32, 0);
        let exit_placeholder = builder0.create_block();
        let mut tr = FnTranslator {
            comp,
            jit,
            builder: builder0,
            module: module_ref,
            arena: &func.expressions,
            is_entry,
            entry_idx: entry_idx_c,
            arg_tys: info.arg_tys.clone(),
            arg_vals: Vec::new(),
            local_map: HashMap::new(),
            cache: HashMap::new(),
            type_cache: HashMap::new(),
            call_result_tys: HashMap::new(),
            call_results: HashMap::new(),
            exit_block: exit_placeholder,
            exit_result_lanes: Vec::new(),
            capture_slots: Vec::new(),
            capture_by_expr: HashMap::new(),
            deriv_loaded: Vec::new(),
            deriv_by_operand: HashMap::new(),
            use_neighbour: dummy_val,
            loop_stack: Vec::new(),
            temp_in: None,
            temp_out: None,
            in_ptr: dummy_val,
            atomic_results: HashMap::new(),
            uniform_base_bytes: 0,
            handle_base_bytes: 0,
            storage_base_bytes: 0,
            early_exit,
            batch,
            pred_conds: Vec::new(),
            loop_break_stack: Vec::new(),
            pred_ret_slot: None,
            pred_ret_mask_slot: None,
            pred_kill_slot: None,
        };
        let result_lanes: Vec<Lane> = info
            .result_ty
            .as_ref()
            .map(|t| t.lane_kinds())
            .unwrap_or_default();
        tr.exit_result_lanes = result_lanes.clone();
        tr.call_result_tys = collect_call_result_tys(tr.module, func, &tr.comp.fn_infos);
        let entry_block = entry_block0;
        let params = tr.builder.block_params(entry_block).to_vec();
        let in_ptr = params[0];
        tr.in_ptr = in_ptr;
        let out_ptr = params[1];
        let exit_block = tr.exit_block;
        tr.builder.append_block_param(exit_block, types::I32);
        for lane in &result_lanes {
            let pt = if batch {
                lane.batch_type().expect("batch lane")
            } else {
                lane.crtype()
            };
            tr.builder.append_block_param(exit_block, pt);
        }
        let mut arg_vals = Vec::with_capacity(info.arg_tys.len());
        let mut off = 0u32;
        for aty in &info.arg_tys {
            let lanes = aty
                .lane_kinds()
                .iter()
                .enumerate()
                .map(|(i, l)| tr.ld(in_ptr, off + (i * 8) as u32, *l))
                .collect();
            arg_vals.push(JVal {
                ty: aty.clone(),
                lanes,
            });
            off += (aty.lane_count() * 8) as u32;
        }
        tr.arg_vals = arg_vals;
        if batch && !result_lanes.is_empty() {
            let rs =
                tr.builder
                    .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                        cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                        (result_lanes.len() * 32) as u32,
                        4,
                    ));
            let ms =
                tr.builder
                    .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                        cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                        (result_lanes.len() * 32) as u32,
                        4,
                    ));
            let raddr = tr.builder.ins().stack_addr(types::I64, rs, 0);
            let maddr = tr.builder.ins().stack_addr(types::I64, ms, 0);
            for (i, lane) in result_lanes.iter().enumerate() {
                let z = tr.lz(*lane);
                tr.st(raddr, (i * 8) as u32, *lane, z);
                let zm = tr.lz(Lane::S32);
                tr.st(maddr, (i * 8) as u32, Lane::S32, zm);
            }
            tr.pred_ret_slot = Some(rs);
            tr.pred_ret_mask_slot = Some(ms);
        }
        if batch && is_entry {
            let ks =
                tr.builder
                    .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                        cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                        32,
                        4,
                    ));
            let kaddr = tr.builder.ins().stack_addr(types::I64, ks, 0);
            let kz = tr.lz(Lane::S32);
            tr.st(kaddr, 0, Lane::S32, kz);
            tr.pred_kill_slot = Some(ks);
        }
        if !is_entry {
            tr.uniform_base_bytes = off as i64 + 8;
            tr.handle_base_bytes = tr.uniform_base_bytes + tr.comp.uniform_total_bytes as i64;
            tr.storage_base_bytes = tr.handle_base_bytes + (tr.comp.handle_total_slots * 8) as i64;
        }
        for (lh, local) in func.local_variables.iter() {
            let pointee = local_pointee(tr.module, local.ty)?;
            let slot =
                tr.builder
                    .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                        cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                        (pointee.packed_size().max(8) * if batch { 4 } else { 1 }) as u32,
                        3,
                    ));
            tr.local_map.insert(lh.index(), (slot, pointee.clone()));
        }
        tr.use_neighbour = tr.builder.ins().iconst(types::I32, 0);
        if is_entry {
            let mut sites: Vec<DerivSpec> = Vec::new();
            let mut by_operand: HashMap<usize, usize> = HashMap::new();
            let mut operand_tys: HashMap<usize, JType> = HashMap::new();
            for (h, e) in tr.arena.iter() {
                let operand: Option<Handle<Expression>> = match e {
                    Expression::Derivative { expr, .. } => Some(*expr),
                    Expression::ImageSample {
                        coordinate, level, ..
                    } if matches!(
                        level,
                        naga::ir::SampleLevel::Auto
                            | naga::ir::SampleLevel::Bias(_)
                            | naga::ir::SampleLevel::Gradient { .. }
                    ) =>
                    {
                        Some(*coordinate)
                    }
                    _ => None,
                };
                if let Some(expr) = operand {
                    let oi = expr.index();
                    if !by_operand.contains_key(&oi) {
                        let Some(ty) = tr.ty_of(tr.arena, expr) else {
                            return None;
                        };
                        by_operand.insert(oi, sites.len());
                        operand_tys.insert(oi, ty.clone());
                        sites.push(DerivSpec {
                            operand_expr: oi,
                            ty,
                        });
                    }
                    let _ = h;
                }
            }
            let mut specs: Vec<CaptureSpec> = Vec::new();
            let mut capture_keys: Vec<CaptureKey> = tr.comp.capture_keys.iter().copied().collect();
            capture_keys.sort();
            for key in capture_keys {
                let Some(ty) = operand_tys.get(&key.2) else {
                    return None;
                };
                let ty = ty.clone();
                specs.push(CaptureSpec { key, ty });
            }
            tr.comp.deriv_sites = sites.clone();
            tr.comp.captures = specs.clone();
            tr.deriv_by_operand = by_operand;
            let total_deriv_lanes: usize = sites.iter().map(|s| s.ty.lane_count()).sum();
            let arg_total = off as usize;
            let mut doff = arg_total;
            let mut loaded = Vec::with_capacity(sites.len());
            for site in &sites {
                let n = site.ty.lane_count();
                let kinds = site.ty.lane_kinds();
                let x = kinds
                    .iter()
                    .enumerate()
                    .map(|(i, l)| tr.ld(in_ptr, (doff + i * 8) as u32, *l))
                    .collect();
                let y = kinds
                    .iter()
                    .enumerate()
                    .map(|(i, l)| tr.ld(in_ptr, (doff + n * 8 + i * 8) as u32, *l))
                    .collect();
                loaded.push(DerivLoaded {
                    x,
                    y,
                    present: tr.builder.ins().iconst(types::I32, 0),
                });
                doff += 2 * n * 8;
            }
            let presence_base = arg_total / 8 + total_deriv_lanes * 2;
            for (i, l) in loaded.iter_mut().enumerate() {
                l.present = tr.ld(in_ptr, ((presence_base + i) * 8) as u32, Lane::S32);
            }
            tr.use_neighbour = tr.ld(
                in_ptr,
                ((presence_base + sites.len()) * 8) as u32,
                Lane::S32,
            );
            tr.uniform_base_bytes = ((presence_base + sites.len() + 1) * 8) as i64;
            tr.handle_base_bytes = tr.uniform_base_bytes + tr.comp.uniform_total_bytes as i64;
            tr.storage_base_bytes = tr.handle_base_bytes + (tr.comp.handle_total_slots * 8) as i64;
            tr.deriv_loaded = loaded;
            let mut by_expr: HashMap<usize, usize> = HashMap::new();
            let mut slots = Vec::with_capacity(specs.len());
            for (si, spec) in specs.iter().enumerate() {
                by_expr.insert(spec.key.2, si);
                let slot =
                    tr.builder
                        .create_sized_stack_slot(cranelift::codegen::ir::StackSlotData::new(
                            cranelift::codegen::ir::StackSlotKind::ExplicitSlot,
                            (((spec.ty.lane_count() + 1) * 8).max(8) * if batch { 4 } else { 1 })
                                as u32,
                            3,
                        ));
                let addr = tr.builder.ins().stack_addr(types::I64, slot, 0);
                for (i, lane) in spec.ty.lane_kinds().iter().enumerate() {
                    let z = tr.lz(*lane);
                    tr.st(addr, (i * 8) as u32, *lane, z);
                }
                let z = tr.lz(Lane::S32);
                tr.st(addr, (spec.ty.lane_count() * 8) as u32, Lane::S32, z);
                slots.push(CaptureSlot {
                    spec_idx: si,
                    slot,
                    ty: spec.ty.clone(),
                });
            }
            tr.capture_by_expr = by_expr;
            tr.capture_slots = slots;
        }
        for (lh, local) in func.local_variables.iter() {
            let (slot, pointee) = tr.local_map.get(&lh.index())?.clone();
            let addr = tr.builder.ins().stack_addr(types::I64, slot, 0);
            let zeros = tr.zero_lanes(&pointee);
            let zv = JVal {
                ty: pointee.clone(),
                lanes: zeros,
            };
            tr.store_to(addr, &zv);
            if let Some(init) = local.init {
                let v = tr.eval(tr.arena, init)?;
                tr.store_to(addr, &v);
                tr.cache.clear();
            }
        }
        let diverted = match tr.tr_block(&func.body) {
            Some(d) => d,
            None => {
                return None;
            }
        };
        if !diverted {
            let zeros = tr.zero_result_lanes();
            let lanes = if tr.batch && tr.pred_ret_slot.is_some() {
                tr.pred_merge(zeros)?
            } else {
                zeros
            };
            tr.jump_exit(0, &lanes);
        }
        tr.builder.switch_to_block(tr.exit_block);
        tr.builder.seal_block(tr.exit_block);
        let eparams = tr.builder.block_params(tr.exit_block).to_vec();
        for (i, lane) in result_lanes.iter().enumerate() {
            tr.st(out_ptr, (i * 8) as u32, *lane, eparams[1 + i]);
        }
        if is_entry {
            let mut coff = result_lanes.len();
            for cs in &tr.capture_slots {
                let addr = tr.builder.ins().stack_addr(types::I64, cs.slot, 0);
                if batch {
                    for (i, lane) in cs.ty.lane_kinds().iter().enumerate() {
                        for px in 0..4u32 {
                            let v =
                                load_lane(&mut tr.builder, addr, (i * 32) as u32 + px * 4, *lane);
                            store_lane(
                                &mut tr.builder,
                                out_ptr,
                                ((coff + i) * 32) as u32 + px * 4,
                                *lane,
                                v,
                            );
                        }
                    }
                } else {
                    for (i, lane) in cs.ty.lane_kinds().iter().enumerate() {
                        let v = load_lane(&mut tr.builder, addr, (i * 8) as u32, *lane);
                        store_lane(&mut tr.builder, out_ptr, ((coff + i) * 8) as u32, *lane, v);
                    }
                }
                coff += cs.ty.lane_count();
            }
            if batch {
                if let Some(ks) = tr.pred_kill_slot {
                    let kaddr = tr.builder.ins().stack_addr(types::I64, ks, 0);
                    let mask = tr.ld(kaddr, 0, Lane::S32);
                    tr.st(out_ptr, (coff * 8) as u32, Lane::S32, mask);
                }
            }
        }
        tr.builder.ins().return_(&[eparams[0]]);
        tr.builder.finalize();
    }
    ctx.compile(&*jit.isa(), ctrl).ok()?;
    jit.define_function(func_id, &mut ctx).ok()?;
    jit.clear_context(&mut ctx);
    Some(())
}

#[cfg(test)]
mod vector_spike_tests {
    use cranelift::codegen::ir::{AbiParam, InstBuilder, Signature};
    use cranelift::frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift::prelude::types;
    use cranelift_module::{Linkage, Module};

    use crate::interp::Val;

    #[test]
    fn f32x4_vector_codegen() {
        let vec_ty = types::F32.by(4).expect("f32x4 type");
        assert!(vec_ty.is_vector());
        let mut sig = Signature::new(cranelift::codegen::isa::CallConv::Fast);
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        let builder =
            cranelift_jit::JITBuilder::with_flags(&[], cranelift_module::default_libcall_names())
                .expect("jit builder");
        let mut module = cranelift_jit::JITModule::new(builder);
        let func_id = module
            .declare_function("vec4_op", Linkage::Export, &sig)
            .expect("declare");
        let mut ctx = cranelift::codegen::Context::new();
        ctx.func.signature = sig;
        let mut fctx = FunctionBuilderContext::new();
        {
            let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fctx);
            let entry = fb.create_block();
            fb.append_block_params_for_function_params(entry);
            fb.switch_to_block(entry);
            fb.seal_block(entry);
            let params = fb.block_params(entry).to_vec();
            let flags = cranelift::codegen::ir::MemFlags::new();
            let a = fb.ins().load(vec_ty, flags, params[0], 0);
            let b = fb.ins().load(vec_ty, flags, params[1], 0);
            let product = fb.ins().fmul(a, b);
            let result = fb.ins().fadd(product, b);
            fb.ins().store(flags, result, params[2], 0);
            fb.ins().return_(&[]);
            fb.finalize();
        }
        let mut ctrl = cranelift_control::ControlPlane::default();
        ctx.compile(&*module.isa(), &mut ctrl).expect("compile");
        module.define_function(func_id, &mut ctx).expect("define");
        module.finalize_definitions().expect("finalize");
        let ptr = module.get_finalized_function(func_id);
        type VecFn = unsafe extern "C" fn(*const f32, *const f32, *mut f32);
        let f: VecFn = unsafe { std::mem::transmute(ptr) };
        let a = [1.5f32, -2.0, 3.25, 0.5];
        let b = [4.0f32, 0.25, -1.0, 2.0];
        let mut out = [0.0f32; 4];
        unsafe { f(a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(out, [10.0, -0.25, -4.25, 3.0]);
    }

    fn compile_fragment(src: &str) -> Option<std::sync::Arc<crate::jit::CompiledEntry>> {
        let module = naga::front::wgsl::parse_str(src).expect("parse wgsl");
        let entry_idx = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs_main")
            .expect("fragment entry");
        let capture_keys: std::collections::HashSet<(u8, usize, usize)> = std::collections::HashSet::new();
        crate::jit::compile_entry(&module, entry_idx, &capture_keys)
    }

    #[test]
    fn read_only_storage_compiles() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            @group(0) @binding(0) var<storage, read> data: array<vec4<f32>, 4>;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                return data[1] + vec4<f32>(in.p, 0.0, 0.0);
            }
        "#;

        assert!(compile_fragment(SRC).is_some(), "read-only storage should JIT");
    }

    #[test]
    fn read_only_storage_shapes_compile() {
        const SRC: &str = r#"
            struct Data { values: array<vec4<f32>, 8>, scale: f32 };
            @group(0) @binding(0) var<storage, read> data: Data;
            @group(0) @binding(1) var<storage, read> extra: array<vec4<f32>, 4>;
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let i = u32(abs(in.p.x) * 32.0) % 8u;
                let j = u32(abs(in.p.y) * 16.0) % 4u;
                return data.values[i] * data.scale + extra[j];
            }
        "#;

        assert!(compile_fragment(SRC).is_some(), "dynamic storage indexing should JIT");
    }

    #[test]
    fn storage_texture_store_compiles() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            @group(0) @binding(0) var tex: texture_storage_2d<rgba8unorm, write>;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                textureStore(tex, vec2<i32>(i32(in.pos.x), i32(in.pos.y)), vec4<f32>(in.p, 0.0, 1.0));
                return vec4<f32>(in.p, 0.0, 1.0);
            }
        "#;

        assert!(compile_fragment(SRC).is_some(), "image store should JIT");
    }

    #[test]
    fn storage_texture_atomic_compiles() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            @group(0) @binding(0) var tex: texture_storage_2d<r32uint, atomic>;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                textureAtomicAdd(tex, vec2<i32>(i32(in.pos.x), i32(in.pos.y)), 1u);
                return vec4<f32>(in.p, 0.0, 1.0);
            }
        "#;

        assert!(compile_fragment(SRC).is_some(), "image atomic should JIT");
    }

    #[test]
    fn atomic_storage_compiles() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            @group(0) @binding(0) var<storage, read_write> counter: atomic<u32>;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let old = atomicAdd(&counter, 1u);
                return vec4<f32>(f32(old), in.p, 1.0);
            }
        "#;

        assert!(compile_fragment(SRC).is_some(), "atomic storage should JIT");
    }

    #[test]
    fn read_write_storage_compiles() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            @group(0) @binding(0) var<storage, read_write> data: array<vec4<f32>, 4>;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                data[1] = vec4<f32>(in.p, 0.0, 1.0);
                return data[1];
            }
        "#;

        assert!(compile_fragment(SRC).is_some(), "read-write storage should JIT");
    }

    #[test]
    fn batch4_smoke_shader_matches_scalar() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            struct Globals { tint: vec4<f32> };
            @group(0) @binding(0) var<uniform> G: Globals;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let d = length(in.p * vec2<f32>(32.0, 24.0)) - 8.0;
                let w = fwidth(d);
                let a = 1.0 - smoothstep(-w, w, d);
                return vec4<f32>(G.tint.x * a, 0.0, 0.0, a);
            }
        "#;
        let module = naga::front::wgsl::parse_str(SRC).expect("parse wgsl");
        let entry_idx = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs_main")
            .expect("fragment entry");
        let deriv_operand = module.entry_points[entry_idx]
            .function
            .expressions
            .iter()
            .find_map(|(_, e)| match e {
                naga::ir::Expression::Derivative { expr, .. } => Some(expr.index()),
                _ => None,
            })
            .expect("derivative operand");
        let capture_keys: std::collections::HashSet<(u8, usize, usize)> =
            std::collections::HashSet::from([(0u8, entry_idx, deriv_operand)]);
        let scalar =
            crate::jit::compile_entry(&module, entry_idx, &capture_keys).expect("scalar compile");
        let batch = crate::jit::compile_entry_batch(&module, entry_idx, &capture_keys)
            .expect("batch compile");
        let ps: [(f32, f32); 4] = [
            (0.0, 0.0),
            (0.03125, 0.0),
            (0.0, 0.0416667),
            (0.03125, 0.0416667),
        ];
        let d_of = |p: (f32, f32)| -> f32 {
            let x = p.0 * 32.0;
            let y = p.1 * 24.0;
            (x * x + y * y).sqrt() - 8.0
        };
        let mut scalar_out = Vec::new();
        for &p in &ps {
            let mut packet = vec![0u64; scalar.total_in_slots()];
            let arg_vals = [p.0, p.1, 0.0, 1.0, p.0, p.1];
            for (i, v) in arg_vals.iter().enumerate() {
                packet[i] = v.to_bits() as u64;
            }
            packet[10] = 0.5f32.to_bits() as u64;
            let dx = d_of((p.0 + 0.03125, p.1));
            let dy = d_of((p.0, p.1 + 0.0416667));
            let xm = vec![((0u8, entry_idx, deriv_operand), Val::F32(dx))];
            let ym = vec![((0u8, entry_idx, deriv_operand), Val::F32(dy))];
            let mut out = vec![0u64; scalar.out_slots()];
            let (result, killed, _) =
                scalar.invoke_packet_buf(&mut packet, &mut out, Some((&xm, &ym)));
            assert!(!killed);
            let elems = result.expect("scalar result").flat_scalars();
            scalar_out.push(elems.iter().map(|v| v.as_f32()).collect::<Vec<f32>>());
        }
        // batch packet: lanes [pos(4), p(2), deriv_x, deriv_y, presence, use_neighbour]
        let mut in_packet = vec![0u64; batch.batch_in_slots()];
        let mut pack_lane = |in_packet: &mut [u64], lane: usize, values: [f32; 4]| {
            for (px, v) in values.iter().enumerate() {
                in_packet[lane * 4 + px / 2] |= (v.to_bits() as u64) << ((px % 2) * 32);
            }
        };
        for (px, &p) in ps.iter().enumerate() {
            let vals = [p.0, p.1, 0.0, 1.0, p.0, p.1];
            for (lane, v) in vals.iter().enumerate() {
                in_packet[lane * 4 + px / 2] |= (v.to_bits() as u64) << ((px % 2) * 32);
            }
            let _ = pack_lane;
        }
        let dxs: [f32; 4] = std::array::from_fn(|i| d_of((ps[i].0 + 0.03125, ps[i].1)));
        let dys: [f32; 4] = std::array::from_fn(|i| d_of((ps[i].0, ps[i].1 + 0.0416667)));
        for (px, v) in dxs.iter().enumerate() {
            in_packet[6 * 4 + px / 2] |= (v.to_bits() as u64) << ((px % 2) * 32);
        }
        for (px, v) in dys.iter().enumerate() {
            in_packet[7 * 4 + px / 2] |= (v.to_bits() as u64) << ((px % 2) * 32);
        }
        for slot in [8usize, 9] {
            in_packet[slot * 4] = 0x0000_0001_0000_0001;
            in_packet[slot * 4 + 1] = 0x0000_0001_0000_0001;
        }
        for px in 0..4usize {
            in_packet[40 + px * 4] = 0.5f32.to_bits() as u64;
        }
        let mut out_packet = vec![0u64; batch.batch_out_slots()];
        let killed = batch.run_batch4(&in_packet, &mut out_packet);
        assert!(!killed);
        let outcomes = batch.outcome_from_packet_batch(&out_packet);
        for px in 0..4 {
            let got = outcomes[px].colors[0].1;
            for i in 0..4 {
                let want = scalar_out[px][i];
                let dbits = (got[i].to_bits() as i32).abs_diff(want.to_bits() as i32);
                assert!(
                    dbits <= 1,
                    "pixel {px} lane {i}: batch {} scalar {want} (bits diff {dbits})",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn batch4_branch_loop_matches_scalar() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec4<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut;
                o.pos = vec4<f32>(pos, 0.0, 1.0);
                o.col = vec4<f32>(0.2, 0.4, 0.6, 1.0);
                return o;
            }
            fn tri(p: vec2<f32>) -> f32 {
                var acc = 0.0;
                for (var i = 0; i < 4; i++) {
                    acc += p.x * f32(i) + p.y * 0.25;
                    if (i == 0) {
                        return acc;
                    }
                }
                return acc * 0.5;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let t = tri(in.pos.xy);
                let g = clamp(t * 0.1, 0.0, 1.0);
                return vec4<f32>(in.col.rgb * g, 1.0);
            }
        "#;
        let module = naga::front::wgsl::parse_str(SRC).expect("parse wgsl");
        let entry_idx = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs_main")
            .expect("fragment entry");
        let scalar =
            crate::jit::compile_entry(&module, entry_idx, &std::collections::HashSet::new())
                .expect("scalar compile");
        let batch = crate::jit::compile_entry_inner(
            &module,
            entry_idx,
            &std::collections::HashSet::new(),
            true,
        )
        .expect("batch compile");
        let pixels: [([f32; 4], [f32; 4]); 4] = [
            ([0.0, 0.0, 0.0, 1.0], [0.2, 0.4, 0.6, 1.0]),
            ([0.5, 0.25, 0.0, 1.0], [0.5, 0.25, 0.75, 1.0]),
            ([0.02, -0.5, 0.0, 1.0], [0.9, 0.1, 0.3, 1.0]),
            ([1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.5, 1.0]),
        ];
        let mut scalar_out = Vec::new();
        for (pos, col) in &pixels {
            let arg = Val::Struct(vec![
                Val::Vec(pos.iter().map(|v| Val::F32(*v)).collect()),
                Val::Vec(col.iter().map(|v| Val::F32(*v)).collect()),
            ]);
            let (result, killed, _) = scalar.invoke(&[arg], None);
            assert!(!killed);
            let elems = result.expect("scalar result").flat_scalars();
            scalar_out.push(elems.iter().map(|v| v.as_f32()).collect::<Vec<f32>>());
        }
        let mut in_packet = vec![0u64; batch.batch_in_slots()];
        for (px, (pos, col)) in pixels.iter().enumerate() {
            let vals = [
                pos[0], pos[1], pos[2], pos[3], col[0], col[1], col[2], col[3],
            ];
            for (lane, v) in vals.iter().enumerate() {
                in_packet[lane * 4 + px / 2] |= (v.to_bits() as u64) << ((px % 2) * 32);
            }
        }
        let mut out_packet = vec![0u64; batch.batch_out_slots()];
        let killed = batch.run_batch4(&in_packet, &mut out_packet);
        assert!(
            !killed,
            "batch killed (loop overflow fallback expected to be false here)"
        );
        let outcomes = batch.outcome_from_packet_batch(&out_packet);
        for px in 0..4 {
            let got = outcomes[px].colors[0].1;
            for i in 0..4 {
                let want = scalar_out[px][i];
                let dbits = (got[i].to_bits() as i32).abs_diff(want.to_bits() as i32);
                assert!(
                    dbits <= 1,
                    "pixel {px} lane {i}: batch {} scalar {want} (bits diff {dbits})",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn batch4_ifreturn_matches_scalar() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec4<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut;
                o.pos = vec4<f32>(pos, 0.0, 1.0);
                o.col = vec4<f32>(pos.x, pos.y, 0.5, 1.0);
                return o;
            }
            fn enc(c: f32) -> f32 {
                if (c <= 0.0031308) {
                    return c * 12.92;
                }
                return 1.055 * pow(c, 0.4166667) - 0.055;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let v = enc(in.col.x);
                return vec4<f32>(v, in.col.y, 0.25, 1.0);
            }
        "#;
        let module = naga::front::wgsl::parse_str(SRC).expect("parse wgsl");
        let entry_idx = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs_main")
            .expect("fragment entry");
        let scalar =
            crate::jit::compile_entry(&module, entry_idx, &std::collections::HashSet::new())
                .expect("scalar compile");
        let batch = crate::jit::compile_entry_inner(
            &module,
            entry_idx,
            &std::collections::HashSet::new(),
            true,
        )
        .expect("batch compile");
        let pixels: [([f32; 4], [f32; 4]); 4] = [
            ([0.0, 0.1, 0.0, 1.0], [0.0, 0.1, 0.5, 1.0]),
            ([0.002, 0.2, 0.0, 1.0], [0.002, 0.2, 0.5, 1.0]),
            ([0.5, 0.3, 0.0, 1.0], [0.5, 0.3, 0.5, 1.0]),
            ([1.0, 0.4, 0.0, 1.0], [1.0, 0.4, 0.5, 1.0]),
        ];
        let mut scalar_out = Vec::new();
        for (pos, col) in &pixels {
            let arg = Val::Struct(vec![
                Val::Vec(pos.iter().map(|v| Val::F32(*v)).collect()),
                Val::Vec(col.iter().map(|v| Val::F32(*v)).collect()),
            ]);
            let (result, killed, _) = scalar.invoke(&[arg], None);
            assert!(!killed);
            let elems = result.expect("scalar result").flat_scalars();
            scalar_out.push(elems.iter().map(|v| v.as_f32()).collect::<Vec<f32>>());
        }
        let mut in_packet = vec![0u64; batch.batch_in_slots()];
        for lane in 0..8usize {
            for (px, (pos, col)) in pixels.iter().enumerate() {
                let value = if lane < 4 { pos[lane] } else { col[lane - 4] };
                in_packet[lane * 4 + px / 2] |= (value.to_bits() as u64) << ((px % 2) * 32);
            }
        }
        let mut out_packet = vec![0u64; batch.batch_out_slots()];
        let killed = batch.run_batch4(&in_packet, &mut out_packet);
        assert!(!killed);
        let outcomes = batch.outcome_from_packet_batch(&out_packet);
        for px in 0..4 {
            let got = outcomes[px].colors[0].1;
            for i in 0..4 {
                let want = scalar_out[px][i];
                let dbits = (got[i].to_bits() as i32).abs_diff(want.to_bits() as i32);
                assert!(
                    dbits <= 1,
                    "pixel {px} lane {i}: batch {} scalar {want} (bits diff {dbits})",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn batch4_rectlike_matches_scalar() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec4<f32> };
            struct Globals { ndc_to_px: vec2<f32>, _pad: vec2<f32> };
            @group(0) @binding(0) var<uniform> G: Globals;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut;
                o.pos = vec4<f32>(pos, 0.0, 1.0);
                o.col = vec4<f32>(0.8, 0.4, 0.6, 1.0);
                return o;
            }
            fn corner_radius(p: vec2<f32>, r: vec4<f32>) -> f32 {
                return select(select(r[3], r[2], p.x >= 0.0), select(r[0], r[1], p.x >= 0.0), p.y >= 0.0);
            }
            fn sdf_round_box(p: vec2<f32>, half: vec2<f32>, r: vec4<f32>) -> f32 {
                let ri = max(corner_radius(p, r), 0.0);
                let q = abs(p) - (half - vec2<f32>(ri, ri));
                let outside = max(q, vec2<f32>(0.0));
                let inside = min(max(q.x, q.y), 0.0);
                return length(outside) + inside - ri;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let half_px = vec2<f32>(28.0, 20.0) * G.ndc_to_px / vec2<f32>(32.0, 24.0);
                let d = sdf_round_box(in.pos.xy, half_px, vec4<f32>(16.0));
                let w = fwidth(d);
                let a = 1.0 - smoothstep(-w, w, d);
                if (a > 0.99) {
                    return vec4<f32>(in.col.rgb * a, a);
                }
                return vec4<f32>(in.col.rgb * a, a);
            }
        "#;
        let module = naga::front::wgsl::parse_str(SRC).expect("parse wgsl");
        let entry_idx = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs_main")
            .expect("fragment entry");
        let deriv_operand = module.entry_points[entry_idx]
            .function
            .expressions
            .iter()
            .find_map(|(_, e)| match e {
                naga::ir::Expression::Derivative { expr, .. } => Some(expr.index()),
                _ => None,
            })
            .expect("derivative operand");
        let capture_keys: std::collections::HashSet<(u8, usize, usize)> =
            std::collections::HashSet::from([(0u8, entry_idx, deriv_operand)]);
        let scalar =
            crate::jit::compile_entry(&module, entry_idx, &capture_keys).expect("scalar compile");
        let batch = crate::jit::compile_entry_inner(&module, entry_idx, &capture_keys, true)
            .expect("batch compile");
        let half = (28.0f32, 20.0f32);
        let d_of = |p: (f32, f32)| -> f32 {
            let ri = 16.0f32;
            let qx = p.0.abs() - (half.0 - ri);
            let qy = p.1.abs() - (half.1 - ri);
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - ri
        };
        let ps: [(f32, f32); 4] = [(-28.5, 12.5), (28.5, 12.5), (-28.5, -12.5), (0.0, 0.0)];
        let mut scalar_out = Vec::new();
        for &p in &ps {
            let mut packet = vec![0u64; scalar.total_in_slots()];
            let arg_vals = [p.0, p.1, 0.0, 1.0, 0.8, 0.4, 0.6, 1.0];
            for (i, v) in arg_vals.iter().enumerate() {
                packet[i] = v.to_bits() as u64;
            }
            packet[12] = 32.0f32.to_bits() as u64;
            packet[13] = 24.0f32.to_bits() as u64;
            let dx = d_of((p.0 + 1.0, p.1));
            let dy = d_of((p.0, p.1 + 1.0));
            let xm = vec![((0u8, entry_idx, deriv_operand), Val::F32(dx))];
            let ym = vec![((0u8, entry_idx, deriv_operand), Val::F32(dy))];
            let mut out = vec![0u64; scalar.out_slots()];
            let (result, killed, _) =
                scalar.invoke_packet_buf(&mut packet, &mut out, Some((&xm, &ym)));
            assert!(!killed);
            let elems = result.expect("scalar result").flat_scalars();
            scalar_out.push(elems.iter().map(|v| v.as_f32()).collect::<Vec<f32>>());
        }
        let mut in_packet = vec![0u64; batch.batch_in_slots()];
        for lane in 0..8usize {
            for (px, &p) in ps.iter().enumerate() {
                let value = match lane {
                    0 => p.0,
                    1 => p.1,
                    2 => 0.0,
                    3 => 1.0,
                    4 => 0.8,
                    5 => 0.4,
                    6 => 0.6,
                    _ => 1.0,
                };
                in_packet[lane * 4 + px / 2] |= (value.to_bits() as u64) << ((px % 2) * 32);
            }
        }
        for slot in [10usize, 11] {
            in_packet[slot * 4] = 0x0000_0001_0000_0001;
            in_packet[slot * 4 + 1] = 0x0000_0001_0000_0001;
        }
        for (px, &p) in ps.iter().enumerate() {
            let dx = d_of((p.0 + 1.0, p.1));
            let dy = d_of((p.0, p.1 + 1.0));
            in_packet[8 * 4 + px / 2] |= (dx.to_bits() as u64) << ((px % 2) * 32);
            in_packet[9 * 4 + px / 2] |= (dy.to_bits() as u64) << ((px % 2) * 32);
            in_packet[48 + px * 4] = 32.0f32.to_bits() as u64;
            in_packet[49 + px * 4] = 24.0f32.to_bits() as u64;
        }
        let mut out_packet = vec![0u64; batch.batch_out_slots()];
        let killed = batch.run_batch4(&in_packet, &mut out_packet);
        assert!(!killed);
        let outcomes = batch.outcome_from_packet_batch(&out_packet);
        for px in 0..4 {
            let got = outcomes[px].colors[0].1;
            for i in 0..4 {
                let want = scalar_out[px][i];
                let dbits = (got[i].to_bits() as i32).abs_diff(want.to_bits() as i32);
                assert!(
                    dbits <= 1,
                    "pixel {px} lane {i}: batch {} scalar {want} (bits diff {dbits})",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn batch4_ellipse_matches_scalar() {
        const SRC: &str = r#"
            struct VSOut {
                @builtin(position) pos: vec4<f32>,
                @location(0) color0: vec4<f32>,
                @location(1) color1: vec4<f32>,
                @location(2) xywh: vec4<f32>,
                @location(3) fwd_mat: vec4<f32>,
                @location(4) grad: vec4<f32>,
                @location(5) pos_ndc: vec2<f32>,
                @location(6) @interpolate(flat) bits: u32,
            };
            struct Globals { ndc_to_px: vec2<f32>, _pad: vec2<f32> };
            @group(0) @binding(0) var<uniform> G: Globals;
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut;
                o.pos = vec4<f32>(pos, 0.0, 1.0);
                o.color0 = vec4<f32>(0.9, 0.5, 0.2, 1.0);
                o.color1 = vec4<f32>(0.1, 0.2, 0.3, 1.0);
                o.xywh = vec4<f32>(0.0, 0.0, 0.125, 0.15);
                o.fwd_mat = vec4<f32>(1.0, 0.0, 0.0, 1.0);
                o.grad = vec4<f32>(0.0);
                o.pos_ndc = pos;
                o.bits = 0u;
                return o;
            }
            fn unrotated_rel(pos_ndc: vec2<f32>, xywh: vec4<f32>, fwd_mat: vec4<f32>) -> vec2<f32> {
                let center = xywh.xy;
                let rel = pos_ndc - center;
                let det = max(fwd_mat.x * fwd_mat.w - fwd_mat.y * fwd_mat.z, 1e-6);
                return vec2<f32>(
                    (fwd_mat.w * rel.x - fwd_mat.y * rel.y) / det,
                    (-fwd_mat.z * rel.x + fwd_mat.x * rel.y) / det,
                );
            }
            fn sdf_ellipse(pos_ndc: vec2<f32>, xywh: vec4<f32>, fwd_mat: vec4<f32>) -> f32 {
                let radii = 0.5 * xywh.zw;
                let p = unrotated_rel(pos_ndc, xywh, fwd_mat) / radii;
                return length(p) - 1.0;
            }
            fn local_px(pos_ndc: vec2<f32>, xywh: vec4<f32>, fwd_mat: vec4<f32>, ndc_to_px: vec2<f32>) -> vec2<f32> {
                let rel = unrotated_rel(pos_ndc, xywh, fwd_mat);
                return vec2<f32>(rel.x, -rel.y) * ndc_to_px + 0.5 * xywh.zw * ndc_to_px;
            }
            fn eval_brush_px(color0: vec4<f32>, color1: vec4<f32>, grad: vec4<f32>, bits: u32, local: vec2<f32>) -> vec4<f32> {
                if ((bits & 3u) == 0u) {
                    return color0;
                }
                return mix(color0, color1, clamp(local.x * 0.01, 0.0, 1.0));
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let d = sdf_ellipse(in.pos_ndc, in.xywh, in.fwd_mat);
                let w = max(fwidth(d), 1e-5);
                let alpha_cov = 1.0 - smoothstep(-w, w, d);
                let local = local_px(in.pos_ndc, in.xywh, in.fwd_mat, G.ndc_to_px);
                let base = eval_brush_px(in.color0, in.color1, in.grad, in.bits, local);
                let a = base.a * alpha_cov;
                return vec4<f32>(base.rgb * a, a);
            }
        "#;
        let module = naga::front::wgsl::parse_str(SRC).expect("parse wgsl");
        let entry_idx = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs_main")
            .expect("fragment entry");
        let deriv_operand = module.entry_points[entry_idx]
            .function
            .expressions
            .iter()
            .find_map(|(_, e)| match e {
                naga::ir::Expression::Derivative { expr, .. } => Some(expr.index()),
                _ => None,
            })
            .expect("derivative operand");
        let capture_keys: std::collections::HashSet<(u8, usize, usize)> =
            std::collections::HashSet::from([(0u8, entry_idx, deriv_operand)]);
        let scalar =
            crate::jit::compile_entry(&module, entry_idx, &capture_keys).expect("scalar compile");
        let batch = crate::jit::compile_entry_inner(&module, entry_idx, &capture_keys, true)
            .expect("batch compile");
        let radii = (0.0625f32, 0.075f32);
        let d_of = |p: (f32, f32)| -> f32 {
            let x = p.0 / radii.0;
            let y = p.1 / radii.1;
            (x * x + y * y).sqrt() - 1.0
        };
        let ps: [(f32, f32); 4] = [(0.0, 0.0), (0.05, 0.06), (0.03, 0.03), (0.09, 0.0)];
        let mut scalar_out = Vec::new();
        for &p in &ps {
            let mut packet = vec![0u64; scalar.total_in_slots()];
            let arg_vals: [f32; 26] = [
                p.0, p.1, 0.0, 1.0, 0.9, 0.5, 0.2, 1.0, 0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.125, 0.15,
                1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, p.0, p.1,
            ];
            for (i, v) in arg_vals.iter().enumerate() {
                packet[i] = v.to_bits() as u64;
            }
            let ulen = packet.len();
            packet[ulen - 4] = 640.0f32.to_bits() as u64;
            packet[ulen - 3] = 400.0f32.to_bits() as u64;
            let dx = d_of((p.0 + 0.0015625, p.1));
            let dy = d_of((p.0, p.1 + 0.0025));
            let xm = vec![((0u8, entry_idx, deriv_operand), Val::F32(dx))];
            let ym = vec![((0u8, entry_idx, deriv_operand), Val::F32(dy))];
            let mut out = vec![0u64; scalar.out_slots()];
            let (result, killed, _) =
                scalar.invoke_packet_buf(&mut packet, &mut out, Some((&xm, &ym)));
            assert!(!killed);
            let elems = result.expect("scalar result").flat_scalars();
            scalar_out.push(elems.iter().map(|v| v.as_f32()).collect::<Vec<f32>>());
        }
        let mut in_packet = vec![0u64; batch.batch_in_slots()];
        for lane in 0..27usize {
            for (px, &p) in ps.iter().enumerate() {
                let value = match lane {
                    0 => p.0,
                    1 => p.1,
                    2 => 0.0,
                    3 => 1.0,
                    4 => 0.9,
                    5 => 0.5,
                    6 => 0.2,
                    7 => 1.0,
                    8 => 0.1,
                    9 => 0.2,
                    10 => 0.3,
                    11 => 1.0,
                    12 => 0.0,
                    13 => 0.0,
                    14 => 0.125,
                    15 => 0.15,
                    16 => 1.0,
                    17 => 0.0,
                    18 => 0.0,
                    19 => 1.0,
                    24 => p.0,
                    25 => p.1,
                    _ => 0.0,
                };
                in_packet[lane * 4 + px / 2] |= (value.to_bits() as u64) << ((px % 2) * 32);
            }
        }
        for (px, &p) in ps.iter().enumerate() {
            let dx = d_of((p.0 + 0.0015625, p.1));
            let dy = d_of((p.0, p.1 + 0.0025));
            in_packet[27 * 4 + px / 2] |= (dx.to_bits() as u64) << ((px % 2) * 32);
            in_packet[28 * 4 + px / 2] |= (dy.to_bits() as u64) << ((px % 2) * 32);
            in_packet[29 * 4 + px / 2] |= 1u64 << ((px % 2) * 32);
            in_packet[30 * 4 + px / 2] |= 1u64 << ((px % 2) * 32);
            let ubase = (scalar.total_in_slots() - 4) * 4 + px * 4;
            in_packet[ubase] = 640.0f32.to_bits() as u64;
            in_packet[ubase + 1] = 400.0f32.to_bits() as u64;
        }
        let mut out_packet = vec![0u64; batch.batch_out_slots()];
        let killed = batch.run_batch4(&in_packet, &mut out_packet);
        assert!(!killed);
        let outcomes = batch.outcome_from_packet_batch(&out_packet);
        for px in 0..4 {
            let got = outcomes[px].colors[0].1;
            for i in 0..4 {
                let want = scalar_out[px][i];
                let dbits = (got[i].to_bits() as i32).abs_diff(want.to_bits() as i32);
                assert!(
                    dbits <= 1,
                    "pixel {px} lane {i}: batch {} scalar {want} (bits diff {dbits})",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn batch4_matches_scalar() {
        const SRC: &str = r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec4<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut;
                o.pos = vec4<f32>(pos, 0.0, 1.0);
                o.col = vec4<f32>(0.2, 0.4, 0.6, 1.0);
                return o;
            }
            fn sdf(p: vec2<f32>) -> f32 { return length(p - vec2<f32>(3.0, 2.0)) - 1.5; }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let d = sdf(in.pos.xy);
                let wdt = fwidth(d);
                let a = clamp(d / max(wdt, 0.001) * 0.5 + 0.5, 0.0, 1.0);
                let s = select(0.25, a, in.pos.x > 2.0);
                let g = sin(in.pos.x * 0.5) * 0.1 + s;
                return vec4<f32>(in.col.rgb * g, 1.0);
            }
        "#;
        let module = naga::front::wgsl::parse_str(SRC).expect("parse wgsl");
        let entry_idx = module
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs_main")
            .expect("fragment entry");
        let deriv_operand = module.entry_points[entry_idx]
            .function
            .expressions
            .iter()
            .find_map(|(_, e)| match e {
                naga::ir::Expression::Derivative { expr, .. } => Some(expr.index()),
                _ => None,
            })
            .expect("derivative operand");
        let capture_keys: std::collections::HashSet<(u8, usize, usize)> =
            std::collections::HashSet::from([(0u8, entry_idx, deriv_operand)]);
        let scalar =
            crate::jit::compile_entry(&module, entry_idx, &capture_keys).expect("scalar compile");
        let batch = crate::jit::compile_entry_inner(&module, entry_idx, &capture_keys, true)
            .expect("batch compile");
        let pixels: [([f32; 4], [f32; 4]); 4] = [
            ([1.0, 2.0, 0.0, 1.0], [0.2, 0.4, 0.6, 1.0]),
            ([2.5, 2.0, 0.0, 1.0], [0.5, 0.25, 0.75, 1.0]),
            ([4.0, 3.5, 0.0, 1.0], [0.9, 0.1, 0.3, 1.0]),
            ([10.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.5, 1.0]),
        ];
        let mut scalar_out = Vec::new();
        let mut scalar_caps: Vec<Vec<(crate::interp::CaptureKey, Val)>> = Vec::new();
        for (pos, col) in &pixels {
            let arg = Val::Struct(vec![
                Val::Vec(pos.iter().map(|v| Val::F32(*v)).collect()),
                Val::Vec(col.iter().map(|v| Val::F32(*v)).collect()),
            ]);
            let (result, killed, captures) = scalar.invoke(&[arg], None);
            scalar_caps.push(captures);
            assert!(!killed);
            let result = result.expect("scalar result");
            let elems = result.flat_scalars();
            scalar_out.push(elems.iter().map(|v| v.as_f32()).collect::<Vec<f32>>());
        }
        let mut in_packet = vec![0u64; batch.batch_in_slots()];
        for lane in 0..8usize {
            for (px, (pos, col)) in pixels.iter().enumerate() {
                let value = if lane < 4 { pos[lane] } else { col[lane - 4] };
                let word = &mut in_packet[lane * 4 + px / 2];
                *word |= (value.to_bits() as u64) << ((px % 2) * 32);
            }
        }
        let mut out_packet = vec![0u64; batch.batch_out_slots()];
        let killed = batch.run_batch4(&in_packet, &mut out_packet);
        assert!(!killed);
        let outcomes = batch.outcome_from_packet_batch(&out_packet);
        for px in 0..4 {
            let want_cap = scalar_caps[px]
                .iter()
                .find(|(k, _)| *k == (0u8, entry_idx, deriv_operand))
                .map(|(_, v)| v.as_f32())
                .expect("scalar capture");
            let got_cap = outcomes[px]
                .captures
                .iter()
                .find(|(k, _)| *k == (0u8, entry_idx, deriv_operand))
                .map(|(_, v)| v.as_f32())
                .expect("batch capture");
            let dcaps = (got_cap.to_bits() as i32).abs_diff(want_cap.to_bits() as i32);
            assert!(
                dcaps <= 1,
                "capture pixel {px}: batch {got_cap} scalar {want_cap}"
            );
            let got = outcomes[px].colors[0].1;
            for i in 0..4 {
                let want = scalar_out[px][i];
                let dbits = (got[i].to_bits() as i32).abs_diff(want.to_bits() as i32);
                assert!(
                    dbits <= 1,
                    "pixel {px} lane {i}: batch {} scalar {want} (bits diff {dbits})",
                    got[i]
                );
            }
        }
    }
}
