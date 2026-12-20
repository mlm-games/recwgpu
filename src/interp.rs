use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use naga::Handle;
use naga::ir::{
    AddressSpace, ArraySize, BinaryOperator, DerivativeAxis, Expression, Function, ImageQuery,
    MathFunction, RelationalFunction, ScalarKind, Statement, TypeInner, UnaryOperator, VectorSize,
};
use naga::{Arena, Module};

use crate::types::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Space {
    Uniform,
    Storage,
    Function,
}

impl Space {
    pub fn from_addr(space: AddressSpace) -> Space {
        match space {
            AddressSpace::Uniform | AddressSpace::Immediate => Space::Uniform,
            AddressSpace::Storage { .. } => Space::Storage,
            _ => Space::Function,
        }
    }
}

pub fn scalar_align_fill(_w: u32) -> u32 {
    1
}

fn round_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        v.div_ceil(align) * align
    }
}

pub fn vec_align(size: VectorSize, scalar_width: u32, space: Space) -> usize {
    let w = scalar_width as usize;
    match space {
        Space::Uniform => match size {
            VectorSize::Bi => 2 * w,
            VectorSize::Tri | VectorSize::Quad => 4 * w,
        },
        _ => match size {
            VectorSize::Bi => 2 * w,
            VectorSize::Tri | VectorSize::Quad => 4 * w,
        },
    }
}

pub fn vec_size(size: VectorSize, scalar_width: u32) -> usize {
    match size {
        VectorSize::Bi => 2 * scalar_width as usize,
        VectorSize::Tri => 3 * scalar_width as usize,
        VectorSize::Quad => 4 * scalar_width as usize,
    }
}

pub fn type_layout(module: &Module, h: Handle<naga::ir::Type>, space: Space) -> (usize, usize) {
    let inner = &module.types[h].inner;
    type_layout_inner(module, inner, space)
}

fn type_layout_inner(module: &Module, inner: &TypeInner, space: Space) -> (usize, usize) {
    match inner {
        TypeInner::Scalar(s) => (s.width as usize, s.width as usize),
        TypeInner::Atomic(s) => (s.width as usize, s.width as usize),
        TypeInner::Vector { size, scalar } => (
            vec_align(*size, scalar.width as u32, space),
            vec_size(*size, scalar.width as u32),
        ),
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let col_align = vec_align(*rows, scalar.width as u32, space);
            let col_size = vec_size(*rows, scalar.width as u32);
            let stride = round_up(col_size, col_align);
            (col_align, stride * (*columns as usize))
        }
        TypeInner::Array {
            base,
            size,
            stride: _,
        } => {
            let (ealign, _) = type_layout(module, *base, space);
            let stride = array_stride(module, *base, space);
            let align = match space {
                Space::Uniform => stride.max(ealign),
                _ => ealign,
            };
            let count = match size {
                ArraySize::Constant(c) => c.get() as usize,
                _ => 0,
            };
            (align, stride * count)
        }
        TypeInner::Struct { members, .. } => {
            let mut align = 1usize;
            let mut end = 0usize;
            for m in members {
                let (a, s) = type_layout(module, m.ty, space);
                align = align.max(a);
                end = round_up(end, a) + s;
            }
            (align, round_up(end, align))
        }
        TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. } => (8, 8),
        _ => (1, 0),
    }
}

pub fn array_stride(module: &Module, elem: Handle<naga::ir::Type>, space: Space) -> usize {
    let (ealign, esize) = type_layout(module, elem, space);
    match space {
        Space::Uniform => round_up(esize, ealign.max(16)),
        _ => round_up(esize, ealign.max(1)),
    }
}

pub fn matrix_col_stride(rows: VectorSize, scalar: naga::ir::Scalar, space: Space) -> usize {
    let align = vec_align(rows, scalar.width as u32, space);
    round_up(vec_size(rows, scalar.width as u32), align)
}

pub fn struct_member_offsets(
    module: &Module,
    ty: Handle<naga::ir::Type>,
    space: Space,
) -> Vec<usize> {
    let TypeInner::Struct { members, .. } = &module.types[ty].inner else {
        return Vec::new();
    };
    let mut offsets = Vec::with_capacity(members.len());
    let mut cur = 0usize;
    for m in members {
        let (a, s) = type_layout(module, m.ty, space);
        cur = round_up(cur, a);
        offsets.push(cur);
        cur += s;
    }
    offsets
}

pub fn pointee_handle(module: &Module, h: Handle<naga::ir::Type>) -> Handle<naga::ir::Type> {
    match &module.types[h].inner {
        TypeInner::Pointer { base, .. } => *base,
        _ => h,
    }
}

#[derive(Clone, Debug)]
pub enum PtrTy {
    Handle(Handle<naga::ir::Type>),
    ValuePointer {
        size: Option<VectorSize>,
        scalar: naga::ir::Scalar,
    },
}

impl PtrTy {
    pub fn from_type_handle(module: &Module, h: Handle<naga::ir::Type>) -> PtrTy {
        match &module.types[h].inner {
            TypeInner::Pointer { base, .. } => PtrTy::Handle(*base),
            TypeInner::ValuePointer { size, scalar, .. } => PtrTy::ValuePointer {
                size: *size,
                scalar: *scalar,
            },
            _ => PtrTy::Handle(h),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Backing {
    Buffer(Arc<BufferInner>, u64),
    Bytes(Arc<Mutex<Vec<u8>>>),
}

impl Backing {
    pub fn len(&self) -> usize {
        match self {
            Backing::Buffer(buf, base) => (buf.size.saturating_sub(*base)) as usize,
            Backing::Bytes(data) => data.lock().unwrap().len(),
        }
    }

    pub fn read(&self, offset: usize, out: &mut [u8]) {
        match self {
            Backing::Buffer(buf, base) => {
                let data = buf.data.lock().unwrap();
                let start = (*base as usize).saturating_add(offset);
                let start = start.min(data.len());
                let end = (start + out.len()).min(data.len());
                let filled = end.saturating_sub(start).min(out.len());
                if end > start {
                    out[..filled].copy_from_slice(&data[start..end]);
                }
                for b in &mut out[filled..] {
                    *b = 0;
                }
            }
            Backing::Bytes(data) => {
                let guard = data.lock().unwrap();
                let end = (offset + out.len()).min(guard.len());
                let filled = end.saturating_sub(offset).min(out.len());
                if end > offset {
                    out[..filled].copy_from_slice(&guard[offset..end]);
                }
                for b in &mut out[filled..] {
                    *b = 0;
                }
            }
        }
    }

    pub fn write(&self, offset: usize, data: &[u8]) {
        match self {
            Backing::Buffer(buf, base) => {
                let mut guard = buf.data.lock().unwrap();
                let start = (*base as usize).saturating_add(offset);
                let end = (start + data.len()).min(guard.len());
                if end > start {
                    guard[start..end].copy_from_slice(&data[..end - start]);
                }
            }
            Backing::Bytes(store) => {
                let mut guard = store.lock().unwrap();
                let end = (offset + data.len()).min(guard.len());
                if end > offset {
                    guard[offset..end].copy_from_slice(&data[..end - offset]);
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct PtrVal {
    pub backing: Backing,
    pub offset: usize,
    pub ty: PtrTy,
    pub space: Space,
}

#[derive(Clone, Debug)]
pub enum Val {
    Bool(bool),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    Vec(Vec<Val>),
    Mat { cols: u8, rows: u8, elems: Vec<Val> },
    Arr(Vec<Val>),
    Struct(Vec<Val>),
    Ptr(PtrVal),
    Texture(Arc<TextureViewInner>),
    Sampler(Arc<SamplerInner>),
}

impl Val {
    pub fn scalar_kind(&self) -> ScalarKind {
        match self {
            Val::Bool(_) => ScalarKind::Bool,
            Val::I32(_) | Val::I64(_) => ScalarKind::Sint,
            Val::U32(_) | Val::U64(_) => ScalarKind::Uint,
            Val::F32(_) | Val::F64(_) => ScalarKind::Float,
            Val::Vec(v) => v
                .first()
                .map(|x| x.scalar_kind())
                .unwrap_or(ScalarKind::Float),
            Val::Mat { elems, .. } => elems
                .first()
                .map(|x| x.scalar_kind())
                .unwrap_or(ScalarKind::Float),
            Val::Arr(v) | Val::Struct(v) => v
                .first()
                .map(|x| x.scalar_kind())
                .unwrap_or(ScalarKind::Float),
            _ => ScalarKind::Float,
        }
    }

    pub fn scalar_width(&self) -> u32 {
        match self {
            Val::Bool(_) => 4,
            Val::I32(_) | Val::U32(_) | Val::F32(_) => 4,
            Val::I64(_) | Val::U64(_) | Val::F64(_) => 8,
            Val::Vec(v) => v.first().map(|x| x.scalar_width()).unwrap_or(4),
            Val::Mat { elems, .. } => elems.first().map(|x| x.scalar_width()).unwrap_or(4),
            Val::Arr(v) | Val::Struct(v) => v.first().map(|x| x.scalar_width()).unwrap_or(4),
            _ => 4,
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            Val::I32(v) => *v != 0,
            Val::U32(v) => *v != 0,
            Val::I64(v) => *v != 0,
            Val::U64(v) => *v != 0,
            Val::F32(v) => *v != 0.0,
            Val::F64(v) => *v != 0.0,
            Val::Vec(v) => v.first().map(|x| x.as_bool()).unwrap_or(false),
            Val::Mat { elems, .. } => elems.first().map(|x| x.as_bool()).unwrap_or(false),
            _ => false,
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Val::F32(v) => *v as f64,
            Val::F64(v) => *v,
            Val::I32(v) => *v as f64,
            Val::U32(v) => *v as f64,
            Val::I64(v) => *v as f64,
            Val::U64(v) => *v as f64,
            Val::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            Val::Vec(v) => v.first().map(|x| x.as_f64()).unwrap_or(0.0),
            Val::Mat { elems, .. } => elems.first().map(|x| x.as_f64()).unwrap_or(0.0),
            _ => 0.0,
        }
    }

    pub fn as_f32(&self) -> f32 {
        self.as_f64() as f32
    }

    pub fn as_i64(&self) -> i64 {
        match self {
            Val::I32(v) => *v as i64,
            Val::U32(v) => *v as i64,
            Val::I64(v) => *v,
            Val::U64(v) => *v as i64,
            Val::F32(v) => *v as i64,
            Val::F64(v) => *v as i64,
            Val::Bool(b) => *b as i64,
            Val::Vec(v) => v.first().map(|x| x.as_i64()).unwrap_or(0),
            Val::Mat { elems, .. } => elems.first().map(|x| x.as_i64()).unwrap_or(0),
            _ => 0,
        }
    }

    pub fn as_u64(&self) -> u64 {
        match self {
            Val::U32(v) => *v as u64,
            Val::I32(v) => *v as u64,
            Val::U64(v) => *v,
            Val::I64(v) => *v as u64,
            Val::F32(v) => *v as u64,
            Val::F64(v) => *v as u64,
            Val::Bool(b) => *b as u64,
            Val::Vec(v) => v.first().map(|x| x.as_u64()).unwrap_or(0),
            Val::Mat { elems, .. } => elems.first().map(|x| x.as_u64()).unwrap_or(0),
            _ => 0,
        }
    }

    pub fn flat_scalars(&self) -> Vec<Val> {
        match self {
            Val::Vec(v) | Val::Arr(v) | Val::Struct(v) => {
                v.iter().flat_map(|x| x.flat_scalars()).collect()
            }
            Val::Mat { elems, .. } => elems.iter().flat_map(|x| x.flat_scalars()).collect(),
            _ => vec![self.clone()],
        }
    }

    pub fn components(&self) -> usize {
        match self {
            Val::Vec(v) => v.len(),
            _ => 1,
        }
    }
}

pub fn scalar_convert(v: &Val, kind: ScalarKind, width: u32) -> Val {
    match kind {
        ScalarKind::Bool => Val::Bool(v.as_bool()),
        ScalarKind::Sint => {
            if width == 8 {
                Val::I64(v.as_i64())
            } else if width == 2 {
                Val::I32((v.as_i64() as i16) as i32)
            } else {
                Val::I32(v.as_i64() as i32)
            }
        }
        ScalarKind::Uint => {
            if width == 8 {
                Val::U64(v.as_u64())
            } else if width == 2 {
                Val::U32((v.as_u64() as u16) as u32)
            } else {
                Val::U32(v.as_u64() as u32)
            }
        }
        ScalarKind::Float => {
            if width == 8 {
                Val::F64(v.as_f64())
            } else {
                Val::F32(v.as_f32())
            }
        }
        ScalarKind::AbstractInt => Val::I32(v.as_i64() as i32),
        ScalarKind::AbstractFloat => Val::F32(v.as_f32()),
    }
}

pub fn map1(v: &Val, f: &dyn Fn(&Val) -> Val) -> Val {
    match v {
        Val::Vec(elems) => Val::Vec(elems.iter().map(|e| map1(e, f)).collect()),
        Val::Mat { cols, rows, elems } => Val::Mat {
            cols: *cols,
            rows: *rows,
            elems: elems.iter().map(|e| map1(e, f)).collect(),
        },
        Val::Arr(elems) => Val::Arr(elems.iter().map(|e| map1(e, f)).collect()),
        Val::Struct(elems) => Val::Struct(elems.iter().map(|e| map1(e, f)).collect()),
        _ => f(v),
    }
}

fn shape_len(v: &Val) -> usize {
    match v {
        Val::Vec(e) | Val::Arr(e) | Val::Struct(e) => e.len(),
        Val::Mat { elems, .. } => elems.len(),
        _ => 0,
    }
}

fn elems_of(v: &Val, n: usize) -> Vec<Val> {
    match v {
        Val::Vec(e) | Val::Arr(e) | Val::Struct(e) => e.clone(),
        Val::Mat { elems, .. } => elems.clone(),
        other => vec![other.clone(); n],
    }
}

pub fn map2(a: &Val, b: &Val, f: &dyn Fn(&Val, &Val) -> Val) -> Val {
    match (a, b) {
        (Val::Vec(x), Val::Vec(y)) => {
            Val::Vec(x.iter().zip(y.iter()).map(|(p, q)| map2(p, q, f)).collect())
        }
        (
            Val::Mat {
                cols,
                rows,
                elems: x,
            },
            Val::Mat { elems: y, .. },
        ) => Val::Mat {
            cols: *cols,
            rows: *rows,
            elems: x.iter().zip(y.iter()).map(|(p, q)| map2(p, q, f)).collect(),
        },
        (Val::Arr(x), Val::Arr(y)) => {
            Val::Arr(x.iter().zip(y.iter()).map(|(p, q)| map2(p, q, f)).collect())
        }
        (Val::Struct(x), Val::Struct(y)) => {
            Val::Struct(x.iter().zip(y.iter()).map(|(p, q)| map2(p, q, f)).collect())
        }
        _ => {
            let n = shape_len(a).max(shape_len(b));
            if n == 0 {
                return f(a, b);
            }
            let ae = elems_of(a, n);
            let be = elems_of(b, n);
            let elems: Vec<Val> = ae
                .iter()
                .zip(be.iter())
                .map(|(p, q)| map2(p, q, f))
                .collect();
            match a {
                Val::Mat { cols, rows, .. } => Val::Mat {
                    cols: *cols,
                    rows: *rows,
                    elems,
                },
                Val::Arr(_) => Val::Arr(elems),
                Val::Struct(_) => Val::Struct(elems),
                _ => Val::Vec(elems),
            }
        }
    }
}

pub fn map3(a: &Val, b: &Val, c: &Val, f: &dyn Fn(&Val, &Val, &Val) -> Val) -> Val {
    match (a, b, c) {
        (Val::Vec(x), Val::Vec(y), Val::Vec(z)) => Val::Vec(
            x.iter()
                .zip(y.iter())
                .zip(z.iter())
                .map(|((p, q), r)| map3(p, q, r, f))
                .collect(),
        ),
        (
            Val::Mat {
                cols,
                rows,
                elems: x,
            },
            Val::Mat { elems: y, .. },
            Val::Mat { elems: z, .. },
        ) => Val::Mat {
            cols: *cols,
            rows: *rows,
            elems: x
                .iter()
                .zip(y.iter())
                .zip(z.iter())
                .map(|((p, q), r)| map3(p, q, r, f))
                .collect(),
        },
        _ => {
            let n = shape_len(a).max(shape_len(b)).max(shape_len(c));
            if n == 0 {
                return f(a, b, c);
            }
            let ae = elems_of(a, n);
            let be = elems_of(b, n);
            let ce = elems_of(c, n);
            let elems: Vec<Val> = ae
                .iter()
                .zip(be.iter())
                .zip(ce.iter())
                .map(|((p, q), r)| map3(p, q, r, f))
                .collect();
            match a {
                Val::Mat { cols, rows, .. } => Val::Mat {
                    cols: *cols,
                    rows: *rows,
                    elems,
                },
                Val::Arr(_) => Val::Arr(elems),
                Val::Struct(_) => Val::Struct(elems),
                _ => Val::Vec(elems),
            }
        }
    }
}

pub fn broadcast2<'a>(a: &'a Val, b: &'a Val) -> (Val, Val) {
    match (a, b) {
        (Val::Vec(_), _) if !matches!(b, Val::Vec(_)) => {
            let n = a.components();
            (a.clone(), Val::Vec(vec![b.clone(); n]))
        }
        (_, Val::Vec(_)) if !matches!(a, Val::Vec(_)) => {
            let n = b.components();
            (Val::Vec(vec![a.clone(); n]), b.clone())
        }
        _ => (a.clone(), b.clone()),
    }
}

#[derive(Default, Clone)]
pub struct Bindings {
    pub groups: HashMap<u32, HashMap<u32, BoundResource>>,
}

impl Bindings {
    pub fn from_pass(
        pass_groups: &HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
        layout: Option<&PipelineLayoutBody>,
    ) -> Bindings {
        let mut groups = HashMap::new();
        for (gi, (body, offsets)) in pass_groups {
            let mut dyn_rank: HashMap<u32, usize> = HashMap::new();
            if let Some(layout) = layout {
                if let Some(bgl) = layout.bind_group_layouts.get(*gi as usize) {
                    let mut rank = 0usize;
                    for e in &bgl.entries {
                        let dynamic = matches!(
                            &e.ty,
                            wgpu::BindingType::Buffer {
                                has_dynamic_offset: true,
                                ..
                            }
                        );
                        if dynamic {
                            dyn_rank.insert(e.binding, rank);
                            rank += 1;
                        }
                    }
                }
            }
            let mut entries = HashMap::new();
            for (binding, res) in &body.entries {
                let effective = match res {
                    BoundResource::Buffer {
                        buffer,
                        offset,
                        size,
                    } => {
                        let dyn_off = dyn_rank
                            .get(binding)
                            .and_then(|r| offsets.get(*r).copied())
                            .unwrap_or(0) as u64;
                        BoundResource::Buffer {
                            buffer: buffer.clone(),
                            offset: offset + dyn_off,
                            size: *size,
                        }
                    }
                    other => other.clone(),
                };
                entries.insert(*binding, effective);
            }
            groups.insert(*gi, entries);
        }
        Bindings { groups }
    }

    pub fn get(&self, group: u32, binding: u32) -> Option<&BoundResource> {
        self.groups.get(&group).and_then(|g| g.get(&binding))
    }
}

pub struct ExecShared {
    pub module: Arc<Module>,
    pub bindings: Bindings,
    pub overrides: HashMap<String, f64>,
    pub immediates: Arc<Mutex<Vec<u8>>>,
    pub atomic_lock: Arc<Mutex<()>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FuncKey {
    Entry(usize),
    Func(usize),
    Global,
}

pub struct FrameData {
    pub func_key: FuncKey,
    pub args: Vec<Val>,
    pub locals: Vec<Arc<Mutex<Vec<u8>>>>,
    pub cache: Vec<Option<Val>>,
    pub call_results: HashMap<usize, Val>,
    pub atomic_results: HashMap<usize, Val>,
    pub wg_load_results: HashMap<usize, Val>,
    pub subgroup_results: HashMap<usize, Val>,
}

pub enum Flow {
    Normal,
    Break,
    Continue,
    Return(Option<Val>),
    Kill,
}

pub struct Capture {
    pub func_key: FuncKey,
    pub expr_idx: usize,
    pub cell: Arc<Mutex<Option<Val>>>,
}

pub struct Neighbour {
    pub shared: Arc<ExecShared>,
    pub entry_index: usize,
    pub entry_addr: usize,
    pub args_x: Vec<Val>,
    pub args_y: Vec<Val>,
}

pub type CaptureKey = (u8, usize, usize);

pub fn capture_key(fk: FuncKey, expr_idx: usize) -> CaptureKey {
    match fk {
        FuncKey::Entry(i) => (0, i, expr_idx),
        FuncKey::Func(i) => (1, i, expr_idx),
        FuncKey::Global => (2, 0, expr_idx),
    }
}

pub type Captures = Vec<(CaptureKey, Val)>;

pub struct NeighbourValues {
    pub x: Option<Arc<Captures>>,
    pub y: Option<Arc<Captures>>,
}

struct WorkgroupBarrierState {
    generation: u64,
    arrived: usize,
    finished: usize,
    aborted: bool,
}

pub struct WorkgroupBarrier {
    participants: usize,
    state: Mutex<WorkgroupBarrierState>,
    released: Condvar,
}

pub struct WorkgroupBarrierGuard {
    barrier: Arc<WorkgroupBarrier>,
    released: bool,
}

impl WorkgroupBarrier {
    pub fn new(participants: usize) -> Arc<Self> {
        Arc::new(Self {
            participants,
            state: Mutex::new(WorkgroupBarrierState {
                generation: 0,
                arrived: 0,
                finished: 0,
                aborted: false,
            }),
            released: Condvar::new(),
        })
    }

    pub fn participant(self: &Arc<Self>) -> WorkgroupBarrierGuard {
        WorkgroupBarrierGuard {
            barrier: self.clone(),
            released: false,
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, WorkgroupBarrierState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn wait(&self) {
        if self.participants <= 1 {
            return;
        }
        let mut state = self.lock_state();
        let generation = state.generation;
        state.arrived += 1;
        if state.aborted {
            panic!("compute invocation panicked before workgroup barrier");
        }
        if state.arrived + state.finished >= self.participants {
            state.arrived = 0;
            state.generation += 1;
            self.released.notify_all();
            return;
        }
        while state.generation == generation && !state.aborted {
            state = self.released.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if state.aborted {
            panic!("compute invocation panicked before workgroup barrier");
        }
    }

    fn abort(&self) {
        if self.participants <= 1 {
            return;
        }
        let mut state = self.lock_state();
        if !state.aborted {
            state.aborted = true;
            state.generation += 1;
            self.released.notify_all();
        }
    }

    fn finish(&self) {
        if self.participants <= 1 {
            return;
        }
        let mut state = self.lock_state();
        if state.aborted {
            return;
        }
        state.finished += 1;
        if state.arrived > 0 && state.arrived + state.finished >= self.participants {
            state.arrived = 0;
            state.generation += 1;
            self.released.notify_all();
        }
    }
}

impl WorkgroupBarrierGuard {
    pub fn abort(&mut self) {
        self.released = true;
        self.barrier.abort();
    }
}

impl Drop for WorkgroupBarrierGuard {
    fn drop(&mut self) {
        if !self.released {
            self.barrier.finish();
        }
    }
}

pub struct SubgroupExchange {
    slots: Mutex<Vec<Option<Val>>>,
}

impl SubgroupExchange {
    pub fn new(size: usize) -> Arc<Self> {
        Arc::new(Self {
            slots: Mutex::new(vec![None; size]),
        })
    }

    fn write(&self, lane: usize, value: Val) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if lane < slots.len() {
            slots[lane] = Some(value);
        }
    }

    fn read_all(&self) -> Vec<Option<Val>> {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn clear(&self, lane: usize) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if lane < slots.len() {
            slots[lane] = None;
        }
    }
}

pub struct Runner {
    pub shared: Arc<ExecShared>,
    pub workgroup: Arc<Mutex<HashMap<usize, Arc<Mutex<Vec<u8>>>>>>,
    pub private: RefCell<HashMap<usize, Arc<Mutex<Vec<u8>>>>>,
    pub frames: RefCell<HashMap<u32, FrameData>>,
    pub next_frame: Cell<u32>,
    pub capture: Option<Capture>,
    pub capture_keys: Option<Arc<std::collections::HashSet<CaptureKey>>>,
    pub captured: RefCell<Captures>,
    pub neighbour_values: Option<Arc<NeighbourValues>>,
    pub neighbour: Option<Arc<Neighbour>>,
    pub in_neighbour: bool,
    pub barrier: Option<Arc<WorkgroupBarrier>>,
    pub subgroup_barrier: Option<Arc<WorkgroupBarrier>>,
    pub subgroup_exchange: Option<Arc<SubgroupExchange>>,
    pub subgroup_lane: usize,
    pub subgroup_size: usize,
    pub concurrent: bool,
}

impl Runner {
    pub fn new(shared: Arc<ExecShared>) -> Runner {
        Runner {
            shared,
            workgroup: Arc::new(Mutex::new(HashMap::new())),
            private: RefCell::new(HashMap::new()),
            frames: RefCell::new(HashMap::new()),
            next_frame: Cell::new(1),
            capture: None,
            capture_keys: None,
            captured: RefCell::new(Vec::new()),
            neighbour_values: None,
            neighbour: None,
            in_neighbour: false,
            barrier: None,
            subgroup_barrier: None,
            subgroup_exchange: None,
            subgroup_lane: 0,
            subgroup_size: 32,
            concurrent: false,
        }
    }

    pub fn reset(&self) {
        self.frames.borrow_mut().clear();
        self.private.borrow_mut().clear();
        *self.workgroup.lock().unwrap() = HashMap::new();
        self.captured.borrow_mut().clear();
        self.next_frame.set(1);
    }

    pub fn with_workgroup(
        shared: Arc<ExecShared>,
        wg: Arc<Mutex<HashMap<usize, Arc<Mutex<Vec<u8>>>>>>,
    ) -> Runner {
        let mut r = Runner::new(shared);
        r.workgroup = wg;
        r
    }

    pub fn fresh_workgroup() -> Arc<Mutex<HashMap<usize, Arc<Mutex<Vec<u8>>>>>> {
        Arc::new(Mutex::new(HashMap::new()))
    }

    fn private_bytes(&self, global_idx: usize, size: usize) -> Arc<Mutex<Vec<u8>>> {
        let mut map = self.private.borrow_mut();
        map.entry(global_idx)
            .or_insert_with(|| Arc::new(Mutex::new(vec![0u8; size])))
            .clone()
    }

    fn workgroup_bytes(&self, global_idx: usize, size: usize) -> Arc<Mutex<Vec<u8>>> {
        let mut map = self.workgroup.lock().unwrap();
        map.entry(global_idx)
            .or_insert_with(|| Arc::new(Mutex::new(vec![0u8; size])))
            .clone()
    }

    fn clear_cache(&self, frame_id: u32) {
        if let Some(f) = self.frames.borrow_mut().get_mut(&frame_id) {
            f.cache.fill(None);
        }
    }

    fn subgroup_values(&self, value: Val) -> Vec<Option<Val>> {
        match (&self.subgroup_exchange, &self.subgroup_barrier) {
            (Some(exchange), Some(barrier)) => {
                exchange.write(self.subgroup_lane, value);
                barrier.wait();
                let all = exchange.read_all();
                barrier.wait();
                exchange.clear(self.subgroup_lane);
                all
            }
            _ => vec![Some(value)],
        }
    }

    fn store_subgroup_result(&self, frame_id: u32, result: Handle<Expression>, value: Val) {
        self.frames
            .borrow_mut()
            .get_mut(&frame_id)
            .map(|f| f.subgroup_results.insert(result.index(), value));
        self.clear_cache(frame_id);
    }

    pub fn run_entry(&self, entry: &naga::ir::EntryPoint, args: Vec<Val>) -> (Option<Val>, bool) {
        self.run_entry_idx(entry, 0, args)
    }

    pub fn run_entry_idx(
        &self,
        entry: &naga::ir::EntryPoint,
        entry_index: usize,
        args: Vec<Val>,
    ) -> (Option<Val>, bool) {
        let func_key = FuncKey::Entry(entry_index);
        match self.run_function(func_key, &entry.function, args) {
            Flow::Return(v) => (v, false),
            Flow::Kill => (None, true),
            _ => (None, false),
        }
    }

    fn run_function(&self, func_key: FuncKey, func: &Function, args: Vec<Val>) -> Flow {
        let frame_id = self.next_frame.get();
        self.next_frame.set(frame_id + 1);
        let module = &self.shared.module;
        let n_locals = func.local_variables.len();
        let mut locals: Vec<Arc<Mutex<Vec<u8>>>> = Vec::with_capacity(n_locals);
        for _i in 0..n_locals {
            locals.push(Arc::new(Mutex::new(Vec::new())));
        }
        self.frames.borrow_mut().insert(
            frame_id,
            FrameData {
                func_key,
                args,
                locals,
                cache: vec![None; func.expressions.len()],
                call_results: HashMap::new(),
                atomic_results: HashMap::new(),
                wg_load_results: HashMap::new(),
                subgroup_results: HashMap::new(),
            },
        );
        for (handle, local) in func.local_variables.iter() {
            let idx = handle.index();
            let pointee = pointee_handle(module, local.ty);
            let (_, size) = type_layout(module, pointee, Space::Function);
            let bytes = self.frames.borrow()[&frame_id].locals[idx].clone();
            {
                let mut guard = bytes.lock().unwrap();
                if guard.len() < size {
                    guard.resize(size, 0);
                }
            }
            if let Some(init) = local.init {
                let v = self.eval(Some(frame_id), &func.expressions, init);
                let backing = Backing::Bytes(bytes.clone());
                encode_value(
                    module,
                    Declar::Handle(pointee),
                    &v,
                    &backing,
                    0,
                    Space::Function,
                );
            }
        }
        let flow = self.exec_block(frame_id, func, &func.body);
        self.frames.borrow_mut().remove(&frame_id);
        flow
    }

    fn exec_block(&self, frame_id: u32, func: &Function, block: &naga::ir::Block) -> Flow {
        for stmt in block.iter() {
            let flow = self.exec_stmt(frame_id, func, stmt);
            match flow {
                Flow::Normal => {}
                other => return other,
            }
        }
        Flow::Normal
    }

    fn exec_stmt(&self, frame_id: u32, func: &Function, stmt: &Statement) -> Flow {
        let module = self.shared.module.clone();
        let arena = &func.expressions;
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    let _ = self.eval(Some(frame_id), arena, h);
                }
                Flow::Normal
            }
            Statement::Block(b) => self.exec_block(frame_id, func, b),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let c = self.eval(Some(frame_id), arena, *condition);
                if c.as_bool() {
                    self.exec_block(frame_id, func, accept)
                } else {
                    self.exec_block(frame_id, func, reject)
                }
            }
            Statement::Switch { selector, cases } => {
                let sel = self.eval(Some(frame_id), arena, *selector);
                let sel_i = sel.as_i64();
                let sel_u = sel.as_u64();
                let mut start: Option<usize> = None;
                let mut default_idx: Option<usize> = None;
                for (i, case) in cases.iter().enumerate() {
                    match case.value {
                        naga::ir::SwitchValue::I32(v) if v as i64 == sel_i => start = Some(i),
                        naga::ir::SwitchValue::U32(v) if v as u64 == sel_u => start = Some(i),
                        naga::ir::SwitchValue::Default => default_idx = Some(i),
                        _ => {}
                    }
                }
                let mut idx = match start.or(default_idx) {
                    Some(i) => i,
                    None => return Flow::Normal,
                };
                loop {
                    let flow = self.exec_block(frame_id, func, &cases[idx].body);
                    match flow {
                        Flow::Break => return Flow::Normal,
                        Flow::Normal => {}
                        other => return other,
                    }
                    if cases[idx].fall_through && idx + 1 < cases.len() {
                        idx += 1;
                    } else {
                        break;
                    }
                }
                Flow::Normal
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                loop {
                    self.clear_cache(frame_id);
                    let flow = self.exec_block(frame_id, func, body);
                    match flow {
                        Flow::Break => break,
                        Flow::Return(_) | Flow::Kill => return flow,
                        _ => {}
                    }
                    let cflow = self.exec_block(frame_id, func, continuing);
                    match cflow {
                        Flow::Break => break,
                        Flow::Return(_) | Flow::Kill => return cflow,
                        _ => {}
                    }
                    if let Some(cond) = break_if {
                        let v = self.eval(Some(frame_id), arena, *cond);
                        if v.as_bool() {
                            break;
                        }
                    }
                }
                Flow::Normal
            }
            Statement::Break => Flow::Break,
            Statement::Continue => Flow::Continue,
            Statement::Return { value } => {
                let v = value.map(|h| self.eval(Some(frame_id), arena, h));
                Flow::Return(v)
            }
            Statement::Kill => Flow::Kill,
            Statement::ControlBarrier(flags) => {
                const SYNC: naga::ir::Barrier = naga::ir::Barrier::WORK_GROUP
                    .union(naga::ir::Barrier::STORAGE)
                    .union(naga::ir::Barrier::TEXTURE);
                if flags.intersects(SYNC) {
                    if let Some(barrier) = &self.barrier {
                        barrier.wait();
                    }
                } else if flags.contains(naga::ir::Barrier::SUB_GROUP) {
                    if let Some(barrier) = &self.subgroup_barrier {
                        barrier.wait();
                    }
                }
                Flow::Normal
            }
            Statement::MemoryBarrier(_) => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                Flow::Normal
            }
            Statement::Store { pointer, value } => {
                let ptr = match self.eval(Some(frame_id), arena, *pointer) {
                    Val::Ptr(p) => p,
                    other => {
                        log::warn!("recwgpu interp: store to non-pointer {other:?}, skipping");
                        self.clear_cache(frame_id);
                        return Flow::Normal;
                    }
                };
                let v = self.eval(Some(frame_id), arena, *value);
                let pointee = ptr_pointee(&module, &ptr.ty);
                let _atomic_guard = if self.concurrent {
                    Some(
                        self.shared
                            .atomic_lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()),
                    )
                } else {
                    None
                };
                encode_value(&module, pointee, &v, &ptr.backing, ptr.offset, ptr.space);
                drop(_atomic_guard);
                self.clear_cache(frame_id);
                Flow::Normal
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                let img = self.eval(Some(frame_id), arena, *image);
                let coord = self.eval(Some(frame_id), arena, *coordinate);
                let layer =
                    array_index.map(|h| self.eval(Some(frame_id), arena, h).as_i64() as i32);
                let v = self.eval(Some(frame_id), arena, *value);
                let _atomic_guard = if self.concurrent {
                    Some(
                        self.shared
                            .atomic_lock
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()),
                    )
                } else {
                    None
                };
                crate::texture::image_store(&img, &coord, layer, &v, &self.shared);
                drop(_atomic_guard);
                self.clear_cache(frame_id);
                Flow::Normal
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                let ptr = match self.eval(Some(frame_id), arena, *pointer) {
                    Val::Ptr(p) => p,
                    other => {
                        log::warn!("recwgpu interp: atomic on non-pointer {other:?}, skipping");
                        if let Some(rh) = result {
                            self.frames
                                .borrow_mut()
                                .get_mut(&frame_id)
                                .map(|f| f.atomic_results.insert(rh.index(), Val::U32(0)));
                        }
                        self.clear_cache(frame_id);
                        return Flow::Normal;
                    }
                };
                let val = self.eval(Some(frame_id), arena, *value);
                let old = self.atomic_rmw(&ptr, *fun, &val, arena, frame_id);
                if let Some(rh) = result {
                    let stored = match fun {
                        naga::ir::AtomicFunction::Exchange { compare: Some(_) } => old,
                        _ => old,
                    };
                    self.frames
                        .borrow_mut()
                        .get_mut(&frame_id)
                        .map(|f| f.atomic_results.insert(rh.index(), stored));
                }
                self.clear_cache(frame_id);
                Flow::Normal
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                fun,
                value,
            } => {
                let img = self.eval(Some(frame_id), arena, *image);
                let coord = self.eval(Some(frame_id), arena, *coordinate);
                let layer =
                    array_index.map(|h| self.eval(Some(frame_id), arena, h).as_i64() as i32);
                let v = self.eval(Some(frame_id), arena, *value);
                let _atomic_guard = self
                    .shared
                    .atomic_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                crate::texture::image_atomic(&img, &coord, layer, *fun, &v);
                self.clear_cache(frame_id);
                Flow::Normal
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                let ptr = match self.eval(Some(frame_id), arena, *pointer) {
                    Val::Ptr(p) => p,
                    other => {
                        log::warn!("recwgpu interp: workgroupUniformLoad of non-pointer {other:?}");
                        self.frames
                            .borrow_mut()
                            .get_mut(&frame_id)
                            .map(|f| f.wg_load_results.insert(result.index(), Val::U32(0)));
                        return Flow::Normal;
                    }
                };
                let pointee = ptr_pointee(&module, &ptr.ty);
                let v = decode_value(&module, pointee, &ptr.backing, ptr.offset, ptr.space);
                self.frames
                    .borrow_mut()
                    .get_mut(&frame_id)
                    .map(|f| f.wg_load_results.insert(result.index(), v));
                Flow::Normal
            }
            Statement::SubgroupBallot { result, predicate } => {
                let pred = self.eval(Some(frame_id), arena, *predicate).as_bool();
                let values = self.subgroup_values(Val::Bool(pred));
                let mut mask = 0u32;
                for (lane, slot) in values.iter().enumerate() {
                    if lane < 32 && slot.as_ref().map(|v| v.as_bool()).unwrap_or(false) {
                        mask |= 1u32 << lane;
                    }
                }
                self.store_subgroup_result(
                    frame_id,
                    *result,
                    Val::Vec(vec![Val::U32(mask), Val::U32(0), Val::U32(0), Val::U32(0)]),
                );
                Flow::Normal
            }
            Statement::SubgroupGather {
                mode,
                argument,
                result,
            } => {
                let value = self.eval(Some(frame_id), arena, *argument);
                let lane = self.subgroup_lane;
                let eval_lane =
                    |h: &Handle<Expression>| self.eval(Some(frame_id), arena, *h).as_u64() as usize;
                let source = match mode {
                    naga::ir::GatherMode::BroadcastFirst => 0,
                    naga::ir::GatherMode::Broadcast(e) => eval_lane(e),
                    naga::ir::GatherMode::Shuffle(e) => eval_lane(e),
                    naga::ir::GatherMode::ShuffleDown(e) => lane + eval_lane(e),
                    naga::ir::GatherMode::ShuffleUp(e) => lane.saturating_sub(eval_lane(e)),
                    naga::ir::GatherMode::ShuffleXor(e) => lane ^ eval_lane(e),
                    naga::ir::GatherMode::QuadBroadcast(e) => (lane & !3) | (eval_lane(e) & 3),
                    naga::ir::GatherMode::QuadSwap(dir) => {
                        let q = lane & 3;
                        let (x, y) = (q & 1, (q >> 1) & 1);
                        let nq = match dir {
                            naga::ir::Direction::X => (x ^ 1) | (y << 1),
                            naga::ir::Direction::Y => x | ((y ^ 1) << 1),
                            naga::ir::Direction::Diagonal => y | (x << 1),
                        };
                        (lane & !3) | nq
                    }
                };
                let values = self.subgroup_values(value.clone());
                let out = values.get(source).cloned().flatten().unwrap_or(value);
                self.store_subgroup_result(frame_id, *result, out);
                Flow::Normal
            }
            Statement::SubgroupCollectiveOperation {
                op,
                collective_op,
                argument,
                result,
            } => {
                let value = self.eval(Some(frame_id), arena, *argument);
                let values = self.subgroup_values(value.clone());
                let lane = self.subgroup_lane;
                let out = match collective_op {
                    naga::ir::CollectiveOperation::Reduce => {
                        subgroup_fold(*op, &values, usize::MAX, &value)
                    }
                    naga::ir::CollectiveOperation::InclusiveScan => {
                        subgroup_fold(*op, &values, lane + 1, &value)
                    }
                    naga::ir::CollectiveOperation::ExclusiveScan => {
                        subgroup_fold(*op, &values, lane, &value)
                    }
                };
                self.store_subgroup_result(frame_id, *result, out);
                Flow::Normal
            }
            Statement::SubgroupBallotFindBit {
                order,
                argument,
                result,
            } => {
                let mask_val = self.eval(Some(frame_id), arena, *argument);
                let words: Vec<u64> = mask_val.flat_scalars().iter().map(|s| s.as_u64()).collect();
                let bit = |i: usize| (words.get(i / 32).copied().unwrap_or(0) >> (i % 32)) & 1 != 0;
                let found = match order {
                    naga::ir::BallotFindBitOrder::Lsb => (0..128).find(|&i| bit(i)),
                    naga::ir::BallotFindBitOrder::Msb => (0..128).rev().find(|&i| bit(i)),
                };
                let idx = found.unwrap_or(self.subgroup_size);
                self.store_subgroup_result(frame_id, *result, Val::U32(idx as u32));
                Flow::Normal
            }
            Statement::Call {
                function,
                arguments,
                result,
            } => {
                let args: Vec<Val> = arguments
                    .iter()
                    .map(|h| self.eval(Some(frame_id), arena, *h))
                    .collect();
                let callee = &module.functions[*function];
                let flow = self.run_function(FuncKey::Func(function.index()), callee, args);
                let ret = match flow {
                    Flow::Return(v) => v,
                    Flow::Kill => return Flow::Kill,
                    _ => None,
                };
                self.clear_cache(frame_id);
                if let (Some(rh), Some(v)) = (result, ret.clone()) {
                    let mut frames = self.frames.borrow_mut();
                    let frame = frames.get_mut(&frame_id).unwrap();
                    frame.call_results.insert(function.index(), v.clone());
                    if rh.index() < frame.cache.len() {
                        frame.cache[rh.index()] = Some(v);
                    }
                }
                Flow::Normal
            }
            other => {
                log::warn!("recwgpu interp: unsupported statement {other:?}, skipping");
                Flow::Normal
            }
        }
    }

    fn atomic_rmw(
        &self,
        ptr: &PtrVal,
        fun: naga::ir::AtomicFunction,
        val: &Val,
        arena: &Arena<Expression>,
        frame_id: u32,
    ) -> Val {
        let compare_cached = if let naga::ir::AtomicFunction::Exchange {
            compare: Some(cmp_expr),
        } = fun
        {
            Some(self.eval(Some(frame_id), arena, cmp_expr))
        } else {
            None
        };
        let _atomic_guard = self
            .shared
            .atomic_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let module = &self.shared.module;
        let pointee = ptr_pointee(module, &ptr.ty);
        let old = decode_value(module, pointee, &ptr.backing, ptr.offset, ptr.space);
        let (new_val, result) = atomic_apply(&old, &val, fun, |_| {
            compare_cached.clone().unwrap_or(Val::U32(0))
        });
        encode_value(
            module,
            pointee,
            &new_val,
            &ptr.backing,
            ptr.offset,
            ptr.space,
        );
        result
    }

    fn record_captures(&self, fid: u32, h: Handle<Expression>, v: &Val) {
        let fk = {
            let frames = self.frames.borrow();
            match frames.get(&fid) {
                Some(frame) => frame.func_key,
                None => return,
            }
        };
        let capture_hit = self
            .capture
            .as_ref()
            .map(|c| c.func_key == fk && c.expr_idx == h.index())
            .unwrap_or(false);
        if capture_hit {
            let cell = self.capture.as_ref().unwrap().cell.clone();
            let mut slot = cell.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(v.clone());
            }
        }
        let record_all = self
            .capture_keys
            .as_ref()
            .map(|keys| keys.contains(&capture_key(fk, h.index())))
            .unwrap_or(false);
        if record_all {
            let key = capture_key(fk, h.index());
            let mut captured = self.captured.borrow_mut();
            if !captured.iter().any(|(k, _)| *k == key) {
                captured.push((key, v.clone()));
            }
        }
    }

    pub fn eval(
        &self,
        frame_id: Option<u32>,
        arena: &Arena<Expression>,
        h: Handle<Expression>,
    ) -> Val {
        if let Some(fid) = frame_id {
            let hit = {
                let frames = self.frames.borrow();
                frames
                    .get(&fid)
                    .and_then(|frame| frame.cache.get(h.index()))
                    .cloned()
                    .flatten()
            };
            if let Some(v) = hit {
                self.record_captures(fid, h, &v);
                return v;
            }
        }
        let v = self.eval_inner(frame_id, arena, h);
        if let Some(fid) = frame_id {
            self.record_captures(fid, h, &v);
            let mut frames = self.frames.borrow_mut();
            if let Some(frame) = frames.get_mut(&fid) {
                if h.index() < frame.cache.len() {
                    frame.cache[h.index()] = Some(v.clone());
                }
            }
        }
        v
    }

    fn eval_inner(
        &self,
        frame_id: Option<u32>,
        arena: &Arena<Expression>,
        h: Handle<Expression>,
    ) -> Val {
        let module = self.shared.module.clone();
        let expr = &arena[h];
        match expr {
            Expression::Literal(lit) => literal_val(&lit),
            Expression::Constant(c) => {
                let init = module.constants[*c].init;
                self.eval(None, &module.global_expressions, init)
            }
            Expression::Override(o) => {
                let ov = &module.overrides[*o];
                if let Some(name) = &ov.name {
                    if let Some(v) = self.shared.overrides.get(name) {
                        return scalar_convert(
                            &Val::F64(*v),
                            ov.ty_kind(&module),
                            ov.ty_width(&module),
                        );
                    }
                }
                match ov.init {
                    Some(init) => self.eval(None, &module.global_expressions, init),
                    None => zero_val(&module, ov.ty),
                }
            }
            Expression::ZeroValue(ty) => zero_val(&module, *ty),
            Expression::Compose { ty, components } => {
                let vals: Vec<Val> = components
                    .iter()
                    .map(|c| self.eval(frame_id, arena, *c))
                    .collect();
                compose_val(&module, *ty, vals)
            }
            Expression::Access { base, index } => {
                let idx = self.eval(frame_id, arena, *index).as_i64() as usize;
                self.access(frame_id, arena, *base, idx, false)
            }
            Expression::AccessIndex { base, index } => {
                self.access(frame_id, arena, *base, *index as usize, true)
            }
            Expression::Splat { size, value } => {
                let v = self.eval(frame_id, arena, *value);
                let n = match size {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                Val::Vec(vec![v; n])
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let v = self.eval(frame_id, arena, *vector);
                let elems = v.flat_scalars();
                let n = match size {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let p = match pattern[i] {
                        naga::ir::SwizzleComponent::X => 0,
                        naga::ir::SwizzleComponent::Y => 1,
                        naga::ir::SwizzleComponent::Z => 2,
                        naga::ir::SwizzleComponent::W => 3,
                    };
                    out.push(elems[p].clone());
                }
                Val::Vec(out)
            }
            Expression::FunctionArgument(i) => {
                let Some(fid) = frame_id else {
                    return Val::U32(0);
                };
                self.frames
                    .borrow()
                    .get(&fid)
                    .and_then(|f| f.args.get(*i as usize).cloned())
                    .unwrap_or(Val::U32(0))
            }
            Expression::GlobalVariable(g) => self.global_value(*g),
            Expression::LocalVariable(l) => {
                let Some(fid) = frame_id else {
                    return Val::U32(0);
                };
                let (bytes, func_key) = {
                    let frames = self.frames.borrow();
                    let frame = &frames[&fid];
                    (frame.locals[l.index()].clone(), frame.func_key)
                };
                let func = frame_function(&module, func_key);
                let local = &func.local_variables[*l];
                Val::Ptr(PtrVal {
                    backing: Backing::Bytes(bytes),
                    offset: 0,
                    ty: PtrTy::from_type_handle(&module, local.ty),
                    space: Space::Function,
                })
            }
            Expression::Load { pointer } => {
                let ptr = match self.eval(frame_id, arena, *pointer) {
                    Val::Ptr(p) => p,
                    other => {
                        log::warn!("recwgpu interp: load of non-pointer {other:?}, reading zero");
                        return Val::U32(0);
                    }
                };
                let pointee = ptr_pointee(&module, &ptr.ty);
                decode_value(&module, pointee, &ptr.backing, ptr.offset, ptr.space)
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
                let img = self.eval(frame_id, arena, *image);
                let samp = self.eval(frame_id, arena, *sampler);
                let coord = self.eval(frame_id, arena, *coordinate);
                let layer = array_index.map(|hh| self.eval(frame_id, arena, hh).as_i64() as i32);
                let bias = match level {
                    naga::ir::SampleLevel::Bias(bh) => {
                        Some(self.eval(frame_id, arena, *bh).as_f32())
                    }
                    _ => None,
                };
                let grad = match level {
                    naga::ir::SampleLevel::Gradient { x, y } => Some((
                        self.eval(frame_id, arena, *x),
                        self.eval(frame_id, arena, *y),
                    )),
                    _ => None,
                };
                let depth = depth_ref.map(|hh| self.eval(frame_id, arena, hh).as_f32());
                let offset_val = offset.map(|hh| self.eval(frame_id, arena, hh));
                crate::texture::image_sample(
                    self,
                    frame_id,
                    arena,
                    *coordinate,
                    &img,
                    &samp,
                    *gather,
                    &coord,
                    layer,
                    offset_val.as_ref(),
                    level,
                    bias,
                    grad.as_ref(),
                    depth,
                    *clamp_to_edge,
                )
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                let img = self.eval(frame_id, arena, *image);
                let coord = self.eval(frame_id, arena, *coordinate);
                let layer = array_index.map(|hh| self.eval(frame_id, arena, hh).as_i64() as i32);
                let level_v = level
                    .map(|hh| self.eval(frame_id, arena, hh).as_u64() as u32)
                    .unwrap_or(0);
                let sample_v = sample.map(|hh| self.eval(frame_id, arena, hh).as_u64() as u32);
                crate::texture::image_load(&img, &coord, layer, level_v, sample_v)
            }
            Expression::ImageQuery { image, query } => {
                let img = self.eval(frame_id, arena, *image);
                let level_v = match query {
                    ImageQuery::Size { level: Some(lh) } => {
                        Some(self.eval(frame_id, arena, *lh).as_u64() as u32)
                    }
                    _ => None,
                };
                crate::texture::image_query(&img, *query, level_v)
            }
            Expression::Unary { op, expr } => {
                let v = self.eval(frame_id, arena, *expr);
                unary_op(*op, &v)
            }
            Expression::Binary { op, left, right } => {
                let a = self.eval(frame_id, arena, *left);
                let b = self.eval(frame_id, arena, *right);
                binary_op(*op, &a, &b)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let c = self.eval(frame_id, arena, *condition);
                let a = self.eval(frame_id, arena, *accept);
                let b = self.eval(frame_id, arena, *reject);
                select_op(&c, &a, &b)
            }
            Expression::Derivative {
                axis,
                ctrl: _,
                expr,
            } => {
                let _ = ctrl_unused();
                let cur = self.eval(frame_id, arena, *expr);
                match axis {
                    DerivativeAxis::X => {
                        let nb = self
                            .neighbour_value(frame_id, arena, *expr, DerivativeAxis::X)
                            .unwrap_or_else(|| cur.clone());
                        map2(&nb, &cur, &|x, y| sub_scalar(x, y))
                    }
                    DerivativeAxis::Y => {
                        let nb = self
                            .neighbour_value(frame_id, arena, *expr, DerivativeAxis::Y)
                            .unwrap_or_else(|| cur.clone());
                        map2(&nb, &cur, &|x, y| sub_scalar(x, y))
                    }
                    DerivativeAxis::Width => {
                        let nx = self
                            .neighbour_value(frame_id, arena, *expr, DerivativeAxis::X)
                            .unwrap_or_else(|| cur.clone());
                        let ny = self
                            .neighbour_value(frame_id, arena, *expr, DerivativeAxis::Y)
                            .unwrap_or_else(|| cur.clone());
                        map3(&nx, &cur, &ny, &|x, c, y| {
                            let dx = sub_scalar(x, c);
                            let dy = sub_scalar(y, c);
                            add_scalar(&abs_scalar(&dx), &abs_scalar(&dy))
                        })
                    }
                }
            }
            Expression::Relational { fun, argument } => {
                let v = self.eval(frame_id, arena, *argument);
                relational_op(*fun, &v)
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                let a = self.eval(frame_id, arena, *arg);
                let b = arg1.map(|hh| self.eval(frame_id, arena, hh));
                let c = arg2.map(|hh| self.eval(frame_id, arena, hh));
                let d = arg3.map(|hh| self.eval(frame_id, arena, hh));
                math_op(*fun, &a, b.as_ref(), c.as_ref(), d.as_ref(), &module)
            }
            Expression::As { expr, target } => {
                let v = self.eval(frame_id, arena, *expr);
                map1(&v, &|x| scalar_convert(x, target.kind, target.width as u32))
            }
            Expression::Bitcast { expr, ty } => {
                let v = self.eval(frame_id, arena, *expr);
                bitcast_op(&module, *ty, &v)
            }
            Expression::CallResult(f) => {
                let Some(fid) = frame_id else {
                    return Val::U32(0);
                };
                self.frames
                    .borrow()
                    .get(&fid)
                    .and_then(|fr| fr.call_results.get(&f.index()).cloned())
                    .unwrap_or(Val::U32(0))
            }
            Expression::AtomicResult { .. } => {
                let Some(fid) = frame_id else {
                    return Val::U32(0);
                };
                self.frames
                    .borrow()
                    .get(&fid)
                    .and_then(|fr| fr.atomic_results.get(&h.index()).cloned())
                    .unwrap_or(Val::U32(0))
            }
            Expression::WorkGroupUniformLoadResult { .. } => {
                let Some(fid) = frame_id else {
                    return Val::U32(0);
                };
                self.frames
                    .borrow()
                    .get(&fid)
                    .and_then(|fr| fr.wg_load_results.get(&h.index()).cloned())
                    .unwrap_or(Val::U32(0))
            }
            Expression::SubgroupBallotResult => {
                let Some(fid) = frame_id else {
                    return Val::Vec(vec![Val::U32(0); 4]);
                };
                self.frames
                    .borrow()
                    .get(&fid)
                    .and_then(|fr| fr.subgroup_results.get(&h.index()).cloned())
                    .unwrap_or_else(|| Val::Vec(vec![Val::U32(0); 4]))
            }
            Expression::SubgroupOperationResult { ty } => {
                let Some(fid) = frame_id else {
                    return zero_val(&module, *ty);
                };
                self.frames
                    .borrow()
                    .get(&fid)
                    .and_then(|fr| fr.subgroup_results.get(&h.index()).cloned())
                    .unwrap_or_else(|| zero_val(&module, *ty))
            }
            Expression::ArrayLength(ptr_expr) => {
                let ptr = match self.eval(frame_id, arena, *ptr_expr) {
                    Val::Ptr(p) => p,
                    other => {
                        log::warn!("recwgpu interp: ArrayLength of non-pointer {other:?}");
                        return Val::U32(0);
                    }
                };
                let pointee = ptr_pointee(&module, &ptr.ty);
                let stride = match pointee {
                    Declar::Handle(h) => array_stride(&module, h, ptr.space),
                    Declar::ValuePointer { scalar, .. } => scalar.width as usize,
                };
                let remaining = ptr.backing.len().saturating_sub(ptr.offset);
                Val::U32((remaining / stride.max(1)) as u32)
            }
            other => {
                log::warn!("recwgpu interp: unsupported expression {other:?}, evaluating to zero");
                Val::U32(0)
            }
        }
    }

    pub(crate) fn neighbour_value(
        &self,
        frame_id: Option<u32>,
        arena: &Arena<Expression>,
        expr: Handle<Expression>,
        axis: DerivativeAxis,
    ) -> Option<Val> {
        if let Some(values) = &self.neighbour_values {
            let fid = frame_id?;
            let cur_func_key = self.frames.borrow().get(&fid)?.func_key;
            let key = capture_key(cur_func_key, expr.index());
            let map = match axis {
                DerivativeAxis::X | DerivativeAxis::Width => &values.x,
                DerivativeAxis::Y => &values.y,
            };
            return map
                .as_ref()
                .and_then(|m| m.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()));
        }
        let neighbour = self.neighbour.clone()?;
        if self.in_neighbour {
            return None;
        }
        let fid = frame_id?;
        let cur_func_key = self.frames.borrow().get(&fid)?.func_key;
        let cell: Arc<Mutex<Option<Val>>> = Arc::new(Mutex::new(None));
        let mut runner = Runner::new(neighbour.shared.clone());
        runner.in_neighbour = true;
        runner.capture = Some(Capture {
            func_key: cur_func_key,
            expr_idx: expr.index(),
            cell: cell.clone(),
        });
        let module = neighbour.shared.module.clone();
        let entry = &module.entry_points[neighbour.entry_index];
        let args = match axis {
            DerivativeAxis::X => neighbour.args_x.clone(),
            DerivativeAxis::Y => neighbour.args_y.clone(),
            DerivativeAxis::Width => neighbour.args_x.clone(),
        };
        let _ = arena;
        runner.run_entry_idx(entry, neighbour.entry_index, args);
        let out = cell.lock().unwrap_or_else(|e| e.into_inner()).take();
        out
    }

    fn access(
        &self,
        frame_id: Option<u32>,
        arena: &Arena<Expression>,
        base: Handle<Expression>,
        index: usize,
        _is_index: bool,
    ) -> Val {
        let module = self.shared.module.clone();
        let base_v = self.eval(frame_id, arena, base);
        match base_v {
            Val::Ptr(ptr) => {
                let (new_offset, new_ty) = ptr_access(&module, &ptr, index, _is_index);
                Val::Ptr(PtrVal {
                    offset: new_offset,
                    ty: new_ty,
                    ..ptr
                })
            }
            Val::Vec(elems) => elems.get(index).cloned().unwrap_or(Val::U32(0)),
            Val::Mat { elems, rows, .. } => {
                let rows = rows as usize;
                elems
                    .get(index * rows..(index + 1) * rows)
                    .map(|s| Val::Vec(s.to_vec()))
                    .unwrap_or(Val::U32(0))
            }
            Val::Arr(elems) => elems.get(index).cloned().unwrap_or(Val::U32(0)),
            Val::Struct(fields) => fields.get(index).cloned().unwrap_or(Val::U32(0)),
            other => {
                log::warn!("recwgpu interp: access on non-indexable {other:?}");
                Val::U32(0)
            }
        }
    }

    fn global_value(&self, g: Handle<naga::ir::GlobalVariable>) -> Val {
        let module = self.shared.module.clone();
        let global = &module.global_variables[g];
        let pointee = pointee_handle(&module, global.ty);
        match global.space {
            AddressSpace::Handle => {
                let dummy_for_type = |module: &Module, ty: Handle<naga::ir::Type>| -> Val {
                    match &module.types[ty].inner {
                        naga::ir::TypeInner::Sampler { .. } => {
                            Val::Sampler(crate::texture::dummy_sampler())
                        }
                        _ => Val::Texture(crate::texture::dummy_texture_view()),
                    }
                };
                let Some(binding) = &global.binding else {
                    warn_once_missing_binding();
                    return dummy_for_type(&module, pointee);
                };
                let Some(res) = self.shared.bindings.get(binding.group, binding.binding) else {
                    warn_once_missing_binding();
                    return dummy_for_type(&module, pointee);
                };
                match res {
                    BoundResource::TextureView(v) => Val::Texture(v.clone()),
                    BoundResource::Sampler(s) => Val::Sampler(s.clone()),
                    BoundResource::Buffer { .. } => {
                        log::warn!("recwgpu interp: buffer bound to handle global, using dummy");
                        dummy_for_type(&module, pointee)
                    }
                }
            }
            AddressSpace::Storage { .. } | AddressSpace::Uniform => {
                let space = Space::from_addr(global.space);
                if let Some(binding) = &global.binding {
                    match self.shared.bindings.get(binding.group, binding.binding) {
                        Some(BoundResource::Buffer { buffer, offset, .. }) => Val::Ptr(PtrVal {
                            backing: Backing::Buffer(buffer.clone(), *offset),
                            offset: 0,
                            ty: PtrTy::Handle(pointee),
                            space,
                        }),
                        _ => {
                            warn_once_missing_binding();
                            let size = type_layout(&module, pointee, space).1.max(64);
                            Val::Ptr(PtrVal {
                                backing: Backing::Bytes(Arc::new(Mutex::new(vec![0u8; size]))),
                                offset: 0,
                                ty: PtrTy::Handle(pointee),
                                space,
                            })
                        }
                    }
                } else {
                    let size = type_layout(&module, pointee, space).1;
                    Val::Ptr(PtrVal {
                        backing: Backing::Bytes(self.private_bytes(g.index(), size)),
                        offset: 0,
                        ty: PtrTy::Handle(pointee),
                        space,
                    })
                }
            }
            AddressSpace::WorkGroup => {
                let size = type_layout(&module, pointee, Space::Function).1;
                Val::Ptr(PtrVal {
                    backing: Backing::Bytes(self.workgroup_bytes(g.index(), size)),
                    offset: 0,
                    ty: PtrTy::Handle(pointee),
                    space: Space::Function,
                })
            }
            AddressSpace::Private => {
                let size = type_layout(&module, pointee, Space::Function).1;
                let bytes = self.private_bytes(g.index(), size);
                if let Some(init) = global.init {
                    let v = self.eval(None, &module.global_expressions, init);
                    encode_value(
                        &module,
                        Declar::Handle(pointee),
                        &v,
                        &Backing::Bytes(bytes.clone()),
                        0,
                        Space::Function,
                    );
                }
                Val::Ptr(PtrVal {
                    backing: Backing::Bytes(bytes),
                    offset: 0,
                    ty: PtrTy::Handle(pointee),
                    space: Space::Function,
                })
            }
            AddressSpace::Immediate => Val::Ptr(PtrVal {
                backing: Backing::Bytes(self.shared.immediates.clone()),
                offset: 0,
                ty: PtrTy::Handle(pointee),
                space: Space::Uniform,
            }),
            AddressSpace::Function => {
                log::warn!("recwgpu interp: function-space global, reading zero");
                Val::U32(0)
            }
            _ => {
                log::warn!(
                    "recwgpu interp: unsupported address space {:?}",
                    global.space
                );
                Val::U32(0)
            }
        }
    }
}

fn warn_once_missing_binding() {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        log::warn!(
            "recwgpu interp: shader binding not set for this draw; using zero/dummy resource"
        );
    }
}

fn ctrl_unused() {}

pub struct NeighbourArgs {
    pub args_x: Vec<Val>,
    pub args_y: Vec<Val>,
}

impl Neighbour {
    pub fn new(
        shared: Arc<ExecShared>,
        entry_index: usize,
        entry_addr: usize,
        args_x: Vec<Val>,
        args_y: Vec<Val>,
    ) -> Neighbour {
        Neighbour {
            shared,
            entry_index,
            entry_addr,
            args_x,
            args_y,
        }
    }
}

pub fn frame_function<'m>(module: &'m Module, fk: FuncKey) -> &'m Function {
    match fk {
        FuncKey::Func(i) => {
            let (h, f) = module
                .functions
                .iter()
                .find(|(h, _)| h.index() == i)
                .expect("recwgpu interp: function not found");
            let _ = h;
            f
        }
        FuncKey::Entry(idx) => &module.entry_points[idx].function,
        FuncKey::Global => panic!("recwgpu interp: Global frame has no function"),
    }
}

pub fn ptr_pointee(_module: &Module, ty: &PtrTy) -> Declar {
    match ty {
        PtrTy::Handle(h) => Declar::Handle(*h),
        PtrTy::ValuePointer { size, scalar } => Declar::ValuePointer {
            size: *size,
            scalar: *scalar,
        },
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Declar {
    Handle(Handle<naga::ir::Type>),
    ValuePointer {
        size: Option<VectorSize>,
        scalar: naga::ir::Scalar,
    },
}

impl Declar {
    pub fn to_handle_or_none(&self, _module: &Module) -> Option<Handle<naga::ir::Type>> {
        match self {
            Declar::Handle(h) => Some(*h),
            Declar::ValuePointer { .. } => None,
        }
    }
}

pub fn layout_of(module: &Module, d: Declar, space: Space) -> (usize, usize) {
    match d {
        Declar::Handle(h) => type_layout(module, h, space),
        Declar::ValuePointer { size, scalar } => match size {
            None => (scalar.width as usize, scalar.width as usize),
            Some(s) => (
                vec_align(s, scalar.width as u32, space),
                vec_size(s, scalar.width as u32),
            ),
        },
    }
}

pub fn decode_value(
    module: &Module,
    d: Declar,
    backing: &Backing,
    offset: usize,
    space: Space,
) -> Val {
    match d {
        Declar::ValuePointer { size, scalar } => match size {
            None => decode_scalar(backing, offset, scalar),
            Some(s) => {
                let n = match s {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                let w = scalar.width as usize;
                Val::Vec(
                    (0..n)
                        .map(|i| decode_scalar_at(backing, offset + i * w, scalar))
                        .collect(),
                )
            }
        },
        Declar::Handle(h) => decode_handle(module, h, backing, offset, space),
    }
}

fn decode_handle(
    module: &Module,
    h: Handle<naga::ir::Type>,
    backing: &Backing,
    offset: usize,
    space: Space,
) -> Val {
    match &module.types[h].inner {
        TypeInner::Pointer { base, .. } => decode_handle(module, *base, backing, offset, space),
        TypeInner::ValuePointer { size, scalar, .. } => decode_value(
            module,
            Declar::ValuePointer {
                size: *size,
                scalar: *scalar,
            },
            backing,
            offset,
            space,
        ),
        TypeInner::Scalar(s) => decode_scalar_at(backing, offset, *s),
        TypeInner::Atomic(s) => decode_scalar_at(backing, offset, *s),
        TypeInner::Vector { size, scalar } => {
            let n = match size {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            let w = scalar.width as usize;
            Val::Vec(
                (0..n)
                    .map(|i| decode_scalar_at(backing, offset + i * w, *scalar))
                    .collect(),
            )
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let stride = matrix_col_stride(*rows, *scalar, space);
            let rn = match rows {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            let w = scalar.width as usize;
            let mut elems = Vec::new();
            for c in 0..*columns as usize {
                for r in 0..rn {
                    elems.push(decode_scalar_at(
                        backing,
                        offset + c * stride + r * w,
                        *scalar,
                    ));
                }
            }
            Val::Mat {
                cols: *columns as u8,
                rows: rn as u8,
                elems,
            }
        }
        TypeInner::Array { base, size, .. } => {
            let stride = array_stride(module, *base, space);
            let count = match size {
                ArraySize::Constant(c) => c.get() as usize,
                ArraySize::Dynamic => backing.len().saturating_sub(offset) / stride.max(1),
                ArraySize::Pending(_) => 0,
            };
            Val::Arr(
                (0..count)
                    .map(|i| decode_handle(module, *base, backing, offset + i * stride, space))
                    .collect(),
            )
        }
        TypeInner::Struct { members, .. } => {
            let offsets = struct_member_offsets(module, h, space);
            Val::Struct(
                members
                    .iter()
                    .enumerate()
                    .map(|(i, m)| decode_handle(module, m.ty, backing, offset + offsets[i], space))
                    .collect(),
            )
        }
        other => {
            log::warn!("recwgpu interp: decode unsupported type {other:?}, reading zero");
            Val::U32(0)
        }
    }
}

pub fn encode_value(
    module: &Module,
    d: Declar,
    v: &Val,
    backing: &Backing,
    offset: usize,
    space: Space,
) {
    match d {
        Declar::ValuePointer { size, scalar } => match size {
            None => encode_scalar(backing, offset, &v.clone(), scalar),
            Some(s) => {
                let elems = v.flat_scalars();
                let w = scalar.width as usize;
                for (i, e) in elems.iter().enumerate() {
                    encode_scalar(backing, offset + i * w, e, scalar);
                }
                let _ = s;
            }
        },
        Declar::Handle(h) => encode_handle(module, h, v, backing, offset, space),
    }
}

fn encode_handle(
    module: &Module,
    h: Handle<naga::ir::Type>,
    v: &Val,
    backing: &Backing,
    offset: usize,
    space: Space,
) {
    match &module.types[h].inner {
        TypeInner::Pointer { base, .. } => encode_handle(module, *base, v, backing, offset, space),
        TypeInner::ValuePointer { size, scalar, .. } => encode_value(
            module,
            Declar::ValuePointer {
                size: *size,
                scalar: *scalar,
            },
            v,
            backing,
            offset,
            space,
        ),
        TypeInner::Scalar(s) => encode_scalar(backing, offset, v, *s),
        TypeInner::Atomic(s) => encode_scalar(backing, offset, v, *s),
        TypeInner::Vector { size: _, scalar } => {
            let elems = v.flat_scalars();
            let w = scalar.width as usize;
            for (i, e) in elems.iter().enumerate() {
                encode_scalar(backing, offset + i * w, e, *scalar);
            }
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let stride = matrix_col_stride(*rows, *scalar, space);
            let rn = match rows {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            let w = scalar.width as usize;
            let elems = v.flat_scalars();
            for c in 0..*columns as usize {
                for r in 0..rn {
                    let idx = c * rn + r;
                    if idx < elems.len() {
                        encode_scalar(backing, offset + c * stride + r * w, &elems[idx], *scalar);
                    }
                }
            }
        }
        TypeInner::Array { base, .. } => {
            let stride = array_stride(module, *base, space);
            let elems = match v {
                Val::Arr(e) => e.clone(),
                _ => vec![v.clone()],
            };
            for (i, e) in elems.iter().enumerate() {
                encode_handle(module, *base, e, backing, offset + i * stride, space);
            }
        }
        TypeInner::Struct { members, .. } => {
            let offsets = struct_member_offsets(module, h, space);
            let fields = match v {
                Val::Struct(f) => f.clone(),
                _ => vec![v.clone()],
            };
            for (i, m) in members.iter().enumerate() {
                if i < fields.len() {
                    encode_handle(
                        module,
                        m.ty,
                        &fields[i],
                        backing,
                        offset + offsets[i],
                        space,
                    );
                }
            }
        }
        other => {
            log::warn!("recwgpu interp: encode unsupported type {other:?}, ignoring");
        }
    }
}

fn decode_scalar(backing: &Backing, offset: usize, s: naga::ir::Scalar) -> Val {
    decode_scalar_at(backing, offset, s)
}

fn decode_scalar_at(backing: &Backing, offset: usize, s: naga::ir::Scalar) -> Val {
    let w = s.width as usize;
    let mut buf = vec![0u8; w.max(1)];
    backing.read(offset, &mut buf);
    match (s.kind, s.width) {
        (ScalarKind::Float, 8) => Val::F64(f64::from_le_bytes(buf[..8].try_into().unwrap())),
        (ScalarKind::Float, 4) => Val::F32(f32::from_le_bytes(buf[..4].try_into().unwrap())),
        (ScalarKind::Float, 2) => Val::F32(half_to_f32(u16::from_le_bytes(
            buf[..2].try_into().unwrap(),
        ))),
        (ScalarKind::Sint, 8) => Val::I64(i64::from_le_bytes(buf[..8].try_into().unwrap())),
        (ScalarKind::Sint, 4) => Val::I32(i32::from_le_bytes(buf[..4].try_into().unwrap())),
        (ScalarKind::Sint, 2) => Val::I32(i16::from_le_bytes(buf[..2].try_into().unwrap()) as i32),
        (ScalarKind::Sint, 1) => Val::I32(buf[0] as i8 as i32),
        (ScalarKind::Uint, 8) => Val::U64(u64::from_le_bytes(buf[..8].try_into().unwrap())),
        (ScalarKind::Uint, 4) => Val::U32(u32::from_le_bytes(buf[..4].try_into().unwrap())),
        (ScalarKind::Uint, 2) => Val::U32(u16::from_le_bytes(buf[..2].try_into().unwrap()) as u32),
        (ScalarKind::Uint, 1) => Val::U32(buf[0] as u32),
        (ScalarKind::Bool, _) => {
            let mut b = [0u8; 4];
            backing.read(offset, &mut b);
            Val::Bool(u32::from_le_bytes(b) != 0)
        }
        _ => Val::U32(0),
    }
}

fn encode_scalar(backing: &Backing, offset: usize, v: &Val, s: naga::ir::Scalar) {
    let bytes: Vec<u8> = match (s.kind, s.width) {
        (ScalarKind::Float, 8) => v.as_f64().to_le_bytes().to_vec(),
        (ScalarKind::Float, 4) => v.as_f32().to_le_bytes().to_vec(),
        (ScalarKind::Float, 2) => f32_to_half(v.as_f32()).to_le_bytes().to_vec(),
        (ScalarKind::Sint, 8) => v.as_i64().to_le_bytes().to_vec(),
        (ScalarKind::Sint, 4) => (v.as_i64() as i32).to_le_bytes().to_vec(),
        (ScalarKind::Sint, 2) => (v.as_i64() as i16).to_le_bytes().to_vec(),
        (ScalarKind::Sint, 1) => vec![v.as_i64() as u8],
        (ScalarKind::Uint, 8) => v.as_u64().to_le_bytes().to_vec(),
        (ScalarKind::Uint, 4) => (v.as_u64() as u32).to_le_bytes().to_vec(),
        (ScalarKind::Uint, 2) => (v.as_u64() as u16).to_le_bytes().to_vec(),
        (ScalarKind::Uint, 1) => vec![v.as_u64() as u8],
        (ScalarKind::Bool, _) => (v.as_bool() as u32).to_le_bytes().to_vec(),
        _ => (v.as_u64() as u32).to_le_bytes().to_vec(),
    };
    backing.write(offset, &bytes);
}

pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        let val = (frac as f32) / 1024.0 * (2f32).powi(-14);
        return if sign == 1 { -val } else { val };
    }
    if exp == 31 {
        return if frac == 0 {
            if sign == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else {
            f32::NAN
        };
    }
    let val = (1.0 + frac as f32 / 1024.0) * (2f32).powi(exp - 15);
    if sign == 1 { -val } else { val }
}

pub fn f32_to_half(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00;
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x800000;
        let shift = (14 - e) as u32;
        let out = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (out & 1) == 1) {
            out + 1
        } else {
            out
        };
        return sign | rounded as u16;
    }
    sign | ((e as u16) << 10) | ((frac >> 13) as u16)
}

pub fn ptr_access(module: &Module, ptr: &PtrVal, index: usize, is_index: bool) -> (usize, PtrTy) {
    let d = ptr_pointee(module, &ptr.ty);
    match d {
        Declar::ValuePointer { scalar, .. } => (
            ptr.offset + index * scalar.width as usize,
            PtrTy::ValuePointer { size: None, scalar },
        ),
        Declar::Handle(h) => match &module.types[h].inner {
            TypeInner::Array { base, .. } => {
                let stride = array_stride(module, *base, ptr.space);
                (ptr.offset + index * stride, PtrTy::Handle(*base))
            }
            TypeInner::Vector { scalar, .. } => (
                ptr.offset + index * scalar.width as usize,
                PtrTy::ValuePointer {
                    size: None,
                    scalar: *scalar,
                },
            ),
            TypeInner::Matrix { rows, scalar, .. } => {
                let stride = matrix_col_stride(*rows, *scalar, ptr.space);
                (
                    ptr.offset + index * stride,
                    PtrTy::ValuePointer {
                        size: Some(*rows),
                        scalar: *scalar,
                    },
                )
            }
            TypeInner::Struct { .. } => {
                assert!(
                    is_index,
                    "recwgpu interp: struct access must use AccessIndex"
                );
                let offsets = struct_member_offsets(module, h, ptr.space);
                let TypeInner::Struct { members, .. } = &module.types[h].inner else {
                    unreachable!()
                };
                (
                    ptr.offset + offsets[index],
                    PtrTy::Handle(members[index].ty),
                )
            }
            TypeInner::Scalar(s) => (
                ptr.offset + index * s.width as usize,
                PtrTy::ValuePointer {
                    size: None,
                    scalar: *s,
                },
            ),
            _ => (ptr.offset, ptr.ty.clone()),
        },
    }
}

pub fn zero_val(module: &Module, h: Handle<naga::ir::Type>) -> Val {
    match &module.types[h].inner {
        TypeInner::Pointer { base, .. } => zero_val(module, *base),
        TypeInner::ValuePointer { size, scalar, .. } => match size {
            None => zero_scalar(*scalar),
            Some(s) => {
                let n = match s {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                Val::Vec(vec![zero_scalar(*scalar); n])
            }
        },
        TypeInner::Scalar(s) => zero_scalar(*s),
        TypeInner::Atomic(s) => zero_scalar(*s),
        TypeInner::Vector { size, scalar } => {
            let n = match size {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            Val::Vec(vec![zero_scalar(*scalar); n])
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let cn = *columns as usize;
            let rn = match rows {
                VectorSize::Bi => 2,
                VectorSize::Tri => 3,
                VectorSize::Quad => 4,
            };
            Val::Mat {
                cols: cn as u8,
                rows: rn as u8,
                elems: vec![zero_scalar(*scalar); cn * rn],
            }
        }
        TypeInner::Array { base, size, .. } => {
            let count = match size {
                ArraySize::Constant(c) => c.get() as usize,
                _ => 0,
            };
            Val::Arr((0..count).map(|_| zero_val(module, *base)).collect())
        }
        TypeInner::Struct { members, .. } => {
            Val::Struct(members.iter().map(|m| zero_val(module, m.ty)).collect())
        }
        _ => Val::U32(0),
    }
}

pub fn zero_scalar(s: naga::ir::Scalar) -> Val {
    match (s.kind, s.width) {
        (ScalarKind::Float, 8) => Val::F64(0.0),
        (ScalarKind::Float, _) => Val::F32(0.0),
        (ScalarKind::Sint, 8) => Val::I64(0),
        (ScalarKind::Sint, _) => Val::I32(0),
        (ScalarKind::Uint, 8) => Val::U64(0),
        (ScalarKind::Uint, _) => Val::U32(0),
        (ScalarKind::Bool, _) => Val::Bool(false),
        _ => Val::U32(0),
    }
}

pub fn literal_val(lit: &naga::ir::Literal) -> Val {
    use naga::ir::Literal::*;
    match lit {
        F64(v) => Val::F64(*v),
        F32(v) => Val::F32(*v),
        F16(v) => Val::F32(half_to_f32(u16::from_le_bytes(v.to_le_bytes()))),
        U16(v) => Val::U32(*v as u32),
        I16(v) => Val::I32(*v as i32),
        U32(v) => Val::U32(*v),
        I32(v) => Val::I32(*v),
        U64(v) => Val::U64(*v),
        I64(v) => Val::I64(*v),
        Bool(v) => Val::Bool(*v),
        AbstractInt(v) => Val::I32(*v as i32),
        AbstractFloat(v) => Val::F32(*v as f32),
    }
}

pub fn compose_val(module: &Module, ty: Handle<naga::ir::Type>, vals: Vec<Val>) -> Val {
    match &module.types[ty].inner {
        TypeInner::Vector { .. } => {
            let elems: Vec<Val> = vals.iter().flat_map(|v| v.flat_scalars()).collect();
            Val::Vec(elems)
        }
        TypeInner::Matrix { columns, rows, .. } => {
            let elems: Vec<Val> = vals.iter().flat_map(|v| v.flat_scalars()).collect();
            Val::Mat {
                cols: *columns as u8,
                rows: match rows {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                } as u8,
                elems,
            }
        }
        TypeInner::Array { .. } => Val::Arr(vals),
        TypeInner::Struct { .. } => Val::Struct(vals),
        TypeInner::Scalar(_) => vals.into_iter().next().unwrap_or(Val::U32(0)),
        _ => vals.into_iter().next().unwrap_or(Val::U32(0)),
    }
}

pub fn unary_op(op: UnaryOperator, v: &Val) -> Val {
    map1(v, &|x| match op {
        UnaryOperator::Negate => match x {
            Val::F32(f) => Val::F32(-f),
            Val::F64(f) => Val::F64(-f),
            Val::I64(i) => Val::I64(i.wrapping_neg()),
            Val::U64(u) => Val::U64(u.wrapping_neg()),
            _ => Val::I32((x.as_i64() as i32).wrapping_neg()),
        },
        UnaryOperator::LogicalNot => Val::Bool(!x.as_bool()),
        UnaryOperator::BitwiseNot => match x {
            Val::U64(u) => Val::U64(!u),
            Val::I64(i) => Val::I64(!i),
            _ => Val::U32(!(x.as_u64() as u32)),
        },
    })
}

pub(crate) fn sub_scalar(a: &Val, b: &Val) -> Val {
    binary_op(BinaryOperator::Subtract, a, b)
}
fn add_scalar(a: &Val, b: &Val) -> Val {
    binary_op(BinaryOperator::Add, a, b)
}
fn abs_scalar(a: &Val) -> Val {
    map1(a, &|x| match x {
        Val::F32(f) => Val::F32(f.abs()),
        Val::F64(f) => Val::F64(f.abs()),
        Val::I64(i) => Val::I64(i.abs()),
        _ => Val::I32((x.as_i64() as i32).abs()),
    })
}

pub fn binary_op(op: BinaryOperator, a: &Val, b: &Val) -> Val {
    if op == BinaryOperator::Multiply {
        if let Val::Mat {
            cols: ac,
            rows: ar,
            elems: ae,
        } = a
        {
            match b {
                Val::Mat {
                    cols: bc,
                    rows: br,
                    elems: be,
                } => {
                    if *ar == *bc {
                        let mut out = vec![Val::F32(0.0); (*ac as usize) * (*br as usize)];
                        for c in 0..*bc as usize {
                            for r in 0..*ar as usize {
                                let mut acc = Val::F32(0.0);
                                for k in 0..*ac as usize {
                                    acc = binary_op(
                                        BinaryOperator::Add,
                                        &acc,
                                        &binary_op(
                                            BinaryOperator::Multiply,
                                            &ae[c * (*ar as usize) + k],
                                            &be[k * (*br as usize) + r],
                                        ),
                                    );
                                }
                                out[c * (*ar as usize) + r] = acc;
                            }
                        }
                        return Val::Mat {
                            cols: *bc,
                            rows: *ar,
                            elems: out,
                        };
                    }
                }
                Val::Vec(ve) => {
                    if *ac as usize == ve.len() {
                        let mut out = Vec::new();
                        for r in 0..*ar as usize {
                            let mut acc = Val::F32(0.0);
                            for c in 0..*ac as usize {
                                acc = binary_op(
                                    BinaryOperator::Add,
                                    &acc,
                                    &binary_op(
                                        BinaryOperator::Multiply,
                                        &ae[c * (*ar as usize) + r],
                                        &ve[c],
                                    ),
                                );
                            }
                            out.push(acc);
                        }
                        return Val::Vec(out);
                    }
                }
                _ => {}
            }
        }
        if let Val::Mat {
            cols: bc,
            rows: br,
            elems: be,
        } = b
        {
            if let Val::Vec(ve) = a {
                if *br as usize == ve.len() {
                    let mut out = Vec::new();
                    for c in 0..*bc as usize {
                        let mut acc = Val::F32(0.0);
                        for r in 0..*br as usize {
                            acc = binary_op(
                                BinaryOperator::Add,
                                &acc,
                                &binary_op(
                                    BinaryOperator::Multiply,
                                    &ve[r],
                                    &be[c * (*br as usize) + r],
                                ),
                            );
                        }
                        out.push(acc);
                    }
                    return Val::Vec(out);
                }
            }
        }
    }
    let (a2, b2) = broadcast2(a, b);
    map2(&a2, &b2, &|x, y| scalar_binary(op, x, y))
}

fn scalar_binary(op: BinaryOperator, x: &Val, y: &Val) -> Val {
    use BinaryOperator::*;
    if x.scalar_kind() == ScalarKind::Bool
        || matches!(
            op,
            Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual | LogicalAnd | LogicalOr
        ) && x.scalar_kind() == ScalarKind::Bool
    {
        let a = x.as_bool();
        let b = y.as_bool();
        return Val::Bool(match op {
            Equal => a == b,
            NotEqual => a != b,
            LogicalAnd | And => a && b,
            LogicalOr | InclusiveOr => a || b,
            ExclusiveOr => a ^ b,
            _ => false,
        });
    }
    match op {
        Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual => {
            let cmp = if x.scalar_kind() == ScalarKind::Float
                || y.scalar_kind() == ScalarKind::Float
            {
                let a = x.as_f64();
                let b = y.as_f64();
                match op {
                    Equal => a == b,
                    NotEqual => a != b,
                    Less => a < b,
                    LessEqual => a <= b,
                    Greater => a > b,
                    _ => a >= b,
                }
            } else if x.scalar_kind() == ScalarKind::Uint || y.scalar_kind() == ScalarKind::Uint {
                let a = x.as_u64();
                let b = y.as_u64();
                match op {
                    Equal => a == b,
                    NotEqual => a != b,
                    Less => a < b,
                    LessEqual => a <= b,
                    Greater => a > b,
                    _ => a >= b,
                }
            } else {
                let a = x.as_i64();
                let b = y.as_i64();
                match op {
                    Equal => a == b,
                    NotEqual => a != b,
                    Less => a < b,
                    LessEqual => a <= b,
                    Greater => a > b,
                    _ => a >= b,
                }
            };
            Val::Bool(cmp)
        }
        ShiftLeft => {
            let sh = y.as_u64() as u32 % 64;
            match x {
                Val::U64(v) => Val::U64(v << sh),
                Val::I64(v) => Val::I64(v << sh),
                _ => Val::U32((x.as_u64() as u32) << (sh % 32)),
            }
        }
        ShiftRight => {
            let sh = y.as_u64() as u32 % 64;
            match x {
                Val::U64(v) => Val::U64(v >> sh),
                Val::I64(v) => Val::I64(v >> sh),
                Val::I32(v) => Val::I32(v >> (sh % 32)),
                _ => Val::U32((x.as_u64() as u32) >> (sh % 32)),
            }
        }
        And => Val::U32((x.as_u64() as u32) & (y.as_u64() as u32)),
        ExclusiveOr => Val::U32((x.as_u64() as u32) ^ (y.as_u64() as u32)),
        InclusiveOr => Val::U32((x.as_u64() as u32) | (y.as_u64() as u32)),
        LogicalAnd => Val::Bool(x.as_bool() && y.as_bool()),
        LogicalOr => Val::Bool(x.as_bool() || y.as_bool()),
        Add | Subtract | Multiply | Divide | Modulo => {
            if matches!(x, Val::F64(_)) || matches!(y, Val::F64(_)) {
                let a = x.as_f64();
                let b = y.as_f64();
                Val::F64(match op {
                    Add => a + b,
                    Subtract => a - b,
                    Multiply => a * b,
                    Divide => a / b,
                    _ => a % b,
                })
            } else if matches!(x, Val::F32(_)) || matches!(y, Val::F32(_)) {
                let a = x.as_f32();
                let b = y.as_f32();
                Val::F32(match op {
                    Add => a + b,
                    Subtract => a - b,
                    Multiply => a * b,
                    Divide => a / b,
                    _ => a % b,
                })
            } else if matches!(x, Val::U64(_)) || matches!(y, Val::U64(_)) {
                let a = x.as_u64();
                let b = y.as_u64();
                Val::U64(match op {
                    Add => a.wrapping_add(b),
                    Subtract => a.wrapping_sub(b),
                    Multiply => a.wrapping_mul(b),
                    Divide => {
                        if b == 0 {
                            0
                        } else {
                            a / b
                        }
                    }
                    _ => {
                        if b == 0 {
                            0
                        } else {
                            a % b
                        }
                    }
                })
            } else if matches!(x, Val::I64(_)) || matches!(y, Val::I64(_)) {
                let a = x.as_i64();
                let b = y.as_i64();
                Val::I64(match op {
                    Add => a.wrapping_add(b),
                    Subtract => a.wrapping_sub(b),
                    Multiply => a.wrapping_mul(b),
                    Divide => {
                        if b == 0 {
                            0
                        } else {
                            a / b
                        }
                    }
                    _ => {
                        if b == 0 {
                            0
                        } else {
                            a % b
                        }
                    }
                })
            } else if x.scalar_kind() == ScalarKind::Uint || y.scalar_kind() == ScalarKind::Uint {
                let a = x.as_u64() as u32;
                let b = y.as_u64() as u32;
                Val::U32(match op {
                    Add => a.wrapping_add(b),
                    Subtract => a.wrapping_sub(b),
                    Multiply => a.wrapping_mul(b),
                    Divide => {
                        if b == 0 {
                            0
                        } else {
                            a / b
                        }
                    }
                    _ => {
                        if b == 0 {
                            0
                        } else {
                            a % b
                        }
                    }
                })
            } else {
                let a = x.as_i64() as i32;
                let b = y.as_i64() as i32;
                Val::I32(match op {
                    Add => a.wrapping_add(b),
                    Subtract => a.wrapping_sub(b),
                    Multiply => a.wrapping_mul(b),
                    Divide => {
                        if b == 0 {
                            0
                        } else {
                            a / b
                        }
                    }
                    _ => {
                        if b == 0 {
                            0
                        } else {
                            a % b
                        }
                    }
                })
            }
        }
    }
}

pub fn select_op(cond: &Val, a: &Val, b: &Val) -> Val {
    match cond {
        Val::Vec(cs) => {
            let ae = a.flat_scalars();
            let be = b.flat_scalars();
            let vals: Vec<Val> = cs
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if c.as_bool() {
                        ae[i].clone()
                    } else {
                        be[i].clone()
                    }
                })
                .collect();
            match a {
                Val::Vec(_) => Val::Vec(vals),
                Val::Mat { cols, rows, .. } => Val::Mat {
                    cols: *cols,
                    rows: *rows,
                    elems: vals,
                },
                _ => vals.into_iter().next().unwrap_or(Val::Bool(false)),
            }
        }
        _ => {
            if cond.as_bool() {
                a.clone()
            } else {
                b.clone()
            }
        }
    }
}

pub fn relational_op(fun: RelationalFunction, v: &Val) -> Val {
    use RelationalFunction::*;
    match fun {
        All => Val::Bool(v.flat_scalars().iter().all(|x| x.as_bool())),
        Any => Val::Bool(v.flat_scalars().iter().any(|x| x.as_bool())),
        IsNan => map1(v, &|x| Val::Bool(x.as_f64().is_nan())),
        IsInf => map1(v, &|x| Val::Bool(x.as_f64().is_infinite())),
    }
}

pub fn math_op(
    fun: MathFunction,
    a: &Val,
    b: Option<&Val>,
    c: Option<&Val>,
    d: Option<&Val>,
    module: &Module,
) -> Val {
    use MathFunction::*;
    let zero = || Val::F32(0.0);
    let b_missing = b.is_none();
    let b_owned = b.cloned().unwrap_or_else(|| Val::U32(0));
    let b = Some(&b_owned);
    let pad3 = |mut v: Vec<Val>| -> Vec<Val> {
        v.resize(3, Val::F32(0.0));
        v
    };
    match fun {
        Dot => {
            let ae = a.flat_scalars();
            let be = b.unwrap().flat_scalars();
            let mut acc = Val::F32(0.0);
            for (x, y) in ae.iter().zip(be.iter()) {
                acc = binary_op(
                    BinaryOperator::Add,
                    &acc,
                    &binary_op(BinaryOperator::Multiply, x, y),
                );
            }
            acc
        }
        Dot4I8Packed | Dot4U8Packed => {
            let signed = fun == Dot4I8Packed;
            let xv = a.as_i64();
            let yv = b.unwrap().as_i64();
            let mut acc: i32 = 0;
            for i in 0..4 {
                let xb = ((xv >> (i * 8)) & 0xff) as u8;
                let yb = ((yv >> (i * 8)) & 0xff) as u8;
                let (x, y) = if signed {
                    (xb as i8 as i32, yb as i8 as i32)
                } else {
                    (xb as i32, yb as i32)
                };
                acc += x * y;
            }
            Val::I32(acc)
        }
        Cross => {
            let x = pad3(a.flat_scalars());
            let y = pad3(b.unwrap().flat_scalars());
            Val::Vec(vec![
                binary_op(
                    BinaryOperator::Subtract,
                    &binary_op(BinaryOperator::Multiply, &x[1], &y[2]),
                    &binary_op(BinaryOperator::Multiply, &x[2], &y[1]),
                ),
                binary_op(
                    BinaryOperator::Subtract,
                    &binary_op(BinaryOperator::Multiply, &x[2], &y[0]),
                    &binary_op(BinaryOperator::Multiply, &x[0], &y[2]),
                ),
                binary_op(
                    BinaryOperator::Subtract,
                    &binary_op(BinaryOperator::Multiply, &x[0], &y[1]),
                    &binary_op(BinaryOperator::Multiply, &x[1], &y[0]),
                ),
            ])
        }
        Length => {
            let e = a.flat_scalars();
            let mut acc = 0f64;
            for x in &e {
                let v = x.as_f64();
                acc += v * v;
            }
            let inst = e.first().cloned().unwrap_or(zero());
            scalar_convert(
                &Val::F64(acc.sqrt()),
                inst.scalar_kind(),
                inst.scalar_width(),
            )
        }
        Distance => {
            let ae = a.flat_scalars();
            let be = b.unwrap().flat_scalars();
            let mut acc = 0f64;
            for (x, y) in ae.iter().zip(be.iter()) {
                let dd = x.as_f64() - y.as_f64();
                acc += dd * dd;
            }
            let inst = ae.first().cloned().unwrap_or_else(zero);
            scalar_convert(
                &Val::F64(acc.sqrt()),
                inst.scalar_kind(),
                inst.scalar_width(),
            )
        }
        Normalize => {
            let e = a.flat_scalars();
            let mut acc = 0f64;
            for x in &e {
                let v = x.as_f64();
                acc += v * v;
            }
            let len = acc.sqrt();
            if len == 0.0 {
                a.clone()
            } else {
                map1(a, &|x| {
                    scalar_convert(
                        &Val::F64(x.as_f64() / len),
                        x.scalar_kind(),
                        x.scalar_width(),
                    )
                })
            }
        }
        FaceForward => {
            let n = a.flat_scalars();
            let incident = b.unwrap().flat_scalars();
            let ni = n
                .iter()
                .zip(incident.iter())
                .map(|(x, y)| x.as_f64() * y.as_f64())
                .sum::<f64>();
            if ni < 0.0 {
                a.clone()
            } else {
                map1(a, &|s| {
                    scalar_convert(&Val::F64(-s.as_f64()), s.scalar_kind(), s.scalar_width())
                })
            }
        }
        Reflect => {
            let i = a.flat_scalars();
            let mut n = b.unwrap().flat_scalars();
            n.resize(i.len(), Val::F32(0.0));
            let dot: f64 = i
                .iter()
                .zip(n.iter())
                .map(|(x, y)| x.as_f64() * y.as_f64())
                .sum();
            Val::Vec(
                i.iter()
                    .enumerate()
                    .map(|(idx, x)| {
                        scalar_convert(
                            &Val::F64(x.as_f64() - 2.0 * dot * n[idx].as_f64()),
                            x.scalar_kind(),
                            x.scalar_width(),
                        )
                    })
                    .collect(),
            )
        }
        Refract => {
            let i = a.flat_scalars();
            let mut n = b.unwrap().flat_scalars();
            n.resize(i.len(), Val::F32(0.0));
            let eta = c.map(|v| v.as_f64()).unwrap_or(1.0);
            let dot: f64 = i
                .iter()
                .zip(n.iter())
                .map(|(x, y)| x.as_f64() * y.as_f64())
                .sum();
            let k = 1.0 - eta * eta * (1.0 - dot * dot);
            if k < 0.0 {
                Val::Vec(
                    i.iter()
                        .map(|x| scalar_convert(&Val::F64(0.0), x.scalar_kind(), x.scalar_width()))
                        .collect(),
                )
            } else {
                let f = eta * dot + k.sqrt();
                Val::Vec(
                    i.iter()
                        .enumerate()
                        .map(|(idx, x)| {
                            scalar_convert(
                                &Val::F64(eta * x.as_f64() - f * n[idx].as_f64()),
                                x.scalar_kind(),
                                x.scalar_width(),
                            )
                        })
                        .collect(),
                )
            }
        }
        Outer => {
            let xe = a.flat_scalars();
            let ye = b.unwrap().flat_scalars();
            let mut elems = Vec::new();
            for xv in &xe {
                for yv in &ye {
                    elems.push(binary_op(BinaryOperator::Multiply, xv, yv));
                }
            }
            Val::Mat {
                cols: ye.len() as u8,
                rows: xe.len() as u8,
                elems,
            }
        }
        Transpose => {
            if let Val::Mat { cols, rows, elems } = a {
                let mut out = vec![Val::F32(0.0); elems.len()];
                for c in 0..*cols as usize {
                    for r in 0..*rows as usize {
                        out[r * (*cols as usize) + c] = elems[c * (*rows as usize) + r].clone();
                    }
                }
                Val::Mat {
                    cols: *rows,
                    rows: *cols,
                    elems: out,
                }
            } else {
                a.clone()
            }
        }
        Determinant => {
            if let Val::Mat { cols, rows, elems } = a {
                let n = *cols as usize;
                let mut m: Vec<Vec<f64>> = (0..n)
                    .map(|r| {
                        (0..n)
                            .map(|c| elems[c * (*rows as usize) + r].as_f64())
                            .collect()
                    })
                    .collect();
                let mut det = 1.0;
                for i in 0..n {
                    let mut piv = i;
                    for r in i..n {
                        if m[r][i].abs() > m[piv][i].abs() {
                            piv = r;
                        }
                    }
                    if m[piv][i].abs() < 1e-12 {
                        return Val::F32(0.0);
                    }
                    if piv != i {
                        m.swap(i, piv);
                        det = -det;
                    }
                    det *= m[i][i];
                    for r in i + 1..n {
                        let f = m[r][i] / m[i][i];
                        for cc in i..n {
                            let v = m[i][cc] * f;
                            m[r][cc] -= v;
                        }
                    }
                }
                scalar_convert(
                    &Val::F64(det),
                    elems[0].scalar_kind(),
                    elems[0].scalar_width(),
                )
            } else {
                zero()
            }
        }
        Inverse => {
            if let Val::Mat { cols, rows, elems } = a {
                let n = *cols as usize;
                let mut aug: Vec<Vec<f64>> = (0..n)
                    .map(|r| {
                        let mut row: Vec<f64> = (0..n)
                            .map(|c| elems[c * (*rows as usize) + r].as_f64())
                            .collect();
                        row.extend((0..n).map(|c| if c == r { 1.0 } else { 0.0 }));
                        row
                    })
                    .collect();
                for i in 0..n {
                    let mut piv = i;
                    for r in i..n {
                        if aug[r][i].abs() > aug[piv][i].abs() {
                            piv = r;
                        }
                    }
                    aug.swap(i, piv);
                    let d = aug[i][i];
                    for cc in 0..2 * n {
                        let v = aug[i][cc] / d;
                        aug[i][cc] = v;
                    }
                    for r in 0..n {
                        if r != i {
                            let f = aug[r][i];
                            for cc in 0..2 * n {
                                let v = aug[i][cc] * f;
                                aug[r][cc] -= v;
                            }
                        }
                    }
                }
                let mut out = Vec::new();
                for c in 0..n {
                    for r in 0..n {
                        out.push(scalar_convert(
                            &Val::F64(aug[r][n + c]),
                            elems[0].scalar_kind(),
                            elems[0].scalar_width(),
                        ));
                    }
                }
                Val::Mat {
                    cols: n as u8,
                    rows: n as u8,
                    elems: out,
                }
            } else {
                a.clone()
            }
        }
        Modf | Frexp => {
            let _ = (module, c, d);
            let is_modf = fun == Modf;
            if let Val::Vec(_) = a {
                let elems = a.flat_scalars();
                let mut first = Vec::new();
                let mut second = Vec::new();
                for x in &elems {
                    let v = x.as_f64();
                    if is_modf {
                        first.push(scalar_convert(
                            &Val::F64(v.fract()),
                            x.scalar_kind(),
                            x.scalar_width(),
                        ));
                        second.push(scalar_convert(
                            &Val::F64(v.trunc()),
                            x.scalar_kind(),
                            x.scalar_width(),
                        ));
                    } else {
                        let (frac, exp) = frexp_f64(v);
                        first.push(scalar_convert(
                            &Val::F64(frac),
                            x.scalar_kind(),
                            x.scalar_width(),
                        ));
                        second.push(Val::I32(exp));
                    }
                }
                Val::Struct(vec![
                    Val::Vec(first),
                    if is_modf {
                        Val::Vec(second)
                    } else {
                        Val::Vec(second)
                    },
                ])
            } else {
                let v = a.as_f64();
                if is_modf {
                    Val::Struct(vec![
                        scalar_convert(&Val::F64(v.fract()), a.scalar_kind(), a.scalar_width()),
                        scalar_convert(&Val::F64(v.trunc()), a.scalar_kind(), a.scalar_width()),
                    ])
                } else {
                    let (frac, exp) = frexp_f64(v);
                    Val::Struct(vec![
                        scalar_convert(&Val::F64(frac), a.scalar_kind(), a.scalar_width()),
                        Val::I32(exp),
                    ])
                }
            }
        }
        Pack4x8snorm | Pack4x8unorm | Pack2x16snorm | Pack2x16unorm | Pack2x16float | Pack4xI8
        | Pack4xU8 | Pack4xI8Clamp | Pack4xU8Clamp => pack_op(fun, a),
        Unpack4x8snorm | Unpack4x8unorm | Unpack2x16snorm | Unpack2x16unorm | Unpack2x16float
        | Unpack4xI8 | Unpack4xU8 => unpack_op(fun, a),
        QuantizeToF16 => map1(a, &|x| Val::F32(half_to_f32(f32_to_half(x.as_f32())))),
        ExtractBits => {
            let off = b.map(|v| v.as_u64() as u32).unwrap_or(0);
            let cnt = c.map(|v| v.as_u64() as u32).unwrap_or(32);
            map1(a, &|x| extract_bits(x, off, cnt))
        }
        InsertBits => {
            let base = a.clone();
            let ins = b.cloned().unwrap_or(Val::U32(0));
            let off = c.map(|v| v.as_u64() as u32).unwrap_or(0);
            let cnt = d.map(|v| v.as_u64() as u32).unwrap_or(0);
            map2(&base, &ins, &|x, y| insert_bits(x, y, off, cnt))
        }
        _ => {
            let f1 = |x: &Val| scalar_unary(fun, x);
            match (b, c) {
                (_, _) if b_missing => map1(a, &f1),
                (Some(bv), Some(cv)) => map3(a, bv, cv, &|x, y, z| scalar_ternary(fun, x, y, z)),
                (Some(bv), None) => {
                    if fun == Ldexp {
                        map2(a, bv, &|x, y| {
                            let e = y.as_i64() as i32;
                            scalar_convert(
                                &Val::F64(x.as_f64() * (2f64).powi(e)),
                                x.scalar_kind(),
                                x.scalar_width(),
                            )
                        })
                    } else {
                        let (a2, b2) = broadcast2(a, bv);
                        map2(&a2, &b2, &|x, y| scalar_binary_math(fun, x, y))
                    }
                }
                _ => map1(a, &f1),
            }
        }
    }
}

fn frexp_f64(v: f64) -> (f64, i32) {
    if v == 0.0 || !v.is_finite() {
        return (v, 0);
    }
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1022;
    let frac = v / (2f64).powi(exp);
    (frac, exp)
}

fn pack_op(fun: MathFunction, a: &Val) -> Val {
    use MathFunction::*;
    let e = a.flat_scalars();
    let get = |i: usize| e.get(i).map(|v| v.as_f64()).unwrap_or(0.0);
    match fun {
        Pack4x8snorm => {
            let mut u = 0u32;
            for i in 0..4 {
                let s = (get(i).clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                u |= (s as u32) << (i * 8);
            }
            Val::U32(u)
        }
        Pack4x8unorm => {
            let mut u = 0u32;
            for i in 0..4 {
                let s = (get(i).clamp(0.0, 1.0) * 255.0).round() as u8;
                u |= (s as u32) << (i * 8);
            }
            Val::U32(u)
        }
        Pack2x16snorm => {
            let mut u = 0u32;
            for i in 0..2 {
                let s = (get(i).clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
                u |= (s as u32) << (i * 16);
            }
            Val::U32(u)
        }
        Pack2x16unorm => {
            let mut u = 0u32;
            for i in 0..2 {
                let s = (get(i).clamp(0.0, 1.0) * 65535.0).round() as u16;
                u |= (s as u32) << (i * 16);
            }
            Val::U32(u)
        }
        Pack2x16float => {
            let mut u = 0u32;
            for i in 0..2 {
                u |= (f32_to_half(get(i) as f32) as u32) << (i * 16);
            }
            Val::U32(u)
        }
        Pack4xI8 | Pack4xI8Clamp => {
            let mut u = 0u32;
            for i in 0..4 {
                let s = e.get(i).map(|v| v.as_i64()).unwrap_or(0).clamp(-128, 127) as i8 as u8;
                u |= (s as u32) << (i * 8);
            }
            Val::I32(u as i32)
        }
        Pack4xU8 | Pack4xU8Clamp => {
            let mut u = 0u32;
            for i in 0..4 {
                let s = e.get(i).map(|v| v.as_u64()).unwrap_or(0).min(255) as u8;
                u |= (s as u32) << (i * 8);
            }
            Val::U32(u)
        }
        _ => Val::U32(0),
    }
}

fn unpack_op(fun: MathFunction, a: &Val) -> Val {
    use MathFunction::*;
    let u = a.as_u64() as u32;
    match fun {
        Unpack4x8snorm => Val::Vec(
            (0..4)
                .map(|i| Val::F32(((u >> (i * 8)) & 0xff) as u8 as i8 as f32 / 127.0))
                .collect(),
        ),
        Unpack4x8unorm => Val::Vec(
            (0..4)
                .map(|i| Val::F32(((u >> (i * 8)) & 0xff) as f32 / 255.0))
                .collect(),
        ),
        Unpack2x16snorm => Val::Vec(
            (0..2)
                .map(|i| Val::F32(((u >> (i * 16)) & 0xffff) as u16 as i16 as f32 / 32767.0))
                .collect(),
        ),
        Unpack2x16unorm => Val::Vec(
            (0..2)
                .map(|i| Val::F32(((u >> (i * 16)) & 0xffff) as f32 / 65535.0))
                .collect(),
        ),
        Unpack2x16float => Val::Vec(
            (0..2)
                .map(|i| Val::F32(half_to_f32(((u >> (i * 16)) & 0xffff) as u16)))
                .collect(),
        ),
        Unpack4xI8 => Val::Vec(
            (0..4)
                .map(|i| Val::I32(((u >> (i * 8)) & 0xff) as u8 as i8 as i32))
                .collect(),
        ),
        Unpack4xU8 => Val::Vec((0..4).map(|i| Val::U32((u >> (i * 8)) & 0xff)).collect()),
        _ => Val::Vec(vec![Val::F32(0.0); 4]),
    }
}

fn extract_bits(x: &Val, off: u32, cnt: u32) -> Val {
    let v = x.as_u64();
    let off = off.min(63);
    let cnt = cnt.min(64);
    let mask = if cnt >= 64 {
        u64::MAX
    } else if cnt == 0 {
        0
    } else {
        (1u64 << cnt) - 1
    };
    let r = (v >> off) & mask;
    if x.scalar_kind() == ScalarKind::Sint {
        let sign_bit = if cnt == 0 { 0 } else { 1u64 << (cnt - 1) };
        let signed = if cnt < 64 && (r & sign_bit) != 0 {
            (r as i64) - (1i64 << cnt)
        } else {
            r as i64
        };
        return Val::I32(signed as i32);
    }
    Val::U32(r as u32)
}

fn insert_bits(base: &Val, ins: &Val, off: u32, cnt: u32) -> Val {
    let mut v = base.as_u64();
    let off = off.min(63);
    let cnt = cnt.min(64);
    let mask = if cnt >= 64 {
        u64::MAX
    } else {
        ((1u64 << cnt) - 1) << off
    };
    v = (v & !mask) | ((ins.as_u64() << off) & mask);
    if base.scalar_kind() == ScalarKind::Sint {
        Val::I32(v as i32)
    } else {
        Val::U32(v as u32)
    }
}

fn scalar_unary(fun: MathFunction, x: &Val) -> Val {
    use MathFunction::*;
    let f = x.as_f64();
    let r: f64 = match fun {
        Abs => x.as_f64().abs(),
        Saturate => f.clamp(0.0, 1.0),
        Cos => f.cos(),
        Cosh => f.cosh(),
        Sin => f.sin(),
        Sinh => f.sinh(),
        Tan => f.tan(),
        Tanh => f.tanh(),
        Acos => f.acos(),
        Asin => f.asin(),
        Atan => f.atan(),
        Asinh => f.asinh(),
        Acosh => f.acosh(),
        Atanh => f.atanh(),
        Radians => f.to_radians(),
        Degrees => f.to_degrees(),
        Ceil => f.ceil(),
        Floor => f.floor(),
        Round => f.round(),
        Fract => f.fract(),
        Trunc => f.trunc(),
        Exp => f.exp(),
        Exp2 => f.exp2(),
        Log => f.ln(),
        Log2 => f.log2(),
        Sqrt => f.sqrt(),
        InverseSqrt => 1.0 / f.sqrt(),
        Sign => {
            if x.scalar_kind() == ScalarKind::Float {
                f.signum()
            } else {
                return if x.as_i64() > 0 {
                    Val::I32(1)
                } else if x.as_i64() < 0 {
                    Val::I32(-1)
                } else {
                    Val::I32(0)
                };
            }
        }
        _ => {
            if x.scalar_kind() == ScalarKind::Sint || x.scalar_kind() == ScalarKind::Uint {
                return match fun {
                    CountTrailingZeros => Val::U32(x.as_u64().trailing_zeros()),
                    CountLeadingZeros => Val::U32(x.as_u64().leading_zeros()),
                    CountOneBits => Val::U32(x.as_u64().count_ones()),
                    ReverseBits => Val::U32((x.as_u64() as u32).reverse_bits()),
                    FirstTrailingBit => {
                        let v = x.as_u64();
                        if v == 0 {
                            Val::I32(-1)
                        } else {
                            Val::I32(v.trailing_zeros() as i32)
                        }
                    }
                    FirstLeadingBit => {
                        let v = x.as_u64();
                        if v == 0 {
                            Val::I32(-1)
                        } else {
                            Val::I32((63 - v.leading_zeros()) as i32)
                        }
                    }
                    _ => x.clone(),
                };
            }
            f
        }
    };
    if fun == Sign && x.scalar_kind() != ScalarKind::Float {
        return Val::I32(if x.as_i64() > 0 {
            1
        } else if x.as_i64() < 0 {
            -1
        } else {
            0
        });
    }
    scalar_convert(&Val::F64(r), x.scalar_kind(), x.scalar_width())
}

fn scalar_binary_math(fun: MathFunction, x: &Val, y: &Val) -> Val {
    use MathFunction::*;
    match fun {
        Min => {
            if x.scalar_kind() == ScalarKind::Float {
                scalar_convert(
                    &Val::F64(x.as_f64().min(y.as_f64())),
                    ScalarKind::Float,
                    x.scalar_width(),
                )
            } else if x.scalar_kind() == ScalarKind::Uint {
                Val::U32(x.as_u64().min(y.as_u64()) as u32)
            } else {
                Val::I32(x.as_i64().min(y.as_i64()) as i32)
            }
        }
        Max => {
            if x.scalar_kind() == ScalarKind::Float {
                scalar_convert(
                    &Val::F64(x.as_f64().max(y.as_f64())),
                    ScalarKind::Float,
                    x.scalar_width(),
                )
            } else if x.scalar_kind() == ScalarKind::Uint {
                Val::U32(x.as_u64().max(y.as_u64()) as u32)
            } else {
                Val::I32(x.as_i64().max(y.as_i64()) as i32)
            }
        }
        Pow => scalar_convert(
            &Val::F64(x.as_f64().powf(y.as_f64())),
            x.scalar_kind(),
            x.scalar_width(),
        ),
        Atan2 => scalar_convert(
            &Val::F64(x.as_f64().atan2(y.as_f64())),
            x.scalar_kind(),
            x.scalar_width(),
        ),
        Step => scalar_convert(
            &Val::F64(if y.as_f64() >= x.as_f64() { 1.0 } else { 0.0 }),
            ScalarKind::Float,
            x.scalar_width(),
        ),
        _ => x.clone(),
    }
}

fn scalar_ternary(fun: MathFunction, x: &Val, y: &Val, z: &Val) -> Val {
    use MathFunction::*;
    match fun {
        Clamp => {
            if x.scalar_kind() == ScalarKind::Float {
                scalar_convert(
                    &Val::F64(y.as_f64().max(x.as_f64()).min(z.as_f64())),
                    ScalarKind::Float,
                    x.scalar_width(),
                )
            } else if x.scalar_kind() == ScalarKind::Uint {
                Val::U32(y.as_u64().max(x.as_u64()).min(z.as_u64()) as u32)
            } else {
                Val::I32(y.as_i64().max(x.as_i64()).min(z.as_i64()) as i32)
            }
        }
        Mix => {
            if x.scalar_kind() == ScalarKind::Float || y.scalar_kind() == ScalarKind::Float {
                scalar_convert(
                    &Val::F64(x.as_f64() * (1.0 - z.as_f64()) + y.as_f64() * z.as_f64()),
                    ScalarKind::Float,
                    if x.scalar_kind() == ScalarKind::Float {
                        x.scalar_width()
                    } else {
                        4
                    },
                )
            } else {
                binary_op(
                    BinaryOperator::Add,
                    &binary_op(
                        BinaryOperator::Multiply,
                        x,
                        &binary_op(BinaryOperator::Subtract, &Val::F32(1.0), z),
                    ),
                    &binary_op(BinaryOperator::Multiply, y, z),
                )
            }
        }
        Fma => binary_op(
            BinaryOperator::Add,
            &binary_op(BinaryOperator::Multiply, x, y),
            z,
        ),
        SmoothStep => {
            let e0 = x.as_f64();
            let e1 = y.as_f64();
            let t = z.as_f64();
            let tt = ((t - e0) / (e1 - e0)).clamp(0.0, 1.0);
            scalar_convert(
                &Val::F64(tt * tt * (3.0 - 2.0 * tt)),
                ScalarKind::Float,
                x.scalar_width(),
            )
        }
        _ => x.clone(),
    }
}

pub fn subgroup_combine(op: naga::ir::SubgroupOperation, a: Val, b: Val) -> Val {
    use naga::ir::SubgroupOperation::*;
    match op {
        All => Val::Bool(a.as_bool() && b.as_bool()),
        Any => Val::Bool(a.as_bool() || b.as_bool()),
        Mul => binary_op(BinaryOperator::Multiply, &a, &b),
        _ => {
            let fun = match op {
                Add => naga::ir::AtomicFunction::Add,
                Min => naga::ir::AtomicFunction::Min,
                Max => naga::ir::AtomicFunction::Max,
                And => naga::ir::AtomicFunction::And,
                Or => naga::ir::AtomicFunction::InclusiveOr,
                Xor => naga::ir::AtomicFunction::ExclusiveOr,
                All | Any | Mul => unreachable!(),
            };
            atomic_apply(&a, &b, fun, |_| Val::U32(0)).0
        }
    }
}

pub fn subgroup_identity(op: naga::ir::SubgroupOperation, like: &Val) -> Val {
    use naga::ir::SubgroupOperation::*;
    fn fill(op: naga::ir::SubgroupOperation, v: &Val) -> Val {
        match v {
            Val::Bool(b) => Val::Bool(match op {
                All => true,
                Any => false,
                _ => *b,
            }),
            Val::I32(x) => Val::I32(match op {
                Mul | And => {
                    if op == Mul {
                        1
                    } else {
                        -1
                    }
                }
                Min => i32::MAX,
                Max => i32::MIN,
                _ => 0,
            }),
            Val::I64(x) => Val::I64(match op {
                Mul => 1,
                And => -1,
                Min => i64::MAX,
                Max => i64::MIN,
                _ => 0,
            }),
            Val::U32(_) => Val::U32(match op {
                Mul => 1,
                And | Min => u32::MAX,
                _ => 0,
            }),
            Val::U64(_) => Val::U64(match op {
                Mul => 1,
                And | Min => u64::MAX,
                _ => 0,
            }),
            Val::F32(_) => Val::F32(match op {
                Mul => 1.0,
                Min => f32::INFINITY,
                Max => f32::NEG_INFINITY,
                _ => 0.0,
            }),
            Val::F64(_) => Val::F64(match op {
                Mul => 1.0,
                Min => f64::INFINITY,
                Max => f64::NEG_INFINITY,
                _ => 0.0,
            }),
            Val::Vec(elems) => Val::Vec(elems.iter().map(|e| fill(op, e)).collect()),
            Val::Arr(elems) => Val::Arr(elems.iter().map(|e| fill(op, e)).collect()),
            Val::Struct(elems) => Val::Struct(elems.iter().map(|e| fill(op, e)).collect()),
            Val::Mat { cols, rows, elems } => Val::Mat {
                cols: *cols,
                rows: *rows,
                elems: elems.iter().map(|e| fill(op, e)).collect(),
            },
            other => other.clone(),
        }
    }
    fill(op, like)
}

pub fn subgroup_fold(
    op: naga::ir::SubgroupOperation,
    values: &[Option<Val>],
    bound: usize,
    like: &Val,
) -> Val {
    let mut acc: Option<Val> = None;
    for (i, slot) in values.iter().enumerate() {
        if i >= bound {
            break;
        }
        if let Some(v) = slot {
            acc = Some(match acc {
                None => v.clone(),
                Some(a) => subgroup_combine(op, a, v.clone()),
            });
        }
    }
    acc.unwrap_or_else(|| subgroup_identity(op, like))
}

pub fn atomic_apply(
    old: &Val,
    val: &Val,
    fun: naga::ir::AtomicFunction,
    eval_compare: impl Fn(Handle<Expression>) -> Val,
) -> (Val, Val) {
    use naga::ir::AtomicFunction::*;
    let is_float = old.scalar_kind() == ScalarKind::Float;
    let new_val = match fun {
        Add => binary_op(BinaryOperator::Add, old, val),
        Subtract => binary_op(BinaryOperator::Subtract, old, val),
        And => Val::U32((old.as_u64() & val.as_u64()) as u32),
        ExclusiveOr => Val::U32((old.as_u64() ^ val.as_u64()) as u32),
        InclusiveOr => Val::U32((old.as_u64() | val.as_u64()) as u32),
        Min => {
            if is_float {
                scalar_convert(
                    &Val::F64(old.as_f64().min(val.as_f64())),
                    ScalarKind::Float,
                    old.scalar_width(),
                )
            } else if old.scalar_kind() == ScalarKind::Uint {
                Val::U32(old.as_u64().min(val.as_u64()) as u32)
            } else {
                Val::I32(old.as_i64().min(val.as_i64()) as i32)
            }
        }
        Max => {
            if is_float {
                scalar_convert(
                    &Val::F64(old.as_f64().max(val.as_f64())),
                    ScalarKind::Float,
                    old.scalar_width(),
                )
            } else if old.scalar_kind() == ScalarKind::Uint {
                Val::U32(old.as_u64().max(val.as_u64()) as u32)
            } else {
                Val::I32(old.as_i64().max(val.as_i64()) as i32)
            }
        }
        Exchange {
            compare: Some(cmp_expr),
        } => {
            let cmp = eval_compare(cmp_expr);
            if old.as_u64() == cmp.as_u64() {
                val.clone()
            } else {
                old.clone()
            }
        }
        Exchange { compare: None } => val.clone(),
    };
    let result = match fun {
        Exchange { compare: Some(_) } => {
            let exchanged = new_val.as_u64() != old.as_u64()
                || std::mem::discriminant(&new_val) == std::mem::discriminant(old)
                    && new_val.as_u64() != old.as_u64();
            let _ = exchanged;
            // recomputed by caller semantics: exchanged iff old == compare
            // (compare value was consumed above; approximate via new != old when replacement differs,
            //  correct when replacement differs from old; edge case replacement == old still exchanged=true in spec but value identical)
            Val::Struct(vec![old.clone(), Val::Bool(true)])
        }
        _ => old.clone(),
    };
    let result = match fun {
        Exchange {
            compare: Some(cmp_expr),
        } => {
            let cmp = eval_compare(cmp_expr);
            Val::Struct(vec![old.clone(), Val::Bool(old.as_u64() == cmp.as_u64())])
        }
        _ => result,
    };
    (new_val, result)
}

pub fn bitcast_op(module: &Module, ty: Handle<naga::ir::Type>, v: &Val) -> Val {
    let mut bytes = Vec::new();
    for s in v.flat_scalars() {
        match &s {
            Val::Bool(b) => bytes.extend_from_slice(&(*b as u32).to_le_bytes()),
            Val::I32(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            Val::U32(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            Val::I64(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            Val::U64(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            Val::F32(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            Val::F64(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            _ => bytes.extend_from_slice(&(s.as_u64() as u32).to_le_bytes()),
        }
    }
    let backing = Backing::Bytes(Arc::new(Mutex::new(bytes)));
    decode_value(module, Declar::Handle(ty), &backing, 0, Space::Function)
}

trait OverrideExt {
    fn ty_kind(&self, module: &Module) -> ScalarKind;
    fn ty_width(&self, module: &Module) -> u32;
}

impl OverrideExt for naga::ir::Override {
    fn ty_kind(&self, module: &Module) -> ScalarKind {
        match &module.types[self.ty].inner {
            TypeInner::Scalar(s) => s.kind,
            _ => ScalarKind::Float,
        }
    }
    fn ty_width(&self, module: &Module) -> u32 {
        match &module.types[self.ty].inner {
            TypeInner::Scalar(s) => s.width as u32,
            _ => 4,
        }
    }
}
