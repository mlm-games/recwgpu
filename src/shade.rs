use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use naga::ir::{Binding, BuiltIn, Interpolation};
use wgpu::custom::*;

use crate::interp::*;
use crate::raster::{DrawCtx, ScreenVert, TargetInfo, build_io, extract_io, make_shared, val_to_vec4};
use crate::texture as tex;
use crate::types::*;

fn find_interp(module: &naga::Module, ty: naga::Handle<naga::ir::Type>, binding: Option<&Binding>, location: u32) -> Option<Interpolation> {
    if let Some(Binding::Location { location: l, interpolation, .. }) = binding {
        if *l == location {
            return *interpolation;
        }
    }
    if let naga::ir::TypeInner::Struct { members, .. } = &module.types[ty].inner {
        for m in members {
            if let Some(found) = find_interp(module, m.ty, m.binding.as_ref(), location) {
                return Some(found);
            }
        }
    }
    None
}

fn fragment_interpolation(module: &naga::Module, entry: &naga::ir::EntryPoint, location: u32) -> Option<Interpolation> {
    for arg in &entry.function.arguments {
        if let Some(found) = find_interp(module, arg.ty, arg.binding.as_ref(), location) {
            return Some(found);
        }
    }
    None
}

fn compare_fn(cmp: wgpu::CompareFunction, a: f32, b: f32) -> bool {
    use wgpu::CompareFunction::*;
    match cmp {
        Always => true,
        Never => false,
        Less => a < b,
        LessEqual => a <= b,
        Greater => a > b,
        GreaterEqual => a >= b,
        Equal => a == b,
        NotEqual => a != b,
    }
}

fn bary_at(verts: &[ScreenVert; 3], px: f32, py: f32) -> ([f32; 3], f32) {
    let area = (verts[1].x - verts[0].x) * (verts[2].y - verts[1].y) - (verts[1].y - verts[0].y) * (verts[2].x - verts[1].x);
    if area.abs() < 1e-12 {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    let l0 = ((verts[1].x - px) * (verts[2].y - py) - (verts[1].y - py) * (verts[2].x - px)) / area;
    let l1 = ((verts[2].x - px) * (verts[0].y - py) - (verts[2].y - py) * (verts[0].x - px)) / area;
    ([l0, l1, 1.0 - l0 - l1], area)
}

fn interp_varyings(
    interp_map: &[(u32, Option<Interpolation>)],
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
) -> Vec<(u32, Val)> {
    let inv_ws = [verts[0].inv_w, verts[1].inv_w, verts[2].inv_w];
    let mut out: Vec<(u32, Val)> = Vec::with_capacity(verts[0].clip.varyings.len());
    for (loc, va) in verts[0].clip.varyings.iter() {
        let vb = verts[1].clip.varying_get(*loc).unwrap_or(va);
        let vc = verts[2].clip.varying_get(*loc).unwrap_or(va);
        let interpolation = crate::raster::interp_at(interp_map, *loc);
        let is_flat = matches!(interpolation, Some(Interpolation::Flat))
            || matches!(va, Val::I32(_) | Val::U32(_) | Val::I64(_) | Val::U64(_) | Val::Bool(_));
        out.push((
            *loc,
            if is_flat {
                va.clone()
            } else {
                let perspective = !matches!(interpolation, Some(Interpolation::Linear));
                crate::raster::interp3(va, vb, vc, bary, inv_ws, perspective)
            },
        ));
    }
    out
}

fn varying_get<'a>(varyings: &'a [(u32, Val)], location: u32) -> Option<&'a Val> {
    varyings.iter().find(|(l, _)| *l == location).map(|(_, v)| v)
}

fn varying_at<'a>(v: &'a ScreenVert, idx: Option<usize>, location: u32) -> Option<&'a Val> {
    let i = idx?;
    match v.clip.varyings.get(i) {
        Some((l, val)) if *l == location => Some(val),
        _ => None,
    }
}

fn centre_at(verts: &[ScreenVert; 3], bary: [f32; 3]) -> (f32, f32, f32, f32) {
    let den = bary[0] * verts[0].inv_w + bary[1] * verts[1].inv_w + bary[2] * verts[2].inv_w;
    let depth = if den != 0.0 {
        (bary[0] * verts[0].depth01 * verts[0].inv_w
            + bary[1] * verts[1].depth01 * verts[1].inv_w
            + bary[2] * verts[2].depth01 * verts[2].inv_w)
            / den
    } else {
        0.0
    };
    (bary[0] * verts[0].x + bary[1] * verts[1].x + bary[2] * verts[2].x,
     bary[0] * verts[0].y + bary[1] * verts[1].y + bary[2] * verts[2].y,
     depth,
     den)
}

#[derive(Clone)]
pub(crate) struct FragOutcome {
    pub(crate) killed: bool,
    pub(crate) failed: bool,
    pub(crate) colors: Vec<(u32, [f32; 4])>,
    pub(crate) second: Vec<(u32, [f32; 4])>,
    pub(crate) frag_depth: Option<f32>,
    pub(crate) captures: Vec<(CaptureKey, Val)>,
}

pub(crate) enum ExecMode {
    Legacy,
    CaptureOnly,
    Tile(std::rc::Rc<NeighbourValues>),
}

pub(crate) struct FragSetup {
    fmodule: Arc<naga::Module>,
    fentry_idx: usize,
    fentry: Arc<naga::ir::EntryPoint>,
    shared: Arc<ExecShared>,
}

pub(crate) fn frag_setup(ctx: &DrawCtx) -> Option<FragSetup> {
    let (shared, idx, entry) = match (&ctx.frag.shared, &ctx.frag.entry) {
        (Some(s), Some((i, e))) => (s.clone(), *i, e.clone()),
        _ => return None,
    };
    let fmodule = shared.module.clone();
    Some(FragSetup { fmodule, fentry_idx: idx, fentry: entry, shared })
}

fn val_slot(v: &Val) -> u64 {
    match v {
        Val::F32(f) => f.to_bits() as u64,
        Val::F64(f) => f.to_bits(),
        Val::I32(i) => *i as i64 as u64,
        Val::U32(u) => *u as u64,
        Val::I64(i) => *i as u64,
        Val::U64(u) => *u,
        Val::Bool(b) => *b as u64,
        _ => v.as_u64(),
    }
}

fn val_eq(a: &Val, b: &Val) -> bool {
    match (a, b) {
        (Val::F32(x), Val::F32(y)) => x == y,
        (Val::F64(x), Val::F64(y)) => x == y,
        (Val::I32(x), Val::I32(y)) => x == y,
        (Val::U32(x), Val::U32(y)) => x == y,
        (Val::I64(x), Val::I64(y)) => x == y,
        (Val::U64(x), Val::U64(y)) => x == y,
        (Val::Bool(x), Val::Bool(y)) => x == y,
        (Val::Vec(x), Val::Vec(y)) | (Val::Arr(x), Val::Arr(y)) | (Val::Struct(x), Val::Struct(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| val_eq(p, q))
        }
        (Val::Mat { elems: x, .. }, Val::Mat { elems: y, .. }) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| val_eq(p, q)),
        (Val::Ptr(_), Val::Ptr(_)) => false,
        _ => false,
    }
}

fn write_flat_slots(dst: &mut [u64], va: &Val) -> usize {
    match va {
        Val::Vec(elems) | Val::Arr(elems) | Val::Struct(elems) => {
            let mut pos = 0usize;
            for x in elems {
                pos += write_flat_slots(&mut dst[pos..], x);
            }
            pos
        }
        Val::Mat { elems, .. } => {
            let mut pos = 0usize;
            for x in elems {
                pos += write_flat_slots(&mut dst[pos..], x);
            }
            pos
        }
        _ => {
            if !dst.is_empty() {
                dst[0] = val_slot(va);
            }
            1
        }
    }
}

fn write_interp_slots(
    dst: &mut [u64],
    va: &Val,
    vb: &Val,
    vc: &Val,
    bary: [f32; 3],
    inv_ws: [f32; 3],
    perspective: bool,
    is_flat: bool,
) -> usize {
    if !is_flat && val_eq(va, vb) && val_eq(va, vc) {
        return write_flat_slots(dst, va);
    }
    let den = bary[0] * inv_ws[0] + bary[1] * inv_ws[1] + bary[2] * inv_ws[2];
    write_interp_slots_inner(dst, va, vb, vc, bary, inv_ws, perspective, is_flat, den)
}

fn write_interp_slots_inner(
    dst: &mut [u64],
    va: &Val,
    vb: &Val,
    vc: &Val,
    bary: [f32; 3],
    inv_ws: [f32; 3],
    perspective: bool,
    is_flat: bool,
    den: f32,
) -> usize {
    match va {
        Val::Vec(elems) | Val::Arr(elems) | Val::Struct(elems) => {
            let (eb, ec) = match (vb, vc) {
                (Val::Vec(b) | Val::Arr(b) | Val::Struct(b), Val::Vec(c) | Val::Arr(c) | Val::Struct(c)) => (b, c),
                _ => (elems, elems),
            };
            let mut pos = 0usize;
            for (i, x) in elems.iter().enumerate() {
                let y = eb.get(i).unwrap_or(x);
                let z = ec.get(i).unwrap_or(x);
                pos += write_interp_slots_inner(&mut dst[pos..], x, y, z, bary, inv_ws, perspective, is_flat, den);
            }
            pos
        }
        Val::Mat { elems, .. } => {
            let eb: &[Val] = match vb {
                Val::Mat { elems: b, .. } => b,
                _ => elems,
            };
            let ec: &[Val] = match vc {
                Val::Mat { elems: c, .. } => c,
                _ => elems,
            };
            let mut pos = 0usize;
            for (i, x) in elems.iter().enumerate() {
                let y = eb.get(i).unwrap_or(x);
                let z = ec.get(i).unwrap_or(x);
                pos += write_interp_slots_inner(&mut dst[pos..], x, y, z, bary, inv_ws, perspective, is_flat, den);
            }
            pos
        }
        _ => {
            let slot = if is_flat {
                val_slot(va)
            } else {
                match (va, vb, vc) {
                    (Val::F32(x), Val::F32(y), Val::F32(z)) => {
                        let v = if perspective {
                            let num = bary[0] * x * inv_ws[0] + bary[1] * y * inv_ws[1] + bary[2] * z * inv_ws[2];
                            if den != 0.0 { num / den } else { 0.0 }
                        } else {
                            bary[0] * x + bary[1] * y + bary[2] * z
                        };
                        v.to_bits() as u64
                    }
                    (Val::F64(x), Val::F64(y), Val::F64(z)) => {
                        let v = crate::raster::interp3(va, vb, vc, bary, inv_ws, perspective);
                        let _ = (x, y, z);
                        val_slot(&v)
                    }
                    _ => val_slot(&crate::raster::interp3(va, vb, vc, bary, inv_ws, perspective)),
                }
            };
            if !dst.is_empty() {
                dst[0] = slot;
            }
            1
        }
    }
}

struct JitArgCtx<'a> {
    verts: &'a [ScreenVert; 3],
    bary: [f32; 3],
    inv_ws: [f32; 3],
    degenerate: bool,
    interp_map: &'a [(u32, Option<Interpolation>)],
    pos_slots: &'a [u64; 4],
    bary_persp: &'a [u64; 3],
    bary_plain: &'a [u64; 3],
    front_slot: &'a [u64; 1],
    prim_slot: &'a [u64; 1],
    zero_slot: &'a [u64; 1],
    mask_slot: &'a [u64; 1],
    point_slot: &'a [u64; 2],
    local_id_slot: &'a [u64; 3],
    local_idx_slot: &'a [u64; 1],
}

impl<'a> JitArgCtx<'a> {
    fn resolve(&self, binding: &Binding) -> Option<&'a [u64]> {
        match binding {
            Binding::BuiltIn(BuiltIn::Position { .. }) => Some(self.pos_slots),
            Binding::BuiltIn(BuiltIn::FrontFacing) => Some(self.front_slot),
            Binding::BuiltIn(BuiltIn::PrimitiveIndex) => Some(self.prim_slot),
            Binding::BuiltIn(BuiltIn::SampleIndex) => Some(self.zero_slot),
            Binding::BuiltIn(BuiltIn::SampleMask) => Some(self.mask_slot),
            Binding::BuiltIn(BuiltIn::Barycentric { perspective }) => Some(if *perspective { self.bary_persp } else { self.bary_plain }),
            Binding::BuiltIn(BuiltIn::PointCoord) => Some(self.point_slot),
            Binding::BuiltIn(BuiltIn::LocalInvocationId) => Some(self.local_id_slot),
            Binding::BuiltIn(BuiltIn::LocalInvocationIndex) => Some(self.local_idx_slot),
            Binding::BuiltIn(BuiltIn::ViewIndex) => Some(self.zero_slot),
            Binding::Location { .. } => None,
            _ => None,
        }
    }
}

pub(crate) struct PacketTemplate {
    words: Vec<u64>,
    constant_end: Vec<usize>,
}

pub(crate) fn build_packet_template(ctx: &DrawCtx, setup: &FragSetup, verts: &[ScreenVert; 3], prim_index: u32, front_facing: bool) -> Option<PacketTemplate> {
    let jit = ctx.frag.jit.as_ref()?;
    if ctx.frag.packet_ops.is_empty() {
        return None;
    }
    let mut words = vec![0u64; jit.total_in_slots()];
    let mut constant_end: Vec<usize> = Vec::with_capacity(ctx.frag.packet_ops.len());
    let area = (verts[1].x - verts[0].x) * (verts[2].y - verts[0].y) - (verts[1].y - verts[0].y) * (verts[2].x - verts[0].x);
    build_jit_packet(ctx, setup, verts, [1.0, 0.0, 0.0], &verts[0], 0, 0, prim_index, front_facing, area.abs() < 1e-12, &mut words, None, Some(&mut constant_end), false);
    if constant_end.len() != ctx.frag.packet_ops.len() {
        return None;
    }
    Some(PacketTemplate { words, constant_end })
}

#[allow(clippy::too_many_arguments)]
fn build_jit_packet(
    ctx: &DrawCtx,
    setup: &FragSetup,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    centre: &ScreenVert,
    px: u32,
    py: u32,
    prim_index: u32,
    front_facing: bool,
    degenerate: bool,
    packet: &mut [u64],
    template: Option<&PacketTemplate>,
    record: Option<&mut Vec<usize>>,
    capture_only: bool,
) {
    let _jit = ctx.frag.jit.as_ref().expect("jit present");
    build_jit_packet_with(ctx, setup, verts, bary, centre, px, py, prim_index, front_facing, packet, degenerate, template, record, capture_only);
    if template.is_none() {
        if let Some(jit) = &ctx.frag.jit {
            jit.write_uniform_snapshot(packet, ctx.frag.uniform_snapshot.0, &ctx.frag.uniform_snapshot.1);
            jit.write_handles(packet, &ctx.frag.handle_ptrs);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_jit_packet_with(
    ctx: &DrawCtx,
    setup: &FragSetup,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    centre: &ScreenVert,
    px: u32,
    py: u32,
    prim_index: u32,
    front_facing: bool,
    packet: &mut [u64],
    degenerate: bool,
    template: Option<&PacketTemplate>,
    mut record: Option<&mut Vec<usize>>,
    capture_only: bool,
) {
    let jit = ctx.frag.jit.as_ref().expect("jit present");
    let used = ctx.frag.builtin_used;
    let pos_slots: [u64; 4] = if used & 1 != 0 {
        [(px as f32 + 0.5).to_bits() as u64, (py as f32 + 0.5).to_bits() as u64, centre.depth01.to_bits() as u64, centre.inv_w.to_bits() as u64]
    } else {
        [0; 4]
    };
    let bary_persp: [u64; 3] = if used & 32 != 0 {
        let bary_den = bary[0] * verts[0].inv_w + bary[1] * verts[1].inv_w + bary[2] * verts[2].inv_w;
        if bary_den != 0.0 {
            [
                (bary[0] * verts[0].inv_w / bary_den).to_bits() as u64,
                (bary[1] * verts[1].inv_w / bary_den).to_bits() as u64,
                (bary[2] * verts[2].inv_w / bary_den).to_bits() as u64,
            ]
        } else {
            [bary[0].to_bits() as u64, bary[1].to_bits() as u64, bary[2].to_bits() as u64]
        }
    } else {
        [0; 3]
    };
    let bary_plain: [u64; 3] = if used & 64 != 0 {
        [bary[0].to_bits() as u64, bary[1].to_bits() as u64, bary[2].to_bits() as u64]
    } else {
        [0; 3]
    };
    let front_slot: [u64; 1] = [if used & 2 != 0 { front_facing as u64 } else { 0 }];
    let prim_slot: [u64; 1] = [if used & 4 != 0 { prim_index as u64 } else { 0 }];
    let zero_slot: [u64; 1] = [0];
    let mask_slot: [u64; 1] = [if used & 16 != 0 { u32::MAX as u64 } else { 0 }];
    let point_slot: [u64; 2] = if used & 128 != 0 { [0.5f32.to_bits() as u64, 0.5f32.to_bits() as u64] } else { [0; 2] };
    let local_id_slot: [u64; 3] = if used & 256 != 0 { [(px % 2) as u64, (py % 2) as u64, 0] } else { [0; 3] };
    let local_idx_slot: [u64; 1] = [if used & 512 != 0 { ((py % 2) * 2 + (px % 2)) as u64 } else { 0 }];
    let actx = JitArgCtx {
        verts,
        bary,
        inv_ws: [verts[0].inv_w, verts[1].inv_w, verts[2].inv_w],
        degenerate,
        interp_map: &ctx.frag.interp,
        pos_slots: &pos_slots,
        bary_persp: &bary_persp,
        bary_plain: &bary_plain,
        front_slot: &front_slot,
        prim_slot: &prim_slot,
        zero_slot: &zero_slot,
        mask_slot: &mask_slot,
        point_slot: &point_slot,
        local_id_slot: &local_id_slot,
        local_idx_slot: &local_idx_slot,
    };
    fn write_ty(
        module: &naga::Module,
        ty: naga::Handle<naga::ir::Type>,
        jt: &crate::jit::JType,
        binding: Option<&Binding>,
        packet: &mut [u64],
        pos: &mut usize,
        actx: &JitArgCtx,
    ) {
        if let Some(b) = binding {
            if let Binding::Location { location, .. } = b {
                let idx = actx.verts[0].clip.varyings.iter().position(|(l, _)| l == location);
                if let Some(va) = idx.map(|i| &actx.verts[0].clip.varyings[i].1) {
                    let vb = varying_at(&actx.verts[1], idx, *location).unwrap_or_else(|| actx.verts[1].clip.varying_get(*location).unwrap_or(va));
                    let vc = varying_at(&actx.verts[2], idx, *location).unwrap_or_else(|| actx.verts[2].clip.varying_get(*location).unwrap_or(va));
                    let interpolation = crate::raster::interp_at(actx.interp_map, *location);
                    let is_flat = actx.degenerate
                        || matches!(interpolation, Some(Interpolation::Flat))
                        || matches!(va, Val::I32(_) | Val::U32(_) | Val::I64(_) | Val::U64(_) | Val::Bool(_));
                    let perspective = !matches!(interpolation, Some(Interpolation::Linear));
                    let written = write_interp_slots(&mut packet[*pos..], va, vb, vc, actx.bary, actx.inv_ws, perspective, is_flat);
                    *pos += written;
                    return;
                }
            }
            if let Some(slots) = actx.resolve(b) {
                let end = (*pos + slots.len()).min(packet.len());
                packet[*pos..end].copy_from_slice(&slots[..end - *pos]);
                *pos = end;
                return;
            }
            *pos += jt.lane_count();
            return;
        }
        if let naga::ir::TypeInner::Struct { members, .. } = &module.types[ty].inner {
            if let crate::jit::JType::Struct(jmembers) = jt {
                if jmembers.len() == members.len() {
                    for (m, jm) in members.iter().zip(jmembers.iter()) {
                        write_ty(module, m.ty, jm, m.binding.as_ref(), packet, pos, actx);
                    }
                    return;
                }
            }
        }
        *pos += jt.lane_count();
    }
    let mut pos = 0usize;
    if ctx.frag.packet_ops.is_empty() {
        for (arg, ajt) in setup.fentry.function.arguments.iter().zip(jit.arg_tys().iter()) {
            write_ty(&setup.fmodule, arg.ty, ajt, arg.binding.as_ref(), packet, &mut pos, &actx);
        }
        return;
    }
    for (oi, op) in ctx.frag.packet_ops.iter().enumerate() {
        if let Some(t) = template {
            if t.constant_end[oi] != usize::MAX {
                pos = t.constant_end[oi];
                continue;
            }
        }
        let mut record_end = usize::MAX;
        match *op {
            crate::raster::PacketOp::Varying { location, perspective, flat_interp, lanes } => {
                if capture_only && !ctx.frag.capture_locations.is_empty() && !ctx.frag.capture_locations.contains(&location) {
                    packet[pos..pos + lanes].fill(0);
                    pos += lanes;
                } else {
                let idx = verts[0].clip.varyings.iter().position(|(l, _)| *l == location);
                if let Some(va) = idx.map(|i| &verts[0].clip.varyings[i].1) {
                    let vb = varying_at(&verts[1], idx, location).unwrap_or_else(|| verts[1].clip.varying_get(location).unwrap_or(va));
                    let vc = varying_at(&verts[2], idx, location).unwrap_or_else(|| verts[2].clip.varying_get(location).unwrap_or(va));
                    let is_flat = degenerate
                        || flat_interp
                        || matches!(va, Val::I32(_) | Val::U32(_) | Val::I64(_) | Val::U64(_) | Val::Bool(_));
                    let written = write_interp_slots(&mut packet[pos..], va, vb, vc, bary, actx.inv_ws, perspective, is_flat);
                    pos += written;
                    if is_flat || (val_eq(va, vb) && val_eq(va, vc)) {
                        record_end = pos;
                    }
                } else {
                    pos += lanes;
                    record_end = pos;
                }
                }
            }
            crate::raster::PacketOp::Builtin(kind) => {
                let slots: &[u64] = match kind {
                    crate::raster::BuiltinSlot::Pos => &pos_slots,
                    crate::raster::BuiltinSlot::Front => &front_slot,
                    crate::raster::BuiltinSlot::Prim => &prim_slot,
                    crate::raster::BuiltinSlot::Zero => &zero_slot,
                    crate::raster::BuiltinSlot::Mask => &mask_slot,
                    crate::raster::BuiltinSlot::BaryPersp => &bary_persp,
                    crate::raster::BuiltinSlot::BaryPlain => &bary_plain,
                    crate::raster::BuiltinSlot::Point => &point_slot,
                    crate::raster::BuiltinSlot::LocalId => &local_id_slot,
                    crate::raster::BuiltinSlot::LocalIdx => &local_idx_slot,
                };
                let end = (pos + slots.len()).min(packet.len());
                packet[pos..end].copy_from_slice(&slots[..end - pos]);
                pos = end;
                if matches!(kind, crate::raster::BuiltinSlot::Front | crate::raster::BuiltinSlot::Prim | crate::raster::BuiltinSlot::Zero | crate::raster::BuiltinSlot::Mask | crate::raster::BuiltinSlot::Point) {
                    record_end = pos;
                }
            }
            crate::raster::PacketOp::Skip(n) => {
                pos += n;
                record_end = pos;
            }
        }
        if let Some(rec) = record.as_mut() {
            rec.push(record_end);
        }
    }
}

thread_local! {
    static RUNNER_POOL: std::cell::RefCell<Option<Runner>> = const { std::cell::RefCell::new(None) };
}

#[allow(clippy::too_many_arguments)]
fn execute_fragment(
    ctx: &DrawCtx,
    setup: &FragSetup,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    centre: &ScreenVert,
    px: u32,
    py: u32,
    prim_index: u32,
    front_facing: bool,
    mode: &ExecMode,
    template: Option<&PacketTemplate>,
) -> FragOutcome {
    let fmodule = &setup.fmodule;
    let fentry = &setup.fentry;
    let fentry_idx = setup.fentry_idx;
    let area_for_interp = {
        let a = (verts[1].x - verts[0].x) * (verts[2].y - verts[0].y) - (verts[1].y - verts[0].y) * (verts[2].x - verts[0].x);
        a.abs()
    };
    let jit_compatible = ctx.frag.jit.is_some()
        && (matches!(mode, ExecMode::CaptureOnly | ExecMode::Tile(_)) || !ctx.frag.has_deriv);
    let varyings: Vec<(u32, Val)> = if jit_compatible {
        Vec::new()
    } else if area_for_interp < 1e-12 {
        verts[0].clip.varyings.iter().map(|(k, v)| (*k, v.clone())).collect()
    } else {
        interp_varyings(&ctx.frag.interp, verts, bary)
    };
    let build_args = |pxc: u32, pyc: u32, interp: &[(u32, Val)], depth_at: f32, invw_at: f32, bary_at_p: [f32; 3]| -> Vec<Val> {
        let resolver = |binding: &Binding| -> Option<Val> {
            match binding {
                Binding::BuiltIn(BuiltIn::Position { .. }) => Some(Val::Vec(vec![
                    Val::F32(pxc as f32 + 0.5),
                    Val::F32(pyc as f32 + 0.5),
                    Val::F32(depth_at),
                    Val::F32(invw_at),
                ])),
                Binding::BuiltIn(BuiltIn::FrontFacing) => Some(Val::Bool(front_facing)),
                Binding::BuiltIn(BuiltIn::PrimitiveIndex) => Some(Val::U32(prim_index)),
                Binding::BuiltIn(BuiltIn::SampleIndex) => Some(Val::U32(0)),
                Binding::BuiltIn(BuiltIn::SampleMask) => Some(Val::U32(u32::MAX)),
                Binding::BuiltIn(BuiltIn::Barycentric { perspective }) => {
                    let den = bary_at_p[0] * verts[0].inv_w + bary_at_p[1] * verts[1].inv_w + bary_at_p[2] * verts[2].inv_w;
                    let vals = if *perspective && den != 0.0 {
                        [
                            bary_at_p[0] * verts[0].inv_w / den,
                            bary_at_p[1] * verts[1].inv_w / den,
                            bary_at_p[2] * verts[2].inv_w / den,
                        ]
                    } else {
                        bary_at_p
                    };
                    Some(Val::Vec(vals.iter().map(|v| Val::F32(*v)).collect()))
                }
                Binding::BuiltIn(BuiltIn::PointCoord) => Some(Val::Vec(vec![Val::F32(0.5), Val::F32(0.5)])),
                Binding::BuiltIn(BuiltIn::LocalInvocationId) => Some(Val::Vec(vec![Val::U32(pxc % 2), Val::U32(pyc % 2), Val::U32(0)])),
                Binding::BuiltIn(BuiltIn::LocalInvocationIndex) => Some(Val::U32((pyc % 2) * 2 + (pxc % 2))),
                Binding::BuiltIn(BuiltIn::ViewIndex) => Some(Val::U32(0)),
                Binding::Location { location, .. } => varying_get(interp, *location).cloned(),
                _ => None,
            }
        };
        fentry
            .function
            .arguments
            .iter()
            .map(|a| build_io(fmodule, a.ty, a.binding.as_ref(), &resolver))
            .collect()
    };
    if jit_compatible {
        let jit = ctx.frag.jit.as_ref().unwrap();
        thread_local! {
            static JIT_SCRATCH: std::cell::RefCell<(Vec<u64>, Vec<u64>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        let (killed, jo) = JIT_SCRATCH.with(|scratch| {
            let mut g = scratch.borrow_mut();
            let (inp, outp) = &mut *g;
            inp.clear();
            match template {
                Some(t) => inp.extend_from_slice(&t.words),
                None => inp.resize(jit.total_in_slots(), 0),
            }
            build_jit_packet(ctx, setup, verts, bary, centre, px, py, prim_index, front_facing, area_for_interp < 1e-12, inp, template, None, matches!(mode, ExecMode::CaptureOnly));
            match mode {
                ExecMode::Tile(values) => {
                    let empty: Vec<(CaptureKey, Val)> = Vec::new();
                    let xm = values.x.as_ref().map(|m| &**m).unwrap_or(&empty);
                    let ym = values.y.as_ref().map(|m| &**m).unwrap_or(&empty);
                    jit.fills_deriv_packets(inp, Some((xm, ym)));
                }
                _ => jit.fills_deriv_packets(inp, None),
            }
            outp.clear();
            outp.resize(jit.out_slots(), 0);
            let killed = if matches!(mode, ExecMode::CaptureOnly) {
                jit.run_jit_capture(inp, outp)
            } else {
                jit.run_jit(inp, outp)
            };
            let jo = jit.outcome_from_packet(outp);
            (killed, jo)
        });
        return FragOutcome {
            killed,
            failed: false,
            colors: jo.colors,
            second: jo.second,
            frag_depth: jo.frag_depth,
            captures: jo.captures,
        };
    }
    if matches!(mode, ExecMode::Legacy) && ctx.frag.jit.is_some() && ctx.frag.has_deriv && area_for_interp >= 1e-12 && ctx.frag.tile_ok {
        let mut outside: Vec<((i64, i64), std::rc::Rc<Vec<(CaptureKey, Val)>>)> = Vec::new();
        let x_map = capture_only_map(ctx, setup, verts, px as i64 + 1, py as i64, prim_index, front_facing, template, &mut outside);
        let y_map = capture_only_map(ctx, setup, verts, px as i64, py as i64 + 1, prim_index, front_facing, template, &mut outside);
        let values = std::rc::Rc::new(NeighbourValues { x: Some(x_map), y: Some(y_map) });
        return execute_fragment(ctx, setup, verts, bary, centre, px, py, prim_index, front_facing, &ExecMode::Tile(values), template);
    }
    let jit_attempt: Option<(Option<Val>, bool, Vec<(CaptureKey, Val)>)> = None;
    let legacy_neighbour = if jit_attempt.is_none() && matches!(mode, ExecMode::Legacy) && ctx.frag.has_deriv && area_for_interp >= 1e-12 {
        let (bary_x, _) = bary_at(verts, px as f32 + 1.5, py as f32 + 0.5);
        let (bary_y, _) = bary_at(verts, px as f32 + 0.5, py as f32 + 1.5);
        let interp_x = interp_varyings(&ctx.frag.interp, verts, bary_x);
        let interp_y = interp_varyings(&ctx.frag.interp, verts, bary_y);
        let (_, _, depth_x, invw_x) = centre_at(verts, bary_x);
        let (_, _, depth_y, invw_y) = centre_at(verts, bary_y);
        let args_x = build_args(px + 1, py, &interp_x, depth_x, invw_x, bary_x);
        let args_y = build_args(px, py + 1, &interp_y, depth_y, invw_y, bary_y);
        Some(Arc::new(Neighbour::new(setup.shared.clone(), fentry_idx, 0, args_x, args_y)))
    } else {
        None
    };
    let args = if jit_attempt.is_some() { Vec::new() } else { build_args(px, py, &varyings, centre.depth01, centre.inv_w, bary) };
    let (result, killed, captures) = match jit_attempt {
        Some(r) => r,
        None => RUNNER_POOL.with(|pool| {
        let mut slot = pool.borrow_mut();
        let runner = slot.get_or_insert_with(|| Runner::new(setup.shared.clone()));
        if !Arc::ptr_eq(&runner.shared, &setup.shared) {
            *runner = Runner::new(setup.shared.clone());
        } else {
            runner.reset();
        }
        runner.capture = None;
        runner.neighbour = None;
        runner.neighbour_values = None;
        runner.in_neighbour = false;
        runner.capture_keys = None;
        match mode {
            ExecMode::Legacy => {
                runner.neighbour = legacy_neighbour;
            }
            ExecMode::CaptureOnly => {
                runner.in_neighbour = true;
                runner.capture_keys = ctx.frag.capture_keys.clone();
            }
            ExecMode::Tile(values) => {
                runner.neighbour_values = Some(values.clone());
                runner.capture_keys = ctx.frag.capture_keys.clone();
            }
        }
        let (result, killed) = runner.run_entry_idx(fentry, fentry_idx, args);
        let captures = runner.captured.borrow().clone();
        runner.neighbour = None;
        runner.neighbour_values = None;
        runner.capture_keys = None;
        runner.in_neighbour = false;
        runner.reset();
        (result, killed, captures)
    })
    };
    if killed {
        return FragOutcome { killed: true, failed: false, colors: Vec::new(), second: Vec::new(), frag_depth: None, captures };
    }
    let Some(result_val) = result else {
        return FragOutcome { killed: false, failed: true, colors: Vec::new(), second: Vec::new(), frag_depth: None, captures };
    };
    let outputs = match &fentry.function.result {
        Some(r) => extract_io(fmodule, r.ty, r.binding.as_ref(), result_val),
        None => Vec::new(),
    };
    let mut colors: Vec<(u32, [f32; 4])> = Vec::new();
    let mut second: Vec<(u32, [f32; 4])> = Vec::new();
    let mut frag_depth: Option<f32> = None;
    for (binding, val) in outputs {
        match &binding {
            Binding::Location { location, blend_src, .. } => {
                let c = val_to_vec4(&val);
                if *blend_src == Some(1) {
                    second.push((*location, c));
                } else {
                    colors.push((*location, c));
                }
            }
            Binding::BuiltIn(BuiltIn::FragDepth) => {
                frag_depth = Some(val.as_f32());
            }
            _ => {}
        }
    }
    FragOutcome { killed: false, failed: false, colors, second, frag_depth, captures }
}

#[allow(clippy::too_many_arguments)]
fn write_fragment(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    outcome: &FragOutcome,
    px: u32,
    py: u32,
    depth_fallback: f32,
    front_facing: bool,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occlusion_counter: &Arc<AtomicU64>,
    bias: f32,
) {
    if outcome.killed || outcome.failed {
        return;
    }
    let pipeline = &ctx.pipeline;
    let Some(frag) = &pipeline.fragment else { return };
    let depth_state = pipeline.depth_stencil.as_ref();
    let depth_value = outcome.frag_depth.unwrap_or(depth_fallback);
    let passed = if let Some(dt) = depth_target {
        depth_stencil_test(pipeline, depth_state, dt, px, py, depth_value, front_facing, ctx.stencil_reference, verts, bias)
    } else {
        true
    };
    if !passed {
        return;
    }
    occlusion_counter.fetch_add(1, Ordering::Relaxed);
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let Some(state_opt) = frag.targets.get(i) else { continue };
        let Some(target_state) = state_opt else { continue };
        let Some(color) = outcome.colors.iter().find(|(l, _)| *l == i as u32).map(|(_, c)| c) else { continue };
        blend_write(
            target,
            target_state,
            *color,
            outcome.second.iter().find(|(l, _)| *l == i as u32).map(|(_, c)| *c),
            ctx.blend_constant,
            px,
            py,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_and_write(
    _state: &Arc<DeviceState>,
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    centre: &ScreenVert,
    px: u32,
    py: u32,
    prim_index: u32,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occlusion_counter: &Arc<AtomicU64>,
    front_facing: bool,
    template: Option<&PacketTemplate>,
    bias: f32,
) {
    let scissor = ctx.scissor;
    if px < scissor.0 || py < scissor.1 || px >= scissor.0 + scissor.2 || py >= scissor.1 + scissor.3 {
        return;
    }
    let pipeline = &ctx.pipeline;
    let depth_state = pipeline.depth_stencil.as_ref();
    if pipeline.fragment.is_none() {
        let passed = if let Some(dt) = depth_target {
            depth_stencil_test(pipeline, depth_state, dt, px, py, centre.depth01, front_facing, ctx.stencil_reference, verts, bias)
        } else {
            true
        };
        if passed {
            occlusion_counter.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    if ctx.frag.failed {
        return;
    }
    let Some(setup) = frag_setup(ctx) else { return };
    let outcome = execute_fragment(ctx, &setup, verts, bary, centre, px, py, prim_index, front_facing, &ExecMode::Legacy, template);
    write_fragment(ctx, verts, &outcome, px, py, centre.depth01, front_facing, targets, depth_target, occlusion_counter, bias);
}

pub(crate) struct TilePixel {
    pub px: u32,
    pub py: u32,
    pub bary: [f32; 3],
    pub centre: ScreenVert,
}

#[allow(clippy::too_many_arguments)]
fn capture_only_map(
    ctx: &DrawCtx,
    setup: &FragSetup,
    verts: &[ScreenVert; 3],
    px: i64,
    py: i64,
    prim_index: u32,
    front_facing: bool,
    template: Option<&PacketTemplate>,
    outside: &mut Vec<((i64, i64), std::rc::Rc<Vec<(CaptureKey, Val)>>)>,
) -> std::rc::Rc<Vec<(CaptureKey, Val)>> {
    if let Some((_, found)) = outside.iter().find(|(k, _)| *k == (px, py)) {
        return found.clone();
    }
    let (bary, _) = bary_at(verts, px as f32 + 0.5, py as f32 + 0.5);
    let (_, _, depth, den) = centre_at(verts, bary);
    let centre = ScreenVert {
        x: px as f32 + 0.5,
        y: py as f32 + 0.5,
        depth01: depth,
        inv_w: den,
        ndc: [0.0, 0.0],
        clip: crate::raster::ClipVert { pos: verts[0].clip.pos, varyings: crate::raster::empty_varyings() },
    };
    let outcome = execute_fragment(ctx, setup, verts, bary, &centre, px.max(0) as u32, py.max(0) as u32, prim_index, front_facing, &ExecMode::CaptureOnly, template);
    let map = std::rc::Rc::new(outcome.captures);
    outside.push(((px, py), map.clone()));
    map
}

#[allow(clippy::too_many_arguments)]
fn execute_tile_batch(
    ctx: &DrawCtx,
    setup: &FragSetup,
    verts: &[ScreenVert; 3],
    pixels: &[Option<TilePixel>; 4],
    prim_index: u32,
    front_facing: bool,
    template: Option<&PacketTemplate>,
) -> Option<[Option<FragOutcome>; 4]> {
    let batch_jit = ctx.frag.batch_jit.as_ref()?;
    let scalar_jit = ctx.frag.jit.as_ref()?;
    let in_slots = scalar_jit.total_in_slots();
    if batch_jit.batch_in_slots() != in_slots * 4 {
        return None;
    }
    let has_deriv = batch_jit.deriv_site_count() > 0;
    let area = (verts[1].x - verts[0].x) * (verts[2].y - verts[0].y) - (verts[1].y - verts[0].y) * (verts[2].x - verts[0].x);
    let degenerate = area.abs() < 1e-12;
    thread_local! {
        static TILE_BATCH_SCRATCH: std::cell::RefCell<(Vec<u64>, Vec<u64>, Vec<u64>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    let lane_slots = scalar_jit.lane_slots();
    let (uniform_first, uniform_words) = scalar_jit.uniform_slot_range();
    let transpose = |scalar_packets: &[u64], batch_in: &mut [u64]| {
        for slot in 0..in_slots {
            if slot < lane_slots {
                for px in 0..4usize {
                    let w = scalar_packets[px * in_slots + slot] & 0xffff_ffff;
                    batch_in[slot * 4 + px / 2] |= w << ((px % 2) * 32);
                }
            } else if slot >= uniform_first && slot < uniform_first + uniform_words {
                for px in 0..4usize {
                    batch_in[uniform_first * 4 + px * uniform_words + (slot - uniform_first)] = scalar_packets[px * in_slots + slot];
                }
            } else {
                for px in 0..4usize {
                    batch_in[slot * 4 + px] = scalar_packets[px * in_slots + slot];
                }
            }
        }
    };
    let build_packets = |scalar_packets: &mut [u64]| {
        for (i, pix) in pixels.iter().flatten().enumerate() {
            let packet = &mut scalar_packets[i * in_slots..(i + 1) * in_slots];
            if let Some(t) = template {
                let n = t.words.len().min(packet.len());
                packet[..n].copy_from_slice(&t.words[..n]);
            }
            build_jit_packet(ctx, setup, verts, pix.bary, &pix.centre, pix.px, pix.py, prim_index, front_facing, degenerate, packet, None, None, false);
        }
    };
    let pass1_decoded: [crate::jit::JitOutcome; 4] = if has_deriv {
        TILE_BATCH_SCRATCH.with(|scratch| {
            let mut g = scratch.borrow_mut();
            let (scalar_packets, batch_in, batch_out) = &mut *g;
            scalar_packets.clear();
            scalar_packets.resize(in_slots * 4, 0);
            build_packets(scalar_packets);
            for i in 0..4 {
                scalar_jit.fills_deriv_packets(&mut scalar_packets[i * in_slots..(i + 1) * in_slots], None);
            }
            batch_in.clear();
            batch_in.resize(batch_jit.batch_in_slots(), 0);
            transpose(scalar_packets, batch_in);
            batch_out.clear();
            batch_out.resize(batch_jit.batch_out_slots(), 0);
            if batch_jit.run_batch4_capture(batch_in, batch_out) {
                return None;
            }
            Some(batch_jit.outcome_from_packet_batch(batch_out))
        })?
    } else {
        std::array::from_fn(|_| crate::jit::JitOutcome { killed: false, colors: Vec::new(), second: Vec::new(), frag_depth: None, captures: Vec::new() })
    };
    let mut outside_coords: [(i64, i64); 4] = [(0, 0); 4];
    let mut outside_count = 0usize;
    let mut outside_decoded: Option<[crate::jit::JitOutcome; 4]> = None;
    if has_deriv && batch_jit.has_batch_capture() {
        for pix in pixels.iter().flatten() {
            for (nx, ny) in [(pix.px as i64 + 1, pix.py as i64), (pix.px as i64, pix.py as i64 + 1)] {
                let inside = pixels.iter().flatten().any(|pp| pp.px as i64 == nx && pp.py as i64 == ny);
                if !inside && !outside_coords[..outside_count].contains(&(nx, ny)) && outside_count < 4 {
                    outside_coords[outside_count] = (nx, ny);
                    outside_count += 1;
                }
            }
        }
    }
    if has_deriv && batch_jit.has_batch_capture() && outside_count > 0 {
        thread_local! {
            static OUTSIDE_PACKETS: std::cell::RefCell<Vec<u64>> = std::cell::RefCell::new(Vec::new());
        }
        OUTSIDE_PACKETS.with(|packets| {
            let mut packets = packets.borrow_mut();
            packets.clear();
            packets.resize(in_slots * 4, 0);
            for lane in 0..4usize {
                let (nx, ny) = outside_coords[lane.min(outside_count - 1)];
                let packet = &mut packets[lane * in_slots..(lane + 1) * in_slots];
                if let Some(t) = template {
                    let n = t.words.len().min(packet.len());
                    packet[..n].copy_from_slice(&t.words[..n]);
                }
                let (bary, _) = bary_at(verts, nx as f32 + 0.5, ny as f32 + 0.5);
                let (_, _, depth, den) = centre_at(verts, bary);
                let centre = ScreenVert {
                    x: nx as f32 + 0.5,
                    y: ny as f32 + 0.5,
                    depth01: depth,
                    inv_w: den,
                    ndc: [0.0, 0.0],
                    clip: crate::raster::ClipVert { pos: verts[0].clip.pos, varyings: crate::raster::empty_varyings() },
                };
                build_jit_packet(ctx, setup, verts, bary, &centre, nx.max(0) as u32, ny.max(0) as u32, prim_index, front_facing, degenerate, packet, None, None, true);
                scalar_jit.fills_deriv_packets(packet, None);
            }
        });
        outside_decoded = TILE_BATCH_SCRATCH.with(|scratch| {
            let mut g = scratch.borrow_mut();
            let (_, batch_in, batch_out) = &mut *g;
            batch_in.clear();
            batch_in.resize(batch_jit.batch_in_slots(), 0);
            OUTSIDE_PACKETS.with(|packets| {
                let packets = packets.borrow();
                transpose(&packets, batch_in);
            });
            batch_out.clear();
            batch_out.resize(batch_jit.batch_out_slots(), 0);
            if batch_jit.run_batch4_capture(batch_in, batch_out) {
                None
            } else {
                Some(batch_jit.outcome_from_packet_batch(batch_out))
            }
        });
    }
    enum CapSrc {
        Pass1(usize),
        Outside(usize),
        Fallback(usize),
    }
    let mut neighbourhoods_src: [(CapSrc, CapSrc); 4] = std::array::from_fn(|_| (CapSrc::Pass1(0), CapSrc::Pass1(0)));
    let mut fallback_coords: Vec<(i64, i64)> = Vec::new();
    if has_deriv {
        for (i, pix) in pixels.iter().flatten().enumerate() {
            let mut resolve_src = |nx: i64, ny: i64, fallback_coords: &mut Vec<(i64, i64)>| -> CapSrc {
                if let Some(j) = pixels.iter().flatten().position(|pp| pp.px as i64 == nx && pp.py as i64 == ny) {
                    CapSrc::Pass1(j)
                } else if outside_decoded.is_some() {
                    if let Some(l) = outside_coords[..outside_count].iter().position(|c| *c == (nx, ny)) {
                        CapSrc::Outside(l)
                    } else if let Some(k) = fallback_coords.iter().position(|c| *c == (nx, ny)) {
                        CapSrc::Fallback(k)
                    } else {
                        fallback_coords.push((nx, ny));
                        CapSrc::Fallback(fallback_coords.len() - 1)
                    }
                } else if let Some(k) = fallback_coords.iter().position(|c| *c == (nx, ny)) {
                    CapSrc::Fallback(k)
                } else {
                    fallback_coords.push((nx, ny));
                    CapSrc::Fallback(fallback_coords.len() - 1)
                }
            };
            let xs = resolve_src(pix.px as i64 + 1, pix.py as i64, &mut fallback_coords);
            let ys = resolve_src(pix.px as i64, pix.py as i64 + 1, &mut fallback_coords);
            neighbourhoods_src[i] = (xs, ys);
        }
    }
    let mut fallback_owned: Vec<Option<std::rc::Rc<Vec<(CaptureKey, Val)>>>> = vec![None; fallback_coords.len()];
    if !fallback_coords.is_empty() {
        let mut outside_cache: Vec<((i64, i64), std::rc::Rc<Vec<(CaptureKey, Val)>>)> = Vec::new();
        for (k, &(nx, ny)) in fallback_coords.iter().enumerate() {
            fallback_owned[k] = Some(capture_only_map(ctx, setup, verts, nx, ny, prim_index, front_facing, template, &mut outside_cache));
        }
    }
    let mut neighbourhoods: [(&[(CaptureKey, Val)], &[(CaptureKey, Val)]); 4] = [(&[], &[]); 4];
    if has_deriv {
        for (i, (xs, ys)) in neighbourhoods_src.iter().enumerate() {
            let get = |src: &CapSrc| -> &[(CaptureKey, Val)] {
                match src {
                    CapSrc::Pass1(j) => &pass1_decoded[*j].captures,
                    CapSrc::Outside(l) => &outside_decoded.as_ref().unwrap()[*l].captures,
                    CapSrc::Fallback(k) => fallback_owned[*k].as_ref().unwrap(),
                }
            };
            neighbourhoods[i] = (get(xs), get(ys));
        }
    }
    let outcomes = TILE_BATCH_SCRATCH.with(|scratch| {
        let mut g = scratch.borrow_mut();
        let (scalar_packets, batch_in, batch_out) = &mut *g;
        if !has_deriv {
            scalar_packets.clear();
            scalar_packets.resize(in_slots * 4, 0);
            build_packets(scalar_packets);
        } else {
            for (i, (xm, ym)) in neighbourhoods.iter().enumerate() {
                scalar_jit.fills_deriv_packets(&mut scalar_packets[i * in_slots..(i + 1) * in_slots], Some((*xm, *ym)));
            }
        }
        batch_in.clear();
        batch_in.resize(batch_jit.batch_in_slots(), 0);
        transpose(scalar_packets, batch_in);
        batch_out.clear();
        batch_out.resize(batch_jit.batch_out_slots(), 0);
        if batch_jit.run_batch4(batch_in, batch_out) {
            return None;
        }
        let decoded = batch_jit.outcome_from_packet_batch(batch_out);
        let mut result: [Option<FragOutcome>; 4] = [None, None, None, None];
        for (i, o) in decoded.into_iter().enumerate() {
            result[i] = Some(FragOutcome {
                killed: o.killed,
                failed: false,
                colors: o.colors,
                second: o.second,
                frag_depth: o.frag_depth,
                captures: o.captures,
            });
        }
        Some(result)
    });
    outcomes
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_tile(
    ctx: &DrawCtx,
    setup: &FragSetup,
    verts: &[ScreenVert; 3],
    pixels: &[Option<TilePixel>; 4],
    prim_index: u32,
    front_facing: bool,
    template: Option<&PacketTemplate>,
) -> [Option<FragOutcome>; 4] {
    if ctx.frag.batch_jit.is_some() && pixels.iter().all(|p| p.is_some()) {
        if let Some(outcomes) = execute_tile_batch(ctx, setup, verts, pixels, prim_index, front_facing, template) {
            return outcomes;
        }
    }
    let mut outcomes: [Option<FragOutcome>; 4] = [None, None, None, None];
    let mut caps: [Option<std::rc::Rc<Vec<(CaptureKey, Val)>>>; 4] = [None, None, None, None];
    let mut outside: Vec<((i64, i64), std::rc::Rc<Vec<(CaptureKey, Val)>>)> = Vec::new();
    for idx in [3usize, 1, 2, 0] {
        let Some(pix) = pixels[idx].as_ref() else { continue };
        let (dx, dy): (i64, i64) = [(0, 0), (1, 0), (0, 1), (1, 1)][idx];
        let resolve = |mate_dx: i64, mate_dy: i64, outside: &mut Vec<((i64, i64), std::rc::Rc<Vec<(CaptureKey, Val)>>)>| -> std::rc::Rc<Vec<(CaptureKey, Val)>> {
            if (0..=1).contains(&mate_dx) && (0..=1).contains(&mate_dy) {
                let mi = (mate_dy * 2 + mate_dx) as usize;
                if pixels[mi].is_some() {
                    if let Some(found) = &caps[mi] {
                        return found.clone();
                    }
                }
            }
            let mx = pix.px as i64 + (mate_dx - dx);
            let my = pix.py as i64 + (mate_dy - dy);
            capture_only_map(ctx, setup, verts, mx, my, prim_index, front_facing, template, outside)
        };
        let x_map = resolve(dx + 1, dy, &mut outside);
        let y_map = resolve(dx, dy + 1, &mut outside);
        let values = std::rc::Rc::new(NeighbourValues { x: Some(x_map), y: Some(y_map) });
        let mut outcome = execute_fragment(ctx, setup, verts, pix.bary, &pix.centre, pix.px, pix.py, prim_index, front_facing, &ExecMode::Tile(values), template);
        if idx != 0 {
            caps[idx] = Some(std::rc::Rc::new(std::mem::take(&mut outcome.captures)));
        }
        outcomes[idx] = Some(outcome);
    }
    outcomes
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_quad_tile(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    pixels: [Option<TilePixel>; 4],
    prim_index: u32,
    front_facing: bool,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occlusion_counter: &Arc<AtomicU64>,
    template: Option<&PacketTemplate>,
    bias: f32,
) {
    let Some(setup) = frag_setup(ctx) else { return };
    let outcomes = execute_tile(ctx, &setup, verts, &pixels, prim_index, front_facing, template);
    for idx in 0..4 {
        let Some(pix) = pixels[idx].as_ref() else { continue };
        if let Some(outcome) = outcomes[idx].as_ref() {
            write_fragment(ctx, verts, outcome, pix.px, pix.py, pix.centre.depth01, front_facing, targets, depth_target, occlusion_counter, bias);
        }
    }
}


pub(crate) fn depth_bias_const(verts: &[ScreenVert; 3], ds: &wgpu::DepthStencilState, format: wgpu::TextureFormat) -> f32 {
    let denom = (verts[1].y - verts[2].y) * (verts[0].x - verts[2].x)
        + (verts[2].y - verts[0].y) * (verts[1].x - verts[2].x);
    let (dzdx, dzdy) = if denom.abs() < 1e-12 {
        (0.0, 0.0)
    } else {
        let dzdx = ((verts[1].y - verts[2].y) * (verts[0].depth01 - verts[2].depth01)
            + (verts[2].y - verts[0].y) * (verts[1].depth01 - verts[2].depth01))
            / denom;
        let dzdy = ((verts[2].x - verts[1].x) * (verts[0].depth01 - verts[2].depth01)
            + (verts[0].x - verts[2].x) * (verts[1].depth01 - verts[2].depth01))
            / denom;
        (dzdx, dzdy)
    };
    let slope = dzdx.abs().max(dzdy.abs());
    let r: f32 = match format {
        wgpu::TextureFormat::Depth32Float | wgpu::TextureFormat::Depth32FloatStencil8 => {
            f32::from_bits(0x39800000)
        }
        _ => 1.0 / 16777216.0,
    };
    let mut bias = ds.bias.constant as f32 * r + ds.bias.slope_scale * slope;
    if ds.bias.clamp > 0.0 {
        bias = bias.clamp(0.0, ds.bias.clamp);
    }
    bias
}

pub(crate) fn outcomes_equal(a: &FragOutcome, b: &FragOutcome) -> bool {
    a.killed == b.killed
        && a.failed == b.failed
        && a.colors == b.colors
        && a.second == b.second
        && match (a.frag_depth, b.frag_depth) {
            (None, None) => true,
            (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
            _ => false,
        }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_interval_fill(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    cert_x0: i32,
    cert_x1: i32,
    cert_y0: i32,
    cert_y1: i32,
    exec_px: i32,
    exec_py: i32,
    prim_index: u32,
    front_is_front: bool,
    template: Option<&PacketTemplate>,
) -> Option<FragOutcome> {
    let setup = frag_setup(ctx)?;
    let varying_slices: [&[(u32, Val)]; 3] = [
        &verts[0].clip.varyings,
        &verts[1].clip.varyings,
        &verts[2].clip.varyings,
    ];
    let cctx = crate::interval::CertifyCtx {
        module: &setup.fmodule,
        arena: &setup.fentry.function.expressions,
        entry_idx: setup.fentry_idx,
        x0: cert_x0,
        x1: cert_x1,
        y0: cert_y0,
        y1: cert_y1,
        prim_index,
        front_facing: front_is_front,
        verts_varyings: &varying_slices,
        verts_depth01: [verts[0].depth01, verts[1].depth01, verts[2].depth01],
        verts_inv_w: [verts[0].inv_w, verts[1].inv_w, verts[2].inv_w],
        interp_map: &ctx.frag.interp,
        bindings: Some(&setup.shared.bindings),
    };
    if !crate::interval::certify_constant(&cctx) {
        return None;
    }
    if ctx.frag.jit.is_some() {
        let mut outside: Vec<((i64, i64), std::rc::Rc<Vec<(CaptureKey, Val)>>)> = Vec::new();
        let x_map = capture_only_map(ctx, &setup, verts, exec_px as i64 + 1, exec_py as i64, prim_index, front_is_front, template, &mut outside);
        let y_map = capture_only_map(ctx, &setup, verts, exec_px as i64, exec_py as i64 + 1, prim_index, front_is_front, template, &mut outside);
        let values = std::rc::Rc::new(NeighbourValues { x: Some(x_map), y: Some(y_map) });
        let (bary, _) = bary_at(verts, exec_px as f32 + 0.5, exec_py as f32 + 0.5);
        let (_, _, depth, den) = centre_at(verts, bary);
        let centre = ScreenVert {
            x: exec_px as f32 + 0.5,
            y: exec_py as f32 + 0.5,
            depth01: depth,
            inv_w: den,
            ndc: [0.0, 0.0],
            clip: crate::raster::ClipVert { pos: verts[0].clip.pos, varyings: crate::raster::empty_varyings() },
        };
        return Some(execute_fragment(ctx, &setup, verts, bary, &centre, exec_px as u32, exec_py as u32, prim_index, front_is_front, &ExecMode::Tile(values), template));
    }
    let (bary, _) = bary_at(verts, exec_px as f32 + 0.5, exec_py as f32 + 0.5);
    let (_, _, depth, den) = centre_at(verts, bary);
    let centre = ScreenVert {
        x: exec_px as f32 + 0.5,
        y: exec_py as f32 + 0.5,
        depth01: depth,
        inv_w: den,
        ndc: [0.0, 0.0],
        clip: crate::raster::ClipVert { pos: verts[0].clip.pos, varyings: crate::raster::empty_varyings() },
    };
    execute_once(ctx, verts, bary, &centre, exec_px as u32, exec_py as u32, prim_index, front_is_front, template)
}

pub(crate) fn execute_probe_no_deriv(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    centre: &ScreenVert,
    px: u32,
    py: u32,
    prim_index: u32,
    front_facing: bool,
    template: Option<&PacketTemplate>,
) -> Option<FragOutcome> {
    if ctx.frag.failed {
        return None;
    }
    let setup = frag_setup(ctx)?;
    let values = std::rc::Rc::new(NeighbourValues { x: None, y: None });
    Some(execute_fragment(ctx, &setup, verts, bary, centre, px, py, prim_index, front_facing, &ExecMode::Tile(values), template))
}

pub(crate) fn execute_once(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    centre: &ScreenVert,
    px: u32,
    py: u32,
    prim_index: u32,
    front_facing: bool,
    template: Option<&PacketTemplate>,
) -> Option<FragOutcome> {
    if ctx.frag.failed {
        return None;
    }
    let setup = frag_setup(ctx)?;
    Some(execute_fragment(ctx, &setup, verts, bary, centre, px, py, prim_index, front_facing, &ExecMode::Legacy, template))
}

pub(crate) fn solid_span_depth_ok(ctx: &DrawCtx, depth_target: Option<&TargetInfo>) -> bool {
    let pipeline = &ctx.pipeline;
    if pipeline.fragment.is_none() {
        return false;
    }
    let Some(dt) = depth_target else { return true };
    let Some(ds) = &pipeline.depth_stencil else { return true };
    if !matches!(ds.depth_compare, None | Some(wgpu::CompareFunction::Always)) {
        return false;
    }
    if tex::is_stencil(dt.tex.format) {
        let keep = |s: &wgpu::StencilFaceState| {
            s.fail_op == wgpu::StencilOperation::Keep
                && s.pass_op == wgpu::StencilOperation::Keep
                && s.depth_fail_op == wgpu::StencilOperation::Keep
        };
        if !(keep(&ds.stencil.front) && keep(&ds.stencil.back)) {
            // Non-Keep ops are span-safe only when the compare always passes
            // (so pass_op applies uniformly) and depth never writes.
            let always = ds.stencil.front.compare == wgpu::CompareFunction::Always && ds.stencil.back.compare == wgpu::CompareFunction::Always;
            if !always || ds.depth_write_enabled.unwrap_or(false) {
                return false;
            }
        }
        if ds.stencil.front.compare != ds.stencil.back.compare {
            return false;
        }
        if ds.depth_write_enabled.unwrap_or(false) && ds.stencil.front.compare != wgpu::CompareFunction::Always {
            return false;
        }
    }
    true
}

fn with_texel_segment<F: FnOnce(&mut [u8])>(target: &TargetInfo, x0: u32, x1: u32, py: u32, f: F) {
    let tex = &target.tex;
    let Some(level) = tex.level(target.mip) else { return };
    let off = tex::texel_offset(tex, target.mip, x0, py, target.layer);
    let len = ((x1 - x0) as usize) * texel_bytes(tex.format);
    if let Some((base, blen)) = tex::band_acquire_write(level, py) {
        if off >= blen {
            return;
        }
        let end = (off + len).min(blen);
        let seg: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base.add(off), end - off) };
        f(seg);
        return;
    }
    let mut data = level.data.lock().unwrap();
    if off >= data.len() {
        return;
    }
    let end = (off + len).min(data.len());
    f(&mut data[off..end]);
}

#[allow(clippy::too_many_arguments)]
fn blend_span_write(
    target: &TargetInfo,
    target_state: &wgpu::ColorTargetState,
    color: [f32; 4],
    src1: Option<[f32; 4]>,
    blend_constant: wgpu::Color,
    x0: u32,
    x1: u32,
    py: u32,
) {
    let tex = &target.tex;
    if tex::is_bc(tex.format) || tex::is_depth(tex.format) || tex::is_stencil(tex.format) {
        return;
    }
    let per_pixel = |x0: u32, x1: u32| {
        for px in x0..x1 {
            blend_write(target, target_state, color, src1, blend_constant, px, py);
        }
    };
    if !matches!(tex.format, wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm)
        || target_state.write_mask != wgpu::ColorWrites::ALL
        || x1 <= x0
    {
        per_pixel(x0, x1);
        return;
    }
    let enc = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    let src_px: [u8; 4] = if tex.format == wgpu::TextureFormat::Bgra8Unorm {
        [enc(color[2]), enc(color[1]), enc(color[0]), enc(color[3])]
    } else {
        [enc(color[0]), enc(color[1]), enc(color[2]), enc(color[3])]
    };
    match &target_state.blend {
        None => {
            with_texel_segment(target, x0, x1, py, |seg| {
                for chunk in seg.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&src_px);
                }
            });
        }
        Some(blend) => {
            let is_premult = blend.color.src_factor == wgpu::BlendFactor::SrcAlpha
                && blend.color.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            let is_plus = blend.color.src_factor == wgpu::BlendFactor::One
                && blend.color.dst_factor == wgpu::BlendFactor::One
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::One
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            if is_premult || is_plus {
                let mode = if is_premult { crate::blend::U8Blend::SrcOverPremult } else { crate::blend::U8Blend::Plus };
                with_texel_segment(target, x0, x1, py, |seg| {
                    let mut src_chunk = [0u8; 256];
                    for chunk in src_chunk.chunks_exact_mut(4) {
                        chunk.copy_from_slice(&src_px);
                    }
                    for dst_chunk in seg.chunks_mut(256) {
                        let n = dst_chunk.len();
                        crate::blend::blend_span(dst_chunk, &src_chunk[..n], mode);
                    }
                });
            } else {
                per_pixel(x0, x1);
            }
        }
    }
}

fn span_pass_runs(ctx: &DrawCtx, depth_target: Option<&TargetInfo>, x0: u32, x1: u32, py: u32) -> Vec<(u32, u32)> {
    let pipeline = &ctx.pipeline;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let stencil_restrict = match (depth_target, pipeline.depth_stencil.as_ref()) {
        (Some(dt), Some(ds)) if tex::is_stencil(dt.tex.format) && ds.stencil.front.compare != wgpu::CompareFunction::Always => Some((dt, ds)),
        _ => None,
    };
    if let Some((dt, ds)) = stencil_restrict {
        let cmp = ds.stencil.front.compare;
        let read_mask = ds.stencil.read_mask;
        let refr = ctx.stencil_reference;
        let band = dt.tex.level(dt.mip).and_then(|l| tex::band_acquire_read(l).map(|(b, n)| unsafe { std::slice::from_raw_parts(b, n) }));
        let layout = dt.tex.level(dt.mip).map(|l| crate::types::plane_layout(dt.tex.format, wgpu::TextureAspect::All, l.width, l.height));
        let row_base = layout.map(|pl| dt.layer as usize * pl.storage_layer_stride + py as usize * pl.storage_row_bytes);
        let mut run_start: Option<u32> = None;
        for px in x0..x1 {
            let v = match (band, layout, row_base) {
                (Some(data), Some(pl), Some(rb)) => {
                    let off = rb + px as usize * pl.block_bytes;
                    if off < data.len() {
                        tex::read_stencil_bytes(dt.tex.format, data, off)
                    } else {
                        tex::stencil_read(&dt.tex, dt.mip, px, py, dt.layer)
                    }
                }
                _ => tex::stencil_read(&dt.tex, dt.mip, px, py, dt.layer),
            };
            let masked = (v as u32) & read_mask;
            let want = refr & read_mask;
            let pass = match cmp {
                wgpu::CompareFunction::Equal => masked == want,
                wgpu::CompareFunction::NotEqual => masked != want,
                other => compare_fn(other, masked as f32, refr as f32),
            };
            match (pass, run_start) {
                (true, None) => run_start = Some(px),
                (false, Some(s)) => {
                    runs.push((s, px));
                    run_start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = run_start {
            runs.push((s, x1));
        }
    } else {
        runs.push((x0, x1));
    }
    runs
}

#[allow(clippy::too_many_arguments)]
fn blend_affine_span_write(
    target: &TargetInfo,
    target_state: &wgpu::ColorTargetState,
    ca: [f32; 4],
    cb: [f32; 4],
    xa: i32,
    xb: i32,
    blend_constant: wgpu::Color,
    x0: u32,
    x1: u32,
    py: u32,
) {
    let tex = &target.tex;
    if tex::is_bc(tex.format) || tex::is_depth(tex.format) || tex::is_stencil(tex.format) {
        return;
    }
    let lerp = |x: u32| -> [f32; 4] {
        let t = (x as i32 - xa) as f32 / (xb - xa) as f32;
        [
            ca[0] + (cb[0] - ca[0]) * t,
            ca[1] + (cb[1] - ca[1]) * t,
            ca[2] + (cb[2] - ca[2]) * t,
            ca[3] + (cb[3] - ca[3]) * t,
        ]
    };
    if !matches!(tex.format, wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm)
        || target_state.write_mask != wgpu::ColorWrites::ALL
        || x1 <= x0
    {
        for px in x0..x1 {
            blend_write(target, target_state, lerp(px), None, blend_constant, px, py);
        }
        return;
    }
    let enc = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    let enc_px = |c: [f32; 4]| -> [u8; 4] {
        if tex.format == wgpu::TextureFormat::Bgra8Unorm {
            [enc(c[2]), enc(c[1]), enc(c[0]), enc(c[3])]
        } else {
            [enc(c[0]), enc(c[1]), enc(c[2]), enc(c[3])]
        }
    };
    match &target_state.blend {
        None => {
            with_texel_segment(target, x0, x1, py, |seg| {
                for (i, chunk) in seg.chunks_exact_mut(4).enumerate() {
                    chunk.copy_from_slice(&enc_px(lerp(x0 + i as u32)));
                }
            });
        }
        Some(blend) => {
            let is_premult = blend.color.src_factor == wgpu::BlendFactor::SrcAlpha
                && blend.color.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            let is_plus = blend.color.src_factor == wgpu::BlendFactor::One
                && blend.color.dst_factor == wgpu::BlendFactor::One
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::One
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            if is_premult || is_plus {
                let mode = if is_premult { crate::blend::U8Blend::SrcOverPremult } else { crate::blend::U8Blend::Plus };
                with_texel_segment(target, x0, x1, py, |seg| {
                    let mut src_chunk = [0u8; 256];
                    for (ci, dst_chunk) in seg.chunks_mut(256).enumerate() {
                        let base_x = x0 + (ci * 64) as u32;
                        let n = dst_chunk.len() / 4;
                        for i in 0..n {
                            src_chunk[i * 4..i * 4 + 4].copy_from_slice(&enc_px(lerp(base_x as u32 + i as u32)));
                        }
                        crate::blend::blend_span(dst_chunk, &src_chunk[..dst_chunk.len()], mode);
                    }
                });
            } else {
                for px in x0..x1 {
                    blend_write(target, target_state, lerp(px), None, blend_constant, px, py);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_affine_span(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    outcome_a: &FragOutcome,
    outcome_b: &FragOutcome,
    xa: i32,
    xb: i32,
    x0: u32,
    x1: u32,
    py: u32,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occlusion_counter: &Arc<AtomicU64>,
) {
    if outcome_a.killed || outcome_b.killed || outcome_a.failed || outcome_b.failed || x1 <= x0 || xb <= xa {
        return;
    }
    let pipeline = &ctx.pipeline;
    let runs = span_pass_runs(ctx, depth_target, x0, x1, py);
    if runs.is_empty() {
        return;
    }
    if let (Some(dt), Some(ds)) = (depth_target, pipeline.depth_stencil.as_ref()) {
        if ds.depth_write_enabled.unwrap_or(false) {
            let bias = depth_bias_const(verts, ds, dt.tex.format);
            for &(rx0, rx1) in &runs {
                for px in rx0..rx1 {
                    let d = match (outcome_a.frag_depth, outcome_b.frag_depth) {
                        (Some(da), Some(db)) => {
                            let t = (px as i32 - xa) as f32 / (xb - xa) as f32;
                            da + (db - da) * t
                        }
                        _ => {
                            let (bary, _) = bary_at(verts, px as f32 + 0.5, py as f32 + 0.5);
                            centre_at(verts, bary).2
                        }
                    };
                    tex::depth_write(&dt.tex, dt.mip, px, py, dt.layer, (d + bias).clamp(0.0, 1.0));
                }
            }
        }
    }
    occlusion_counter.fetch_add(runs.iter().map(|(a, b)| (*b - *a) as u64).sum(), Ordering::Relaxed);
    let Some(frag) = &pipeline.fragment else { return };
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let Some(state_opt) = frag.targets.get(i) else { continue };
        let Some(target_state) = state_opt else { continue };
        let Some(ca) = outcome_a.colors.iter().find(|(l, _)| *l == i as u32).map(|(_, c)| *c) else { continue };
        let Some(cb) = outcome_b.colors.iter().find(|(l, _)| *l == i as u32).map(|(_, c)| *c) else { continue };
        for &(rx0, rx1) in &runs {
            blend_affine_span_write(target, target_state, ca, cb, xa, xb, ctx.blend_constant, rx0, rx1, py);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_solid_span(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    outcome: &FragOutcome,
    x0: u32,
    x1: u32,
    py: u32,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occlusion_counter: &Arc<AtomicU64>,
    front_facing: bool,
) {
    if outcome.killed || outcome.failed || x1 <= x0 {
        return;
    }
    let pipeline = &ctx.pipeline;
    let runs = span_pass_runs(ctx, depth_target, x0, x1, py);
    if runs.is_empty() {
        return;
    }
    if let (Some(dt), Some(ds)) = (depth_target, pipeline.depth_stencil.as_ref()) {
        if ds.depth_write_enabled.unwrap_or(false) {
            let bias = depth_bias_const(verts, ds, dt.tex.format);
            for &(rx0, rx1) in &runs {
                for px in rx0..rx1 {
                    let d = outcome.frag_depth.unwrap_or_else(|| {
                        let (bary, _) = bary_at(verts, px as f32 + 0.5, py as f32 + 0.5);
                        centre_at(verts, bary).2
                    });
                    tex::depth_write(&dt.tex, dt.mip, px, py, dt.layer, (d + bias).clamp(0.0, 1.0));
                }
            }
        }
    }
    occlusion_counter.fetch_add(runs.iter().map(|(a, b)| (*b - *a) as u64).sum(), Ordering::Relaxed);
    if let (Some(dt), Some(ds)) = (depth_target, pipeline.depth_stencil.as_ref()) {
        if tex::is_stencil(dt.tex.format) {
            let face = if front_facing { &ds.stencil.front } else { &ds.stencil.back };
            if face.pass_op != wgpu::StencilOperation::Keep {
                let refr = ctx.stencil_reference;
                let write_mask = ds.stencil.write_mask;
                for &(rx0, rx1) in &runs {
                    apply_stencil_op_span(dt, refr, write_mask, face.pass_op, rx0, rx1, py);
                }
            }
        }
    }
    let Some(frag) = &pipeline.fragment else { return };
    // Transparent-zero outcome under premultiplied/plus blending leaves
    // the destination untouched: skip the span blend entirely.
    let identity_zero = frag.targets.iter().enumerate().all(|(i, state_opt)| {
        let Some(ts) = state_opt else { return true };
        let Some(color) = outcome.colors.iter().find(|(l, _)| *l == i as u32).map(|(_, c)| c) else {
            return true;
        };
        if *color != [0.0, 0.0, 0.0, 0.0] {
            return false;
        }
        let Some(blend) = &ts.blend else { return false };
        let is_premult = blend.color.src_factor == wgpu::BlendFactor::SrcAlpha
            && blend.color.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
            && blend.color.operation == wgpu::BlendOperation::Add
            && blend.alpha.src_factor == wgpu::BlendFactor::One
            && blend.alpha.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
            && blend.alpha.operation == wgpu::BlendOperation::Add;
        let is_plus = blend.color.src_factor == wgpu::BlendFactor::One
            && blend.color.dst_factor == wgpu::BlendFactor::One
            && blend.color.operation == wgpu::BlendOperation::Add
            && blend.alpha.src_factor == wgpu::BlendFactor::One
            && blend.alpha.dst_factor == wgpu::BlendFactor::One
            && blend.alpha.operation == wgpu::BlendOperation::Add;
        is_premult || is_plus
    });
    if identity_zero {
        return;
    }
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let Some(state_opt) = frag.targets.get(i) else { continue };
        let Some(target_state) = state_opt else { continue };
        let Some(color) = outcome.colors.iter().find(|(l, _)| *l == i as u32).map(|(_, c)| c) else { continue };
        for &(rx0, rx1) in &runs {
            blend_span_write(
                target,
                target_state,
                *color,
                outcome.second.iter().find(|(l, _)| *l == i as u32).map(|(_, c)| *c),
                ctx.blend_constant,
                rx0,
                rx1,
                py,
            );
        }
    }
}

fn depth_stencil_test(
    pipeline: &Arc<RenderPipelineBody>,
    ds: Option<&wgpu::DepthStencilState>,
    target: &TargetInfo,
    px: u32,
    py: u32,
    depth: f32,
    front_facing: bool,
    stencil_ref_in: u32,
    verts: &[ScreenVert; 3],
    bias: f32,
) -> bool {
    let Some(ds) = ds else { return true };
    let tex = &target.tex;
    let mip = target.mip;
    let layer = target.layer;
    let _ = verts;
    let biased = (depth + bias).clamp(0.0, 1.0);
    let _ = pipeline;
    let face = if front_facing { &ds.stencil.front } else { &ds.stencil.back };
    let read_mask = ds.stencil.read_mask;
    let write_mask = ds.stencil.write_mask;
    let has_stencil = tex::is_stencil(tex.format);
    let stored_stencil = if has_stencil { tex::stencil_read(tex, mip, px, py, layer) as u32 } else { 0 };
    let stencil_ref = stencil_ref_in;
    let stencil_pass = if has_stencil {
        compare_fn(face.compare, (stored_stencil & read_mask) as f32, (stencil_ref & read_mask) as f32)
    } else {
        true
    };
    if has_stencil && !stencil_pass {
        apply_stencil_op(tex, mip, px, py, layer, face.fail_op, stored_stencil, stencil_ref, write_mask);
        return false;
    }
    let depth_pass = match ds.depth_compare {
        None | Some(wgpu::CompareFunction::Always) => true,
        Some(c) => compare_fn(c, biased, tex::depth_read(tex, mip, px, py, layer)),
    };
    if !depth_pass {
        if has_stencil {
            apply_stencil_op(tex, mip, px, py, layer, face.depth_fail_op, stored_stencil, stencil_ref, write_mask);
        }
        return false;
    }
    if has_stencil {
        apply_stencil_op(tex, mip, px, py, layer, face.pass_op, stored_stencil, stencil_ref, write_mask);
    }
    if ds.depth_write_enabled.unwrap_or(false) {
        tex::depth_write(tex, mip, px, py, layer, biased);
    }
    true
}

fn apply_stencil_op_span(target: &TargetInfo, reference: u32, write_mask: u32, op: wgpu::StencilOperation, x0: u32, x1: u32, py: u32) {
    use wgpu::StencilOperation::*;
    let (texel, soff) = match target.tex.format {
        wgpu::TextureFormat::Stencil8 => (1usize, 0usize),
        wgpu::TextureFormat::Depth32FloatStencil8 => (8, 4),
        wgpu::TextureFormat::Depth24PlusStencil8 => (4, 0),
        _ => return,
    };
    with_texel_segment(target, x0, x1, py, |seg| {
        for chunk in seg.chunks_exact_mut(texel) {
            let stored = chunk[soff] as u32;
            let result = match op {
                Keep => stored,
                Zero => 0,
                Replace => reference,
                IncrementWrap => stored.wrapping_add(1) & 0xff,
                DecrementWrap => stored.wrapping_sub(1) & 0xff,
                IncrementClamp => (stored + 1).min(0xff),
                DecrementClamp => stored.saturating_sub(1),
                Invert => (!stored) & 0xff,
            };
            let combined = (stored & !write_mask) | (result & write_mask);
            chunk[soff] = combined as u8;
        }
    });
}

fn apply_stencil_op(tex: &TextureInner, mip: u32, x: u32, y: u32, layer: u32, op: wgpu::StencilOperation, stored: u32, reference: u32, write_mask: u32) {
    use wgpu::StencilOperation::*;
    let result = match op {
        Keep => stored,
        Zero => 0,
        Replace => reference,
        IncrementWrap => stored.wrapping_add(1) & 0xff,
        DecrementWrap => stored.wrapping_sub(1) & 0xff,
        IncrementClamp => (stored + 1).min(0xff),
        DecrementClamp => stored.saturating_sub(1),
        Invert => (!stored) & 0xff,
    };
    let combined = (stored & !write_mask) | (result & write_mask);
    tex::stencil_write(tex, mip, x, y, layer, combined as u8);
}

fn factor_vec(f: wgpu::BlendFactor, src: [f32; 4], dst: [f32; 4], src1: Option<[f32; 4]>, blend_color: [f32; 4]) -> [f32; 4] {
    use wgpu::BlendFactor::*;
    match f {
        Zero => [0.0; 4],
        One => [1.0; 4],
        Src => src,
        OneMinusSrc => [1.0 - src[0], 1.0 - src[1], 1.0 - src[2], 1.0 - src[3]],
        SrcAlpha => [src[3]; 4],
        OneMinusSrcAlpha => [1.0 - src[3]; 4],
        Dst => dst,
        OneMinusDst => [1.0 - dst[0], 1.0 - dst[1], 1.0 - dst[2], 1.0 - dst[3]],
        DstAlpha => [dst[3]; 4],
        OneMinusDstAlpha => [1.0 - dst[3]; 4],
        SrcAlphaSaturated => {
            let v = src[3].min(1.0 - dst[3]);
            [v, v, v, 1.0]
        }
        Constant => blend_color,
        OneMinusConstant => [1.0 - blend_color[0], 1.0 - blend_color[1], 1.0 - blend_color[2], 1.0 - blend_color[3]],
        Src1 => src1.unwrap_or(src),
        OneMinusSrc1 => {
            let s = src1.unwrap_or(src);
            [1.0 - s[0], 1.0 - s[1], 1.0 - s[2], 1.0 - s[3]]
        }
        Src1Alpha => [src1.unwrap_or(src)[3]; 4],
        OneMinusSrc1Alpha => [1.0 - src1.unwrap_or(src)[3]; 4],
    }
}

fn blend_op(operation: wgpu::BlendOperation, s: f32, d: f32) -> f32 {
    use wgpu::BlendOperation::*;
    match operation {
        Add => s + d,
        Subtract => s - d,
        ReverseSubtract => d - s,
        Min => s.min(d),
        Max => s.max(d),
    }
}

fn blend_write(
    target: &TargetInfo,
    target_state: &wgpu::ColorTargetState,
    color: [f32; 4],
    src1: Option<[f32; 4]>,
    blend_constant: wgpu::Color,
    px: u32,
    py: u32,
) {
    let tex = &target.tex;
    if tex::is_bc(tex.format) {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::SeqCst) {
            eprintln!("recwgpu: colour writes to BC textures unsupported (Phase 3)");
        }
        return;
    }
    if tex::is_depth(tex.format) || tex::is_stencil(tex.format) {
        return;
    }
    // Fast path for blend=None on u8 formats: encode and store directly.
    if target_state.blend.is_none() && target_state.write_mask == wgpu::ColorWrites::ALL {
        let srgb = matches!(tex.format, wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb);
        let plain = matches!(tex.format, wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm);
        if srgb || plain {
            let Some(level) = tex.level(target.mip) else { return };
            let off = tex::texel_offset(tex, target.mip, px, py, target.layer);
            let enc = |x: f32| {
                let v = if srgb { tex::linear_to_srgb(x) } else { x };
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let enca = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
            let bgra = matches!(tex.format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
            let bytes: [u8; 4] = if bgra {
                [enc(color[2]), enc(color[1]), enc(color[0]), enca(color[3])]
            } else {
                [enc(color[0]), enc(color[1]), enc(color[2]), enca(color[3])]
            };
            if let Some((base, len)) = tex::band_acquire_write(level, py) {
                if off + 4 <= len {
                    let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, len) };
                    data[off..off + 4].copy_from_slice(&bytes);
                }
                return;
            }
            let mut data = level.data.lock().unwrap();
            if off + 4 <= data.len() {
                data[off..off + 4].copy_from_slice(&bytes);
            }
            return;
        }
    }
    // Fast sRGB path: premultiplied src-over / additive blended in linear
    // space with LUT decode/encode, matching the generic path below.
    if matches!(tex.format, wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb)
        && target_state.write_mask == wgpu::ColorWrites::ALL
    {
        if let Some(blend) = &target_state.blend {
            let is_premult = blend.color.src_factor == wgpu::BlendFactor::SrcAlpha
                && blend.color.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            let is_plus = blend.color.src_factor == wgpu::BlendFactor::One
                && blend.color.dst_factor == wgpu::BlendFactor::One
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::One
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            if is_premult || is_plus {
                fn srgb_byte_table() -> &'static [f32; 256] {
                    static TABLE: std::sync::OnceLock<Box<[f32; 256]>> = std::sync::OnceLock::new();
                    TABLE.get_or_init(|| {
                        let mut t = Box::new([0.0f32; 256]);
                        for (i, slot) in t.iter_mut().enumerate() {
                            *slot = tex::srgb_to_linear(i as f32 / 255.0);
                        }
                        t
                    })
                }
                let table = srgb_byte_table();
                let Some(level) = tex.level(target.mip) else { return };
                let off = tex::texel_offset(tex, target.mip, px, py, target.layer);
                let bgra = tex.format == wgpu::TextureFormat::Bgra8UnormSrgb;
                let compute = |dst_px: [u8; 4]| -> [u8; 4] {
                    let (dr, dg, db, da) = if bgra {
                        (table[dst_px[2] as usize], table[dst_px[1] as usize], table[dst_px[0] as usize], dst_px[3] as f32 / 255.0)
                    } else {
                        (table[dst_px[0] as usize], table[dst_px[1] as usize], table[dst_px[2] as usize], dst_px[3] as f32 / 255.0)
                    };
                    let (or_, og, ob, oa) = if is_premult {
                        let sa = color[3];
                        let ia = 1.0 - sa;
                        (color[0] * sa + dr * ia, color[1] * sa + dg * ia, color[2] * sa + db * ia, color[3] + da * ia)
                    } else {
                        (color[0] + dr, color[1] + dg, color[2] + db, color[3] + da)
                    };
                    let enc = |x: f32| (tex::linear_to_srgb(x).clamp(0.0, 1.0) * 255.0).round() as u8;
                    let enca = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
                    if bgra {
                        [enc(ob), enc(og), enc(or_), enca(oa)]
                    } else {
                        [enc(or_), enc(og), enc(ob), enca(oa)]
                    }
                };
                if let Some((base, len)) = tex::band_acquire_write(level, py) {
                    if off + 4 <= len {
                        let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, len) };
                        let dst_px: [u8; 4] = data[off..off + 4].try_into().unwrap();
                        data[off..off + 4].copy_from_slice(&compute(dst_px));
                    }
                    return;
                }
                let mut data = level.data.lock().unwrap();
                if off + 4 <= data.len() {
                    let dst_px: [u8; 4] = data[off..off + 4].try_into().unwrap();
                    data[off..off + 4].copy_from_slice(&compute(dst_px));
                }
                return;
            }
        }
    }
    // Fast u8 paths (non-sRGB unorm only): premultiplied src-over and additive.
    if matches!(tex.format, wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm)
        && target_state.write_mask == wgpu::ColorWrites::ALL
    {
        if let Some(blend) = &target_state.blend {
            let is_premult = blend.color.src_factor == wgpu::BlendFactor::SrcAlpha
                && blend.color.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            let is_plus = blend.color.src_factor == wgpu::BlendFactor::One
                && blend.color.dst_factor == wgpu::BlendFactor::One
                && blend.color.operation == wgpu::BlendOperation::Add
                && blend.alpha.src_factor == wgpu::BlendFactor::One
                && blend.alpha.dst_factor == wgpu::BlendFactor::One
                && blend.alpha.operation == wgpu::BlendOperation::Add;
            if is_premult || is_plus {
                let Some(level) = tex.level(target.mip) else { return };
                let off = tex::texel_offset(tex, target.mip, px, py, target.layer);
                let enc = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
                let src_px: [u8; 4] = if tex.format == wgpu::TextureFormat::Bgra8Unorm {
                    [enc(color[2]), enc(color[1]), enc(color[0]), enc(color[3])]
                } else {
                    [enc(color[0]), enc(color[1]), enc(color[2]), enc(color[3])]
                };
                if let Some((base, len)) = tex::band_acquire_write(level, py) {
                    if off + 4 <= len {
                        let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, len) };
                        let mut dst_px: [u8; 4] = data[off..off + 4].try_into().unwrap();
                        if is_premult {
                            crate::blend::src_over_pixel(&mut dst_px, &src_px);
                        } else {
                            for i in 0..4 {
                                dst_px[i] = dst_px[i].saturating_add(src_px[i]);
                            }
                        }
                        data[off..off + 4].copy_from_slice(&dst_px);
                    }
                    return;
                }
                let mut data = level.data.lock().unwrap();
                if off + 4 <= data.len() {
                    let mut dst_px: [u8; 4] = data[off..off + 4].try_into().unwrap();
                    if is_premult {
                        crate::blend::src_over_pixel(&mut dst_px, &src_px);
                    } else {
                        for i in 0..4 {
                            dst_px[i] = dst_px[i].saturating_add(src_px[i]);
                        }
                    }
                    data[off..off + 4].copy_from_slice(&dst_px);
                }
                return;
            }
        }
    }
    let Some(level) = tex.level(target.mip) else { return };
    let off = tex::texel_offset(tex, target.mip, px, py, target.layer);
    let result: [f32; 4] = {
        let dst_bytes: Vec<u8> = {
            if let Some((base, blen)) = tex::band_acquire_read(level) {
                let data: &[u8] = unsafe { std::slice::from_raw_parts(base, blen) };
                let end = (off + texel_bytes(tex.format)).min(data.len());
                if off >= data.len() { vec![0u8; texel_bytes(tex.format)] } else {
                    let mut v = data[off..end].to_vec();
                    v.resize(texel_bytes(tex.format), 0);
                    v
                }
            } else {
                let data = level.data.lock().unwrap();
                let end = (off + texel_bytes(tex.format)).min(data.len());
                if off >= data.len() { vec![0u8; texel_bytes(tex.format)] } else {
                    let mut v = data[off..end].to_vec();
                    v.resize(texel_bytes(tex.format), 0);
                    v
                }
            }
        };
        let dst = tex::decode_texel_linear(tex.format, &dst_bytes);
        let mut result = match &target_state.blend {
            None => color,
            Some(blend) => {
                let bc = [blend_constant.r as f32, blend_constant.g as f32, blend_constant.b as f32, blend_constant.a as f32];
                let cf = factor_vec(blend.color.src_factor, color, dst, src1, bc);
                let df = factor_vec(blend.color.dst_factor, color, dst, src1, bc);
                let af = factor_vec(blend.alpha.src_factor, color, dst, src1, bc);
                let adf = factor_vec(blend.alpha.dst_factor, color, dst, src1, bc);
                let mut out = [0.0f32; 4];
                for i in 0..3 {
                    out[i] = blend_op(blend.color.operation, color[i] * cf[i], dst[i] * df[i]);
                }
                out[3] = blend_op(blend.alpha.operation, color[3] * af[3], dst[3] * adf[3]);
                out
            }
        };
        let mask = target_state.write_mask;
        if !mask.contains(wgpu::ColorWrites::RED) { result[0] = dst[0]; }
        if !mask.contains(wgpu::ColorWrites::GREEN) { result[1] = dst[1]; }
        if !mask.contains(wgpu::ColorWrites::BLUE) { result[2] = dst[2]; }
        if !mask.contains(wgpu::ColorWrites::ALPHA) { result[3] = dst[3]; }
        result
    };
    let bytes = tex::encode_texel_linear(tex.format, result);
    if let Some((base, blen)) = tex::band_acquire_write(level, py) {
        let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, blen) };
        let end = (off + bytes.len()).min(data.len());
        if off < data.len() && end > off {
            data[off..end].copy_from_slice(&bytes[..end - off]);
        }
        return;
    }
    let mut data = level.data.lock().unwrap();
    let end = (off + bytes.len()).min(data.len());
    if off < data.len() && end > off {
        data[off..end].copy_from_slice(&bytes[..end - off]);
    }
}

pub fn present_surface(state: &Arc<DeviceState>, detail: &SurfaceOutputDetailBody, damage: &[wgpu::Rect<u32>]) {
    if detail.surface.discarded.swap(false, Ordering::SeqCst) {
        return;
    }
    let Some(texture) = &detail.texture else { return };
    let Some(cfg) = detail.surface.config.lock().unwrap().clone() else { return };
    let (w, h, _) = texture.level_dims(0);
    if w == 0 || h == 0 {
        return;
    }
    if detail.surface.sb_context_failed.load(Ordering::SeqCst) {
        return;
    }
    let mut ctx_guard = detail.surface.sb_context.lock().unwrap();
    if ctx_guard.is_none() {
        let display = detail.surface.display.unwrap_or(crate::types::WrapDisplay(None));
        match softbuffer::Context::new(display) {
            Ok(c) => *ctx_guard = Some(c),
            Err(e) => {
                detail
                    .surface
                    .sb_context_failed
                    .store(true, Ordering::SeqCst);
                state.note_unsupported(format!("softbuffer context failed: {e:?}"));
                return;
            }
        }
    }
    let ctx = ctx_guard.as_ref().unwrap();
    let window = detail.surface.window;
    let mut surf_guard = detail.surface.sb_surface.lock().unwrap();
    if surf_guard.is_none() {
        match softbuffer::Surface::new(ctx, window) {
            Ok(s) => *surf_guard = Some(s),
            Err(e) => {
                state.note_unsupported(format!("softbuffer surface failed: {e:?}"));
                return;
            }
        }
    }
    let surface = surf_guard.as_mut().unwrap();
    if surface.resize(std::num::NonZeroU32::new(w).unwrap(), std::num::NonZeroU32::new(h).unwrap()).is_err() {
        return;
    }
    let pixels_to_copy = {
        let level = &texture.levels[0];
        let data = level.data.lock().unwrap();
        let rb = row_bytes(texture.format, w);
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let off = (y as usize) * rb + (x as usize) * texel_bytes(texture.format);
                let texel: [f32; 4] = if tex::is_bc(texture.format) {
                    [0.0, 0.0, 0.0, 1.0]
                } else if off + texel_bytes(texture.format) <= data.len() {
                    tex::decode_texel_linear(texture.format, &data[off..off + texel_bytes(texture.format)])
                } else {
                    [0.0; 4]
                };
                let r = (tex::linear_to_srgb(texel[0]).clamp(0.0, 1.0) * 255.0).round() as u32;
                let g = (tex::linear_to_srgb(texel[1]).clamp(0.0, 1.0) * 255.0).round() as u32;
                let b = (tex::linear_to_srgb(texel[2]).clamp(0.0, 1.0) * 255.0).round() as u32;
                let a = (texel[3].clamp(0.0, 1.0) * 255.0).round() as u32;
                out.push((a << 24) | (r << 16) | (g << 8) | b);
            }
        }
        out
    };
    let _ = cfg;
    if let Ok(mut buffer) = surface.buffer_mut() {
        buffer.copy_from_slice(&pixels_to_copy);
        if damage.is_empty() {
            let _ = buffer.present();
        } else {
            let rects: Vec<softbuffer::Rect> = damage
                .iter()
                .filter_map(|r| {
                    Some(softbuffer::Rect {
                        x: r.x,
                        y: r.y,
                        width: std::num::NonZeroU32::new(r.w)?,
                        height: std::num::NonZeroU32::new(r.h)?,
                    })
                })
                .collect();
            if rects.is_empty() {
                let _ = buffer.present();
            } else {
                let _ = buffer.present_with_damage(&rects);
            }
        }
    }
}

