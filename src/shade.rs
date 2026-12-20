use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};

use naga::ir::{Binding, BuiltIn, Interpolation};
use wgpu::custom::*;

use crate::interp::*;
use crate::raster::{
    DrawCtx, ScreenVert, TargetInfo, build_io, extract_io, make_shared, val_to_vec4,
};
use crate::texture as tex;
use crate::types::*;

fn find_interp(
    module: &naga::Module,
    ty: naga::Handle<naga::ir::Type>,
    binding: Option<&Binding>,
    location: u32,
) -> Option<Interpolation> {
    if let Some(Binding::Location {
        location: l,
        interpolation,
        ..
    }) = binding
    {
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

fn fragment_interpolation(
    module: &naga::Module,
    entry: &naga::ir::EntryPoint,
    location: u32,
) -> Option<Interpolation> {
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
    let area = (verts[1].x - verts[0].x) * (verts[2].y - verts[1].y)
        - (verts[1].y - verts[0].y) * (verts[2].x - verts[1].x);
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
            || matches!(
                va,
                Val::I32(_) | Val::U32(_) | Val::I64(_) | Val::U64(_) | Val::Bool(_)
            );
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
    varyings
        .iter()
        .find(|(l, _)| *l == location)
        .map(|(_, v)| v)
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
    (
        bary[0] * verts[0].x + bary[1] * verts[1].x + bary[2] * verts[2].x,
        bary[0] * verts[0].y + bary[1] * verts[1].y + bary[2] * verts[2].y,
        depth,
        den,
    )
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
    Tile(std::sync::Arc<NeighbourValues>),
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
    Some(FragSetup {
        fmodule,
        fentry_idx: idx,
        fentry: entry,
        shared,
    })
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
        (Val::Vec(x), Val::Vec(y))
        | (Val::Arr(x), Val::Arr(y))
        | (Val::Struct(x), Val::Struct(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| val_eq(p, q))
        }
        (Val::Mat { elems: x, .. }, Val::Mat { elems: y, .. }) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| val_eq(p, q))
        }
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
                (
                    Val::Vec(b) | Val::Arr(b) | Val::Struct(b),
                    Val::Vec(c) | Val::Arr(c) | Val::Struct(c),
                ) => (b, c),
                _ => (elems, elems),
            };
            let mut pos = 0usize;
            for (i, x) in elems.iter().enumerate() {
                let y = eb.get(i).unwrap_or(x);
                let z = ec.get(i).unwrap_or(x);
                pos += write_interp_slots_inner(
                    &mut dst[pos..],
                    x,
                    y,
                    z,
                    bary,
                    inv_ws,
                    perspective,
                    is_flat,
                    den,
                );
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
                pos += write_interp_slots_inner(
                    &mut dst[pos..],
                    x,
                    y,
                    z,
                    bary,
                    inv_ws,
                    perspective,
                    is_flat,
                    den,
                );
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
                            let num = bary[0] * x * inv_ws[0]
                                + bary[1] * y * inv_ws[1]
                                + bary[2] * z * inv_ws[2];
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
                    _ => val_slot(&crate::raster::interp3(
                        va,
                        vb,
                        vc,
                        bary,
                        inv_ws,
                        perspective,
                    )),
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
            Binding::BuiltIn(BuiltIn::Barycentric { perspective }) => Some(if *perspective {
                self.bary_persp
            } else {
                self.bary_plain
            }),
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

pub(crate) fn build_packet_template(
    ctx: &DrawCtx,
    setup: &FragSetup,
    verts: &[ScreenVert; 3],
    prim_index: u32,
    front_facing: bool,
) -> Option<PacketTemplate> {
    let jit = ctx.frag.jit.as_ref()?;
    if ctx.frag.packet_ops.is_empty() {
        return None;
    }
    let mut words = vec![0u64; jit.total_in_slots()];
    let mut constant_end: Vec<usize> = Vec::with_capacity(ctx.frag.packet_ops.len());
    let area = (verts[1].x - verts[0].x) * (verts[2].y - verts[0].y)
        - (verts[1].y - verts[0].y) * (verts[2].x - verts[0].x);
    build_jit_packet(
        ctx,
        setup,
        verts,
        [1.0, 0.0, 0.0],
        &verts[0],
        0,
        0,
        prim_index,
        front_facing,
        area.abs() < 1e-12,
        &mut words,
        None,
        Some(&mut constant_end),
        false,
    );
    if constant_end.len() != ctx.frag.packet_ops.len() {
        return None;
    }
    Some(PacketTemplate {
        words,
        constant_end,
    })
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
    build_jit_packet_with(
        ctx,
        setup,
        verts,
        bary,
        centre,
        px,
        py,
        prim_index,
        front_facing,
        packet,
        degenerate,
        template,
        record,
        capture_only,
    );
    if template.is_none() {
        if let Some(jit) = &ctx.frag.jit {
            jit.write_uniform_snapshot(
                packet,
                ctx.frag.uniform_snapshot.0,
                &ctx.frag.uniform_snapshot.1,
            );
            jit.write_handles(packet, &ctx.frag.handle_ptrs);
            jit.write_storage_pointers(packet, &ctx.frag.storage_ptrs);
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
        [
            (px as f32 + 0.5).to_bits() as u64,
            (py as f32 + 0.5).to_bits() as u64,
            centre.depth01.to_bits() as u64,
            centre.inv_w.to_bits() as u64,
        ]
    } else {
        [0; 4]
    };
    let bary_persp: [u64; 3] = if used & 32 != 0 {
        let bary_den =
            bary[0] * verts[0].inv_w + bary[1] * verts[1].inv_w + bary[2] * verts[2].inv_w;
        if bary_den != 0.0 {
            [
                (bary[0] * verts[0].inv_w / bary_den).to_bits() as u64,
                (bary[1] * verts[1].inv_w / bary_den).to_bits() as u64,
                (bary[2] * verts[2].inv_w / bary_den).to_bits() as u64,
            ]
        } else {
            [
                bary[0].to_bits() as u64,
                bary[1].to_bits() as u64,
                bary[2].to_bits() as u64,
            ]
        }
    } else {
        [0; 3]
    };
    let bary_plain: [u64; 3] = if used & 64 != 0 {
        [
            bary[0].to_bits() as u64,
            bary[1].to_bits() as u64,
            bary[2].to_bits() as u64,
        ]
    } else {
        [0; 3]
    };
    let front_slot: [u64; 1] = [if used & 2 != 0 {
        front_facing as u64
    } else {
        0
    }];
    let prim_slot: [u64; 1] = [if used & 4 != 0 { prim_index as u64 } else { 0 }];
    let zero_slot: [u64; 1] = [0];
    let mask_slot: [u64; 1] = [if used & 16 != 0 { u32::MAX as u64 } else { 0 }];
    let point_slot: [u64; 2] = if used & 128 != 0 {
        [0.5f32.to_bits() as u64, 0.5f32.to_bits() as u64]
    } else {
        [0; 2]
    };
    let local_id_slot: [u64; 3] = if used & 256 != 0 {
        [(px % 2) as u64, (py % 2) as u64, 0]
    } else {
        [0; 3]
    };
    let local_idx_slot: [u64; 1] = [if used & 512 != 0 {
        ((py % 2) * 2 + (px % 2)) as u64
    } else {
        0
    }];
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
                let idx = actx.verts[0]
                    .clip
                    .varyings
                    .iter()
                    .position(|(l, _)| l == location);
                if let Some(va) = idx.map(|i| &actx.verts[0].clip.varyings[i].1) {
                    let vb = varying_at(&actx.verts[1], idx, *location)
                        .unwrap_or_else(|| actx.verts[1].clip.varying_get(*location).unwrap_or(va));
                    let vc = varying_at(&actx.verts[2], idx, *location)
                        .unwrap_or_else(|| actx.verts[2].clip.varying_get(*location).unwrap_or(va));
                    let interpolation = crate::raster::interp_at(actx.interp_map, *location);
                    let is_flat = actx.degenerate
                        || matches!(interpolation, Some(Interpolation::Flat))
                        || matches!(
                            va,
                            Val::I32(_) | Val::U32(_) | Val::I64(_) | Val::U64(_) | Val::Bool(_)
                        );
                    let perspective = !matches!(interpolation, Some(Interpolation::Linear));
                    let written = write_interp_slots(
                        &mut packet[*pos..],
                        va,
                        vb,
                        vc,
                        actx.bary,
                        actx.inv_ws,
                        perspective,
                        is_flat,
                    );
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
        for (arg, ajt) in setup
            .fentry
            .function
            .arguments
            .iter()
            .zip(jit.arg_tys().iter())
        {
            write_ty(
                &setup.fmodule,
                arg.ty,
                ajt,
                arg.binding.as_ref(),
                packet,
                &mut pos,
                &actx,
            );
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
            crate::raster::PacketOp::Varying {
                location,
                perspective,
                flat_interp,
                lanes,
            } => {
                if capture_only
                    && !ctx.frag.capture_locations.is_empty()
                    && !ctx.frag.capture_locations.contains(&location)
                {
                    packet[pos..pos + lanes].fill(0);
                    pos += lanes;
                } else {
                    let idx = verts[0]
                        .clip
                        .varyings
                        .iter()
                        .position(|(l, _)| *l == location);
                    if let Some(va) = idx.map(|i| &verts[0].clip.varyings[i].1) {
                        let vb = varying_at(&verts[1], idx, location)
                            .unwrap_or_else(|| verts[1].clip.varying_get(location).unwrap_or(va));
                        let vc = varying_at(&verts[2], idx, location)
                            .unwrap_or_else(|| verts[2].clip.varying_get(location).unwrap_or(va));
                        let is_flat = degenerate
                            || flat_interp
                            || matches!(
                                va,
                                Val::I32(_)
                                    | Val::U32(_)
                                    | Val::I64(_)
                                    | Val::U64(_)
                                    | Val::Bool(_)
                            );
                        let written = write_interp_slots(
                            &mut packet[pos..],
                            va,
                            vb,
                            vc,
                            bary,
                            actx.inv_ws,
                            perspective,
                            is_flat,
                        );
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
                if matches!(
                    kind,
                    crate::raster::BuiltinSlot::Front
                        | crate::raster::BuiltinSlot::Prim
                        | crate::raster::BuiltinSlot::Zero
                        | crate::raster::BuiltinSlot::Mask
                        | crate::raster::BuiltinSlot::Point
                ) {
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
        let a = (verts[1].x - verts[0].x) * (verts[2].y - verts[0].y)
            - (verts[1].y - verts[0].y) * (verts[2].x - verts[0].x);
        a.abs()
    };
    let jit_compatible = ctx.frag.jit.is_some()
        && (matches!(mode, ExecMode::CaptureOnly | ExecMode::Tile(_)) || !ctx.frag.has_deriv);
    let varyings: Vec<(u32, Val)> = if jit_compatible {
        Vec::new()
    } else if area_for_interp < 1e-12 {
        verts[0]
            .clip
            .varyings
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect()
    } else {
        interp_varyings(&ctx.frag.interp, verts, bary)
    };
    let build_args = |pxc: u32,
                      pyc: u32,
                      interp: &[(u32, Val)],
                      depth_at: f32,
                      invw_at: f32,
                      bary_at_p: [f32; 3]|
     -> Vec<Val> {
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
                    let den = bary_at_p[0] * verts[0].inv_w
                        + bary_at_p[1] * verts[1].inv_w
                        + bary_at_p[2] * verts[2].inv_w;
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
                Binding::BuiltIn(BuiltIn::PointCoord) => {
                    Some(Val::Vec(vec![Val::F32(0.5), Val::F32(0.5)]))
                }
                Binding::BuiltIn(BuiltIn::LocalInvocationId) => Some(Val::Vec(vec![
                    Val::U32(pxc % 2),
                    Val::U32(pyc % 2),
                    Val::U32(0),
                ])),
                Binding::BuiltIn(BuiltIn::LocalInvocationIndex) => {
                    Some(Val::U32((pyc % 2) * 2 + (pxc % 2)))
                }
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
            build_jit_packet(
                ctx,
                setup,
                verts,
                bary,
                centre,
                px,
                py,
                prim_index,
                front_facing,
                area_for_interp < 1e-12,
                inp,
                template,
                None,
                matches!(mode, ExecMode::CaptureOnly),
            );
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
                let killed = jit.run_jit(inp, outp);
                jit.write_back_storage(fmodule, &setup.shared.bindings, inp);
                killed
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
    if matches!(mode, ExecMode::Legacy)
        && ctx.frag.jit.is_some()
        && ctx.frag.has_deriv
        && area_for_interp >= 1e-12
        && ctx.frag.tile_ok
    {
        let mut outside: Vec<((i64, i64), std::sync::Arc<Vec<(CaptureKey, Val)>>)> = Vec::new();
        let x_map = capture_only_map(
            ctx,
            setup,
            verts,
            px as i64 + 1,
            py as i64,
            prim_index,
            front_facing,
            template,
            &mut outside,
        );
        let y_map = capture_only_map(
            ctx,
            setup,
            verts,
            px as i64,
            py as i64 + 1,
            prim_index,
            front_facing,
            template,
            &mut outside,
        );
        let values = std::sync::Arc::new(NeighbourValues {
            x: Some(x_map),
            y: Some(y_map),
        });
        return execute_fragment(
            ctx,
            setup,
            verts,
            bary,
            centre,
            px,
            py,
            prim_index,
            front_facing,
            &ExecMode::Tile(values),
            template,
        );
    }
    let jit_attempt: Option<(Option<Val>, bool, Vec<(CaptureKey, Val)>)> = None;
    let legacy_neighbour = if jit_attempt.is_none()
        && matches!(mode, ExecMode::Legacy)
        && ctx.frag.has_deriv
        && area_for_interp >= 1e-12
    {
        let (bary_x, _) = bary_at(verts, px as f32 + 1.5, py as f32 + 0.5);
        let (bary_y, _) = bary_at(verts, px as f32 + 0.5, py as f32 + 1.5);
        let interp_x = interp_varyings(&ctx.frag.interp, verts, bary_x);
        let interp_y = interp_varyings(&ctx.frag.interp, verts, bary_y);
        let (_, _, depth_x, invw_x) = centre_at(verts, bary_x);
        let (_, _, depth_y, invw_y) = centre_at(verts, bary_y);
        let args_x = build_args(px + 1, py, &interp_x, depth_x, invw_x, bary_x);
        let args_y = build_args(px, py + 1, &interp_y, depth_y, invw_y, bary_y);
        Some(Arc::new(Neighbour::new(
            setup.shared.clone(),
            fentry_idx,
            0,
            args_x,
            args_y,
        )))
    } else {
        None
    };
    let args = if jit_attempt.is_some() {
        Vec::new()
    } else {
        build_args(px, py, &varyings, centre.depth01, centre.inv_w, bary)
    };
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
            runner.barrier = None;
            runner.subgroup_barrier = None;
            runner.subgroup_exchange = None;
            runner.subgroup_lane = 0;
            runner.subgroup_size = 32;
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
            runner.barrier = None;
            runner.subgroup_barrier = None;
            runner.subgroup_exchange = None;
            runner.subgroup_lane = 0;
            runner.subgroup_size = 32;
            runner.reset();
            (result, killed, captures)
        }),
    };
    if killed {
        return FragOutcome {
            killed: true,
            failed: false,
            colors: Vec::new(),
            second: Vec::new(),
            frag_depth: None,
            captures,
        };
    }
    let Some(result_val) = result else {
        return FragOutcome {
            killed: false,
            failed: true,
            colors: Vec::new(),
            second: Vec::new(),
            frag_depth: None,
            captures,
        };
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
            Binding::Location {
                location,
                blend_src,
                ..
            } => {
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
    FragOutcome {
        killed: false,
        failed: false,
        colors,
        second,
        frag_depth,
        captures,
    }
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
    let Some(frag) = &pipeline.fragment else {
        return;
    };
    let depth_state = pipeline.depth_stencil.as_ref();
    let depth_value = outcome.frag_depth.unwrap_or(depth_fallback);
    let passed = if let Some(dt) = depth_target {
        depth_stencil_test(
            pipeline,
            depth_state,
            dt,
            px,
            py,
            depth_value,
            front_facing,
            ctx.stencil_reference,
            verts,
            bias,
        )
    } else {
        true
    };
    if !passed {
        return;
    }
    occlusion_counter.fetch_add(1, Ordering::Relaxed);
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let Some(state_opt) = frag.targets.get(i) else {
            continue;
        };
        let Some(target_state) = state_opt else {
            continue;
        };
        let Some(color) = outcome
            .colors
            .iter()
            .find(|(l, _)| *l == i as u32)
            .map(|(_, c)| c)
        else {
            continue;
        };
        blend_write(
            target,
            target_state,
            *color,
            outcome
                .second
                .iter()
                .find(|(l, _)| *l == i as u32)
                .map(|(_, c)| *c),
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
    shape: Option<&ShapeParams>,
) {
    let scissor = ctx.scissor;
    if px < scissor.0
        || py < scissor.1
        || px >= scissor.0 + scissor.2
        || py >= scissor.1 + scissor.3
    {
        return;
    }
    let pipeline = &ctx.pipeline;
    let depth_state = pipeline.depth_stencil.as_ref();
    if pipeline.fragment.is_none() {
        let passed = if let Some(dt) = depth_target {
            depth_stencil_test(
                pipeline,
                depth_state,
                dt,
                px,
                py,
                centre.depth01,
                front_facing,
                ctx.stencil_reference,
                verts,
                bias,
            )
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
    if let Some(sp) = shape {
        let outcome = shape_outcome(sp, verts, bary, px, py);
        write_fragment(
            ctx,
            verts,
            &outcome,
            px,
            py,
            centre.depth01,
            front_facing,
            targets,
            depth_target,
            occlusion_counter,
            bias,
        );
        return;
    }
    let Some(setup) = frag_setup(ctx) else { return };
    let outcome = execute_fragment(
        ctx,
        &setup,
        verts,
        bary,
        centre,
        px,
        py,
        prim_index,
        front_facing,
        &ExecMode::Legacy,
        template,
    );
    write_fragment(
        ctx,
        verts,
        &outcome,
        px,
        py,
        centre.depth01,
        front_facing,
        targets,
        depth_target,
        occlusion_counter,
        bias,
    );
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
    outside: &mut Vec<((i64, i64), std::sync::Arc<Vec<(CaptureKey, Val)>>)>,
) -> std::sync::Arc<Vec<(CaptureKey, Val)>> {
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
        clip: crate::raster::ClipVert {
            pos: verts[0].clip.pos,
            varyings: crate::raster::empty_varyings(),
        },
    };
    let outcome = execute_fragment(
        ctx,
        setup,
        verts,
        bary,
        &centre,
        px.max(0) as u32,
        py.max(0) as u32,
        prim_index,
        front_facing,
        &ExecMode::CaptureOnly,
        template,
    );
    let map = std::sync::Arc::new(outcome.captures);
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
    let area = (verts[1].x - verts[0].x) * (verts[2].y - verts[0].y)
        - (verts[1].y - verts[0].y) * (verts[2].x - verts[0].x);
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
                    batch_in[uniform_first * 4 + px * uniform_words + (slot - uniform_first)] =
                        scalar_packets[px * in_slots + slot];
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
            build_jit_packet(
                ctx,
                setup,
                verts,
                pix.bary,
                &pix.centre,
                pix.px,
                pix.py,
                prim_index,
                front_facing,
                degenerate,
                packet,
                None,
                None,
                false,
            );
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
                scalar_jit.fills_deriv_packets(
                    &mut scalar_packets[i * in_slots..(i + 1) * in_slots],
                    None,
                );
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
        std::array::from_fn(|_| crate::jit::JitOutcome {
            killed: false,
            colors: Vec::new(),
            second: Vec::new(),
            frag_depth: None,
            captures: Vec::new(),
        })
    };
    let mut outside_coords: [(i64, i64); 4] = [(0, 0); 4];
    let mut outside_count = 0usize;
    let mut outside_decoded: Option<[crate::jit::JitOutcome; 4]> = None;
    if has_deriv && batch_jit.has_batch_capture() {
        for pix in pixels.iter().flatten() {
            for (nx, ny) in [
                (pix.px as i64 + 1, pix.py as i64),
                (pix.px as i64, pix.py as i64 + 1),
            ] {
                let inside = pixels
                    .iter()
                    .flatten()
                    .any(|pp| pp.px as i64 == nx && pp.py as i64 == ny);
                if !inside
                    && !outside_coords[..outside_count].contains(&(nx, ny))
                    && outside_count < 4
                {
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
                    clip: crate::raster::ClipVert {
                        pos: verts[0].clip.pos,
                        varyings: crate::raster::empty_varyings(),
                    },
                };
                build_jit_packet(
                    ctx,
                    setup,
                    verts,
                    bary,
                    &centre,
                    nx.max(0) as u32,
                    ny.max(0) as u32,
                    prim_index,
                    front_facing,
                    degenerate,
                    packet,
                    None,
                    None,
                    true,
                );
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
    let mut neighbourhoods_src: [(CapSrc, CapSrc); 4] =
        std::array::from_fn(|_| (CapSrc::Pass1(0), CapSrc::Pass1(0)));
    let mut fallback_coords: Vec<(i64, i64)> = Vec::new();
    if has_deriv {
        for (i, pix) in pixels.iter().flatten().enumerate() {
            let mut resolve_src =
                |nx: i64, ny: i64, fallback_coords: &mut Vec<(i64, i64)>| -> CapSrc {
                    if let Some(j) = pixels
                        .iter()
                        .flatten()
                        .position(|pp| pp.px as i64 == nx && pp.py as i64 == ny)
                    {
                        CapSrc::Pass1(j)
                    } else if outside_decoded.is_some() {
                        if let Some(l) = outside_coords[..outside_count]
                            .iter()
                            .position(|c| *c == (nx, ny))
                        {
                            CapSrc::Outside(l)
                        } else if let Some(k) = fallback_coords.iter().position(|c| *c == (nx, ny))
                        {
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
    let mut fallback_owned: Vec<Option<std::sync::Arc<Vec<(CaptureKey, Val)>>>> =
        vec![None; fallback_coords.len()];
    if !fallback_coords.is_empty() {
        let mut outside_cache: Vec<((i64, i64), std::sync::Arc<Vec<(CaptureKey, Val)>>)> =
            Vec::new();
        for (k, &(nx, ny)) in fallback_coords.iter().enumerate() {
            fallback_owned[k] = Some(capture_only_map(
                ctx,
                setup,
                verts,
                nx,
                ny,
                prim_index,
                front_facing,
                template,
                &mut outside_cache,
            ));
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
                scalar_jit.fills_deriv_packets(
                    &mut scalar_packets[i * in_slots..(i + 1) * in_slots],
                    Some((*xm, *ym)),
                );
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
    shape: Option<&ShapeParams>,
) -> [Option<FragOutcome>; 4] {
    if let Some(sp) = shape {
        let mut outcomes: [Option<FragOutcome>; 4] = [None, None, None, None];
        for (i, pix) in pixels.iter().enumerate() {
            if let Some(pix) = pix {
                outcomes[i] = Some(shape_outcome(sp, verts, pix.bary, pix.px, pix.py));
            }
        }
        return outcomes;
    }
    if ctx.frag.batch_jit.is_some() && pixels.iter().all(|p| p.is_some()) {
        if let Some(outcomes) = execute_tile_batch(
            ctx,
            setup,
            verts,
            pixels,
            prim_index,
            front_facing,
            template,
        ) {
            return outcomes;
        }
    }
    let mut outcomes: [Option<FragOutcome>; 4] = [None, None, None, None];
    let mut caps: [Option<std::sync::Arc<Vec<(CaptureKey, Val)>>>; 4] = [None, None, None, None];
    let mut outside: Vec<((i64, i64), std::sync::Arc<Vec<(CaptureKey, Val)>>)> = Vec::new();
    for idx in [3usize, 1, 2, 0] {
        let Some(pix) = pixels[idx].as_ref() else {
            continue;
        };
        let (dx, dy): (i64, i64) = [(0, 0), (1, 0), (0, 1), (1, 1)][idx];
        let resolve = |mate_dx: i64,
                       mate_dy: i64,
                       outside: &mut Vec<((i64, i64), std::sync::Arc<Vec<(CaptureKey, Val)>>)>|
         -> std::sync::Arc<Vec<(CaptureKey, Val)>> {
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
            capture_only_map(
                ctx,
                setup,
                verts,
                mx,
                my,
                prim_index,
                front_facing,
                template,
                outside,
            )
        };
        let x_map = resolve(dx + 1, dy, &mut outside);
        let y_map = resolve(dx, dy + 1, &mut outside);
        let values = std::sync::Arc::new(NeighbourValues {
            x: Some(x_map),
            y: Some(y_map),
        });
        let mut outcome = execute_fragment(
            ctx,
            setup,
            verts,
            pix.bary,
            &pix.centre,
            pix.px,
            pix.py,
            prim_index,
            front_facing,
            &ExecMode::Tile(values),
            template,
        );
        if idx != 0 {
            caps[idx] = Some(std::sync::Arc::new(std::mem::take(&mut outcome.captures)));
        }
        outcomes[idx] = Some(outcome);
    }
    outcomes
}

pub(crate) fn kernel_row_ok(
    ctx: &DrawCtx,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
) -> bool {
    if let (Some(dt), Some(ds)) = (depth_target, ctx.pipeline.depth_stencil.as_ref()) {
        if !matches!(ds.depth_compare, None | Some(wgpu::CompareFunction::Always)) {
            return false;
        }
        if ds.depth_write_enabled.unwrap_or(false) {
            return false;
        }
        if tex::is_stencil(dt.tex.format)
            && !matches!(
                dt.tex.format,
                wgpu::TextureFormat::Stencil8
                    | wgpu::TextureFormat::Depth32FloatStencil8
                    | wgpu::TextureFormat::Depth24PlusStencil8
            )
        {
            return false;
        }
    }
    let Some(frag) = &ctx.pipeline.fragment else {
        return false;
    };
    // The row kernel writes a single color target, so multi-target draws must
    // take the per-pixel path.
    let mut written = 0usize;
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let Some(ts) = frag.targets.get(i).and_then(|s| s.as_ref()) else {
            continue;
        };
        if ts.write_mask == wgpu::ColorWrites::empty() {
            continue;
        }
        if ts.write_mask != wgpu::ColorWrites::ALL {
            return false;
        }
        if !matches!(
            target.tex.format,
            wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            return false;
        }
        if let Some(b) = &ts.blend {
            let over = b.color.src_factor == wgpu::BlendFactor::One
                && b.color.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && b.color.operation == wgpu::BlendOperation::Add
                && b.alpha.src_factor == wgpu::BlendFactor::One
                && b.alpha.dst_factor == wgpu::BlendFactor::OneMinusSrcAlpha
                && b.alpha.operation == wgpu::BlendOperation::Add;
            let plus = b.color.src_factor == wgpu::BlendFactor::One
                && b.color.dst_factor == wgpu::BlendFactor::One
                && b.color.operation == wgpu::BlendOperation::Add
                && b.alpha.src_factor == wgpu::BlendFactor::One
                && b.alpha.dst_factor == wgpu::BlendFactor::One
                && b.alpha.operation == wgpu::BlendOperation::Add;
            if !over && !plus {
                return false;
            }
        }
        written += 1;
    }
    written <= 1
}

fn stencil_op_result(op: wgpu::StencilOperation, stored: u32, reference: u32) -> u32 {
    use wgpu::StencilOperation::*;
    match op {
        Keep => stored,
        Zero => 0,
        Replace => reference,
        IncrementWrap => stored.wrapping_add(1) & 0xff,
        DecrementWrap => stored.wrapping_sub(1) & 0xff,
        IncrementClamp => (stored + 1).min(0xff),
        DecrementClamp => stored.saturating_sub(1),
        Invert => (!stored) & 0xff,
    }
}

thread_local! {
    static ROW_OUTCOMES: std::cell::RefCell<Vec<Option<(bool, bool, [f32; 4])>>> = const { std::cell::RefCell::new(Vec::new()) };
    static ROW_MASK: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shade_kernel_row(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    params: &ShapeParams,
    inv_area: f32,
    py: u32,
    x0_in: u32,
    x1_in: u32,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occlusion_counter: &Arc<AtomicU64>,
    front_facing: bool,
) {
    let scissor = ctx.scissor;
    let x0 = x0_in.max(scissor.0);
    let x1 = x1_in.min(scissor.0 + scissor.2);
    if py < scissor.1 || py >= scissor.1 + scissor.3 || x1 <= x0 {
        return;
    }
    let len = (x1 - x0) as usize;
    let mut outcomes: Vec<Option<(bool, bool, [f32; 4])>> =
        ROW_OUTCOMES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    outcomes.clear();
    let mut idx = 0usize;
    while idx < len {
        if params.kind == SHAPE_BORDER && idx + 4 <= len {
            let block = shape_border_block(params, verts, inv_area, py, x0 + idx as u32);
            outcomes.extend(block);
            idx += 4;
            continue;
        }
        let px = x0 + idx as u32;
        let bary = crate::raster::bary_at_pixel(verts, inv_area, px as i32, py as i32);
        if bary.iter().any(|l| *l < 0.0) {
            outcomes.push(None);
        } else {
            outcomes.push(Some(shape_compute(params, verts, bary, px, py)));
        }
        idx += 1;
    }
    let mut mask = ROW_MASK.with(|c| std::mem::take(&mut *c.borrow_mut()));
    mask.clear();
    mask.resize(len, false);
    let ds = ctx.pipeline.depth_stencil.as_ref();
    let stencil_needed =
        matches!((depth_target, ds), (Some(dt), Some(_)) if tex::is_stencil(dt.tex.format));
    if stencil_needed {
        let dt = depth_target.unwrap();
        let ds = ds.unwrap();
        let face = if front_facing {
            &ds.stencil.front
        } else {
            &ds.stencil.back
        };
        let (stride, soff) = match dt.tex.format {
            wgpu::TextureFormat::Stencil8 => (1usize, 0usize),
            wgpu::TextureFormat::Depth32FloatStencil8 => (8, 4),
            _ => (4, 0),
        };
        let read_mask = ds.stencil.read_mask;
        let write_mask = ds.stencil.write_mask;
        let refr = ctx.stencil_reference;
        with_texel_segment(dt, x0, x1, py, |seg| {
            for (idx, outcome) in outcomes.iter().enumerate() {
                let Some(o) = outcome else { continue };
                if o.0 || o.1 {
                    continue;
                }
                let base = idx * stride + soff;
                if base >= seg.len() {
                    continue;
                }
                let stored = seg[base] as u32;
                if !compare_fn(
                    face.compare,
                    (stored & read_mask) as f32,
                    (refr & read_mask) as f32,
                ) {
                    if face.fail_op != wgpu::StencilOperation::Keep {
                        let result = stencil_op_result(face.fail_op, stored, refr);
                        seg[base] = ((stored & !write_mask) | (result & write_mask)) as u8;
                    }
                    continue;
                }
                if face.pass_op != wgpu::StencilOperation::Keep {
                    let result = stencil_op_result(face.pass_op, stored, refr);
                    seg[base] = ((stored & !write_mask) | (result & write_mask)) as u8;
                }
                mask[idx] = true;
            }
        });
    } else {
        for (idx, outcome) in outcomes.iter().enumerate() {
            if let Some(o) = outcome {
                if !o.0 && !o.1 {
                    mask[idx] = true;
                }
            }
        }
    }
    occlusion_counter.fetch_add(
        mask.iter().filter(|m| **m).count() as u64,
        Ordering::Relaxed,
    );
    let Some(frag) = &ctx.pipeline.fragment else {
        ROW_OUTCOMES.with(|c| *c.borrow_mut() = outcomes);
        ROW_MASK.with(|c| *c.borrow_mut() = mask);
        return;
    };
    let table = srgb_byte_table();
    let atable = alpha_byte_table();
    let enc_lin = |x: f32| (tex::linear_to_srgb(x).clamp(0.0, 1.0) * 255.0).round() as u8;
    let enca = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let Some(ts) = frag.targets.get(i).and_then(|s| s.as_ref()) else {
            continue;
        };
        if ts.write_mask == wgpu::ColorWrites::empty() {
            continue;
        }
        let bgra = target.tex.format == wgpu::TextureFormat::Bgra8UnormSrgb;
        let mode = match &ts.blend {
            None => 0u8,
            Some(b) if b.color.dst_factor == wgpu::BlendFactor::One => 2u8,
            Some(_) => 1u8,
        };
        with_texel_segment(target, x0, x1, py, |seg| {
            for (idx, chunk) in seg.chunks_exact_mut(4).enumerate() {
                if !mask[idx] {
                    continue;
                }
                let Some(o) = &outcomes[idx] else { continue };
                if i != 0 {
                    continue;
                }
                let color = o.2;
                if mode == 0 {
                    if bgra {
                        chunk[0] = enc_lin(color[2]);
                        chunk[1] = enc_lin(color[1]);
                        chunk[2] = enc_lin(color[0]);
                    } else {
                        chunk[0] = enc_lin(color[0]);
                        chunk[1] = enc_lin(color[1]);
                        chunk[2] = enc_lin(color[2]);
                    }
                    chunk[3] = enca(color[3]);
                    continue;
                }
                let (dr, dg, db, da) = if bgra {
                    (
                        table[chunk[2] as usize],
                        table[chunk[1] as usize],
                        table[chunk[0] as usize],
                        atable[chunk[3] as usize],
                    )
                } else {
                    (
                        table[chunk[0] as usize],
                        table[chunk[1] as usize],
                        table[chunk[2] as usize],
                        atable[chunk[3] as usize],
                    )
                };
                let (or_, og, ob, oa) = if mode == 1 {
                    let ia = 1.0 - color[3];
                    (
                        color[0] + dr * ia,
                        color[1] + dg * ia,
                        color[2] + db * ia,
                        color[3] + da * ia,
                    )
                } else {
                    (color[0] + dr, color[1] + dg, color[2] + db, color[3] + da)
                };
                if bgra {
                    chunk[0] = enc_lin(ob);
                    chunk[1] = enc_lin(og);
                    chunk[2] = enc_lin(or_);
                } else {
                    chunk[0] = enc_lin(or_);
                    chunk[1] = enc_lin(og);
                    chunk[2] = enc_lin(ob);
                }
                chunk[3] = enca(oa);
            }
        });
    }
    ROW_OUTCOMES.with(|c| *c.borrow_mut() = outcomes);
    ROW_MASK.with(|c| *c.borrow_mut() = mask);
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
    shape: Option<&ShapeParams>,
) {
    let Some(setup) = frag_setup(ctx) else { return };
    let outcomes = execute_tile(
        ctx,
        &setup,
        verts,
        &pixels,
        prim_index,
        front_facing,
        template,
        shape,
    );
    for idx in 0..4 {
        let Some(pix) = pixels[idx].as_ref() else {
            continue;
        };
        if let Some(outcome) = outcomes[idx].as_ref() {
            write_fragment(
                ctx,
                verts,
                outcome,
                pix.px,
                pix.py,
                pix.centre.depth01,
                front_facing,
                targets,
                depth_target,
                occlusion_counter,
                bias,
            );
        }
    }
}

pub(crate) const SHAPE_RECT: u8 = 1;
pub(crate) const SHAPE_BORDER: u8 = 2;
pub(crate) const SHAPE_ELLIPSE: u8 = 3;
pub(crate) const SHAPE_ELLIPSE_BORDER: u8 = 4;
pub(crate) const SHAPE_CLIP: u8 = 5;
pub(crate) const SHAPE_TEXT: u8 = 6;
pub(crate) const SHAPE_TEXT_COLOR: u8 = 7;
pub(crate) const SHAPE_DISPLAY: u8 = 8;
pub(crate) const SHAPE_DISPLAY_PASS: u8 = 9;

pub(crate) struct ShapeParams {
    pub(crate) kind: u8,
    color0: [f32; 4],
    color1: [f32; 4],
    xywh: [f32; 4],
    radii: [f32; 4],
    fwd: [f32; 4],
    grad: [f32; 4],
    pos_ndc: [[f32; 2]; 3],
    quads_inv_ws: [f32; 3],
    inv_ws_one: bool,
    bary_area: f32,
    bits: u32,
    stroke: f32,
    dash: [f32; 2],
    ndc_to_px: [f32; 2],
    stops: Option<Arc<TextureViewInner>>,
    uv_rect: [f32; 4],
    glyph_view: Option<Arc<TextureViewInner>>,
    glyph_sampler: Option<Arc<SamplerInner>>,
    half_px: [f32; 2],
    scale_px: [f32; 2],
    radii_c: [f32; 4],
    half_inner: [f32; 2],
    r_inner: [f32; 4],
    stroke_c: f32,
    dash_lt: f32,
    dash_arc_tr: f32,
    dash_lr: f32,
    dash_arc_br: f32,
    dash_lb: f32,
    dash_arc_bl: f32,
    dash_ll: f32,
    dash_r: [f32; 4],
    text_gamma: f32,
    text_det: f32,
    an_ok: bool,
    an_ux: f64,
    an_uy: f64,
    an_u0: f64,
    an_vx: f64,
    an_vy: f64,
    an_v0: f64,
    an_w: f64,
}

fn shape_loc<'a>(v: &'a ScreenVert, loc: u32) -> Option<&'a Val> {
    v.clip
        .varyings
        .iter()
        .find(|(l, _)| *l == loc)
        .map(|(_, x)| x)
}

fn shape_v<const N: usize>(v: &Val) -> Option<[f32; N]> {
    let s = v.flat_scalars();
    if s.len() != N {
        return None;
    }
    let mut out = [0.0f32; N];
    for (i, x) in s.iter().enumerate() {
        out[i] = x.as_f32();
    }
    Some(out)
}

#[allow(clippy::approx_constant)]
pub(crate) fn build_shape_params(ctx: &DrawCtx, verts: &[ScreenVert; 3]) -> Option<ShapeParams> {
    let kind = ctx.frag.shape_kind;
    if kind == 0 || ctx.frag.failed {
        return None;
    }
    let (pos_loc, bits_loc) = match kind {
        SHAPE_RECT => (6u32, 7u32),
        SHAPE_BORDER => (6u32, 8u32),
        SHAPE_ELLIPSE | SHAPE_ELLIPSE_BORDER => (5u32, 6u32),
        SHAPE_CLIP => (2u32, u32::MAX),
        SHAPE_TEXT | SHAPE_TEXT_COLOR => (4u32, u32::MAX),
        SHAPE_DISPLAY | SHAPE_DISPLAY_PASS => (0u32, u32::MAX),
        _ => return None,
    };
    if matches!(
        crate::raster::interp_at(&ctx.frag.interp, pos_loc),
        Some(Interpolation::Linear)
    ) {
        return None;
    }
    let eq_all = |loc: u32| -> Option<&Val> {
        let a = shape_loc(&verts[0], loc)?;
        if !val_eq(a, shape_loc(&verts[1], loc)?) || !val_eq(a, shape_loc(&verts[2], loc)?) {
            return None;
        }
        Some(a)
    };
    let mut uv_rect = [0.0f32; 4];
    let (color0, color1, xywh, radii, fwd, grad, bits, stroke, dash) =
        if kind == SHAPE_DISPLAY || kind == SHAPE_DISPLAY_PASS {
            if ctx.frag.glyph_view.is_none() || ctx.frag.glyph_sampler.is_none() {
                return None;
            }
            (
                [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], 0u32, 0.0, [0.0; 2],
            )
        } else if kind == SHAPE_CLIP {
            (
                [0.0; 4],
                [0.0; 4],
                shape_v::<4>(eq_all(0)?)?,
                shape_v::<4>(eq_all(1)?)?,
                [0.0; 4],
                [0.0; 4],
                0u32,
                0.0,
                [0.0; 2],
            )
        } else if kind == SHAPE_TEXT || kind == SHAPE_TEXT_COLOR {
            if ctx.frag.glyph_view.is_none() || ctx.frag.glyph_sampler.is_none() {
                return None;
            }
            uv_rect = shape_v::<4>(eq_all(1)?)?;
            (
                shape_v::<4>(eq_all(0)?)?,
                [0.0; 4],
                shape_v::<4>(eq_all(2)?)?,
                [0.0; 4],
                shape_v::<4>(eq_all(3)?)?,
                [0.0; 4],
                0u32,
                0.0,
                [0.0; 2],
            )
        } else {
            let color0 = shape_v::<4>(eq_all(0)?)?;
            let color1 = shape_v::<4>(eq_all(1)?)?;
            let xywh = shape_v::<4>(eq_all(2)?)?;
            let (fwd_loc, grad_loc, radii_loc) = match kind {
                SHAPE_ELLIPSE | SHAPE_ELLIPSE_BORDER => (3u32, 4u32, None),
                _ => (4u32, 5u32, Some(3u32)),
            };
            let fwd = shape_v::<4>(eq_all(fwd_loc)?)?;
            let grad = shape_v::<4>(eq_all(grad_loc)?)?;
            let radii = match radii_loc {
                Some(l) => shape_v::<4>(eq_all(l)?)?,
                None => [0.0; 4],
            };
            let bits = match eq_all(bits_loc)? {
                Val::U32(b) => *b,
                Val::U64(b) => *b as u32,
                Val::I32(b) => *b as u32,
                _ => return None,
            };
            if bits & 3 == 2 && ctx.frag.stops_view.is_none() {
                return None;
            }
            let (stroke, dash) = if kind == SHAPE_BORDER {
                (eq_all(7)?.as_f32(), shape_v::<2>(eq_all(9)?)?)
            } else if kind == SHAPE_ELLIPSE_BORDER {
                (eq_all(6)?.as_f32(), [0.0; 2])
            } else {
                (0.0, [0.0; 2])
            };
            (color0, color1, xywh, radii, fwd, grad, bits, stroke, dash)
        };
    let mut pos_ndc = [[0.0f32; 2]; 3];
    for (i, v) in verts.iter().enumerate() {
        pos_ndc[i] = shape_v::<2>(shape_loc(v, pos_loc)?)?;
    }
    let ndc = ctx.frag.ndc_to_px;
    let half_px = [0.5 * xywh[2] * ndc[0], 0.5 * xywh[3] * ndc[1]];
    let scale_px = [slen2(fwd[0], fwd[2]), slen2(fwd[1], fwd[3])];
    let radii_c: [f32; 4] = [
        smx(radii[0], 0.0),
        smx(radii[1], 0.0),
        smx(radii[2], 0.0),
        smx(radii[3], 0.0),
    ];
    let stroke_c = smx(stroke, 0.0);
    let half_inner = [
        smx(half_px[0] - stroke_c, 0.0),
        smx(half_px[1] - stroke_c, 0.0),
    ];
    let r_inner: [f32; 4] = [
        smx(radii_c[0] - stroke_c, 0.0),
        smx(radii_c[1] - stroke_c, 0.0),
        smx(radii_c[2] - stroke_c, 0.0),
        smx(radii_c[3] - stroke_c, 0.0),
    ];
    let rmax = smn(half_px[0], half_px[1]);
    let dash_r = [
        smn(radii_c[0], rmax),
        smn(radii_c[1], rmax),
        smn(radii_c[2], rmax),
        smn(radii_c[3], rmax),
    ];
    let (dash_r_tl, dash_r_tr, dash_r_br, dash_r_bl) = (dash_r[0], dash_r[1], dash_r[2], dash_r[3]);
    let dash_lt = 2.0 * half_px[0] - dash_r_tl - dash_r_tr;
    let dash_arc_tr = dash_r_tr * 1.5707963;
    let dash_lr = 2.0 * half_px[1] - dash_r_tr - dash_r_br;
    let dash_arc_br = dash_r_br * 1.5707963;
    let dash_lb = 2.0 * half_px[0] - dash_r_br - dash_r_bl;
    let dash_arc_bl = dash_r_bl * 1.5707963;
    let dash_ll = 2.0 * half_px[1] - dash_r_bl - dash_r_tl;
    let (an_ok, an_ux, an_uy, an_u0, an_vx, an_vy, an_v0, an_w) = {
        let mut out = (
            false, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
        );
        if kind == SHAPE_RECT
            && bits & 3 == 0
            && verts[0].inv_w == 1.0
            && verts[1].inv_w == 1.0
            && verts[2].inv_w == 1.0
            && fwd[1] == 0.0
            && fwd[2] == 0.0
            && fwd[0] * fwd[3] > 1e-6
        {
            let det = (fwd[0] * fwd[3]) as f64;
            let sx = [verts[0].x as f64, verts[1].x as f64, verts[2].x as f64];
            let sy = [verts[0].y as f64, verts[1].y as f64, verts[2].y as f64];
            let denom = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]);
            if denom.abs() > 1e-9 {
                let solve = |v: [f64; 3]| -> (f64, f64, f64) {
                    let a =
                        ((v[1] - v[0]) * (sy[2] - sy[0]) - (v[2] - v[0]) * (sy[1] - sy[0])) / denom;
                    let b =
                        ((sx[1] - sx[0]) * (v[2] - v[0]) - (sx[2] - sx[0]) * (v[1] - v[0])) / denom;
                    (a, b, v[0] - a * sx[0] - b * sy[0])
                };
                let (pxa, pxb, pxc) = solve([
                    pos_ndc[0][0] as f64,
                    pos_ndc[1][0] as f64,
                    pos_ndc[2][0] as f64,
                ]);
                let (pya, pyb, pyc) = solve([
                    pos_ndc[0][1] as f64,
                    pos_ndc[1][1] as f64,
                    pos_ndc[2][1] as f64,
                ]);
                let ndx = ndc[0] as f64;
                let ndy = ndc[1] as f64;
                let ux = fwd[3] as f64 * pxa * ndx / det;
                let uy = fwd[3] as f64 * pxb * ndx / det;
                let u0 = fwd[3] as f64 * (pxc - xywh[0] as f64) * ndx / det;
                let vx = fwd[0] as f64 * pya * ndy / det;
                let vy = fwd[0] as f64 * pyb * ndy / det;
                let v0 = fwd[0] as f64 * (pyc - xywh[1] as f64) * ndy / det;
                let scale_ref = ux.abs() + vy.abs() + 1.0;
                if uy.abs() <= 1e-4 * scale_ref && vx.abs() <= 1e-4 * scale_ref && ux.abs() > 1e-12
                {
                    let w = (ux.abs() + vx.abs() + uy.abs() + vy.abs()).max(1e-4);
                    out = (true, ux, uy, u0, vx, vy, v0, w);
                }
            }
        }
        out
    };
    let text_gamma = if kind == SHAPE_TEXT {
        let lum = sclamp(
            color0[0] * 0.2126 + color0[1] * 0.7152 + color0[2] * 0.0722,
            0.0,
            1.0,
        );
        smix(0.75, 1.35, lum)
    } else {
        0.0
    };
    let text_det = fwd[0] * fwd[3] - fwd[1] * fwd[2];
    Some(ShapeParams {
        kind,
        color0,
        color1,
        xywh,
        radii,
        fwd,
        grad,
        pos_ndc,
        quads_inv_ws: [verts[0].inv_w, verts[1].inv_w, verts[2].inv_w],
        inv_ws_one: verts[0].inv_w == 1.0 && verts[1].inv_w == 1.0 && verts[2].inv_w == 1.0,
        bary_area: (verts[1].x - verts[0].x) * (verts[2].y - verts[1].y)
            - (verts[1].y - verts[0].y) * (verts[2].x - verts[1].x),
        bits,
        stroke,
        dash,
        ndc_to_px: ctx.frag.ndc_to_px,
        stops: ctx.frag.stops_view.clone(),
        uv_rect,
        glyph_view: ctx.frag.glyph_view.clone(),
        glyph_sampler: ctx.frag.glyph_sampler.clone(),
        half_px,
        scale_px,
        radii_c,
        half_inner,
        r_inner,
        stroke_c,
        dash_lt,
        dash_arc_tr,
        dash_lr,
        dash_arc_br,
        dash_lb,
        dash_arc_bl,
        dash_ll,
        dash_r,
        an_ok,
        an_ux,
        an_uy,
        an_u0,
        an_vx,
        an_vy,
        an_v0,
        an_w,
        text_gamma,
        text_det,
    })
}

fn smx(a: f32, b: f32) -> f32 {
    a.max(b)
}

fn smn(a: f32, b: f32) -> f32 {
    a.min(b)
}

fn sclamp(x: f32, lo: f32, hi: f32) -> f32 {
    smn(hi, smx(lo, x))
}

fn smix(a: f32, b: f32, t: f32) -> f32 {
    let (a, b, t) = (a as f64, b as f64, t as f64);
    (a * (1.0 - t) + b * t) as f32
}

fn slen2(x: f32, y: f32) -> f32 {
    let (x, y) = (x as f64, y as f64);
    (x * x + y * y).sqrt() as f32
}

fn sdist2(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = ax as f64 - bx as f64;
    let dy = ay as f64 - by as f64;
    (dx * dx + dy * dy).sqrt() as f32
}

fn ssmooth_w(w: f32, x: f32, inv: f64) -> f32 {
    let q = (x as f64 + w as f64) * inv;
    let tt = if q < 0.0 {
        0.0
    } else if q > 1.0 {
        1.0
    } else {
        q
    };
    ((tt * tt) * (3.0 - 2.0 * tt)) as f32
}

fn ssmooth(e0: f32, e1: f32, x: f32) -> f32 {
    let (e0, e1, x) = (e0 as f64, e1 as f64, x as f64);
    let q = (x - e0) / (e1 - e0);
    let tt = if q < 0.0 {
        0.0
    } else if q > 1.0 {
        1.0
    } else {
        q
    };
    ((tt * tt) * (3.0 - 2.0 * tt)) as f32
}

fn sfloor(x: f32) -> f32 {
    (x as f64).floor() as f32
}

fn satan2(y: f32, x: f32) -> f32 {
    (y as f64).atan2(x as f64) as f32
}

fn sfwidth(cur: f32, nx: f32, ny: f32) -> f32 {
    (nx - cur).abs() + (ny - cur).abs()
}

fn shape_sdf_round_box(p: [f32; 2], half: [f32; 2], r: &[f32; 4]) -> f32 {
    let ri = if p[1] >= 0.0 {
        if p[0] >= 0.0 { r[1] } else { r[0] }
    } else if p[0] >= 0.0 {
        r[2]
    } else {
        r[3]
    };
    let ric = smx(ri, 0.0);
    let qx = p[0].abs() - (half[0] - ric);
    let qy = p[1].abs() - (half[1] - ric);
    let ox = smx(qx, 0.0);
    let oy = smx(qy, 0.0);
    let inside = smn(smx(qx, qy), 0.0);
    slen2(ox, oy) + inside - ric
}

fn shape_unrot_half(p: &ShapeParams, pos: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let ppx = (pos[0] - p.xywh[0]) * p.ndc_to_px[0];
    let ppy = (pos[1] - p.xywh[1]) * p.ndc_to_px[1];
    let half = p.half_px;
    let det = smx(p.fwd[0] * p.fwd[3] - p.fwd[1] * p.fwd[2], 1e-6);
    let un = [
        (p.fwd[3] * ppx - p.fwd[1] * ppy) / det,
        (-p.fwd[2] * ppx + p.fwd[0] * ppy) / det,
    ];
    (un, half)
}

fn shape_local(p: &ShapeParams, un: [f32; 2], half: [f32; 2]) -> [f32; 2] {
    let s = p.scale_px;
    [un[0] * s[0] + half[0], (-un[1]) * s[1] + half[1]]
}

fn shape_stop_load(p: &ShapeParams, x: i32, y: i32) -> [f32; 4] {
    let Some(view) = &p.stops else {
        return [0.0; 4];
    };
    let coord = Val::Vec(vec![Val::I32(x), Val::I32(y)]);
    let v = tex::image_load(&Val::Texture(view.clone()), &coord, None, 0, None);
    let s = v.flat_scalars();
    [0, 1, 2, 3].map(|i| s.get(i).map(|c| c.as_f32()).unwrap_or(0.0))
}

fn shape_eval_stops(p: &ShapeParams, t: f32, table: u32) -> [f32; 4] {
    let ty = table as i32;
    let count = (shape_stop_load(p, 16, ty)[0] + 0.5) as u32;
    if count == 0 {
        return [0.0; 4];
    }
    let off = |i: u32| shape_stop_load(p, 8 + i as i32, ty)[0];
    let col = |i: u32| shape_stop_load(p, i as i32, ty);
    if count == 1 || t <= off(0) {
        return col(0);
    }
    let last = count - 1;
    if t >= off(last) {
        return col(last);
    }
    let mut i = 0u32;
    while i < last {
        if t < off(i + 1) {
            let lo = off(i);
            let span = smx(off(i + 1) - lo, 1e-6);
            let f = sclamp((t - lo) / span, 0.0, 1.0);
            let a = col(i);
            let b = col(i + 1);
            return [
                smix(a[0], b[0], f),
                smix(a[1], b[1], f),
                smix(a[2], b[2], f),
                smix(a[3], b[3], f),
            ];
        }
        i += 1;
    }
    col(last)
}

#[allow(clippy::approx_constant)]
fn shape_eval_brush(p: &ShapeParams, local: [f32; 2]) -> [f32; 4] {
    let bits = p.bits;
    if bits & 3 == 0 {
        return p.color0;
    }
    let tile_mode = (bits >> 4) & 3;
    let kind = (bits >> 2) & 3;
    let mut t = if kind == 1 {
        let d = sdist2(local[0], local[1], p.grad[0], p.grad[1]);
        d / smx(p.grad[2], 1e-3)
    } else if kind == 2 {
        let rx = local[0] - p.grad[0];
        let ry = local[1] - p.grad[1];
        let mut frac = satan2(ry, rx) / 6.2831853;
        if frac < 0.0 {
            frac += 1.0;
        }
        frac
    } else {
        let dx = p.grad[2] - p.grad[0];
        let dy = p.grad[3] - p.grad[1];
        let len2 = smx(dx * dx + dy * dy, 1e-6);
        let rx = local[0] - p.grad[0];
        let ry = local[1] - p.grad[1];
        (rx * dx + ry * dy) / len2
    };
    if tile_mode == 1 {
        t = t - sfloor(t);
    } else if tile_mode == 2 {
        let m = t - sfloor(t * 0.5) * 2.0;
        t = if m > 1.0 { 2.0 - m } else { m };
    } else {
        t = sclamp(t, 0.0, 1.0);
    }
    if bits & 3 == 2 {
        return shape_eval_stops(p, t, (bits >> 8) & 0xFFF);
    }
    [
        smix(p.color0[0], p.color1[0], t),
        smix(p.color0[1], p.color1[1], t),
        smix(p.color0[2], p.color1[2], t),
        smix(p.color0[3], p.color1[3], t),
    ]
}

fn shape_dash_s(p: &ShapeParams, un: [f32; 2], half: [f32; 2]) -> f32 {
    let s = p.scale_px;
    let ps = [un[0] * s[0], (-un[1]) * s[1]];
    let hx = half[0];
    let hy = half[1];
    let (r_tl, r_tr, r_br, r_bl) = (p.dash_r[0], p.dash_r[1], p.dash_r[2], p.dash_r[3]);
    let lt = p.dash_lt;
    let arc_tr = p.dash_arc_tr;
    let lr = p.dash_lr;
    let arc_br = p.dash_arc_br;
    let lb = p.dash_lb;
    let arc_bl = p.dash_arc_bl;
    let ll = p.dash_ll;
    if ps[0] > hx - r_tr && ps[1] < -hy + r_tr {
        let vx = ps[0] - (hx - r_tr);
        let vy = ps[1] - (-hy + r_tr);
        lt + r_tr * satan2(vx, -vy)
    } else if ps[0] > hx - r_br && ps[1] > hy - r_br {
        let vx = ps[0] - (hx - r_br);
        let vy = ps[1] - (hy - r_br);
        lt + arc_tr + lr + r_br * satan2(vy, vx)
    } else if ps[0] < -hx + r_bl && ps[1] > hy - r_bl {
        let vx = ps[0] - (-hx + r_bl);
        let vy = ps[1] - (hy - r_bl);
        lt + arc_tr + lr + arc_br + lb + r_bl * satan2(-vx, vy)
    } else if ps[0] < -hx + r_tl && ps[1] < -hy + r_tl {
        let vx = ps[0] - (-hx + r_tl);
        let vy = ps[1] - (-hy + r_tl);
        lt + arc_tr + lr + arc_br + lb + arc_bl + ll + r_tl * satan2(-vy, -vx)
    } else {
        let d_top = (ps[1] + hy).abs();
        let d_right = (ps[0] - hx).abs();
        let d_bottom = (ps[1] - hy).abs();
        let d_left = (ps[0] + hx).abs();
        if d_top <= d_right && d_top <= d_bottom && d_top <= d_left {
            ps[0] + hx - r_tl
        } else if d_right <= d_bottom && d_right <= d_left {
            lt + arc_tr + ps[1] + hy - r_tr
        } else if d_bottom <= d_left {
            lt + arc_tr + lr + arc_br + (hx - r_br) - ps[0]
        } else {
            lt + arc_tr + lr + arc_br + lb + arc_bl + (hy - r_bl) - ps[1]
        }
    }
}

fn shape_premult(base: [f32; 4], a: f32) -> [f32; 4] {
    [base[0] * a, base[1] * a, base[2] * a, a]
}

fn shape_rect_at(p: &ShapeParams, pos: [f32; 2], posx: [f32; 2], posy: [f32; 2]) -> [f32; 4] {
    let (un, half) = shape_unrot_half(p, pos);
    let d = shape_sdf_round_box(un, half, &p.radii);
    let (unx, _) = shape_unrot_half(p, posx);
    let dxv = shape_sdf_round_box(unx, half, &p.radii);
    let (uny, _) = shape_unrot_half(p, posy);
    let dyv = shape_sdf_round_box(uny, half, &p.radii);
    let w = smx(sfwidth(d, dxv, dyv), 1e-4);
    let alpha = 1.0 - ssmooth_w(w, d, 1.0 / (2.0 * w as f64));
    let base = shape_eval_brush(p, shape_local(p, un, half));
    shape_premult(base, base[3] * alpha)
}

fn shape_border_at(p: &ShapeParams, pos: [f32; 2], posx: [f32; 2], posy: [f32; 2]) -> [f32; 4] {
    let (un, half) = shape_unrot_half(p, pos);
    let radii_c = &p.radii_c;
    let half_inner = p.half_inner;
    let r_inner = &p.r_inner;
    let sdf_o = |q: [f32; 2]| {
        let (u, _) = shape_unrot_half(p, q);
        shape_sdf_round_box(u, half, radii_c)
    };
    let sdf_i = |q: [f32; 2]| {
        let (u, _) = shape_unrot_half(p, q);
        shape_sdf_round_box(u, half_inner, r_inner)
    };
    let d_outer = sdf_o(pos);
    let d_inner = sdf_i(pos);
    let w0 = smx(sfwidth(d_outer, sdf_o(posx), sdf_o(posy)), 1e-4);
    let w1 = smx(sfwidth(d_inner, sdf_i(posx), sdf_i(posy)), 1e-4);
    let taps = [
        [-0.25f32, -0.25f32],
        [0.25, -0.25],
        [-0.25, 0.25],
        [0.25, 0.25],
    ];
    let inv0 = 1.0 / (2.0 * w0 as f64);
    let inv1 = 1.0 / (2.0 * w1 as f64);
    let mut ring_sum = 0.0f32;
    for tap in taps {
        let pt = [un[0] + tap[0] * w0, un[1] + tap[1] * w1];
        let d_o = shape_sdf_round_box(pt, half, radii_c);
        let d_i = shape_sdf_round_box(pt, half_inner, r_inner);
        let c_o = 1.0 - ssmooth_w(w0, d_o, inv0);
        let c_i = 1.0 - ssmooth_w(w1, d_i, inv1);
        ring_sum += smx(c_o - c_i, 0.0);
    }
    let ring = ring_sum * 0.25;
    let base = shape_eval_brush(p, shape_local(p, un, half));
    let mut dash_factor = 1.0f32;
    let period = p.dash[0] + p.dash[1];
    if period > 0.0 && p.dash[0] > 0.0 {
        let s_of = |q: [f32; 2]| {
            let (u, _) = shape_unrot_half(p, q);
            shape_dash_s(p, u, half)
        };
        let s = s_of(pos);
        let d = s - period * sfloor(s / period);
        let aa = sclamp(sfwidth(s, s_of(posx), s_of(posy)), 0.5, 2.0);
        dash_factor = 1.0 - ssmooth(p.dash[0] - aa, p.dash[0] + aa, d);
    }
    shape_premult(base, base[3] * ring * dash_factor)
}

fn shape_border_block(
    p: &ShapeParams,
    verts: &[ScreenVert; 3],
    inv_area: f32,
    py: u32,
    px0: u32,
) -> [Option<(bool, bool, [f32; 4])>; 4] {
    let mut outside = [false; 4];
    let mut pos = [[0.0f32; 2]; 4];
    let mut posx = [[0.0f32; 2]; 4];
    let mut posy = [[0.0f32; 2]; 4];
    for l in 0..4 {
        let px = px0 + l as u32;
        let bary = crate::raster::bary_at_pixel(verts, inv_area, px as i32, py as i32);
        if bary.iter().any(|b| *b < 0.0) {
            outside[l] = true;
            continue;
        }
        pos[l] = shape_pos_at(p, bary);
        let bx = bary_at_area(verts, p.bary_area, px as f32 + 1.5, py as f32 + 0.5);
        let by = bary_at_area(verts, p.bary_area, px as f32 + 0.5, py as f32 + 1.5);
        posx[l] = shape_pos_at(p, bx);
        posy[l] = shape_pos_at(p, by);
    }
    let half = p.half_px;
    let radii_c = &p.radii_c;
    let half_inner = p.half_inner;
    let r_inner = &p.r_inner;
    let mut un = [[0.0f32; 2]; 4];
    let mut unx = [[0.0f32; 2]; 4];
    let mut uny = [[0.0f32; 2]; 4];
    let mut d_o_c = [0.0f32; 4];
    let mut d_i_c = [0.0f32; 4];
    let mut d_o_x = [0.0f32; 4];
    let mut d_o_y = [0.0f32; 4];
    let mut d_i_x = [0.0f32; 4];
    let mut d_i_y = [0.0f32; 4];
    for l in 0..4 {
        if outside[l] {
            continue;
        }
        un[l] = shape_unrot_half(p, pos[l]).0;
        unx[l] = shape_unrot_half(p, posx[l]).0;
        uny[l] = shape_unrot_half(p, posy[l]).0;
        d_o_c[l] = shape_sdf_round_box(un[l], half, radii_c);
        d_i_c[l] = shape_sdf_round_box(un[l], half_inner, r_inner);
        d_o_x[l] = shape_sdf_round_box(unx[l], half, radii_c);
        d_o_y[l] = shape_sdf_round_box(uny[l], half, radii_c);
        d_i_x[l] = shape_sdf_round_box(unx[l], half_inner, r_inner);
        d_i_y[l] = shape_sdf_round_box(uny[l], half_inner, r_inner);
    }
    let mut w0 = [0.0f32; 4];
    let mut w1 = [0.0f32; 4];
    let mut inv0 = [0.0f64; 4];
    let mut inv1 = [0.0f64; 4];
    for l in 0..4 {
        w0[l] = smx(sfwidth(d_o_c[l], d_o_x[l], d_o_y[l]), 1e-4);
        w1[l] = smx(sfwidth(d_i_c[l], d_i_x[l], d_i_y[l]), 1e-4);
        inv0[l] = 1.0 / (2.0 * w0[l] as f64);
        inv1[l] = 1.0 / (2.0 * w1[l] as f64);
    }
    let taps = [
        [-0.25f32, -0.25f32],
        [0.25, -0.25],
        [-0.25, 0.25],
        [0.25, 0.25],
    ];
    let mut ring_sum = [0.0f32; 4];
    for tap in taps {
        for l in 0..4 {
            if outside[l] {
                continue;
            }
            let pt = [un[l][0] + tap[0] * w0[l], un[l][1] + tap[1] * w1[l]];
            let d_o = shape_sdf_round_box(pt, half, radii_c);
            let d_i = shape_sdf_round_box(pt, half_inner, r_inner);
            let c_o = 1.0 - ssmooth_w(w0[l], d_o, inv0[l]);
            let c_i = 1.0 - ssmooth_w(w1[l], d_i, inv1[l]);
            ring_sum[l] += smx(c_o - c_i, 0.0);
        }
    }
    let period = p.dash[0] + p.dash[1];
    let dash_on = period > 0.0 && p.dash[0] > 0.0;
    let mut out = [None; 4];
    for l in 0..4 {
        if outside[l] {
            continue;
        }
        let base = shape_eval_brush(p, shape_local(p, un[l], half));
        let mut dash_factor = 1.0f32;
        if dash_on {
            let s_of = |u: [f32; 2]| shape_dash_s(p, u, half);
            let s = s_of(un[l]);
            let d = s - period * sfloor(s / period);
            let aa = sclamp(sfwidth(s, s_of(unx[l]), s_of(uny[l])), 0.5, 2.0);
            dash_factor = 1.0 - ssmooth(p.dash[0] - aa, p.dash[0] + aa, d);
        }
        let ring = ring_sum[l] * 0.25;
        out[l] = Some((
            false,
            false,
            shape_premult(base, base[3] * ring * dash_factor),
        ));
    }
    out
}

fn shape_ellipse_unrot(p: &ShapeParams, pos: [f32; 2]) -> [f32; 2] {
    let rel = [pos[0] - p.xywh[0], pos[1] - p.xywh[1]];
    let det = smx(p.fwd[0] * p.fwd[3] - p.fwd[1] * p.fwd[2], 1e-6);
    [
        (p.fwd[3] * rel[0] - p.fwd[1] * rel[1]) / det,
        (-p.fwd[2] * rel[0] + p.fwd[0] * rel[1]) / det,
    ]
}

fn shape_ellipse_at(p: &ShapeParams, pos: [f32; 2], posx: [f32; 2], posy: [f32; 2]) -> [f32; 4] {
    let radii = [0.5 * p.xywh[2], 0.5 * p.xywh[3]];
    let d_of = |q: [f32; 2]| {
        let u = shape_ellipse_unrot(p, q);
        slen2(u[0] / radii[0], u[1] / radii[1]) - 1.0
    };
    let d = d_of(pos);
    let w = smx(sfwidth(d, d_of(posx), d_of(posy)), 1e-5);
    let alpha = 1.0 - ssmooth_w(w, d, 1.0 / (2.0 * w as f64));
    let u = shape_ellipse_unrot(p, pos);
    let local = [
        u[0] * p.ndc_to_px[0] + 0.5 * p.xywh[2] * p.ndc_to_px[0],
        (-u[1]) * p.ndc_to_px[1] + 0.5 * p.xywh[3] * p.ndc_to_px[1],
    ];
    let base = shape_eval_brush(p, local);
    shape_premult(base, base[3] * alpha)
}

fn shape_ellipse_border_at(
    p: &ShapeParams,
    pos: [f32; 2],
    posx: [f32; 2],
    posy: [f32; 2],
) -> [f32; 4] {
    let radii = [0.5 * p.xywh[2], 0.5 * p.xywh[3]];
    let d_of = |q: [f32; 2]| {
        let u = shape_ellipse_unrot(p, q);
        slen2(u[0] / radii[0], u[1] / radii[1]) - 1.0
    };
    let d = d_of(pos);
    let w = smx(slen2(d_of(posx) - d, d_of(posy) - d), 1e-5);
    let half = 0.5 * p.stroke * w;
    let alpha = 1.0 - ssmooth_w(w, d.abs() - half, 1.0 / (2.0 * w as f64));
    let u = shape_ellipse_unrot(p, pos);
    let local = [
        u[0] * p.ndc_to_px[0] + 0.5 * p.xywh[2] * p.ndc_to_px[0],
        (-u[1]) * p.ndc_to_px[1] + 0.5 * p.xywh[3] * p.ndc_to_px[1],
    ];
    let base = shape_eval_brush(p, local);
    shape_premult(base, base[3] * alpha)
}

fn shape_pos_at(p: &ShapeParams, bary: [f32; 3]) -> [f32; 2] {
    if p.inv_ws_one {
        let den = bary[0] + bary[1] + bary[2];
        return [0, 1].map(|c| {
            let num =
                bary[0] * p.pos_ndc[0][c] + bary[1] * p.pos_ndc[1][c] + bary[2] * p.pos_ndc[2][c];
            if den != 0.0 { num / den } else { 0.0 }
        });
    }
    let den =
        bary[0] * p.quads_inv_ws[0] + bary[1] * p.quads_inv_ws[1] + bary[2] * p.quads_inv_ws[2];
    [0, 1].map(|c| {
        let num = bary[0] * p.pos_ndc[0][c] * p.quads_inv_ws[0]
            + bary[1] * p.pos_ndc[1][c] * p.quads_inv_ws[1]
            + bary[2] * p.pos_ndc[2][c] * p.quads_inv_ws[2];
        if den != 0.0 { num / den } else { 0.0 }
    })
}

fn bary_at_area(verts: &[ScreenVert; 3], area: f32, cx: f32, cy: f32) -> [f32; 3] {
    if area.abs() < 1e-12 {
        return [1.0, 0.0, 0.0];
    }
    let l0 = ((verts[1].x - cx) * (verts[2].y - cy) - (verts[1].y - cy) * (verts[2].x - cx)) / area;
    let l1 = ((verts[2].x - cx) * (verts[0].y - cy) - (verts[2].y - cy) * (verts[0].x - cx)) / area;
    [l0, l1, 1.0 - l0 - l1]
}

fn shape_compute(
    p: &ShapeParams,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    px: u32,
    py: u32,
) -> (bool, bool, [f32; 4]) {
    if p.kind == SHAPE_CLIP {
        let pos = shape_pos_at(p, bary);
        let p_px = [
            (pos[0] - p.xywh[0]) * p.ndc_to_px[0],
            (pos[1] - p.xywh[1]) * p.ndc_to_px[1],
        ];
        let half = p.half_px;
        let d = shape_sdf_round_box(p_px, half, &p.radii);
        let killed = d > 0.0;
        return (
            killed,
            false,
            if killed {
                [0.0; 4]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            },
        );
    }
    if p.kind == SHAPE_DISPLAY || p.kind == SHAPE_DISPLAY_PASS {
        let (Some(view), Some(sampler)) = (&p.glyph_view, &p.glyph_sampler) else {
            return (false, true, [0.0; 4]);
        };
        let uv = shape_pos_at(p, bary);
        let bx = bary_at_area(verts, p.bary_area, px as f32 + 1.5, py as f32 + 0.5);
        let by = bary_at_area(verts, p.bary_area, px as f32 + 0.5, py as f32 + 1.5);
        let uvx = shape_pos_at(p, bx);
        let uvy = shape_pos_at(p, by);
        let (lw, lh, _) = view.texture.level_dims(view.base_mip_level);
        let dudx = (uvx[0] - uv[0]) * lw as f32;
        let dvdx = (uvx[1] - uv[1]) * lh as f32;
        let dudy = (uvy[0] - uv[0]) * lw as f32;
        let dvdy = (uvy[1] - uv[1]) * lh as f32;
        let rho_x = (dudx * dudx + dvdx * dvdx).sqrt();
        let rho_y = (dudy * dudy + dvdy * dvdy).sqrt();
        let lod = rho_x.max(rho_y).max(1e-6).log2().max(0.0);
        let lin = tex::sample_texture_level(view, sampler, lod, [uv[0], uv[1], 0.0], 0, false);
        let color = if p.kind == SHAPE_DISPLAY_PASS {
            lin
        } else {
            let oetf = |c: f32| {
                if c <= 0.0031308 {
                    c * 12.92
                } else {
                    1.055 * c.powf(1.0f32 / 2.4f32) - 0.055
                }
            };
            let h = 171.0f32 * (px as f32 + 0.5) + 231.0f32 * (py as f32 + 0.5);
            let dith = |c: f32| {
                let q = h / c;
                let f = (q as f64 - (q as f64).trunc()) as f32;
                (f - 0.5) / 255.0
            };
            [
                oetf(lin[0]) + dith(103.0),
                oetf(lin[1]) + dith(71.0),
                oetf(lin[2]) + dith(97.0),
                lin[3],
            ]
        };
        return (false, false, color);
    }
    if p.kind == SHAPE_TEXT || p.kind == SHAPE_TEXT_COLOR {
        let pos = shape_pos_at(p, bary);
        let half = [0.5 * p.xywh[2], 0.5 * p.xywh[3]];
        let rel = [
            (pos[0] - p.xywh[0]) / half[0],
            (pos[1] - p.xywh[1]) / half[1],
        ];
        let det = p.text_det;
        if det.abs() < 1e-6 {
            return (true, false, [0.0; 4]);
        }
        let un = [
            (p.fwd[3] * rel[0] - p.fwd[1] * rel[1]) / det,
            (-p.fwd[2] * rel[0] + p.fwd[0] * rel[1]) / det,
        ];
        let norm = [(un[0] + 1.0) * 0.5, (un[1] + 1.0) * 0.5];
        if norm[0] < 0.0 || norm[1] < 0.0 || norm[0] > 1.0 || norm[1] > 1.0 {
            return (true, false, [0.0; 4]);
        }
        let (Some(view), Some(sampler)) = (&p.glyph_view, &p.glyph_sampler) else {
            return (true, false, [0.0; 4]);
        };
        let uv = [
            smix(p.uv_rect[0], p.uv_rect[2], norm[0]),
            smix(p.uv_rect[1], p.uv_rect[3], norm[1]),
        ];
        let g = tex::sample_texture_level(view, sampler, 0.0, [uv[0], uv[1], 0.0], 0, false);
        let color = if p.kind == SHAPE_TEXT_COLOR {
            let a = g[3] * p.color0[3];
            [
                g[0] * p.color0[0] * a,
                g[1] * p.color0[1] * a,
                g[2] * p.color0[2] * a,
                a,
            ]
        } else {
            let gamma = p.text_gamma;
            let clamped = sclamp(g[0], 0.0, 1.0);
            let cov = if clamped == 0.0 {
                0.0
            } else if clamped == 1.0 {
                1.0
            } else {
                clamped.powf(gamma)
            };
            let a = cov * p.color0[3];
            [p.color0[0] * a, p.color0[1] * a, p.color0[2] * a, a]
        };
        return (false, false, color);
    }
    let pos = shape_pos_at(p, bary);
    let bx = bary_at_area(verts, p.bary_area, px as f32 + 1.5, py as f32 + 0.5);
    let by = bary_at_area(verts, p.bary_area, px as f32 + 0.5, py as f32 + 1.5);
    let posx = shape_pos_at(p, bx);
    let posy = shape_pos_at(p, by);
    let color = match p.kind {
        SHAPE_BORDER => shape_border_at(p, pos, posx, posy),
        SHAPE_ELLIPSE_BORDER => shape_ellipse_border_at(p, pos, posx, posy),
        SHAPE_ELLIPSE => shape_ellipse_at(p, pos, posx, posy),
        _ => shape_rect_at(p, pos, posx, posy),
    };
    (false, false, color)
}

pub(crate) fn shape_outcome(
    p: &ShapeParams,
    verts: &[ScreenVert; 3],
    bary: [f32; 3],
    px: u32,
    py: u32,
) -> FragOutcome {
    let (killed, failed, color) = shape_compute(p, verts, bary, px, py);
    FragOutcome {
        killed,
        failed,
        colors: vec![(0, color)],
        second: Vec::new(),
        frag_depth: None,
        captures: Vec::new(),
    }
}

fn analytic_rect_plateau(
    p: &ShapeParams,
    verts: &[ScreenVert; 3],
    inv_area: f32,
    py: i32,
    x0: i32,
    x1: i32,
) -> Option<(i32, i32, FragOutcome)> {
    if !p.an_ok {
        return None;
    }
    let t = p.an_w + 0.02;
    let hx_t = p.half_px[0] as f64 - t;
    let hy_t = p.half_px[1] as f64 - t;
    if hy_t < 0.0 || hx_t < 0.0 {
        return None;
    }
    let uy = p.an_vy * py as f64 + p.an_v0;
    let ay = uy.abs();
    if ay > hy_t {
        return None;
    }
    let (ri_r, ri_l) = if uy >= 0.0 {
        (
            (p.radii_c[1] as f64 - t).max(0.0),
            (p.radii_c[0] as f64 - t).max(0.0),
        )
    } else {
        (
            (p.radii_c[2] as f64 - t).max(0.0),
            (p.radii_c[3] as f64 - t).max(0.0),
        )
    };
    let xmax = |ri: f64| -> f64 {
        let cy = hy_t - ri;
        if ay <= cy {
            hx_t
        } else {
            (hx_t - ri) + (ri * ri - (ay - cy) * (ay - cy)).max(0.0).sqrt()
        }
    };
    let slope = p.an_ux;
    if slope.abs() < 1e-12 {
        return None;
    }
    let base = p.an_uy * py as f64 + p.an_u0;
    let pa = (-xmax(ri_l) - base) / slope;
    let pb = (xmax(ri_r) - base) / slope;
    let (lo0, hi0) = if slope > 0.0 {
        (pa.ceil() as i32, pb.floor() as i32 + 1)
    } else {
        (pb.ceil() as i32, pa.floor() as i32 + 1)
    };
    let lo = lo0.max(x0) + 1;
    let hi = hi0.min(x1) - 1;
    if hi - lo < 6 {
        return None;
    }
    let mid = (lo + hi) / 2;
    let sample = shape_outcome(
        p,
        verts,
        crate::raster::bary_at_pixel(verts, inv_area, mid, py),
        mid as u32,
        py as u32,
    );
    if sample.killed || sample.failed {
        return None;
    }
    for px in [lo, hi - 1] {
        let o = shape_outcome(
            p,
            verts,
            crate::raster::bary_at_pixel(verts, inv_area, px, py),
            px as u32,
            py as u32,
        );
        if o.killed || o.failed || !outcomes_equal(&o, &sample) {
            return None;
        }
    }
    Some((lo, hi, sample))
}

fn analytic_rect_zero(
    p: &ShapeParams,
    verts: &[ScreenVert; 3],
    inv_area: f32,
    py: i32,
    x0: i32,
    x1: i32,
) -> Option<(i32, i32, FragOutcome)> {
    if !p.an_ok {
        return None;
    }
    let t = p.an_w + 0.02;
    let slope = p.an_ux;
    if slope.abs() < 1e-12 {
        return None;
    }
    let uy = p.an_vy * py as f64 + p.an_v0;
    let ay = uy.abs();
    let hx_t = p.half_px[0] as f64 + t;
    let hy_t = p.half_px[1] as f64 + t;
    let (mut lo, mut hi) = (x0, x1);
    if ay <= hy_t {
        let (ri_r, ri_l) = if uy >= 0.0 {
            (p.radii_c[1] as f64 + t, p.radii_c[0] as f64 + t)
        } else {
            (p.radii_c[2] as f64 + t, p.radii_c[3] as f64 + t)
        };
        let xmax = |ri: f64| -> f64 {
            let cy = hy_t - ri;
            if ay <= cy {
                hx_t
            } else {
                (hx_t - ri) + (ri * ri - (ay - cy) * (ay - cy)).max(0.0).sqrt()
            }
        };
        let base = p.an_uy * py as f64 + p.an_u0;
        let pa = (-xmax(ri_l) - base) / slope;
        let pb = (xmax(ri_r) - base) / slope;
        let (dlo, dhi) = if slope > 0.0 {
            (pa.ceil() as i32, pb.floor() as i32 + 1)
        } else {
            (pb.ceil() as i32, pa.floor() as i32 + 1)
        };
        let left = (x0, (dlo - 1).min(x1));
        let right = ((dhi + 1).max(x0), x1);
        let (l, r) = if right.1 - right.0 > left.1 - left.0 {
            right
        } else {
            left
        };
        lo = l;
        hi = r;
    }
    if hi - lo < 6 {
        return None;
    }
    let mid = (lo + hi) / 2;
    let sample = shape_outcome(
        p,
        verts,
        crate::raster::bary_at_pixel(verts, inv_area, mid, py),
        mid as u32,
        py as u32,
    );
    if sample.killed || sample.failed || sample.colors.first().map(|c| c.1) != Some([0.0; 4]) {
        return None;
    }
    for px in [lo, hi - 1] {
        let o = shape_outcome(
            p,
            verts,
            crate::raster::bary_at_pixel(verts, inv_area, px, py),
            px as u32,
            py as u32,
        );
        if o.killed || o.failed || !outcomes_equal(&o, &sample) {
            return None;
        }
    }
    Some((lo, hi, sample))
}

pub(crate) fn analytic_rect_span(
    p: &ShapeParams,
    verts: &[ScreenVert; 3],
    inv_area: f32,
    py: i32,
    x0: i32,
    x1: i32,
) -> Option<(i32, i32, FragOutcome)> {
    analytic_rect_plateau(p, verts, inv_area, py, x0, x1)
        .or_else(|| analytic_rect_zero(p, verts, inv_area, py, x0, x1))
}

pub(crate) fn depth_bias_const(
    verts: &[ScreenVert; 3],
    ds: &wgpu::DepthStencilState,
    format: wgpu::TextureFormat,
) -> f32 {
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
    shape: Option<&ShapeParams>,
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
        if let Some(sp) = shape {
            let (bary, _) = bary_at(verts, exec_px as f32 + 0.5, exec_py as f32 + 0.5);
            return Some(shape_outcome(
                sp,
                verts,
                bary,
                exec_px as u32,
                exec_py as u32,
            ));
        }
        let mut outside: Vec<((i64, i64), std::sync::Arc<Vec<(CaptureKey, Val)>>)> = Vec::new();
        let x_map = capture_only_map(
            ctx,
            &setup,
            verts,
            exec_px as i64 + 1,
            exec_py as i64,
            prim_index,
            front_is_front,
            template,
            &mut outside,
        );
        let y_map = capture_only_map(
            ctx,
            &setup,
            verts,
            exec_px as i64,
            exec_py as i64 + 1,
            prim_index,
            front_is_front,
            template,
            &mut outside,
        );
        let values = std::sync::Arc::new(NeighbourValues {
            x: Some(x_map),
            y: Some(y_map),
        });
        let (bary, _) = bary_at(verts, exec_px as f32 + 0.5, exec_py as f32 + 0.5);
        let (_, _, depth, den) = centre_at(verts, bary);
        let centre = ScreenVert {
            x: exec_px as f32 + 0.5,
            y: exec_py as f32 + 0.5,
            depth01: depth,
            inv_w: den,
            ndc: [0.0, 0.0],
            clip: crate::raster::ClipVert {
                pos: verts[0].clip.pos,
                varyings: crate::raster::empty_varyings(),
            },
        };
        return Some(execute_fragment(
            ctx,
            &setup,
            verts,
            bary,
            &centre,
            exec_px as u32,
            exec_py as u32,
            prim_index,
            front_is_front,
            &ExecMode::Tile(values),
            template,
        ));
    }
    let (bary, _) = bary_at(verts, exec_px as f32 + 0.5, exec_py as f32 + 0.5);
    let (_, _, depth, den) = centre_at(verts, bary);
    let centre = ScreenVert {
        x: exec_px as f32 + 0.5,
        y: exec_py as f32 + 0.5,
        depth01: depth,
        inv_w: den,
        ndc: [0.0, 0.0],
        clip: crate::raster::ClipVert {
            pos: verts[0].clip.pos,
            varyings: crate::raster::empty_varyings(),
        },
    };
    execute_once(
        ctx,
        verts,
        bary,
        &centre,
        exec_px as u32,
        exec_py as u32,
        prim_index,
        front_is_front,
        template,
        shape,
    )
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
    shape: Option<&ShapeParams>,
) -> Option<FragOutcome> {
    if ctx.frag.failed {
        return None;
    }
    if let Some(sp) = shape {
        return Some(shape_outcome(sp, verts, bary, px, py));
    }
    let setup = frag_setup(ctx)?;
    let values = std::sync::Arc::new(NeighbourValues { x: None, y: None });
    Some(execute_fragment(
        ctx,
        &setup,
        verts,
        bary,
        centre,
        px,
        py,
        prim_index,
        front_facing,
        &ExecMode::Tile(values),
        template,
    ))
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
    shape: Option<&ShapeParams>,
) -> Option<FragOutcome> {
    if ctx.frag.failed {
        return None;
    }
    if let Some(sp) = shape {
        return Some(shape_outcome(sp, verts, bary, px, py));
    }
    let setup = frag_setup(ctx)?;
    Some(execute_fragment(
        ctx,
        &setup,
        verts,
        bary,
        centre,
        px,
        py,
        prim_index,
        front_facing,
        &ExecMode::Legacy,
        template,
    ))
}

pub(crate) fn solid_span_depth_ok(ctx: &DrawCtx, depth_target: Option<&TargetInfo>) -> bool {
    let pipeline = &ctx.pipeline;
    if pipeline.fragment.is_none() {
        return false;
    }
    let Some(dt) = depth_target else { return true };
    let Some(ds) = &pipeline.depth_stencil else {
        return true;
    };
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
            let always = ds.stencil.front.compare == wgpu::CompareFunction::Always
                && ds.stencil.back.compare == wgpu::CompareFunction::Always;
            if !always || ds.depth_write_enabled.unwrap_or(false) {
                return false;
            }
        }
        if ds.stencil.front.compare != ds.stencil.back.compare {
            return false;
        }
        if ds.depth_write_enabled.unwrap_or(false)
            && ds.stencil.front.compare != wgpu::CompareFunction::Always
        {
            return false;
        }
    }
    true
}

fn with_texel_segment<F: FnOnce(&mut [u8])>(target: &TargetInfo, x0: u32, x1: u32, py: u32, f: F) {
    let tex = &target.tex;
    let Some(level) = tex.level(target.mip) else {
        return;
    };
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
fn fill_span_pattern(seg: &mut [u8], px: [u8; 4]) {
    let mut pat = [0u8; 16];
    for c in pat.chunks_exact_mut(4) {
        c.copy_from_slice(&px);
    }
    let mut chunks = seg.chunks_exact_mut(16);
    for c in &mut chunks {
        c.copy_from_slice(&pat);
    }
    for c in chunks.into_remainder().chunks_exact_mut(4) {
        c.copy_from_slice(&px);
    }
}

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
    if target_state.write_mask == wgpu::ColorWrites::empty() {
        return;
    }
    let per_pixel = |x0: u32, x1: u32| {
        for px in x0..x1 {
            blend_write(target, target_state, color, src1, blend_constant, px, py);
        }
    };
    if matches!(
        tex.format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    ) && target_state.write_mask == wgpu::ColorWrites::ALL
        && x1 > x0
    {
        let bgra = tex.format == wgpu::TextureFormat::Bgra8UnormSrgb;
        let enc_lin = |x: f32| (tex::linear_to_srgb(x).clamp(0.0, 1.0) * 255.0).round() as u8;
        let enca = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        match &target_state.blend {
            None => {
                let src_px: [u8; 4] = if bgra {
                    [
                        enc_lin(color[2]),
                        enc_lin(color[1]),
                        enc_lin(color[0]),
                        enca(color[3]),
                    ]
                } else {
                    [
                        enc_lin(color[0]),
                        enc_lin(color[1]),
                        enc_lin(color[2]),
                        enca(color[3]),
                    ]
                };
                with_texel_segment(target, x0, x1, py, |seg| fill_span_pattern(seg, src_px));
                return;
            }
            Some(blend) => {
                let is_premult = blend.color.src_factor == wgpu::BlendFactor::One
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
                if is_premult && color[3] == 1.0 {
                    let src_px: [u8; 4] = if bgra {
                        [enc_lin(color[2]), enc_lin(color[1]), enc_lin(color[0]), 255]
                    } else {
                        [enc_lin(color[0]), enc_lin(color[1]), enc_lin(color[2]), 255]
                    };
                    with_texel_segment(target, x0, x1, py, |seg| fill_span_pattern(seg, src_px));
                    return;
                }
                if is_premult || is_plus {
                    let table = srgb_byte_table();
                    let atable = alpha_byte_table();
                    let sa = color[3];
                    let ia = 1.0 - sa;
                    let (sr, sg, sb) = (color[0], color[1], color[2]);
                    with_texel_segment(target, x0, x1, py, |seg| {
                        for chunk in seg.chunks_exact_mut(4) {
                            let (dr, dg, db, da) = if bgra {
                                (
                                    table[chunk[2] as usize],
                                    table[chunk[1] as usize],
                                    table[chunk[0] as usize],
                                    atable[chunk[3] as usize],
                                )
                            } else {
                                (
                                    table[chunk[0] as usize],
                                    table[chunk[1] as usize],
                                    table[chunk[2] as usize],
                                    atable[chunk[3] as usize],
                                )
                            };
                            let (or_, og, ob, oa) = if is_premult {
                                (sr + dr * ia, sg + dg * ia, sb + db * ia, sa + da * ia)
                            } else {
                                (color[0] + dr, color[1] + dg, color[2] + db, sa + da)
                            };
                            if bgra {
                                chunk[0] = enc_lin(ob);
                                chunk[1] = enc_lin(og);
                                chunk[2] = enc_lin(or_);
                            } else {
                                chunk[0] = enc_lin(or_);
                                chunk[1] = enc_lin(og);
                                chunk[2] = enc_lin(ob);
                            }
                            chunk[3] = enca(oa);
                        }
                    });
                    return;
                }
            }
        }
    }
    if !matches!(
        tex.format,
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
    ) || target_state.write_mask != wgpu::ColorWrites::ALL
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
            with_texel_segment(target, x0, x1, py, |seg| fill_span_pattern(seg, src_px));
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
                let mode = if is_premult {
                    crate::blend::U8Blend::SrcOverAlpha
                } else {
                    crate::blend::U8Blend::Plus
                };
                with_texel_segment(target, x0, x1, py, |seg| {
                    let mut src_chunk = [0u8; 256];
                    fill_span_pattern(&mut src_chunk, src_px);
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

fn span_pass_runs(
    ctx: &DrawCtx,
    depth_target: Option<&TargetInfo>,
    x0: u32,
    x1: u32,
    py: u32,
) -> Vec<(u32, u32)> {
    let pipeline = &ctx.pipeline;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let stencil_restrict = match (depth_target, pipeline.depth_stencil.as_ref()) {
        (Some(dt), Some(ds))
            if tex::is_stencil(dt.tex.format)
                && ds.stencil.front.compare != wgpu::CompareFunction::Always =>
        {
            Some((dt, ds))
        }
        _ => None,
    };
    if let Some((dt, ds)) = stencil_restrict {
        let cmp = ds.stencil.front.compare;
        let read_mask = ds.stencil.read_mask;
        let refr = ctx.stencil_reference;
        let want = refr & read_mask;
        let band = dt.tex.level(dt.mip).and_then(|l| {
            tex::band_acquire_read(l).map(|(b, n)| unsafe { std::slice::from_raw_parts(b, n) })
        });
        let layout = dt.tex.level(dt.mip).map(|l| {
            crate::types::plane_layout(dt.tex.format, wgpu::TextureAspect::All, l.width, l.height)
        });
        let row_base = layout.map(|pl| {
            dt.layer as usize * pl.storage_layer_stride + py as usize * pl.storage_row_bytes
        });
        let mut run_start: Option<u32> = None;
        let mut push_pass =
            |pass: bool, px: u32, runs: &mut Vec<(u32, u32)>| match (pass, run_start) {
                (true, None) => run_start = Some(px),
                (false, Some(s)) => {
                    runs.push((s, px));
                    run_start = None;
                }
                _ => {}
            };
        match (band, layout, row_base) {
            (Some(data), Some(pl), Some(rb)) => {
                let (stride, soff, need4) = match dt.tex.format {
                    wgpu::TextureFormat::Stencil8 => (1usize, 0usize, false),
                    wgpu::TextureFormat::Depth32FloatStencil8 => (8, 4, false),
                    wgpu::TextureFormat::Depth24PlusStencil8 => (4, 0, true),
                    _ => (pl.block_bytes, pl.offset_in_texel, false),
                };
                let mut off = rb + x0 as usize * pl.block_bytes + soff;
                for px in x0..x1 {
                    let v = if need4 {
                        if off + 4 <= data.len() {
                            data[off] as u32
                        } else {
                            tex::stencil_read(&dt.tex, dt.mip, px, py, dt.layer) as u32
                        }
                    } else if off < data.len() {
                        data[off] as u32
                    } else {
                        tex::stencil_read(&dt.tex, dt.mip, px, py, dt.layer) as u32
                    };
                    off += stride;
                    let pass = match cmp {
                        wgpu::CompareFunction::Equal => (v & read_mask) == want,
                        wgpu::CompareFunction::NotEqual => (v & read_mask) != want,
                        other => compare_fn(other, (v & read_mask) as f32, refr as f32),
                    };
                    push_pass(pass, px, &mut runs);
                }
            }
            _ => {
                for px in x0..x1 {
                    let v = tex::stencil_read(&dt.tex, dt.mip, px, py, dt.layer) as u32;
                    let pass = match cmp {
                        wgpu::CompareFunction::Equal => (v & read_mask) == want,
                        wgpu::CompareFunction::NotEqual => (v & read_mask) != want,
                        other => compare_fn(other, (v & read_mask) as f32, refr as f32),
                    };
                    push_pass(pass, px, &mut runs);
                }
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
    if !matches!(
        tex.format,
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
    ) || target_state.write_mask != wgpu::ColorWrites::ALL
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
                let mode = if is_premult {
                    crate::blend::U8Blend::SrcOverAlpha
                } else {
                    crate::blend::U8Blend::Plus
                };
                with_texel_segment(target, x0, x1, py, |seg| {
                    let mut src_chunk = [0u8; 256];
                    for (ci, dst_chunk) in seg.chunks_mut(256).enumerate() {
                        let base_x = x0 + (ci * 64) as u32;
                        let n = dst_chunk.len() / 4;
                        for i in 0..n {
                            src_chunk[i * 4..i * 4 + 4]
                                .copy_from_slice(&enc_px(lerp(base_x as u32 + i as u32)));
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
    if outcome_a.killed
        || outcome_b.killed
        || outcome_a.failed
        || outcome_b.failed
        || x1 <= x0
        || xb <= xa
    {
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
                    tex::depth_write(
                        &dt.tex,
                        dt.mip,
                        px,
                        py,
                        dt.layer,
                        (d + bias).clamp(0.0, 1.0),
                    );
                }
            }
        }
    }
    occlusion_counter.fetch_add(
        runs.iter().map(|(a, b)| (*b - *a) as u64).sum(),
        Ordering::Relaxed,
    );
    let Some(frag) = &pipeline.fragment else {
        return;
    };
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let Some(state_opt) = frag.targets.get(i) else {
            continue;
        };
        let Some(target_state) = state_opt else {
            continue;
        };
        let Some(ca) = outcome_a
            .colors
            .iter()
            .find(|(l, _)| *l == i as u32)
            .map(|(_, c)| *c)
        else {
            continue;
        };
        let Some(cb) = outcome_b
            .colors
            .iter()
            .find(|(l, _)| *l == i as u32)
            .map(|(_, c)| *c)
        else {
            continue;
        };
        for &(rx0, rx1) in &runs {
            blend_affine_span_write(
                target,
                target_state,
                ca,
                cb,
                xa,
                xb,
                ctx.blend_constant,
                rx0,
                rx1,
                py,
            );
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
                    tex::depth_write(
                        &dt.tex,
                        dt.mip,
                        px,
                        py,
                        dt.layer,
                        (d + bias).clamp(0.0, 1.0),
                    );
                }
            }
        }
    }
    occlusion_counter.fetch_add(
        runs.iter().map(|(a, b)| (*b - *a) as u64).sum(),
        Ordering::Relaxed,
    );
    if let (Some(dt), Some(ds)) = (depth_target, pipeline.depth_stencil.as_ref()) {
        if tex::is_stencil(dt.tex.format) {
            let face = if front_facing {
                &ds.stencil.front
            } else {
                &ds.stencil.back
            };
            if face.pass_op != wgpu::StencilOperation::Keep {
                let refr = ctx.stencil_reference;
                let write_mask = ds.stencil.write_mask;
                for &(rx0, rx1) in &runs {
                    apply_stencil_op_span(dt, refr, write_mask, face.pass_op, rx0, rx1, py);
                }
            }
        }
    }
    let Some(frag) = &pipeline.fragment else {
        return;
    };
    // Transparent-zero outcome under premultiplied/plus blending leaves
    // the destination untouched: skip the span blend entirely.
    let identity_zero = frag.targets.iter().enumerate().all(|(i, state_opt)| {
        let Some(ts) = state_opt else { return true };
        let Some(color) = outcome
            .colors
            .iter()
            .find(|(l, _)| *l == i as u32)
            .map(|(_, c)| c)
        else {
            return true;
        };
        if *color != [0.0, 0.0, 0.0, 0.0] {
            return false;
        }
        let Some(blend) = &ts.blend else { return false };
        let is_premult = blend.color.src_factor == wgpu::BlendFactor::One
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
        let Some(state_opt) = frag.targets.get(i) else {
            continue;
        };
        let Some(target_state) = state_opt else {
            continue;
        };
        let Some(color) = outcome
            .colors
            .iter()
            .find(|(l, _)| *l == i as u32)
            .map(|(_, c)| c)
        else {
            continue;
        };
        for &(rx0, rx1) in &runs {
            blend_span_write(
                target,
                target_state,
                *color,
                outcome
                    .second
                    .iter()
                    .find(|(l, _)| *l == i as u32)
                    .map(|(_, c)| *c),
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
    let face = if front_facing {
        &ds.stencil.front
    } else {
        &ds.stencil.back
    };
    let read_mask = ds.stencil.read_mask;
    let write_mask = ds.stencil.write_mask;
    let has_stencil = tex::is_stencil(tex.format);
    let stored_stencil = if has_stencil {
        tex::stencil_read(tex, mip, px, py, layer) as u32
    } else {
        0
    };
    let stencil_ref = stencil_ref_in;
    let stencil_pass = if has_stencil {
        compare_fn(
            face.compare,
            (stored_stencil & read_mask) as f32,
            (stencil_ref & read_mask) as f32,
        )
    } else {
        true
    };
    if has_stencil && !stencil_pass {
        apply_stencil_op(
            tex,
            mip,
            px,
            py,
            layer,
            face.fail_op,
            stored_stencil,
            stencil_ref,
            write_mask,
        );
        return false;
    }
    let depth_pass = match ds.depth_compare {
        None | Some(wgpu::CompareFunction::Always) => true,
        Some(c) => compare_fn(c, biased, tex::depth_read(tex, mip, px, py, layer)),
    };
    if !depth_pass {
        if has_stencil {
            apply_stencil_op(
                tex,
                mip,
                px,
                py,
                layer,
                face.depth_fail_op,
                stored_stencil,
                stencil_ref,
                write_mask,
            );
        }
        return false;
    }
    if has_stencil {
        apply_stencil_op(
            tex,
            mip,
            px,
            py,
            layer,
            face.pass_op,
            stored_stencil,
            stencil_ref,
            write_mask,
        );
    }
    if ds.depth_write_enabled.unwrap_or(false) {
        tex::depth_write(tex, mip, px, py, layer, biased);
    }
    true
}

fn apply_stencil_op_span(
    target: &TargetInfo,
    reference: u32,
    write_mask: u32,
    op: wgpu::StencilOperation,
    x0: u32,
    x1: u32,
    py: u32,
) {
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

fn apply_stencil_op(
    tex: &TextureInner,
    mip: u32,
    x: u32,
    y: u32,
    layer: u32,
    op: wgpu::StencilOperation,
    stored: u32,
    reference: u32,
    write_mask: u32,
) {
    use wgpu::StencilOperation::*;
    if op == Keep {
        return;
    }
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

fn factor_vec(
    f: wgpu::BlendFactor,
    src: [f32; 4],
    dst: [f32; 4],
    src1: Option<[f32; 4]>,
    blend_color: [f32; 4],
) -> [f32; 4] {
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
        OneMinusConstant => [
            1.0 - blend_color[0],
            1.0 - blend_color[1],
            1.0 - blend_color[2],
            1.0 - blend_color[3],
        ],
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

fn alpha_byte_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<Box<[f32; 256]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([0.0f32; 256]);
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = i as f32 / 255.0;
        }
        t
    })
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
    if target_state.write_mask == wgpu::ColorWrites::empty() {
        return;
    }
    // Fast path for blend=None on u8 formats: encode and store directly.
    if target_state.blend.is_none() && target_state.write_mask == wgpu::ColorWrites::ALL {
        let srgb = matches!(
            tex.format,
            wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let plain = matches!(
            tex.format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        );
        if srgb || plain {
            let Some(level) = tex.level(target.mip) else {
                return;
            };
            let off = tex::texel_offset(tex, target.mip, px, py, target.layer);
            let enc = |x: f32| {
                let v = if srgb { tex::linear_to_srgb(x) } else { x };
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let enca = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
            let bgra = matches!(
                tex.format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            );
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
    if matches!(
        tex.format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    ) && target_state.write_mask == wgpu::ColorWrites::ALL
    {
        if let Some(blend) = &target_state.blend {
            let is_premult = blend.color.src_factor == wgpu::BlendFactor::One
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
                let table = srgb_byte_table();
                let Some(level) = tex.level(target.mip) else {
                    return;
                };
                let off = tex::texel_offset(tex, target.mip, px, py, target.layer);
                let bgra = tex.format == wgpu::TextureFormat::Bgra8UnormSrgb;
                let compute = |dst_px: [u8; 4]| -> [u8; 4] {
                    let (dr, dg, db, da) = if bgra {
                        (
                            table[dst_px[2] as usize],
                            table[dst_px[1] as usize],
                            table[dst_px[0] as usize],
                            dst_px[3] as f32 / 255.0,
                        )
                    } else {
                        (
                            table[dst_px[0] as usize],
                            table[dst_px[1] as usize],
                            table[dst_px[2] as usize],
                            dst_px[3] as f32 / 255.0,
                        )
                    };
                    let (or_, og, ob, oa) = if is_premult {
                        let ia = 1.0 - color[3];
                        (
                            color[0] + dr * ia,
                            color[1] + dg * ia,
                            color[2] + db * ia,
                            color[3] + da * ia,
                        )
                    } else {
                        (color[0] + dr, color[1] + dg, color[2] + db, color[3] + da)
                    };
                    let enc =
                        |x: f32| (tex::linear_to_srgb(x).clamp(0.0, 1.0) * 255.0).round() as u8;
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
    if matches!(
        tex.format,
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
    ) && target_state.write_mask == wgpu::ColorWrites::ALL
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
                let Some(level) = tex.level(target.mip) else {
                    return;
                };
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
                            crate::blend::src_alpha_over_pixel(&mut dst_px, &src_px);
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
                        crate::blend::src_alpha_over_pixel(&mut dst_px, &src_px);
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
    let Some(level) = tex.level(target.mip) else {
        return;
    };
    let off = tex::texel_offset(tex, target.mip, px, py, target.layer);
    let result: [f32; 4] = {
        let dst_bytes: Vec<u8> = {
            if let Some((base, blen)) = tex::band_acquire_read(level) {
                let data: &[u8] = unsafe { std::slice::from_raw_parts(base, blen) };
                let end = (off + texel_bytes(tex.format)).min(data.len());
                if off >= data.len() {
                    vec![0u8; texel_bytes(tex.format)]
                } else {
                    let mut v = data[off..end].to_vec();
                    v.resize(texel_bytes(tex.format), 0);
                    v
                }
            } else {
                let data = level.data.lock().unwrap();
                let end = (off + texel_bytes(tex.format)).min(data.len());
                if off >= data.len() {
                    vec![0u8; texel_bytes(tex.format)]
                } else {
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
                let bc = [
                    blend_constant.r as f32,
                    blend_constant.g as f32,
                    blend_constant.b as f32,
                    blend_constant.a as f32,
                ];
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
        if !mask.contains(wgpu::ColorWrites::RED) {
            result[0] = dst[0];
        }
        if !mask.contains(wgpu::ColorWrites::GREEN) {
            result[1] = dst[1];
        }
        if !mask.contains(wgpu::ColorWrites::BLUE) {
            result[2] = dst[2];
        }
        if !mask.contains(wgpu::ColorWrites::ALPHA) {
            result[3] = dst[3];
        }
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

pub fn present_surface(
    state: &Arc<DeviceState>,
    detail: &SurfaceOutputDetailBody,
    damage: &[wgpu::Rect<u32>],
) {
    if detail.surface.discarded.swap(false, Ordering::SeqCst) {
        return;
    }
    let Some(texture) = &detail.texture else {
        return;
    };
    let Some(cfg) = detail.surface.config.lock().unwrap().clone() else {
        return;
    };
    let (w, h, _) = texture.level_dims(0);
    if w == 0 || h == 0 {
        return;
    }
    if detail.surface.sb_context_failed.load(Ordering::SeqCst) {
        return;
    }
    let mut ctx_guard = detail.surface.sb_context.lock().unwrap();
    if ctx_guard.is_none() {
        let display = detail
            .surface
            .display
            .unwrap_or(crate::types::WrapDisplay(None));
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
    if surface
        .resize(
            std::num::NonZeroU32::new(w).unwrap(),
            std::num::NonZeroU32::new(h).unwrap(),
        )
        .is_err()
    {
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
                    tex::decode_texel_linear(
                        texture.format,
                        &data[off..off + texel_bytes(texture.format)],
                    )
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
