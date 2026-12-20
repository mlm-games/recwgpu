use std::collections::HashMap;

use naga::ir::{Binding, BuiltIn, Expression, Interpolation, MathFunction, TypeInner};
use naga::{Arena, Handle};

use crate::interp::Val;
use crate::jit::Lane;

#[derive(Clone, Copy, Debug)]
pub struct DLane {
    pub lo: f64,
    pub hi: f64,
    pub dx: (f64, f64),
    pub dy: (f64, f64),
    pub konst: bool,
    pub kind: Lane,
}

impl DLane {
    fn konst(kind: Lane, v: f64) -> Self {
        DLane {
            lo: v,
            hi: v,
            dx: (0.0, 0.0),
            dy: (0.0, 0.0),
            konst: true,
            kind,
        }
    }
    fn deriv_max(&self) -> f64 {
        self.dx
            .0
            .abs()
            .max(self.dx.1.abs())
            .max(self.dy.0.abs())
            .max(self.dy.1.abs())
    }
    fn fwidth_bound(&self) -> f64 {
        self.dx.0.abs().max(self.dx.1.abs()) + self.dy.0.abs().max(self.dy.1.abs())
    }
}

fn find_varying<'v>(verts: &'v [(u32, Val)], location: u32) -> Option<&'v Val> {
    verts.iter().find(|(l, _)| *l == location).map(|(_, v)| v)
}

fn count_scalars(v: &Val) -> usize {
    match v {
        Val::Vec(e) | Val::Arr(e) | Val::Struct(e) => e.iter().map(count_scalars).sum(),
        Val::Mat { elems, .. } => elems.iter().map(count_scalars).sum(),
        _ => 1,
    }
}

fn scalar_f64_at(v: &Val, idx: usize) -> Option<f64> {
    match v {
        Val::Vec(e) | Val::Arr(e) | Val::Struct(e) => {
            let mut rest = idx;
            for elem in e {
                let n = count_scalars(elem);
                if rest < n {
                    return scalar_f64_at(elem, rest);
                }
                rest -= n;
            }
            None
        }
        Val::Mat { elems, .. } => {
            let mut rest = idx;
            for elem in elems {
                let n = count_scalars(elem);
                if rest < n {
                    return scalar_f64_at(elem, rest);
                }
                rest -= n;
            }
            None
        }
        _ => {
            if idx == 0 {
                Some(v.as_f64())
            } else {
                None
            }
        }
    }
}

fn widen(lo: f64, hi: f64) -> (f64, f64) {
    let e = (hi - lo).abs() * 1e-9 + 1e-12;
    (lo - e, hi + e)
}

fn iv(lo: f64, hi: f64) -> (f64, f64) {
    widen(lo.min(hi), lo.max(hi))
}

fn madd(a: &DLane, b: &DLane, kind: Lane, konst: bool) -> DLane {
    let (lo, hi) = iv(a.lo + b.lo, a.hi + b.hi);
    DLane {
        lo,
        hi,
        dx: (a.dx.0 + b.dx.0, a.dx.1 + b.dx.1),
        dy: (a.dy.0 + b.dy.0, a.dy.1 + b.dy.1),
        konst,
        kind,
    }
}

fn msub(a: &DLane, b: &DLane, kind: Lane, konst: bool) -> DLane {
    let (lo, hi) = iv(a.lo - b.hi, a.hi - b.lo);
    DLane {
        lo,
        hi,
        dx: (a.dx.0 - b.dx.1, a.dx.1 - b.dx.0),
        dy: (a.dy.0 - b.dy.1, a.dy.1 - b.dy.0),
        konst,
        kind,
    }
}

fn mmul(a: &DLane, b: &DLane, kind: Lane, konst: bool) -> DLane {
    let prods = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
    let lo = prods.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = prods.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = iv(lo, hi);
    let bound = |ga: (f64, f64), gb: (f64, f64), va: (f64, f64), vb: (f64, f64)| {
        let amax = va.0.abs().max(va.1.abs());
        let bmax = vb.0.abs().max(vb.1.abs());
        let g = amax * gb.0.abs().max(gb.1.abs()) + bmax * ga.0.abs().max(ga.1.abs());
        (-g, g)
    };
    DLane {
        lo,
        hi,
        dx: bound(a.dx, b.dx, (a.lo, a.hi), (b.lo, b.hi)),
        dy: bound(a.dy, b.dy, (a.lo, a.hi), (b.lo, b.hi)),
        konst,
        kind,
    }
}

fn mdiv(a: &DLane, b: &DLane, kind: Lane, konst: bool) -> Option<DLane> {
    if b.lo <= 0.0 && b.hi >= 0.0 {
        return None;
    }
    let quots = [a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi];
    if quots.iter().any(|q| !q.is_finite()) {
        return None;
    }
    let lo = quots.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = quots.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = iv(lo, hi);
    let bmin = b.lo.abs().min(b.hi.abs());
    if bmin == 0.0 {
        return None;
    }
    let bound = |ga: (f64, f64), gb: (f64, f64)| {
        let amax = a.lo.abs().max(a.hi.abs());
        let g = (ga.0.abs().max(ga.1.abs()) * b.lo.abs().max(b.hi.abs())
            + amax * gb.0.abs().max(gb.1.abs()))
            / (bmin * bmin);
        (-g, g)
    };
    Some(DLane {
        lo,
        hi,
        dx: bound(a.dx, b.dx),
        dy: bound(a.dy, b.dy),
        konst,
        kind,
    })
}

fn mtrig(x: &DLane, f: fn(f64) -> f64, critical: f64) -> Option<DLane> {
    if !x.lo.is_finite() || !x.hi.is_finite() {
        return None;
    }
    let (a, b) = (f(x.lo), f(x.hi));
    let (mut lo, mut hi) = (a.min(b), a.max(b));
    let period = std::f64::consts::PI;
    let k0 = ((x.lo - critical) / period).ceil();
    let k1 = ((x.hi - critical) / period).floor();
    if k0 <= k1 {
        lo = -1.0;
        hi = 1.0;
    }
    let (lo, hi) = iv(lo, hi);
    if x.konst {
        return Some(DLane { lo, hi, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: x.kind });
    }
    let m = x.dx.0.abs().max(x.dx.1.abs());
    let my = x.dy.0.abs().max(x.dy.1.abs());
    Some(DLane { lo, hi, dx: (-m, m), dy: (-my, my), konst: false, kind: x.kind })
}

fn mpow_int(x: &DLane, n: f64) -> Option<DLane> {
    if !x.lo.is_finite() || !x.hi.is_finite() || n < 1.0 || n.fract() != 0.0 {
        return None;
    }
    let f = |v: f64| v.powf(n);
    let (a, b) = (f(x.lo), f(x.hi));
    let (mut lo, mut hi) = (a.min(b), a.max(b));
    if x.lo < 0.0 && x.hi > 0.0 {
        lo = 0.0;
        hi = hi.max(0.0);
    }
    let (lo, hi) = iv(lo, hi);
    if x.konst {
        return Some(DLane { lo, hi, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: x.kind });
    }
    let slope = |v: f64| (n * v.powf(n - 1.0)).abs();
    let s = slope(x.lo).max(slope(x.hi));
    if !s.is_finite() {
        return None;
    }
    Some(DLane { lo, hi, dx: (x.dx.0 * s, x.dx.1 * s), dy: (x.dy.0 * s, x.dy.1 * s), konst: false, kind: x.kind })
}

fn math_sign(x: &DLane) -> Option<DLane> {
    if !x.lo.is_finite() || !x.hi.is_finite() {
        return None;
    }
    let value = if x.lo > 0.0 {
        1.0
    } else if x.hi < 0.0 {
        -1.0
    } else if x.lo == 0.0 && x.hi == 0.0 {
        0.0
    } else {
        return None;
    };
    Some(DLane { lo: value, hi: value, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: x.kind })
}

fn math_cross(a: &[DLane], b: &[DLane]) -> Option<Vec<DLane>> {
    if a.len() != 3 || b.len() != 3 {
        return None;
    }
    let (ax, ay, az) = (a[0], a[1], a[2]);
    let (bx, by, bz) = (b[0], b[1], b[2]);
    let kind = ax.kind;
    let cx = msub(&mmul(&ay, &bz, kind, false), &mmul(&az, &by, kind, false), kind, false);
    let cy = msub(&mmul(&az, &bx, kind, false), &mmul(&ax, &bz, kind, false), kind, false);
    let cz = msub(&mmul(&ax, &by, kind, false), &mmul(&ay, &bx, kind, false), kind, false);
    Some(vec![cx, cy, cz])
}

fn mlen(a: &[DLane]) -> DLane {
    let mut slo = 0.0f64;
    let mut shi = 0.0f64;
    for v in a {
        let term_lo = if v.lo <= 0.0 && v.hi >= 0.0 {
            0.0
        } else {
            v.lo.abs().min(v.hi.abs()).powi(2)
        };
        let term_hi = v.lo.abs().max(v.hi.abs()).powi(2);
        slo += term_lo;
        shi += term_hi;
    }
    let (lo, hi) = iv(slo.sqrt(), shi.sqrt());
    // Euclidean derivative bound: |grad length(v)| <= |grad v|_2 per axis.
    let mut ex = 0.0f64;
    let mut ey = 0.0f64;
    for v in a {
        ex += v.dx.0.abs().max(v.dx.1.abs()).powi(2);
        ey += v.dy.0.abs().max(v.dy.1.abs()).powi(2);
    }
    let bx = ex.sqrt();
    let by = ey.sqrt();
    DLane {
        lo,
        hi,
        dx: (-bx, bx),
        dy: (-by, by),
        konst: a.iter().all(|v| v.konst),
        kind: a.first().map(|v| v.kind).unwrap_or(Lane::F32),
    }
}

fn mneg(x: &DLane) -> DLane {
    DLane {
        lo: -x.hi,
        hi: -x.lo,
        dx: (-x.dx.1, -x.dx.0),
        dy: (-x.dy.1, -x.dy.0),
        konst: x.konst,
        kind: x.kind,
    }
}

fn face_forward(a: &[DLane], b: &[DLane], c: &[DLane]) -> Option<Vec<DLane>> {
    let n = a.len().max(b.len()).max(c.len());
    let at = |v: &[DLane], i: usize| if v.len() == 1 { v[0] } else { v[i] };
    let (mut dot_lo, mut dot_hi) = (0.0f64, 0.0f64);
    for i in 0..n {
        let x = at(c, i);
        let y = at(b, i);
        let prods = [x.lo * y.lo, x.lo * y.hi, x.hi * y.lo, x.hi * y.hi];
        dot_lo += prods.iter().cloned().fold(f64::INFINITY, f64::min);
        dot_hi += prods.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = at(a, i);
        if dot_hi < 0.0 {
            out.push(x);
        } else if dot_lo >= 0.0 {
            out.push(mneg(&x));
        } else {
            let bound = x.lo.abs().max(x.hi.abs());
            let (dx, dy) = (x.dx.0.abs().max(x.dx.1.abs()), x.dy.0.abs().max(x.dy.1.abs()));
            out.push(DLane {
                lo: -bound,
                hi: bound,
                dx: (-dx, dx),
                dy: (-dy, dy),
                konst: false,
                kind: x.kind,
            });
        }
    }
    Some(out)
}

fn dot_bounds(a: &[DLane], b: &[DLane]) -> Option<(f64, f64, (f64, f64), (f64, f64))> {
    if a.len() != b.len() {
        return None;
    }
    let (mut lo, mut hi) = (0.0f64, 0.0f64);
    let (mut dx_lo, mut dx_hi, mut dy_lo, mut dy_hi) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mul = |p: (f64, f64), q: (f64, f64)| {
        let vals = [p.0 * q.0, p.0 * q.1, p.1 * q.0, p.1 * q.1];
        (
            vals.iter().cloned().fold(f64::INFINITY, f64::min),
            vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    for (x, y) in a.iter().zip(b) {
        let prods = [x.lo * y.lo, x.lo * y.hi, x.hi * y.lo, x.hi * y.hi];
        lo += prods.iter().cloned().fold(f64::INFINITY, f64::min);
        hi += prods.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for (axis, (dlo, dhi)) in [x.dx, x.dy].into_iter().enumerate() {
            let e = [y.dx, y.dy][axis];
            let t1 = mul((dlo, dhi), (y.lo, y.hi));
            let t2 = mul((x.lo, x.hi), e);
            if axis == 0 {
                dx_lo += t1.0 + t2.0;
                dx_hi += t1.1 + t2.1;
            } else {
                dy_lo += t1.0 + t2.0;
                dy_hi += t1.1 + t2.1;
            }
        }
    }
    Some((lo, hi, (dx_lo, dx_hi), (dy_lo, dy_hi)))
}

fn reflect(i: &[DLane], n: &[DLane]) -> Option<Vec<DLane>> {
    let (dlo, dhi, dx, dy) = dot_bounds(n, i)?;
    let kind = i.first().map(|v| v.kind).unwrap_or(Lane::F32);
    let two_dot = DLane {
        lo: 2.0 * dlo,
        hi: 2.0 * dhi,
        dx: (2.0 * dx.0, 2.0 * dx.1),
        dy: (2.0 * dy.0, 2.0 * dy.1),
        konst: false,
        kind,
    };
    let mut out = Vec::with_capacity(i.len());
    for (incident, normal) in i.iter().zip(n) {
        let scaled = mmul(&two_dot, normal, kind, false);
        out.push(msub(incident, &scaled, kind, false));
    }
    Some(out)
}

fn matan2(y: &DLane, x: &DLane) -> Option<DLane> {
    if !y.lo.is_finite() || !y.hi.is_finite() || !x.lo.is_finite() || !x.hi.is_finite() {
        return None;
    }
    let through_origin = x.lo <= 0.0 && x.hi >= 0.0 && y.lo <= 0.0 && y.hi >= 0.0;
    let across_branch = y.lo < 0.0 && y.hi > 0.0 && x.hi < 0.0;
    let (lo, hi) = if through_origin || across_branch {
        (-std::f64::consts::PI, std::f64::consts::PI)
    } else {
        let corners = [y.lo.atan2(x.lo), y.lo.atan2(x.hi), y.hi.atan2(x.lo), y.hi.atan2(x.hi)];
        (
            corners.iter().cloned().fold(f64::INFINITY, f64::min),
            corners.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let (lo, hi) = iv(lo, hi);
    if y.konst && x.konst {
        return Some(DLane { lo, hi, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: y.kind });
    }
    let nearest2 = |a: f64, b: f64| if a <= 0.0 && b >= 0.0 { 0.0 } else { a.abs().min(b.abs()).powi(2) };
    let r2 = nearest2(x.lo, x.hi) + nearest2(y.lo, y.hi);
    if r2 <= 0.0 {
        return None;
    }
    let d_y = x.lo.abs().max(x.hi.abs()) / r2;
    let d_x = y.lo.abs().max(y.hi.abs()) / r2;
    let combine = |dy: (f64, f64), dx: (f64, f64)| {
        let sy = (dy.0.min(dy.1) * d_y, dy.0.max(dy.1) * d_y);
        let sx = (dx.0.min(dx.1) * d_x, dx.0.max(dx.1) * d_x);
        (sy.0 + sx.0, sy.1 + sx.1)
    };
    Some(DLane {
        lo,
        hi,
        dx: combine(y.dx, x.dx),
        dy: combine(y.dy, x.dy),
        konst: false,
        kind: y.kind,
    })
}

fn mdiscrete(x: &DLane, f: fn(f64) -> f64, same_step: fn(f64, f64) -> bool) -> Option<DLane> {
    if !x.lo.is_finite() || !x.hi.is_finite() || !same_step(x.lo, x.hi) {
        return None;
    }
    let v = f(x.lo);
    Some(DLane {
        lo: v,
        hi: v,
        dx: (0.0, 0.0),
        dy: (0.0, 0.0),
        konst: true,
        kind: x.kind,
    })
}

fn mmonotone(x: &DLane, f: fn(f64) -> f64, slope: fn(f64, f64) -> f64) -> Option<DLane> {
    if !x.lo.is_finite() || !x.hi.is_finite() {
        return None;
    }
    let (lo, hi) = (f(x.lo), f(x.hi));
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let (lo, hi) = iv(lo.min(hi), lo.max(hi));
    if x.konst {
        return Some(DLane {
            lo,
            hi,
            dx: (0.0, 0.0),
            dy: (0.0, 0.0),
            konst: true,
            kind: x.kind,
        });
    }
    let s = slope(x.lo, x.hi);
    if !s.is_finite() {
        return None;
    }
    Some(DLane {
        lo,
        hi,
        dx: (x.dx.0 * s, x.dx.1 * s),
        dy: (x.dy.0 * s, x.dy.1 * s),
        konst: false,
        kind: x.kind,
    })
}

fn mabs(a: &DLane) -> DLane {
    let (lo, hi) = if a.lo >= 0.0 {
        (a.lo, a.hi)
    } else if a.hi <= 0.0 {
        (-a.hi, -a.lo)
    } else {
        (0.0, a.lo.abs().max(a.hi.abs()))
    };
    let (lo, hi) = iv(lo, hi);
    let (dx, dy) = if a.lo >= 0.0 {
        (a.dx, a.dy)
    } else if a.hi <= 0.0 {
        ((-a.dx.1, -a.dx.0), (-a.dy.1, -a.dy.0))
    } else {
        let bx = a.dx.0.abs().max(a.dx.1.abs());
        let by = a.dy.0.abs().max(a.dy.1.abs());
        ((-bx, bx), (-by, by))
    };
    DLane {
        lo,
        hi,
        dx,
        dy,
        konst: a.konst,
        kind: a.kind,
    }
}

pub struct CertifyCtx<'a> {
    pub module: &'a naga::Module,
    pub arena: &'a Arena<Expression>,
    pub entry_idx: usize,
    pub x0: i32,
    pub x1: i32,
    pub y0: i32,
    pub y1: i32,
    pub prim_index: u32,
    pub front_facing: bool,
    pub verts_varyings: &'a [&'a [(u32, Val)]],
    pub verts_depth01: [f32; 3],
    pub verts_inv_w: [f32; 3],
    pub interp_map: &'a [(u32, Option<Interpolation>)],
    pub bindings: Option<&'a crate::interp::Bindings>,
}

struct Frame<'a> {
    arena: &'a Arena<Expression>,
    arg_tys: Vec<crate::jit::JType>,
    arg_lanes: Vec<Vec<DLane>>,
    locals: HashMap<usize, Vec<DLane>>,
    cache: Vec<Option<Vec<DLane>>>,
    call_results: HashMap<usize, Vec<DLane>>,
}

struct Evaluator<'a> {
    ctx: &'a CertifyCtx<'a>,
    global_cache: Vec<Option<Vec<DLane>>>,
    frames: Vec<Frame<'a>>,
    uniform_cache: HashMap<usize, Vec<DLane>>,
}

pub fn certify_constant(ctx: &CertifyCtx) -> bool {
    let mut ev = Evaluator {
        ctx,
        global_cache: vec![None; ctx.module.global_expressions.len()],
        frames: Vec::new(),
        uniform_cache: HashMap::new(),
    };
    let entry = &ctx.module.entry_points[ctx.entry_idx];
    let Some(arg_lanes) = ev.build_args() else {
        return false;
    };
    let func = &entry.function;
    if ev.push_frame(func, arg_lanes).is_none() {
        return false;
    }
    let mut returned: Option<Vec<DLane>> = None;
    match ev.run_block(&func.body, &mut returned) {
        Some(true) => {}
        _ => return false,
    }
    match returned {
        Some(lanes) => lanes.iter().all(|l| l.konst),
        None => false,
    }
}

impl<'a> Evaluator<'a> {
    fn build_args(&self) -> Option<Vec<Vec<DLane>>> {
        let entry = &self.ctx.module.entry_points[self.ctx.entry_idx];
        let mut out = Vec::with_capacity(entry.function.arguments.len());
        for arg in &entry.function.arguments {
            out.push(self.arg_duals(arg.ty, arg.binding.as_ref())?);
        }
        Some(out)
    }

    fn arg_duals(
        &self,
        ty: Handle<naga::ir::Type>,
        binding: Option<&Binding>,
    ) -> Option<Vec<DLane>> {
        let module = self.ctx.module;
        if let Some(b) = binding {
            match b {
                Binding::BuiltIn(BuiltIn::Position { .. }) => {
                    let x_lane = DLane {
                        lo: self.ctx.x0 as f64 + 0.5,
                        hi: (self.ctx.x1 - 1) as f64 + 0.5,
                        dx: (1.0, 1.0),
                        dy: (0.0, 0.0),
                        konst: false,
                        kind: Lane::F32,
                    };
                    let y_lane = DLane {
                        lo: self.ctx.y0 as f64 + 0.5,
                        hi: (self.ctx.y1 - 1) as f64 + 0.5,
                        dx: (0.0, 0.0),
                        dy: (1.0, 1.0),
                        konst: false,
                        kind: Lane::F32,
                    };
                    let z_lo = self
                        .ctx
                        .verts_depth01
                        .iter()
                        .cloned()
                        .fold(f32::INFINITY, f32::min) as f64;
                    let z_hi = self
                        .ctx
                        .verts_depth01
                        .iter()
                        .cloned()
                        .fold(f32::NEG_INFINITY, f32::max) as f64;
                    let z_lane = DLane {
                        lo: z_lo,
                        hi: z_hi,
                        dx: (-1e18, 1e18),
                        dy: (-1e18, 1e18),
                        konst: z_lo == z_hi,
                        kind: Lane::F32,
                    };
                    let w_lo = self
                        .ctx
                        .verts_inv_w
                        .iter()
                        .cloned()
                        .fold(f32::INFINITY, f32::min) as f64;
                    let w_hi = self
                        .ctx
                        .verts_inv_w
                        .iter()
                        .cloned()
                        .fold(f32::NEG_INFINITY, f32::max) as f64;
                    let w_lane = DLane {
                        lo: w_lo,
                        hi: w_hi,
                        dx: (-1e18, 1e18),
                        dy: (-1e18, 1e18),
                        konst: w_lo == w_hi,
                        kind: Lane::F32,
                    };
                    return Some(vec![x_lane, y_lane, z_lane, w_lane]);
                }
                Binding::BuiltIn(BuiltIn::FrontFacing) => {
                    return Some(vec![DLane::konst(
                        Lane::Bool,
                        self.ctx.front_facing as u32 as f64,
                    )]);
                }
                Binding::BuiltIn(BuiltIn::PrimitiveIndex) => {
                    return Some(vec![DLane::konst(Lane::U32, self.ctx.prim_index as f64)]);
                }
                Binding::BuiltIn(BuiltIn::SampleIndex) => {
                    return Some(vec![DLane::konst(Lane::U32, 0.0)]);
                }
                Binding::BuiltIn(BuiltIn::SampleMask) => {
                    return Some(vec![DLane::konst(Lane::U32, u32::MAX as f64)]);
                }
                Binding::BuiltIn(BuiltIn::ViewIndex) => {
                    return Some(vec![DLane::konst(Lane::U32, 0.0)]);
                }
                Binding::BuiltIn(_) => return None,
                Binding::Location { location, .. } => {
                    let jt = crate::jit::jtype_of(module, ty)?;
                    let kinds = jt.lane_kinds();
                    let flat = crate::raster::interp_at(self.ctx.interp_map, *location);
                    let is_flat = matches!(flat, Some(Interpolation::Flat));
                    let first = find_varying(self.ctx.verts_varyings.first()?, *location)?;
                    let mut out = Vec::with_capacity(kinds.len());
                    for (li, kind) in kinds.iter().enumerate() {
                        let v0 = scalar_f64_at(first, li)?;
                        if !is_flat {
                            for verts in self.ctx.verts_varyings.iter().skip(1) {
                                let val = find_varying(verts, *location)?;
                                if scalar_f64_at(val, li)? != v0 {
                                    return None;
                                }
                            }
                        }
                        out.push(DLane::konst(*kind, v0));
                    }
                    return Some(out);
                }
            }
        }
        if let TypeInner::Struct { members, .. } = &module.types[ty].inner {
            let mut out = Vec::new();
            for m in members {
                out.extend(self.arg_duals(m.ty, m.binding.as_ref())?);
            }
            return Some(out);
        }
        None
    }

    fn push_frame(
        &mut self,
        func: &'a naga::ir::Function,
        arg_lanes: Vec<Vec<DLane>>,
    ) -> Option<()> {
        let module = self.ctx.module;
        let mut arg_tys = Vec::with_capacity(func.arguments.len());
        for a in &func.arguments {
            arg_tys.push(crate::jit::jtype_of(module, a.ty)?);
        }
        let arena = &func.expressions;
        self.frames.push(Frame {
            arena,
            arg_tys,
            arg_lanes,
            locals: HashMap::new(),
            cache: vec![None; arena.len()],
            call_results: HashMap::new(),
        });
        let inits: Vec<(usize, Option<Handle<Expression>>)> = func
            .local_variables
            .iter()
            .map(|(h, l)| (h.index(), l.init))
            .collect();
        for (idx, init) in inits {
            let v = match init {
                Some(h) => self.eval(arena, h)?,
                None => {
                    let local = func
                        .local_variables
                        .iter()
                        .find(|(h, _)| h.index() == idx)
                        .map(|(_, l)| l)?;
                    let pointee = crate::interp::pointee_handle(module, local.ty);
                    let jt = crate::jit::jtype_of(module, pointee)?;
                    jt.lane_kinds()
                        .iter()
                        .map(|k| DLane::konst(*k, 0.0))
                        .collect()
                }
            };
            self.frames.last_mut()?.locals.insert(idx, v);
        }
        Some(())
    }

    fn uniform_lanes(&mut self, g: Handle<naga::ir::GlobalVariable>) -> Option<Vec<DLane>> {
        if let Some(v) = self.uniform_cache.get(&g.index()) {
            return Some(v.clone());
        }
        let module = self.ctx.module;
        let global = &module.global_variables[g];
        if global.space != naga::ir::AddressSpace::Uniform {
            return None;
        }
        let binding = global.binding.as_ref()?;
        let bindings = self.ctx.bindings?;
        let crate::types::BoundResource::Buffer { buffer, offset, .. } =
            bindings.get(binding.group, binding.binding)?
        else {
            return None;
        };
        let pointee = crate::interp::pointee_handle(module, global.ty);
        let val = crate::interp::decode_value(
            module,
            crate::interp::Declar::Handle(pointee),
            &crate::interp::Backing::Buffer(buffer.clone(), *offset),
            0,
            crate::interp::Space::Uniform,
        );
        let jt = crate::jit::jtype_of(module, pointee)?;
        let kinds = jt.lane_kinds();
        let scalars = val.flat_scalars();
        if scalars.len() != kinds.len() {
            return None;
        }
        let lanes: Vec<DLane> = kinds
            .iter()
            .zip(scalars.iter())
            .map(|(k, s)| DLane::konst(*k, s.as_f64()))
            .collect();
        self.uniform_cache.insert(g.index(), lanes.clone());
        Some(lanes)
    }

    fn image_range(
        &self,
        arena: &Arena<Expression>,
        image_h: Handle<Expression>,
    ) -> Option<(f64, f64)> {
        let module = self.ctx.module;
        let g = match &arena[image_h] {
            Expression::GlobalVariable(g) => *g,
            _ => return None,
        };
        let global = &module.global_variables[g];
        let binding = global.binding.as_ref()?;
        let bindings = self.ctx.bindings?;
        let crate::types::BoundResource::TextureView(view) =
            bindings.get(binding.group, binding.binding)?
        else {
            return None;
        };
        let format = view.format;
        use wgpu::TextureFormat::*;
        if format.has_srgb_suffix() || crate::texture::is_depth(format) {
            return Some((0.0, 1.0));
        }
        Some(match format {
            R8Unorm | Rg8Unorm | Rgba8Unorm | Bgra8Unorm | R16Unorm | Rg16Unorm | Rgba16Unorm => {
                (0.0, 1.0)
            }
            R8Snorm | Rg8Snorm | Rgba8Snorm | R16Snorm | Rg16Snorm | Rgba16Snorm => (-1.0, 1.0),
            R32Float | Rg32Float | Rgba32Float | R16Float | Rg16Float | Rgba16Float => {
                (-1e30, 1e30)
            }
            _ => return None,
        })
    }

    fn run_block(
        &mut self,
        block: &naga::ir::Block,
        returned: &mut Option<Vec<DLane>>,
    ) -> Option<bool> {
        use naga::ir::Statement::*;
        for stmt in block.iter() {
            let arena = self.frames.last()?.arena;
            match stmt {
                Emit(range) => {
                    for h in range.clone() {
                        self.eval(arena, h)?;
                    }
                }
                Store { pointer, value } => {
                    let root = self.local_root(arena, *pointer)?;
                    let v = self.eval(arena, *value)?;
                    self.frames.last_mut()?.locals.insert(root, v);
                }
                Return { value } => {
                    *returned = match value {
                        Some(h) => Some(self.eval(arena, *h)?),
                        None => Some(Vec::new()),
                    };
                    return Some(true);
                }
                Block(b) => {
                    if self.run_block(b, returned)? {
                        return Some(true);
                    }
                }
                If {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond = self.eval(arena, *condition)?;
                    if cond.is_empty() || !cond.iter().all(|l| l.konst) {
                        return None;
                    }
                    let take = cond[0].lo != 0.0;
                    if !cond.iter().all(|l| (l.lo != 0.0) == take) {
                        return None;
                    }
                    if self.run_block(if take { accept } else { reject }, returned)? {
                        return Some(true);
                    }
                }
                Call {
                    function,
                    arguments,
                    result,
                } => {
                    let mut arg_vals = Vec::with_capacity(arguments.len());
                    for h in arguments {
                        arg_vals.push(self.eval(arena, *h)?);
                    }
                    if self.frames.len() >= 8 {
                        return None;
                    }
                    let module = self.ctx.module;
                    let func: &'a naga::ir::Function = module
                        .functions
                        .iter()
                        .find(|(h, _)| h.index() == function.index())
                        .map(|(_, f)| f)?;
                    self.push_frame(func, arg_vals)?;
                    let mut callee_returned: Option<Vec<DLane>> = None;
                    let diverted = self.run_block(&func.body, &mut callee_returned)?;
                    self.frames.pop();
                    let result_val = if diverted {
                        callee_returned?
                    } else if result.is_some() {
                        return None;
                    } else {
                        Vec::new()
                    };
                    let frame = self.frames.last_mut()?;
                    frame
                        .call_results
                        .insert(function.index(), result_val.clone());
                    if let Some(rh) = result {
                        if rh.index() < frame.cache.len() {
                            frame.cache[rh.index()] = Some(result_val);
                        }
                    }
                }
                _ => return None,
            }
        }
        Some(false)
    }

    fn local_root(&self, arena: &Arena<Expression>, h: Handle<Expression>) -> Option<usize> {
        match &arena[h] {
            Expression::LocalVariable(l) => Some(l.index()),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                self.local_root(arena, *base)
            }
            _ => None,
        }
    }

    fn ty_of_expr(
        &mut self,
        arena: &Arena<Expression>,
        h: Handle<Expression>,
    ) -> Option<crate::jit::JType> {
        match &arena[h] {
            Expression::FunctionArgument(i) => self
                .frames
                .last()
                .and_then(|f| f.arg_tys.get(*i as usize).cloned()),
            Expression::GlobalVariable(g) => {
                let global = &self.ctx.module.global_variables[*g];
                if global.space != naga::ir::AddressSpace::Uniform {
                    return None;
                }
                let pointee = crate::interp::pointee_handle(self.ctx.module, global.ty);
                crate::jit::jtype_of(self.ctx.module, pointee)
            }
            Expression::CallResult(f) => {
                let func = self
                    .ctx
                    .module
                    .functions
                    .iter()
                    .find(|(h, _)| h.index() == f.index())
                    .map(|(_, func)| func)?;
                let result = func.result.as_ref()?;
                crate::jit::jtype_of(self.ctx.module, result.ty)
            }
            Expression::ImageLoad { image, .. } => {
                crate::jit::texture_result_ty(self.ctx.module, arena, *image)
            }
            Expression::Load { pointer } => {
                let pt = self.ty_of_expr(arena, *pointer)?;
                match pt {
                    crate::jit::JType::Pointer(inner) => Some(*inner),
                    other => Some(other),
                }
            }
            Expression::AccessIndex { base, index } => {
                let bt = self.ty_of_expr(arena, *base)?;
                match &bt {
                    crate::jit::JType::Struct(members) => members.get(*index as usize).cloned(),
                    _ => crate::jit::elem_type(&bt),
                }
            }
            Expression::Access { base, .. } => {
                let bt = self.ty_of_expr(arena, *base)?;
                match &bt {
                    crate::jit::JType::Struct(_) => None,
                    _ => crate::jit::elem_type(&bt),
                }
            }
            Expression::Compose { ty, .. } => crate::jit::jtype_of(self.ctx.module, *ty),
            Expression::Swizzle { size, vector, .. } => {
                let vt = self.ty_of_expr(arena, *vector)?;
                let lane = vt.lane_kinds().first().copied()?;
                let n = match size {
                    naga::ir::VectorSize::Bi => 2,
                    naga::ir::VectorSize::Tri => 3,
                    naga::ir::VectorSize::Quad => 4,
                };
                Some(crate::jit::JType::Vector(n, lane))
            }
            Expression::Splat { size, value } => {
                let vt = self.ty_of_expr(arena, *value)?;
                let lane = vt.lane_kinds().first().copied()?;
                let n = match size {
                    naga::ir::VectorSize::Bi => 2,
                    naga::ir::VectorSize::Tri => 3,
                    naga::ir::VectorSize::Quad => 4,
                };
                Some(crate::jit::JType::Vector(n, lane))
            }
            Expression::Binary { op, left, right } => {
                let lt = self.ty_of_expr(arena, *left)?;
                let rt = self.ty_of_expr(arena, *right)?;
                let wider = if lt.lane_count() >= rt.lane_count() {
                    lt
                } else {
                    rt
                };
                use naga::ir::BinaryOperator::*;
                match op {
                    Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual => {
                        Some(shape_with_lane(&wider, Lane::Bool))
                    }
                    ShiftLeft | ShiftRight => Some(self.ty_of_expr(arena, *left)?),
                    _ => Some(wider),
                }
            }
            Expression::Unary { op, expr } => {
                let ot = self.ty_of_expr(arena, *expr)?;
                if matches!(op, naga::ir::UnaryOperator::LogicalNot) {
                    Some(shape_with_lane(&ot, Lane::Bool))
                } else {
                    Some(ot)
                }
            }
            Expression::Select { accept, .. } => self.ty_of_expr(arena, *accept),
            Expression::Derivative { expr, .. } => self.ty_of_expr(arena, *expr),
            Expression::Relational { fun, argument } => {
                let at = self.ty_of_expr(arena, *argument)?;
                match fun {
                    naga::ir::RelationalFunction::All | naga::ir::RelationalFunction::Any => {
                        Some(crate::jit::JType::Scalar(Lane::Bool))
                    }
                    _ => Some(shape_with_lane(&at, Lane::Bool)),
                }
            }
            Expression::As { expr, target } => {
                let ot = self.ty_of_expr(arena, *expr)?;
                let kind = Lane::from_scalar(target)?;
                Some(shape_with_lane(&ot, kind))
            }
            Expression::Math { fun, arg, arg1, .. } => {
                let at = self.ty_of_expr(arena, *arg)?;
                let b_ty = match arg1 {
                    Some(h) => Some(self.ty_of_expr(arena, *h)?),
                    None => None,
                };
                Some(math_result_shape(*fun, &at, b_ty))
            }
            Expression::Bitcast { ty, .. } => crate::jit::jtype_of(self.ctx.module, *ty),
            Expression::Literal(lit) => {
                use naga::ir::Literal;
                let lane = match lit {
                    Literal::F32(_) | Literal::F16(_) | Literal::AbstractFloat(_) => Lane::F32,
                    Literal::F64(_) => Lane::F64,
                    Literal::I32(_) => Lane::S32,
                    Literal::I16(_) => Lane::S16,
                    Literal::U16(_) => Lane::U16,
                    Literal::U32(_) => Lane::U32,
                    Literal::AbstractInt(_) => Lane::S32,
                    Literal::Bool(_) => Lane::Bool,
                    _ => return None,
                };
                Some(crate::jit::JType::Scalar(lane))
            }
            _ => None,
        }
    }

    fn eval(&mut self, arena: &Arena<Expression>, h: Handle<Expression>) -> Option<Vec<DLane>> {
        let is_global = std::ptr::eq(arena, &self.ctx.module.global_expressions);
        if is_global {
            if let Some(Some(v)) = self.global_cache.get(h.index()) {
                return Some(v.clone());
            }
            let v = self.eval_inner(arena, h)?;
            if h.index() < self.global_cache.len() {
                self.global_cache[h.index()] = Some(v.clone());
            }
            return Some(v);
        }
        {
            let frame = self.frames.last()?;
            if !std::ptr::eq(arena, frame.arena) {
                return None;
            }
            if let Some(Some(v)) = frame.cache.get(h.index()) {
                return Some(v.clone());
            }
        }
        let v = self.eval_inner(arena, h)?;
        let frame = self.frames.last_mut()?;
        if h.index() < frame.cache.len() {
            frame.cache[h.index()] = Some(v.clone());
        }
        Some(v)
    }

    fn eval_inner(
        &mut self,
        arena: &Arena<Expression>,
        h: Handle<Expression>,
    ) -> Option<Vec<DLane>> {
        use naga::ir::{BinaryOperator, Literal, RelationalFunction, UnaryOperator};
        let module = self.ctx.module;
        let expr = &arena[h];
        let out = match expr {
            Expression::Literal(lit) => {
                let (v, kind): (f64, Lane) = match lit {
                    Literal::F32(f) => (*f as f64, Lane::F32),
                    Literal::F64(f) => (*f, Lane::F64),
                    Literal::I32(i) => (*i as f64, Lane::S32),
                    Literal::U32(u) => (*u as f64, Lane::U32),
                    Literal::I64(i) => (*i as f64, Lane::S64),
                    Literal::U64(u) => (*u as f64, Lane::U64),
                    Literal::Bool(b) => (*b as u32 as f64, Lane::Bool),
                    Literal::F16(bits) => {
                        (crate::interp::half_to_f32(bits.to_bits()) as f64, Lane::F32)
                    }
                    Literal::I16(i) => (*i as f64, Lane::S16),
                    Literal::U16(u) => (*u as f64, Lane::U16),
                    Literal::AbstractInt(i) => (*i as f64, Lane::S32),
                    Literal::AbstractFloat(f) => (*f, Lane::F32),
                };
                vec![DLane::konst(kind, v)]
            }
            Expression::Constant(c) => {
                let init = module.constants[*c].init;
                self.eval(&module.global_expressions, init)?
            }
            Expression::ZeroValue(ty) => {
                let jt = crate::jit::jtype_of(module, *ty)?;
                jt.lane_kinds()
                    .iter()
                    .map(|k| DLane::konst(*k, 0.0))
                    .collect()
            }
            Expression::Compose { components, .. } => {
                let mut out = Vec::new();
                for c in components {
                    out.extend(self.eval(arena, *c)?);
                }
                out
            }
            Expression::Access { base, index } => {
                let bv = self.eval(arena, *base)?;
                let iv = self.eval(arena, *index)?;
                if !iv.iter().all(|l| l.konst) {
                    return None;
                }
                let idx = iv[0].lo as usize;
                let bt = self.ty_of_expr(arena, *base)?;
                let elem = crate::jit::elem_type(&bt)?;
                let offset = match &bt {
                    crate::jit::JType::Struct(_) => return None,
                    _ => idx * elem.lane_count(),
                };
                let end = offset + elem.lane_count();
                if end > bv.len() {
                    return None;
                }
                bv[offset..end].to_vec()
            }
            Expression::AccessIndex { base, index } => {
                let bv = self.eval(arena, *base)?;
                let bt = self.ty_of_expr(arena, *base)?;
                let (n, offset) = match &bt {
                    crate::jit::JType::Struct(members) => {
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
                if end > bv.len() {
                    return None;
                }
                bv[offset..end].to_vec()
            }
            Expression::Splat { size, value } => {
                let v = self.eval(arena, *value)?;
                let n = match size {
                    naga::ir::VectorSize::Bi => 2,
                    naga::ir::VectorSize::Tri => 3,
                    naga::ir::VectorSize::Quad => 4,
                };
                vec![v[0]; n as usize]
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
                let mut out = Vec::with_capacity(n as usize);
                for i in 0..n as usize {
                    out.push(*v.get(pattern[i] as usize)?);
                }
                out
            }
            Expression::FunctionArgument(i) => self
                .frames
                .last()
                .and_then(|f| f.arg_lanes.get(*i as usize).cloned())?,
            Expression::LocalVariable(l) => match self
                .frames
                .last()
                .and_then(|f| f.locals.get(&l.index()).cloned())
            {
                Some(v) => v,
                None => return None,
            },
            Expression::GlobalVariable(g) => self.uniform_lanes(*g)?,
            Expression::CallResult(f) => self
                .frames
                .last()
                .and_then(|fr| fr.call_results.get(&f.index()).cloned())?,
            Expression::ImageLoad { image, .. } => {
                let result_ty = crate::jit::texture_result_ty(module, arena, *image)?;
                let (lo, hi) = self.image_range(arena, *image)?;
                result_ty
                    .lane_kinds()
                    .iter()
                    .map(|k| DLane {
                        lo,
                        hi,
                        dx: (-1e18, 1e18),
                        dy: (-1e18, 1e18),
                        konst: false,
                        kind: *k,
                    })
                    .collect()
            }
            Expression::Load { pointer } => self.eval(arena, *pointer)?,
            Expression::Unary { op, expr } => {
                let v = self.eval(arena, *expr)?;
                v.iter()
                    .map(|x| match op {
                        UnaryOperator::Negate => Some(DLane {
                            lo: -x.hi,
                            hi: -x.lo,
                            dx: (-x.dx.1, -x.dx.0),
                            dy: (-x.dy.1, -x.dy.0),
                            konst: x.konst,
                            kind: x.kind,
                        }),
                        UnaryOperator::LogicalNot => Some(DLane {
                            lo: if x.lo == 0.0 && x.hi == 0.0 { 1.0 } else { 0.0 },
                            hi: if x.lo == 0.0 { 1.0 } else { 0.0 },
                            dx: (0.0, 0.0),
                            dy: (0.0, 0.0),
                            konst: x.konst && (x.lo == 0.0 || x.hi == 0.0),
                            kind: Lane::Bool,
                        }),
                        UnaryOperator::BitwiseNot => None,
                    })
                    .collect::<Option<Vec<_>>>()?
            }
            Expression::Binary { op, left, right } => {
                let a = self.eval(arena, *left)?;
                let b = self.eval(arena, *right)?;
                let n = a.len().max(b.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let y = if b.len() == 1 { b[0] } else { b[i] };
                    let lane = x.kind;
                    let konst = x.konst && y.konst;
                    let d = match op {
                        BinaryOperator::Add => madd(&x, &y, lane, konst),
                        BinaryOperator::Subtract => msub(&x, &y, lane, konst),
                        BinaryOperator::Multiply => mmul(&x, &y, lane, konst),
                        BinaryOperator::Divide => mdiv(&x, &y, lane, konst)?,
                        BinaryOperator::Equal
                        | BinaryOperator::NotEqual
                        | BinaryOperator::Less
                        | BinaryOperator::LessEqual
                        | BinaryOperator::Greater
                        | BinaryOperator::GreaterEqual
                        | BinaryOperator::LogicalAnd
                        | BinaryOperator::LogicalOr => {
                            let (lo, hi) = cmp_interval(*op, &x, &y);
                            let k = konst && lo == hi;
                            let jump = if k { (0.0, 0.0) } else { (-1.0, 1.0) };
                            DLane {
                                lo,
                                hi,
                                dx: jump,
                                dy: jump,
                                konst: k,
                                kind: Lane::Bool,
                            }
                        }
                        BinaryOperator::And
                        | BinaryOperator::InclusiveOr
                        | BinaryOperator::ExclusiveOr
                        | BinaryOperator::Modulo => return None,
                        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => return None,
                    };
                    out.push(d);
                }
                out
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let cond = self.eval(arena, *condition)?;
                let a = self.eval(arena, *accept)?;
                let r = self.eval(arena, *reject)?;
                if cond.len() == 1 && cond[0].konst {
                    if cond[0].lo != 0.0 { a } else { r }
                } else if cond.iter().all(|c| c.konst) {
                    a.iter()
                        .zip(r.iter())
                        .enumerate()
                        .map(|(i, (x, y))| {
                            let c = if cond.len() == 1 { cond[0] } else { cond[i] };
                            if c.lo != 0.0 {
                                *x
                            } else if c.hi == 0.0 {
                                *y
                            } else {
                                DLane {
                                    lo: x.lo.min(y.lo),
                                    hi: x.hi.max(y.hi),
                                    dx: (
                                        x.dx.0.min(y.dx.0).min(x.dx.1).min(y.dx.1),
                                        x.dx.0.max(y.dx.0).max(x.dx.1).max(y.dx.1),
                                    ),
                                    dy: (
                                        x.dy.0.min(y.dy.0).min(x.dy.1).min(y.dy.1),
                                        x.dy.0.max(y.dy.0).max(x.dy.1).max(y.dy.1),
                                    ),
                                    konst: x.konst && y.konst && x.lo == y.lo && x.hi == y.hi,
                                    kind: x.kind,
                                }
                            }
                        })
                        .collect()
                } else {
                    return None;
                }
            }
            Expression::Derivative {
                axis,
                ctrl: _,
                expr,
            } => {
                let v = self.eval(arena, *expr)?;
                v.iter()
                    .map(|x| {
                        let (dlo, dhi, konst) = match axis {
                            naga::ir::DerivativeAxis::X => (x.dx.0, x.dx.1, x.konst),
                            naga::ir::DerivativeAxis::Y => (x.dy.0, x.dy.1, x.konst),
                            naga::ir::DerivativeAxis::Width => {
                                let w = x.fwidth_bound();
                                (0.0, w, x.konst)
                            }
                        };
                        // Second derivatives are unknown here; use a huge
                        // bound so downstream fwidth uses cannot falsely
                        // certify (unless the operand is truly constant).
                        let big = if konst { (0.0, 0.0) } else { (-1e18, 1e18) };
                        DLane {
                            lo: dlo,
                            hi: dhi,
                            dx: big,
                            dy: big,
                            konst,
                            kind: x.kind,
                        }
                    })
                    .collect()
            }
            Expression::Relational { fun, argument } => {
                let v = self.eval(arena, *argument)?;
                match fun {
                    RelationalFunction::All | RelationalFunction::Any => {
                        vec![DLane {
                            lo: 0.0,
                            hi: 1.0,
                            dx: (0.0, 0.0),
                            dy: (0.0, 0.0),
                            konst: v.iter().all(|l| l.konst),
                            kind: Lane::Bool,
                        }]
                    }
                    RelationalFunction::IsNan | RelationalFunction::IsInf => return None,
                }
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                ..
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
                self.eval_math(*fun, a, b, c)?
            }
            Expression::As { expr, target } => {
                let v = self.eval(arena, *expr)?;
                let kind = Lane::from_scalar(target)?;
                v.iter().map(|x| DLane { kind, ..*x }).collect()
            }
            Expression::Bitcast { .. } => return None,
            _ => return None,
        };
        Some(out)
    }

    fn eval_math(
        &mut self,
        fun: MathFunction,
        a: Vec<DLane>,
        b: Option<Vec<DLane>>,
        c: Option<Vec<DLane>>,
    ) -> Option<Vec<DLane>> {
        use MathFunction::*;
        match fun {
            Abs => Some(a.iter().map(mabs).collect()),
            Min | Max => {
                let bv = b?;
                let n = a.len().max(bv.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let y = if bv.len() == 1 { bv[0] } else { bv[i] };
                    let (lo, hi) = if fun == Min {
                        iv(x.lo.min(y.lo), x.hi.min(y.hi))
                    } else {
                        iv(x.lo.max(y.lo), x.hi.max(y.hi))
                    };
                    let konst = if fun == Min {
                        (x.konst && y.konst)
                            || (x.konst && x.hi <= y.lo)
                            || (y.konst && y.hi <= x.lo)
                    } else {
                        (x.konst && y.konst)
                            || (x.konst && x.lo >= y.hi)
                            || (y.konst && y.lo >= x.hi)
                    };
                    // Branch-aware derivative bounds: when one operand always
                    // wins, the derivative is exactly that operand's.
                    let (dx, dy) = match fun {
                        Min if x.hi <= y.lo => (x.dx, x.dy),
                        Min if y.hi <= x.lo => (y.dx, y.dy),
                        Max if x.lo >= y.hi => (x.dx, x.dy),
                        Max if y.lo >= x.hi => (y.dx, y.dy),
                        _ => (
                            (
                                x.dx.0.min(y.dx.0).min(x.dx.1).min(y.dx.1),
                                x.dx.0.max(y.dx.0).max(x.dx.1).max(y.dx.1),
                            ),
                            (
                                x.dy.0.min(y.dy.0).min(x.dy.1).min(y.dy.1),
                                x.dy.0.max(y.dy.0).max(x.dy.1).max(y.dy.1),
                            ),
                        ),
                    };
                    out.push(DLane {
                        lo,
                        hi,
                        dx,
                        dy,
                        konst,
                        kind: x.kind,
                    });
                }
                Some(out)
            }
            Clamp => {
                let bv = b?;
                let cv = c?;
                let n = a.len().max(bv.len()).max(cv.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let lo_v = if bv.len() == 1 { bv[0] } else { bv[i] };
                    let hi_v = if cv.len() == 1 { cv[0] } else { cv[i] };
                    let lo = x.lo.max(lo_v.lo).min(hi_v.hi);
                    let hi = x.hi.max(lo_v.lo).min(hi_v.hi);
                    let (lo, hi) = iv(lo, hi);
                    let konst = (x.konst && lo_v.konst && hi_v.konst)
                        || (x.hi <= lo_v.lo && lo_v.konst)
                        || (x.lo >= hi_v.hi && hi_v.konst);
                    out.push(DLane {
                        lo,
                        hi,
                        dx: (
                            x.dx.0.min(lo_v.dx.0).min(hi_v.dx.0),
                            x.dx.1.max(lo_v.dx.1).max(hi_v.dx.1),
                        ),
                        dy: (
                            x.dy.0.min(lo_v.dy.0).min(hi_v.dy.0),
                            x.dy.1.max(lo_v.dy.1).max(hi_v.dy.1),
                        ),
                        konst,
                        kind: x.kind,
                    });
                }
                Some(out)
            }
            Normalize => {
                let len = mlen(&a);
                if len.lo <= 0.0 {
                    return None;
                }
                let mut out = Vec::with_capacity(a.len());
                for v in &a {
                    out.push(mdiv(v, &len, v.kind, false)?);
                }
                Some(out)
            }
            Atan2 => {
                let bv = b?;
                let n = a.len().max(bv.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let y = if a.len() == 1 { a[0] } else { a[i] };
                    let x = if bv.len() == 1 { bv[0] } else { bv[i] };
                    out.push(matan2(&y, &x)?);
                }
                Some(out)
            }
            Ldexp => {
                let bv = b?;
                let n = a.len().max(bv.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let e = if bv.len() == 1 { bv[0] } else { bv[i] };
                    if !e.konst || !e.lo.is_finite() || e.lo.fract() != 0.0 {
                        return None;
                    }
                    let scale = e.lo.exp2();
                    if !scale.is_finite() {
                        return None;
                    }
                    let (lo, hi) = iv(x.lo * scale, x.hi * scale);
                    if !lo.is_finite() || !hi.is_finite() {
                        return None;
                    }
                    out.push(DLane {
                        lo,
                        hi,
                        dx: (x.dx.0 * scale, x.dx.1 * scale),
                        dy: (x.dy.0 * scale, x.dy.1 * scale),
                        konst: x.konst,
                        kind: x.kind,
                    });
                }
                Some(out)
            }
            Reflect => {
                let bv = b?;
                reflect(&a, &bv)
            }
            FaceForward => {
                let bv = b?;
                let cv = c?;
                face_forward(&a, &bv, &cv)
            }
            Sin => a
                .iter()
                .map(|x| mtrig(x, f64::sin, std::f64::consts::FRAC_PI_2))
                .collect::<Option<Vec<_>>>(),
            Cos => a
                .iter()
                .map(|x| mtrig(x, f64::cos, 0.0))
                .collect::<Option<Vec<_>>>(),
            Pow => {
                let bv = b?;
                let n = a.len().max(bv.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let y = if bv.len() == 1 { bv[0] } else { bv[i] };
                    if !y.konst {
                        return None;
                    }
                    out.push(mpow_int(&x, y.lo)?);
                }
                Some(out)
            }
            Sign => a.iter().map(math_sign).collect::<Option<Vec<_>>>(),
            Cross => {
                let bv = b?;
                math_cross(&a, &bv)
            }
            Asinh => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::asinh, |lo, hi| {
                        let closest = if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) };
                        1.0 / (1.0 + closest * closest).sqrt()
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Acosh => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::acosh, |lo, _| {
                        if lo > 1.0 { 1.0 / (lo * lo - 1.0).sqrt() } else { f64::INFINITY }
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Atanh => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::atanh, |lo, hi| {
                        let farthest = lo.abs().max(hi.abs());
                        if farthest < 1.0 { 1.0 / (1.0 - farthest * farthest) } else { f64::INFINITY }
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Sinh => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::sinh, |lo, hi| lo.abs().max(hi.abs()).cosh())
                })
                .collect::<Option<Vec<_>>>(),
            Cosh => a
                .iter()
                .map(|x| {
                    if x.lo < 0.0 && x.hi > 0.0 {
                        return None;
                    }
                    mmonotone(x, f64::cosh, |lo, hi| lo.abs().max(hi.abs()).sinh())
                })
                .collect::<Option<Vec<_>>>(),
            Tanh => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::tanh, |lo, hi| {
                        let closest = if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) };
                        let t = closest.tanh();
                        1.0 - t * t
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Asin => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::asin, |lo, hi| {
                        let farthest = lo.abs().max(hi.abs());
                        1.0 / (1.0 - farthest * farthest).sqrt()
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Acos => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::acos, |lo, hi| {
                        let farthest = lo.abs().max(hi.abs());
                        1.0 / (1.0 - farthest * farthest).sqrt()
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Atan => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::atan, |lo, hi| {
                        let closest = if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) };
                        1.0 / (1.0 + closest * closest)
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Radians => a
                .iter()
                .map(|x| mmonotone(x, f64::to_radians, |_, _| std::f64::consts::PI / 180.0))
                .collect::<Option<Vec<_>>>(),
            Degrees => a
                .iter()
                .map(|x| mmonotone(x, f64::to_degrees, |_, _| 180.0 / std::f64::consts::PI))
                .collect::<Option<Vec<_>>>(),
            Floor => a
                .iter()
                .map(|x| mdiscrete(x, f64::floor, |lo, hi| lo.floor() == hi.floor()))
                .collect::<Option<Vec<_>>>(),
            Ceil => a
                .iter()
                .map(|x| mdiscrete(x, f64::ceil, |lo, hi| lo.ceil() == hi.ceil()))
                .collect::<Option<Vec<_>>>(),
            Round => a
                .iter()
                .map(|x| mdiscrete(x, f64::round, |lo, hi| lo.round() == hi.round()))
                .collect::<Option<Vec<_>>>(),
            Trunc => a
                .iter()
                .map(|x| mdiscrete(x, f64::trunc, |lo, hi| lo.trunc() == hi.trunc()))
                .collect::<Option<Vec<_>>>(),
            Fract => a
                .iter()
                .map(|x| mdiscrete(x, f64::fract, |lo, hi| lo.floor() == hi.floor()))
                .collect::<Option<Vec<_>>>(),
            Sqrt => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::sqrt, |lo, _| {
                        if lo > 0.0 { 0.5 / lo.sqrt() } else { f64::INFINITY }
                    })
                })
                .collect::<Option<Vec<_>>>(),
            Exp => a
                .iter()
                .map(|x| mmonotone(x, f64::exp, |_, hi| hi.exp()))
                .collect::<Option<Vec<_>>>(),
            Exp2 => a
                .iter()
                .map(|x| mmonotone(x, f64::exp2, |_, hi| std::f64::consts::LN_2 * hi.exp2()))
                .collect::<Option<Vec<_>>>(),
            Log => a
                .iter()
                .map(|x| mmonotone(x, f64::ln, |lo, _| 1.0 / lo))
                .collect::<Option<Vec<_>>>(),
            Log2 => a
                .iter()
                .map(|x| {
                    mmonotone(x, f64::log2, |lo, _| 1.0 / (lo * std::f64::consts::LN_2))
                })
                .collect::<Option<Vec<_>>>(),
            Saturate => {
                let mut out = Vec::with_capacity(a.len());
                for x in &a {
                    let lo = x.lo.clamp(0.0, 1.0);
                    let hi = x.hi.clamp(0.0, 1.0);
                    let (lo, hi) = iv(lo, hi);
                    let konst = x.konst || x.hi <= 0.0 || x.lo >= 1.0;
                    out.push(DLane {
                        lo,
                        hi,
                        dx: if konst && !x.konst { (0.0, 0.0) } else { x.dx },
                        dy: if konst && !x.konst { (0.0, 0.0) } else { x.dy },
                        konst,
                        kind: x.kind,
                    });
                }
                Some(out)
            }
            SmoothStep => {
                let bv = b?;
                let cv = c?;
                let n = a.len().max(bv.len()).max(cv.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let e0 = if a.len() == 1 { a[0] } else { a[i] };
                    let e1 = if bv.len() == 1 { bv[0] } else { bv[i] };
                    let x = if cv.len() == 1 { cv[0] } else { cv[i] };
                    if e1.lo <= e0.hi {
                        return None;
                    }
                    if x.hi <= e0.lo {
                        out.push(DLane::konst(x.kind, 0.0));
                        continue;
                    }
                    if x.lo >= e1.hi {
                        out.push(DLane::konst(x.kind, 1.0));
                        continue;
                    }
                    if e0.lo == e0.hi && e1.lo == e1.hi && x.konst {
                        let t = ((x.lo - e0.lo) / (e1.lo - e0.lo)).clamp(0.0, 1.0);
                        out.push(DLane::konst(x.kind, t * t * (3.0 - 2.0 * t)));
                        continue;
                    }
                    // Edge derivatives enter the smoothstep slope; bail
                    // unless edges are position-independent.
                    if e0.deriv_max() > 0.0 || e1.deriv_max() > 0.0 {
                        return None;
                    }
                    let (lo, hi) = iv(0.0, 1.0);
                    let denom = (e1.lo - e0.hi).max(f64::MIN_POSITIVE);
                    let gx = 1.5 * x.dx.0.abs().max(x.dx.1.abs()) / denom;
                    let gy = 1.5 * x.dy.0.abs().max(x.dy.1.abs()) / denom;
                    out.push(DLane {
                        lo,
                        hi,
                        dx: (-gx, gx),
                        dy: (-gy, gy),
                        konst: false,
                        kind: x.kind,
                    });
                }
                Some(out)
            }
            Length => Some(vec![mlen(&a)]),
            Distance => {
                let bv = b?;
                let diffs: Vec<DLane> = a
                    .iter()
                    .zip(bv.iter())
                    .map(|(x, y)| msub(x, y, x.kind, x.konst && y.konst))
                    .collect();
                let d = self.eval_math(Length, diffs, None, None)?;
                Some(d)
            }
            Dot => {
                let bv = b?;
                let mut acc = DLane::konst(a.first().map(|v| v.kind).unwrap_or(Lane::F32), 0.0);
                for (x, y) in a.iter().zip(bv.iter()) {
                    acc = madd(
                        &acc,
                        &mmul(x, y, x.kind, x.konst && y.konst),
                        x.kind,
                        acc.konst && x.konst && y.konst,
                    );
                }
                Some(vec![acc])
            }
            Mix => {
                let bv = b?;
                let cv = c?;
                let n = a.len().max(bv.len()).max(cv.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let y = if bv.len() == 1 { bv[0] } else { bv[i] };
                    let z = if cv.len() == 1 { cv[0] } else { cv[i] };
                    let omz = DLane {
                        lo: 1.0 - z.hi,
                        hi: 1.0 - z.lo,
                        dx: (-z.dx.1, -z.dx.0),
                        dy: (-z.dy.1, -z.dy.0),
                        konst: z.konst,
                        kind: z.kind,
                    };
                    let term1 = mmul(&x, &omz, x.kind, x.konst && z.konst);
                    let term2 = mmul(&y, &z, x.kind, y.konst && z.konst);
                    out.push(madd(&term1, &term2, x.kind, term1.konst && term2.konst));
                }
                Some(out)
            }
            Fma => {
                let bv = b?;
                let cv = c?;
                let mut out = Vec::with_capacity(a.len().max(bv.len()).max(cv.len()));
                for i in 0..a.len().max(bv.len()).max(cv.len()) {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let y = if bv.len() == 1 { bv[0] } else { bv[i] };
                    let z = if cv.len() == 1 { cv[0] } else { cv[i] };
                    let p = mmul(&x, &y, x.kind, x.konst && y.konst);
                    out.push(madd(&p, &z, x.kind, p.konst && z.konst));
                }
                Some(out)
            }
            Step => {
                let bv = b?;
                let mut out = Vec::with_capacity(a.len().max(bv.len()));
                for i in 0..a.len().max(bv.len()) {
                    let x = if a.len() == 1 { a[0] } else { a[i] };
                    let y = if bv.len() == 1 { bv[0] } else { bv[i] };
                    let konst_val = if y.lo >= x.hi {
                        Some(1.0)
                    } else if y.hi < x.lo {
                        Some(0.0)
                    } else {
                        None
                    };
                    match konst_val {
                        Some(v) => out.push(DLane::konst(x.kind, v)),
                        None => out.push(DLane {
                            lo: 0.0,
                            hi: 1.0,
                            dx: (-1.0, 1.0),
                            dy: (-1.0, 1.0),
                            konst: false,
                            kind: x.kind,
                        }),
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }
}

fn shape_with_lane(ty: &crate::jit::JType, lane: Lane) -> crate::jit::JType {
    match ty {
        crate::jit::JType::Scalar(_) => crate::jit::JType::Scalar(lane),
        crate::jit::JType::Vector(n, _) => crate::jit::JType::Vector(*n, lane),
        crate::jit::JType::Matrix { cols, rows, .. } => crate::jit::JType::Matrix {
            cols: *cols,
            rows: *rows,
            lane,
        },
        other => other.clone(),
    }
}

fn math_result_shape(
    fun: MathFunction,
    a: &crate::jit::JType,
    b: Option<crate::jit::JType>,
) -> crate::jit::JType {
    use MathFunction::*;
    let a_lane = a.lane_kinds().first().copied().unwrap_or(Lane::F32);
    match fun {
        Dot | Length | Distance | Determinant => crate::jit::JType::Scalar(a_lane),
        Outer => {
            let rows = match a {
                crate::jit::JType::Vector(n, _) => *n,
                _ => 1,
            };
            let cols = match &b {
                Some(crate::jit::JType::Vector(n, _)) => *n,
                _ => 1,
            };
            crate::jit::JType::Matrix {
                cols,
                rows,
                lane: a_lane,
            }
        }
        Transpose => match a {
            crate::jit::JType::Matrix { cols, rows, lane } => crate::jit::JType::Matrix {
                cols: *rows,
                rows: *cols,
                lane: *lane,
            },
            _ => a.clone(),
        },
        Modf => crate::jit::JType::Struct(vec![a.clone(), a.clone()]),
        Frexp => crate::jit::JType::Struct(vec![a.clone(), shape_with_lane(a, Lane::S32)]),
        Pack4x8snorm | Pack4x8unorm | Pack2x16snorm | Pack2x16unorm | Pack2x16float | Pack4xU8
        | Pack4xU8Clamp => crate::jit::JType::Scalar(Lane::U32),
        Pack4xI8 | Pack4xI8Clamp => crate::jit::JType::Scalar(Lane::S32),
        Unpack4x8snorm | Unpack4x8unorm => crate::jit::JType::Vector(4, Lane::F32),
        Unpack2x16snorm | Unpack2x16unorm | Unpack2x16float => {
            crate::jit::JType::Vector(2, Lane::F32)
        }
        Unpack4xI8 => crate::jit::JType::Vector(4, Lane::S32),
        Unpack4xU8 => crate::jit::JType::Vector(4, Lane::U32),
        CountTrailingZeros | CountLeadingZeros | CountOneBits | ReverseBits => {
            shape_with_lane(a, Lane::U32)
        }
        FirstTrailingBit | FirstLeadingBit => shape_with_lane(a, Lane::S32),
        _ => a.clone(),
    }
}

fn cmp_interval(op: naga::ir::BinaryOperator, x: &DLane, y: &DLane) -> (f64, f64) {
    use naga::ir::BinaryOperator::*;
    let (certain_true, certain_false) = match op {
        Equal => (
            x.lo == x.hi && y.lo == y.hi && x.lo == y.lo,
            x.hi < y.lo || y.hi < x.lo,
        ),
        NotEqual => (
            x.hi < y.lo || y.hi < x.lo,
            x.lo == x.hi && y.lo == y.hi && x.lo == y.lo,
        ),
        Less => (x.hi < y.lo, x.lo >= y.hi),
        LessEqual => (x.hi <= y.lo, x.lo > y.hi),
        Greater => (x.lo > y.hi, x.hi <= y.lo),
        GreaterEqual => (x.lo >= y.hi, x.hi < y.lo),
        LogicalAnd => (x.lo == 1.0 && y.lo == 1.0, x.hi == 0.0 || y.hi == 0.0),
        LogicalOr => (x.lo == 1.0 || y.lo == 1.0, x.hi == 0.0 && y.hi == 0.0),
        _ => (false, false),
    };
    if certain_true {
        (1.0, 1.0)
    } else if certain_false {
        (0.0, 0.0)
    } else {
        (0.0, 1.0)
    }
}

pub fn interval_scan_ok(module: &naga::Module, entry_idx: usize) -> bool {
    fn block_ok(block: &naga::ir::Block) -> bool {
        use naga::ir::Statement::*;
        block.iter().all(|stmt| match stmt {
            Emit(_) | Store { .. } | Return { .. } | Call { .. } => true,
            Block(b) => block_ok(b),
            If { accept, reject, .. } => block_ok(accept) && block_ok(reject),
            _ => false,
        })
    }
    fn exprs_ok(module: &naga::Module, arena: &Arena<Expression>) -> bool {
        arena.iter().all(|(_, e)| match e {
            Expression::ImageSample { .. }
            | Expression::ImageQuery { .. }
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::Bitcast { .. } => false,
            Expression::GlobalVariable(g) => {
                module.global_variables[*g].space == naga::ir::AddressSpace::Uniform
            }
            _ => true,
        })
    }
    let Some(entry) = module.entry_points.get(entry_idx) else {
        return false;
    };
    if entry.stage != naga::ShaderStage::Fragment {
        return false;
    }
    if !block_ok(&entry.function.body) {
        return false;
    }
    if !exprs_ok(module, &entry.function.expressions) {
        return false;
    }
    for arg in &entry.function.arguments {
        fn binding_ok(b: &Binding) -> bool {
            match b {
                Binding::BuiltIn(BuiltIn::Barycentric { .. })
                | Binding::BuiltIn(BuiltIn::PointCoord)
                | Binding::BuiltIn(BuiltIn::LocalInvocationId)
                | Binding::BuiltIn(BuiltIn::LocalInvocationIndex) => false,
                _ => true,
            }
        }
        fn walk_ty(
            module: &naga::Module,
            ty: Handle<naga::ir::Type>,
            binding: Option<&Binding>,
        ) -> bool {
            if let Some(b) = binding {
                if !binding_ok(b) {
                    return false;
                }
            }
            if let TypeInner::Struct { members, .. } = &module.types[ty].inner {
                return members
                    .iter()
                    .all(|m| walk_ty(module, m.ty, m.binding.as_ref()));
            }
            true
        }
        if !walk_ty(module, arg.ty, arg.binding.as_ref()) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod monotone_tests {
    use super::*;

    fn lane(lo: f64, hi: f64) -> DLane {
        DLane { lo, hi, dx: (0.5, 1.0), dy: (0.0, 0.5), konst: false, kind: Lane::F32 }
    }

    #[test]
    fn discrete_math_is_certified_within_one_step() {
        let inside = mdiscrete(&lane(1.25, 1.75), f64::floor, |lo, hi| lo.floor() == hi.floor()).unwrap();
        assert_eq!((inside.lo, inside.hi), (1.0, 1.0));
        assert!(inside.konst);
        assert!(mdiscrete(&lane(1.75, 2.25), f64::floor, |lo, hi| lo.floor() == hi.floor()).is_none());
        assert!(mdiscrete(&lane(f64::NAN, 2.0), f64::floor, |lo, hi| lo.floor() == hi.floor()).is_none());
    }

    #[test]
    fn sign_and_cross_bounds() {
        let pos = math_sign(&lane(0.5, 2.0)).unwrap();
        assert_eq!((pos.lo, pos.hi), (1.0, 1.0));
        assert!(pos.konst);
        assert!(math_sign(&lane(-1.0, 1.0)).is_none());
        let zero = math_sign(&lane(0.0, 0.0)).unwrap();
        assert_eq!(zero.lo, 0.0);

        let ax = DLane { lo: 0.0, hi: 1.0, dx: (1.0, 1.0), dy: (0.0, 0.0), konst: false, kind: Lane::F32 };
        let ay = DLane { lo: 0.0, hi: 0.0, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: Lane::F32 };
        let az = DLane { lo: 0.0, hi: 0.0, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: Lane::F32 };
        let bx = DLane { lo: 0.0, hi: 0.0, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: Lane::F32 };
        let by = DLane { lo: 2.0, hi: 2.0, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: Lane::F32 };
        let bz = DLane { lo: 3.0, hi: 3.0, dx: (0.0, 0.0), dy: (0.0, 0.0), konst: true, kind: Lane::F32 };
        let out = math_cross(&[ax, ay, az], &[bx, by, bz]).unwrap();
        assert!(out[0].lo <= 0.0 && out[0].hi >= 0.0);
        assert!(out[2].lo <= 2.0 && out[2].hi >= 2.0, "{:?}", out[2]);
    }

    #[test]
    fn trig_and_integer_pow_bounds() {
        let s = mtrig(&lane(0.0, 1.0), f64::sin, std::f64::consts::FRAC_PI_2).unwrap();
        assert!(s.lo <= 0.0 && s.hi >= 1.0f64.sin(), "{s:?}");

        let crossing = mtrig(&lane(1.0, 2.0), f64::sin, std::f64::consts::FRAC_PI_2).unwrap();
        assert!(crossing.lo <= -1.0 && crossing.hi >= 1.0);

        let p = mpow_int(&lane(-2.0, 3.0), 2.0).unwrap();
        assert!(p.lo <= 0.0 && p.hi >= 9.0, "{p:?}");

        assert!(mpow_int(&lane(-2.0, 3.0), 0.5).is_none());

        let t = mmonotone(&lane(-1.0, 1.0), f64::atan, |lo, hi| {
            let closest = if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) };
            1.0 / (1.0 + closest * closest)
        })
        .unwrap();
        assert!(t.lo <= (-1.0f64).atan() && t.hi >= 1.0f64.atan(), "{t:?}");
    }

    #[test]
    fn atan2_bounds() {
        let q = matan2(&lane(1.0, 1.0), &lane(1.0, 1.0)).unwrap();
        assert!(q.lo <= std::f64::consts::FRAC_PI_4 && q.hi >= std::f64::consts::FRAC_PI_4, "{q:?}");
        assert!(matan2(&lane(-1.0, 1.0), &lane(-1.0, 1.0)).is_none());
        let wide = matan2(&lane(2.0, 3.0), &lane(-1.0, 1.0)).unwrap();
        assert!(wide.lo <= 2.0f64.atan2(-1.0) && wide.hi >= 3.0f64.atan2(1.0), "{wide:?}");
    }

    #[test]
    fn reflect_contains_the_exact_result() {
        let incident = [lane(1.0, 2.0)];
        let normal = [lane(0.5, 0.5)];
        let out = reflect(&incident, &normal).unwrap();
        let exact = |x: f64| x - 2.0 * 0.5 * x * 0.5;
        assert!(out[0].lo <= exact(1.0) && out[0].hi >= exact(2.0), "{:?}", out[0]);
    }

    #[test]
    fn face_forward_follows_the_dot_sign() {
        let a = [lane(1.0, 2.0)];
        let b = [lane(1.0, 1.0)];
        let out = face_forward(&a, &b, &[lane(-1.0, -1.0)]).unwrap();
        assert_eq!((out[0].lo, out[0].hi), (a[0].lo, a[0].hi));
        let out = face_forward(&a, &b, &[lane(1.0, 1.0)]).unwrap();
        assert_eq!((out[0].lo, out[0].hi), (-a[0].hi, -a[0].lo));
        let out = face_forward(&a, &b, &[lane(-1.0, 1.0)]).unwrap();
        assert!(out[0].lo <= -2.0 && out[0].hi >= 2.0);
    }

    #[test]
    fn monotone_math_bounds() {
        let r = mmonotone(&lane(4.0, 9.0), f64::sqrt, |lo, _| 0.5 / lo.sqrt()).unwrap();
        assert!(r.lo <= 2.0 && r.hi >= 3.0, "{r:?}");
        assert_eq!(r.dx, (0.5 / 4.0, 1.0 / 4.0));

        assert!(mmonotone(&lane(-1.0, 9.0), f64::sqrt, |_, _| 1.0).is_none());
        assert!(mmonotone(&lane(0.0, 9.0), f64::sqrt, |lo, _| 0.5 / lo.sqrt()).is_none());

        let e = mmonotone(&lane(0.0, 1.0), f64::exp2, |_, hi| std::f64::consts::LN_2 * hi.exp2()).unwrap();
        assert!(e.lo <= 1.0 && e.hi >= 2.0, "{e:?}");

        let l = mmonotone(&lane(1.0, 8.0), f64::log2, |lo, _| 1.0 / (lo * std::f64::consts::LN_2)).unwrap();
        assert!(l.lo <= 0.0 && l.hi >= 3.0, "{l:?}");
    }
}
