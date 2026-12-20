// SIMD u8 blend kernels. Formulas adapted from vello_cpu's lowp compose/blend
// (linebender/vello, Copyright 2025 the Vello Authors, Apache-2.0 OR MIT),
// using vello_common's widen/narrow/normalized_mul_u8 helpers and
// fearless_simd runtime dispatch (Fallback/Sse2/Sse4_2/Avx2/Avx512/Neon/Wasm128).

use std::sync::OnceLock;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x32};
use fearless_simd_macros::simd;
use vello_common::simd::Splat4thExt;
use vello_common::util::{normalized_mul_u8, saturating_narrow, widen};

pub fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(Level::new)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum U8Blend {
    SrcOverPremult,
    SrcOverAlpha,
    Plus,
}

#[simd]
fn src_over_kernel<S: Simd>(simd: S, dst: &mut [u8], src: &[u8]) {
    let mut dst_chunks = dst.chunks_exact_mut(32);
    let mut src_rest = src;
    for d in &mut dst_chunks {
        let (s, rest) = src_rest.split_at(32);
        src_rest = rest;
        let srcv = u8x32::from_slice(simd, s);
        let dstv = u8x32::from_slice(simd, d);
        let inv_sa = 255_u8 - srcv.splat_4th();
        let res = saturating_narrow(widen(srcv) + normalized_mul_u8(dstv, inv_sa));
        res.store_slice(d);
    }
    let rem_dst = dst_chunks.into_remainder();
    scalar_src_over(rem_dst, src_rest);
}

#[simd]
fn plus_kernel<S: Simd>(simd: S, dst: &mut [u8], src: &[u8]) {
    let mut dst_chunks = dst.chunks_exact_mut(32);
    let mut src_rest = src;
    for d in &mut dst_chunks {
        let (s, rest) = src_rest.split_at(32);
        src_rest = rest;
        let srcv = u8x32::from_slice(simd, s);
        let dstv = u8x32::from_slice(simd, d);
        let res = saturating_narrow(widen(srcv) + widen(dstv));
        res.store_slice(d);
    }
    let rem_dst = dst_chunks.into_remainder();
    scalar_plus(rem_dst, src_rest);
}

pub fn div255_ceil(v: u16) -> u16 {
    (v + 255) >> 8
}

pub fn scalar_src_over(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let inv = 255u16 - s[3] as u16;
        for i in 0..4 {
            let v = s[i] as u16 + div255_ceil(d[i] as u16 * inv);
            d[i] = v.min(255) as u8;
        }
    }
}

pub fn scalar_plus(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = (*d).saturating_add(*s);
    }
}

pub fn src_over_span(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let level = level();
    dispatch!(level, simd => src_over_kernel(simd, dst, src));
}

pub fn plus_span(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let level = level();
    dispatch!(level, simd => plus_kernel(simd, dst, src));
}

pub fn blend_span(dst: &mut [u8], src: &[u8], mode: U8Blend) {
    match mode {
        U8Blend::SrcOverPremult => src_over_span(dst, src),
        U8Blend::SrcOverAlpha => src_alpha_span(dst, src),
        U8Blend::Plus => plus_span(dst, src),
    }
}

pub fn src_alpha_span(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let a = u32::from(s[3]);
        let inv = 255 - a;
        for i in 0..3 {
            let v = u32::from(s[i]) * a + u32::from(d[i]) * inv;
            d[i] = ((v + 127) / 255) as u8;
        }
        let v = a * 255 + u32::from(d[3]) * inv;
        d[3] = ((v + 127) / 255) as u8;
    }
}

pub fn src_alpha_over_pixel(dst: &mut [u8; 4], src: &[u8; 4]) {
    let a = u32::from(src[3]);
    let inv = 255 - a;
    for i in 0..3 {
        let v = u32::from(src[i]) * a + u32::from(dst[i]) * inv;
        dst[i] = ((v + 127) / 255) as u8;
    }
    let v = a * 255 + u32::from(dst[3]) * inv;
    dst[3] = ((v + 127) / 255) as u8;
}

pub fn src_over_pixel(dst: &mut [u8; 4], src: &[u8; 4]) {
    let inv = 255u16 - src[3] as u16;
    for i in 0..4 {
        let v = src[i] as u16 + div255_ceil(dst[i] as u16 * inv);
        dst[i] = v.min(255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        (0..n).map(|_| next()).collect()
    }

    #[test]
    fn src_alpha_matches_reference() {
        for len in [4usize, 64, 132] {
            let src = pattern(len, 7);
            let mut dst = pattern(len, 11);
            let mut reference = dst.clone();
            for (d, s) in reference.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                let a = s[3] as f32 / 255.0;
                for i in 0..3 {
                    d[i] = ((s[i] as f32 * a + d[i] as f32 * (1.0 - a)).round() as u8).min(255);
                }
                d[3] = ((a * 255.0 + d[3] as f32 * (1.0 - a)).round() as u8).min(255);
            }
            src_alpha_span(&mut dst, &src);
            for (got, want) in dst.iter().zip(&reference) {
                assert!(got.abs_diff(*want) <= 1, "{got} vs {want}");
            }
        }
    }

    #[test]
    fn src_over_matches_scalar() {
        for len in [0usize, 4, 32, 36, 128, 132] {
            let mut dst = pattern(len, 42);
            let src = pattern(len, 7);
            let mut expect = dst.clone();
            scalar_src_over(&mut expect, &src);
            src_over_span(&mut dst, &src);
            assert_eq!(dst, expect, "len {len}");
        }
    }

    #[test]
    fn plus_matches_scalar() {
        for len in [0usize, 4, 32, 128, 132] {
            let mut dst = pattern(len, 9);
            let src = pattern(len, 3);
            let mut expect = dst.clone();
            scalar_plus(&mut expect, &src);
            plus_span(&mut dst, &src);
            assert_eq!(dst, expect, "len {len}");
        }
    }

    #[test]
    fn src_over_edges() {
        // transparent src leaves dst unchanged; opaque src replaces
        let mut dst = vec![10u8, 20, 30, 40];
        src_over_span(&mut dst, &[0, 0, 0, 0]);
        assert_eq!(dst, vec![10, 20, 30, 40]);
        src_over_span(&mut dst, &[200, 100, 50, 255]);
        assert_eq!(dst, vec![200, 100, 50, 255]);
    }
}
