use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use naga::Arena;
use naga::Handle;
use naga::ir::{Expression, ImageQuery, SampleLevel, SwizzleComponent};

use crate::interp::{Runner, Val, atomic_apply};
use crate::types::*;

static BC_LOGGED: AtomicBool = AtomicBool::new(false);
static BORDER_LOGGED: AtomicBool = AtomicBool::new(false);

pub fn texture_format_features(format: wgpu::TextureFormat) -> wgpu::TextureFormatFeatures {
    let guaranteed = format.guaranteed_format_features(wgpu::Features::empty());
    let flags = guaranteed.flags
        & !(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2
            | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4
            | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X8
            | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X16
            | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE);
    wgpu::TextureFormatFeatures {
        allowed_usages: guaranteed.allowed_usages,
        flags,
    }
}

fn srgb_decode_table() -> &'static [f32; 4097] {
    static TABLE: std::sync::OnceLock<Box<[f32; 4097]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([0.0f32; 4097]);
        for (i, slot) in t.iter_mut().enumerate() {
            let y = i as f32 / 4096.0;
            *slot = if y <= 0.04045 {
                y / 12.92
            } else {
                ((y + 0.055) / 1.055).powf(2.4)
            };
        }
        t
    })
}

fn srgb_encode_table() -> &'static [f32; 4097] {
    static TABLE: std::sync::OnceLock<Box<[f32; 4097]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([0.0f32; 4097]);
        for (i, slot) in t.iter_mut().enumerate() {
            let x = i as f32 / 4096.0;
            *slot = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
        }
        t
    })
}

fn table_lerp(table: &[f32; 4097], c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0) * 4096.0;
    let i = x as usize;
    if i >= 4096 {
        return table[4096];
    }
    let f = x - i as f32;
    table[i] + (table[i + 1] - table[i]) * f
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        table_lerp(srgb_decode_table(), c)
    }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        table_lerp(srgb_encode_table(), c)
    }
}

pub fn is_srgb(format: wgpu::TextureFormat) -> bool {
    format.has_srgb_suffix()
}

pub fn is_depth(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Depth32Float
            | wgpu::TextureFormat::Depth24Plus
            | wgpu::TextureFormat::Depth24PlusStencil8
            | wgpu::TextureFormat::Depth32FloatStencil8
    )
}

pub fn is_stencil(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Stencil8
            | wgpu::TextureFormat::Depth24PlusStencil8
            | wgpu::TextureFormat::Depth32FloatStencil8
    )
}

struct BandEntry {
    level: usize,
    ptr: usize,
    len: usize,
    y0: u32,
    y1: u32,
    pass_gen: u64,
}

static BAND_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn band_begin_pass() -> u64 {
    BAND_GEN.fetch_add(1, Ordering::Relaxed) + 1
}

thread_local! {
    static BANDS: std::cell::RefCell<Vec<BandEntry>> = const { std::cell::RefCell::new(Vec::new()) };
    static BAND_CURRENT_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

thread_local! {
    static BAND_MEMO: std::cell::Cell<Option<(usize, u64, u32, u32, usize, usize)>> = const { std::cell::Cell::new(None) };
}

pub fn band_register_id(level: usize, ptr: usize, len: usize, y0: u32, y1: u32, pass_gen: u64) {
    BAND_MEMO.with(|m| m.set(None));
    BAND_CURRENT_GEN.with(|g| g.set(pass_gen));
    BANDS.with(|bands| {
        let mut bands = bands.borrow_mut();
        bands.retain(|b| b.level != level);
        bands.push(BandEntry {
            level,
            ptr,
            len,
            y0,
            y1,
            pass_gen,
        });
    });
}

pub fn band_clear_thread() {
    BAND_MEMO.with(|m| m.set(None));
    BAND_CURRENT_GEN.with(|g| g.set(0));
    BANDS.with(|bands| bands.borrow_mut().clear());
}

pub fn band_unregister_id(level: usize) {
    BAND_MEMO.with(|m| m.set(None));
    BANDS.with(|bands| {
        bands.borrow_mut().retain(|b| b.level != level);
    });
}

fn band_lookup(level: &TexLevel, y: Option<u32>) -> Option<(*mut u8, usize)> {
    let id = level as *const TexLevel as usize;
    let pass_gen = BAND_CURRENT_GEN.with(|g| g.get());
    if let Some((mid, mgen, y0, y1, ptr, len)) = BAND_MEMO.with(|m| m.get()) {
        if mid == id && mgen == pass_gen && y.map_or(true, |yy| yy >= y0 && yy < y1) {
            return Some((ptr as *mut u8, len));
        }
    }
    let found = BANDS.with(|bands| {
        for b in bands.borrow().iter() {
            if b.level == id && b.pass_gen == pass_gen {
                if let Some(y) = y {
                    if y < b.y0 || y >= b.y1 {
                        continue;
                    }
                }
                return Some((b.ptr, b.len, b.y0, b.y1));
            }
        }
        None
    });
    found.map(|(ptr, len, y0, y1)| {
        BAND_MEMO.with(|m| m.set(Some((id, pass_gen, y0, y1, ptr, len))));
        (ptr as *mut u8, len)
    })
}

pub fn band_acquire_read(level: &TexLevel) -> Option<(*mut u8, usize)> {
    band_lookup(level, None)
}

pub fn band_acquire_write(level: &TexLevel, y: u32) -> Option<(*mut u8, usize)> {
    if let Some(found) = band_lookup(level, Some(y)) {
        return Some(found);
    }
    let fallback = band_lookup(level, None)?;
    debug_assert!(
        !BANDS.with(|bands| bands.borrow().iter().any(|b| {
            b.level == level as *const TexLevel as usize && y >= b.y0 && y < b.y1
        })),
        "band write fallback overlaps an owning band"
    );
    Some(fallback)
}

pub fn depth_read(tex: &TextureInner, mip: u32, x: u32, y: u32, layer: u32) -> f32 {
    let Some(level) = tex.level(mip) else {
        return 0.0;
    };
    let off = texel_offset(tex, mip, x, y, layer);
    if let Some((base, len)) = band_acquire_read(level) {
        let data: &[u8] = unsafe { std::slice::from_raw_parts(base, len) };
        return read_depth_bytes(tex.format, data, off);
    }
    let data = level.data.lock().unwrap();
    read_depth_bytes(tex.format, &data, off)
}

pub fn depth_write(tex: &TextureInner, mip: u32, x: u32, y: u32, layer: u32, depth: f32) {
    let Some(level) = tex.level(mip) else { return };
    let off = texel_offset(tex, mip, x, y, layer);
    if let Some((base, len)) = band_acquire_write(level, y) {
        let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, len) };
        write_depth_bytes(tex.format, data, off, depth, None);
        return;
    }
    let mut data = level.data.lock().unwrap();
    write_depth_bytes(tex.format, &mut data, off, depth, None);
}

pub fn stencil_read(tex: &TextureInner, mip: u32, x: u32, y: u32, layer: u32) -> u8 {
    let Some(level) = tex.level(mip) else {
        return 0;
    };
    {
        use wgpu::TextureFormat::*;
        let fast = match tex.format {
            Stencil8 => Some((1usize, 0usize)),
            Depth32FloatStencil8 => Some((8usize, 4usize)),
            Depth24PlusStencil8 => Some((crate::types::texel_bytes(tex.format), 0usize)),
            _ => None,
        };
        if let Some((texel, soff)) = fast {
            let row_bytes = level.width as usize * texel;
            let off = layer as usize * row_bytes * level.height as usize
                + y as usize * row_bytes
                + x as usize * texel
                + soff;
            if let Some((base, len)) = band_acquire_read(level) {
                let data: &[u8] = unsafe { std::slice::from_raw_parts(base, len) };
                return data.get(off).copied().unwrap_or(0);
            }
            let data = level.data.lock().unwrap();
            return data.get(off).copied().unwrap_or(0);
        }
    }
    let off = texel_offset(tex, mip, x, y, layer);
    if let Some((base, len)) = band_acquire_read(level) {
        let data: &[u8] = unsafe { std::slice::from_raw_parts(base, len) };
        return read_stencil_bytes(tex.format, data, off);
    }
    let data = level.data.lock().unwrap();
    read_stencil_bytes(tex.format, &data, off)
}

pub fn stencil_write(tex: &TextureInner, mip: u32, x: u32, y: u32, layer: u32, stencil: u8) {
    let Some(level) = tex.level(mip) else { return };
    let off = texel_offset(tex, mip, x, y, layer);
    if let Some((base, len)) = band_acquire_write(level, y) {
        let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, len) };
        write_stencil_bytes(tex.format, data, off, stencil);
        return;
    }
    let mut data = level.data.lock().unwrap();
    write_stencil_bytes(tex.format, &mut data, off, stencil);
}

thread_local! {
    static LAYOUT_MEMO: std::cell::Cell<Option<(usize, wgpu::TextureFormat, u32, u32, PlaneLayout)>> = const { std::cell::Cell::new(None) };
}

fn layout_cached(format: wgpu::TextureFormat, level: &TexLevel) -> PlaneLayout {
    let id = level as *const TexLevel as usize;
    let key = (id, format, level.width, level.height);
    if let Some((mid, fmt, w, h, pl)) = LAYOUT_MEMO.with(|m| m.get()) {
        if (mid, fmt, w, h) == key {
            return pl;
        }
    }
    let pl = plane_layout(format, wgpu::TextureAspect::All, level.width, level.height);
    LAYOUT_MEMO.with(|m| m.set(Some((id, format, level.width, level.height, pl))));
    pl
}

pub fn texel_offset(tex: &TextureInner, mip: u32, x: u32, y: u32, layer: u32) -> usize {
    let Some(level) = tex.level(mip) else {
        return 0;
    };
    let pl = layout_cached(tex.format, level);
    (layer as usize) * pl.storage_layer_stride
        + (y as usize) * pl.storage_row_bytes
        + (x as usize) * pl.block_bytes
}

fn read_depth_bytes(format: wgpu::TextureFormat, data: &[u8], off: usize) -> f32 {
    match format {
        wgpu::TextureFormat::Depth32Float => {
            if off + 4 <= data.len() {
                f32::from_le_bytes(data[off..off + 4].try_into().unwrap())
            } else {
                0.0
            }
        }
        wgpu::TextureFormat::Depth24Plus | wgpu::TextureFormat::Depth24PlusStencil8 => {
            if off + 4 <= data.len() {
                let bits = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                ((bits >> 8) as f32) / 16777215.0
            } else {
                0.0
            }
        }
        wgpu::TextureFormat::Depth32FloatStencil8 => {
            if off + 8 <= data.len() {
                f32::from_le_bytes(data[off..off + 4].try_into().unwrap())
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

fn write_depth_bytes(
    format: wgpu::TextureFormat,
    data: &mut [u8],
    off: usize,
    depth: f32,
    stencil: Option<u8>,
) {
    match format {
        wgpu::TextureFormat::Depth32Float => {
            if off + 4 <= data.len() {
                data[off..off + 4].copy_from_slice(&depth.to_le_bytes());
            }
        }
        wgpu::TextureFormat::Depth24Plus | wgpu::TextureFormat::Depth24PlusStencil8 => {
            if off + 4 <= data.len() {
                let old = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                let st = stencil.unwrap_or((old & 0xff) as u8);
                let d24 = (depth.clamp(0.0, 1.0) * 16777215.0).round() as u32;
                let bits = (d24 << 8) | (st as u32);
                data[off..off + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }
        wgpu::TextureFormat::Depth32FloatStencil8 => {
            if off + 8 <= data.len() {
                data[off..off + 4].copy_from_slice(&depth.to_le_bytes());
                if let Some(s) = stencil {
                    data[off + 4] = s;
                }
            }
        }
        _ => {}
    }
}

pub(crate) fn read_stencil_bytes(format: wgpu::TextureFormat, data: &[u8], off: usize) -> u8 {
    match format {
        wgpu::TextureFormat::Stencil8 => data.get(off).copied().unwrap_or(0),
        wgpu::TextureFormat::Depth24PlusStencil8 => {
            if off + 4 <= data.len() {
                (u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) & 0xff) as u8
            } else {
                0
            }
        }
        wgpu::TextureFormat::Depth32FloatStencil8 => data.get(off + 4).copied().unwrap_or(0),
        _ => 0,
    }
}

fn write_stencil_bytes(format: wgpu::TextureFormat, data: &mut [u8], off: usize, stencil: u8) {
    match format {
        wgpu::TextureFormat::Stencil8 => {
            if off < data.len() {
                data[off] = stencil;
            }
        }
        wgpu::TextureFormat::Depth24PlusStencil8 => {
            if off + 4 <= data.len() {
                let old = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                let bits = (old & !0xff) | stencil as u32;
                data[off..off + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }
        wgpu::TextureFormat::Depth32FloatStencil8 => {
            if off + 4 < data.len() {
                data[off + 4] = stencil;
            }
        }
        _ => {}
    }
}

pub fn is_bc(format: wgpu::TextureFormat) -> bool {
    use wgpu::TextureFormat::*;
    matches!(
        format,
        Bc1RgbaUnorm
            | Bc1RgbaUnormSrgb
            | Bc2RgbaUnorm
            | Bc2RgbaUnormSrgb
            | Bc3RgbaUnorm
            | Bc3RgbaUnormSrgb
            | Bc4RUnorm
            | Bc4RSnorm
            | Bc5RgUnorm
            | Bc5RgSnorm
            | Bc6hRgbUfloat
            | Bc6hRgbFloat
            | Bc7RgbaUnorm
            | Bc7RgbaUnormSrgb
    )
}

pub fn format_name(format: wgpu::TextureFormat) -> String {
    format!("{format:?}")
}

pub fn decode_texel_linear(format: wgpu::TextureFormat, bytes: &[u8]) -> [f32; 4] {
    let srgb = is_srgb(format);
    let raw = decode_texel_raw_f32(format, bytes);
    if srgb {
        [
            srgb_to_linear(raw[0]),
            srgb_to_linear(raw[1]),
            srgb_to_linear(raw[2]),
            raw[3],
        ]
    } else {
        raw
    }
}

fn rgb565(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 31) as u8;
    let g = ((c >> 5) & 63) as u8;
    let b = (c & 31) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

fn bc_color(block: &[u8], tx: u32, ty: u32, force_four_color: bool, has_alpha: bool) -> [f32; 4] {
    let get = |i: usize| block.get(i).copied().unwrap_or(0);
    let c0 = u16::from_le_bytes([get(0), get(1)]);
    let c1 = u16::from_le_bytes([get(2), get(3)]);
    let indices = u32::from_le_bytes([get(4), get(5), get(6), get(7)]);
    let idx = (indices >> ((ty * 4 + tx) * 2)) & 3;
    let e0 = rgb565(c0);
    let e1 = rgb565(c1);
    let mix = |a: u8, b: u8, wa: u32, wb: u32| -> f32 {
        ((a as u32 * wa + b as u32 * wb) / (wa + wb)) as f32 / 255.0
    };
    let alpha = 255u8;
    let (r, g, b) = match idx {
        0 => (
            e0[0] as f32 / 255.0,
            e0[1] as f32 / 255.0,
            e0[2] as f32 / 255.0,
        ),
        1 => (
            e1[0] as f32 / 255.0,
            e1[1] as f32 / 255.0,
            e1[2] as f32 / 255.0,
        ),
        2 => (
            mix(e0[0], e1[0], 2, 1),
            mix(e0[1], e1[1], 2, 1),
            mix(e0[2], e1[2], 2, 1),
        ),
        _ => {
            if force_four_color || c0 > c1 {
                (
                    mix(e0[0], e1[0], 1, 2),
                    mix(e0[1], e1[1], 1, 2),
                    mix(e0[2], e1[2], 1, 2),
                )
            } else if has_alpha {
                return [0.0, 0.0, 0.0, 0.0];
            } else {
                (
                    mix(e0[0], e1[0], 1, 1),
                    mix(e0[1], e1[1], 1, 1),
                    mix(e0[2], e1[2], 1, 1),
                )
            }
        }
    };
    [r, g, b, alpha as f32 / 255.0]
}

fn bc_alpha_value(block: &[u8], tx: u32, ty: u32) -> u8 {
    let a0 = block.first().copied().unwrap_or(0) as u32;
    let a1 = block.get(1).copied().unwrap_or(0) as u32;
    let mut idx48: u64 = 0;
    for i in 0..6 {
        idx48 |= (block.get(2 + i).copied().unwrap_or(0) as u64) << (i * 8);
    }
    let idx = (idx48 >> ((ty * 4 + tx) * 3)) & 7;
    let table: [u32; 8] = if a0 > a1 {
        [
            a0,
            a1,
            (6 * a0 + a1) / 7,
            (5 * a0 + 2 * a1) / 7,
            (4 * a0 + 3 * a1) / 7,
            (3 * a0 + 4 * a1) / 7,
            (2 * a0 + 5 * a1) / 7,
            (a0 + 6 * a1) / 7,
        ]
    } else {
        [
            a0,
            a1,
            (4 * a0 + a1) / 5,
            (3 * a0 + 2 * a1) / 5,
            (2 * a0 + 3 * a1) / 5,
            (a0 + 4 * a1) / 5,
            0,
            255,
        ]
    };
    table[idx as usize].min(255) as u8
}

/// Decode one texel of a BC block. `block` is the full compressed block
/// (8 or 16 bytes); tx/ty are the texel position inside the 4x4 block.
/// Returns encoded-space values; caller applies sRGB conversion if needed.
pub fn decode_bc_texel(format: wgpu::TextureFormat, block: &[u8], tx: u32, ty: u32) -> [f32; 4] {
    if tx >= 4 || ty >= 4 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    use wgpu::TextureFormat::*;
    match format {
        Bc1RgbaUnorm | Bc1RgbaUnormSrgb => bc_color(block, tx, ty, false, true),
        Bc2RgbaUnorm | Bc2RgbaUnormSrgb => {
            let nibble = block
                .get(((ty * 4 + tx) / 2) as usize)
                .copied()
                .unwrap_or(0);
            let a4 = if (tx + ty * 4) % 2 == 0 {
                nibble & 0x0f
            } else {
                nibble >> 4
            };
            let a = (a4 * 17) as f32 / 255.0;
            let mut c = bc_color(&block[8..], tx, ty, true, false);
            c[3] = a;
            c
        }
        Bc3RgbaUnorm | Bc3RgbaUnormSrgb => {
            let a = bc_alpha_value(block, tx, ty) as f32 / 255.0;
            let mut c = bc_color(&block[8..], tx, ty, true, false);
            c[3] = a;
            c
        }
        Bc4RUnorm => {
            let v = bc_alpha_value(block, tx, ty) as f32 / 255.0;
            [v, 0.0, 0.0, 1.0]
        }
        Bc4RSnorm => {
            let v = bc_alpha_value(block, tx, ty) as i8 as f32 / 127.0;
            [v, 0.0, 0.0, 1.0]
        }
        Bc5RgUnorm => {
            let x = bc_alpha_value(block, tx, ty) as f32 / 255.0;
            let y = bc_alpha_value(&block[8..], tx, ty) as f32 / 255.0;
            [x, y, 0.0, 1.0]
        }
        Bc5RgSnorm => {
            let x = bc_alpha_value(block, tx, ty) as i8 as f32 / 127.0;
            let y = bc_alpha_value(&block[8..], tx, ty) as i8 as f32 / 127.0;
            [x, y, 0.0, 1.0]
        }
        Bc7RgbaUnorm | Bc7RgbaUnormSrgb => crate::bc7::decode_bc7_texel(block, tx, ty),
        Bc6hRgbUfloat => crate::bc6h::decode_bc6h_texel(block, tx, ty, false),
        Bc6hRgbFloat => crate::bc6h::decode_bc6h_texel(block, tx, ty, true),
        _ => {
            if !BC_LOGGED.swap(true, Ordering::SeqCst) {
                eprintln!("recwgpu: BC decode for {format:?} not implemented; returning magenta");
            }
            [1.0, 0.0, 1.0, 1.0]
        }
    }
}

pub fn decode_texel_raw_f32(format: wgpu::TextureFormat, b: &[u8]) -> [f32; 4] {
    use wgpu::TextureFormat::*;
    let u8v = |i: usize| b.get(i).copied().unwrap_or(0) as f32 / 255.0;
    let i8v = |i: usize| b.get(i).copied().unwrap_or(0) as i8 as f32 / 127.0;
    let u16v = |i: usize| {
        if i + 1 < b.len() {
            u16::from_le_bytes([b[i], b[i + 1]]) as f32 / 65535.0
        } else {
            0.0
        }
    };
    let i16v = |i: usize| {
        if i + 1 < b.len() {
            i16::from_le_bytes([b[i], b[i + 1]]) as f32 / 32767.0
        } else {
            0.0
        }
    };
    let f16v = |i: usize| {
        if i + 1 < b.len() {
            crate::interp::half_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
        } else {
            0.0
        }
    };
    match format {
        R8Unorm => [u8v(0), 0.0, 0.0, 1.0],
        R8Snorm => [i8v(0), 0.0, 0.0, 1.0],
        Rg8Unorm => [u8v(0), u8v(1), 0.0, 1.0],
        Rg8Snorm => [i8v(0), i8v(1), 0.0, 1.0],
        Rgba8Unorm | Rgba8UnormSrgb => [u8v(0), u8v(1), u8v(2), u8v(3)],
        Bgra8Unorm | Bgra8UnormSrgb => [u8v(2), u8v(1), u8v(0), u8v(3)],
        Rgb10a2Unorm => {
            if b.len() >= 4 {
                let v = u32::from_le_bytes(b[..4].try_into().unwrap());
                [
                    ((v & 0x3ff) as f32) / 1023.0,
                    (((v >> 10) & 0x3ff) as f32) / 1023.0,
                    (((v >> 20) & 0x3ff) as f32) / 1023.0,
                    ((v >> 30) & 3) as f32 / 3.0,
                ]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        }
        R16Unorm => [u16v(0), 0.0, 0.0, 1.0],
        R16Snorm => [i16v(0), 0.0, 0.0, 1.0],
        R16Float => [f16v(0), 0.0, 0.0, 1.0],
        Rg16Unorm => [u16v(0), u16v(2), 0.0, 1.0],
        Rg16Snorm => [i16v(0), i16v(2), 0.0, 1.0],
        Rg16Float => [f16v(0), f16v(2), 0.0, 1.0],
        Rgba16Unorm => [u16v(0), u16v(2), u16v(4), u16v(6)],
        Rgba16Snorm => [i16v(0), i16v(2), i16v(4), i16v(6)],
        Rgba16Float => [f16v(0), f16v(2), f16v(4), f16v(6)],
        R32Float => [f32v(b, 0), 0.0, 0.0, 1.0],
        Rg32Float => [f32v(b, 0), f32v(b, 4), 0.0, 1.0],
        Rgba32Float => [f32v(b, 0), f32v(b, 4), f32v(b, 8), f32v(b, 12)],
        R32Uint => [u32v(b, 0) as f32, 0.0, 0.0, 1.0],
        Rg32Uint => [u32v(b, 0) as f32, u32v(b, 4) as f32, 0.0, 1.0],
        Rgba32Uint => [
            u32v(b, 0) as f32,
            u32v(b, 4) as f32,
            u32v(b, 8) as f32,
            u32v(b, 12) as f32,
        ],
        R32Sint => [i32v(b, 0) as f32, 0.0, 0.0, 1.0],
        Rg32Sint => [i32v(b, 0) as f32, i32v(b, 4) as f32, 0.0, 1.0],
        Rgba32Sint => [
            i32v(b, 0) as f32,
            i32v(b, 4) as f32,
            i32v(b, 8) as f32,
            i32v(b, 12) as f32,
        ],
        Depth32Float | Depth24Plus | Depth24PlusStencil8 | Depth32FloatStencil8 => {
            [read_depth_bytes(format, b, 0), 0.0, 0.0, 1.0]
        }
        Stencil8 => [b.get(0).copied().unwrap_or(0) as f32 / 255.0, 0.0, 0.0, 1.0],
        _ => {
            if !BC_LOGGED.swap(true, Ordering::SeqCst) {
                eprintln!(
                    "recwgpu: texel decode for compressed format {format:?} not implemented yet (Phase 3); returning magenta"
                );
            }
            [1.0, 0.0, 1.0, 1.0]
        }
    }
}

fn f32v(b: &[u8], off: usize) -> f32 {
    if off + 4 <= b.len() {
        f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    } else {
        0.0
    }
}
fn u32v(b: &[u8], off: usize) -> u32 {
    if off + 4 <= b.len() {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    } else {
        0
    }
}
fn i32v(b: &[u8], off: usize) -> i32 {
    u32v(b, off) as i32
}

pub fn encode_texel_linear(format: wgpu::TextureFormat, vals: [f32; 4]) -> Vec<u8> {
    let srgb = is_srgb(format);
    let v = if srgb {
        [
            linear_to_srgb(vals[0]),
            linear_to_srgb(vals[1]),
            linear_to_srgb(vals[2]),
            vals[3],
        ]
    } else {
        vals
    };
    encode_texel_raw(format, v)
}

pub fn encode_texel_raw(format: wgpu::TextureFormat, v: [f32; 4]) -> Vec<u8> {
    use wgpu::TextureFormat::*;
    let u8e = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    let i8e = |x: f32| (x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
    let u16e = |x: f32| (x.clamp(0.0, 1.0) * 65535.0).round() as u16;
    let i16e = |x: f32| (x.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    match format {
        R8Unorm => vec![u8e(v[0])],
        R8Snorm => vec![i8e(v[0])],
        Rg8Unorm => vec![u8e(v[0]), u8e(v[1])],
        Rg8Snorm => vec![i8e(v[0]), i8e(v[1])],
        R8Uint => vec![v[0] as u8],
        Rg8Uint => vec![v[0] as u8, v[1] as u8],
        Rgba8Unorm | Rgba8UnormSrgb => vec![u8e(v[0]), u8e(v[1]), u8e(v[2]), u8e(v[3])],
        Bgra8Unorm | Bgra8UnormSrgb => vec![u8e(v[2]), u8e(v[1]), u8e(v[0]), u8e(v[3])],
        Rgba8Uint => vec![v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8],
        R16Unorm => u16e(v[0]).to_le_bytes().to_vec(),
        R16Snorm => i16e(v[0]).to_le_bytes().to_vec(),
        R16Float => crate::interp::f32_to_half(v[0]).to_le_bytes().to_vec(),
        Rg16Unorm => [u16e(v[0]).to_le_bytes(), u16e(v[1]).to_le_bytes()].concat(),
        Rg16Snorm => [i16e(v[0]).to_le_bytes(), i16e(v[1]).to_le_bytes()].concat(),
        Rg16Float => [
            crate::interp::f32_to_half(v[0]).to_le_bytes(),
            crate::interp::f32_to_half(v[1]).to_le_bytes(),
        ]
        .concat(),
        Rgba16Unorm => [
            u16e(v[0]).to_le_bytes(),
            u16e(v[1]).to_le_bytes(),
            u16e(v[2]).to_le_bytes(),
            u16e(v[3]).to_le_bytes(),
        ]
        .concat(),
        Rgba16Snorm => [
            i16e(v[0]).to_le_bytes(),
            i16e(v[1]).to_le_bytes(),
            i16e(v[2]).to_le_bytes(),
            i16e(v[3]).to_le_bytes(),
        ]
        .concat(),
        Rgba16Float => [
            crate::interp::f32_to_half(v[0]).to_le_bytes(),
            crate::interp::f32_to_half(v[1]).to_le_bytes(),
            crate::interp::f32_to_half(v[2]).to_le_bytes(),
            crate::interp::f32_to_half(v[3]).to_le_bytes(),
        ]
        .concat(),
        R32Float => v[0].to_le_bytes().to_vec(),
        Rg32Float => [v[0].to_le_bytes(), v[1].to_le_bytes()].concat(),
        Rgba32Float => [
            v[0].to_le_bytes(),
            v[1].to_le_bytes(),
            v[2].to_le_bytes(),
            v[3].to_le_bytes(),
        ]
        .concat(),
        R32Uint => (v[0] as u32).to_le_bytes().to_vec(),
        Rg32Uint => [(v[0] as u32).to_le_bytes(), (v[1] as u32).to_le_bytes()].concat(),
        Rgba32Uint => [
            (v[0] as u32).to_le_bytes(),
            (v[1] as u32).to_le_bytes(),
            (v[2] as u32).to_le_bytes(),
            (v[3] as u32).to_le_bytes(),
        ]
        .concat(),
        R32Sint => (v[0] as i32).to_le_bytes().to_vec(),
        Rg32Sint => [(v[0] as i32).to_le_bytes(), (v[1] as i32).to_le_bytes()].concat(),
        Rgba32Sint => [
            (v[0] as i32).to_le_bytes(),
            (v[1] as i32).to_le_bytes(),
            (v[2] as i32).to_le_bytes(),
            (v[3] as i32).to_le_bytes(),
        ]
        .concat(),
        Depth32Float => v[0].to_le_bytes().to_vec(),
        Depth24Plus | Depth24PlusStencil8 => {
            let d24 = (v[0].clamp(0.0, 1.0) * 16777215.0).round() as u32;
            ((d24 << 8) as u32).to_le_bytes().to_vec()
        }
        Depth32FloatStencil8 => {
            let mut out = v[0].to_le_bytes().to_vec();
            out.extend_from_slice(&[0, 0, 0, 0]);
            out
        }
        Stencil8 => vec![u8e(v[0])],
        _ => vec![0u8; texel_bytes(format)],
    }
}

pub(crate) fn dummy_texture_view() -> Arc<TextureViewInner> {
    static DUMMY: std::sync::OnceLock<Arc<TextureViewInner>> = std::sync::OnceLock::new();
    DUMMY
        .get_or_init(|| {
            let tex = crate::objects::make_texture_inner(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                texture_binding_view_dimension: None,
                view_formats: &[],
            });
            crate::objects::make_view_inner(tex, &wgpu::TextureViewDescriptor::default())
        })
        .clone()
}

pub(crate) fn dummy_sampler() -> Arc<SamplerInner> {
    static DUMMY: std::sync::OnceLock<Arc<SamplerInner>> = std::sync::OnceLock::new();
    DUMMY
        .get_or_init(|| {
            Arc::new(SamplerInner {
                address_u: wgpu::AddressMode::ClampToEdge,
                address_v: wgpu::AddressMode::ClampToEdge,
                address_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                lod_min_clamp: 0.0,
                lod_max_clamp: 0.0,
                compare: None,
            })
        })
        .clone()
}

fn view_of(v: &Val) -> Arc<TextureViewInner> {
    match v {
        Val::Texture(t) => t.clone(),
        other => {
            log::warn!("recwgpu texture: expected texture value, got {other:?}; using dummy");
            dummy_texture_view()
        }
    }
}

fn sampler_of(v: &Val) -> Arc<SamplerInner> {
    match v {
        Val::Sampler(s) => s.clone(),
        other => {
            log::warn!("recwgpu texture: expected sampler value, got {other:?}; using dummy");
            dummy_sampler()
        }
    }
}

fn wrap_index(i: i32, size: i32, mode: wgpu::AddressMode) -> Option<i32> {
    if size <= 0 {
        return None;
    }
    match mode {
        wgpu::AddressMode::ClampToEdge => Some(i.clamp(0, size - 1)),
        wgpu::AddressMode::Repeat => Some(i.rem_euclid(size)),
        wgpu::AddressMode::MirrorRepeat => {
            let period = 2 * size;
            let m = i.rem_euclid(period);
            Some(if m < size { m } else { period - 1 - m })
        }
        wgpu::AddressMode::ClampToBorder => {
            if i < 0 || i >= size {
                None
            } else {
                Some(i)
            }
        }
        _ => Some(i.clamp(0, size - 1)),
    }
}

pub fn fetch_texel_bytes(
    view: &TextureViewInner,
    mip: u32,
    x: i32,
    y: i32,
    layer: i32,
    sampler: Option<&SamplerInner>,
    coord3d: bool,
    sample: u32,
) -> Option<Vec<u8>> {
    let tex = &view.texture;
    let level_idx = (view.base_mip_level + mip) as usize;
    if level_idx >= tex.levels.len() {
        return None;
    }
    let level = &tex.levels[level_idx];
    let (bw, bh) = format_block_dims(tex.format);
    let xi = if bw == 1 { x } else { x };
    let (wx, wy) = if let Some(s) = sampler {
        if !coord3d {
            let mx = wrap_index(xi, level.width as i32, s.address_u);
            let my = wrap_index(y, level.height as i32, s.address_v);
            match (mx, my) {
                (Some(a), Some(b)) => (a, b),
                _ => {
                    if !BORDER_LOGGED.swap(true, Ordering::SeqCst) {
                        eprintln!(
                            "recwgpu: ClampToBorder fetch outside returns transparent black (border color unsupported)"
                        );
                    }
                    return None;
                }
            }
        } else {
            (
                x.clamp(0, level.width as i32 - 1),
                y.clamp(0, level.height as i32 - 1),
            )
        }
    } else {
        (
            x.clamp(0, level.width as i32 - 1),
            y.clamp(0, level.height as i32 - 1),
        )
    };
    let pl = plane_layout(
        tex.format,
        wgpu::TextureAspect::All,
        level.width,
        level.height,
    );
    let rb = pl.storage_row_bytes;
    let layer_idx = (view.base_array_layer as i32 + layer.max(0)) as usize;
    let sample_off = sample as usize * pl.storage_layer_stride * level.depth_layers as usize;
    let fetch = |data: &[u8]| -> Option<Vec<u8>> {
        if bw == 1 && bh == 1 {
            let off = sample_off
                + layer_idx * pl.storage_layer_stride
                + (wy.max(0) as usize) * rb
                + (wx.max(0) as usize) * texel_bytes(tex.format);
            let end = (off + texel_bytes(tex.format)).min(data.len());
            if off >= data.len() {
                return None;
            }
            let mut out = data[off..end].to_vec();
            out.resize(texel_bytes(tex.format), 0);
            Some(out)
        } else {
            let bx = (wx.max(0) as u32) / bw;
            let by = (wy.max(0) as u32) / bh;
            let off = sample_off
                + layer_idx * pl.storage_layer_stride
                + (by as usize) * rb
                + (bx as usize) * texel_bytes(tex.format);
            let end = (off + texel_bytes(tex.format)).min(data.len());
            if off >= data.len() {
                return None;
            }
            let mut out = data[off..end].to_vec();
            out.resize(texel_bytes(tex.format), 0);
            Some(out)
        }
    };
    if let Some((base, len)) = band_acquire_read(level) {
        let data: &[u8] = unsafe { std::slice::from_raw_parts(base, len) };
        return fetch(data);
    }
    let data = level.data.lock().unwrap();
    fetch(&data)
}

pub fn fetch_texel_linear(
    view: &TextureViewInner,
    mip: u32,
    x: i32,
    y: i32,
    layer: i32,
    sampler: Option<&SamplerInner>,
) -> [f32; 4] {
    if is_bc(view.format) {
        let (lw, lh, _) = view.texture.level_dims(view.base_mip_level + mip);
        let (wx, wy) = match sampler {
            Some(s) => (
                wrap_index(x, lw as i32, s.address_u),
                wrap_index(y, lh as i32, s.address_v),
            ),
            None => (
                Some(x.clamp(0, lw as i32 - 1)),
                Some(y.clamp(0, lh as i32 - 1)),
            ),
        };
        let (Some(wx), Some(wy)) = (wx, wy) else {
            return [0.0, 0.0, 0.0, 0.0];
        };
        return match fetch_texel_bytes(view, mip, wx, wy, layer, sampler, false, 0) {
            Some(block) => {
                let raw = decode_bc_texel(view.format, &block, (wx % 4) as u32, (wy % 4) as u32);
                if is_srgb(view.format) {
                    [
                        srgb_to_linear(raw[0]),
                        srgb_to_linear(raw[1]),
                        srgb_to_linear(raw[2]),
                        raw[3],
                    ]
                } else {
                    raw
                }
            }
            None => [0.0, 0.0, 0.0, 0.0],
        };
    }
    match fetch_texel_bytes(view, mip, x, y, layer, sampler, false, 0) {
        Some(bytes) => decode_texel_linear(view.format, &bytes),
        None => [0.0, 0.0, 0.0, 0.0],
    }
}

pub(crate) fn sample_texture_level(
    view: &TextureViewInner,
    sampler: &SamplerInner,
    lod: f32,
    uv: [f32; 3],
    layer: i32,
    clamp_to_edge: bool,
) -> [f32; 4] {
    let max_level = (view.mip_count().saturating_sub(1)) as f32;
    let lod = lod
        .clamp(
            sampler.lod_min_clamp,
            sampler.lod_max_clamp.max(sampler.lod_min_clamp),
        )
        .clamp(0.0, max_level);
    let base = lod.floor() as u32;
    let upper = (base + 1).min(view.mip_count().saturating_sub(1));
    let frac = lod - lod.floor();
    let layer = match view.texture.dimension {
        wgpu::TextureDimension::D3 => {
            let (_, _, depth) = view.texture.level_dims(view.base_mip_level);
            ((uv[2] * depth as f32).floor() as i32).clamp(0, depth.saturating_sub(1) as i32)
        }
        _ => layer,
    };
    let s0 = sample_single_level(view, sampler, base, uv, layer, clamp_to_edge, lod <= 0.0);
    if frac <= 0.0 || sampler.mipmap_filter == wgpu::MipmapFilterMode::Nearest || upper == base {
        return s0;
    }
    let s1 = sample_single_level(view, sampler, upper, uv, layer, clamp_to_edge, false);
    [
        s0[0] + (s1[0] - s0[0]) * frac,
        s0[1] + (s1[1] - s0[1]) * frac,
        s0[2] + (s1[2] - s0[2]) * frac,
        s0[3] + (s1[3] - s0[3]) * frac,
    ]
}

fn sample_single_level(
    view: &TextureViewInner,
    sampler: &SamplerInner,
    mip: u32,
    uv_in: [f32; 3],
    layer: i32,
    clamp_to_edge: bool,
    is_mag: bool,
) -> [f32; 4] {
    let tex = &view.texture;
    let level_idx = (view.base_mip_level + mip) as usize;
    let (lw_raw, lh_raw, _ld) = tex.level_dims(level_idx.min(tex.levels.len() - 1) as u32);
    let lw = lw_raw as f32;
    let lh = lh_raw as f32;
    let mut uv = uv_in;
    if clamp_to_edge {
        uv[0] = uv[0].clamp(0.5 / lw, 1.0 - 0.5 / lw);
        uv[1] = uv[1].clamp(0.5 / lh, 1.0 - 0.5 / lh);
    }
    let filter = if is_mag {
        sampler.mag_filter
    } else {
        sampler.min_filter
    };
    if filter == wgpu::FilterMode::Nearest {
        let x = (uv[0] * lw).floor() as i32;
        let y = (uv[1] * lh).floor() as i32;
        fetch_texel_linear(view, mip, x, y, layer, Some(sampler))
    } else {
        let fx = uv[0] * lw - 0.5;
        let fy = uv[1] * lh - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let (bw, bh) = format_block_dims(tex.format);
        let slice_fetch = |x: i32,
                           y: i32,
                           data: &[u8],
                           pl: &PlaneLayout,
                           tb: usize,
                           layer_idx: usize|
         -> [f32; 4] {
            let (Some(wx), Some(wy)) = (
                wrap_index(x, lw_raw as i32, sampler.address_u),
                wrap_index(y, lh_raw as i32, sampler.address_v),
            ) else {
                return [0.0; 4];
            };
            let off = layer_idx * pl.storage_layer_stride
                + (wy.max(0) as usize) * pl.storage_row_bytes
                + (wx.max(0) as usize) * tb;
            if off >= data.len() {
                return [0.0; 4];
            }
            if tex.format == wgpu::TextureFormat::R8Unorm {
                static DIV255: std::sync::OnceLock<Box<[f32; 256]>> = std::sync::OnceLock::new();
                let table = DIV255.get_or_init(|| {
                    let mut t = Box::new([0.0f32; 256]);
                    for (i, slot) in t.iter_mut().enumerate() {
                        *slot = i as f32 / 255.0;
                    }
                    t
                });
                return [table[data[off] as usize], 0.0, 0.0, 1.0];
            }
            let end = (off + tb).min(data.len());
            if end - off == tb {
                decode_texel_linear(tex.format, &data[off..end])
            } else {
                let mut buf = vec![0u8; tb];
                buf[..end - off].copy_from_slice(&data[off..end]);
                decode_texel_linear(tex.format, &buf)
            }
        };
        let corners = |data: &[u8]| {
            let pl = plane_layout(tex.format, wgpu::TextureAspect::All, lw_raw, lh_raw);
            let tb = texel_bytes(tex.format);
            let layer_idx = (view.base_array_layer as i32 + layer.max(0)) as usize;
            (
                slice_fetch(x0, y0, data, &pl, tb, layer_idx),
                slice_fetch(x0 + 1, y0, data, &pl, tb, layer_idx),
                slice_fetch(x0, y0 + 1, data, &pl, tb, layer_idx),
                slice_fetch(x0 + 1, y0 + 1, data, &pl, tb, layer_idx),
            )
        };
        let (c00, c10, c01, c11) =
            if bw == 1 && bh == 1 && !is_bc(tex.format) && level_idx < tex.levels.len() {
                let level = &tex.levels[level_idx];
                match band_acquire_read(level) {
                    Some((base, n)) => corners(unsafe { std::slice::from_raw_parts(base, n) }),
                    None => {
                        let data = level.data.lock().unwrap();
                        corners(&data)
                    }
                }
            } else {
                (
                    fetch_texel_linear(view, mip, x0, y0, layer, Some(sampler)),
                    fetch_texel_linear(view, mip, x0 + 1, y0, layer, Some(sampler)),
                    fetch_texel_linear(view, mip, x0, y0 + 1, layer, Some(sampler)),
                    fetch_texel_linear(view, mip, x0 + 1, y0 + 1, layer, Some(sampler)),
                )
            };
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
pub fn image_sample(
    runner: &Runner,
    frame_id: Option<u32>,
    arena: &Arena<Expression>,
    coord_expr: Handle<Expression>,
    img: &Val,
    samp: &Val,
    gather: Option<SwizzleComponent>,
    coord: &Val,
    layer: Option<i32>,
    offset: Option<&Val>,
    level_kind: &SampleLevel,
    bias: Option<f32>,
    grad: Option<&(Val, Val)>,
    depth_ref: Option<f32>,
    clamp_to_edge: bool,
) -> Val {
    let view = view_of(img);
    let sampler = sampler_of(samp);
    let elems = coord.flat_scalars();
    let mut uv = [0.0f32; 3];
    uv[0] = elems.first().map(|v| v.as_f32()).unwrap_or(0.0);
    uv[1] = elems.get(1).map(|v| v.as_f32()).unwrap_or(0.0);
    uv[2] = elems.get(2).map(|v| v.as_f32()).unwrap_or(0.0);
    if let Some(off) = offset {
        let (bw, bh, _) = view.texture.level_dims(view.base_mip_level);
        let oe = off.flat_scalars();
        uv[0] += oe.first().map(|v| v.as_f32()).unwrap_or(0.0) / bw.max(1) as f32;
        uv[1] += oe.get(1).map(|v| v.as_f32()).unwrap_or(0.0) / bh.max(1) as f32;
    }
    let layer_val = layer.unwrap_or(0);
    let tex = &view.texture;
    let lod: f32 = match level_kind {
        SampleLevel::Zero => 0.0,
        SampleLevel::Exact(h) => runner.eval(frame_id, arena, *h).as_f32(),
        SampleLevel::Bias(_) => {
            let auto = auto_lod(runner, frame_id, arena, coord_expr, coord, &view, uv);
            auto + bias.unwrap_or(0.0)
        }
        SampleLevel::Auto => auto_lod(runner, frame_id, arena, coord_expr, coord, &view, uv),
        SampleLevel::Gradient { .. } => {
            if let Some((gx, gy)) = grad {
                lod_from_grads(&view, gx, gy)
            } else {
                0.0
            }
        }
    };
    let lod = lod.clamp(
        sampler.lod_min_clamp,
        sampler.lod_max_clamp.max(sampler.lod_min_clamp),
    );
    if let Some(gather_comp) = gather {
        let mip = (lod as u32).min(view.mip_count().saturating_sub(1));
        let level_idx = (view.base_mip_level + mip) as usize;
        let (lw, lh, _) = tex.level_dims(level_idx.min(tex.levels.len() - 1) as u32);
        let x = (uv[0] * lw as f32 - 0.5).floor() as i32;
        let y = (uv[1] * lh as f32 - 0.5).floor() as i32;
        let comp = match gather_comp {
            SwizzleComponent::X => 0usize,
            SwizzleComponent::Y => 1,
            SwizzleComponent::Z => 2,
            SwizzleComponent::W => 3,
        };
        let offs = [(0, 0), (1, 0), (0, 1), (1, 1)];
        let vals: Vec<f32> = offs
            .iter()
            .map(|(dx, dy)| {
                fetch_texel_linear(&view, mip, x + dx, y + dy, layer_val, Some(&sampler))[comp]
            })
            .collect();
        return Val::Vec(vals.iter().map(|v| Val::F32(*v)).collect());
    }
    if let (Some(cmp), Some(reference)) = (sampler.compare, depth_ref) {
        let sampled = sample_texture_level(&view, &sampler, lod, uv, layer_val, clamp_to_edge);
        let pass = compare_fn(cmp, sampled[0], reference);
        return Val::F32(if pass { 1.0 } else { 0.0 });
    }
    let _ = tex;
    let sampled = sample_texture_level(&view, &sampler, lod, uv, layer_val, clamp_to_edge);
    if is_depth(view.format) {
        return Val::F32(sampled[0]);
    }
    Val::Vec(sampled.iter().map(|v| Val::F32(*v)).collect())
}

pub(crate) fn compare_fn(cmp: wgpu::CompareFunction, a: f32, b: f32) -> bool {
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

fn auto_lod(
    runner: &Runner,
    frame_id: Option<u32>,
    arena: &Arena<Expression>,
    coord_expr: Handle<Expression>,
    coord: &Val,
    view: &TextureViewInner,
    _uv: [f32; 3],
) -> f32 {
    let dx = runner.neighbour_value(frame_id, arena, coord_expr, naga::ir::DerivativeAxis::X);
    let dy = runner.neighbour_value(frame_id, arena, coord_expr, naga::ir::DerivativeAxis::Y);
    match (dx, dy) {
        (Some(dx), Some(dy)) => {
            let dx = crate::interp::map2(&dx, coord, &|x, y| crate::interp::sub_scalar(x, y));
            let dy = crate::interp::map2(&dy, coord, &|x, y| crate::interp::sub_scalar(x, y));
            lod_from_grads(view, &dx, &dy)
        }
        _ => 0.0,
    }
}

pub(crate) fn lod_from_grads(view: &TextureViewInner, dx: &Val, dy: &Val) -> f32 {
    let (w, h, _) = view.texture.level_dims(view.base_mip_level);
    let d = dx.flat_scalars();
    let e = dy.flat_scalars();
    let dudx = d.first().map(|v| v.as_f32()).unwrap_or(0.0) * w as f32;
    let dvdx = d.get(1).map(|v| v.as_f32()).unwrap_or(0.0) * h as f32;
    let dudy = e.first().map(|v| v.as_f32()).unwrap_or(0.0) * w as f32;
    let dvdy = e.get(1).map(|v| v.as_f32()).unwrap_or(0.0) * h as f32;
    let rho_x = (dudx * dudx + dvdx * dvdx).sqrt();
    let rho_y = (dudy * dudy + dvdy * dvdy).sqrt();
    rho_x.max(rho_y).max(1e-6).log2().max(0.0)
}

pub fn image_load(
    img: &Val,
    coord: &Val,
    layer: Option<i32>,
    mip: u32,
    sample: Option<u32>,
) -> Val {
    let view = view_of(img);
    let elems = coord.flat_scalars();
    let x = elems.first().map(|v| v.as_i64()).unwrap_or(0) as i32;
    let y = elems.get(1).map(|v| v.as_i64()).unwrap_or(0) as i32;
    let bytes = fetch_texel_bytes(
        &view,
        mip,
        x,
        y,
        layer.unwrap_or(0),
        None,
        false,
        sample.unwrap_or(0),
    )
    .unwrap_or_else(|| vec![0u8; texel_bytes(view.format)]);
    if is_bc(view.format) {
        let (lw, lh, _) = view.texture.level_dims(view.base_mip_level + mip);
        let cx = x.clamp(0, lw as i32 - 1).max(0);
        let cy = y.clamp(0, lh as i32 - 1).max(0);
        let raw = decode_bc_texel(view.format, &bytes, (cx % 4) as u32, (cy % 4) as u32);
        let v = if is_srgb(view.format) {
            [
                srgb_to_linear(raw[0]),
                srgb_to_linear(raw[1]),
                srgb_to_linear(raw[2]),
                raw[3],
            ]
        } else {
            raw
        };
        return Val::Vec(v.iter().map(|x| Val::F32(*x)).collect());
    }
    texel_to_val(view.format, &bytes)
}

pub fn texel_to_val(format: wgpu::TextureFormat, bytes: &[u8]) -> Val {
    use wgpu::TextureFormat::*;
    match format {
        R32Uint | Rg32Uint | Rgba32Uint => {
            let n = match format {
                R32Uint => 1,
                Rg32Uint => 2,
                _ => 4,
            };
            let vals: Vec<Val> = (0..n).map(|i| Val::U32(u32v(bytes, i * 4))).collect();
            if n == 1 {
                vals[0].clone()
            } else {
                Val::Vec(vals)
            }
        }
        R32Sint | Rg32Sint | Rgba32Sint => {
            let n = match format {
                R32Sint => 1,
                Rg32Sint => 2,
                _ => 4,
            };
            let vals: Vec<Val> = (0..n).map(|i| Val::I32(i32v(bytes, i * 4))).collect();
            if n == 1 {
                vals[0].clone()
            } else {
                Val::Vec(vals)
            }
        }
        Depth32Float | Depth24Plus | Depth24PlusStencil8 | Depth32FloatStencil8 => {
            Val::F32(read_depth_bytes(format, bytes, 0))
        }
        _ => {
            let lin = decode_texel_linear(format, bytes);
            Val::Vec(lin.iter().map(|v| Val::F32(*v)).collect())
        }
    }
}

pub fn image_store(
    img: &Val,
    coord: &Val,
    layer: Option<i32>,
    value: &Val,
    _shared: &crate::interp::ExecShared,
) {
    image_store_value(img, coord, layer, value);
}

pub fn image_store_value(img: &Val, coord: &Val, layer: Option<i32>, value: &Val) {
    let view = view_of(img);
    let tex = view.texture.clone();
    let elems = coord.flat_scalars();
    let x = elems.first().map(|v| v.as_i64()).unwrap_or(0) as i32;
    let y = elems.get(1).map(|v| v.as_i64()).unwrap_or(0) as i32;
    if x < 0 || y < 0 {
        return;
    }
    let Some(level) = tex.level(view.base_mip_level) else {
        return;
    };
    let vals: Vec<f32> = value.flat_scalars().iter().map(|v| v.as_f32()).collect();
    let mut arr = [0.0f32; 4];
    arr[3] = 1.0;
    for (i, v) in vals.iter().enumerate().take(4) {
        arr[i] = *v;
    }
    // integer storage textures: encode from original scalar values when integral
    let bytes = if matches!(
        view.format,
        wgpu::TextureFormat::Rgba32Uint
            | wgpu::TextureFormat::R32Uint
            | wgpu::TextureFormat::Rg32Uint
    ) {
        let vs: Vec<Val> = value.flat_scalars();
        let mut out = Vec::new();
        for v in &vs {
            out.extend_from_slice(&(v.as_u64() as u32).to_le_bytes());
        }
        out
    } else if matches!(
        view.format,
        wgpu::TextureFormat::Rgba32Sint
            | wgpu::TextureFormat::R32Sint
            | wgpu::TextureFormat::Rg32Sint
    ) {
        let vs: Vec<Val> = value.flat_scalars();
        let mut out = Vec::new();
        for v in &vs {
            out.extend_from_slice(&(v.as_i64() as i32).to_le_bytes());
        }
        out
    } else {
        encode_texel_linear(view.format, arr)
    };
    let rb = row_bytes(tex.format, level.width);
    let layer_idx = (view.base_array_layer as i32 + layer.unwrap_or(0).max(0)) as usize;
    let off = layer_idx * rb * level.height as usize
        + (y as usize) * rb
        + (x as usize) * texel_bytes(tex.format);
    if let Some((base, len)) = band_acquire_write(level, y as u32) {
        let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, len) };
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

pub fn image_atomic(
    img: &Val,
    coord: &Val,
    layer: Option<i32>,
    fun: naga::ir::AtomicFunction,
    value: &Val,
) {
    let view = view_of(img);
    let tex = view.texture.clone();
    let elems = coord.flat_scalars();
    let x = elems.first().map(|v| v.as_i64()).unwrap_or(0) as i32;
    let y = elems.get(1).map(|v| v.as_i64()).unwrap_or(0) as i32;
    if x < 0 || y < 0 {
        return;
    }
    let Some(level) = tex.level(view.base_mip_level) else {
        return;
    };
    let rb = row_bytes(tex.format, level.width);
    let layer_idx = (view.base_array_layer as i32 + layer.unwrap_or(0).max(0)) as usize;
    let off = layer_idx * rb * level.height as usize
        + (y as usize) * rb
        + (x as usize) * texel_bytes(tex.format);
    if let Some((base, len)) = band_acquire_write(level, y as u32) {
        let data: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, len) };
        if off + 4 > data.len() {
            return;
        }
        let old = Val::U32(u32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
        let (new_val, _) = atomic_apply(&old, value, fun, |_| Val::U32(0));
        data[off..off + 4].copy_from_slice(&(new_val.as_u64() as u32).to_le_bytes());
        return;
    }
    let mut data = level.data.lock().unwrap();
    if off + 4 > data.len() {
        return;
    }
    let old = Val::U32(u32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
    let (new_val, _) = atomic_apply(&old, value, fun, |_| Val::U32(0));
    data[off..off + 4].copy_from_slice(&(new_val.as_u64() as u32).to_le_bytes());
}

pub fn image_query(img: &Val, query: ImageQuery, level: Option<u32>) -> Val {
    let view = view_of(img);
    let tex = &view.texture;
    match query {
        ImageQuery::Size { .. } => {
            let mip = level.unwrap_or(0);
            let idx = ((view.base_mip_level + mip) as usize).min(tex.levels.len() - 1);
            let (w, h, d) = tex.level_dims(idx as u32);
            match tex.dimension {
                wgpu::TextureDimension::D1 => Val::U32(w),
                wgpu::TextureDimension::D3 => Val::Vec(vec![Val::U32(w), Val::U32(h), Val::U32(d)]),
                _ => Val::Vec(vec![Val::U32(w), Val::U32(h)]),
            }
        }
        ImageQuery::NumLevels => Val::U32(view.mip_count()),
        ImageQuery::NumLayers => Val::U32(view.layer_count()),
        ImageQuery::NumSamples => Val::U32(tex.sample_count),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb10a2_alpha_spans_the_full_range() {
        let pack = |a: u32| a << 30;
        let alphas: Vec<f32> = (0..4)
            .map(|a| decode_texel_raw_f32(wgpu::TextureFormat::Rgb10a2Unorm, &pack(a).to_le_bytes())[3])
            .collect();
        assert_eq!(alphas, vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]);
    }
    use super::*;

    #[test]
    fn plane_layout_values() {
        use wgpu::TextureAspect::*;
        let all = plane_layout(wgpu::TextureFormat::Rgba8Unorm, All, 64, 32);
        assert_eq!(
            (
                all.storage_row_bytes,
                all.storage_layer_stride,
                all.block_bytes,
                all.offset_in_texel
            ),
            (256, 8192, 4, 0)
        );
        let depth = plane_layout(wgpu::TextureFormat::Depth32FloatStencil8, DepthOnly, 64, 32);
        assert_eq!(
            (
                depth.storage_row_bytes,
                depth.storage_layer_stride,
                depth.block_bytes,
                depth.offset_in_texel
            ),
            (512, 16384, 4, 0)
        );
        let stencil = plane_layout(
            wgpu::TextureFormat::Depth32FloatStencil8,
            StencilOnly,
            64,
            32,
        );
        assert_eq!((stencil.block_bytes, stencil.offset_in_texel), (1, 4));
        let stencil24 = plane_layout(
            wgpu::TextureFormat::Depth24PlusStencil8,
            StencilOnly,
            64,
            32,
        );
        assert_eq!((stencil24.block_bytes, stencil24.offset_in_texel), (1, 0));
    }

    #[test]
    fn texel_roundtrip_formats() {
        for format in [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureFormat::Rg32Float,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureFormat::R16Float,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let vals = [0.25f32, 0.5, 0.75, 1.0];
            let bytes = encode_texel_raw(format, vals);
            assert_eq!(bytes.len(), texel_bytes(format), "{format:?} len");
            let back = decode_texel_raw_f32(format, &bytes);
            for i in 0..4 {
                if i < format.describe_channels() {
                    assert!(
                        (back[i] - vals[i]).abs() < 0.02,
                        "{format:?} ch{i}: {} vs {}",
                        back[i],
                        vals[i]
                    );
                }
            }
        }
    }
}

trait DescribeChannels {
    fn describe_channels(&self) -> usize;
}

impl DescribeChannels for wgpu::TextureFormat {
    fn describe_channels(&self) -> usize {
        use wgpu::TextureFormat::*;
        match self {
            R32Float | R16Float => 1,
            Rg32Float => 2,
            _ => 4,
        }
    }
}
