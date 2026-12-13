//! Renders real Repose scenes through the recwgpu CPU backend (wgpu 31
//! custom backend) via OffscreenRenderer::from_device_with_adapter.

use font_awl::FontProvider;
use repose_core::{Brush, Color, Px, Rect, Scene, SceneNode, TextPaintStyle};
use repose_render_wgpu::offscreen::OffscreenRenderer;

const FONT: &str = "Recwgpu Open Sans";

fn register_font() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        let mut provider = font_awl::Provider::new();
        provider.load_bundled_fonts();
        let bytes = provider
            .drain_font_data()
            .into_iter()
            .find(|blob| {
                repose_text::font_family_name(blob.as_ref()).as_deref() == Some("Open Sans")
            })
            .expect("bundled Open Sans");
        assert!(repose_text::register_font_as(bytes.as_ref(), FONT));
    });
}

fn recwgpu_offscreen(w: u32, h: u32) -> OffscreenRenderer {
    let instance = recwgpu::new_instance_default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("recwgpu adapter");
    assert_eq!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("recwgpu-repose"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("recwgpu device");
    OffscreenRenderer::from_device_with_adapter(device, queue, &adapter, w, h, 1)
        .expect("offscreen from recwgpu device")
}

fn rect_scene() -> Scene {
    Scene {
        clear_color: Color::from_rgba(10, 20, 30, 255),
        nodes: vec![
            SceneNode::Rect {
                rect: Rect {
                    x: 4.0,
                    y: 4.0,
                    w: 56.0,
                    h: 40.0,
                },
                brush: Brush::Solid(Color::from_rgba(255, 0, 0, 255)),
                radius: [Px(6.0); 4],
            },
            SceneNode::Rect {
                rect: Rect {
                    x: 20.0,
                    y: 12.0,
                    w: 24.0,
                    h: 24.0,
                },
                brush: Brush::Solid(Color::from_rgba(0, 0, 255, 128)),
                radius: [Px(0.0); 4],
            },
        ],
    }
}

#[test]
fn repose_rects_through_recwgpu() {
    let mut off = recwgpu_offscreen(64, 48);
    let px = off.render_rgba(&rect_scene(), None).expect("render");
    let at = |x: u32, y: u32| {
        let i = ((y * 64 + x) * 4) as usize;
        [px[i], px[i + 1], px[i + 2], px[i + 3]]
    };
    assert_eq!(at(2, 2), [10, 20, 30, 255], "clear colour");
    assert_eq!(at(8, 8), [255, 0, 0, 255], "inside red rounded rect");
    let mid = at(32, 24);
    // translucent blue (a=128) premultiplied over red in linear space, then
    // sRGB-encoded: linear r = 1*(1-128/255) ~= 0.498 -> sRGB ~187.
    assert!(mid[0] > 170 && mid[0] < 205, "blended red channel {mid:?}");
    assert!(mid[2] > 170 && mid[2] < 205, "blended blue channel {mid:?}");
    assert_eq!(mid[3], 255);
}

#[test]
fn repose_text_through_recwgpu() {
    register_font();
    let mut off = recwgpu_offscreen(320, 64);
    let scene = Scene {
        clear_color: Color::from_rgba(255, 255, 255, 255),
        nodes: vec![SceneNode::Text {
            rect: Rect {
                x: 8.0,
                y: 8.0,
                w: 300.0,
                h: 40.0,
            },
            text: "Recwgpu renders Repose text 123".into(),
            color: Color::from_rgba(0, 0, 0, 255),
            size: Px(20.0),
            style: TextPaintStyle {
                font_family: Some(FONT),
                ..Default::default()
            },
        }],
    };
    let pixels = off.render_rgba(&scene, None).expect("render");
    let dark = pixels
        .chunks_exact(4)
        .filter(|p| p[0] < 128 && p[1] < 128 && p[2] < 128)
        .count();
    assert!(dark > 200, "expected glyph ink pixels, got {dark}");
    // no ink in top-left margin before text starts
    let i = ((2 * 320 + 2) * 4) as usize;
    assert_eq!(&pixels[i..i + 4], &[255, 255, 255, 255]);

    // Compare against the real wgpu backend when one is available.
    if let Ok(mut real) = OffscreenRenderer::new_blocking(320, 64, 1) {
        let real_px = real.render_rgba(&scene, None).expect("real render");
        let mut big_diff = 0usize;
        let mut max_diff = 0i32;
        for (a, b) in pixels.iter().zip(real_px.iter()) {
            let d = (*a as i32 - *b as i32).abs();
            max_diff = max_diff.max(d);
            if d > 16 {
                big_diff += 1;
            }
        }
        // diagnostics: ink bounding boxes
        let ink_stats = |px: &[u8]| -> (usize, (usize, usize, usize, usize), (f64, f64)) {
            let (mut minx, mut miny, mut maxx, mut maxy) = (usize::MAX, usize::MAX, 0usize, 0usize);
            let (mut sx, mut sy, mut n) = (0u64, 0u64, 0u64);
            'outer: for y in 0..64usize {
                for x in 0..320usize {
                    let i = (y * 320 + x) * 4;
                    if px[i] < 128 {
                        minx = minx.min(x);
                        miny = miny.min(y);
                        maxx = maxx.max(x);
                        maxy = maxy.max(y);
                        sx += x as u64;
                        sy += y as u64;
                        n += 1;
                    }
                }
            }
            let count = n as usize;
            let centroid = if n > 0 {
                (sx as f64 / n as f64, sy as f64 / n as f64)
            } else {
                (0.0, 0.0)
            };
            (count, (minx, miny, maxx, maxy), centroid)
        };
        eprintln!("recwgpu ink: {:?}", ink_stats(&pixels));
        eprintln!("wgpu    ink: {:?}", ink_stats(&real_px));
        // first differing pixel
        'outer: for y in 0..64usize {
            for x in 0..320usize {
                let i = (y * 320 + x) * 4;
                if (0..4).any(|c| (pixels[i + c] as i32 - real_px[i + c] as i32).abs() > 16) {
                    eprintln!(
                        "first diff at ({x},{y}): rec={:?} real={:?}",
                        &pixels[i..i + 4],
                        &real_px[i..i + 4]
                    );
                    break 'outer;
                }
            }
        }
        let art = |px: &[u8], label: &str| {
            eprintln!("--- {label} (ink if <200, cols 0..320 step3, rows 16..44 step2) ---");
            for y in (16..44).step_by(2) {
                let mut line = String::new();
                for x in (0..320).step_by(3) {
                    let i = (y * 320 + x) * 4;
                    line.push(if px[i] < 200 { '#' } else { '.' });
                }
                eprintln!("{line}");
            }
        };
        art(&pixels, "recwgpu");
        art(&real_px, "wgpu");
        let total = pixels.len() as f64;
        let frac = big_diff as f64 / total;
        eprintln!("recwgpu vs wgpu text: max_diff={max_diff} frac>16={frac:.5}");
        assert!(
            frac < 0.02,
            "too many differing channels: frac={frac} max={max_diff}"
        );
    } else {
        eprintln!("SKIP real-wgpu comparison: no adapter");
    }
}
