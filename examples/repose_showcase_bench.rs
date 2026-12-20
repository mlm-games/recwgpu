use std::time::Instant;

use font_awl::FontProvider;
use repose_core::{Brush, Color, Px, Rect, Scene, SceneNode, TextPaintStyle};
use repose_render_wgpu::offscreen::OffscreenRenderer;

const FONT: &str = "Recwgpu Open Sans";
const W: u32 = 1280;
const H: u32 = 800;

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

fn showcase_scene() -> Scene {
    let skip_text = std::env::var("SHOWCASE_SKIP_TEXT").as_deref() == Ok("1");
    let skip_clip = std::env::var("SHOWCASE_SKIP_CLIP").as_deref() == Ok("1");
    let mut state = 0x2545_u32;
    let mut next = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.0
    };
    let mut nodes: Vec<SceneNode> = Vec::new();
    let text = |nodes: &mut Vec<SceneNode>,
                x: f32,
                y: f32,
                w: f32,
                h: f32,
                s: &str,
                color: Color,
                size: f32| {
        if skip_text {
            return;
        }
        nodes.push(SceneNode::Text {
            rect: Rect { x, y, w, h },
            text: s.into(),
            color,
            size: Px(size),
            style: TextPaintStyle {
                font_family: Some(FONT),
                ..Default::default()
            },
        });
    };
    // app bar
    nodes.push(SceneNode::Rect {
        rect: Rect {
            x: 0.0,
            y: 0.0,
            w: W as f32,
            h: 56.0,
        },
        brush: Brush::Solid(Color::from_rgba(24, 26, 34, 255)),
        radius: [Px(0.0); 4],
    });
    text(
        &mut nodes,
        96.0,
        14.0,
        400.0,
        28.0,
        "Repose Showcase",
        Color::from_rgba(240, 242, 248, 255),
        22.0,
    );
    text(
        &mut nodes,
        1050.0,
        18.0,
        200.0,
        20.0,
        "recwgpu CPU",
        Color::from_rgba(160, 200, 255, 255),
        15.0,
    );
    // navigation rail
    nodes.push(SceneNode::Rect {
        rect: Rect {
            x: 0.0,
            y: 56.0,
            w: 84.0,
            h: H as f32 - 56.0,
        },
        brush: Brush::Solid(Color::from_rgba(18, 20, 27, 255)),
        radius: [Px(0.0); 4],
    });
    let labels = [
        "Home", "Material", "Layout", "Text", "Lists", "Canvas", "Motion", "Docking", "Windows",
        "Settings",
    ];
    for (i, label) in labels.iter().enumerate() {
        let y = 72.0 + i as f32 * 64.0;
        let active = i == 0;
        nodes.push(SceneNode::Rect {
            rect: Rect {
                x: 12.0,
                y,
                w: 60.0,
                h: 52.0,
            },
            brush: Brush::Solid(if active {
                Color::from_rgba(84, 120, 220, 255)
            } else {
                Color::from_rgba(40, 44, 58, 255)
            }),
            radius: [Px(16.0); 4],
        });
        nodes.push(SceneNode::Ellipse {
            rect: Rect {
                x: 32.0,
                y: y + 6.0,
                w: 20.0,
                h: 20.0,
            },
            brush: Brush::Solid(Color::from_rgba(235, 238, 245, 255)),
        });
        text(
            &mut nodes,
            8.0,
            y + 30.0,
            68.0,
            16.0,
            label,
            Color::from_rgba(210, 214, 224, 255),
            12.0,
        );
    }
    // content cards grid with a clipped scroll region on the right
    let card_xs = [104.0, 380.0, 656.0];
    for row in 0..3 {
        for col in 0..3 {
            let x = card_xs[col];
            let y = 76.0 + row as f32 * 168.0;
            let hue = next();
            let fill = Color::from_rgba(
                (60.0 + hue * 160.0) as u8,
                (70.0 + next() * 140.0) as u8,
                (90.0 + next() * 140.0) as u8,
                255,
            );
            nodes.push(SceneNode::Rect {
                rect: Rect {
                    x,
                    y,
                    w: 256.0,
                    h: 148.0,
                },
                brush: Brush::Solid(Color::from_rgba(30, 33, 45, 255)),
                radius: [Px(16.0); 4],
            });
            nodes.push(SceneNode::Border {
                rect: Rect {
                    x,
                    y,
                    w: 256.0,
                    h: 148.0,
                },
                brush: Brush::Solid(fill),
                width: Px(2.0),
                radius: [Px(16.0); 4],
                dash: None,
            });
            nodes.push(SceneNode::Ellipse {
                rect: Rect {
                    x: x + 16.0,
                    y: y + 14.0,
                    w: 40.0,
                    h: 40.0,
                },
                brush: Brush::Solid(fill),
            });
            text(
                &mut nodes,
                x + 68.0,
                y + 16.0,
                170.0,
                24.0,
                &format!("Card {}-{}", row, col),
                Color::from_rgba(238, 240, 246, 255),
                18.0,
            );
            text(
                &mut nodes,
                x + 68.0,
                y + 42.0,
                170.0,
                18.0,
                "Material 3 surface",
                Color::from_rgba(170, 176, 192, 255),
                13.0,
            );
            for (line, body) in [
                (y + 70.0, "Rounded rects, borders, ellipses"),
                (y + 86.0, "and text through the CPU backend."),
            ] {
                text(
                    &mut nodes,
                    x + 16.0,
                    line,
                    224.0,
                    16.0,
                    body,
                    Color::from_rgba(190, 196, 210, 255),
                    13.0,
                );
            }
            nodes.push(SceneNode::Rect {
                rect: Rect {
                    x: x + 16.0,
                    y: y + 116.0,
                    w: 96.0,
                    h: 24.0,
                },
                brush: Brush::Solid(fill),
                radius: [Px(12.0); 4],
            });
            text(
                &mut nodes,
                x + 26.0,
                y + 120.0,
                80.0,
                16.0,
                "Open",
                Color::from_rgba(255, 255, 255, 255),
                13.0,
            );
        }
    }
    // clipped region with offset content (scroll viewport)
    if !skip_clip {
        nodes.push(SceneNode::PushClip {
            rect: Rect {
                x: 936.0,
                y: 76.0,
                w: 320.0,
                h: 504.0,
            },
            radius: [Px(16.0); 4],
            op: repose_core::ClipOp::Intersect,
        });
    }
    for i in 0..12 {
        let y = 40.0 + i as f32 * 52.0;
        nodes.push(SceneNode::Rect {
            rect: Rect {
                x: 936.0,
                y,
                w: 320.0,
                h: 40.0,
            },
            brush: Brush::Solid(Color::from_rgba((50 + i * 14) as u8, 64, 110, 255)),
            radius: [Px(10.0); 4],
        });
        text(
            &mut nodes,
            952.0,
            y + 10.0,
            260.0,
            20.0,
            &format!("List item {i}"),
            Color::from_rgba(240, 242, 248, 255),
            15.0,
        );
    }
    if !skip_clip {
        nodes.push(SceneNode::PopClip);
    }
    // footer
    nodes.push(SceneNode::Rect {
        rect: Rect {
            x: 84.0,
            y: H as f32 - 44.0,
            w: W as f32 - 84.0,
            h: 44.0,
        },
        brush: Brush::Solid(Color::from_rgba(24, 26, 34, 255)),
        radius: [Px(0.0); 4],
    });
    text(
        &mut nodes,
        104.0,
        H as f32 - 34.0,
        600.0,
        20.0,
        "Sustained offscreen render through recwgpu (CPU backend)",
        Color::from_rgba(170, 176, 192, 255),
        14.0,
    );
    Scene {
        clear_color: Color::from_rgba(12, 14, 20, 255),
        nodes,
    }
}

fn main() {
    register_font();
    let threads: usize = std::env::var("SHOWCASE_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let frames: usize = std::env::var("SHOWCASE_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let real = std::env::var("SHOWCASE_REAL").is_ok();
    let instance = if real {
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
    } else {
        recwgpu::new_instance(recwgpu::Config { threads })
    };
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("adapter");
    if !real {
        assert_eq!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("showcase-bench"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("recwgpu device");
    let surf_w: u32 = std::env::var("SHOWCASE_W")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(W);
    let surf_h: u32 = std::env::var("SHOWCASE_H")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(H);
    let mut off =
        OffscreenRenderer::from_device_with_adapter(device, queue, &adapter, surf_w, surf_h, 1)
            .expect("offscreen");
    let mut scene = showcase_scene();
    if let Some(n) = std::env::var("SHOWCASE_NODES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        scene.nodes.truncate(n);
    }
    eprintln!("scene built: {} nodes", scene.nodes.len());
    for warm in 0..3 {
        eprintln!("warmup frame {warm} start");
        let t = Instant::now();
        let _ = off.render_rgba(&scene, None).expect("warmup render");
        eprintln!(
            "warmup frame {warm} done in {:.1} ms",
            t.elapsed().as_secs_f64() * 1000.0
        );
    }
    let mut times: Vec<f64> = Vec::with_capacity(frames);
    let mut last = Vec::new();
    for _ in 0..frames {
        let start = Instant::now();
        last = off.render_rgba(&scene, None).expect("render");
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg = times.iter().sum::<f64>() / times.len() as f64;
    let p95 = times[(times.len() as f64 * 0.95) as usize].min(*times.last().unwrap());
    let distinct: std::collections::HashSet<[u8; 4]> = last
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    println!("scene: {W}x{H} showcase-like Repose scene, {frames} frames (threads={threads})");
    println!(
        "repose showcase (recwgpu offscreen): avg {avg:.2} ms/frame, p95 {p95:.2} ms, min {:.2} ms, max {:.2} ms ({:.1} fps avg)",
        times[0],
        times[times.len() - 1],
        1000.0 / avg
    );
    println!(
        "last frame: {} distinct colors, {} bytes",
        distinct.len(),
        last.len()
    );
    if let Ok(path) = std::env::var("SHOWCASE_DUMP") {
        std::fs::write(&path, &last).expect("dump frame");
        println!("dumped frame to {path}");
    }
    assert!(
        distinct.len() > 100,
        "scene appears blank: only {} distinct colors",
        distinct.len()
    );
}
