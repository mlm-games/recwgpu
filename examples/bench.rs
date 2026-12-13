use std::time::Instant;

const W: u32 = 1280;
const H: u32 = 720;
fn quads() -> u32 {
    std::env::var("BENCH_QUADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000)
}
fn frames() -> u32 {
    std::env::var("BENCH_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20)
}

const SHADER: &str = r#"
struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) xywh: vec4<f32>, @location(1) color: vec4<f32> };
@vertex fn vs_main(@location(0) xywh: vec4<f32>, @location(1) color: vec4<f32>, @builtin(vertex_index) v: u32) -> VSOut {
    var positions = array<vec2<f32>, 6>(vec2(0.0,0.0), vec2(1.0,0.0), vec2(1.0,1.0), vec2(0.0,0.0), vec2(1.0,1.0), vec2(0.0,1.0));
    let p = positions[v];
    var o: VSOut;
    o.pos = vec4<f32>(xywh.xy + (p - 0.5) * xywh.zw, 0.0, 1.0);
    o.xywh = xywh; o.color = color;
    return o;
}
@fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    // rounded-rect SDF coverage in pixel-ish space (xywh.zw are NDC sizes;
    // scale by half resolution for a plausible derivative workload)
    let half = 0.5 * in.xywh.zw * vec2<f32>(640.0, 360.0);
    let p = (in.pos.xy / vec2<f32>(1280.0, 720.0) - vec2<f32>(0.5)) * vec2<f32>(1280.0, 720.0);
    let q = abs(p) - (half - vec2<f32>(4.0));
    let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - 4.0;
    let w = max(fwidth(d), 1e-4);
    let a = 1.0 - smoothstep(-w, w, d);
    let alpha = in.color.a * a;
    return vec4<f32>(in.color.rgb * alpha, alpha);
}
"#;

fn make_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::Buffer, wgpu::RenderPipeline) {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench-target"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    // deterministic pseudo-random quads
    let mut state = 0x12345678u32;
    let mut next = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.0
    };
    let mut verts = Vec::with_capacity((quads() * 8) as usize);
    for _ in 0..quads() {
        let cx = next() * 2.0 - 1.0;
        let cy = next() * 2.0 - 1.0;
        let sx = 0.01 + next() * 0.06;
        let sy = 0.01 + next() * 0.06;
        verts.extend_from_slice(&[cx, cy, sx, sy]);
        verts.extend_from_slice(&[next(), next(), next(), 0.85]);
    }
    let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench-quads"),
        size: (verts.len() * 4) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&vbuffer, 0, bytemuck::cast_slice(&verts));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bench-shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bench-pipe"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 32,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[
                    wgpu::VertexAttribute {
                        shader_location: 0,
                        offset: 0,
                        format: wgpu::VertexFormat::Float32x4,
                    },
                    wgpu::VertexAttribute {
                        shader_location: 1,
                        offset: 16,
                        format: wgpu::VertexFormat::Float32x4,
                    },
                ],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });
    (target, vbuffer, pipeline)
}

fn run_frames(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::Texture,
    vbuffer: &wgpu::Buffer,
    pipeline: &wgpu::RenderPipeline,
) -> f64 {
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    // warmup
    for _ in 0..1 {
        render_one(device, queue, &view, vbuffer, pipeline);
    }
    let start = Instant::now();
    for _ in 0..frames() {
        render_one(device, queue, &view, vbuffer, pipeline);
    }
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    start.elapsed().as_secs_f64() * 1000.0 / frames().max(1) as f64
}

fn render_one(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    vbuffer: &wgpu::Buffer,
    pipeline: &wgpu::RenderPipeline,
) {
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.05,
                        g: 0.05,
                        b: 0.08,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_vertex_buffer(0, vbuffer.slice(..));
        pass.draw(0..6, 0..quads());
    }
    queue.submit([encoder.finish()]);
}

fn recwgpu_device(threads: usize) -> (wgpu::Device, wgpu::Queue) {
    let instance = recwgpu::new_instance(recwgpu::Config { threads });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .unwrap();
    (device, queue)
}

fn main() {
    println!(
        "scene: {W}x{H}, {} SDF quads, {} frames (avg ms/frame = submit+poll)",
        quads(),
        frames()
    );
    for (label, threads) in [
        ("recwgpu 1 thread", 1usize),
        ("recwgpu auto threads", 0usize),
    ] {
        let (device, queue) = recwgpu_device(threads);
        let (target, vbuffer, pipeline) = make_scene(&device, &queue);
        let ms = run_frames(&device, &queue, &target, &vbuffer, &pipeline);
        println!("{label}: {ms:.2} ms/frame");
    }
    // Real wgpu (may be llvmpipe CPU or an actual GPU on this machine)
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    if let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
    {
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        let (target, vbuffer, pipeline) = make_scene(&device, &queue);
        let ms = run_frames(&device, &queue, &target, &vbuffer, &pipeline);
        println!(
            "wgpu real ({:?} {:?}): {ms:.2} ms/frame",
            info.backend, info.device_type
        );
    } else {
        println!("wgpu real: no adapter available");
    }
    // vello_cpu direct reference: same count of filled rounded-ish rects (solid fills)
    {
        use vello_cpu::color::palette::css::DARK_BLUE;
        use vello_cpu::kurbo::Rect;
        use vello_cpu::{Pixmap, RenderContext, Resources};
        let mut state = 0x12345678u32;
        let mut next = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f64 / 16777216.0
        };
        let rects: Vec<Rect> = (0..quads())
            .map(|_| {
                let x = next() * W as f64;
                let y = next() * H as f64;
                let s = 10.0 + next() * 60.0;
                Rect::new(x, y, x + s, y + s)
            })
            .collect();
        let render_once = |ctx: &mut RenderContext| {
            ctx.set_paint(DARK_BLUE);
            for r in &rects {
                ctx.fill_rect(r);
            }
            let mut resources = Resources::new();
            let mut target = Pixmap::new(W as u16, H as u16);
            ctx.flush();
            ctx.render(&mut target, &mut resources);
            target
        };
        let mut ctx = RenderContext::new(W as u16, H as u16);
        let _ = render_once(&mut ctx);
        let start = Instant::now();
        for _ in 0..5 {
            let _ = render_once(&mut ctx);
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / 5.0;
        println!("vello_cpu direct (solid rects, no SDF): {ms:.2} ms/frame");
    }
}
