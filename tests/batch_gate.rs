fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap()
}

fn device() -> (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let instance = recwgpu::new_instance_default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("batch-gate-test"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("device");
    (instance, adapter, device, queue)
}

fn read_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let row = width * 4;
    let padded = row.div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map").expect("map ok");
    let data = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((row * height) as usize);
    for y in 0..height as usize {
        let start = y * padded as usize;
        out.extend_from_slice(&data[start..start + row as usize]);
    }
    drop(data);
    out
}

const VS: &str = r#"
    struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
    @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
        var o: VSOut;
        o.pos = vec4<f32>(pos, 0.0, 1.0);
        o.uv = pos * 0.5 + 0.5;
        return o;
    }
"#;

fn render_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fs_src: &str,
    bind_group: &wgpu::BindGroup,
    force_batch: bool,
) -> Vec<u8> {
    if force_batch {
        unsafe { std::env::set_var("RECWGPU_BATCH_FORCE", "1") };
    } else {
        unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
    }
    let (w, h) = (64u32, 48u32);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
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
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("batch-gate-shader"),
        source: wgpu::ShaderSource::Wgsl(format!("{VS}\n{fs_src}").into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("batch-gate-pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    shader_location: 0,
                    offset: 0,
                    format: wgpu::VertexFormat::Float32x2,
                }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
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
    unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
    let verts: [f32; 12] = [
        -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
    ];
    let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("verts"),
        size: 48,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&vbuffer, 0, bytemuck::cast_slice(&verts));
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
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
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_vertex_buffer(0, vbuffer.slice(..));
        pass.draw(0..6, 0..1);
    }
    queue.submit([encoder.finish()]);
    read_texture(device, queue, &target, w, h)
}

fn assert_close(a: &[u8], b: &[u8], what: &str) {
    assert_eq!(a.len(), b.len());
    let mut maxd = 0i32;
    let mut at = 0usize;
    for i in 0..a.len() {
        let d = (a[i] as i32 - b[i] as i32).abs();
        if d > maxd {
            maxd = d;
            at = i;
        }
    }
    assert!(
        maxd <= 1,
        "{what}: max byte diff {maxd} at byte {at} (pixel {}, channel {}) batch={} scalar={}",
        at / 4,
        at % 4,
        a[at],
        b[at]
    );
}

#[test]
fn batch_stops_loop_matches_scalar() {
    let _env_guard = env_lock();
    let (_i, _a, device, queue) = device();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stops"),
        size: wgpu::Extent3d {
            width: 17,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let mut data = vec![0f32; 17 * 4];
    data[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    data[4..8].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
    data[8..12].copy_from_slice(&[0.0, 0.0, 1.0, 1.0]);
    data[32] = 0.0;
    data[36] = 0.5;
    data[40] = 1.0;
    data[64] = 3.0;
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(17 * 16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 17,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let fs = r#"
        @group(0) @binding(0) var stops_tex: texture_2d<f32>;
        fn stop_color(i: u32) -> vec4<f32> { return textureLoad(stops_tex, vec2<i32>(i32(i), 0), 0); }
        fn stop_off(i: u32) -> f32 { return textureLoad(stops_tex, vec2<i32>(8i + i32(i), 0), 0).r; }
        fn stop_count() -> u32 { return u32(textureLoad(stops_tex, vec2<i32>(16, 0), 0).r + 0.5); }
        fn eval_stops(t: f32) -> vec4<f32> {
            let count = stop_count();
            if (count == 0u) { return vec4<f32>(0.0); }
            if (count == 1u || t <= stop_off(0u)) { return stop_color(0u); }
            let last = count - 1u;
            if (t >= stop_off(last)) { return stop_color(last); }
            for (var i = 0u; i < last; i++) {
                if (t < stop_off(i + 1u)) {
                    let lo = stop_off(i);
                    let span = max(stop_off(i + 1u) - lo, 1e-6);
                    let f = clamp((t - lo) / span, 0.0, 1.0);
                    return mix(stop_color(i), stop_color(i + 1u), f);
                }
            }
            return stop_color(last);
        }
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> { return eval_stops(in.uv.x); }
    "#;
    // pipeline layout comes from the shader via a probe pipeline for bind group layout
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe"),
        source: wgpu::ShaderSource::Wgsl(format!("{VS}\n{fs}").into()),
    });
    let probe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    shader_location: 0,
                    offset: 0,
                    format: wgpu::VertexFormat::Float32x2,
                }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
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
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });
    let scalar = render_with(&device, &queue, fs, &bind_group, false);
    let batched = render_with(&device, &queue, fs, &bind_group, true);
    assert_close(&batched, &scalar, "stops loop");
}

#[test]
fn batch_display_matches_scalar() {
    let _env_guard = env_lock();
    let (_i, _a, device, queue) = device();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("checker"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let mut pixels = Vec::new();
    for y in 0..16u32 {
        for x in 0..16u32 {
            let on = (x + y) % 2 == 0;
            pixels.extend_from_slice(if on {
                &[220, 40, 30, 255]
            } else {
                &[30, 60, 220, 255]
            });
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16 * 4),
            rows_per_image: Some(16),
        },
        wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: None,
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: 4.0,
        compare: None,
        ..Default::default()
    });
    let fs = r#"
        @group(0) @binding(0) var tex: texture_2d<f32>;
        @group(0) @binding(1) var samp: sampler;
        fn enc(c: f32) -> f32 {
            if (c <= 0.0031308) { return c * 12.92; }
            return 1.055 * pow(c, 0.4166667) - 0.055;
        }
        fn dither(p: vec2<f32>) -> vec3<f32> {
            let h = dot(vec2<f32>(171.0, 231.0), p);
            let d = fract(vec3<f32>(h, h, h) / vec3<f32>(103.0, 71.0, 97.0));
            return (d - 0.5) / 255.0;
        }
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let linear = textureSample(tex, samp, in.uv);
            let e = vec3<f32>(enc(linear.r), enc(linear.g), enc(linear.g));
            return vec4<f32>(e + dither(in.pos.xy), linear.a);
        }
    "#;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe2"),
        source: wgpu::ShaderSource::Wgsl(format!("{VS}\n{fs}").into()),
    });
    let probe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    shader_location: 0,
                    offset: 0,
                    format: wgpu::VertexFormat::Float32x2,
                }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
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
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let scalar = render_with(&device, &queue, fs, &bind_group, false);
    let batched = render_with(&device, &queue, fs, &bind_group, true);
    assert_close(&batched, &scalar, "display enc");
}

#[test]
fn batch_brush_matches_scalar() {
    let _env_guard = env_lock();
    let (_i, _a, device, queue) = device();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stops"),
        size: wgpu::Extent3d {
            width: 17,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let mut data = vec![0f32; 17 * 4];
    data[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    data[4..8].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
    data[8..12].copy_from_slice(&[0.0, 0.0, 1.0, 1.0]);
    data[36] = 0.5;
    data[40] = 1.0;
    data[64] = 3.0;
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(17 * 16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 17,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let fs = r#"
        @group(0) @binding(0) var stops_tex: texture_2d<f32>;
        fn stop_color(i: u32) -> vec4<f32> { return textureLoad(stops_tex, vec2<i32>(i32(i), 0), 0); }
        fn stop_off(i: u32) -> f32 { return textureLoad(stops_tex, vec2<i32>(8i + i32(i), 0), 0).r; }
        fn stop_count() -> u32 { return u32(textureLoad(stops_tex, vec2<i32>(16, 0), 0).r + 0.5); }
        fn eval_stops(t: f32) -> vec4<f32> {
            let count = stop_count();
            if (count == 0u) { return vec4<f32>(0.0); }
            if (count == 1u || t <= stop_off(0u)) { return stop_color(0u); }
            let last = count - 1u;
            if (t >= stop_off(last)) { return stop_color(last); }
            for (var i = 0u; i < last; i++) {
                if (t < stop_off(i + 1u)) {
                    let lo = stop_off(i);
                    let span = max(stop_off(i + 1u) - lo, 1e-6);
                    let f = clamp((t - lo) / span, 0.0, 1.0);
                    return mix(stop_color(i), stop_color(i + 1u), f);
                }
            }
            return stop_color(last);
        }
        fn brush(kind: u32, t: f32, c0: vec4<f32>) -> vec4<f32> {
            if (kind == 0u) { return c0; }
            if (kind == 2u) { return eval_stops(t); }
            return vec4<f32>(0.0, 1.0, 0.0, 1.0);
        }
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let kind = select(0u, 2u, in.uv.x > 0.5);
            return brush(kind, in.uv.x, vec4<f32>(0.25, 0.5, 0.75, 1.0));
        }
    "#;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe3"),
        source: wgpu::ShaderSource::Wgsl(format!("{VS}\n{fs}").into()),
    });
    let probe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    shader_location: 0,
                    offset: 0,
                    format: wgpu::VertexFormat::Float32x2,
                }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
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
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });
    let scalar = render_with(&device, &queue, fs, &bind_group, false);
    let batched = render_with(&device, &queue, fs, &bind_group, true);
    assert_close(&batched, &scalar, "brush stops");
}

#[test]
fn batch_ellipse_pipeline_matches_scalar() {
    let _env_guard = env_lock();
    let (_i, _a, device, queue) = device();
    let fs = r#"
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
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("globals"),
        size: 32,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ubuf, 0, bytemuck::cast_slice(&[640.0f32, 400.0, 0.0, 0.0]));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ellipse-probe"),
        source: wgpu::ShaderSource::Wgsl(fs.into()),
    });
    let probe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    shader_location: 0,
                    offset: 0,
                    format: wgpu::VertexFormat::Float32x2,
                }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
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
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &ubuf,
                offset: 0,
                size: std::num::NonZero::new(32),
            }),
        }],
    });
    let render = |force: bool| -> Vec<u8> {
        if force {
            unsafe { std::env::set_var("RECWGPU_BATCH_FORCE", "1") };
        } else {
            unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
        }
        let (w, h) = (64u32, 48u32);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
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
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ellipse-pipe"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        shader_location: 0,
                        offset: 0,
                        format: wgpu::VertexFormat::Float32x2,
                    }],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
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
        unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
        let verts: [f32; 12] = [
            -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        ];
        let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("verts"),
            size: 48,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&vbuffer, 0, bytemuck::cast_slice(&verts));
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_vertex_buffer(0, vbuffer.slice(..));
            pass.draw(0..6, 0..1);
        }
        queue.submit([encoder.finish()]);
        read_texture(&device, &queue, &target, w, h)
    };
    let scalar = render(false);
    let batched = render(true);
    let mut maxd = 0i32;
    for i in 0..scalar.len() {
        maxd = maxd.max((scalar[i] as i32 - batched[i] as i32).abs());
    }
    assert!(maxd <= 8, "ellipse pipeline: max byte diff {maxd}");
}

#[test]
fn batch_rect_scene_matches_scalar() {
    let _env_guard = env_lock();
    use repose_core::{Brush, Color, Px, Rect, Scene, SceneNode};
    use repose_render_wgpu::offscreen::OffscreenRenderer;
    let render = |force: bool| -> Vec<u8> {
        if force {
            unsafe { std::env::set_var("RECWGPU_BATCH_FORCE", "1") };
        } else {
            unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
        }
        let instance = recwgpu::new_instance_default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .expect("adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("batch-rect"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .expect("device");
        let mut off =
            OffscreenRenderer::from_device_with_adapter(device, queue, &adapter, 64, 48, 1)
                .expect("offscreen");
        let scene = Scene {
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
                SceneNode::Rect {
                    rect: Rect {
                        x: 12.0,
                        y: 72.0 - 68.0,
                        w: 60.0,
                        h: 52.0,
                    },
                    brush: Brush::Solid(Color::from_rgba(84, 120, 220, 255)),
                    radius: [Px(16.0); 4],
                },
            ],
        };
        let px = off.render_rgba(&scene, None).expect("render");
        unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
        px
    };
    let scalar = render(false);
    let batched = render(true);
    let mut maxd = 0i32;
    let mut at = 0usize;
    for i in 0..scalar.len() {
        let d = (scalar[i] as i32 - batched[i] as i32).abs();
        if d > maxd {
            maxd = d;
            at = i;
        }
    }
    assert!(
        maxd <= 8,
        "rect scene: max byte diff {maxd} at byte {at} (pixel {}, channel {}) batch={} scalar={}",
        at / 4,
        at % 4,
        batched[at],
        scalar[at]
    );
}

#[test]
fn batch_fullrect_pipeline_matches_scalar() {
    let _env_guard = env_lock();
    let (_i, _a, device, queue) = device();
    let fs = r#"
        struct VSOut {
            @builtin(position) pos: vec4<f32>,
            @location(0) color0: vec4<f32>,
            @location(1) color1: vec4<f32>,
            @location(2) xywh: vec4<f32>,
            @location(3) radii: vec4<f32>,
            @location(4) fwd_mat: vec4<f32>,
            @location(5) grad: vec4<f32>,
            @location(6) pos_ndc: vec2<f32>,
            @location(7) @interpolate(flat) bits: u32,
        };
        struct Globals { ndc_to_px: vec2<f32>, _pad: vec2<f32> };
        @group(0) @binding(0) var<uniform> G: Globals;
        @group(1) @binding(0) var SHAPE_STOPS: texture_2d<f32>;
        @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
            var o: VSOut;
            o.pos = vec4<f32>(pos, 0.0, 1.0);
            o.color0 = vec4<f32>(1.0, 0.0, 0.0, 1.0);
            o.color1 = vec4<f32>(0.0);
            o.xywh = vec4<f32>(0.0, 0.0, 1.75, 1.6666667);
            o.radii = vec4<f32>(6.0);
            o.fwd_mat = vec4<f32>(1.0, 0.0, 0.0, 1.0);
            o.grad = vec4<f32>(0.0);
            o.pos_ndc = pos;
            o.bits = 0u;
            return o;
        }
        fn stop_color_at(table: u32, i: u32) -> vec4<f32> {
            return textureLoad(SHAPE_STOPS, vec2<i32>(i32(i), i32(table)), 0);
        }
        fn stop_offset_at(table: u32, i: u32) -> f32 {
            return textureLoad(SHAPE_STOPS, vec2<i32>(8i + i32(i), i32(table)), 0).r;
        }
        fn stop_count(table: u32) -> u32 {
            return u32(textureLoad(SHAPE_STOPS, vec2<i32>(16, i32(table)), 0).r + 0.5);
        }
        fn brush_type_of(bits: u32) -> u32 { return bits & 3u; }
        fn grad_kind_of(bits: u32) -> u32 { return (bits >> 2u) & 3u; }
        fn tile_mode_of(bits: u32) -> u32 { return (bits >> 4u) & 3u; }
        fn apply_tile(t: f32, tile_mode: u32) -> f32 {
            if tile_mode == 1u { return t - floor(t); }
            if tile_mode == 2u {
                let m = t - floor(t * 0.5) * 2.0;
                return select(m, 2.0 - m, m > 1.0);
            }
            return clamp(t, 0.0, 1.0);
        }
        fn stop_table_of(bits: u32) -> u32 { return (bits >> 8u) & 0xFFFu; }
        fn eval_shape_stops(t: f32, table: u32) -> vec4<f32> {
            let count = stop_count(table);
            if count == 0u { return vec4<f32>(0.0); }
            if count == 1u || t <= stop_offset_at(table, 0u) { return stop_color_at(table, 0u); }
            let last = count - 1u;
            if t >= stop_offset_at(table, last) { return stop_color_at(table, last); }
            for (var i = 0u; i < last; i = i + 1u) {
                if t < stop_offset_at(table, i + 1u) {
                    let lo = stop_offset_at(table, i);
                    let span = max(stop_offset_at(table, i + 1u) - lo, 1e-6);
                    let f = clamp((t - lo) / span, 0.0, 1.0);
                    return mix(stop_color_at(table, i), stop_color_at(table, i + 1u), f);
                }
            }
            return stop_color_at(table, last);
        }
        fn eval_brush_px(color0: vec4<f32>, color1: vec4<f32>, grad: vec4<f32>, bits: u32, local_px: vec2<f32>) -> vec4<f32> {
            if brush_type_of(bits) == 0u { return color0; }
            let tile_mode = tile_mode_of(bits);
            let grad_p0 = grad.xy;
            let grad_p1 = grad.zw;
            let kind = grad_kind_of(bits);
            var t: f32;
            if kind == 1u {
                let d = distance(local_px, grad_p0);
                let radius = max(grad_p1.x, 1e-3);
                t = d / radius;
            } else if kind == 2u {
                let rel = local_px - grad_p0;
                var frac = atan2(rel.y, rel.x) / 6.2831853;
                if frac < 0.0 { frac += 1.0; }
                t = frac;
            } else {
                let dir = grad_p1 - grad_p0;
                let len2 = max(dot(dir, dir), 1e-6);
                t = dot(local_px - grad_p0, dir) / len2;
            }
            t = apply_tile(t, tile_mode);
            if brush_type_of(bits) == 2u { return eval_shape_stops(t, stop_table_of(bits)); }
            return mix(color0, color1, t);
        }
        fn corner_radius(p: vec2<f32>, r: vec4<f32>) -> f32 {
            return select(select(r[3], r[2], p.x >= 0.0), select(r[0], r[1], p.x >= 0.0), p.y >= 0.0);
        }
        fn sdf_round_box_px(p_px: vec2<f32>, half_px: vec2<f32>, r: vec4<f32>) -> f32 {
            let ri = corner_radius(p_px, r);
            let ri_clamped = max(ri, 0.0);
            let q = abs(p_px) - (half_px - vec2<f32>(ri_clamped, ri_clamped));
            let outside = max(q, vec2<f32>(0.0));
            let inside = min(max(q.x, q.y), 0.0);
            return length(outside) + inside - ri_clamped;
        }
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let center_ndc = in.xywh.xy;
            let p_px = (in.pos_ndc - center_ndc) * G.ndc_to_px;
            let half_px = 0.5 * in.xywh.zw * G.ndc_to_px;
            let det = max(in.fwd_mat.x * in.fwd_mat.w - in.fwd_mat.y * in.fwd_mat.z, 1e-6);
            let unrotated_px = vec2<f32>(
                (in.fwd_mat.w * p_px.x - in.fwd_mat.y * p_px.y) / det,
                (-in.fwd_mat.z * p_px.x + in.fwd_mat.x * p_px.y) / det,
            );
            let d = sdf_round_box_px(unrotated_px, half_px, in.radii);
            let w = max(fwidth(d), 1e-4);
            let alpha_cov = 1.0 - smoothstep(-w, w, d);
            let scale_px = vec2<f32>(length(vec2<f32>(in.fwd_mat.x, in.fwd_mat.z)), length(vec2<f32>(in.fwd_mat.y, in.fwd_mat.w)));
            let local_px = vec2<f32>(unrotated_px.x * scale_px.x, -unrotated_px.y * scale_px.y) + half_px;
            let base = eval_brush_px(in.color0, in.color1, in.grad, in.bits, local_px);
            let a = base.a * alpha_cov;
            return vec4<f32>(base.rgb * a, a);
        }
    "#;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stops"),
        size: wgpu::Extent3d {
            width: 17,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&vec![0f32; 17 * 4]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(17 * 16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 17,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("globals"),
        size: 32,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ubuf, 0, bytemuck::cast_slice(&[32.0f32, 24.0, 0.0, 0.0]));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fullrect-probe"),
        source: wgpu::ShaderSource::Wgsl(fs.into()),
    });
    let probe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    shader_location: 0,
                    offset: 0,
                    format: wgpu::VertexFormat::Float32x2,
                }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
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
    let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &ubuf,
                offset: 0,
                size: std::num::NonZero::new(32),
            }),
        }],
    });
    let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(1),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&tex_view),
        }],
    });
    let render = |force: bool| -> Vec<u8> {
        if force {
            unsafe { std::env::set_var("RECWGPU_BATCH_FORCE", "1") };
        } else {
            unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
        }
        let (w, h) = (64u32, 48u32);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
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
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fullrect-pipe"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        shader_location: 0,
                        offset: 0,
                        format: wgpu::VertexFormat::Float32x2,
                    }],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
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
        unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
        let verts: [f32; 12] = [
            -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        ];
        let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("verts"),
            size: 48,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&vbuffer, 0, bytemuck::cast_slice(&verts));
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg0, &[]);
            pass.set_bind_group(1, &bg1, &[]);
            pass.set_vertex_buffer(0, vbuffer.slice(..));
            pass.draw(0..6, 0..1);
        }
        queue.submit([encoder.finish()]);
        read_texture(&device, &queue, &target, w, h)
    };
    let scalar = render(false);
    let batched = render(true);
    let mut maxd = 0i32;
    let mut at = 0usize;
    for i in 0..scalar.len() {
        let d = (scalar[i] as i32 - batched[i] as i32).abs();
        if d > maxd {
            maxd = d;
            at = i;
        }
    }
    assert!(
        maxd <= 8,
        "fullrect pipeline: max byte diff {maxd} at byte {at} (pixel {}, channel {}) batch={} scalar={}",
        at / 4,
        at % 4,
        batched[at],
        scalar[at]
    );
}

#[test]
fn shape_kernel_matches_jit_rect_ellipse() {
    let _env_guard = env_lock();
    use repose_core::{Brush, Color, Px, Rect, Scene, SceneNode, TileMode, Vec2};
    use repose_render_wgpu::offscreen::OffscreenRenderer;
    let render = |kernel: bool, mode: u8| -> Vec<u8> {
        if kernel {
            unsafe { std::env::remove_var("RECWGPU_DISABLE_SHAPE_KERNEL") };
        } else {
            unsafe { std::env::set_var("RECWGPU_DISABLE_SHAPE_KERNEL", "1") };
        }
        let instance = recwgpu::new_instance_default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .expect("adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("shape-kernel"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .expect("device");
        let mut off =
            OffscreenRenderer::from_device_with_adapter(device, queue, &adapter, 96, 72, 1)
                .expect("offscreen");
        let nodes = match mode {
            1 => vec![SceneNode::Border {
                rect: Rect {
                    x: 2.0,
                    y: 36.0,
                    w: 44.0,
                    h: 30.0,
                },
                brush: Brush::Solid(Color::from_rgba(230, 120, 40, 255)),
                width: Px(2.0),
                radius: [Px(8.0); 4],
                dash: Some([Px(6.0), Px(4.0)]),
            }],
            2 => vec![SceneNode::Rect {
                rect: Rect {
                    x: 2.0,
                    y: 36.0,
                    w: 44.0,
                    h: 30.0,
                },
                brush: Brush::linear_gradient_stops(
                    Vec2 { x: 0.0, y: 0.0 },
                    Vec2 { x: 44.0, y: 0.0 },
                    &[
                        (0.0, Color::from_rgba(220, 60, 60, 255)),
                        (0.5, Color::from_rgba(60, 220, 80, 255)),
                        (1.0, Color::from_rgba(60, 80, 230, 255)),
                    ],
                    TileMode::Clamp,
                ),
                radius: [Px(4.0); 4],
            }],
            _ => vec![
                SceneNode::Rect {
                    rect: Rect {
                        x: 2.0,
                        y: 2.0,
                        w: 44.0,
                        h: 30.0,
                    },
                    brush: Brush::Solid(Color::from_rgba(30, 33, 45, 255)),
                    radius: [Px(8.0); 4],
                },
                SceneNode::Rect {
                    rect: Rect {
                        x: 50.0,
                        y: 2.0,
                        w: 44.0,
                        h: 30.0,
                    },
                    brush: Brush::Linear {
                        start: Vec2 { x: 0.0, y: 0.0 },
                        end: Vec2 { x: 44.0, y: 30.0 },
                        start_color: Color::from_rgba(200, 40, 40, 255),
                        end_color: Color::from_rgba(40, 40, 220, 255),
                    },
                    radius: [Px(0.0); 4],
                },
                SceneNode::Ellipse {
                    rect: Rect {
                        x: 50.0,
                        y: 36.0,
                        w: 44.0,
                        h: 30.0,
                    },
                    brush: Brush::Linear {
                        start: Vec2 { x: 0.0, y: 0.0 },
                        end: Vec2 { x: 44.0, y: 0.0 },
                        start_color: Color::from_rgba(240, 200, 60, 255),
                        end_color: Color::from_rgba(60, 60, 200, 255),
                    },
                },
                SceneNode::EllipseBorder {
                    rect: Rect {
                        x: 50.0,
                        y: 36.0,
                        w: 44.0,
                        h: 30.0,
                    },
                    brush: Brush::Solid(Color::from_rgba(20, 20, 20, 255)),
                    width: Px(3.0),
                },
            ],
        };
        let scene = Scene {
            clear_color: Color::from_rgba(12, 14, 20, 255),
            nodes,
        };
        let px = off.render_rgba(&scene, None).expect("render");
        unsafe { std::env::remove_var("RECWGPU_DISABLE_SHAPE_KERNEL") };
        px
    };
    let jit = render(false, 0);
    let ker = render(true, 0);
    assert_eq!(
        ker, jit,
        "shape kernel must be byte-identical to JIT on rect/ellipse"
    );
    for mode in [1u8, 2u8] {
        let jit_m = render(false, mode);
        let ker_m = render(true, mode);
        let mut inside_diff = false;
        for i in (0..jit_m.len()).step_by(4) {
            let (x, y) = ((i / 4) % 96, (i / 4) / 96);
            let inside = x < 48 && (34..68).contains(&y);
            if inside {
                inside_diff |= ker_m[i..i + 4] != jit_m[i..i + 4];
            } else {
                assert_eq!(
                    &ker_m[i..i + 4],
                    &jit_m[i..i + 4],
                    "shape kernel diff outside shape band at ({x},{y})"
                );
            }
        }
        assert!(inside_diff, "shape kernel should engage on mode {mode}");
    }
}

#[test]
fn probe_nd_dash_border_matches_true_probes() {
    let _env_guard = env_lock();
    use repose_core::{Brush, Color, Px, Rect, Scene, SceneNode};
    use repose_render_wgpu::offscreen::OffscreenRenderer;
    let render = |approx: bool| -> Vec<u8> {
        if approx {
            unsafe { std::env::set_var("RECWGPU_APPROX_PROBES", "1") };
        } else {
            unsafe { std::env::remove_var("RECWGPU_APPROX_PROBES") };
        }
        let instance = recwgpu::new_instance_default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .expect("adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("probe-nd-dash"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .expect("device");
        let mut off =
            OffscreenRenderer::from_device_with_adapter(device, queue, &adapter, 64, 48, 1)
                .expect("offscreen");
        let scene = Scene {
            clear_color: Color::from_rgba(12, 14, 20, 255),
            nodes: vec![
                SceneNode::Rect {
                    rect: Rect {
                        x: 2.0,
                        y: 2.0,
                        w: 60.0,
                        h: 44.0,
                    },
                    brush: Brush::Solid(Color::from_rgba(30, 33, 45, 255)),
                    radius: [Px(8.0); 4],
                },
                SceneNode::Border {
                    rect: Rect {
                        x: 2.0,
                        y: 2.0,
                        w: 60.0,
                        h: 44.0,
                    },
                    brush: Brush::Solid(Color::from_rgba(230, 120, 40, 255)),
                    width: Px(2.0),
                    radius: [Px(8.0); 4],
                    dash: Some([Px(6.0), Px(4.0)]),
                },
            ],
        };
        let px = off.render_rgba(&scene, None).expect("render");
        unsafe { std::env::remove_var("RECWGPU_APPROX_PROBES") };
        px
    };
    let reference = render(false);
    let approx = render(true);
    let mut maxd = 0i32;
    let mut gt16 = 0usize;
    for i in 0..reference.len() {
        let d = (reference[i] as i32 - approx[i] as i32).abs();
        if d > 16 {
            gt16 += 1;
        }
        maxd = maxd.max(d);
    }
    eprintln!(
        "probe_nd dash: maxd={maxd} gt16_bytes={} of {}",
        gt16,
        reference.len()
    );
    assert!(
        maxd <= 200 && gt16 <= 400,
        "probe_nd dash exceeds documented bounds: maxd={maxd} gt16={gt16}"
    );
}
