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

fn read_texture(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture, width: u32, height: u32) -> Vec<u8> {
    let row = width * 4;
    let padded = row.div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("copy") });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(height) },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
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

fn render_with(device: &wgpu::Device, queue: &wgpu::Queue, fs_src: &str, bind_group: &wgpu::BindGroup, force_batch: bool) -> Vec<u8> {
    if force_batch {
        unsafe { std::env::set_var("RECWGPU_BATCH_FORCE", "1") };
    } else {
        unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
    }
    let (w, h) = (64u32, 48u32);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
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
                attributes: &[wgpu::VertexAttribute { shader_location: 0, offset: 0, format: wgpu::VertexFormat::Float32x2 }],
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
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
        multiview_mask: None,
        cache: None,
    });
    unsafe { std::env::remove_var("RECWGPU_BATCH_FORCE") };
    let verts: [f32; 12] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
    let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("verts"),
        size: 48,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&vbuffer, 0, bytemuck::cast_slice(&verts));
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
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
    assert!(maxd <= 1, "{what}: max byte diff {maxd} at byte {at} (pixel {}, channel {}) batch={} scalar={}", at / 4, at % 4, a[at], b[at]);
}

#[test]
fn batch_stops_loop_matches_scalar() {
    let (_i, _a, device, queue) = device();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stops"),
        size: wgpu::Extent3d { width: 17, height: 1, depth_or_array_layers: 1 },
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
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(17 * 16), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 17, height: 1, depth_or_array_layers: 1 },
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
                attributes: &[wgpu::VertexAttribute { shader_location: 0, offset: 0, format: wgpu::VertexFormat::Float32x2 }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
        multiview_mask: None,
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
    });
    let scalar = render_with(&device, &queue, fs, &bind_group, false);
    let batched = render_with(&device, &queue, fs, &bind_group, true);
    assert_close(&batched, &scalar, "stops loop");
}

#[test]
fn batch_display_matches_scalar() {
    let (_i, _a, device, queue) = device();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("checker"),
        size: wgpu::Extent3d { width: 16, height: 16, depth_or_array_layers: 1 },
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
            pixels.extend_from_slice(if on { &[220, 40, 30, 255] } else { &[30, 60, 220, 255] });
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &pixels,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16 * 4), rows_per_image: Some(16) },
        wgpu::Extent3d { width: 16, height: 16, depth_or_array_layers: 1 },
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
                attributes: &[wgpu::VertexAttribute { shader_location: 0, offset: 0, format: wgpu::VertexFormat::Float32x2 }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
        multiview_mask: None,
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let scalar = render_with(&device, &queue, fs, &bind_group, false);
    let batched = render_with(&device, &queue, fs, &bind_group, true);
    assert_close(&batched, &scalar, "display enc");
}

#[test]
fn batch_brush_matches_scalar() {
    let (_i, _a, device, queue) = device();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stops"),
        size: wgpu::Extent3d { width: 17, height: 1, depth_or_array_layers: 1 },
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
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(17 * 16), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 17, height: 1, depth_or_array_layers: 1 },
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
                attributes: &[wgpu::VertexAttribute { shader_location: 0, offset: 0, format: wgpu::VertexFormat::Float32x2 }],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
        multiview_mask: None,
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
    });
    let scalar = render_with(&device, &queue, fs, &bind_group, false);
    let batched = render_with(&device, &queue, fs, &bind_group, true);
    assert_close(&batched, &scalar, "brush stops");
}
