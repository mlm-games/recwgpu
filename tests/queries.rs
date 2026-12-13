struct Scene {
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: wgpu::Texture,
    pipeline: wgpu::RenderPipeline,
    quad_small: wgpu::Buffer,
    quad_big: wgpu::Buffer,
    tri_segment: wgpu::Buffer,
}

fn make_scene() -> Scene {
    let instance = recwgpu::new_instance(recwgpu::Config { threads: 1 });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("queries-device"),
        required_features: wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("device");
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: 32,
            height: 32,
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
        label: Some("quad"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec4<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut;
                o.pos = vec4<f32>(pos, 0.0, 1.0);
                o.col = vec4<f32>(0.8, 0.3, 0.2, 1.0);
                return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> { return in.col; }
            "#
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("pipe"),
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
    let mk = |verts: &[f32]| {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (verts.len() * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b, 0, bytemuck::cast_slice(verts));
        b
    };
    // 10x10 px block at top-left-ish: NDC x -1..-0.375 (px 0..10), y 0.375..1 (py 0..10)
    let small: [f32; 12] = [
        -1.0, 1.0, -0.375, 1.0, -0.375, 0.375, -1.0, 1.0, -0.375, 0.375, -1.0, 0.375,
    ];
    // 16x16 px block: NDC x -1..0 (px 0..16), y 0..1 (py 0..16)
    let big: [f32; 12] = [
        -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0, 0.0,
    ];
    // single triangle covering pixel centers with x + y <= 15 (136 px)
    let tri: [f32; 6] = [-1.0, 1.0, 0.0, 1.0, -1.0, 0.0];
    let quad_small = mk(&small);
    let quad_big = mk(&big);
    let tri_segment = mk(&tri);
    drop(mk);
    Scene {
        device,
        queue,
        target,
        pipeline,
        quad_small,
        quad_big,
        tri_segment,
    }
}

fn read_queries(scene: &Scene, qs: &wgpu::QuerySet, count: u32) -> Vec<u64> {
    let size = (count * 8) as u64;
    let buf = scene.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("query-readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = scene
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.resolve_query_set(qs, 0..count, &buf, 0);
    scene.queue.submit([encoder.finish()]);
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = scene.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map").expect("map ok");
    let data = slice.get_mapped_range().unwrap();
    let mut out = Vec::new();
    for chunk in data.chunks_exact(8) {
        out.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    drop(data);
    out
}

#[test]
fn timestamps_are_monotonic() {
    let scene = make_scene();
    let ts = scene.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("ts"),
        ty: wgpu::QueryType::Timestamp,
        count: 4,
    });
    let view = scene
        .target
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = scene
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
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
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &ts,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&scene.pipeline);
        pass.set_vertex_buffer(0, scene.quad_big.slice(..));
        pass.write_timestamp(&ts, 2);
        pass.draw(0..6, 0..1);
    }
    encoder.write_timestamp(&ts, 3);
    let mut encoder = encoder;
    let buf = scene.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 32,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.resolve_query_set(&ts, 0..4, &buf, 0);
    scene.queue.submit([encoder.finish()]);
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = scene.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map").expect("map ok");
    let data = slice.get_mapped_range().unwrap();
    let mut values = Vec::new();
    for chunk in data.chunks_exact(8) {
        values.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    drop(data);
    assert_eq!(values.len(), 4);
    assert!(
        values[0] <= values[2] && values[2] <= values[1] && values[1] <= values[3],
        "timestamps not monotonic: {values:?}"
    );
    assert!(values[3] > 0, "timestamps all zero: {values:?}");
}

#[test]
fn occlusion_begin_end_segment() {
    let scene = make_scene();
    let occ = scene.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("occ"),
        ty: wgpu::QueryType::Occlusion,
        count: 1,
    });
    let view = scene
        .target
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = scene
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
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
            occlusion_query_set: Some(&occ),
            multiview_mask: None,
        });
        pass.set_pipeline(&scene.pipeline);
        pass.set_vertex_buffer(0, scene.quad_small.slice(..));
        pass.draw(0..6, 0..1);
        pass.begin_occlusion_query(0);
        pass.set_vertex_buffer(0, scene.tri_segment.slice(..));
        pass.draw(0..3, 0..1);
        pass.end_occlusion_query();
        pass.set_vertex_buffer(0, scene.quad_small.slice(..));
        pass.draw(0..6, 0..1);
    }
    scene.queue.submit([encoder.finish()]);
    let values = read_queries(&scene, &occ, 1);
    assert_eq!(
        values,
        vec![136],
        "occlusion should count only the segment triangle draw"
    );
}
