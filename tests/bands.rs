fn render_scene(threads: usize) -> Vec<u8> {
    let instance = recwgpu::new_instance(recwgpu::Config { threads });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("bands"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("device");
    let (w, h) = (128u32, 96u32);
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
        label: Some("quad"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>, @location(1) color: vec4<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.color = color; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> { return in.color; }
            "#
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("pipe"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[],
                immediate_size: 0,
            }),
        ),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 24,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        shader_location: 0,
                        offset: 0,
                        format: wgpu::VertexFormat::Float32x2,
                    },
                    wgpu::VertexAttribute {
                        shader_location: 1,
                        offset: 8,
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

    // 10x10 grid of quads (200 triangles) + 1 tall translucent overlay quad.
    let mut verts: Vec<f32> = Vec::new();
    let mut push_quad = |x0: f32, y0: f32, x1: f32, y1: f32, c: [f32; 4]| {
        let quad = [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)];
        for (x, y) in quad {
            verts.extend_from_slice(&[x, y]);
            verts.extend_from_slice(&c);
        }
    };
    for gy in 0..10 {
        for gx in 0..10 {
            let cx = -0.9 + gx as f32 * 0.2;
            let cy = -0.9 + gy as f32 * 0.2;
            let c = [
                0.30 + 0.05 * gx as f32,
                0.25 + 0.05 * gy as f32,
                0.10 + 0.03 * ((gx + gy) % 7) as f32,
                1.0,
            ];
            push_quad(cx - 0.11, cy - 0.11, cx + 0.11, cy + 0.11, c);
        }
    }
    drop(push_quad);
    let overlay_start = verts.len() / 6;
    let mut push_quad2 = |x0: f32, y0: f32, x1: f32, y1: f32, c: [f32; 4]| {
        let quad = [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)];
        for (x, y) in quad {
            verts.extend_from_slice(&[x, y]);
            verts.extend_from_slice(&c);
        }
    };
    push_quad2(-0.2, -1.0, 0.2, 1.0, [0.4, 0.4, 0.4, 0.5]);

    let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("verts"),
        size: (verts.len() * 4) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&vbuffer, 0, bytemuck::cast_slice(&verts));

    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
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
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(0, vbuffer.slice(..));
        pass.draw(0..overlay_start as u32, 0..1);
        pass.draw(overlay_start as u32..verts.len() as u32 / 6, 0..1);
    }
    queue.submit([encoder.finish()]);

    let size = (w * h * 4) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().unwrap();
    let out = data.to_vec();
    drop(data);
    buffer.unmap();
    out
}

#[test]
fn parallel_bands_match_sequential() {
    let sequential = render_scene(1);
    let parallel = render_scene(0);
    assert_eq!(sequential.len(), parallel.len());
    let diffs = sequential
        .iter()
        .zip(parallel.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        diffs, 0,
        "parallel bands must be pixel-identical to sequential"
    );
    // sanity: centre pixel is overlay-blended (not pure clear, not pure overlay grey)
    let i = ((48 * 128 + 64) * 4) as usize;
    let c = &sequential[i..i + 4];
    assert!(c[0] > 20 && c[0] < 250, "centre pixel {c:?}");
}
