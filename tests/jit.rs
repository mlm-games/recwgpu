fn render(disable_jit: bool) -> (Vec<u8>, u32) {
    if disable_jit {
        unsafe { std::env::set_var("RECWGPU_DISABLE_JIT", "1") };
    } else {
        unsafe { std::env::remove_var("RECWGPU_DISABLE_JIT") };
    }
    let instance = recwgpu::new_instance(recwgpu::Config { threads: 1 });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("jit-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("device");
    let (w, h) = (96u32, 64u32);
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
    let vs = r#"
        struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) tint: vec4<f32> };
        @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
            var o: VSOut;
            o.pos = vec4<f32>(pos, 0.0, 1.0);
            o.tint = vec4<f32>(0.2, 0.8, 0.5, 1.0);
            return o;
        }
    "#;
    let sdf_fs = r#"
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let d = length(in.pos.xy - vec2<f32>(30.0, 36.0)) - 14.0;
            let wdt = fwidth(d);
            let a = 1.0 - smoothstep(-wdt, wdt, d);
            let g = abs(dpdx(in.pos.x)) + abs(dpdy(in.pos.y));
            return vec4<f32>(in.tint.rgb * a * (0.9 + 0.05 * g), a);
        }
    "#;
    let loop_fs = r#"
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            var acc = 0.0;
            for (var i = 0; i < 5; i++) {
                acc += sin(in.pos.x * 0.1 + f32(i)) * exp(-0.1 * f32(i));
                if (acc > 2.0) { acc = 2.0; }
            }
            let n = normalize(vec3<f32>(in.pos.x * 0.01, in.pos.y * 0.01, 1.0));
            let m = mix(vec3<f32>(0.2, 0.4, 0.6), vec3<f32>(0.9, 0.1, 0.3), clamp(acc * 0.25, 0.0, 1.0));
            let p = pow(abs(n.z), 1.5);
            var s = 0.9;
            let code = i32(acc * 4.0);
            if (code == 0) { s = 0.1; } else if (code == 1) { s = 0.4; } else if (code == 2) { s = 0.6; }
            return vec4<f32>(m * p * (0.8 + 0.2 * s), 1.0);
        }
    "#;
    let storage_fs = r#"
        @group(0) @binding(0) var<storage, read_write> data: array<vec4<f32>, 6144>;
        @group(0) @binding(1) var<storage, read_write> counter: atomic<u32>;
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let i = u32(in.pos.y) * 96u + u32(in.pos.x);
            data[i] = data[i] + vec4<f32>(0.125, 0.25, 0.5, 0.0);
            atomicAdd(&counter, 1u);
            return data[i] * in.tint;
        }
    "#;
    let make_pipe = |fs_src: &str| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(format!("{vs}\n{fs_src}").into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
        })
    };
    let sdf_pipe = make_pipe(sdf_fs);
    let loop_pipe = make_pipe(loop_fs);
    let storage_pipe = make_pipe(storage_fs);
    let quad: [f32; 12] = [
        -0.9, 0.9, 0.2, 0.9, 0.2, -0.9, -0.9, 0.9, 0.2, -0.9, -0.9, -0.9,
    ];
    let quad2: [f32; 12] = [
        0.1, 0.9, 0.95, 0.9, 0.95, -0.9, 0.1, 0.9, 0.95, -0.9, 0.1, -0.9,
    ];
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
    let buf1 = mk(&quad);
    let buf2 = mk(&quad2);
    // One element per pixel, spatially varying so a wrong address shows up.
    let storage_values: Vec<f32> = (0..6144 * 4).map(|i| ((i * 37) % 251) as f32 / 251.0).collect();
    let storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (storage_values.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&storage_buf, 0, bytemuck::cast_slice(&storage_values));
    let counter_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    queue.write_buffer(&counter_buf, 0, &[0u8; 4]);
    let counter_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let storage_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &storage_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: storage_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: counter_buf.as_entire_binding(),
            },
        ],
    });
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
                        r: 0.05,
                        g: 0.05,
                        b: 0.05,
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
        pass.set_pipeline(&sdf_pipe);
        pass.set_vertex_buffer(0, buf1.slice(..));
        pass.draw(0..6, 0..1);
        pass.set_pipeline(&loop_pipe);
        pass.set_vertex_buffer(0, buf2.slice(..));
        pass.draw(0..6, 0..1);
        pass.set_pipeline(&storage_pipe);
        pass.set_bind_group(0, &storage_bg, &[]);
        pass.set_vertex_buffer(0, buf2.slice(..));
        pass.draw(0..6, 0..1);
    }
    let row_bytes = w * 4;
    let padded = row_bytes.div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    encoder.copy_buffer_to_buffer(&counter_buf, 0, &counter_readback, 0, 4);
    queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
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
    let mut out = Vec::with_capacity((row_bytes * h) as usize);
    for y in 0..h as usize {
        let start = y * padded as usize;
        out.extend_from_slice(&data[start..start + row_bytes as usize]);
    }
    drop(data);

    let counter_slice = counter_readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    counter_slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map").expect("map ok");
    let counter = {
        let mapped = counter_slice.get_mapped_range().unwrap();
        u32::from_ne_bytes(mapped[..4].try_into().unwrap())
    };

    (out, counter)
}

#[test]
fn jit_matches_interpreter() {
    let (interp, interp_counter) = render(true);
    let (jitted, jit_counter) = render(false);
    assert!(jit_counter > 0, "the atomic counter never incremented");
    assert_eq!(
        jit_counter, interp_counter,
        "atomic counter differs JIT vs interpreter"
    );
    let clear = [13u8, 13, 13, 255];
    let non_clear = interp.chunks_exact(4).filter(|p| *p != &clear[..]).count();
    assert!(
        non_clear > 3000,
        "scene did not render: {non_clear} non-clear pixels"
    );
    let differing: Vec<usize> = interp
        .iter()
        .zip(jitted.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    let max_diff = differing
        .iter()
        .map(|&i| (interp[i] as i32 - jitted[i] as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "{} bytes differ JIT vs interpreter by more than 1 LSB (max {max_diff}); first at byte {} (pixel {}, channel {}) interp={:?} jit={:?}",
        differing.len(),
        differing.first().copied().unwrap_or(0),
        differing.first().copied().unwrap_or(0) / 4,
        differing.first().copied().unwrap_or(0) % 4,
        differing.first().map(|&i| interp[i]),
        differing.first().map(|&i| jitted[i]),
    );
}
