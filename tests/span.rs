fn render(disable_span: bool) -> Vec<u8> {
    if disable_span {
        unsafe { std::env::set_var("RECWGPU_DISABLE_SPAN", "1") };
    } else {
        unsafe { std::env::remove_var("RECWGPU_DISABLE_SPAN") };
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
        label: Some("span-device"),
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
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tex"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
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
    for i in 0..16u32 {
        pixels.extend_from_slice(&[100 + i as u8 * 8, 60, 200, 255]);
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
            bytes_per_row: Some(16),
            rows_per_image: Some(4),
        },
        wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniform"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut udata = [0u8; 32];
    udata[0..4].copy_from_slice(&1u32.to_le_bytes());
    udata[16..20].copy_from_slice(&0.3f32.to_le_bytes());
    udata[20..24].copy_from_slice(&0.7f32.to_le_bytes());
    queue.write_buffer(&uniform, 0, &udata);

    let vs = r#"
        struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) @interpolate(flat) col: vec4<f32> };
        @vertex fn vs_main(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) col: vec4<f32>) -> VSOut {
            var o: VSOut;
            o.pos = vec4<f32>(pos, 0.0, 1.0);
            o.uv = uv;
            o.col = col;
            return o;
        }
    "#;
    let solid_fs = r#"
        struct U { mode: u32, pad0: u32, pad1: u32, pad2: u32, uv: vec2<f32>, pad3: vec2<f32> };
        @group(0) @binding(0) var<uniform> u: U;
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            var c = in.col;
            if (u.mode == 1u) {
                c = vec4<f32>(c.rgb * 0.5, c.a);
            }
            return c;
        }
    "#;
    let sampled_fs = r#"
        struct U { mode: u32, pad0: u32, pad1: u32, pad2: u32, uv: vec2<f32>, pad3: vec2<f32> };
        @group(0) @binding(0) var<uniform> u: U;
        @group(0) @binding(1) var tex: texture_2d<f32>;
        @group(0) @binding(2) var smp: sampler;
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let c = textureSampleLevel(tex, smp, u.uv, 0.0);
            return vec4<f32>(c.rgb * in.col.a, in.col.a);
        }
    "#;
    let grad_fs = r#"
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let a = fract(in.pos.x * 0.07 + in.pos.y * 0.11);
            return vec4<f32>(in.col.rgb * a, 0.9);
        }
    "#;
    let sdf_fs = r#"
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let d = length(in.pos.xy - vec2<f32>(27.0, 40.0)) - 12.0;
            let wdt = fwidth(d);
            let a = 1.0 - smoothstep(-wdt, wdt, d);
            return vec4<f32>(vec3<f32>(0.1, 0.8, 0.7) * a, a);
        }
    "#;
    let checker_fs = r#"
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let k = step(0.5, fract(in.pos.x * 0.125) + fract(in.pos.y * 0.125));
            let m = clamp(k, 0.0, 1.0);
            let c = mix(vec3<f32>(0.9, 0.3, 0.2), vec3<f32>(0.1, 0.2, 0.9), m);
            return vec4<f32>(c, 1.0);
        }
    "#;
    let radial_fs = r#"
        @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
            let d = length(in.pos.xy - vec2<f32>(74.0, 48.0));
            let a = 1.0 - smoothstep(6.0, 16.0, d);
            return vec4<f32>(vec3<f32>(0.9, 0.8, 0.2) * a, a);
        }
    "#;
    let vlayout = [Some(wgpu::VertexBufferLayout {
        array_stride: 32,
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
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                shader_location: 2,
                offset: 16,
                format: wgpu::VertexFormat::Float32x4,
            },
        ],
    })];
    let make_pipe = |fs_src: &str, with_tex: bool| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(format!("{vs}\n{fs_src}").into()),
        });
        let mut entries: Vec<wgpu::BindGroupLayoutEntry> = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        if with_tex {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &vlayout,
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
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: None,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: None,
            ..Default::default()
        });
        let mut bg_entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        if with_tex {
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&tex_view),
            });
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &bg_entries,
        });
        (pipeline, bind_group)
    };
    let (solid_pipe, solid_bg) = make_pipe(solid_fs, false);
    let (sampled_pipe, sampled_bg) = make_pipe(sampled_fs, true);
    let (grad_pipe, grad_bg) = make_pipe(grad_fs, false);
    let (sdf_pipe, sdf_bg) = make_pipe(sdf_fs, false);
    let (checker_pipe, checker_bg) = make_pipe(checker_fs, false);
    let (radial_pipe, radial_bg) = make_pipe(radial_fs, false);

    let mk_vbuffer = |verts: &[f32]| {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (verts.len() * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b, 0, bytemuck::cast_slice(verts));
        b
    };
    // big diagonal triangle, solid
    let tri: [f32; 24] = [
        -0.85, -0.85, 0.0, 0.0, 0.8, 0.2, 0.1, 0.9, 0.95, -0.75, 1.0, 0.0, 0.8, 0.2, 0.1, 0.9,
        -0.15, 0.95, 0.0, 1.0, 0.8, 0.2, 0.1, 0.9,
    ];
    // quad (2 tris), uniform-sampled
    let quad: [f32; 48] = [
        -0.2, -0.5, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.8, -0.5, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.8,
        0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -0.2, -0.5, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.5, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, -0.2, 0.5, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    // quad, gradient (not solid)
    let grad: [f32; 48] = [
        0.1, 0.05, 0.0, 0.0, 0.2, 0.9, 0.3, 0.95, 0.95, 0.05, 1.0, 0.0, 0.2, 0.9, 0.3, 0.95, 0.95,
        0.9, 1.0, 1.0, 0.2, 0.9, 0.3, 0.95, 0.1, 0.05, 0.0, 0.0, 0.2, 0.9, 0.3, 0.95, 0.95, 0.9,
        1.0, 1.0, 0.2, 0.9, 0.3, 0.95, 0.1, 0.9, 0.0, 1.0, 0.2, 0.9, 0.3, 0.95,
    ];
    let tri_buf = mk_vbuffer(&tri);
    let quad_buf = mk_vbuffer(&quad);
    let grad_buf = mk_vbuffer(&grad);
    let sdf_quad: [f32; 48] = [
        -0.95, 0.3, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.3, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.1,
        -0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -0.95, 0.3, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.1, -0.9,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -0.95, -0.9, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let checker_quad: [f32; 48] = [
        0.15, 0.95, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.95, 0.95, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.95,
        0.35, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.15, 0.95, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.95, 0.35,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.15, 0.35, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let radial_quad: [f32; 48] = [
        0.3, -0.1, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.98, -0.1, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.98,
        -0.95, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.3, -0.1, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.98, -0.95,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.3, -0.95, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let sdf_buf = mk_vbuffer(&sdf_quad);
    let checker_buf = mk_vbuffer(&checker_quad);
    let radial_buf = mk_vbuffer(&radial_quad);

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
        pass.set_pipeline(&solid_pipe);
        pass.set_bind_group(0, &solid_bg, &[]);
        pass.set_vertex_buffer(0, tri_buf.slice(..));
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&sampled_pipe);
        pass.set_bind_group(0, &sampled_bg, &[]);
        pass.set_vertex_buffer(0, quad_buf.slice(..));
        pass.draw(0..6, 0..1);
        pass.set_pipeline(&grad_pipe);
        pass.set_bind_group(0, &grad_bg, &[]);
        pass.set_vertex_buffer(0, grad_buf.slice(..));
        pass.draw(0..6, 0..1);
        pass.set_pipeline(&sdf_pipe);
        pass.set_bind_group(0, &sdf_bg, &[]);
        pass.set_vertex_buffer(0, sdf_buf.slice(..));
        pass.draw(0..6, 0..1);
        pass.set_pipeline(&checker_pipe);
        pass.set_bind_group(0, &checker_bg, &[]);
        pass.set_vertex_buffer(0, checker_buf.slice(..));
        pass.draw(0..6, 0..1);
        pass.set_pipeline(&radial_pipe);
        pass.set_bind_group(0, &radial_bg, &[]);
        pass.set_vertex_buffer(0, radial_buf.slice(..));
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
    out
}

#[test]
fn solid_span_matches_legacy() {
    let legacy = render(true);
    let spanned = render(false);
    let clear = [13u8, 13, 13, 255];
    let non_clear = legacy.chunks_exact(4).filter(|p| *p != &clear[..]).count();
    assert!(
        non_clear > 3000,
        "scene did not render: only {non_clear} non-clear pixels"
    );
    let mut distinct = std::collections::HashSet::new();
    for p in legacy.chunks_exact(4) {
        distinct.insert([p[0], p[1], p[2], p[3]]);
    }
    assert!(
        distinct.len() > 20,
        "expected varied scene, got {} distinct colors",
        distinct.len()
    );
    assert_eq!(legacy.len(), spanned.len());
    let differing: Vec<usize> = legacy
        .iter()
        .zip(spanned.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    assert!(
        differing.is_empty(),
        "{} bytes differ between span and legacy paths; first at byte {} (pixel {}, channel {}) legacy={:?} spanned={:?}",
        differing.len(),
        differing.first().copied().unwrap_or(0),
        differing.first().copied().unwrap_or(0) / 4,
        differing.first().copied().unwrap_or(0) % 4,
        differing.first().map(|&i| legacy[i]),
        differing.first().map(|&i| spanned[i]),
    );
}
