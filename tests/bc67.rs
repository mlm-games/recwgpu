fn render_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    block: &[u8; 16],
    float_target: bool,
) -> Vec<u8> {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bc"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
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
        block,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    let target_format = if float_target {
        wgpu::TextureFormat::Rgba32Float
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sample"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct VSOut { @builtin(position) pos: vec4<f32> };
            @vertex fn vs_main(@builtin(vertex_index) v: u32) -> VSOut {
                var pts = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
                var o: VSOut;
                o.pos = vec4<f32>(pts[v], 0.0, 1.0);
                return o;
            }
            @group(0) @binding(0) var tex: texture_2d<f32>;
            @group(0) @binding(1) var smp: sampler;
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                return textureSampleLevel(tex, smp, in.pos.xy / 4.0, 0.0);
            }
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
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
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
    let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: None,
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        lod_min_clamp: 0.0,
        lod_max_clamp: 0.0,
        compare: None,
        ..Default::default()
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&tex_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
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
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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
        pass.draw(0..3, 0..1);
    }
    let texel_bytes: u32 = if float_target { 16 } else { 4 };
    let row_bytes = 4 * texel_bytes;
    let padded = row_bytes.div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * 4) as u64,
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
                rows_per_image: Some(4),
            },
        },
        wgpu::Extent3d {
            width: 4,
            height: 4,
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
    let mut out = Vec::new();
    for y in 0..4usize {
        let start = y * padded as usize;
        out.extend_from_slice(&data[start..start + row_bytes as usize]);
    }
    drop(data);
    out
}

fn recwgpu_device() -> (wgpu::Device, wgpu::Queue) {
    let instance = recwgpu::new_instance(recwgpu::Config { threads: 1 });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("recwgpu adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("recwgpu device")
}

fn real_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .ok()?;
    if !adapter
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        eprintln!("real adapter lacks TEXTURE_COMPRESSION_BC, skipping");
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()
}

fn force_prefix(block: &mut [u8; 16], format: wgpu::TextureFormat, mode: u32) {
    let set_bit = |block: &mut [u8; 16], bit: usize, v: u8| {
        if v == 1 {
            block[bit / 8] |= 1 << (bit % 8);
        } else {
            block[bit / 8] &= !(1 << (bit % 8));
        }
    };
    match format {
        wgpu::TextureFormat::Bc7RgbaUnorm => {
            for i in 0..8 {
                set_bit(
                    block,
                    i,
                    if i == mode as usize {
                        1
                    } else if (i as u32) < mode {
                        0
                    } else {
                        (block[i / 8] >> (i % 8)) & 1
                    },
                );
            }
        }
        _ => {
            let prefix5: u32 = match mode {
                0 => 0b00000,
                1 => 0b00001,
                2 => 0b00010,
                3 => 0b00110,
                4 => 0b01010,
                5 => 0b01110,
                6 => 0b10010,
                7 => 0b10110,
                8 => 0b11010,
                9 => 0b11110,
                10 => 0b00011,
                11 => 0b00111,
                12 => 0b01011,
                _ => 0b01111,
            };
            let nbits = if mode < 2 { 2 } else { 5 };
            for i in 0..5 {
                let v = if (i as u32) < nbits {
                    ((prefix5 >> i) & 1) as u8
                } else {
                    0
                };
                set_bit(block, i, v);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn test_format(
    format: wgpu::TextureFormat,
    float_target: bool,
    modes: &[u32],
    Compare: fn(&[u8], &[u8]) -> bool,
) {
    let (rdev, rqueue) = recwgpu_device();
    let Some((gdev, gqueue)) = real_device() else {
        return;
    };
    let seed_xor = match format {
        wgpu::TextureFormat::Bc7RgbaUnorm => 0x1111u32,
        wgpu::TextureFormat::Bc6hRgbUfloat => 0x2222u32,
        _ => 0x3333u32,
    };
    let mut state = 0x1234_5678u32 ^ seed_xor.wrapping_mul(0x9e37_79b9);
    let mut next_block = |state: &mut u32| {
        let mut b = [0u8; 16];
        for byte in b.iter_mut() {
            *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (*state >> 24) as u8;
        }
        b
    };
    let mut blocks: Vec<[u8; 16]> = vec![[0u8; 16], [0xffu8; 16]];
    for _ in 0..16 {
        blocks.push(next_block(&mut state));
    }
    for &mode in modes {
        for _ in 0..3 {
            let mut b = next_block(&mut state);
            force_prefix(&mut b, format, mode);
            blocks.push(b);
        }
    }
    for (i, block) in blocks.iter().enumerate() {
        let ours = render_with(&rdev, &rqueue, format, block, float_target);
        let gpu = render_with(&gdev, &gqueue, format, block, float_target);
        assert!(
            Compare(&ours, &gpu),
            "{format:?} block {i} {block:02x?} mismatch\n ours={ours:02x?}\n gpu ={gpu:02x?}"
        );
    }
}

#[test]
fn bc7_matches_gpu() {
    test_format(
        wgpu::TextureFormat::Bc7RgbaUnorm,
        false,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        |a, b| a == b,
    );
}

#[test]
fn bc6h_unsigned_matches_gpu() {
    test_format(
        wgpu::TextureFormat::Bc6hRgbUfloat,
        true,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        |a, b| {
            if a.len() != b.len() {
                return false;
            }
            for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                let fx = f32::from_le_bytes(x.try_into().unwrap());
                let fy = f32::from_le_bytes(y.try_into().unwrap());
                if fx.to_bits() != fy.to_bits() && (fx - fy).abs() > 1e-6 {
                    return false;
                }
            }
            true
        },
    );
}

#[test]
fn bc6h_signed_matches_gpu() {
    test_format(
        wgpu::TextureFormat::Bc6hRgbFloat,
        true,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        |a, b| {
            if a.len() != b.len() {
                return false;
            }
            for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                let fx = f32::from_le_bytes(x.try_into().unwrap());
                let fy = f32::from_le_bytes(y.try_into().unwrap());
                if fx.to_bits() != fy.to_bits() && (fx - fy).abs() > 1e-6 {
                    return false;
                }
            }
            true
        },
    );
}
