use std::sync::{Arc, Mutex};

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
        label: Some("test"),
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
    let size = (width * height * 4) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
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
                bytes_per_row: Some(width * 4),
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
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver.recv().expect("map callback").expect("map ok");
    let data = slice.get_mapped_range().expect("mapped range");
    let out = data.to_vec();
    drop(data);
    buffer.unmap();
    out
}

fn make_target(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    })
}

#[test]
fn triangle_gradient() {
    let (_instance, _adapter, device, queue) = device();
    let (w, h) = (64u32, 48u32);
    let target = make_target(&device, w, h);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tri"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>, @location(1) color: vec3<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.color = color; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> { return vec4<f32>(in.color, 1.0); }
            "#
            .into(),
        ),
    });
    let info = pollster::block_on(shader.get_compilation_info());
    assert!(
        info.messages.is_empty(),
        "shader errors: {:?}",
        info.messages
    );
    let empty_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tri-pipe"),
        layout: Some(&empty_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 20,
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
                        format: wgpu::VertexFormat::Float32x3,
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
    let verts: [f32; 15] = [
        -0.8, -0.8, 1.0, 0.0, 0.0, 0.8, -0.8, 0.0, 1.0, 0.0, 0.0, 0.8, 0.0, 0.0, 1.0,
    ];
    let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("verts"),
        size: 60,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&vbuffer, 0, bytemuck::cast_slice(&verts));
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 1.0,
                        g: 0.0,
                        b: 1.0,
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
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let pixels = read_texture(&device, &queue, &target, w, h);
    let px = |x: u32, y: u32| {
        let i = ((y * w + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    assert_eq!(px(2, 2), [255, 0, 255, 255], "corner must be clear colour");
    let c = px(32, 24);
    assert_ne!(c, [255, 0, 255, 255], "centre must be inside triangle");
    let sum: u32 = c[0] as u32 + c[1] as u32 + c[2] as u32;
    assert!(
        (240..=268).contains(&sum),
        "barycentric sum ~1 expected, got {c:?} sum={sum}"
    );
    assert_eq!(c[3], 255);
}

#[test]
fn compute_square() {
    let (_instance, _adapter, device, queue) = device();
    let n = 16u32;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("data"),
        size: (n * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let init: Vec<f32> = (0..n).map(|i| i as f32).collect();
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&init));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compute"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var<storage, read_write> data: array<f32>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                data[i] = data[i] * data[i] + 1.0;
            }
            "#
            .into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("compute-pipe"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                size: None,
            }),
        }],
    });
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, Some(&bind_group), &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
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
    let data = slice.get_mapped_range().expect("mapped range");
    let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    buffer.unmap();
    for i in 0..n as usize {
        let expect = (i as f32) * (i as f32) + 1.0;
        assert_eq!(out[i], expect, "index {i}");
    }
}

#[test]
fn compute_workgroup_barrier_phases() {
    let (_instance, _adapter, device, queue) = device();
    let n = 66u32;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("barrier-data"),
        size: (n * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut init: Vec<u32> = (1..=64).collect();
    init.push(0);
    init.push(0);
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&init));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compute-barrier"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var<storage, read_write> data: array<u32, 66>;
            var<workgroup> partial: array<u32, 64>;
            var<workgroup> total: atomic<u32>;
            @compute @workgroup_size(64)
            fn main(
                @builtin(local_invocation_id) lid: vec3<u32>,
                @builtin(global_invocation_id) gid: vec3<u32>,
            ) {
                partial[lid.x] = data[gid.x];
                _ = atomicAdd(&total, 1u);
                for (var iter = 0u; iter < 3u; iter = iter + 1u) {
                    workgroupBarrier();
                    if (lid.x == 0u) {
                        var sum = 0u;
                        for (var i = 0u; i < 64u; i = i + 1u) {
                            sum = sum + partial[i];
                        }
                        partial[0] = sum;
                    }
                    workgroupBarrier();
                    partial[lid.x] = partial[0];
                }
                workgroupBarrier();
                if (lid.x == 0u) {
                    data[64] = partial[0];
                    data[65] = atomicLoad(&total);
                }
            }
            "#
            .into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("compute-barrier-pipe"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                size: None,
            }),
        }],
    });
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, Some(&bind_group), &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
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
    let data = slice.get_mapped_range().expect("mapped range");
    let out: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    buffer.unmap();
    assert_eq!(out[64], 8_519_680, "barrier-phase broadcast reduction");
    assert_eq!(
        out[65], 64,
        "workgroup atomic count under threaded barriers"
    );
}

fn run_compute_u32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    shader_src: &str,
    init: &[u32],
) -> Vec<u32> {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compute-data"),
        size: (init.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(init));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compute-test"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("compute-test-pipe"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                size: None,
            }),
        }],
    });
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, Some(&bind_group), &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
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
    let data = slice.get_mapped_range().expect("mapped range");
    let out: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    buffer.unmap();
    out
}

#[test]
fn compute_subgroup_barrier_phases() {
    let (_instance, _adapter, device, queue) = device();
    let mut init: Vec<u32> = (1..=64).collect();
    init.push(0);
    init.push(0);
    let out = run_compute_u32(
        &device,
        &queue,
        r#"
        @group(0) @binding(0) var<storage, read_write> data: array<u32, 66>;
        var<workgroup> partial: array<u32, 64>;
        @compute @workgroup_size(64)
        fn main(
            @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(global_invocation_id) gid: vec3<u32>,
        ) {
            partial[lid.x] = data[gid.x];
            subgroupBarrier();
            if (lid.x % 32u == 0u) {
                var sum = 0u;
                for (var i = 0u; i < 32u; i = i + 1u) {
                    sum = sum + partial[lid.x + i];
                }
                partial[lid.x] = sum;
            }
            subgroupBarrier();
            if (lid.x % 32u == 0u) {
                data[64u + lid.x / 32u] = partial[lid.x];
            }
        }
        "#,
        &init,
    );
    assert_eq!(out[64], 528, "subgroup 0 sum 1..=32");
    assert_eq!(out[65], 1552, "subgroup 1 sum 33..=64");
}

#[test]
fn compute_atomic_spin_progress() {
    let (_instance, _adapter, device, queue) = device();
    let out = run_compute_u32(
        &device,
        &queue,
        r#"
        @group(0) @binding(0) var<storage, read_write> data: array<u32, 64>;
        var<workgroup> flag: atomic<u32>;
        var<workgroup> payload: atomic<u32>;
        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
            if (lid.x == 5u) {
                atomicStore(&payload, 12345u);
                atomicStore(&flag, 1u);
            }
            if (lid.x == 0u) {
                while (atomicLoad(&flag) == 0u) {}
                data[0] = atomicLoad(&payload);
            }
        }
        "#,
        &vec![0u32; 64],
    );
    assert_eq!(out[0], 12345, "spin consumer observed producer payload");
}

#[test]
fn compute_subgroup_collectives() {
    let (_instance, _adapter, device, queue) = device();
    let out = run_compute_u32(
        &device,
        &queue,
        r#"
        @group(0) @binding(0) var<storage, read_write> data: array<u32, 64>;
        var<workgroup> ballot_words: array<u32, 4>;
        @compute @workgroup_size(64)
        fn main(
            @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(subgroup_invocation_id) sgid: u32,
            @builtin(subgroup_id) sgnum: u32,
        ) {
            let base = sgnum * 32u;

            // Ballot: even lanes set in subgroup 0.
            let mask = subgroupBallot(sgid % 2u == 0u);
            if (sgid == 0u) {
                ballot_words[sgnum] = mask.x;
            }

            // Shuffle: lane i reads value of lane 31-i.
            let shuffled = subgroupShuffle(data[base + sgid], 31u - sgid);

            // Exclusive scan of 1s -> lane index; inclusive -> lane+1.
            let excl = subgroupExclusiveAdd(1u);
            let incl = subgroupInclusiveAdd(1u);
            let bcast = subgroupBroadcast(shuffled, 0u);

            if (sgid == 5u) {
                data[base + 0u] = bcast;
                data[base + 1u] = excl;
                data[base + 2u] = incl;
                data[base + 3u] = firstTrailingBit(mask.x);
            }
            workgroupBarrier();
            if (lid.x == 0u) {
                data[60] = ballot_words[0];
                data[61] = ballot_words[1];
            }
        }
        "#,
        &vec![0u32; 64],
    );
    // subgroupShuffle in this shader reads data[] which is all zero input,
    // so the shuffle/broadcast assertions below only check scan/ballot math.
    assert_eq!(out[0], 0, "broadcast of shuffled zero input");
    assert_eq!(out[1], 5, "exclusive scan at lane 5");
    assert_eq!(out[2], 6, "inclusive scan at lane 5");
    assert_eq!(out[3], 0, "find-bit lowest set lane (even lanes)");
    assert_eq!(out[32], 0, "subgroup 1 broadcast");
    assert_eq!(out[33], 5, "subgroup 1 exclusive scan");
    assert_eq!(out[34], 6, "subgroup 1 inclusive scan");
    assert_eq!(out[35], 0, "subgroup 1 find-bit");
    assert_eq!(out[60], 0x5555_5555, "ballot even lanes subgroup 0");
    assert_eq!(out[61], 0x5555_5555, "ballot even lanes subgroup 1");

    let out2 = run_compute_u32(
        &device,
        &queue,
        r#"
        @group(0) @binding(0) var<storage, read_write> data: array<u32, 64>;
        @compute @workgroup_size(64)
        fn main(
            @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(subgroup_invocation_id) sgid: u32,
            @builtin(subgroup_id) sgnum: u32,
        ) {
            let base = sgnum * 32u;
            let v = sgid + 1u;
            let red = subgroupAdd(v);
            let sh31 = subgroupShuffle(v, 31u);
            let shd = subgroupShuffleDown(v, 1u);
            let shu = subgroupShuffleUp(v, 1u);
            let shx = subgroupShuffleXor(v, 1u);
            let bf = subgroupBroadcastFirst(v);
            let excl = subgroupExclusiveAdd(v);
            let incl = subgroupInclusiveAdd(v);
            if (sgid == 0u) {
                data[base + 0u] = red;
                data[base + 1u] = sh31;
                data[base + 2u] = shd;
                data[base + 3u] = shu;
                data[base + 4u] = shx;
                data[base + 5u] = bf;
            }
            if (sgid == 3u) {
                data[base + 6u] = excl;
                data[base + 7u] = incl;
            }
        }
        "#,
        &vec![0u32; 64],
    );
    // Reduce add of 1..=32 = 528 in both subgroups; scans at lane 3: excl=1+2+3=6, incl=10.
    assert_eq!(out2[0], 528, "subgroupAdd reduce");
    assert_eq!(out2[1], 32, "shuffle from lane 31 gets value 32");
    assert_eq!(out2[2], 2, "shuffleDown(1) at lane 0 reads lane 1");
    assert_eq!(
        out2[3], 1,
        "shuffleUp(1) at lane 0 has no source, unchanged"
    );
    assert_eq!(out2[4], 2, "shuffleXor(1) at lane 0 reads lane 1");
    assert_eq!(out2[5], 1, "broadcastFirst reads lane 0");
    assert_eq!(out2[6], 6, "exclusive scan at lane 3");
    assert_eq!(out2[7], 10, "inclusive scan at lane 3");
    assert_eq!(out2[32], 528, "subgroup 1 reduce");
    assert_eq!(out2[33], 32, "subgroup 1 shuffle");
}

#[test]
fn compute_subgroup_exited_lane_no_ghost() {
    let (_instance, _adapter, device, queue) = device();
    let out = run_compute_u32(
        &device,
        &queue,
        r#"
        @group(0) @binding(0) var<storage, read_write> data: array<u32, 32>;
        @compute @workgroup_size(32)
        fn main(
            @builtin(subgroup_invocation_id) sgid: u32,
        ) {
            let first = subgroupAdd(1u);
            if (sgid == 31u) {
                return;
            }
            let second = subgroupAdd(1u);
            if (sgid == 0u) {
                data[0] = first;
                data[1] = second;
            }
        }
        "#,
        &vec![0u32; 32],
    );
    assert_eq!(out[0], 32, "first reduce over all lanes");
    assert_eq!(out[1], 31, "exited lane contributes no ghost value");
}

#[test]
fn compute_oversized_workgroup_sequential() {
    let (_instance, _adapter, device, queue) = device();
    let out = run_compute_u32(
        &device,
        &queue,
        r#"
        @group(0) @binding(0) var<storage, read_write> data: array<u32, 2048>;
        override wg_size: u32 = 2048;
        @compute @workgroup_size(wg_size)
        fn main(
            @builtin(global_invocation_id) gid: vec3<u32>,
        ) {
            data[gid.x] = gid.x + 1u;
            workgroupBarrier();
        }
        "#,
        &vec![0u32; 2048],
    );
    assert_eq!(out[0], 1);
    assert_eq!(out[2047], 2048);
}

#[test]
fn msaa_accept_and_resolve() {
    let (_instance, _adapter, device, queue) = device();
    let (w, h) = (32u32, 16u32);
    let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("msaa"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 4,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let resolved = make_target(&device, w, h);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("msaa-tri"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
                return vec4<f32>(p[i], 0.0, 1.0);
            }
            @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
            "#
            .into(),
        ),
    });
    let empty_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("msaa-pipe"),
        layout: Some(&empty_layout),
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
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: 4,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });
    let msaa_view = msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let resolved_view = resolved.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &msaa_view,
                resolve_target: Some(&resolved_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let px = read_texture(&device, &queue, &resolved, w, h);
    assert_eq!(&px[0..4], &[255, 0, 0, 255], "resolved pixel 0");
    let mid = ((h / 2 * w + w / 2) * 4) as usize;
    assert_eq!(
        &px[mid..mid + 4],
        &[255, 0, 0, 255],
        "resolved centre pixel"
    );
}

#[test]
fn msaa_texture_load_sample() {
    let (_instance, _adapter, device, queue) = device();
    let (w, h) = (16u32, 16u32);
    let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("msaa-load"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 4,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let out_tex = make_target(&device, w, h);
    let msaa_view = msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &msaa_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let _ = &mut pass;
    }
    queue.submit([encoder.finish()]);
    // Draw green into sample plane 0 only; planes 1-3 keep the red clear.
    let green_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("msaa-green"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
                return vec4<f32>(p[i], 0.0, 1.0);
            }
            @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
            "#
            .into(),
        ),
    });
    let green_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let green_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("msaa-green-pipe"),
        layout: Some(&green_layout),
        vertex: wgpu::VertexState {
            module: &green_shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &green_shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: 4,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &msaa_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&green_pipe);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("msaa-load-shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var tex: texture_multisampled_2d<f32>;
            @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
                return vec4<f32>(p[i], 0.0, 1.0);
            }
            @fragment fn fs_main() -> @location(0) vec4<f32> {
                return textureLoad(tex, vec2<i32>(0), 2u);
            }
            "#
            .into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                multisampled: true,
                view_dimension: wgpu::TextureViewDimension::D2,
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("msaa-load-pipe"),
        layout: Some(&layout),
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
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&msaa_view),
        }],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let px = read_texture(&device, &queue, &out_tex, w, h);
    assert_eq!(
        &px[0..4],
        &[255, 0, 0, 255],
        "textureLoad sample 2 of cleared MSAA"
    );
}

#[test]
fn sdf_fwidth_aa() {
    let (_instance, _adapter, device, queue) = device();
    let (w, h) = (64u32, 48u32);
    let target = make_target(&device, w, h);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sdf"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) p: vec2<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0); o.p = pos; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                let d = length(in.p * vec2<f32>(32.0, 24.0)) - 8.0;
                let w = fwidth(d);
                let a = 1.0 - smoothstep(-w, w, d);
                return vec4<f32>(1.0 * a, 0.0, 0.0, a);
            }
            "#
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sdf-pipe"),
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
    });
    let verts: [f32; 12] = [
        -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
    ];
    let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("quad"),
        size: 48,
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
        pass.draw(0..6, 0..1);
    }
    queue.submit([encoder.finish()]);
    let pixels = read_texture(&device, &queue, &target, w, h);
    let px = |x: u32, y: u32| {
        let i = ((y * w + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    assert_eq!(px(32, 24), [255, 0, 0, 255], "centre must be fully red");
    assert_eq!(px(2, 2), [0, 0, 0, 255], "corner must be clear black");
    let edge = px(40, 24)[0];
    assert!(
        (10..=120).contains(&edge),
        "edge pixel must be AA-blended red, got {edge}"
    );
}

#[test]
fn textured_quad() {
    let (_instance, _adapter, device, queue) = device();
    let (w, h) = (16u32, 16u32);
    let target = make_target(&device, w, h);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tex"),
        size: wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    // red, green / blue, white (row0: red green, row1: blue white)
    let texels: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(2),
        },
        wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
    );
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
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("texquad"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var tex: texture_2d<f32>;
            @group(0) @binding(1) var samp: sampler;
            struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
            @vertex fn vs_main(@location(0) pos: vec2<f32>) -> VSOut {
                var o: VSOut; o.pos = vec4<f32>(pos, 0.0, 1.0);
                o.uv = pos * 0.5 + 0.5; o.uv.y = 1.0 - o.uv.y; return o;
            }
            @fragment fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
                return textureSampleLevel(tex, samp, in.uv, 0.0);
            }
            "#
            .into(),
        ),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("texquad-pipe"),
        layout: Some(&layout),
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
    let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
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
    let verts: [f32; 12] = [
        -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
    ];
    let vbuffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("quad"),
        size: 48,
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
        pass.set_bind_group(0, Some(&bind_group), &[]);
        pass.set_vertex_buffer(0, vbuffer.slice(..));
        pass.draw(0..6, 0..1);
    }
    queue.submit([encoder.finish()]);
    let pixels = read_texture(&device, &queue, &target, w, h);
    let px = |x: u32, y: u32| {
        let i = ((y * w + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    // uv.y flipped in vertex shader: top-left of screen = tex row0 col0 = red
    assert_eq!(px(2, 2), [255, 0, 0, 255], "top-left texel");
    assert_eq!(px(13, 2), [0, 255, 0, 255], "top-right texel");
    assert_eq!(px(2, 13), [0, 0, 255, 255], "bottom-left texel");
    assert_eq!(px(13, 13), [255, 255, 255, 255], "bottom-right texel");
}

#[test]
fn adapter_info_is_cpu() {
    let (_i, adapter, _d, _q) = device();
    let info = adapter.get_info();
    assert_eq!(info.device_type, wgpu::DeviceType::Cpu);
    assert!(info.name.contains("recwgpu"), "{}", info.name);
    assert_eq!(
        adapter.features() & wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
        wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
    );
}
