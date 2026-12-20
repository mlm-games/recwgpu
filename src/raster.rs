use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use naga::Handle;
use naga::ir::{Binding, BuiltIn, Expression, Interpolation, SampleLevel};
use naga::{Arena, Module};
use wgpu::custom::*;

use crate::interp::*;
use crate::texture as tex;
use crate::types::*;

pub use crate::texture::texture_format_features;

fn buffer_snapshot(buf: &BufferInner, offset: u64, size: u64) -> Vec<u8> {
    let data = buf.data.lock().unwrap();
    let start = offset as usize;
    let end = (start + size as usize).min(data.len());
    let mut out = vec![0u8; size as usize];
    if end > start {
        out[..end - start].copy_from_slice(&data[start..end]);
    }
    out
}

fn buffer_write(buf: &BufferInner, offset: u64, data: &[u8]) {
    let mut guard = buf.data.lock().unwrap();
    let start = offset as usize;
    let end = (start + data.len()).min(guard.len());
    if end > start {
        guard[start..end].copy_from_slice(&data[..end - start]);
    }
}

pub fn write_texture_data(
    tex: &TextureInner,
    mip: u32,
    origin: wgpu::Origin3d,
    aspect: wgpu::TextureAspect,
    data: &[u8],
    layout: &TexelCopyBufferLayoutOwned,
    size: wgpu::Extent3d,
) {
    write_texture_data_correct(tex, mip, origin, aspect, data, layout, size);
}

fn write_texture_data_correct(
    tex: &TextureInner,
    mip: u32,
    origin: wgpu::Origin3d,
    aspect: wgpu::TextureAspect,
    data: &[u8],
    layout: &TexelCopyBufferLayoutOwned,
    size: wgpu::Extent3d,
) {
    let Some(level) = tex.level(mip) else { return };
    let pl = plane_layout(tex.format, aspect, level.width, level.height);
    let (bw, bh) = format_block_dims(tex.format);
    let block_cols = size.width.div_ceil(bw);
    let block_rows = size.height.div_ceil(bh);
    let src_row_bytes = layout
        .bytes_per_row
        .unwrap_or(block_cols * pl.block_bytes as u32) as usize;
    let src_rows_per_image = layout.rows_per_image.unwrap_or(block_rows) as usize;
    let mut guard = level.data.lock().unwrap();
    for layer in 0..size.depth_or_array_layers.max(1) {
        let dst_layer = origin.z + layer;
        for row in 0..block_rows {
            let src_off = layout.offset as usize
                + (layer as usize * src_rows_per_image + row as usize) * src_row_bytes;
            let dst_off = dst_layer as usize * pl.storage_layer_stride
                + ((origin.y / bh) + row) as usize * pl.storage_row_bytes
                + (origin.x / bw) as usize * pl.block_bytes
                + pl.offset_in_texel;
            let copy_len = (block_cols as usize) * pl.block_bytes;
            if src_off + copy_len <= data.len() && dst_off + copy_len <= guard.len() {
                guard[dst_off..dst_off + copy_len]
                    .copy_from_slice(&data[src_off..src_off + copy_len]);
            }
        }
    }
}

fn copy_buffer_to_texture(
    src: &BufferInner,
    layout: &TexelCopyBufferLayoutOwned,
    dst: &TextureInner,
    mip: u32,
    origin: wgpu::Origin3d,
    aspect: wgpu::TextureAspect,
    size: wgpu::Extent3d,
) {
    let needed = texture_copy_bytes_needed(dst.format, layout, size, aspect);
    let data = buffer_snapshot(
        src,
        layout.offset,
        (needed as u64).saturating_sub(layout.offset) + 64,
    );
    write_texture_data_correct(
        dst,
        mip,
        origin,
        aspect,
        &data,
        &TexelCopyBufferLayoutOwned {
            offset: 0,
            ..layout.clone()
        },
        size,
    );
}

fn texture_copy_bytes_needed(
    format: wgpu::TextureFormat,
    layout: &TexelCopyBufferLayoutOwned,
    size: wgpu::Extent3d,
    aspect: wgpu::TextureAspect,
) -> usize {
    let (bw, bh) = format_block_dims(format);
    let block_bytes = plane_layout(format, aspect, 1, 1).block_bytes;
    let block_cols = size.width.div_ceil(bw) as usize;
    let block_rows = size.height.div_ceil(bh) as usize;
    let src_row_bytes = layout
        .bytes_per_row
        .unwrap_or((block_cols * block_bytes) as u32) as usize;
    let rows_per_image = layout.rows_per_image.unwrap_or(block_rows as u32) as usize;
    layout.offset as usize
        + (size.depth_or_array_layers.max(1) as usize).saturating_sub(1)
            * rows_per_image
            * src_row_bytes
        + (block_rows - 1) * src_row_bytes
        + block_cols * block_bytes
}

fn copy_texture_to_buffer(
    src: &TextureInner,
    mip: u32,
    origin: wgpu::Origin3d,
    aspect: wgpu::TextureAspect,
    dst: &BufferInner,
    layout: &TexelCopyBufferLayoutOwned,
    size: wgpu::Extent3d,
) {
    let Some(level) = src.level(mip) else { return };
    let pl = plane_layout(src.format, aspect, level.width, level.height);
    let (bw, bh) = format_block_dims(src.format);
    let block_cols = size.width.div_ceil(bw);
    let block_rows = size.height.div_ceil(bh);
    let dst_row_bytes = layout
        .bytes_per_row
        .unwrap_or(block_cols * pl.block_bytes as u32) as usize;
    let dst_rows_per_image = layout.rows_per_image.unwrap_or(block_rows) as usize;
    let mut out = vec![0u8; texture_copy_bytes_needed(src.format, layout, size, aspect)];
    let data = level.data.lock().unwrap();
    for layer in 0..size.depth_or_array_layers.max(1) {
        let src_layer = origin.z + layer;
        for row in 0..block_rows {
            let src_off = src_layer as usize * pl.storage_layer_stride
                + ((origin.y / bh) + row) as usize * pl.storage_row_bytes
                + (origin.x / bw) as usize * pl.block_bytes
                + pl.offset_in_texel;
            let dst_off = layout.offset as usize
                + (layer as usize * dst_rows_per_image + row as usize) * dst_row_bytes;
            let copy_len = (block_cols as usize) * pl.block_bytes;
            if src_off + copy_len <= data.len() && dst_off + copy_len <= out.len() {
                out[dst_off..dst_off + copy_len]
                    .copy_from_slice(&data[src_off..src_off + copy_len]);
            }
        }
    }
    drop(data);
    buffer_write(dst, 0, &out);
}

fn copy_texture_to_texture(
    src: &TextureInner,
    src_mip: u32,
    src_origin: wgpu::Origin3d,
    src_aspect: wgpu::TextureAspect,
    dst: &TextureInner,
    dst_mip: u32,
    dst_origin: wgpu::Origin3d,
    dst_aspect: wgpu::TextureAspect,
    size: wgpu::Extent3d,
) {
    let (bw, bh) = format_block_dims(src.format);
    let (Some(src_level), Some(dst_level)) = (src.level(src_mip), dst.level(dst_mip)) else {
        return;
    };
    let src_pl = plane_layout(src.format, src_aspect, src_level.width, src_level.height);
    let dst_pl = plane_layout(dst.format, dst_aspect, dst_level.width, dst_level.height);
    let block_cols = size.width.div_ceil(bw);
    let block_rows = size.height.div_ceil(bh);
    let src_data = src_level.data.lock().unwrap().clone();
    let mut dst_data = dst_level.data.lock().unwrap();
    for layer in 0..size.depth_or_array_layers.max(1) {
        for row in 0..block_rows {
            let src_off = (src_origin.z + layer) as usize * src_pl.storage_layer_stride
                + ((src_origin.y / bh) + row) as usize * src_pl.storage_row_bytes
                + (src_origin.x / bw) as usize * src_pl.block_bytes
                + src_pl.offset_in_texel;
            let dst_off = (dst_origin.z + layer) as usize * dst_pl.storage_layer_stride
                + ((dst_origin.y / bh) + row) as usize * dst_pl.storage_row_bytes
                + (dst_origin.x / bw) as usize * dst_pl.block_bytes
                + dst_pl.offset_in_texel;
            let copy_len = (block_cols as usize) * src_pl.block_bytes;
            if src_off + copy_len <= src_data.len() && dst_off + copy_len <= dst_data.len() {
                dst_data[dst_off..dst_off + copy_len]
                    .copy_from_slice(&src_data[src_off..src_off + copy_len]);
            }
        }
    }
}

fn clear_texture_region(tex: &TextureInner, range: &wgpu::ImageSubresourceRange) {
    let mip_count = range.mip_level_count.unwrap_or(
        tex.mip_level_count
            .saturating_sub(range.base_mip_level)
            .max(1),
    );
    let layer_count = range.array_layer_count.unwrap_or_else(|| {
        tex.size
            .depth_or_array_layers
            .saturating_sub(range.base_array_layer)
            .max(1)
    });
    let (bw, bh) = format_block_dims(tex.format);
    for mip in range.base_mip_level..range.base_mip_level + mip_count {
        let Some(level) = tex.level(mip) else {
            continue;
        };
        let pl = plane_layout(tex.format, range.aspect, level.width, level.height);
        let blocks_w = level.width.div_ceil(bw) as usize;
        let blocks_h = level.height.div_ceil(bh) as usize;
        let mut data = level.data.lock().unwrap();
        for layer in range.base_array_layer..range.base_array_layer + layer_count {
            for by in 0..blocks_h {
                for bx in 0..blocks_w {
                    let off = layer as usize * pl.storage_layer_stride
                        + by * pl.storage_row_bytes
                        + bx * pl.block_bytes
                        + pl.offset_in_texel;
                    let end = (off + pl.block_bytes).min(data.len());
                    if off < data.len() {
                        for b in &mut data[off..end] {
                            *b = 0;
                        }
                    }
                }
            }
        }
    }
}

pub fn execute_commands(state: &Arc<DeviceState>, cmds: Vec<Command>) {
    for cmd in cmds {
        match cmd {
            Command::CopyBufferToBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                let data = buffer_snapshot(&src, src_offset, size);
                buffer_write(&dst, dst_offset, &data);
            }
            Command::CopyBufferToTexture {
                src,
                layout,
                dst,
                dst_mip,
                dst_origin,
                aspect,
                size,
            } => {
                copy_buffer_to_texture(&src, &layout, &dst, dst_mip, dst_origin, aspect, size);
            }
            Command::CopyTextureToBuffer {
                src,
                src_mip,
                src_origin,
                aspect,
                dst,
                layout,
                size,
            } => {
                copy_texture_to_buffer(&src, src_mip, src_origin, aspect, &dst, &layout, size);
            }
            Command::CopyTextureToTexture {
                src,
                src_mip,
                src_origin,
                src_aspect,
                dst,
                dst_mip,
                dst_origin,
                dst_aspect,
                size,
            } => {
                copy_texture_to_texture(
                    &src, src_mip, src_origin, src_aspect, &dst, dst_mip, dst_origin, dst_aspect,
                    size,
                );
            }
            Command::ClearTexture { tex, range } => clear_texture_region(&tex, &range),
            Command::ClearBuffer { buf, offset, size } => {
                let n = size.unwrap_or_else(|| buf.size.saturating_sub(offset));
                let zeros = vec![0u8; n as usize];
                buffer_write(&buf, offset, &zeros);
            }
            Command::WriteTimestamp { query_set, index } => {
                write_query_value(&query_set, index, state.elapsed_us());
            }
            Command::ResolveQuerySet {
                query_set,
                destination,
                destination_offset,
            } => {
                let data = query_set.data.lock().unwrap();
                let mut bytes = Vec::with_capacity(data.len() * 8);
                for v in data.iter() {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                buffer_write(&destination, destination_offset, &bytes);
            }
            Command::ComputePass(pass) => execute_compute_pass(state, *pass),
            Command::RenderPass(pass) => execute_render_pass(state, *pass),
        }
    }
}

fn find_entry<'m>(
    module: &'m Module,
    stage: naga::ShaderStage,
    name: &str,
) -> Option<(usize, &'m naga::ir::EntryPoint)> {
    module
        .entry_points
        .iter()
        .enumerate()
        .find(|(_, e)| e.stage == stage && e.name == name)
}

pub(crate) fn build_io(
    module: &Module,
    ty: Handle<naga::ir::Type>,
    binding: Option<&Binding>,
    resolver: &dyn Fn(&Binding) -> Option<Val>,
) -> Val {
    if let Some(b) = binding {
        if let Some(v) = resolver(b) {
            return v;
        }
        return zero_val(module, ty);
    }
    match &module.types[ty].inner {
        naga::ir::TypeInner::Struct { members, .. } => Val::Struct(
            members
                .iter()
                .map(|m| build_io(module, m.ty, m.binding.as_ref(), resolver))
                .collect(),
        ),
        _ => zero_val(module, ty),
    }
}

pub(crate) fn extract_io(
    module: &Module,
    ty: Handle<naga::ir::Type>,
    binding: Option<&Binding>,
    val: Val,
) -> Vec<(Binding, Val)> {
    if let Some(b) = binding {
        return vec![(b.clone(), val)];
    }
    match &module.types[ty].inner {
        naga::ir::TypeInner::Struct { members, .. } => {
            let fields = match &val {
                Val::Struct(f) => f.clone(),
                _ => vec![val],
            };
            members
                .iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    m.binding
                        .as_ref()
                        .map(|b| (b.clone(), fields.get(i).cloned().unwrap_or(Val::U32(0))))
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

pub(crate) fn make_shared(
    module: Arc<Module>,
    pass_groups: &HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    layout: Option<&PipelineLayoutBody>,
    overrides: &HashMap<String, f64>,
    immediates: &[u8],
    atomic_lock: Option<Arc<Mutex<()>>>,
) -> Arc<ExecShared> {
    Arc::new(ExecShared {
        module,
        bindings: Bindings::from_pass(pass_groups, layout),
        overrides: overrides.clone(),
        immediates: Arc::new(Mutex::new(immediates.to_vec())),
        atomic_lock: atomic_lock.unwrap_or_else(|| Arc::new(Mutex::new(()))),
    })
}

fn execute_compute_pass(state: &Arc<DeviceState>, pass: ComputePassState) {
    if let Some((qs, idx)) = &pass.timestamp_begin {
        write_query_value(qs, *idx, state.elapsed_us());
    }
    for (dispatch_idx, dispatch) in pass.dispatches.iter().enumerate() {
        for (ordinal, qs, idx) in &pass.timestamps {
            if *ordinal == dispatch_idx as u32 {
                write_query_value(qs, *idx, state.elapsed_us());
            }
        }
        let (dims, snap) = match dispatch {
            DispatchRec::Workgroups { x, y, z, snap } => ([*x, *y, *z], snap),
            DispatchRec::Indirect {
                buffer,
                offset,
                snap,
            } => {
                let data = buffer_snapshot(buffer, *offset, 12);
                let g = |i: usize| {
                    u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap_or([0; 4]))
                };
                ([g(0), g(1), g(2)], snap)
            }
        };
        let Some(pipeline) = &snap.pipeline else {
            state.note_unsupported("compute dispatch without pipeline");
            continue;
        };
        let Some(module) = pipeline.module.module.clone() else {
            state.note_unsupported(format!(
                "compute shader failed to parse: {:?}",
                pipeline.module.error
            ));
            continue;
        };
        let Some((entry_idx, entry)) =
            find_entry(&module, naga::ShaderStage::Compute, &pipeline.entry_point)
        else {
            state.note_unsupported(format!(
                "compute entry point {} not found",
                pipeline.entry_point
            ));
            continue;
        };
        let shared = make_shared(
            module.clone(),
            &snap.bind_groups,
            Some(&pipeline.layout),
            &pipeline.constants,
            &snap.immediates,
            Some(state.atomic_lock.clone()),
        );
        let mut workgroup_size = entry.workgroup_size;
        if let Some(overrides) = &entry.workgroup_size_overrides {
            let runner = Runner::new(shared.clone());
            for i in 0..3 {
                if let Some(h) = overrides[i] {
                    let v = runner.eval(None, &module.global_expressions, h);
                    workgroup_size[i] = v.as_u64() as u32;
                }
            }
        }
        let (wg_sync, subgroup_sync, needs_threads) = module_barrier_kinds(&module, entry_idx);
        let invocation_count = workgroup_size
            .iter()
            .fold(1usize, |acc, &n| acc.saturating_mul(n.max(1) as usize));
        let threaded = needs_threads && invocation_count <= 1024;
        if needs_threads && invocation_count > 1024 {
            state.note_unsupported(
                "oversized workgroup executes sequentially (barrier results may be incorrect)",
            );
        }
        let [dx, dy, dz] = dims;
        for wz in 0..dz.max(1) {
            for wy in 0..dy.max(1) {
                for wx in 0..dx.max(1) {
                    let wg_map = Runner::fresh_workgroup();
                    let mut invocations: Vec<Vec<Val>> =
                        Vec::with_capacity(invocation_count.min(256));
                    for lz in 0..workgroup_size[2].max(1) {
                        for ly in 0..workgroup_size[1].max(1) {
                            for lx in 0..workgroup_size[0].max(1) {
                                let local_id = [lx, ly, lz];
                                let global_id = [
                                    wx * workgroup_size[0] + lx,
                                    wy * workgroup_size[1] + ly,
                                    wz * workgroup_size[2] + lz,
                                ];
                                let local_idx = (lz * workgroup_size[0] * workgroup_size[1]
                                    + ly * workgroup_size[0]
                                    + lx) as u32;
                                let resolver = |binding: &Binding| -> Option<Val> {
                                    match binding {
                                        Binding::BuiltIn(BuiltIn::GlobalInvocationId) => {
                                            Some(Val::Vec(
                                                global_id.iter().map(|v| Val::U32(*v)).collect(),
                                            ))
                                        }
                                        Binding::BuiltIn(BuiltIn::LocalInvocationId) => {
                                            Some(Val::Vec(
                                                local_id.iter().map(|v| Val::U32(*v)).collect(),
                                            ))
                                        }
                                        Binding::BuiltIn(BuiltIn::LocalInvocationIndex) => {
                                            Some(Val::U32(local_idx))
                                        }
                                        Binding::BuiltIn(BuiltIn::WorkGroupId) => Some(Val::Vec(
                                            [wx, wy, wz].iter().map(|v| Val::U32(*v)).collect(),
                                        )),
                                        Binding::BuiltIn(BuiltIn::NumWorkGroups) => Some(Val::Vec(
                                            [dx, dy, dz].iter().map(|v| Val::U32(*v)).collect(),
                                        )),
                                        Binding::BuiltIn(BuiltIn::WorkGroupSize) => Some(Val::Vec(
                                            workgroup_size.iter().map(|v| Val::U32(*v)).collect(),
                                        )),
                                        Binding::BuiltIn(BuiltIn::SubgroupSize) => {
                                            Some(Val::U32(32))
                                        }
                                        Binding::BuiltIn(BuiltIn::SubgroupInvocationId) => {
                                            Some(Val::U32(local_idx % 32))
                                        }
                                        Binding::BuiltIn(BuiltIn::SubgroupId) => {
                                            Some(Val::U32(local_idx / 32))
                                        }
                                        Binding::BuiltIn(BuiltIn::NumSubgroups) => {
                                            Some(Val::U32(invocation_count.div_ceil(32) as u32))
                                        }
                                        _ => None,
                                    }
                                };
                                let args: Vec<Val> = entry
                                    .function
                                    .arguments
                                    .iter()
                                    .map(|a| build_io(&module, a.ty, a.binding.as_ref(), &resolver))
                                    .collect();
                                invocations.push(args);
                            }
                        }
                    }
                    if threaded && invocation_count > 1 {
                        let wg_barrier = wg_sync.then(|| WorkgroupBarrier::new(invocation_count));
                        let subgroup_barriers: Vec<Arc<WorkgroupBarrier>> = if subgroup_sync {
                            (0..invocation_count.div_ceil(32))
                                .map(|i| WorkgroupBarrier::new((invocation_count - i * 32).min(32)))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let subgroup_exchanges: Vec<Arc<SubgroupExchange>> = if subgroup_sync {
                            (0..invocation_count.div_ceil(32))
                                .map(|i| SubgroupExchange::new((invocation_count - i * 32).min(32)))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let mut jobs: Vec<Box<dyn FnOnce() + Send>> =
                            Vec::with_capacity(invocations.len());
                        for (idx, args) in invocations.into_iter().enumerate() {
                            let module = module.clone();
                            let shared = shared.clone();
                            let wg_map = wg_map.clone();
                            let wg_barrier = wg_barrier.clone();
                            let subgroup_barrier =
                                subgroup_sync.then(|| subgroup_barriers[idx / 32].clone());
                            let subgroup_exchange =
                                subgroup_sync.then(|| subgroup_exchanges[idx / 32].clone());
                            let subgroup_lane = idx % 32;
                            let subgroup_size = (invocation_count - (idx / 32) * 32).min(32);
                            let mut wg_guard = wg_barrier.as_ref().map(|b| b.participant());
                            let mut subgroup_guard =
                                subgroup_barrier.as_ref().map(|b| b.participant());
                            jobs.push(Box::new(move || {
                                let mut runner = Runner::with_workgroup(shared, wg_map);
                                runner.barrier = wg_barrier;
                                runner.subgroup_barrier = subgroup_barrier;
                                runner.subgroup_exchange = subgroup_exchange;
                                runner.subgroup_lane = subgroup_lane;
                                runner.subgroup_size = subgroup_size;
                                runner.concurrent = true;
                                let entry = &module.entry_points[entry_idx];
                                let result =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        runner.run_entry_idx(entry, entry_idx, args)
                                    }));
                                if let Err(payload) = result {
                                    if let Some(g) = wg_guard.as_mut() {
                                        g.abort();
                                    }
                                    if let Some(g) = subgroup_guard.as_mut() {
                                        g.abort();
                                    }
                                    std::panic::resume_unwind(payload);
                                }
                            }));
                        }
                        state.compute_pool.run_batch(jobs);
                    } else {
                        for args in invocations {
                            let mut runner = Runner::with_workgroup(shared.clone(), wg_map.clone());
                            runner.subgroup_lane = 0;
                            runner.subgroup_size = invocation_count.min(32);
                            let _ = runner.run_entry_idx(entry, entry_idx, args);
                        }
                    }
                }
            }
        }
    }
    for (ordinal, qs, idx) in &pass.timestamps {
        if *ordinal as usize >= pass.dispatches.len() {
            write_query_value(qs, *idx, state.elapsed_us());
        }
    }
    if let Some((qs, idx)) = &pass.timestamp_end {
        write_query_value(qs, *idx, state.elapsed_us());
    }
    let _ = &pass.pipeline;
}

fn module_barrier_kinds(module: &Module, entry_idx: usize) -> (bool, bool, bool) {
    fn block_kinds(
        block: &naga::ir::Block,
        any: &mut bool,
        wg_sync: &mut bool,
        subgroup_sync: &mut bool,
        has_atomic: &mut bool,
    ) {
        const SYNC: naga::ir::Barrier = naga::ir::Barrier::WORK_GROUP
            .union(naga::ir::Barrier::STORAGE)
            .union(naga::ir::Barrier::TEXTURE);
        for s in block.iter() {
            match s {
                naga::ir::Statement::ControlBarrier(flags) => {
                    *any = true;
                    if flags.intersects(SYNC) {
                        *wg_sync = true;
                    } else if flags.contains(naga::ir::Barrier::SUB_GROUP) {
                        *subgroup_sync = true;
                    }
                }
                naga::ir::Statement::MemoryBarrier(_) => {
                    *any = true;
                }
                naga::ir::Statement::Atomic { .. } | naga::ir::Statement::ImageAtomic { .. } => {
                    *has_atomic = true;
                }
                naga::ir::Statement::SubgroupBallot { .. }
                | naga::ir::Statement::SubgroupGather { .. }
                | naga::ir::Statement::SubgroupCollectiveOperation { .. } => {
                    *any = true;
                    *subgroup_sync = true;
                }
                naga::ir::Statement::Block(b) => {
                    block_kinds(b, any, wg_sync, subgroup_sync, has_atomic)
                }
                naga::ir::Statement::If { accept, reject, .. } => {
                    block_kinds(accept, any, wg_sync, subgroup_sync, has_atomic);
                    block_kinds(reject, any, wg_sync, subgroup_sync, has_atomic);
                }
                naga::ir::Statement::Loop {
                    body, continuing, ..
                } => {
                    block_kinds(body, any, wg_sync, subgroup_sync, has_atomic);
                    block_kinds(continuing, any, wg_sync, subgroup_sync, has_atomic);
                }
                naga::ir::Statement::Switch { cases, .. } => {
                    for c in cases {
                        block_kinds(&c.body, any, wg_sync, subgroup_sync, has_atomic);
                    }
                }
                _ => {}
            }
        }
    }
    fn collect_calls(
        block: &naga::ir::Block,
        out: &mut Vec<usize>,
        seen: &mut std::collections::HashSet<usize>,
    ) {
        for s in block.iter() {
            match s {
                naga::ir::Statement::Call { function, .. } => {
                    if seen.insert(function.index()) {
                        out.push(function.index());
                    }
                }
                naga::ir::Statement::Block(b) => collect_calls(b, out, seen),
                naga::ir::Statement::If { accept, reject, .. } => {
                    collect_calls(accept, out, seen);
                    collect_calls(reject, out, seen);
                }
                naga::ir::Statement::Loop {
                    body, continuing, ..
                } => {
                    collect_calls(body, out, seen);
                    collect_calls(continuing, out, seen);
                }
                naga::ir::Statement::Switch { cases, .. } => {
                    for c in cases {
                        collect_calls(&c.body, out, seen);
                    }
                }
                _ => {}
            }
        }
    }
    let mut any = false;
    let mut wg_sync = false;
    let mut subgroup_sync = false;
    let mut has_atomic = false;
    let Some(entry) = module.entry_points.get(entry_idx) else {
        return (false, false, false);
    };
    let mut reachable: Vec<usize> = Vec::new();
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
    collect_calls(&entry.function.body, &mut reachable, &mut seen);
    block_kinds(
        &entry.function.body,
        &mut any,
        &mut wg_sync,
        &mut subgroup_sync,
        &mut has_atomic,
    );
    let mut reach_i = 0;
    while reach_i < reachable.len() {
        let idx = reachable[reach_i];
        reach_i += 1;
        if let Some((_, f)) = module.functions.iter().find(|(h, _)| h.index() == idx) {
            let mut nested: Vec<usize> = Vec::new();
            collect_calls(&f.body, &mut nested, &mut seen);
            reachable.extend(nested);
            block_kinds(
                &f.body,
                &mut any,
                &mut wg_sync,
                &mut subgroup_sync,
                &mut has_atomic,
            );
        }
    }
    fn type_has_atomic(module: &Module, ty: naga::Handle<naga::ir::Type>) -> bool {
        match &module.types[ty].inner {
            naga::ir::TypeInner::Atomic(_) => true,
            naga::ir::TypeInner::Pointer { base, .. } => type_has_atomic(module, *base),
            naga::ir::TypeInner::Array { base, .. } => type_has_atomic(module, *base),
            naga::ir::TypeInner::Struct { members, .. } => {
                members.iter().any(|m| type_has_atomic(module, m.ty))
            }
            naga::ir::TypeInner::Vector { .. } | naga::ir::TypeInner::Matrix { .. } => false,
            _ => false,
        }
    }
    if !has_atomic {
        let mut scan_arena = |arena: &Arena<naga::ir::Expression>| {
            for (_, e) in arena.iter() {
                if let naga::ir::Expression::GlobalVariable(g) = e {
                    let pointee =
                        crate::interp::pointee_handle(module, module.global_variables[*g].ty);
                    if type_has_atomic(module, pointee) {
                        has_atomic = true;
                    }
                }
            }
        };
        scan_arena(&entry.function.expressions);
        for idx in &reachable {
            if let Some((_, f)) = module.functions.iter().find(|(h, _)| h.index() == *idx) {
                scan_arena(&f.expressions);
            }
        }
    }
    (wg_sync, subgroup_sync, any || has_atomic)
}

pub(crate) fn module_has_derivative(module: &Module) -> bool {
    let mut found = false;
    let mut scan = |arena: &Arena<naga::ir::Expression>| {
        for (_, e) in arena.iter() {
            match e {
                naga::ir::Expression::Derivative { .. } => found = true,
                naga::ir::Expression::ImageSample { level, .. } => {
                    if matches!(
                        level,
                        naga::ir::SampleLevel::Auto
                            | naga::ir::SampleLevel::Bias(_)
                            | naga::ir::SampleLevel::Gradient { .. }
                    ) {
                        found = true;
                    }
                }
                _ => {}
            }
        }
    };
    scan(&module.global_expressions);
    for (_, f) in module.functions.iter() {
        scan(&f.expressions);
    }
    for e in &module.entry_points {
        scan(&e.function.expressions);
    }
    found
}

#[derive(Clone)]
pub(crate) struct ClipVert {
    pub(crate) pos: [f32; 4],
    pub(crate) varyings: Arc<Vec<(u32, Val)>>,
}

pub(crate) fn empty_varyings() -> Arc<Vec<(u32, Val)>> {
    static EMPTY: std::sync::OnceLock<Arc<Vec<(u32, Val)>>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(|| Arc::new(Vec::new())).clone()
}

impl ClipVert {
    pub(crate) fn varying_get(&self, location: u32) -> Option<&Val> {
        self.varyings
            .iter()
            .find(|(l, _)| *l == location)
            .map(|(_, v)| v)
    }
}

fn lerp_val(a: &Val, b: &Val, t: f32) -> Val {
    lerp_rec(a, b, t)
}

fn lerp_rec(a: &Val, b: &Val, t: f32) -> Val {
    match (a, b) {
        (Val::F32(x), Val::F32(y)) => Val::F32(x + (y - x) * t),
        (Val::F64(x), Val::F64(y)) => Val::F64(*x + (*y - *x) * t as f64),
        (Val::Vec(x), Val::Vec(y)) => Val::Vec(
            x.iter()
                .zip(y.iter())
                .map(|(p, q)| lerp_rec(p, q, t))
                .collect(),
        ),
        (
            Val::Mat {
                cols,
                rows,
                elems: x,
            },
            Val::Mat { elems: y, .. },
        ) => Val::Mat {
            cols: *cols,
            rows: *rows,
            elems: x
                .iter()
                .zip(y.iter())
                .map(|(p, q)| lerp_rec(p, q, t))
                .collect(),
        },
        (Val::Arr(x), Val::Arr(y)) => Val::Arr(
            x.iter()
                .zip(y.iter())
                .map(|(p, q)| lerp_rec(p, q, t))
                .collect(),
        ),
        (Val::Struct(x), Val::Struct(y)) => Val::Struct(
            x.iter()
                .zip(y.iter())
                .map(|(p, q)| lerp_rec(p, q, t))
                .collect(),
        ),
        _ => a.clone(),
    }
}

pub(crate) fn interp3(
    a: &Val,
    b: &Val,
    c: &Val,
    bary: [f32; 3],
    inv_w: [f32; 3],
    perspective: bool,
) -> Val {
    match (a, b, c) {
        (Val::F32(x), Val::F32(y), Val::F32(z)) => {
            if perspective {
                let den = bary[0] * inv_w[0] + bary[1] * inv_w[1] + bary[2] * inv_w[2];
                let num = bary[0] * x * inv_w[0] + bary[1] * y * inv_w[1] + bary[2] * z * inv_w[2];
                Val::F32(if den != 0.0 { num / den } else { 0.0 })
            } else {
                Val::F32(bary[0] * x + bary[1] * y + bary[2] * z)
            }
        }
        (Val::F64(x), Val::F64(y), Val::F64(z)) => {
            match interp3(
                &Val::F32(*x as f32),
                &Val::F32(*y as f32),
                &Val::F32(*z as f32),
                bary,
                inv_w,
                perspective,
            ) {
                Val::F32(v) => Val::F64(v as f64),
                other => other,
            }
        }
        (Val::Vec(x), Val::Vec(y), Val::Vec(z)) => Val::Vec(
            x.iter()
                .zip(y.iter())
                .zip(z.iter())
                .map(|((p, q), r)| interp3(p, q, r, bary, inv_w, perspective))
                .collect(),
        ),
        (
            Val::Mat {
                cols,
                rows,
                elems: x,
            },
            Val::Mat { elems: y, .. },
            Val::Mat { elems: z, .. },
        ) => Val::Mat {
            cols: *cols,
            rows: *rows,
            elems: x
                .iter()
                .zip(y.iter())
                .zip(z.iter())
                .map(|((p, q), r)| interp3(p, q, r, bary, inv_w, perspective))
                .collect(),
        },
        (Val::Arr(x), Val::Arr(y), Val::Arr(z)) => Val::Arr(
            x.iter()
                .zip(y.iter())
                .zip(z.iter())
                .map(|((p, q), r)| interp3(p, q, r, bary, inv_w, perspective))
                .collect(),
        ),
        (Val::Struct(x), Val::Struct(y), Val::Struct(z)) => Val::Struct(
            x.iter()
                .zip(y.iter())
                .zip(z.iter())
                .map(|((p, q), r)| interp3(p, q, r, bary, inv_w, perspective))
                .collect(),
        ),
        _ => a.clone(),
    }
}

fn plane_dist(v: &ClipVert, plane: usize) -> f32 {
    let [x, y, z, w] = v.pos;
    match plane {
        0 => x + w,
        1 => w - x,
        2 => y + w,
        3 => w - y,
        4 => z + w,
        _ => w - z,
    }
}

fn clip_polygon(
    poly: Vec<ClipVert>,
    unclipped_depth: bool,
    lerp_fn: &dyn Fn(&ClipVert, &ClipVert, f32) -> ClipVert,
) -> Vec<ClipVert> {
    let mut current = poly;
    let last_plane = if unclipped_depth { 4 } else { 6 };
    for plane in 0..last_plane {
        if current.is_empty() {
            break;
        }
        let mut out: Vec<ClipVert> = Vec::new();
        let n = current.len();
        for i in 0..n {
            let cur = &current[i];
            let prev = &current[(i + n - 1) % n];
            let d_cur = plane_dist(cur, plane);
            let d_prev = plane_dist(prev, plane);
            let cur_in = d_cur >= 0.0;
            let prev_in = d_prev >= 0.0;
            if cur_in != prev_in {
                let t = d_prev / (d_prev - d_cur);
                out.push(lerp_fn(prev, cur, t));
            }
            if cur_in {
                out.push(cur.clone());
            }
        }
        current = out;
    }
    current
}

fn lerp_clip(a: &ClipVert, b: &ClipVert, t: f32) -> ClipVert {
    ClipVert {
        pos: [
            a.pos[0] + (b.pos[0] - a.pos[0]) * t,
            a.pos[1] + (b.pos[1] - a.pos[1]) * t,
            a.pos[2] + (b.pos[2] - a.pos[2]) * t,
            a.pos[3] + (b.pos[3] - a.pos[3]) * t,
        ],
        varyings: Arc::new(
            a.varyings
                .iter()
                .map(|(k, v)| (*k, lerp_val(v, b.varying_get(*k).unwrap_or(v), t)))
                .collect(),
        ),
    }
}

fn decode_vertex_attr(format: wgpu::VertexFormat, bytes: &[u8]) -> Val {
    use wgpu::VertexFormat::*;
    let f32v = |off: usize| {
        if off + 4 <= bytes.len() {
            f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        } else {
            0.0
        }
    };
    let u32v = |off: usize| {
        if off + 4 <= bytes.len() {
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        } else {
            0
        }
    };
    let i32v = |off: usize| u32v(off) as i32;
    match format {
        Float32 => Val::F32(f32v(0)),
        Float32x2 => Val::Vec(vec![Val::F32(f32v(0)), Val::F32(f32v(4))]),
        Float32x3 => Val::Vec(vec![
            Val::F32(f32v(0)),
            Val::F32(f32v(4)),
            Val::F32(f32v(8)),
        ]),
        Float32x4 => Val::Vec(vec![
            Val::F32(f32v(0)),
            Val::F32(f32v(4)),
            Val::F32(f32v(8)),
            Val::F32(f32v(12)),
        ]),
        Sint8x2 => Val::Vec(
            (0..2)
                .map(|i| Val::I32(bytes.get(i).copied().unwrap_or(0) as i8 as i32))
                .collect(),
        ),
        Sint8x4 => Val::Vec(
            (0..4)
                .map(|i| Val::I32(bytes.get(i).copied().unwrap_or(0) as i8 as i32))
                .collect(),
        ),
        Sint16x2 => Val::Vec(
            (0..2)
                .map(|i| {
                    Val::I32(i16::from_le_bytes([
                        bytes.get(i * 2).copied().unwrap_or(0),
                        bytes.get(i * 2 + 1).copied().unwrap_or(0),
                    ]) as i32)
                })
                .collect(),
        ),
        Sint16x4 => Val::Vec(
            (0..4)
                .map(|i| {
                    Val::I32(i16::from_le_bytes([
                        bytes.get(i * 2).copied().unwrap_or(0),
                        bytes.get(i * 2 + 1).copied().unwrap_or(0),
                    ]) as i32)
                })
                .collect(),
        ),
        Sint32 => Val::I32(i32v(0)),
        Sint32x2 => Val::Vec(vec![Val::I32(i32v(0)), Val::I32(i32v(4))]),
        Sint32x3 => Val::Vec(vec![
            Val::I32(i32v(0)),
            Val::I32(i32v(4)),
            Val::I32(i32v(8)),
        ]),
        Sint32x4 => Val::Vec(vec![
            Val::I32(i32v(0)),
            Val::I32(i32v(4)),
            Val::I32(i32v(8)),
            Val::I32(i32v(12)),
        ]),
        Uint8x2 => Val::Vec(
            (0..2)
                .map(|i| Val::U32(bytes.get(i).copied().unwrap_or(0) as u32))
                .collect(),
        ),
        Uint8x4 => Val::Vec(
            (0..4)
                .map(|i| Val::U32(bytes.get(i).copied().unwrap_or(0) as u32))
                .collect(),
        ),
        Uint16x2 => Val::Vec(
            (0..2)
                .map(|i| {
                    Val::U32(u16::from_le_bytes([
                        bytes.get(i * 2).copied().unwrap_or(0),
                        bytes.get(i * 2 + 1).copied().unwrap_or(0),
                    ]) as u32)
                })
                .collect(),
        ),
        Uint16x4 => Val::Vec(
            (0..4)
                .map(|i| {
                    Val::U32(u16::from_le_bytes([
                        bytes.get(i * 2).copied().unwrap_or(0),
                        bytes.get(i * 2 + 1).copied().unwrap_or(0),
                    ]) as u32)
                })
                .collect(),
        ),
        Uint32 => Val::U32(u32v(0)),
        Uint32x2 => Val::Vec(vec![Val::U32(u32v(0)), Val::U32(u32v(4))]),
        Uint32x3 => Val::Vec(vec![
            Val::U32(u32v(0)),
            Val::U32(u32v(4)),
            Val::U32(u32v(8)),
        ]),
        Uint32x4 => Val::Vec(vec![
            Val::U32(u32v(0)),
            Val::U32(u32v(4)),
            Val::U32(u32v(8)),
            Val::U32(u32v(12)),
        ]),
        Unorm8x2 => Val::Vec(
            (0..2)
                .map(|i| Val::F32(bytes.get(i).copied().unwrap_or(0) as f32 / 255.0))
                .collect(),
        ),
        Unorm8x4 => Val::Vec(
            (0..4)
                .map(|i| Val::F32(bytes.get(i).copied().unwrap_or(0) as f32 / 255.0))
                .collect(),
        ),
        Unorm16x2 => Val::Vec(
            (0..2)
                .map(|i| {
                    Val::F32(
                        u16::from_le_bytes([
                            bytes.get(i * 2).copied().unwrap_or(0),
                            bytes.get(i * 2 + 1).copied().unwrap_or(0),
                        ]) as f32
                            / 65535.0,
                    )
                })
                .collect(),
        ),
        Unorm16x4 => Val::Vec(
            (0..4)
                .map(|i| {
                    Val::F32(
                        u16::from_le_bytes([
                            bytes.get(i * 2).copied().unwrap_or(0),
                            bytes.get(i * 2 + 1).copied().unwrap_or(0),
                        ]) as f32
                            / 65535.0,
                    )
                })
                .collect(),
        ),
        Snorm8x2 => Val::Vec(
            (0..2)
                .map(|i| Val::F32(bytes.get(i).copied().unwrap_or(0) as i8 as f32 / 127.0))
                .collect(),
        ),
        Snorm8x4 => Val::Vec(
            (0..4)
                .map(|i| Val::F32(bytes.get(i).copied().unwrap_or(0) as i8 as f32 / 127.0))
                .collect(),
        ),
        Snorm16x2 => Val::Vec(
            (0..2)
                .map(|i| {
                    Val::F32(
                        i16::from_le_bytes([
                            bytes.get(i * 2).copied().unwrap_or(0),
                            bytes.get(i * 2 + 1).copied().unwrap_or(0),
                        ]) as f32
                            / 32767.0,
                    )
                })
                .collect(),
        ),
        Snorm16x4 => Val::Vec(
            (0..4)
                .map(|i| {
                    Val::F32(
                        i16::from_le_bytes([
                            bytes.get(i * 2).copied().unwrap_or(0),
                            bytes.get(i * 2 + 1).copied().unwrap_or(0),
                        ]) as f32
                            / 32767.0,
                    )
                })
                .collect(),
        ),
        Float16x2 => Val::Vec(
            (0..2)
                .map(|i| {
                    Val::F32(crate::interp::half_to_f32(u16::from_le_bytes([
                        bytes.get(i * 2).copied().unwrap_or(0),
                        bytes.get(i * 2 + 1).copied().unwrap_or(0),
                    ])))
                })
                .collect(),
        ),
        Float16x4 => Val::Vec(
            (0..4)
                .map(|i| {
                    Val::F32(crate::interp::half_to_f32(u16::from_le_bytes([
                        bytes.get(i * 2).copied().unwrap_or(0),
                        bytes.get(i * 2 + 1).copied().unwrap_or(0),
                    ])))
                })
                .collect(),
        ),
        Unorm10_10_10_2 => {
            let v = u32v(0);
            Val::Vec(vec![
                Val::F32(((v & 0x3ff) as f32) / 1023.0),
                Val::F32((((v >> 10) & 0x3ff) as f32) / 1023.0),
                Val::F32((((v >> 20) & 0x3ff) as f32) / 1023.0),
                Val::F32((((v >> 30) & 0x3) as f32) / 3.0),
            ])
        }
        _ => {
            log::warn!("recwgpu: unsupported vertex format {format:?}, decoding as float zeros");
            Val::Vec(vec![Val::F32(0.0); 4])
        }
    }
}

fn read_u32(buf: &BufferInner, offset: u64) -> u32 {
    let data = buffer_snapshot(buf, offset, 4);
    u32::from_le_bytes(data[..4].try_into().unwrap_or([0; 4]))
}

fn expand_draws(pass: &RenderPassState) -> Vec<(DrawSnapshot, Draw)> {
    let mut out = Vec::new();
    for pd in &pass.draws {
        match pd {
            PassDraw::Own(sd) => out.push((sd.snap.clone(), sd.draw.clone())),
            PassDraw::Bundle(bundle, bits) => {
                for sd in &bundle.draws {
                    let mut snap = sd.snap.clone();
                    snap.bits = *bits;
                    out.push((snap, sd.draw.clone()));
                }
            }
        }
    }
    out
}

fn expand_indirect(state: &Arc<DeviceState>, snap: &DrawSnapshot, draw: &Draw) -> Vec<Draw> {
    match draw {
        Draw::DrawIndirect {
            buffer,
            offset,
            indexed,
        } => {
            let stride = if *indexed { 5 } else { 4 };
            let data = buffer_snapshot(buffer, *offset, stride * 4);
            let g =
                |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap_or([0; 4]));
            if *indexed {
                // DrawIndexedIndirectArgs: indexCount, instanceCount, firstIndex, baseVertex, firstInstance
                vec![Draw::DrawIndexed {
                    indices: g(2)..g(2) + g(0),
                    base_vertex: g(3) as i32,
                    instances: g(4)..g(4) + g(1),
                }]
            } else {
                vec![Draw::Draw {
                    vertices: g(2)..g(2) + g(0),
                    instances: g(3)..g(3) + g(1),
                }]
            }
        }
        Draw::MultiDrawIndirect {
            buffer,
            offset,
            count,
            indexed,
            count_buffer,
            max_count,
        } => {
            let stride = if *indexed { 20usize } else { 16usize };
            let n = if let Some((cb, coff)) = count_buffer {
                (read_u32(cb, *coff) as usize).min(*max_count as usize)
            } else {
                *count as usize
            };
            let mut out = Vec::new();
            for i in 0..n {
                let off = offset + (i * stride) as u64;
                out.extend(expand_indirect(
                    state,
                    snap,
                    &Draw::DrawIndirect {
                        buffer: buffer.clone(),
                        offset: off,
                        indexed: *indexed,
                    },
                ));
            }
            out
        }
        other => vec![other.clone()],
    }
}

pub(crate) struct TargetInfo {
    pub(crate) view: Arc<TextureViewInner>,
    pub(crate) tex: Arc<TextureInner>,
    pub(crate) mip: u32,
    pub(crate) layer: u32,
}

struct FragOut {
    colors: HashMap<u32, [f32; 4]>,
    second_sources: HashMap<u32, [f32; 4]>,
    frag_depth: Option<f32>,
}

pub(crate) fn val_to_vec4(v: &Val) -> [f32; 4] {
    let e = v.flat_scalars();
    let mut out = [0.0f32, 0.0, 0.0, 1.0];
    for (i, x) in e.iter().enumerate().take(4) {
        out[i] = x.as_f32();
    }
    out
}

pub(crate) struct DrawCtx {
    pub(crate) pipeline: Arc<RenderPipelineBody>,
    pub(crate) module: Arc<Module>,
    pub(crate) bind_groups: HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    pub(crate) immediates: Vec<u8>,
    pub(crate) viewport: (f32, f32, f32, f32, f32, f32),
    pub(crate) scissor: (u32, u32, u32, u32),
    pub(crate) blend_constant: wgpu::Color,
    pub(crate) stencil_reference: u32,
    pub(crate) frag: FragPlan,
}

#[derive(Default)]
pub(crate) struct FragPlan {
    pub(crate) shared: Option<Arc<ExecShared>>,
    pub(crate) entry: Option<(usize, Arc<naga::ir::EntryPoint>)>,
    pub(crate) failed: bool,
    pub(crate) interp: Vec<(u32, Option<Interpolation>)>,
    pub(crate) capture_keys: Option<Arc<std::collections::HashSet<CaptureKey>>>,
    pub(crate) tile_ok: bool,
    pub(crate) has_deriv: bool,
    pub(crate) solid: bool,
    pub(crate) probe_span: bool,
    pub(crate) interval_ok: bool,
    pub(crate) jit: Option<Arc<crate::jit::CompiledEntry>>,
    pub(crate) batch_jit: Option<Arc<crate::jit::CompiledEntry>>,
    pub(crate) handle_ptrs: Vec<usize>,
    pub(crate) storage_ptrs: Vec<usize>,
    pub(crate) uniform_snapshot: (usize, Vec<u64>),
    pub(crate) packet_ops: Vec<PacketOp>,
    pub(crate) builtin_used: u16,
    pub(crate) capture_locations: Vec<u32>,
    pub(crate) probe_no_deriv: bool,
    pub(crate) shape_kind: u8,
    pub(crate) ndc_to_px: [f32; 2],
    pub(crate) stops_view: Option<Arc<crate::types::TextureViewInner>>,
    pub(crate) glyph_view: Option<Arc<crate::types::TextureViewInner>>,
    pub(crate) glyph_sampler: Option<Arc<crate::types::SamplerInner>>,
}

#[derive(Clone, Copy)]
pub(crate) enum BuiltinSlot {
    Pos,
    Front,
    Prim,
    Zero,
    Mask,
    BaryPersp,
    BaryPlain,
    Point,
    LocalId,
    LocalIdx,
}

#[derive(Clone, Copy)]
pub(crate) enum PacketOp {
    Varying {
        location: u32,
        perspective: bool,
        flat_interp: bool,
        lanes: usize,
    },
    Builtin(BuiltinSlot),
    Skip(usize),
}

fn build_packet_ops(
    module: &Module,
    ty: naga::Handle<naga::ir::Type>,
    jt: &crate::jit::JType,
    binding: Option<&Binding>,
    interp: &[(u32, Option<Interpolation>)],
    ops: &mut Vec<PacketOp>,
) {
    if let Some(b) = binding {
        match b {
            Binding::Location { location, .. } => {
                let interpolation = interp_at(interp, *location);
                ops.push(PacketOp::Varying {
                    location: *location,
                    perspective: !matches!(interpolation, Some(Interpolation::Linear)),
                    flat_interp: matches!(interpolation, Some(Interpolation::Flat)),
                    lanes: jt.lane_count(),
                });
            }
            Binding::BuiltIn(builtin) => {
                let slot = match builtin {
                    BuiltIn::Position { .. } => Some(BuiltinSlot::Pos),
                    BuiltIn::FrontFacing => Some(BuiltinSlot::Front),
                    BuiltIn::PrimitiveIndex => Some(BuiltinSlot::Prim),
                    BuiltIn::SampleIndex | BuiltIn::ViewIndex => Some(BuiltinSlot::Zero),
                    BuiltIn::SampleMask => Some(BuiltinSlot::Mask),
                    BuiltIn::Barycentric { perspective } => Some(if *perspective {
                        BuiltinSlot::BaryPersp
                    } else {
                        BuiltinSlot::BaryPlain
                    }),
                    BuiltIn::PointCoord => Some(BuiltinSlot::Point),
                    BuiltIn::LocalInvocationId => Some(BuiltinSlot::LocalId),
                    BuiltIn::LocalInvocationIndex => Some(BuiltinSlot::LocalIdx),
                    _ => None,
                };
                match slot {
                    Some(s) => ops.push(PacketOp::Builtin(s)),
                    None => ops.push(PacketOp::Skip(jt.lane_count())),
                }
            }
            _ => ops.push(PacketOp::Skip(jt.lane_count())),
        }
        return;
    }
    if let naga::ir::TypeInner::Struct { members, .. } = &module.types[ty].inner {
        if let crate::jit::JType::Struct(jmembers) = jt {
            if jmembers.len() == members.len() {
                for (m, jm) in members.iter().zip(jmembers.iter()) {
                    build_packet_ops(module, m.ty, jm, m.binding.as_ref(), interp, ops);
                }
                return;
            }
        }
    }
    ops.push(PacketOp::Skip(jt.lane_count()));
}

pub(crate) enum PrimKind {
    Point(ScreenVert),
    Line(ScreenVert, ScreenVert),
    Tri([ScreenVert; 3], bool),
}

pub(crate) struct CollectedPrim {
    pub(crate) ctx: Arc<DrawCtx>,
    pub(crate) kind: PrimKind,
    pub(crate) prim_index: u32,
    pub(crate) draw_ordinal: u32,
    pub(crate) y0: i32,
    pub(crate) y1: i32,
}

fn execute_render_pass(state: &Arc<DeviceState>, pass: RenderPassState) {
    if let Some((qs, idx)) = &pass.desc.timestamp_begin {
        write_query_value(qs, *idx, state.elapsed_us());
    }
    let mut targets: Vec<Option<TargetInfo>> = Vec::new();
    for att in &pass.desc.color_attachments {
        targets.push(att.as_ref().map(|a| TargetInfo {
            view: a.view.clone(),
            tex: a.view.texture.clone(),
            mip: a.view.base_mip_level,
            layer: a.view.base_array_layer,
        }));
    }
    let depth_target = pass
        .desc
        .depth_stencil_attachment
        .as_ref()
        .map(|a| TargetInfo {
            view: a.view.clone(),
            tex: a.view.texture.clone(),
            mip: a.view.base_mip_level,
            layer: a.view.base_array_layer,
        });

    if let Some(ds) = &pass.desc.depth_stencil_attachment {
        if let Some(dt) = &depth_target {
            apply_depth_load(state, dt, ds);
        }
    }
    for (i, att) in pass.desc.color_attachments.iter().enumerate() {
        if let Some(att) = att {
            if i < targets.len() {
                if let Some(t) = &targets[i] {
                    apply_color_load(t, att);
                }
            }
        }
    }

    let full_dims = targets
        .iter()
        .flatten()
        .next()
        .map(|t| t.tex.level_dims(t.mip))
        .or_else(|| depth_target.as_ref().map(|t| t.tex.level_dims(t.mip)))
        .map(|(w, h, _)| (w, h))
        .unwrap_or((1, 1));

    let occlusion_counter = Arc::new(AtomicU64::new(0));
    let expanded = expand_draws(&pass);
    let mut collected: Vec<CollectedPrim> = Vec::new();
    let mut draw_ordinal: u32 = 0;
    let collect_one = |state: &Arc<DeviceState>, snap: &DrawSnapshot, draw: &Draw, out: &mut Vec<CollectedPrim>| {
        for cd in expand_indirect(state, snap, draw) {
            collect_draw(state, snap, &cd, full_dims, 0, out);
        }
    };
    match state.pool.as_ref() {
        Some(pool) if expanded.len() >= 8 => {
            use rayon::prelude::*;
            let chunks: Vec<Vec<CollectedPrim>> = pool.install(|| {
                expanded
                    .par_iter()
                    .map(|(snap, draw)| {
                        let mut out = Vec::new();
                        collect_one(state, snap, draw, &mut out);
                        out
                    })
                    .collect()
            });
            for chunk in chunks {
                for prim in chunk {
                    for (ordinal, qs, idx) in &pass.timestamps {
                        if *ordinal == draw_ordinal {
                            write_query_value(qs, *idx, state.elapsed_us());
                        }
                    }
                    collected.push(CollectedPrim { draw_ordinal, ..prim });
                    draw_ordinal += 1;
                }
            }
        }
        _ => {
            for (snap, draw) in &expanded {
                for cd in expand_indirect(state, snap, draw) {
                    for (ordinal, qs, idx) in &pass.timestamps {
                        if *ordinal == draw_ordinal {
                            write_query_value(qs, *idx, state.elapsed_us());
                        }
                    }
                    collect_draw(state, snap, &cd, full_dims, draw_ordinal, &mut collected);
                    draw_ordinal += 1;
                }
            }
        }
    }
    for (ordinal, qs, idx) in &pass.timestamps {
        if *ordinal >= draw_ordinal {
            write_query_value(qs, *idx, state.elapsed_us());
        }
    }
    struct SegCounter {
        counter: Arc<AtomicU64>,
        query: Arc<QuerySetBody>,
        index: u32,
    }
    let mut seg_counters: Vec<SegCounter> = pass
        .occlusion_segments
        .iter()
        .map(|s| SegCounter {
            counter: Arc::new(AtomicU64::new(0)),
            query: s.query.clone(),
            index: s.index,
        })
        .collect();
    let mut occ_ranges: Vec<(u32, u32, Arc<AtomicU64>)> = pass
        .occlusion_segments
        .iter()
        .zip(seg_counters.iter())
        .map(|(s, c)| (s.begin, s.end.unwrap_or(u32::MAX), c.counter.clone()))
        .collect();
    if seg_counters.is_empty() {
        if let Some(q) = &pass.desc.occlusion_query {
            occ_ranges.push((0, u32::MAX, occlusion_counter.clone()));
            seg_counters.push(SegCounter {
                counter: occlusion_counter.clone(),
                query: q.clone(),
                index: 0,
            });
        }
    }
    rasterize_collected(
        state,
        &collected,
        &targets,
        depth_target.as_ref(),
        &occ_ranges,
    );

    if let Some((qs, idx)) = &pass.desc.timestamp_end {
        write_query_value(qs, *idx, state.elapsed_us());
    }
    for att in pass.desc.color_attachments.iter().flatten() {
        if let Some(resolve) = &att.resolve_target {
            resolve_msaa(&att.view, resolve);
        }
    }
    for seg in &seg_counters {
        write_query_value(&seg.query, seg.index, seg.counter.load(Ordering::SeqCst));
    }
}

fn resolve_msaa(src: &Arc<TextureViewInner>, dst: &Arc<TextureViewInner>) {
    if src.texture.sample_count <= 1 {
        return;
    }
    let (Some(src_level), Some(dst_level)) = (
        src.texture.level(src.base_mip_level),
        dst.texture.level(dst.base_mip_level),
    ) else {
        return;
    };
    let (w, h, depth) = src.texture.level_dims(src.base_mip_level);
    let plane_bytes = level_byte_size(src.texture.format, w, h, depth);
    let src_data = src_level.data.lock().unwrap();
    let mut dst_data = dst_level.data.lock().unwrap();
    let src_layer_stride =
        plane_layout(src.texture.format, wgpu::TextureAspect::All, w, h).storage_layer_stride;
    let dst_pl = plane_layout(dst.texture.format, wgpu::TextureAspect::All, w, h);
    if src.texture.format == dst.texture.format {
        for layer in 0..depth.min(dst_level.depth_layers) {
            let s_off = src.base_array_layer as usize * src_layer_stride
                + layer as usize * src_layer_stride;
            let d_off = dst.base_array_layer as usize * dst_pl.storage_layer_stride
                + layer as usize * dst_pl.storage_layer_stride;
            let copy_len = plane_bytes / depth.max(1) as usize;
            if s_off + copy_len <= src_data.len() && d_off + copy_len <= dst_data.len() {
                dst_data[d_off..d_off + copy_len]
                    .copy_from_slice(&src_data[s_off..s_off + copy_len]);
            }
        }
    } else {
        let (bw, bh) = format_block_dims(src.texture.format);
        for layer in 0..depth.min(dst_level.depth_layers) {
            for by in 0..h.div_ceil(bh) {
                for bx in 0..w.div_ceil(bw) {
                    let s_off = (src.base_array_layer + layer) as usize * src_layer_stride
                        + by as usize
                            * plane_layout(src.texture.format, wgpu::TextureAspect::All, w, h)
                                .storage_row_bytes
                        + bx as usize * texel_bytes(src.texture.format);
                    if s_off + texel_bytes(src.texture.format) > src_data.len() {
                        continue;
                    }
                    let linear = tex::decode_texel_linear(
                        src.texture.format,
                        &src_data[s_off..s_off + texel_bytes(src.texture.format)],
                    );
                    let encoded = tex::encode_texel_linear(dst.texture.format, linear);
                    let d_off = (dst.base_array_layer + layer) as usize
                        * dst_pl.storage_layer_stride
                        + by as usize * dst_pl.storage_row_bytes
                        + bx as usize * texel_bytes(dst.texture.format);
                    let end = (d_off + encoded.len()).min(dst_data.len());
                    if d_off < dst_data.len() && end > d_off {
                        dst_data[d_off..end].copy_from_slice(&encoded[..end - d_off]);
                    }
                }
            }
        }
    }
}

fn adaptive_band_h(width: u32, bytes_per_px: usize) -> u32 {
    const BUDGET: usize = 256 * 1024;
    let denom = (width.max(1) as usize) * bytes_per_px.max(1);
    let raw = BUDGET / denom.max(1);
    let clamped = raw.clamp(4, 64);
    ((clamped / 4) * 4).max(4) as u32
}

fn rasterize_collected(
    state: &Arc<DeviceState>,
    collected: &[CollectedPrim],
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occ_ranges: &[(u32, u32, Arc<AtomicU64>)],
) {
    if collected.is_empty() {
        return;
    }
    let dims = targets
        .iter()
        .flatten()
        .next()
        .map(|t| t.tex.level_dims(t.mip))
        .or_else(|| depth_target.map(|t| t.tex.level_dims(t.mip)));
    let Some((tw, th, _)) = dims else { return };
    if tw == 0 || th == 0 {
        return;
    }
    let bpp = targets
        .iter()
        .flatten()
        .next()
        .map(|t| texel_bytes(t.tex.format))
        .or_else(|| depth_target.map(|t| texel_bytes(t.tex.format)))
        .unwrap_or(4);
    let band_h = adaptive_band_h(tw, bpp);
    let n_bands = th.div_ceil(band_h) as usize;
    let use_parallel = state.pool.is_some() && collected.len() >= 64 && n_bands > 1;
    let mut locked: Vec<(usize, usize, usize, std::sync::MutexGuard<'_, Vec<u8>>)> = Vec::new();
    {
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut infos: Vec<&TargetInfo> = targets.iter().flatten().collect();
        if let Some(dt) = depth_target {
            infos.push(dt);
        }
        for t in infos {
            let Some(level) = t.tex.level(t.mip) else {
                continue;
            };
            let id = level as *const TexLevel as usize;
            if !seen.insert(id) {
                continue;
            }
            let mut guard = level.data.lock().unwrap();
            let ptr = guard.as_mut_ptr() as usize;
            let len = guard.len();
            locked.push((id, ptr, len, guard));
        }
    }
    let band_gen = tex::band_begin_pass();
    if !use_parallel {
        for (id, ptr, len, _) in &locked {
            tex::band_register_id(*id, *ptr, *len, 0, th, band_gen);
        }
        for prim in collected {
            rasterize_one(state, prim, targets, depth_target, occ_ranges, None);
        }
        for (id, _, _, _) in &locked {
            tex::band_unregister_id(*id);
        }
        return;
    }
    // Per-band index lists in original draw order: painter order is preserved
    // within each (disjoint) band.
    let mut band_indices: Vec<Vec<u32>> = vec![Vec::new(); n_bands];
    for (idx, prim) in collected.iter().enumerate() {
        if prim.y1 <= prim.y0 {
            continue;
        }
        let b0 = ((prim.y0.max(0) as u32) / band_h).min((n_bands - 1) as u32) as usize;
        let b1 = ((((prim.y1 - 1).max(0)) as u32) / band_h).min((n_bands - 1) as u32) as usize;
        for b in b0..=b1 {
            band_indices[b].push(idx as u32);
        }
    }
    let locked_ref: Vec<(usize, usize, usize)> = locked
        .iter()
        .map(|(id, ptr, len, _)| (*id, *ptr, *len))
        .collect();
    let pool = state.pool.as_ref().unwrap();
    pool.scope(|scope| {
        for (band, indices) in band_indices.iter().enumerate() {
            let y0 = (band as u32 * band_h) as i32;
            let y1 = ((band as u32 + 1) * band_h).min(th) as i32;
            let collected_ref = collected;
            let locked_band = &locked_ref;
            scope.spawn(move |_| {
                for (id, ptr, len) in locked_band {
                    tex::band_register_id(
                        *id,
                        *ptr,
                        *len,
                        y0.max(0) as u32,
                        y1.max(0) as u32,
                        band_gen,
                    );
                }
                for &i in indices {
                    rasterize_one(
                        state,
                        &collected_ref[i as usize],
                        targets,
                        depth_target,
                        occ_ranges,
                        Some((y0, y1)),
                    );
                }
                for (id, _, _) in locked_band {
                    tex::band_unregister_id(*id);
                }
            });
        }
    });
}

fn rasterize_one(
    state: &Arc<DeviceState>,
    prim: &CollectedPrim,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occ_ranges: &[(u32, u32, Arc<AtomicU64>)],
    band: Option<(i32, i32)>,
) {
    let dummy_storage;
    let occlusion_counter: &Arc<AtomicU64> = match occ_ranges
        .iter()
        .find(|(b, e, _)| prim.draw_ordinal >= *b && prim.draw_ordinal < *e)
    {
        Some((_, _, c)) => c,
        None => {
            dummy_storage = Arc::new(AtomicU64::new(0));
            &dummy_storage
        }
    };
    let ctx = &prim.ctx;
    match &prim.kind {
        PrimKind::Point(sv) => {
            let x = sv.x.floor() as i32;
            let y = sv.y.floor() as i32;
            if x < 0 || y < 0 {
                return;
            }
            if let Some((by0, by1)) = band {
                if y < by0 || y >= by1 {
                    return;
                }
            }
            let arr = [sv.clone(), sv.clone(), sv.clone()];
            let template = frag_setup(ctx)
                .and_then(|setup| build_packet_template(ctx, &setup, &arr, prim.prim_index, true));
            let bias = match (depth_target, ctx.pipeline.depth_stencil.as_ref()) {
                (Some(dt), Some(ds)) => depth_bias_const(&arr, ds, dt.tex.format),
                _ => 0.0,
            };
            shade_and_write(
                state,
                ctx,
                &arr,
                [1.0, 0.0, 0.0],
                sv,
                x as u32,
                y as u32,
                prim.prim_index,
                targets,
                depth_target,
                occlusion_counter,
                true,
                template.as_ref(),
                bias,
                None,
            );
        }
        PrimKind::Line(sa, sb) => {
            let a = &sa.clip;
            let b = &sb.clip;
            let line_arr = [sa.clone(), sb.clone(), sa.clone()];
            let template = frag_setup(ctx).and_then(|setup| {
                build_packet_template(ctx, &setup, &line_arr, prim.prim_index, false)
            });
            let bias = match (depth_target, ctx.pipeline.depth_stencil.as_ref()) {
                (Some(dt), Some(ds)) => depth_bias_const(&line_arr, ds, dt.tex.format),
                _ => 0.0,
            };
            let n = ((sa.x - sb.x).abs().max((sa.y - sb.y).abs()).ceil() as i32).max(1);
            for i in 0..=n {
                let t = i as f32 / n as f32;
                let mid = lerp_clip(a, b, t);
                let s = to_screen(&mid, ctx.viewport);
                let x = s.x.floor() as i32;
                let y = s.y.floor() as i32;
                if x < 0 || y < 0 {
                    continue;
                }
                if let Some((by0, by1)) = band {
                    if y < by0 || y >= by1 {
                        continue;
                    }
                }
                let arr = [sa.clone(), sb.clone(), sa.clone()];
                shade_and_write(
                    state,
                    ctx,
                    &arr,
                    [1.0 - t, t, 0.0],
                    &s,
                    x as u32,
                    y as u32,
                    prim.prim_index,
                    targets,
                    depth_target,
                    occlusion_counter,
                    false,
                    template.as_ref(),
                    bias,
                    None,
                );
            }
        }
        PrimKind::Tri(verts, front_is_front) => {
            rasterize_triangle_band(
                state,
                ctx,
                verts,
                *front_is_front,
                prim.prim_index,
                targets,
                depth_target,
                occlusion_counter,
                band,
            );
        }
    }
}

fn apply_color_load(t: &TargetInfo, att: &ColorAttachmentOwned) {
    match att.load_op {
        wgpu::LoadOp::Clear(color) => {
            let Some(level) = t.tex.level(t.mip) else {
                return;
            };
            let bytes = tex::encode_texel_linear(
                t.tex.format,
                [
                    color.r as f32,
                    color.g as f32,
                    color.b as f32,
                    color.a as f32,
                ],
            );
            let mut data = level.data.lock().unwrap();
            if texel_bytes(t.tex.format) == bytes.len() && !tex::is_bc(t.tex.format) {
                let layer_stride = plane_layout(
                    t.tex.format,
                    wgpu::TextureAspect::All,
                    level.width,
                    level.height,
                )
                .storage_layer_stride;
                let start = t.layer as usize * layer_stride;
                let plane_total =
                    layer_stride * level.depth_layers as usize * t.tex.sample_count.max(1) as usize;
                let end = (start + plane_total).min(data.len());
                if start < data.len() && bytes.len() == 4 {
                    let px: [u8; 4] = bytes.try_into().unwrap();
                    let seg = &mut data[start..end];
                    let mut pat = [0u8; 16];
                    for c in pat.chunks_exact_mut(4) {
                        c.copy_from_slice(&px);
                    }
                    let mut chunks = seg.chunks_exact_mut(16);
                    for c in &mut chunks {
                        c.copy_from_slice(&pat);
                    }
                    for c in chunks.into_remainder().chunks_exact_mut(4) {
                        c.copy_from_slice(&px);
                    }
                } else if start < data.len() {
                    for chunk in data[start..end].chunks_exact_mut(bytes.len()) {
                        chunk.copy_from_slice(&bytes);
                    }
                }
            }
        }
        _ => {}
    }
}

fn apply_depth_load(_state: &Arc<DeviceState>, t: &TargetInfo, ds: &DepthStencilAttachmentOwned) {
    use wgpu::TextureFormat::*;
    let Some(level) = t.tex.level(t.mip) else {
        return;
    };
    let (w, _, _) = t.tex.level_dims(t.mip);
    let format = t.tex.format;
    let pl = plane_layout(format, wgpu::TextureAspect::All, level.width, level.height);
    let mut data = level.data.lock().unwrap();
    let start = t.layer as usize * pl.storage_layer_stride;
    if start >= data.len() {
        return;
    }
    let plane_total =
        pl.storage_layer_stride * level.depth_layers as usize * t.tex.sample_count.max(1) as usize;
    let end = (start + plane_total).min(data.len());
    let seg = &mut data[start..end];
    let row_bytes = pl.storage_row_bytes;
    if let Some(clear) = ds.depth_clear_value {
        if matches!(ds.depth_load_op, wgpu::LoadOp::Clear(_)) {
            match format {
                Depth32Float => {
                    let pat = clear.to_le_bytes();
                    for row in seg.chunks_exact_mut(row_bytes) {
                        let n = (w as usize * 4).min(row.len());
                        for c in row[..n].chunks_exact_mut(4) {
                            c.copy_from_slice(&pat);
                        }
                    }
                }
                Depth24Plus | Depth24PlusStencil8 => {
                    let d24 = (clear.clamp(0.0, 1.0) * 16777215.0).round() as u32;
                    for row in seg.chunks_exact_mut(row_bytes) {
                        let n = (w as usize * 4).min(row.len());
                        for c in row[..n].chunks_exact_mut(4) {
                            let old = u32::from_le_bytes(c.try_into().unwrap());
                            let bits = (old & 0xff) | (d24 << 8);
                            c.copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                }
                Depth32FloatStencil8 => {
                    let pat = clear.to_le_bytes();
                    for row in seg.chunks_exact_mut(row_bytes) {
                        let n = (w as usize * 8).min(row.len());
                        for c in row[..n].chunks_exact_mut(8) {
                            c[..4].copy_from_slice(&pat);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(clear) = ds.stencil_clear_value {
        if matches!(ds.stencil_load_op, wgpu::LoadOp::Clear(_)) && tex::is_stencil(format) {
            let b = clear as u8;
            match format {
                Stencil8 => {
                    for row in seg.chunks_exact_mut(row_bytes) {
                        let n = (w as usize).min(row.len());
                        row[..n].fill(b);
                    }
                }
                Depth24PlusStencil8 => {
                    for row in seg.chunks_exact_mut(row_bytes) {
                        let n = (w as usize * 4).min(row.len());
                        for c in row[..n].chunks_exact_mut(4) {
                            let old = u32::from_le_bytes(c.try_into().unwrap());
                            let bits = (old & !0xff) | b as u32;
                            c.copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                }
                Depth32FloatStencil8 => {
                    for row in seg.chunks_exact_mut(row_bytes) {
                        let n = (w as usize * 8).min(row.len());
                        for c in row[..n].chunks_exact_mut(8) {
                            let mut v = [0u8; 8];
                            v.copy_from_slice(c);
                            let x = u64::from_le_bytes(v);
                            c.copy_from_slice(
                                &((x & !0xff00000000u64) | ((b as u64) << 32)).to_le_bytes(),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn compute_probe_span(module: &Module) -> bool {
    if module_has_side_effects(module) {
        return false;
    }
    let has_atomic = module
        .entry_points
        .iter()
        .any(|e| block_has_atomic_or_image_store(&e.function.body))
        || module
            .functions
            .iter()
            .any(|(_, f)| block_has_atomic_or_image_store(&f.body));
    if has_atomic {
        return false;
    }
    // Image ops are allowed: probes execute the real shader, so sampling
    // is side-effect-free here (storage writes/atomics excluded above).
    let mut has_saturate = false;
    let mut scan = |arena: &Arena<Expression>| {
        for (_, e) in arena.iter() {
            if let Expression::Math { fun, .. } = e {
                if matches!(
                    fun,
                    naga::ir::MathFunction::SmoothStep | naga::ir::MathFunction::Clamp
                ) {
                    has_saturate = true;
                }
            }
        }
    };
    for e in &module.entry_points {
        scan(&e.function.expressions);
    }
    for (_, f) in module.functions.iter() {
        scan(&f.expressions);
    }
    if has_saturate {
        return true;
    }
    fn block_has_kill(block: &naga::ir::Block) -> bool {
        use naga::ir::Statement as St;
        block.iter().any(|stmt| match stmt {
            St::Kill => true,
            St::Block(b) => block_has_kill(b),
            St::If { accept, reject, .. } => block_has_kill(accept) || block_has_kill(reject),
            St::Loop {
                body, continuing, ..
            } => block_has_kill(body) || block_has_kill(continuing),
            St::Switch { cases, .. } => cases.iter().any(|c| block_has_kill(&c.body)),
            _ => false,
        })
    }
    module
        .entry_points
        .iter()
        .any(|e| block_has_kill(&e.function.body))
        || module
            .functions
            .iter()
            .any(|(_, f)| block_has_kill(&f.body))
}

pub(crate) fn analyze_fragment(
    module: &Module,
    entry_name: &str,
) -> (
    bool,
    bool,
    Option<Arc<std::collections::HashSet<CaptureKey>>>,
    bool,
    bool,
    bool,
) {
    let keys = collect_capture_keys(module);
    let has_deriv = !keys.is_empty() || module_has_derivative(module);
    let tile_ok = has_deriv
        && !keys.is_empty()
        && !module_has_side_effects(module)
        && keys.iter().all(|k| operand_clean(module, *k));
    let solid = compute_solid(module, entry_name);
    let probe_span = compute_probe_span(module);
    let capture_keys = if keys.is_empty() {
        None
    } else {
        Some(Arc::new(keys))
    };
    let interval_ok = find_entry(module, naga::ShaderStage::Fragment, entry_name)
        .map(|(idx, _)| crate::interval::interval_scan_ok(module, idx))
        .unwrap_or(false);
    (
        solid,
        probe_span,
        capture_keys,
        tile_ok,
        has_deriv,
        interval_ok,
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct FuncSummary {
    return_tainted: bool,
    control_tainted: bool,
}

#[derive(Default)]
struct ArenaAnalysis {
    return_tainted: bool,
    control_tainted: bool,
}

fn pointer_root_local(expr: &Expression, arena: &Arena<Expression>) -> Option<usize> {
    let mut cur = expr;
    loop {
        match cur {
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                cur = &arena[*base];
            }
            Expression::LocalVariable(l) => return Some(l.index()),
            _ => return None,
        }
    }
}

fn analyze_arena(
    module: &Module,
    arena: &Arena<Expression>,
    body: &naga::ir::Block,
    arg_taints: &HashMap<usize, Vec<Vec<usize>>>,
    summaries: &HashMap<usize, FuncSummary>,
) -> ArenaAnalysis {
    let mut tainted: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut tainted_locals: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut out = ArenaAnalysis::default();
    for _ in 0..100 {
        let before = (
            tainted.len(),
            tainted_locals.len(),
            out.return_tainted,
            out.control_tainted,
        );
        for (h, e) in arena.iter() {
            if tainted.contains(&h.index()) {
                continue;
            }
            let t = match e {
                Expression::FunctionArgument(i) => arg_taints
                    .get(&(*i as usize))
                    .is_some_and(|v| !v.is_empty()),
                Expression::AccessIndex { .. } => match resolve_arg_path(e, arena) {
                    Some((argi, path)) => arg_taints.get(&argi).is_some_and(|leaves| {
                        leaves.iter().any(|leaf| {
                            let n = leaf.len().min(path.len());
                            leaf[..n] == path[..n]
                        })
                    }),
                    None => expr_children(e, true).0.iter().any(|c| tainted.contains(c)),
                },
                Expression::LocalVariable(l) => tainted_locals.contains(&l.index()),
                Expression::Derivative { .. } => true,
                Expression::ImageSample { level, .. }
                    if matches!(
                        level,
                        SampleLevel::Auto | SampleLevel::Bias(_) | SampleLevel::Gradient { .. }
                    ) =>
                {
                    true
                }
                Expression::GlobalVariable(g) => matches!(
                    module.global_variables[*g].space,
                    naga::ir::AddressSpace::Private | naga::ir::AddressSpace::WorkGroup
                ),
                Expression::WorkGroupUniformLoadResult { .. } => true,
                _ => expr_children(e, true).0.iter().any(|c| tainted.contains(c)),
            };
            if t {
                tainted.insert(h.index());
            }
        }
        walk_taint_block(
            body,
            arena,
            summaries,
            &mut tainted,
            &mut tainted_locals,
            false,
            &mut out,
        );
        if (
            tainted.len(),
            tainted_locals.len(),
            out.return_tainted,
            out.control_tainted,
        ) == before
        {
            break;
        }
    }
    out
}

fn resolve_arg_path(expr: &Expression, arena: &Arena<Expression>) -> Option<(usize, Vec<usize>)> {
    let mut path: Vec<usize> = Vec::new();
    let mut cur = expr;
    loop {
        match cur {
            Expression::AccessIndex { base, index } => {
                path.push(*index as usize);
                cur = &arena[*base];
            }
            Expression::FunctionArgument(i) => {
                path.reverse();
                return Some((*i as usize, path));
            }
            _ => return None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_taint_block(
    block: &naga::ir::Block,
    arena: &Arena<Expression>,
    summaries: &HashMap<usize, FuncSummary>,
    tainted: &mut std::collections::HashSet<usize>,
    tainted_locals: &mut std::collections::HashSet<usize>,
    ctx_tainted: bool,
    out: &mut ArenaAnalysis,
) {
    use naga::ir::Statement::*;
    for stmt in block.iter() {
        match stmt {
            Store { pointer, value } => {
                if tainted.contains(&value.index()) {
                    if let Some(l) = pointer_root_local(&arena[*pointer], arena) {
                        tainted_locals.insert(l);
                    }
                }
            }
            Call {
                function,
                arguments,
                result,
            } => {
                let any_tainted = arguments.iter().any(|a| tainted.contains(&a.index()));
                match summaries.get(&function.index()) {
                    Some(s) => {
                        if any_tainted && s.return_tainted {
                            if let Some(r) = result {
                                tainted.insert(r.index());
                            }
                        }
                        if any_tainted && s.control_tainted {
                            out.control_tainted = true;
                        }
                    }
                    None => {
                        if let Some(r) = result {
                            tainted.insert(r.index());
                        }
                    }
                }
            }
            Return { value } => {
                if let Some(v) = value {
                    if tainted.contains(&v.index()) {
                        out.return_tainted = true;
                        if ctx_tainted {
                            out.control_tainted = true;
                        }
                    }
                }
            }
            Kill => {
                if ctx_tainted {
                    out.control_tainted = true;
                }
            }
            If {
                condition,
                accept,
                reject,
            } => {
                let c = ctx_tainted || tainted.contains(&condition.index());
                walk_taint_block(accept, arena, summaries, tainted, tainted_locals, c, out);
                walk_taint_block(reject, arena, summaries, tainted, tainted_locals, c, out);
            }
            Loop {
                body,
                continuing,
                break_if,
            } => {
                let c = ctx_tainted
                    || break_if
                        .as_ref()
                        .is_some_and(|h| tainted.contains(&h.index()));
                walk_taint_block(body, arena, summaries, tainted, tainted_locals, c, out);
                walk_taint_block(
                    continuing,
                    arena,
                    summaries,
                    tainted,
                    tainted_locals,
                    c,
                    out,
                );
            }
            WorkGroupUniformLoad { result, .. } => {
                tainted.insert(result.index());
            }
            Switch { selector, cases } => {
                let c = ctx_tainted || tainted.contains(&selector.index());
                for case in cases {
                    walk_taint_block(
                        &case.body,
                        arena,
                        summaries,
                        tainted,
                        tainted_locals,
                        c,
                        out,
                    );
                }
            }
            Block(b) => walk_taint_block(
                b,
                arena,
                summaries,
                tainted,
                tainted_locals,
                ctx_tainted,
                out,
            ),
            Emit(_) | Break | Continue => {}
            _ => {
                out.control_tainted = true;
            }
        }
    }
}

fn is_int_scalar(module: &Module, ty: Handle<naga::ir::Type>) -> bool {
    use naga::ir::TypeInner::*;
    match &module.types[ty].inner {
        Scalar(s) => matches!(
            s.kind,
            naga::ir::ScalarKind::Sint | naga::ir::ScalarKind::Uint | naga::ir::ScalarKind::Bool
        ),
        Vector { scalar, .. } => matches!(
            scalar.kind,
            naga::ir::ScalarKind::Sint | naga::ir::ScalarKind::Uint | naga::ir::ScalarKind::Bool
        ),
        Matrix { scalar, .. } => matches!(
            scalar.kind,
            naga::ir::ScalarKind::Sint | naga::ir::ScalarKind::Uint | naga::ir::ScalarKind::Bool
        ),
        _ => false,
    }
}

fn entry_tainted_args(
    module: &Module,
    entry: &naga::ir::EntryPoint,
) -> HashMap<usize, Vec<Vec<usize>>> {
    let mut map: HashMap<usize, Vec<Vec<usize>>> = HashMap::new();
    for (i, arg) in entry.function.arguments.iter().enumerate() {
        let mut leaves: Vec<Vec<usize>> = Vec::new();
        let mut path: Vec<usize> = Vec::new();
        collect_tainted_leaves(module, arg.ty, arg.binding.as_ref(), &mut path, &mut leaves);
        if !leaves.is_empty() {
            map.insert(i, leaves);
        }
    }
    map
}

fn collect_tainted_leaves(
    module: &Module,
    ty: Handle<naga::ir::Type>,
    binding: Option<&Binding>,
    path: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if let Some(b) = binding {
        let leaf_tainted = match b {
            Binding::Location { interpolation, .. } => {
                !(matches!(interpolation, Some(Interpolation::Flat)) || is_int_scalar(module, ty))
            }
            Binding::BuiltIn(bi) => matches!(
                bi,
                BuiltIn::Position { .. }
                    | BuiltIn::Barycentric { .. }
                    | BuiltIn::PointCoord
                    | BuiltIn::LocalInvocationId
                    | BuiltIn::LocalInvocationIndex
            ),
            _ => false,
        };
        if leaf_tainted {
            out.push(path.clone());
            return;
        }
    }
    if let naga::ir::TypeInner::Struct { members, .. } = &module.types[ty].inner {
        for (mi, m) in members.iter().enumerate() {
            path.push(mi);
            collect_tainted_leaves(module, m.ty, m.binding.as_ref(), path, out);
            path.pop();
        }
    }
}

fn block_has_atomic_or_image_store(block: &naga::ir::Block) -> bool {
    use naga::ir::Statement::*;
    block.iter().any(|stmt| match stmt {
        Atomic { .. } | ImageStore { .. } | ImageAtomic { .. } => true,
        Block(b) => block_has_atomic_or_image_store(b),
        If { accept, reject, .. } => {
            block_has_atomic_or_image_store(accept) || block_has_atomic_or_image_store(reject)
        }
        Loop {
            body, continuing, ..
        } => block_has_atomic_or_image_store(body) || block_has_atomic_or_image_store(continuing),
        Switch { cases, .. } => cases
            .iter()
            .any(|c| block_has_atomic_or_image_store(&c.body)),
        _ => false,
    })
}

fn compute_solid(module: &Module, entry_name: &str) -> bool {
    if module_has_side_effects(module) {
        return false;
    }
    let has_atomic = module
        .entry_points
        .iter()
        .any(|e| block_has_atomic_or_image_store(&e.function.body))
        || module
            .functions
            .iter()
            .any(|(_, f)| block_has_atomic_or_image_store(&f.body));
    if has_atomic {
        return false;
    }
    let Some((_, entry)) = find_entry(module, naga::ShaderStage::Fragment, entry_name) else {
        return false;
    };
    let mut summaries: HashMap<usize, FuncSummary> = HashMap::new();
    for _ in 0..(module.functions.len() * 2 + 2) {
        let mut changed = false;
        for (h, f) in module.functions.iter() {
            let seeds: HashMap<usize, Vec<Vec<usize>>> = (0..f.arguments.len())
                .map(|i| (i, vec![Vec::new()]))
                .collect();
            let a = analyze_arena(module, &f.expressions, &f.body, &seeds, &summaries);
            let s = FuncSummary {
                return_tainted: a.return_tainted,
                control_tainted: a.control_tainted,
            };
            match summaries.get(&h.index()) {
                Some(old) if *old == s => {}
                _ => {
                    summaries.insert(h.index(), s);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let seeds = entry_tainted_args(module, entry);
    let a = analyze_arena(
        module,
        &entry.function.expressions,
        &entry.function.body,
        &seeds,
        &summaries,
    );
    !a.return_tainted && !a.control_tainted
}

fn build_frag_ctx(pipeline: &RenderPipelineBody, snap: &DrawSnapshot) -> FragPlan {
    let span_off = std::env::var("RECWGPU_DISABLE_SPAN").as_deref() == Ok("1");
    let tile_off = std::env::var("RECWGPU_DISABLE_TILE_DERIVATIVES").as_deref() == Ok("1");
    let Some(frag) = &pipeline.fragment else {
        return FragPlan::default();
    };
    let Some(fmodule) = frag.module.module.clone() else {
        return FragPlan {
            failed: true,
            ..Default::default()
        };
    };
    let Some((idx, entry)) = find_entry(&fmodule, naga::ShaderStage::Fragment, &frag.entry_point)
    else {
        return FragPlan {
            failed: true,
            ..Default::default()
        };
    };
    let mut interp_map: Vec<(u32, Option<Interpolation>)> = Vec::new();
    for arg in &entry.function.arguments {
        collect_interp_map(&fmodule, arg.ty, arg.binding.as_ref(), &mut interp_map);
    }
    interp_map.sort_by_key(|(loc, _)| *loc);
    let shared = make_shared(
        fmodule.clone(),
        &snap.bind_groups,
        Some(&pipeline.layout),
        &frag.constants,
        &snap.immediates,
        None,
    );
    let handle_ptrs: Vec<usize> = frag
        .jit
        .as_ref()
        .map(|jit| jit.snapshot_handles(&shared.bindings))
        .unwrap_or_default();
    let uniform_snapshot: (usize, Vec<u64>) = frag
        .jit
        .as_ref()
        .map(|jit| jit.snapshot_uniforms(&fmodule, &shared.bindings))
        .unwrap_or_default();
    let storage_ptrs: Vec<usize> = frag
        .jit
        .as_ref()
        .map(|jit| jit.snapshot_storage_pointers(&shared.bindings))
        .unwrap_or_default();
    let packet_ops: Vec<PacketOp> = match &frag.jit {
        Some(jit) => {
            let mut ops = Vec::new();
            for (arg, ajt) in entry.function.arguments.iter().zip(jit.arg_tys().iter()) {
                build_packet_ops(
                    &fmodule,
                    arg.ty,
                    ajt,
                    arg.binding.as_ref(),
                    &interp_map,
                    &mut ops,
                );
            }
            ops
        }
        None => Vec::new(),
    };
    let builtin_used: u16 = if packet_ops.is_empty() {
        u16::MAX
    } else {
        let mut mask = 0u16;
        for op in &packet_ops {
            if let PacketOp::Builtin(kind) = op {
                mask |= match kind {
                    BuiltinSlot::Pos => 1,
                    BuiltinSlot::Front => 2,
                    BuiltinSlot::Prim => 4,
                    BuiltinSlot::Zero => 8,
                    BuiltinSlot::Mask => 16,
                    BuiltinSlot::BaryPersp => 32,
                    BuiltinSlot::BaryPlain => 64,
                    BuiltinSlot::Point => 128,
                    BuiltinSlot::LocalId => 256,
                    BuiltinSlot::LocalIdx => 512,
                };
            }
        }
        mask
    };
    let probe_no_deriv =
        frag.jit.is_some() && std::env::var("RECWGPU_APPROX_PROBES").as_deref() == Ok("1") && {
            let mut ok = true;
            let mut scan = |arena: &Arena<Expression>| {
                for (_, e) in arena.iter() {
                    match e {
                        Expression::ImageSample { .. } => ok = false,
                        Expression::Derivative { axis, .. }
                            if *axis != naga::ir::DerivativeAxis::Width =>
                        {
                            ok = false
                        }
                        _ => {}
                    }
                }
            };
            scan(&entry.function.expressions);
            for (_, f) in fmodule.functions.iter() {
                scan(&f.expressions);
            }
            ok
        };
    let mut shape_kind = if std::env::var("RECWGPU_DISABLE_SHAPE_KERNEL").as_deref() == Ok("1") {
        0
    } else {
        match (pipeline.label.as_deref(), frag.entry_point.as_str()) {
            (Some("rect pipeline"), _) => crate::shade::SHAPE_RECT,
            (Some("border pipeline"), _) => crate::shade::SHAPE_BORDER,
            (Some("ellipse pipeline"), _) => crate::shade::SHAPE_ELLIPSE,
            (Some("ellipse_border pipeline"), _) => crate::shade::SHAPE_ELLIPSE_BORDER,
            (Some("clip pipeline (bin)"), _) | (Some("clip pipeline (dec)"), _) => {
                crate::shade::SHAPE_CLIP
            }
            (Some("text pipeline (mask)"), "fs_main") => crate::shade::SHAPE_TEXT,
            (Some("text pipeline (mask)"), "fs_color") => crate::shade::SHAPE_TEXT_COLOR,
            (Some("display transform pipeline"), _) => {
                let srgb = frag
                    .targets
                    .iter()
                    .flatten()
                    .next()
                    .map(|t| t.format.has_srgb_suffix())
                    .unwrap_or(false);
                if srgb {
                    crate::shade::SHAPE_DISPLAY_PASS
                } else {
                    crate::shade::SHAPE_DISPLAY
                }
            }
            _ => 0,
        }
    };
    let mut ndc_to_px = [0.0f32; 2];
    let mut stops_view: Option<Arc<crate::types::TextureViewInner>> = None;
    if shape_kind != 0 {
        let mut decoded_g = false;
        for (_, g) in fmodule.global_variables.iter() {
            let Some(b) = &g.binding else { continue };
            if b.group == 0 && b.binding == 0 && g.space == naga::ir::AddressSpace::Uniform {
                if let Some(crate::types::BoundResource::Buffer { buffer, offset, .. }) =
                    shared.bindings.get(0, 0)
                {
                    let pointee = crate::interp::pointee_handle(&fmodule, g.ty);
                    let val = crate::interp::decode_value(
                        &fmodule,
                        crate::interp::Declar::Handle(pointee),
                        &crate::interp::Backing::Buffer(buffer.clone(), *offset),
                        0,
                        crate::interp::Space::Uniform,
                    );
                    let s = val.flat_scalars();
                    if s.len() >= 2 {
                        ndc_to_px = [s[0].as_f32(), s[1].as_f32()];
                        decoded_g = true;
                    }
                }
            }
            if b.group == 1 && b.binding == 0 {
                if let Some(crate::types::BoundResource::TextureView(v)) = shared.bindings.get(1, 0)
                {
                    stops_view = Some(v.clone());
                }
            }
        }
        if !decoded_g
            && matches!(
                shape_kind,
                crate::shade::SHAPE_RECT
                    | crate::shade::SHAPE_BORDER
                    | crate::shade::SHAPE_ELLIPSE
                    | crate::shade::SHAPE_ELLIPSE_BORDER
                    | crate::shade::SHAPE_CLIP
            )
        {
            shape_kind = 0;
        }
    }
    let (glyph_view, glyph_sampler) = if matches!(
        shape_kind,
        crate::shade::SHAPE_TEXT
            | crate::shade::SHAPE_TEXT_COLOR
            | crate::shade::SHAPE_DISPLAY
            | crate::shade::SHAPE_DISPLAY_PASS
    ) {
        let v = match shared.bindings.get(1, 0) {
            Some(crate::types::BoundResource::TextureView(v)) => Some(v.clone()),
            _ => None,
        };
        let s = match shared.bindings.get(1, 1) {
            Some(crate::types::BoundResource::Sampler(s)) => Some(s.clone()),
            _ => None,
        };
        if v.is_none() || s.is_none() {
            shape_kind = 0;
        }
        (v, s)
    } else {
        (None, None)
    };
    FragPlan {
        shared: Some(shared),
        entry: Some((idx, Arc::new(entry.clone()))),
        failed: false,
        interp: interp_map,
        capture_keys: frag.capture_keys.clone(),
        tile_ok: frag.tile_ok && !tile_off,
        has_deriv: frag.has_deriv,
        solid: frag.solid && !span_off,
        probe_span: frag.probe_span && !span_off,
        interval_ok: frag.interval_ok && !span_off,
        jit: frag.jit.clone(),
        batch_jit: frag.batch_jit.clone(),
        handle_ptrs,
        storage_ptrs,
        uniform_snapshot,
        packet_ops,
        builtin_used,
        capture_locations: match &frag.capture_keys {
            Some(keys) => capture_needed_locations(&fmodule, idx, keys),
            None => Vec::new(),
        },
        probe_no_deriv,
        shape_kind,
        ndc_to_px,
        stops_view,
        glyph_view,
        glyph_sampler,
    }
}

fn collect_capture_keys(module: &Module) -> std::collections::HashSet<CaptureKey> {
    let mut keys: std::collections::HashSet<CaptureKey> = std::collections::HashSet::new();
    let mut scan = |fk: FuncKey, arena: &Arena<Expression>| {
        for (_, e) in arena.iter() {
            match e {
                Expression::Derivative { expr, .. } => {
                    keys.insert(capture_key(fk, expr.index()));
                }
                Expression::ImageSample {
                    coordinate, level, ..
                } => {
                    if matches!(
                        level,
                        SampleLevel::Auto | SampleLevel::Bias(_) | SampleLevel::Gradient { .. }
                    ) {
                        keys.insert(capture_key(fk, coordinate.index()));
                    }
                }
                _ => {}
            }
        }
    };
    for (i, ep) in module.entry_points.iter().enumerate() {
        scan(FuncKey::Entry(i), &ep.function.expressions);
    }
    for (h, f) in module.functions.iter() {
        scan(FuncKey::Func(h.index()), &f.expressions);
    }
    keys
}

fn expr_children(expr: &Expression, in_entry: bool) -> (Vec<usize>, bool) {
    use naga::ir::Expression::*;
    let mut v: Vec<usize> = Vec::new();
    let mut dirty = false;
    match expr {
        Compose { components, .. } => v.extend(components.iter().map(|h| h.index())),
        Access { base, index } => {
            v.push(base.index());
            v.push(index.index());
        }
        AccessIndex { base, .. } => v.push(base.index()),
        Splat { value, .. } => v.push(value.index()),
        Swizzle { vector, .. } => v.push(vector.index()),
        Unary { expr, .. } => v.push(expr.index()),
        Binary { left, right, .. } => {
            v.push(left.index());
            v.push(right.index());
        }
        Select {
            condition,
            accept,
            reject,
        } => {
            v.push(condition.index());
            v.push(accept.index());
            v.push(reject.index());
        }
        Relational { argument, .. } => v.push(argument.index()),
        Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            v.push(arg.index());
            if let Some(h) = arg1 {
                v.push(h.index());
            }
            if let Some(h) = arg2 {
                v.push(h.index());
            }
            if let Some(h) = arg3 {
                v.push(h.index());
            }
        }
        As { expr, .. } => v.push(expr.index()),
        Bitcast { expr, .. } => v.push(expr.index()),
        Load { pointer } => v.push(pointer.index()),
        ImageLoad {
            coordinate,
            array_index,
            ..
        } => {
            v.push(coordinate.index());
            if let Some(h) = array_index {
                v.push(h.index());
            }
        }
        ImageQuery { image, .. } => v.push(image.index()),
        ArrayLength(ptr) => v.push(ptr.index()),
        ImageSample {
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            v.push(coordinate.index());
            if let Some(h) = array_index {
                v.push(h.index());
            }
            if let Some(h) = offset {
                v.push(h.index());
            }
            if let Some(h) = depth_ref {
                v.push(h.index());
            }
            match level {
                SampleLevel::Exact(h) | SampleLevel::Bias(h) => v.push(h.index()),
                SampleLevel::Gradient { x, y } => {
                    v.push(x.index());
                    v.push(y.index());
                }
                SampleLevel::Auto | SampleLevel::Zero => {}
            }
            if matches!(
                level,
                SampleLevel::Auto | SampleLevel::Bias(_) | SampleLevel::Gradient { .. }
            ) {
                dirty = true;
            }
        }
        Derivative { .. } => dirty = true,
        CallResult(_) => {}
        AtomicResult { .. } | WorkGroupUniformLoadResult { .. } => dirty = true,
        FunctionArgument(_) => {
            if !in_entry {
                dirty = true;
            }
        }
        Literal(_) | Constant(_) | Override(_) | ZeroValue(_) | GlobalVariable(_)
        | LocalVariable(_) => {}
        _ => dirty = true,
    }
    (v, dirty)
}

fn operand_clean(module: &Module, key: CaptureKey) -> bool {
    let (kind, fidx, eidx) = key;
    let arena: &Arena<Expression> = match kind {
        0 => match module.entry_points.get(fidx) {
            Some(ep) => &ep.function.expressions,
            None => return false,
        },
        1 => match module.functions.iter().find(|(h, _)| h.index() == fidx) {
            Some((_, f)) => &f.expressions,
            None => return false,
        },
        _ => return false,
    };
    let by_idx: HashMap<usize, &Expression> = arena.iter().map(|(h, e)| (h.index(), e)).collect();
    let mut visited: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut stack: Vec<usize> = vec![eidx];
    while let Some(idx) = stack.pop() {
        if !visited.insert(idx) {
            continue;
        }
        let Some(expr) = by_idx.get(&idx) else {
            return false;
        };
        let (children, dirty) = expr_children(expr, kind == 0);
        if dirty {
            return false;
        }
        stack.extend(children);
    }
    true
}

fn capture_needed_locations(
    module: &Module,
    entry_idx: usize,
    keys: &std::collections::HashSet<CaptureKey>,
) -> Vec<u32> {
    use naga::ir::Expression as E;
    let Some(entry) = module.entry_points.get(entry_idx) else {
        return Vec::new();
    };
    if entry.function.arguments.len() != 1 {
        return Vec::new();
    }
    fn arena_of<'m>(module: &'m Module, fk: FuncKey) -> Option<&'m Arena<Expression>> {
        match fk {
            FuncKey::Entry(i) => module.entry_points.get(i).map(|e| &e.function.expressions),
            FuncKey::Func(f) => module
                .functions
                .iter()
                .find(|(h, _)| h.index() == f)
                .map(|(_, fnc)| &fnc.expressions),
            FuncKey::Global => Some(&module.global_expressions),
        }
    }
    fn collect_members(
        module: &Module,
        ty: naga::Handle<naga::ir::Type>,
        path: &mut Vec<usize>,
        out: &mut Vec<(Vec<usize>, Option<u32>)>,
    ) {
        if let naga::ir::TypeInner::Struct { members, .. } = &module.types[ty].inner {
            for (i, m) in members.iter().enumerate() {
                path.push(i);
                match &m.binding {
                    Some(Binding::Location { location, .. }) => {
                        out.push((path.clone(), Some(*location)))
                    }
                    Some(_) => out.push((path.clone(), None)),
                    None => collect_members(module, m.ty, path, out),
                }
                path.pop();
            }
        }
    }
    let mut members: Vec<(Vec<usize>, Option<u32>)> = Vec::new();
    collect_members(
        module,
        entry.function.arguments[0].ty,
        &mut Vec::new(),
        &mut members,
    );
    if members.is_empty() {
        return Vec::new();
    }
    let mut call_sites: std::collections::HashMap<
        usize,
        Vec<(FuncKey, Vec<naga::Handle<Expression>>)>,
    > = std::collections::HashMap::new();
    let mut stores: std::collections::HashMap<(FuncKey, usize), Vec<usize>> =
        std::collections::HashMap::new();
    let mut local_inits: std::collections::HashMap<(FuncKey, usize), usize> =
        std::collections::HashMap::new();
    let mut returns_map: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    fn root_local(arena: &Arena<Expression>, mut e: naga::Handle<Expression>) -> Option<usize> {
        loop {
            match &arena[e] {
                Expression::LocalVariable(l) => return Some(l.index()),
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => e = *base,
                Expression::Load { pointer } => e = *pointer,
                _ => return None,
            }
        }
    }
    fn walk_block(
        block: &naga::ir::Block,
        fk: FuncKey,
        arena: &Arena<Expression>,
        call_sites: &mut std::collections::HashMap<
            usize,
            Vec<(FuncKey, Vec<naga::Handle<Expression>>)>,
        >,
        stores: &mut std::collections::HashMap<(FuncKey, usize), Vec<usize>>,
        returns_map: &mut std::collections::HashMap<usize, Vec<usize>>,
    ) {
        use naga::ir::Statement as St;
        for stmt in block.iter() {
            match stmt {
                St::Call {
                    function,
                    arguments,
                    ..
                } => {
                    call_sites
                        .entry(function.index())
                        .or_default()
                        .push((fk, arguments.clone()));
                }
                St::Store { pointer, value } => {
                    if let Some(l) = root_local(arena, *pointer) {
                        stores.entry((fk, l)).or_default().push(value.index());
                    }
                }
                St::Return { value: Some(v) } => {
                    if let FuncKey::Func(f) = fk {
                        returns_map.entry(f).or_default().push(v.index());
                    }
                }
                St::Block(b) => walk_block(b, fk, arena, call_sites, stores, returns_map),
                St::If { accept, reject, .. } => {
                    walk_block(accept, fk, arena, call_sites, stores, returns_map);
                    walk_block(reject, fk, arena, call_sites, stores, returns_map);
                }
                St::Loop {
                    body, continuing, ..
                } => {
                    walk_block(body, fk, arena, call_sites, stores, returns_map);
                    walk_block(continuing, fk, arena, call_sites, stores, returns_map);
                }
                St::Switch { cases, .. } => {
                    for case in cases.iter() {
                        walk_block(&case.body, fk, arena, call_sites, stores, returns_map);
                    }
                }
                _ => {}
            }
        }
    }
    for (i, ep) in module.entry_points.iter().enumerate() {
        walk_block(
            &ep.function.body,
            FuncKey::Entry(i),
            &ep.function.expressions,
            &mut call_sites,
            &mut stores,
            &mut returns_map,
        );
        for (h, local) in ep.function.local_variables.iter() {
            if let Some(init) = local.init {
                local_inits.insert((FuncKey::Entry(i), h.index()), init.index());
            }
        }
    }
    for (h, f) in module.functions.iter() {
        walk_block(
            &f.body,
            FuncKey::Func(h.index()),
            &f.expressions,
            &mut call_sites,
            &mut stores,
            &mut returns_map,
        );
        for (lh, local) in f.local_variables.iter() {
            if let Some(init) = local.init {
                local_inits.insert((FuncKey::Func(h.index()), lh.index()), init.index());
            }
        }
    }
    let mut needed: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut visited: std::collections::HashSet<(FuncKey, usize, Vec<usize>)> =
        std::collections::HashSet::new();
    let mut stack: Vec<(FuncKey, usize, Vec<usize>)> = Vec::new();
    for (kind, fidx, eidx) in keys.iter() {
        let fk = match kind {
            0 => {
                if *fidx != entry_idx {
                    continue;
                }
                FuncKey::Entry(*fidx)
            }
            1 => FuncKey::Func(*fidx),
            _ => return Vec::new(),
        };
        stack.push((fk, *eidx, Vec::new()));
    }
    if stack.is_empty() {
        return Vec::new();
    }
    while let Some((fk, eidx, suffix)) = stack.pop() {
        if !visited.insert((fk, eidx, suffix.clone())) {
            continue;
        }
        let Some(arena) = arena_of(module, fk) else {
            return Vec::new();
        };
        let Some(expr) = arena
            .iter()
            .find(|(h, _)| h.index() == eidx)
            .map(|(_, e)| e)
        else {
            return Vec::new();
        };
        match expr {
            E::FunctionArgument(k) => match fk {
                FuncKey::Entry(ei) => {
                    if ei != entry_idx {
                        continue;
                    }
                    if *k != 0 {
                        return Vec::new();
                    }
                    let mut path = suffix.clone();
                    path.reverse();
                    let mut found = false;
                    for (mp, mloc) in &members {
                        if mp.starts_with(&path) || path.starts_with(mp) {
                            found = true;
                            if let Some(loc) = mloc {
                                needed.insert(*loc);
                            }
                        }
                    }
                    if !found {
                        return Vec::new();
                    }
                }
                FuncKey::Func(f) => {
                    let Some(sites) = call_sites.get(&f) else {
                        return Vec::new();
                    };
                    for (cfk, args) in sites {
                        let Some(a) = args.get(*k as usize) else {
                            return Vec::new();
                        };
                        stack.push((*cfk, a.index(), suffix.clone()));
                    }
                }
                FuncKey::Global => return Vec::new(),
            },
            E::AccessIndex { base, index } => {
                let mut s2 = suffix.clone();
                s2.push(*index as usize);
                stack.push((fk, base.index(), s2));
            }
            E::Access { base, index } => match &arena[*index] {
                E::Literal(lit) => {
                    let i = match lit {
                        naga::ir::Literal::I32(v) => *v as i64,
                        naga::ir::Literal::AbstractInt(v) => *v,
                        naga::ir::Literal::U32(v) => *v as i64,
                        naga::ir::Literal::U16(v) => *v as i64,
                        naga::ir::Literal::I16(v) => *v as i64,
                        _ => return Vec::new(),
                    } as usize;
                    let mut s2 = suffix.clone();
                    s2.push(i);
                    stack.push((fk, base.index(), s2));
                }
                _ => {
                    stack.push((fk, base.index(), Vec::new()));
                    stack.push((fk, index.index(), Vec::new()));
                }
            },
            E::Load { pointer } => stack.push((fk, pointer.index(), suffix)),
            E::LocalVariable(l) => {
                let mut any = false;
                if let Some(vals) = stores.get(&(fk, l.index())) {
                    any = true;
                    for v in vals {
                        stack.push((fk, *v, suffix.clone()));
                    }
                }
                if let Some(init) = local_inits.get(&(fk, l.index())) {
                    any = true;
                    stack.push((fk, *init, suffix.clone()));
                }
                if !any {
                    return Vec::new();
                }
            }
            E::CallResult(f) => {
                let Some(rets) = returns_map.get(&f.index()) else {
                    return Vec::new();
                };
                for r in rets {
                    stack.push((FuncKey::Func(f.index()), *r, suffix.clone()));
                }
            }
            E::GlobalVariable(g) => {
                if !matches!(
                    module.global_variables[*g].space,
                    naga::ir::AddressSpace::Uniform | naga::ir::AddressSpace::Handle
                ) {
                    return Vec::new();
                }
            }
            E::Derivative { expr: inner, .. } => {
                if !suffix.is_empty() {
                    return Vec::new();
                }
                stack.push((fk, inner.index(), Vec::new()));
            }
            E::Compose { components, .. } if !suffix.is_empty() => {
                let Some(c) = components.get(suffix[0]) else {
                    return Vec::new();
                };
                stack.push((fk, c.index(), suffix[1..].to_vec()));
            }
            E::Swizzle {
                vector, pattern, ..
            } if !suffix.is_empty() => {
                let Some(p) = pattern.get(suffix[0]) else {
                    return Vec::new();
                };
                let mut s2 = vec![*p as usize];
                s2.extend_from_slice(&suffix[1..]);
                stack.push((fk, vector.index(), s2));
            }
            _ => {
                if suffix.is_empty() {
                    let (children, dirty) = expr_children(expr, matches!(fk, FuncKey::Entry(_)));
                    if dirty && children.is_empty() {
                        return Vec::new();
                    }
                    for c in children {
                        stack.push((fk, c, Vec::new()));
                    }
                } else {
                    match expr {
                        E::Binary { left, right, .. } => {
                            stack.push((fk, left.index(), suffix.clone()));
                            stack.push((fk, right.index(), suffix));
                        }
                        E::Unary { expr: inner, .. } => stack.push((fk, inner.index(), suffix)),
                        E::Select {
                            condition,
                            accept,
                            reject,
                        } => {
                            stack.push((fk, condition.index(), Vec::new()));
                            stack.push((fk, accept.index(), suffix.clone()));
                            stack.push((fk, reject.index(), suffix));
                        }
                        E::As { expr: inner, .. } => stack.push((fk, inner.index(), suffix)),
                        E::Math {
                            arg,
                            arg1,
                            arg2,
                            arg3,
                            ..
                        } => {
                            stack.push((fk, arg.index(), Vec::new()));
                            if let Some(a) = arg1 {
                                stack.push((fk, a.index(), Vec::new()));
                            }
                            if let Some(a) = arg2 {
                                stack.push((fk, a.index(), Vec::new()));
                            }
                            if let Some(a) = arg3 {
                                stack.push((fk, a.index(), Vec::new()));
                            }
                        }
                        _ => {
                            let (children, dirty) =
                                expr_children(expr, matches!(fk, FuncKey::Entry(_)));
                            if dirty && children.is_empty() {
                                return Vec::new();
                            }
                            for c in children {
                                stack.push((fk, c, Vec::new()));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut out: Vec<u32> = needed.into_iter().collect();
    out.sort_unstable();
    out
}

fn pointer_root_global(
    expr: &Expression,
    arena: &Arena<Expression>,
) -> Option<Handle<naga::ir::GlobalVariable>> {
    let mut cur = expr;
    loop {
        match cur {
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                cur = &arena[*base];
            }
            Expression::GlobalVariable(g) => return Some(*g),
            _ => return None,
        }
    }
}

fn block_has_side_effects(
    block: &naga::ir::Block,
    arena: &Arena<Expression>,
    module: &Module,
) -> bool {
    block
        .iter()
        .any(|stmt| stmt_has_side_effects(stmt, arena, module))
}

fn stmt_has_side_effects(
    stmt: &naga::ir::Statement,
    arena: &Arena<Expression>,
    module: &Module,
) -> bool {
    use naga::ir::Statement::*;
    match stmt {
        ImageStore { .. } | ImageAtomic { .. } | ControlBarrier(_) | MemoryBarrier(_) => true,
        Store { pointer, .. } | Atomic { pointer, .. } => {
            match pointer_root_global(&arena[*pointer], arena) {
                Some(g) => !matches!(
                    module.global_variables[g].space,
                    naga::ir::AddressSpace::Function
                ),
                None => false,
            }
        }
        Block(b) => block_has_side_effects(b, arena, module),
        If { accept, reject, .. } => {
            block_has_side_effects(accept, arena, module)
                || block_has_side_effects(reject, arena, module)
        }
        Loop {
            body, continuing, ..
        } => {
            block_has_side_effects(body, arena, module)
                || block_has_side_effects(continuing, arena, module)
        }
        Switch { cases, .. } => cases
            .iter()
            .any(|c| block_has_side_effects(&c.body, arena, module)),
        _ => false,
    }
}

fn module_has_side_effects(module: &Module) -> bool {
    module
        .entry_points
        .iter()
        .any(|e| block_has_side_effects(&e.function.body, &e.function.expressions, module))
        || module
            .functions
            .iter()
            .any(|(_, f)| block_has_side_effects(&f.body, &f.expressions, module))
}

pub(crate) fn interp_at(
    map: &[(u32, Option<Interpolation>)],
    location: u32,
) -> Option<Interpolation> {
    match map.binary_search_by_key(&location, |(loc, _)| *loc) {
        Ok(i) => map[i].1,
        Err(_) => None,
    }
}

fn collect_interp_map(
    module: &Module,
    ty: naga::Handle<naga::ir::Type>,
    binding: Option<&Binding>,
    out: &mut Vec<(u32, Option<Interpolation>)>,
) {
    if let Some(Binding::Location {
        location,
        interpolation,
        ..
    }) = binding
    {
        if !out.iter().any(|(loc, _)| loc == location) {
            out.push((*location, *interpolation));
        }
    }
    if let naga::ir::TypeInner::Struct { members, .. } = &module.types[ty].inner {
        for m in members {
            collect_interp_map(module, m.ty, m.binding.as_ref(), out);
        }
    }
}

fn collect_draw(
    state: &Arc<DeviceState>,
    snap: &DrawSnapshot,
    draw: &Draw,
    full_dims: (u32, u32),
    draw_ordinal: u32,
    out: &mut Vec<CollectedPrim>,
) {
    let Some(pipeline) = snap.pipeline.clone() else {
        state.note_unsupported("draw without pipeline");
        return;
    };
    if matches!(draw, Draw::MeshTasks { .. }) {
        state.note_unsupported("mesh task draws");
        return;
    }
    let Some(module) = pipeline.vertex_module.module.clone() else {
        state.note_unsupported(format!(
            "vertex shader failed to parse: {:?}",
            pipeline.vertex_module.error
        ));
        return;
    };
    let Some((ventry_idx, ventry)) =
        find_entry(&module, naga::ShaderStage::Vertex, &pipeline.vertex_entry)
    else {
        state.note_unsupported(format!("vertex entry {} not found", pipeline.vertex_entry));
        return;
    };

    let (vertex_indices, instance_indices, _indexed, base_vertex, first_instance): (
        Vec<u32>,
        Vec<u32>,
        bool,
        i32,
        u32,
    ) = match draw {
        Draw::Draw {
            vertices,
            instances,
        } => (
            vertices.clone().collect(),
            instances.clone().collect(),
            false,
            0,
            instances.start,
        ),
        Draw::DrawIndexed {
            indices,
            base_vertex,
            instances,
        } => {
            let Some((ibuf, ifmt, ioff, _isz)) = &snap.index_buffer else {
                state.note_unsupported("indexed draw without index buffer");
                return;
            };
            let idx_size = match ifmt {
                wgpu::IndexFormat::Uint16 => 2,
                wgpu::IndexFormat::Uint32 => 4,
                _ => 4,
            };
            let mut idxs = Vec::new();
            for k in indices.clone() {
                let off = *ioff + (k as u64) * idx_size;
                let val = if idx_size == 2 {
                    let d = buffer_snapshot(ibuf, off, 2);
                    u16::from_le_bytes([d[0], d[1]]) as u32
                } else {
                    read_u32(ibuf, off)
                };
                idxs.push(val);
            }
            (
                idxs,
                instances.clone().collect(),
                true,
                *base_vertex,
                instances.start,
            )
        }
        _ => return,
    };

    let shared = make_shared(
        module.clone(),
        &snap.bind_groups,
        Some(&pipeline.layout),
        &pipeline.constants,
        &snap.immediates,
        None,
    );
    let vertex_handle_ptrs: Vec<usize> = pipeline
        .vertex_jit
        .as_ref()
        .map(|jit| jit.snapshot_handles(&shared.bindings))
        .unwrap_or_default();
    let vertex_uniform_snapshot: (usize, Vec<u64>) = pipeline
        .vertex_jit
        .as_ref()
        .map(|jit| jit.snapshot_uniforms(&module, &shared.bindings))
        .unwrap_or_default();
    let runner = Runner::new(shared.clone());

    let mut seq: Vec<ClipVert> =
        Vec::with_capacity(vertex_indices.len() * instance_indices.len().max(1));
    let mut seq_meta: Vec<(u32, u32)> = Vec::new(); // (vertex_index, instance_index) per seq item, flattened per instance loop below

    let ctx = Arc::new(DrawCtx {
        pipeline: pipeline.clone(),
        module: module.clone(),
        bind_groups: snap.bind_groups.clone(),
        immediates: snap.immediates.clone(),
        viewport: snap.bits.viewport.unwrap_or((
            0.0,
            0.0,
            full_dims.0 as f32,
            full_dims.1 as f32,
            0.0,
            1.0,
        )),
        scissor: snap
            .bits
            .scissor
            .unwrap_or((0, 0, full_dims.0, full_dims.1)),
        blend_constant: snap.bits.blend_constant,
        stencil_reference: snap.bits.stencil_reference,
        frag: build_frag_ctx(&pipeline, snap),
    });

    for &instance_index in &instance_indices {
        for &raw_index in &vertex_indices {
            let fetch_index = (raw_index as i32 + base_vertex) as u32;
            let vertex_index_val = fetch_index;
            let resolver = |binding: &Binding| -> Option<Val> {
                match binding {
                    Binding::BuiltIn(BuiltIn::VertexIndex) => Some(Val::U32(vertex_index_val)),
                    Binding::BuiltIn(BuiltIn::InstanceIndex) => Some(Val::U32(instance_index)),
                    Binding::BuiltIn(BuiltIn::BaseInstance) => Some(Val::U32(first_instance)),
                    Binding::BuiltIn(BuiltIn::BaseVertex) => Some(Val::I32(base_vertex)),
                    Binding::BuiltIn(BuiltIn::DrawIndex) => Some(Val::I32(draw_ordinal as i32)),
                    Binding::Location { location, .. } => {
                        decode_attribute(snap, &pipeline, *location, fetch_index, instance_index)
                    }
                    _ => None,
                }
            };
            let args: Vec<Val> = ventry
                .function
                .arguments
                .iter()
                .map(|a| build_io(&module, a.ty, a.binding.as_ref(), &resolver))
                .collect();
            let (result, killed) = match &pipeline.vertex_jit {
                Some(jit) => {
                    thread_local! {
                        static VERTEX_JIT_SCRATCH: std::cell::RefCell<(Vec<u64>, Vec<u64>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
                    }
                    VERTEX_JIT_SCRATCH.with(|scratch| {
                        let mut g = scratch.borrow_mut();
                        let (inp, outp) = &mut *g;
                        inp.clear();
                        inp.resize(jit.total_in_slots(), 0);
                        let zero = Val::U32(0);
                        let mut pos = 0usize;
                        for (i, ty) in jit.arg_tys().iter().enumerate() {
                            let v = args.get(i).unwrap_or(&zero);
                            let n = ty.lane_count();
                            crate::jit::val_to_slots_into(v, ty, &mut inp[pos..pos + n]);
                            pos += n;
                        }
                        jit.fills_deriv_packets(inp, None);
                        jit.write_uniform_snapshot(
                            inp,
                            vertex_uniform_snapshot.0,
                            &vertex_uniform_snapshot.1,
                        );
                        jit.write_handles(inp, &vertex_handle_ptrs);
                        outp.clear();
                        outp.resize(jit.out_slots(), 0);
                        let killed = jit.run_jit(inp, outp);
                        let result = jit.result_ty().map(|ty| crate::jit::slots_to_val(outp, ty));
                        (result, killed)
                    })
                }
                None => runner.run_entry_idx(ventry, ventry_idx, args),
            };
            if killed {
                seq.push(ClipVert {
                    pos: [0.0, 0.0, -2.0, 1.0],
                    varyings: empty_varyings(),
                });
                seq_meta.push((vertex_index_val, instance_index));
                continue;
            }
            let Some(result_val) = result else {
                seq.push(ClipVert {
                    pos: [0.0, 0.0, -2.0, 1.0],
                    varyings: empty_varyings(),
                });
                seq_meta.push((vertex_index_val, instance_index));
                continue;
            };
            let outputs = match &ventry.function.result {
                Some(r) => extract_io(&module, r.ty, r.binding.as_ref(), result_val),
                None => Vec::new(),
            };
            let mut pos = [0.0f32, 0.0, 0.0, 1.0];
            let mut varyings: Vec<(u32, Val)> = Vec::new();
            for (binding, val) in outputs {
                match &binding {
                    Binding::BuiltIn(BuiltIn::Position { .. }) => {
                        let e = val.flat_scalars();
                        for i in 0..4 {
                            pos[i] = e.get(i).map(|x| x.as_f32()).unwrap_or(if i == 3 {
                                1.0
                            } else {
                                0.0
                            });
                        }
                    }
                    Binding::Location { location, .. } => {
                        if let Some((_, slot)) = varyings.iter_mut().find(|(l, _)| l == location) {
                            *slot = val;
                        } else {
                            varyings.push((*location, val));
                        }
                    }
                    _ => {}
                }
            }
            seq.push(ClipVert {
                pos,
                varyings: Arc::new(varyings),
            });
            seq_meta.push((vertex_index_val, instance_index));
        }
        let _ = &seq_meta;
        // per-instance primitive assembly is handled below by processing seq slices;
        // to keep assembly correct, process this instance's chunk immediately:
        let chunk_start = seq.len().saturating_sub(vertex_indices.len());
        let chunk: Vec<ClipVert> = seq[chunk_start..].to_vec();
        assemble_collect(&ctx, &chunk, draw_ordinal, out);
        seq.truncate(chunk_start);
    }
    if instance_indices.is_empty() {
        // zero-instance draw: nothing
    }
}

fn decode_attribute(
    snap: &DrawSnapshot,
    pipeline: &RenderPipelineBody,
    location: u32,
    vertex_index: u32,
    instance_index: u32,
) -> Option<Val> {
    for (slot, layout) in pipeline.vertex_buffers.iter().enumerate() {
        let Some(layout) = layout else { continue };
        for attr in &layout.attributes {
            if attr.shader_location != location {
                continue;
            }
            let (buf, base_offset, _sz) = snap.vertex_buffers.get(slot).cloned().flatten()?;
            let elem_index = match layout.step_mode {
                wgpu::VertexStepMode::Vertex => vertex_index as u64,
                wgpu::VertexStepMode::Instance => instance_index as u64,
            };
            let off = base_offset + elem_index * layout.array_stride + attr.offset;
            let needed = vertex_format_size(attr.format);
            if needed <= 32 {
                let mut bytes = [0u8; 32];
                {
                    let data = buf.data.lock().unwrap();
                    let start = off as usize;
                    let end = (start + needed as usize).min(data.len());
                    if end > start {
                        bytes[..end - start].copy_from_slice(&data[start..end]);
                    }
                }
                return Some(decode_vertex_attr(attr.format, &bytes[..needed as usize]));
            }
            let bytes = buffer_snapshot(&buf, off, needed);
            return Some(decode_vertex_attr(attr.format, &bytes));
        }
    }
    None
}

fn vertex_format_size(format: wgpu::VertexFormat) -> u64 {
    use wgpu::VertexFormat::*;
    match format {
        Float32 | Sint32 | Uint32 => 4,
        Float32x2 | Sint32x2 | Uint32x2 => 8,
        Float32x3 | Sint32x3 | Uint32x3 => 12,
        Float32x4 | Sint32x4 | Uint32x4 => 16,
        Sint8x2 | Uint8x2 | Snorm8x2 | Unorm8x2 => 2,
        Sint8x4 | Uint8x4 | Snorm8x4 | Unorm8x4 => 4,
        Sint16x2 | Uint16x2 | Snorm16x2 | Unorm16x2 | Float16x2 => 4,
        Sint16x4 | Uint16x4 | Snorm16x4 | Unorm16x4 | Float16x4 => 8,
        _ => 4,
    }
}

#[derive(Clone)]
pub(crate) struct ScreenVert {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) depth01: f32,
    pub(crate) inv_w: f32,
    pub(crate) ndc: [f32; 2],
    pub(crate) clip: ClipVert,
}

fn assemble_collect(
    ctx: &Arc<DrawCtx>,
    seq: &[ClipVert],
    draw_ordinal: u32,
    out: &mut Vec<CollectedPrim>,
) {
    let viewport = ctx.viewport;
    let topology = ctx.pipeline.primitive.topology;
    let mut prim_index: u32 = 0;
    match topology {
        wgpu::PrimitiveTopology::TriangleList => {
            for tri in seq.chunks_exact(3) {
                prim_index += 1;
                collect_primitive(ctx, tri, prim_index, viewport, draw_ordinal, out);
            }
        }
        wgpu::PrimitiveTopology::TriangleStrip => {
            for w in seq.windows(3) {
                let local_idx = prim_index as usize;
                prim_index += 1;
                if local_idx % 2 == 0 {
                    collect_primitive(ctx, w, prim_index, viewport, draw_ordinal, out);
                } else {
                    let swapped = [w[1].clone(), w[0].clone(), w[2].clone()];
                    collect_primitive(ctx, &swapped, prim_index, viewport, draw_ordinal, out);
                }
            }
        }
        wgpu::PrimitiveTopology::LineList => {
            for seg in seq.chunks_exact(2) {
                prim_index += 1;
                collect_primitive(ctx, seg, prim_index, viewport, draw_ordinal, out);
            }
        }
        wgpu::PrimitiveTopology::LineStrip => {
            for seg in seq.windows(2) {
                prim_index += 1;
                collect_primitive(ctx, seg, prim_index, viewport, draw_ordinal, out);
            }
        }
        wgpu::PrimitiveTopology::PointList => {
            for p in seq {
                prim_index += 1;
                collect_primitive(
                    ctx,
                    std::slice::from_ref(p),
                    prim_index,
                    viewport,
                    draw_ordinal,
                    out,
                );
            }
        }
    }
}

fn collect_primitive(
    ctx: &Arc<DrawCtx>,
    prim: &[ClipVert],
    prim_index: u32,
    viewport: (f32, f32, f32, f32, f32, f32),
    draw_ordinal: u32,
    out: &mut Vec<CollectedPrim>,
) {
    let unclipped = ctx.pipeline.primitive.unclipped_depth;
    if prim.len() == 1 {
        let v = &prim[0];
        let inside = (0..if unclipped { 4 } else { 6 }).all(|p| plane_dist(v, p) >= 0.0);
        if !inside || v.pos[3] == 0.0 {
            return;
        }
        let sv = to_screen(v, viewport);
        let y0 = sv.y.floor() as i32;
        out.push(CollectedPrim {
            ctx: ctx.clone(),
            kind: PrimKind::Point(sv),
            prim_index,
            draw_ordinal,
            y0,
            y1: y0 + 1,
        });
        return;
    }
    if prim.len() == 2 {
        let Some((a, b)) = clip_segment(&prim[0], &prim[1], unclipped) else {
            return;
        };
        let sa = to_screen(&a, viewport);
        let sb = to_screen(&b, viewport);
        let y0 = sa.y.min(sb.y).floor() as i32;
        let y1 = sa.y.max(sb.y).ceil() as i32;
        out.push(CollectedPrim {
            ctx: ctx.clone(),
            kind: PrimKind::Line(sa, sb),
            prim_index,
            draw_ordinal,
            y0,
            y1: y1.max(y0 + 1),
        });
        return;
    }
    let clipped = clip_polygon(prim.to_vec(), unclipped, &lerp_clip);
    if clipped.len() < 3 {
        return;
    }
    for i in 1..clipped.len() - 1 {
        let tri = [
            clipped[0].clone(),
            clipped[i].clone(),
            clipped[i + 1].clone(),
        ];
        let verts: Vec<ScreenVert> = tri.iter().map(|v| to_screen(v, viewport)).collect();
        let area_ndc = (verts[1].ndc[0] - verts[0].ndc[0]) * (verts[2].ndc[1] - verts[0].ndc[1])
            - (verts[1].ndc[1] - verts[0].ndc[1]) * (verts[2].ndc[0] - verts[0].ndc[0]);
        if area_ndc == 0.0 {
            continue;
        }
        let front_facing = area_ndc > 0.0;
        let is_front = match ctx.pipeline.primitive.front_face {
            wgpu::FrontFace::Ccw => front_facing,
            wgpu::FrontFace::Cw => !front_facing,
        };
        match ctx.pipeline.primitive.cull_mode {
            Some(wgpu::Face::Front) if is_front => continue,
            Some(wgpu::Face::Back) if !is_front => continue,
            _ => {}
        }
        let y0 = verts
            .iter()
            .map(|v| v.y)
            .fold(f32::INFINITY, f32::min)
            .floor() as i32;
        let y1 = verts
            .iter()
            .map(|v| v.y)
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as i32;
        out.push(CollectedPrim {
            ctx: ctx.clone(),
            kind: PrimKind::Tri(
                [verts[0].clone(), verts[1].clone(), verts[2].clone()],
                is_front,
            ),
            prim_index,
            draw_ordinal,
            y0,
            y1: y1.max(y0 + 1),
        });
    }
}

fn clip_segment(a: &ClipVert, b: &ClipVert, unclipped_depth: bool) -> Option<(ClipVert, ClipVert)> {
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    let last = if unclipped_depth { 4 } else { 6 };
    for plane in 0..last {
        let d0 = plane_dist(a, plane);
        let d1 = plane_dist(b, plane);
        let dd = d1 - d0;
        if dd == 0.0 {
            if d0 < 0.0 {
                return None;
            }
            continue;
        }
        let t = -d0 / dd;
        if dd > 0.0 {
            t0 = t0.max(t);
        } else {
            t1 = t1.min(t);
        }
        if t0 > t1 {
            return None;
        }
    }
    Some((lerp_clip(a, b, t0), lerp_clip(a, b, t1)))
}

fn to_screen(v: &ClipVert, viewport: (f32, f32, f32, f32, f32, f32)) -> ScreenVert {
    let (vx, vy, vw, vh, vmin, vmax) = viewport;
    let w = v.pos[3];
    let inv_w = if w != 0.0 { 1.0 / w } else { 0.0 };
    let ndcx = if w != 0.0 { v.pos[0] * inv_w } else { 0.0 };
    let ndcy = if w != 0.0 { v.pos[1] * inv_w } else { 0.0 };
    let ndcz = if w != 0.0 { v.pos[2] * inv_w } else { 0.0 };
    ScreenVert {
        x: vx + (ndcx * 0.5 + 0.5) * vw,
        y: vy + (0.5 - ndcy * 0.5) * vh,
        depth01: vmin + (ndcz * 0.5 + 0.5) * (vmax - vmin),
        inv_w,
        ndc: [ndcx, ndcy],
        clip: v.clone(),
    }
}

pub(crate) fn bary_at_pixel(verts: &[ScreenVert; 3], inv_area: f32, px: i32, py: i32) -> [f32; 3] {
    let cx = px as f32 + 0.5;
    let cy = py as f32 + 0.5;
    let l0 =
        ((verts[1].x - cx) * (verts[2].y - cy) - (verts[1].y - cy) * (verts[2].x - cx)) * inv_area;
    let l1 =
        ((verts[2].x - cx) * (verts[0].y - cy) - (verts[2].y - cy) * (verts[0].x - cx)) * inv_area;
    [l0, l1, 1.0 - l0 - l1]
}

fn row_span_cover(
    verts: &[ScreenVert; 3],
    inv_area: f32,
    py: i32,
    min_x: i32,
    max_x: i32,
) -> Option<(i32, i32)> {
    let inside = |px: i32| {
        bary_at_pixel(verts, inv_area, px, py)
            .iter()
            .all(|l| *l >= 0.0)
    };
    let b0 = bary_at_pixel(verts, inv_area, min_x, py);
    let slopes = [
        (verts[1].y - verts[2].y) * inv_area,
        (verts[2].y - verts[0].y) * inv_area,
        (verts[0].y - verts[1].y) * inv_area,
    ];
    let mut lo = min_x as f32;
    let mut hi = max_x as f32;
    for i in 0..3 {
        let sl = slopes[i];
        if sl > 1e-12 {
            let cross = (min_x as f32 + 0.5) - b0[i] / sl - 0.5;
            if cross > lo {
                lo = cross;
            }
        } else if sl < -1e-12 {
            let cross = (min_x as f32 + 0.5) - b0[i] / sl - 0.5;
            if cross < hi {
                hi = cross;
            }
        }
    }
    let mut x0 = (lo.ceil() as i32).clamp(min_x, max_x);
    let mut x1 = ((hi.floor() as i32) + 1).clamp(min_x, max_x);
    while x0 < max_x && !inside(x0) {
        x0 += 1;
    }
    while x0 > min_x && inside(x0 - 1) {
        x0 -= 1;
    }
    while x1 > min_x && !inside(x1 - 1) {
        x1 -= 1;
    }
    while x1 < max_x && inside(x1) {
        x1 += 1;
    }
    if x1 <= x0 { None } else { Some((x0, x1)) }
}

fn solid_samples_targets(
    ctx: &DrawCtx,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
) -> bool {
    let mut tex_ids: Vec<usize> = Vec::new();
    for t in targets.iter().flatten() {
        tex_ids.push(Arc::as_ptr(&t.tex) as usize);
    }
    if let Some(dt) = depth_target {
        tex_ids.push(Arc::as_ptr(&dt.tex) as usize);
    }
    if tex_ids.is_empty() {
        return false;
    }
    for (body, _) in ctx.bind_groups.values() {
        for r in body.entries.values() {
            if let BoundResource::TextureView(v) = r {
                if tex_ids.contains(&(Arc::as_ptr(&v.texture) as usize)) {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) enum SpanFill {
    Solid {
        lo: i32,
        hi: i32,
        outcome: FragOutcome,
    },
    Affine {
        lo: i32,
        hi: i32,
        xa: i32,
        xb: i32,
        a: FragOutcome,
        b: FragOutcome,
    },
}

impl SpanFill {
    fn range(&self) -> (i32, i32) {
        match self {
            SpanFill::Solid { lo, hi, .. } => (*lo, *hi),
            SpanFill::Affine { lo, hi, .. } => (*lo, *hi),
        }
    }
}

fn probe_row_span(
    ctx: &DrawCtx,
    verts: &[ScreenVert; 3],
    inv_area: f32,
    py: i32,
    x0: i32,
    x1: i32,
    prim_index: u32,
    front_is_front: bool,
    cache: &mut Vec<((i32, i32), FragOutcome)>,
    template: Option<&PacketTemplate>,
    shape: Option<&ShapeParams>,
) -> Option<SpanFill> {
    if x1 - x0 < 48 {
        return None;
    }
    let inset = if ctx.frag.probe_no_deriv { 4 } else { 2 };
    let fill_lo = x0 + inset;
    let fill_hi = x1 - inset;
    let mid = (fill_lo + fill_hi) / 2;
    let q1 = fill_lo + (fill_hi - fill_lo) / 4;
    let q3 = fill_lo + (fill_hi - fill_lo) * 3 / 4;
    let mut probes: Vec<i32> = if shape.is_some() {
        vec![fill_lo + 1, fill_hi - 2, mid]
    } else {
        vec![fill_lo + 1, fill_hi - 2, mid, q1, q3]
    };
    probes.sort_unstable();
    probes.dedup();
    let mut outcomes: Vec<FragOutcome> = Vec::new();
    let mut all_killed = true;
    let mut any_killed = false;
    let mut failed = false;
    let jit_probed = if ctx.frag.jit.is_some() {
        match frag_setup(ctx) {
            Some(setup) => {
                let mut last_origin: Option<i32> = None;
                let mut last_outcomes: [Option<FragOutcome>; 4] = [None, None, None, None];
                let mut ok = true;
                for &px in &probes {
                    let cached = cache
                        .iter()
                        .find(|((cx, cy), _)| *cx == px && *cy == py)
                        .map(|(_, o)| o.clone());
                    let outcome = if let Some(o) = cached {
                        Some(o)
                    } else if last_origin == Some(px - 1) {
                        last_outcomes.get(1).cloned().flatten()
                    } else if !ctx.frag.has_deriv || ctx.frag.tile_ok {
                        let bary = bary_at_pixel(verts, inv_area, px, py);
                        let centre = if shape.is_some() && depth_value_unused(ctx) {
                            cheap_centre(verts, px, py)
                        } else {
                            interp_screen(verts, bary)
                        };
                        let o = if ctx.frag.probe_no_deriv {
                            crate::shade::execute_probe_no_deriv(
                                ctx,
                                verts,
                                bary,
                                &centre,
                                px as u32,
                                py as u32,
                                prim_index,
                                front_is_front,
                                template,
                                shape,
                            )
                        } else {
                            execute_once(
                                ctx,
                                verts,
                                bary,
                                &centre,
                                px as u32,
                                py as u32,
                                prim_index,
                                front_is_front,
                                template,
                                shape,
                            )
                        };
                        if let Some(oc) = &o {
                            cache.push(((px, py), oc.clone()));
                        }
                        o
                    } else {
                        let mut pixels: [Option<TilePixel>; 4] = [None, None, None, None];
                        for (i, (dx, dy)) in [(0i32, 0i32), (1, 0), (0, 1), (1, 1)]
                            .into_iter()
                            .enumerate()
                        {
                            let bary = bary_at_pixel(verts, inv_area, px + dx, py + dy);
                            pixels[i] = Some(TilePixel {
                                px: (px + dx) as u32,
                                py: (py + dy) as u32,
                                bary,
                                centre: interp_screen(verts, bary),
                            });
                        }
                        let outs = execute_tile(
                            ctx,
                            &setup,
                            verts,
                            &pixels,
                            prim_index,
                            front_is_front,
                            template,
                            shape,
                        );
                        for (oi, o) in outs.iter().enumerate() {
                            if let (Some(o), Some(tp)) = (o, &pixels[oi]) {
                                cache.push(((tp.px as i32, tp.py as i32), o.clone()));
                            }
                        }
                        last_origin = Some(px);
                        last_outcomes = outs;
                        last_outcomes.first().cloned().flatten()
                    };
                    match outcome {
                        Some(o) => {
                            if o.killed {
                                any_killed = true;
                            } else {
                                all_killed = false;
                            }
                            if o.failed {
                                failed = true;
                            }
                            outcomes.push(o);
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                ok
            }
            None => false,
        }
    } else {
        false
    };
    if !jit_probed {
        outcomes.clear();
        all_killed = true;
        any_killed = false;
        failed = false;
        for &px in &probes {
            let bary = bary_at_pixel(verts, inv_area, px, py);
            let centre = if shape.is_some() && depth_value_unused(ctx) {
                cheap_centre(verts, px, py)
            } else {
                interp_screen(verts, bary)
            };
            match execute_once(
                ctx,
                verts,
                bary,
                &centre,
                px as u32,
                py as u32,
                prim_index,
                front_is_front,
                template,
                shape,
            ) {
                Some(o) => {
                    if o.killed {
                        any_killed = true;
                    } else {
                        all_killed = false;
                    }
                    if o.failed {
                        failed = true;
                    }
                    outcomes.push(o);
                }
                None => {
                    failed = true;
                    all_killed = false;
                }
            }
        }
    }
    let _ = (all_killed, any_killed, fill_lo, fill_hi);
    if failed || outcomes.len() != probes.len() || probes.len() < 2 {
        return None;
    }
    let mut best: (usize, usize) = (0, 0);
    let mut run_start = 0usize;
    for i in 1..=probes.len() {
        if i == probes.len() || !outcomes_equal(&outcomes[i], &outcomes[run_start]) {
            if probes[i - 1] - probes[run_start] > probes[best.1] - probes[best.0] {
                best = (run_start, i - 1);
            }
            run_start = i;
        }
    }
    let (bi, bj) = best;
    if bj > bi {
        let seg_lo = probes[bi];
        let seg_hi = probes[bj] + 1;
        if seg_hi - seg_lo >= 8 {
            let outcome = outcomes.into_iter().nth(bi).unwrap();
            if ctx.frag.probe_no_deriv {
                if seg_hi - seg_lo >= 12 {
                    return Some(SpanFill::Solid {
                        lo: seg_lo + 2,
                        hi: seg_hi - 2,
                        outcome,
                    });
                }
                return None;
            }
            return Some(SpanFill::Solid {
                lo: seg_lo,
                hi: seg_hi,
                outcome,
            });
        }
    }
    if ctx.frag.probe_no_deriv {
        return None;
    }
    if let Some(ds) = &ctx.pipeline.depth_stencil {
        let keep = |s: &wgpu::StencilFaceState| {
            s.fail_op == wgpu::StencilOperation::Keep
                && s.pass_op == wgpu::StencilOperation::Keep
                && s.depth_fail_op == wgpu::StencilOperation::Keep
        };
        if !(keep(&ds.stencil.front) && keep(&ds.stencil.back)) {
            return None;
        }
    }
    static AFFINE_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *AFFINE_DISABLED
        .get_or_init(|| std::env::var("RECWGPU_DISABLE_AFFINE").as_deref() == Ok("1"))
    {
        return None;
    }
    let eligible = |o: &FragOutcome| {
        !o.killed
            && !o.failed
            && o.colors.len() == 1
            && o.second.is_empty()
            && o.frag_depth.is_none()
    };
    let mut best_affine: Option<(usize, usize)> = None;
    let mut run_start = 0usize;
    for i in 1..=probes.len() {
        if i == probes.len() || !eligible(&outcomes[i]) || !eligible(&outcomes[run_start]) {
            if eligible(&outcomes[run_start])
                && i - run_start >= 3
                && probes[i - 1] - probes[run_start] >= 15
            {
                let better = match best_affine {
                    None => true,
                    Some((ba, bj)) => probes[i - 1] - probes[run_start] > probes[bj] - probes[ba],
                };
                if better {
                    best_affine = Some((run_start, i - 1));
                }
            }
            run_start = i;
        }
    }
    let (ai, aj) = best_affine?;
    let xa = probes[ai];
    let xb = probes[aj];
    let ca = outcomes[ai].colors[0].1;
    let cb = outcomes[aj].colors[0].1;
    for k in ai + 1..aj {
        let t = (probes[k] - xa) as f32 / (xb - xa) as f32;
        let oc = outcomes[k].colors[0].1;
        for ch in 0..4 {
            let pred = ca[ch] + (cb[ch] - ca[ch]) * t;
            let err = (pred - oc[ch]).abs();
            if !(err <= 1e-3) {
                return None;
            }
        }
    }
    let a = outcomes[ai].clone();
    let b = outcomes[aj].clone();
    Some(SpanFill::Affine {
        lo: xa,
        hi: xb + 1,
        xa,
        xb,
        a,
        b,
    })
}

fn rasterize_triangle_band(
    state: &Arc<DeviceState>,
    ctx: &DrawCtx,
    tri: &[ScreenVert; 3],
    front_is_front: bool,
    prim_index: u32,
    targets: &[Option<TargetInfo>],
    depth_target: Option<&TargetInfo>,
    occlusion_counter: &Arc<AtomicU64>,
    band: Option<(i32, i32)>,
) {
    let area2_screen = (tri[1].x - tri[0].x) * (tri[2].y - tri[0].y)
        - (tri[1].y - tri[0].y) * (tri[2].x - tri[0].x);
    if area2_screen == 0.0 {
        return;
    }
    let mut owned_verts;
    let verts: &[ScreenVert; 3] = if area2_screen < 0.0 {
        owned_verts = [tri[0].clone(), tri[2].clone(), tri[1].clone()];
        &owned_verts
    } else {
        tri
    };
    let (tw, th) = targets
        .iter()
        .flatten()
        .next()
        .map(|t| t.tex.level_dims(t.mip))
        .map(|(w, h, _)| (w, h))
        .or_else(|| {
            depth_target.map(|t| {
                let (w, h, _) = t.tex.level_dims(t.mip);
                (w, h)
            })
        })
        .unwrap_or((0, 0));
    let mut min_y = (verts
        .iter()
        .map(|v| v.y)
        .fold(f32::INFINITY, f32::min)
        .floor() as i32)
        .max(ctx.scissor.1 as i32)
        .max(0);
    let mut max_y = (verts
        .iter()
        .map(|v| v.y)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as i32)
        .min(ctx.scissor.1 as i32 + ctx.scissor.3 as i32)
        .min(th as i32);
    if let Some((by0, by1)) = band {
        min_y = min_y.max(by0);
        max_y = max_y.min(by1);
    }
    let min_x = (verts
        .iter()
        .map(|v| v.x)
        .fold(f32::INFINITY, f32::min)
        .floor() as i32)
        .max(ctx.scissor.0 as i32)
        .max(0);
    let max_x = (verts
        .iter()
        .map(|v| v.x)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as i32)
        .min(ctx.scissor.0 as i32 + ctx.scissor.2 as i32)
        .min(tw as i32);
    let area = (verts[1].x - verts[0].x) * (verts[2].y - verts[0].y)
        - (verts[1].y - verts[0].y) * (verts[2].x - verts[0].x);
    if area == 0.0 || min_x >= max_x || min_y >= max_y {
        return;
    }
    let inv_area = 1.0 / area;
    let shape = build_shape_params(ctx, verts);
    let packet_template = if shape.is_some() {
        None
    } else {
        frag_setup(ctx)
            .and_then(|setup| build_packet_template(ctx, &setup, verts, prim_index, front_is_front))
    };
    let cheap = shape.is_some() && depth_value_unused(ctx);
    let row_kernel = shape.is_some() && kernel_row_ok(ctx, targets, depth_target);
    let depth_bias = match (depth_target, ctx.pipeline.depth_stencil.as_ref()) {
        (Some(dt), Some(ds)) => depth_bias_const(&verts, ds, dt.tex.format),
        _ => 0.0,
    };
    if ctx.frag.solid
        && area.abs() >= 1e-12
        && solid_span_depth_ok(ctx, depth_target)
        && !solid_samples_targets(ctx, targets, depth_target)
    {
        let mut spans: Vec<(i32, i32, i32)> = Vec::new();
        for py in min_y..max_y {
            if let Some((x0, x1)) = row_span_cover(&verts, inv_area, py, min_x, max_x) {
                spans.push((py, x0, x1));
            }
        }
        if spans.is_empty() {
            return;
        }
        let (py0, x00, _) = spans[0];
        let bary0 = bary_at_pixel(&verts, inv_area, x00, py0);
        let centre0 = interp_screen(verts, bary0);
        let Some(outcome) = execute_once(
            ctx,
            &verts,
            bary0,
            &centre0,
            x00 as u32,
            py0 as u32,
            prim_index,
            front_is_front,
            packet_template.as_ref(),
            shape.as_ref(),
        ) else {
            return;
        };
        if outcome.killed || outcome.failed {
            return;
        }
        for (py, x0, x1) in spans {
            shade_solid_span(
                ctx,
                &verts,
                &outcome,
                x0 as u32,
                x1 as u32,
                py as u32,
                targets,
                depth_target,
                occlusion_counter,
                front_is_front,
            );
        }
        return;
    }
    if ctx.frag.probe_span
        && !ctx.frag.tile_ok
        && area.abs() >= 1e-12
        && solid_span_depth_ok(ctx, depth_target)
        && !solid_samples_targets(ctx, targets, depth_target)
    {
        if ctx.frag.interval_ok {
            let mut first: Option<(i32, i32)> = None;
            for py in min_y..max_y {
                if let Some((x0, _)) = row_span_cover(&verts, inv_area, py, min_x, max_x) {
                    first = Some((py, x0));
                    break;
                }
            }
            if let Some((fpy, fx0)) = first {
                if let Some(outcome) = try_interval_fill(
                    ctx,
                    &verts,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    fx0,
                    fpy,
                    prim_index,
                    front_is_front,
                    packet_template.as_ref(),
                    shape.as_ref(),
                )
                .filter(|o| !o.killed)
                {
                    for py in min_y..max_y {
                        if let Some((x0, x1)) = row_span_cover(&verts, inv_area, py, min_x, max_x) {
                            shade_solid_span(
                                ctx,
                                &verts,
                                &outcome,
                                x0 as u32,
                                x1 as u32,
                                py as u32,
                                targets,
                                depth_target,
                                occlusion_counter,
                                front_is_front,
                            );
                        }
                    }
                    return;
                }
            }
        }
        let mut probe_cache: Vec<((i32, i32), FragOutcome)> = Vec::new();
        for py in min_y..max_y {
            if (py - min_y) % 2 == 0 {
                probe_cache.clear();
            }
            let Some((x0, x1)) = row_span_cover(&verts, inv_area, py, min_x, max_x) else {
                continue;
            };
            let analytic_fill = shape
                .as_ref()
                .and_then(|sp| analytic_rect_span(sp, &verts, inv_area, py, x0, x1));
            if analytic_fill.is_none() && ctx.frag.interval_ok && x1 - x0 >= 48 {
                if let Some(outcome) = try_interval_fill(
                    ctx,
                    &verts,
                    x0,
                    x1,
                    py,
                    py + 1,
                    x0,
                    py,
                    prim_index,
                    front_is_front,
                    packet_template.as_ref(),
                    shape.as_ref(),
                ) {
                    if !outcome.killed {
                        shade_solid_span(
                            ctx,
                            &verts,
                            &outcome,
                            x0 as u32,
                            x1 as u32,
                            py as u32,
                            targets,
                            depth_target,
                            occlusion_counter,
                            front_is_front,
                        );
                    }
                    continue;
                }
            }
            let legacy_row = |rx0: i32, rx1: i32, rpy: i32, rverts: &[ScreenVert; 3]| {
                if row_kernel {
                    if let Some(sp) = shape.as_ref() {
                        shade_kernel_row(
                            ctx,
                            rverts,
                            sp,
                            inv_area,
                            rpy as u32,
                            rx0 as u32,
                            rx1 as u32,
                            targets,
                            depth_target,
                            occlusion_counter,
                            front_is_front,
                        );
                    }
                    return;
                }
                for px in rx0..rx1 {
                    let bary = bary_at_pixel(rverts, inv_area, px, rpy);
                    let centre = if cheap {
                        cheap_centre(rverts, px, rpy)
                    } else {
                        interp_screen(rverts, bary)
                    };
                    shade_and_write(
                        state,
                        ctx,
                        rverts,
                        bary,
                        &centre,
                        px as u32,
                        rpy as u32,
                        prim_index,
                        targets,
                        depth_target,
                        occlusion_counter,
                        front_is_front,
                        packet_template.as_ref(),
                        depth_bias,
                        shape.as_ref(),
                    );
                }
            };
            if let Some((alo, ahi, aoutcome)) = analytic_fill {
                legacy_row(x0, alo, py, &verts);
                if !aoutcome.killed {
                    shade_solid_span(
                        ctx,
                        &verts,
                        &aoutcome,
                        alo as u32,
                        ahi as u32,
                        py as u32,
                        targets,
                        depth_target,
                        occlusion_counter,
                        front_is_front,
                    );
                }
                legacy_row(ahi, x1, py, &verts);
                continue;
            }
            match probe_row_span(
                ctx,
                &verts,
                inv_area,
                py,
                x0,
                x1,
                prim_index,
                front_is_front,
                &mut probe_cache,
                packet_template.as_ref(),
                shape.as_ref(),
            ) {
                Some(SpanFill::Solid {
                    lo: fill_lo,
                    hi: fill_hi,
                    outcome,
                }) => {
                    legacy_row(x0, fill_lo, py, &verts);
                    if !outcome.killed {
                        shade_solid_span(
                            ctx,
                            &verts,
                            &outcome,
                            fill_lo as u32,
                            fill_hi as u32,
                            py as u32,
                            targets,
                            depth_target,
                            occlusion_counter,
                            front_is_front,
                        );
                    }
                    legacy_row(fill_hi, x1, py, &verts);
                }
                Some(SpanFill::Affine {
                    lo: fill_lo,
                    hi: fill_hi,
                    xa,
                    xb,
                    a,
                    b,
                }) => {
                    legacy_row(x0, fill_lo, py, &verts);
                    shade_affine_span(
                        ctx,
                        &verts,
                        &a,
                        &b,
                        xa,
                        xb,
                        fill_lo as u32,
                        fill_hi as u32,
                        py as u32,
                        targets,
                        depth_target,
                        occlusion_counter,
                    );
                    legacy_row(fill_hi, x1, py, &verts);
                }
                None => legacy_row(x0, x1, py, &verts),
            }
        }
        return;
    }
    if ctx.frag.tile_ok && area.abs() >= 1e-12 {
        let probe_ok = ctx.frag.probe_span
            && solid_span_depth_ok(ctx, depth_target)
            && !solid_samples_targets(ctx, targets, depth_target);
        let interval_gate = ctx.frag.interval_ok
            && solid_span_depth_ok(ctx, depth_target)
            && !solid_samples_targets(ctx, targets, depth_target);
        if interval_gate {
            let mut first: Option<(i32, i32)> = None;
            for py in min_y..max_y {
                if let Some((x0, _)) = row_span_cover(&verts, inv_area, py, min_x, max_x) {
                    first = Some((py, x0));
                    break;
                }
            }
            if let Some((fpy, fx0)) = first {
                if let Some(outcome) = try_interval_fill(
                    ctx,
                    &verts,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    fx0,
                    fpy,
                    prim_index,
                    front_is_front,
                    packet_template.as_ref(),
                    shape.as_ref(),
                )
                .filter(|o| !o.killed)
                {
                    for py in min_y..max_y {
                        if let Some((x0, x1)) = row_span_cover(&verts, inv_area, py, min_x, max_x) {
                            shade_solid_span(
                                ctx,
                                &verts,
                                &outcome,
                                x0 as u32,
                                x1 as u32,
                                py as u32,
                                targets,
                                depth_target,
                                occlusion_counter,
                                front_is_front,
                            );
                        }
                    }
                    return;
                }
            }
        }
        let mut ty = min_y;
        while ty < max_y {
            let mut probe_cache: Vec<((i32, i32), FragOutcome)> = Vec::new();
            let mut fills: [Option<SpanFill>; 2] = std::array::from_fn(|_| None);
            if probe_ok {
                for (ri, py) in [ty, ty + 1].iter().enumerate() {
                    let py = *py;
                    if py >= max_y {
                        continue;
                    }
                    let Some((x0, x1)) = row_span_cover(&verts, inv_area, py, min_x, max_x) else {
                        continue;
                    };
                    let analytic_fill = shape
                        .as_ref()
                        .and_then(|sp| analytic_rect_span(sp, &verts, inv_area, py, x0, x1))
                        .map(|(lo, hi, outcome)| SpanFill::Solid { lo, hi, outcome });
                    if let Some(fill) = analytic_fill {
                        fills[ri] = Some(fill);
                    } else {
                        let interval_fill = if ctx.frag.interval_ok && x1 - x0 >= 48 {
                            try_interval_fill(
                                ctx,
                                &verts,
                                x0,
                                x1,
                                py,
                                py + 1,
                                x0,
                                py,
                                prim_index,
                                front_is_front,
                                packet_template.as_ref(),
                                shape.as_ref(),
                            )
                            .filter(|o| !o.killed)
                        } else {
                            None
                        };
                        if let Some(outcome) = interval_fill {
                            fills[ri] = Some(SpanFill::Solid {
                                lo: x0,
                                hi: x1,
                                outcome,
                            });
                        } else if let Some(fill) = probe_row_span(
                            ctx,
                            &verts,
                            inv_area,
                            py,
                            x0,
                            x1,
                            prim_index,
                            front_is_front,
                            &mut probe_cache,
                            packet_template.as_ref(),
                            shape.as_ref(),
                        ) {
                            fills[ri] = Some(fill);
                        }
                    }
                }
            }
            if row_kernel {
                let sp = shape.as_ref().unwrap();
                for dy in 0..2i32 {
                    let py = ty + dy;
                    if py >= max_y {
                        continue;
                    }
                    let fill_range = fills[dy as usize].as_ref().map(|f| f.range());
                    let mut px = min_x;
                    while px < max_x {
                        if let Some((flo, fhi)) = fill_range {
                            if px >= flo && px < fhi {
                                px += 1;
                                continue;
                            }
                        }
                        let bary = bary_at_pixel(&verts, inv_area, px, py);
                        if bary.iter().any(|l| *l < 0.0) {
                            px += 1;
                            continue;
                        }
                        let rs = px;
                        while px < max_x {
                            if let Some((flo, fhi)) = fill_range {
                                if px >= flo && px < fhi {
                                    break;
                                }
                            }
                            let bary = bary_at_pixel(&verts, inv_area, px, py);
                            if bary.iter().any(|l| *l < 0.0) {
                                break;
                            }
                            px += 1;
                        }
                        shade_kernel_row(
                            ctx,
                            &verts,
                            sp,
                            inv_area,
                            py as u32,
                            rs as u32,
                            px as u32,
                            targets,
                            depth_target,
                            occlusion_counter,
                            front_is_front,
                        );
                    }
                }
            } else {
                let mut tx = min_x;
                while tx < max_x {
                    let mut pixels: [Option<TilePixel>; 4] = [None, None, None, None];
                    for (i, (dx, dy)) in [(0i32, 0i32), (1, 0), (0, 1), (1, 1)]
                        .into_iter()
                        .enumerate()
                    {
                        let px = tx + dx;
                        let py = ty + dy;
                        if px >= max_x || py >= max_y {
                            continue;
                        }
                        if let Some(fill) = &fills[dy as usize] {
                            let (flo, fhi) = fill.range();
                            if px >= flo && px < fhi {
                                continue;
                            }
                        }
                        let cx = px as f32 + 0.5;
                        let cy = py as f32 + 0.5;
                        let l0 = ((verts[1].x - cx) * (verts[2].y - cy)
                            - (verts[1].y - cy) * (verts[2].x - cx))
                            * inv_area;
                        let l1 = ((verts[2].x - cx) * (verts[0].y - cy)
                            - (verts[2].y - cy) * (verts[0].x - cx))
                            * inv_area;
                        let l2 = 1.0 - l0 - l1;
                        if l0 < 0.0 || l1 < 0.0 || l2 < 0.0 {
                            continue;
                        }
                        let bary = [l0, l1, l2];
                        let centre = if cheap {
                            cheap_centre(&verts, px, py)
                        } else {
                            interp_screen(verts, bary)
                        };
                        pixels[i] = Some(TilePixel {
                            px: px as u32,
                            py: py as u32,
                            bary,
                            centre,
                        });
                    }
                    shade_quad_tile(
                        ctx,
                        &verts,
                        pixels,
                        prim_index,
                        front_is_front,
                        targets,
                        depth_target,
                        occlusion_counter,
                        packet_template.as_ref(),
                        depth_bias,
                        shape.as_ref(),
                    );
                    tx += 2;
                }
            }
            for (ri, fill) in fills.into_iter().enumerate() {
                match fill {
                    Some(SpanFill::Solid {
                        lo: flo,
                        hi: fhi,
                        outcome,
                    }) => {
                        if outcome.killed {
                            continue;
                        }
                        shade_solid_span(
                            ctx,
                            &verts,
                            &outcome,
                            flo as u32,
                            fhi as u32,
                            (ty + ri as i32) as u32,
                            targets,
                            depth_target,
                            occlusion_counter,
                            front_is_front,
                        );
                    }
                    Some(SpanFill::Affine {
                        lo: flo,
                        hi: fhi,
                        xa,
                        xb,
                        a,
                        b,
                    }) => {
                        shade_affine_span(
                            ctx,
                            &verts,
                            &a,
                            &b,
                            xa,
                            xb,
                            flo as u32,
                            fhi as u32,
                            (ty + ri as i32) as u32,
                            targets,
                            depth_target,
                            occlusion_counter,
                        );
                    }
                    None => {}
                }
            }
            ty += 2;
        }
        return;
    }
    if row_kernel {
        let sp = shape.as_ref().unwrap();
        for py in min_y..max_y {
            let mut px = min_x;
            while px < max_x {
                let bary = bary_at_pixel(&verts, inv_area, px, py);
                if bary.iter().any(|l| *l < 0.0) {
                    px += 1;
                    continue;
                }
                let rs = px;
                while px < max_x {
                    let bary = bary_at_pixel(&verts, inv_area, px, py);
                    if bary.iter().any(|l| *l < 0.0) {
                        break;
                    }
                    px += 1;
                }
                shade_kernel_row(
                    ctx,
                    &verts,
                    sp,
                    inv_area,
                    py as u32,
                    rs as u32,
                    px as u32,
                    targets,
                    depth_target,
                    occlusion_counter,
                    front_is_front,
                );
            }
        }
        return;
    }
    for py in min_y..max_y {
        for px in min_x..max_x {
            let cx = px as f32 + 0.5;
            let cy = py as f32 + 0.5;
            let l0 = ((verts[1].x - cx) * (verts[2].y - cy)
                - (verts[1].y - cy) * (verts[2].x - cx))
                * inv_area;
            let l1 = ((verts[2].x - cx) * (verts[0].y - cy)
                - (verts[2].y - cy) * (verts[0].x - cx))
                * inv_area;
            let l2 = 1.0 - l0 - l1;
            if l0 < 0.0 || l1 < 0.0 || l2 < 0.0 {
                continue;
            }
            let bary = [l0, l1, l2];
            let centre = if cheap {
                cheap_centre(&verts, px, py)
            } else {
                interp_screen(verts, bary)
            };
            shade_and_write(
                state,
                ctx,
                &verts,
                bary,
                &centre,
                px as u32,
                py as u32,
                prim_index,
                targets,
                depth_target,
                occlusion_counter,
                front_is_front,
                packet_template.as_ref(),
                depth_bias,
                shape.as_ref(),
            );
        }
    }
}

fn depth_value_unused(ctx: &DrawCtx) -> bool {
    match ctx.pipeline.depth_stencil.as_ref() {
        None => true,
        Some(ds) => {
            matches!(ds.depth_compare, None | Some(wgpu::CompareFunction::Always))
                && !ds.depth_write_enabled.unwrap_or(false)
        }
    }
}

fn cheap_centre(verts: &[ScreenVert; 3], px: i32, py: i32) -> ScreenVert {
    ScreenVert {
        x: px as f32 + 0.5,
        y: py as f32 + 0.5,
        depth01: verts[0].depth01,
        inv_w: verts[0].inv_w,
        ndc: [0.0, 0.0],
        clip: ClipVert {
            pos: verts[0].clip.pos,
            varyings: empty_varyings(),
        },
    }
}

fn interp_screen(verts: &[ScreenVert], bary: [f32; 3]) -> ScreenVert {
    let den = bary[0] * verts[0].inv_w + bary[1] * verts[1].inv_w + bary[2] * verts[2].inv_w;
    let inv_w = den;
    let mix = |a: &dyn Fn(&ScreenVert) -> f32| -> f32 {
        (bary[0] * a(&verts[0]) * verts[0].inv_w
            + bary[1] * a(&verts[1]) * verts[1].inv_w
            + bary[2] * a(&verts[2]) * verts[2].inv_w)
            / if den != 0.0 { den } else { 1.0 }
    };
    let mix_lin = |a: &dyn Fn(&ScreenVert) -> f32| -> f32 {
        bary[0] * a(&verts[0]) + bary[1] * a(&verts[1]) + bary[2] * a(&verts[2])
    };
    ScreenVert {
        x: mix_lin(&|v| v.x),
        y: mix_lin(&|v| v.y),
        depth01: mix(&|v| v.depth01),
        inv_w,
        ndc: [mix_lin(&|v| v.ndc[0]), mix_lin(&|v| v.ndc[1])],
        clip: ClipVert {
            pos: verts[0].clip.pos,
            varyings: empty_varyings(),
        },
    }
}

pub(crate) use crate::shade::{
    FragOutcome, PacketTemplate, ShapeParams, TilePixel, analytic_rect_span, build_packet_template,
    build_shape_params, depth_bias_const, execute_once, execute_tile, frag_setup, kernel_row_ok,
    outcomes_equal, present_surface, shade_affine_span, shade_and_write, shade_kernel_row,
    shade_quad_tile, shade_solid_span, solid_span_depth_ok, try_interval_fill,
};
