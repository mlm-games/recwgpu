use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use wgpu::custom::*;

use crate::objects::*;
use crate::types::*;

#[derive(Debug)]
pub struct CommandEncoderWrapper {
    pub buffer: Arc<CommandBufferBody>,
}

#[derive(Debug)]
pub struct CommandBufferWrapper {
    pub buffer: Arc<CommandBufferBody>,
}

impl CommandBufferInterface for CommandBufferWrapper {}

fn set_bg(
    map: &mut HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    index: u32,
    bg: Option<&DispatchBindGroup>,
    offsets: &[wgpu::DynamicOffset],
) {
    match bg {
        Some(bg) => {
            let body = bg
                .as_custom::<BindGroupWrapper>()
                .expect("recwgpu: bind group is not custom")
                .inner
                .clone();
            map.insert(index, (body, offsets.to_vec()));
        }
        None => {
            map.remove(&index);
        }
    }
}

#[derive(Debug)]
pub struct BindGroupWrapper {
    pub inner: Arc<BindGroupBody>,
}

impl BindGroupInterface for BindGroupWrapper {}

#[derive(Debug)]
pub struct RenderPassWrapper {
    pub encoder: Arc<CommandBufferBody>,
    pub state: RenderPassState,
}

impl Drop for RenderPassWrapper {
    fn drop(&mut self) {
        let full = std::mem::take(&mut self.state);
        if let Ok(mut cmds) = self.encoder.commands.lock() {
            cmds.push(Command::RenderPass(Box::new(full)));
        }
    }
}

impl RenderPassInterface for RenderPassWrapper {
    fn set_pipeline(&mut self, pipeline: &DispatchRenderPipeline) {
        let st = &mut self.state;
        st.pipeline = Some(
            pipeline
                .as_custom::<RenderPipelineWrapper>()
                .expect("recwgpu: render pipeline is not custom")
                .inner
                .clone(),
        );
    }

    fn set_bind_group(
        &mut self,
        index: u32,
        bind_group: Option<&DispatchBindGroup>,
        offsets: &[wgpu::DynamicOffset],
    ) {
        let st = &mut self.state;
        set_bg(&mut st.bind_groups, index, bind_group, offsets);
    }

    fn set_index_buffer(
        &mut self,
        buffer: &DispatchBuffer,
        index_format: wgpu::IndexFormat,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferAddress>,
    ) {
        let st = &mut self.state;
        st.index_buffer = Some((expand_buffer(buffer), index_format, offset, size));
    }

    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: Option<&DispatchBuffer>,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferAddress>,
    ) {
        let st = &mut self.state;
        let idx = slot as usize;
        if st.vertex_buffers.len() <= idx {
            st.vertex_buffers.resize_with(idx + 1, || None);
        }
        st.vertex_buffers[idx] = buffer.map(|b| (expand_buffer(b), offset, size));
    }

    fn set_immediates(&mut self, offset: u32, data: &[u8]) {
        let st = &mut self.state;
        let end = offset as usize + data.len();
        if st.immediates.len() < end {
            st.immediates.resize(end, 0);
        }
        st.immediates[offset as usize..end].copy_from_slice(data);
    }

    fn set_blend_constant(&mut self, color: wgpu::Color) {
        self.state.blend_constant = color;
    }

    fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        self.state.scissor = Some((x, y, width, height));
    }

    fn set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) {
        self.state.viewport = Some((x, y, width, height, min_depth, max_depth));
    }

    fn set_stencil_reference(&mut self, reference: u32) {
        self.state.stencil_reference = reference;
    }

    fn draw(&mut self, vertices: std::ops::Range<u32>, instances: std::ops::Range<u32>) {
        self.state.push_draw(Draw::Draw {
            vertices,
            instances,
        });
    }

    fn draw_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.state.push_draw(Draw::DrawIndexed {
            indices,
            base_vertex,
            instances,
        });
    }

    fn draw_mesh_tasks(&mut self, group_count_x: u32, group_count_y: u32, group_count_z: u32) {
        self.state.push_draw(Draw::MeshTasks {
            groups: [group_count_x, group_count_y, group_count_z],
        });
    }

    fn draw_indirect(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.state.push_draw(Draw::DrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            indexed: false,
        });
    }

    fn draw_indexed_indirect(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.state.push_draw(Draw::DrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            indexed: true,
        });
    }

    fn draw_mesh_tasks_indirect(&mut self, _b: &DispatchBuffer, _o: wgpu::BufferAddress) {
        self.state.push_draw(Draw::MeshTasks { groups: [0, 0, 0] });
    }

    fn multi_draw_indirect(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
        count: u32,
    ) {
        self.state.push_draw(Draw::MultiDrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            count,
            indexed: false,
            count_buffer: None,
            max_count: count,
        });
    }

    fn multi_draw_indexed_indirect(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
        count: u32,
    ) {
        self.state.push_draw(Draw::MultiDrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            count,
            indexed: true,
            count_buffer: None,
            max_count: count,
        });
    }

    fn multi_draw_indirect_count(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
        count_buffer: &DispatchBuffer,
        count_buffer_offset: wgpu::BufferAddress,
        max_count: u32,
    ) {
        self.state.push_draw(Draw::MultiDrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            count: max_count,
            indexed: false,
            count_buffer: Some((expand_buffer(count_buffer), count_buffer_offset)),
            max_count,
        });
    }

    fn multi_draw_mesh_tasks_indirect(
        &mut self,
        _b: &DispatchBuffer,
        _o: wgpu::BufferAddress,
        _c: u32,
    ) {
    }
    fn multi_draw_indexed_indirect_count(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
        count_buffer: &DispatchBuffer,
        count_buffer_offset: wgpu::BufferAddress,
        max_count: u32,
    ) {
        self.state.push_draw(Draw::MultiDrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            count: max_count,
            indexed: true,
            count_buffer: Some((expand_buffer(count_buffer), count_buffer_offset)),
            max_count,
        });
    }
    fn multi_draw_mesh_tasks_indirect_count(
        &mut self,
        _b: &DispatchBuffer,
        _o: wgpu::BufferAddress,
        _cb: &DispatchBuffer,
        _co: wgpu::BufferAddress,
        _mc: u32,
    ) {
    }

    fn insert_debug_marker(&mut self, _label: &str) {}
    fn push_debug_group(&mut self, _label: &str) {}
    fn pop_debug_group(&mut self) {}
    fn write_timestamp(&mut self, qs: &DispatchQuerySet, idx: u32) {
        let st = &mut self.state;
        let ordinal = st.draws.len() as u32;
        if let Some(q) = qs.as_custom::<QuerySetWrapper>() {
            st.timestamps.push((ordinal, q.inner.clone(), idx));
        }
    }
    fn begin_occlusion_query(&mut self, query_index: u32) {
        let st = &mut self.state;
        if let Some(q) = st.desc.occlusion_query.clone() {
            st.occlusion_segments.push(OcclusionSegment {
                query: q,
                index: query_index,
                begin: st.draws.len() as u32,
                end: None,
            });
        }
    }
    fn end_occlusion_query(&mut self) {
        let st = &mut self.state;
        if let Some(seg) = st.occlusion_segments.last_mut() {
            if seg.end.is_none() {
                seg.end = Some(st.draws.len() as u32);
            }
        }
    }
    fn begin_pipeline_statistics_query(&mut self, _qs: &DispatchQuerySet, _idx: u32) {}
    fn end_pipeline_statistics_query(&mut self) {}

    fn execute_bundles(&mut self, render_bundles: &mut dyn Iterator<Item = &DispatchRenderBundle>) {
        let st = &mut self.state;
        for bundle in render_bundles {
            if let Some(body) = bundle.as_custom::<RenderBundleBody>() {
                let bits = st.bits();
                st.draws
                    .push(PassDraw::Bundle(Box::new(body.state.clone()), bits));
            }
        }
    }
}

#[derive(Debug)]
pub struct ComputePassWrapper {
    pub encoder: Arc<CommandBufferBody>,
    pub state: ComputePassState,
}

impl Drop for ComputePassWrapper {
    fn drop(&mut self) {
        let taken = std::mem::take(&mut self.state);
        if let Ok(mut cmds) = self.encoder.commands.lock() {
            cmds.push(Command::ComputePass(Box::new(taken)));
        }
    }
}

impl ComputePassInterface for ComputePassWrapper {
    fn set_pipeline(&mut self, pipeline: &DispatchComputePipeline) {
        let st = &mut self.state;
        st.pipeline = Some(
            pipeline
                .as_custom::<ComputePipelineWrapper>()
                .expect("recwgpu: compute pipeline is not custom")
                .inner
                .clone(),
        );
    }

    fn set_bind_group(
        &mut self,
        index: u32,
        bind_group: Option<&DispatchBindGroup>,
        offsets: &[wgpu::DynamicOffset],
    ) {
        let st = &mut self.state;
        set_bg(&mut st.bind_groups, index, bind_group, offsets);
    }

    fn set_immediates(&mut self, offset: u32, data: &[u8]) {
        let st = &mut self.state;
        let end = offset as usize + data.len();
        if st.immediates.len() < end {
            st.immediates.resize(end, 0);
        }
        st.immediates[offset as usize..end].copy_from_slice(data);
    }

    fn insert_debug_marker(&mut self, _label: &str) {}
    fn push_debug_group(&mut self, _label: &str) {}
    fn pop_debug_group(&mut self) {}
    fn write_timestamp(&mut self, qs: &DispatchQuerySet, idx: u32) {
        let st = &mut self.state;
        let ordinal = st.dispatches.len() as u32;
        if let Some(q) = qs.as_custom::<QuerySetWrapper>() {
            st.timestamps.push((ordinal, q.inner.clone(), idx));
        }
    }
    fn begin_pipeline_statistics_query(&mut self, _qs: &DispatchQuerySet, _idx: u32) {}
    fn end_pipeline_statistics_query(&mut self) {}

    fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        let st = &mut self.state;
        let snap = st.snapshot();
        st.dispatches
            .push(DispatchRec::Workgroups { x, y, z, snap });
    }

    fn dispatch_workgroups_indirect(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        let st = &mut self.state;
        let snap = st.snapshot();
        st.dispatches.push(DispatchRec::Indirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            snap,
        });
    }

    fn transition_resources<'a>(
        &mut self,
        _b: &mut dyn Iterator<Item = wgpu::BufferTransition<&'a DispatchBuffer>>,
        _t: &mut dyn Iterator<Item = wgpu::TextureTransition<&'a DispatchTextureView>>,
    ) {
    }
}

#[derive(Debug)]
pub struct ComputePipelineWrapper {
    pub inner: Arc<ComputePipelineBody>,
}

impl ComputePipelineInterface for ComputePipelineWrapper {
    fn get_bind_group_layout(&self, index: u32) -> DispatchBindGroupLayout {
        let bgl = match self
            .inner
            .layout
            .bind_group_layouts
            .get(index as usize)
            .cloned()
        {
            Some(b) => b,
            None => reflection_fallback_compute(&self.inner, index),
        };
        DispatchBindGroupLayout::custom(BindGroupLayoutWrapper { inner: bgl })
    }
    fn get_subgroup_size(&self) -> Option<u32> {
        Some(32)
    }
}

#[derive(Debug)]
pub struct RenderPipelineWrapper {
    pub inner: Arc<RenderPipelineBody>,
}

impl RenderPipelineInterface for RenderPipelineWrapper {
    fn get_bind_group_layout(&self, index: u32) -> DispatchBindGroupLayout {
        let bgl = match self
            .inner
            .layout
            .bind_group_layouts
            .get(index as usize)
            .cloned()
        {
            Some(b) => b,
            None => reflection_fallback_render(&self.inner, index),
        };
        DispatchBindGroupLayout::custom(BindGroupLayoutWrapper { inner: bgl })
    }
}

fn reflection_fallback_compute(
    pipeline: &ComputePipelineBody,
    index: u32,
) -> Arc<BindGroupLayoutBody> {
    match &pipeline.module.module {
        Some(module) => {
            reflect_bind_group_layout(&[(module.clone(), naga::ShaderStage::Compute)], index)
        }
        None => Arc::new(BindGroupLayoutBody {
            entries: Vec::new(),
        }),
    }
}

fn reflection_fallback_render(
    pipeline: &RenderPipelineBody,
    index: u32,
) -> Arc<BindGroupLayoutBody> {
    let mut modules: Vec<(Arc<naga::Module>, naga::ShaderStage)> = Vec::new();
    if let Some(m) = &pipeline.vertex_module.module {
        modules.push((m.clone(), naga::ShaderStage::Vertex));
    }
    if let Some(frag) = &pipeline.fragment {
        if let Some(m) = &frag.module.module {
            modules.push((m.clone(), naga::ShaderStage::Fragment));
        }
    }
    if modules.is_empty() {
        return Arc::new(BindGroupLayoutBody {
            entries: Vec::new(),
        });
    }
    reflect_bind_group_layout(&modules, index)
}

#[derive(Debug)]
pub struct RenderBundleEncoderWrapper {
    pub state: RenderBundleState,
}

impl RenderBundleEncoderInterface for RenderBundleEncoderWrapper {
    fn set_pipeline(&mut self, pipeline: &DispatchRenderPipeline) {
        self.state.pipeline = Some(
            pipeline
                .as_custom::<RenderPipelineWrapper>()
                .expect("recwgpu: render pipeline is not custom")
                .inner
                .clone(),
        );
    }
    fn set_bind_group(
        &mut self,
        index: u32,
        bind_group: Option<&DispatchBindGroup>,
        offsets: &[wgpu::DynamicOffset],
    ) {
        let st = &mut self.state;
        set_bg(&mut st.bind_groups, index, bind_group, offsets);
    }
    fn set_index_buffer(
        &mut self,
        buffer: &DispatchBuffer,
        index_format: wgpu::IndexFormat,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferAddress>,
    ) {
        self.state.index_buffer = Some((expand_buffer(buffer), index_format, offset, size));
    }
    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: Option<&DispatchBuffer>,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferAddress>,
    ) {
        let st = &mut self.state;
        let idx = slot as usize;
        if st.vertex_buffers.len() <= idx {
            st.vertex_buffers.resize_with(idx + 1, || None);
        }
        st.vertex_buffers[idx] = buffer.map(|b| (expand_buffer(b), offset, size));
    }
    fn set_immediates(&mut self, offset: u32, data: &[u8]) {
        let st = &mut self.state;
        let end = offset as usize + data.len();
        if st.immediates.len() < end {
            st.immediates.resize(end, 0);
        }
        st.immediates[offset as usize..end].copy_from_slice(data);
    }
    fn insert_debug_marker(&mut self, _label: &str) {}
    fn push_debug_group(&mut self, _label: &str) {}
    fn pop_debug_group(&mut self) {}
    fn draw(&mut self, vertices: std::ops::Range<u32>, instances: std::ops::Range<u32>) {
        self.state.push_draw(Draw::Draw {
            vertices,
            instances,
        });
    }
    fn draw_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) {
        self.state.push_draw(Draw::DrawIndexed {
            indices,
            base_vertex,
            instances,
        });
    }
    fn draw_indirect(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.state.push_draw(Draw::DrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            indexed: false,
        });
    }
    fn draw_indexed_indirect(
        &mut self,
        indirect_buffer: &DispatchBuffer,
        indirect_offset: wgpu::BufferAddress,
    ) {
        self.state.push_draw(Draw::DrawIndirect {
            buffer: expand_buffer(indirect_buffer),
            offset: indirect_offset,
            indexed: true,
        });
    }
    fn finish(self, _desc: &wgpu::RenderBundleDescriptor<'_>) -> DispatchRenderBundle
    where
        Self: Sized,
    {
        let state = self.state;
        DispatchRenderBundle::custom(RenderBundleBody { state })
    }
    fn finish_boxed(
        self: Box<Self>,
        desc: &wgpu::RenderBundleDescriptor<'_>,
    ) -> DispatchRenderBundle {
        (*self).finish(desc)
    }
}

impl CommandEncoderInterface for CommandEncoderWrapper {
    fn copy_buffer_to_buffer(
        &self,
        source: &DispatchBuffer,
        source_offset: wgpu::BufferAddress,
        destination: &DispatchBuffer,
        destination_offset: wgpu::BufferAddress,
        copy_size: Option<wgpu::BufferAddress>,
    ) {
        let size = copy_size.unwrap_or_else(|| {
            let src_size = expand_buffer(source).size;
            src_size.saturating_sub(source_offset)
        });
        self.buffer
            .commands
            .lock()
            .unwrap()
            .push(Command::CopyBufferToBuffer {
                src: expand_buffer(source),
                src_offset: source_offset,
                dst: expand_buffer(destination),
                dst_offset: destination_offset,
                size,
            });
    }

    fn copy_buffer_to_texture(
        &self,
        source: wgpu::TexelCopyBufferInfo<'_>,
        destination: wgpu::TexelCopyTextureInfo<'_>,
        copy_size: wgpu::Extent3d,
    ) {
        self.buffer
            .commands
            .lock()
            .unwrap()
            .push(Command::CopyBufferToTexture {
                src: expand_public_buffer(source.buffer),
                layout: (&source.layout).into(),
                dst: expand_public_texture(destination.texture),
                dst_mip: destination.mip_level,
                dst_origin: destination.origin,
                aspect: destination.aspect,
                size: copy_size,
            });
    }

    fn copy_texture_to_buffer(
        &self,
        source: wgpu::TexelCopyTextureInfo<'_>,
        destination: wgpu::TexelCopyBufferInfo<'_>,
        copy_size: wgpu::Extent3d,
    ) {
        self.buffer
            .commands
            .lock()
            .unwrap()
            .push(Command::CopyTextureToBuffer {
                src: expand_public_texture(source.texture),
                src_mip: source.mip_level,
                src_origin: source.origin,
                aspect: source.aspect,
                dst: expand_public_buffer(destination.buffer),
                layout: (&destination.layout).into(),
                size: copy_size,
            });
    }

    fn copy_texture_to_texture(
        &self,
        source: wgpu::TexelCopyTextureInfo<'_>,
        destination: wgpu::TexelCopyTextureInfo<'_>,
        copy_size: wgpu::Extent3d,
    ) {
        self.buffer
            .commands
            .lock()
            .unwrap()
            .push(Command::CopyTextureToTexture {
                src: expand_public_texture(source.texture),
                src_mip: source.mip_level,
                src_origin: source.origin,
                src_aspect: source.aspect,
                dst: expand_public_texture(destination.texture),
                dst_mip: destination.mip_level,
                dst_origin: destination.origin,
                dst_aspect: destination.aspect,
                size: copy_size,
            });
    }

    fn begin_compute_pass(&self, desc: &wgpu::ComputePassDescriptor<'_>) -> DispatchComputePass {
        let (timestamp_begin, timestamp_end) = match &desc.timestamp_writes {
            Some(tw) => {
                let qs = tw
                    .query_set
                    .as_custom::<QuerySetWrapper>()
                    .map(|w| w.inner.clone());
                (
                    tw.beginning_of_pass_write_index
                        .and_then(|i| qs.as_ref().map(|q| (q.clone(), i))),
                    tw.end_of_pass_write_index.and_then(|i| qs.map(|q| (q, i))),
                )
            }
            None => (None, None),
        };
        DispatchComputePass::custom(ComputePassWrapper {
            encoder: self.buffer.clone(),
            state: ComputePassState {
                pipeline: None,
                bind_groups: HashMap::new(),
                immediates: Vec::new(),
                dispatches: Vec::new(),
                timestamps: Vec::new(),
                timestamp_begin,
                timestamp_end,
            },
        })
    }

    fn begin_render_pass(&self, desc: &wgpu::RenderPassDescriptor<'_>) -> DispatchRenderPass {
        let color_attachments = desc
            .color_attachments
            .iter()
            .map(|a| {
                a.as_ref().map(|a| ColorAttachmentOwned {
                    view: expand_public_view(a.view),
                    resolve_target: a.resolve_target.map(expand_public_view),
                    load_op: a.ops.load,
                    store_op: a.ops.store,
                    clear_color: match a.ops.load {
                        wgpu::LoadOp::Clear(c) => c,
                        _ => wgpu::Color::TRANSPARENT,
                    },
                })
            })
            .collect();
        let depth_stencil_attachment =
            desc.depth_stencil_attachment
                .as_ref()
                .map(|a| DepthStencilAttachmentOwned {
                    view: expand_public_view(a.view),
                    depth_load_op: a.depth_ops.map(|o| o.load).unwrap_or(wgpu::LoadOp::Load),
                    depth_store_op: a
                        .depth_ops
                        .map(|o| o.store)
                        .unwrap_or(wgpu::StoreOp::Discard),
                    depth_clear_value: match a.depth_ops.map(|o| o.load) {
                        Some(wgpu::LoadOp::Clear(v)) => Some(v),
                        _ => None,
                    },
                    stencil_load_op: a.stencil_ops.map(|o| o.load).unwrap_or(wgpu::LoadOp::Load),
                    stencil_store_op: a
                        .stencil_ops
                        .map(|o| o.store)
                        .unwrap_or(wgpu::StoreOp::Discard),
                    stencil_clear_value: match a.stencil_ops.map(|o| o.load) {
                        Some(wgpu::LoadOp::Clear(v)) => Some(v),
                        _ => None,
                    },
                });
        DispatchRenderPass::custom(RenderPassWrapper {
            encoder: self.buffer.clone(),
            state: RenderPassState {
                desc: RenderPassDescOwned {
                    color_attachments,
                    depth_stencil_attachment,
                    occlusion_query: desc
                        .occlusion_query_set
                        .as_ref()
                        .and_then(|qs| qs.as_custom::<QuerySetWrapper>().map(|w| w.inner.clone())),
                    timestamp_begin: desc.timestamp_writes.as_ref().and_then(|tw| {
                        tw.beginning_of_pass_write_index.and_then(|i| {
                            tw.query_set
                                .as_custom::<QuerySetWrapper>()
                                .map(|w| (w.inner.clone(), i))
                        })
                    }),
                    timestamp_end: desc.timestamp_writes.as_ref().and_then(|tw| {
                        tw.end_of_pass_write_index.and_then(|i| {
                            tw.query_set
                                .as_custom::<QuerySetWrapper>()
                                .map(|w| (w.inner.clone(), i))
                        })
                    }),
                },
                pipeline: None,
                bind_groups: HashMap::new(),
                vertex_buffers: Vec::new(),
                index_buffer: None,
                blend_constant: wgpu::Color::TRANSPARENT,
                scissor: None,
                viewport: None,
                stencil_reference: 0,
                immediates: Vec::new(),
                draws: Vec::new(),
                occlusion_segments: Vec::new(),
                timestamps: Vec::new(),
            },
        })
    }

    fn begin_ray_tracing_pass(
        &self,
        _desc: &wgpu::RayTracingPassDescriptor<'_>,
    ) -> DispatchRayTracingPass {
        DispatchRayTracingPass::custom(StubRtPass)
    }

    fn finish(&mut self) -> DispatchCommandBuffer {
        DispatchCommandBuffer::custom(CommandBufferWrapper {
            buffer: self.buffer.clone(),
        })
    }

    fn clear_texture(
        &self,
        texture: &DispatchTexture,
        subresource_range: &wgpu::ImageSubresourceRange,
    ) {
        self.buffer
            .commands
            .lock()
            .unwrap()
            .push(Command::ClearTexture {
                tex: expand_texture(texture),
                range: subresource_range.clone(),
            });
    }

    fn clear_buffer(
        &self,
        buffer: &DispatchBuffer,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferAddress>,
    ) {
        self.buffer
            .commands
            .lock()
            .unwrap()
            .push(Command::ClearBuffer {
                buf: expand_buffer(buffer),
                offset,
                size,
            });
    }

    fn insert_debug_marker(&self, _label: &str) {}
    fn push_debug_group(&self, _label: &str) {}
    fn pop_debug_group(&self) {}
    fn write_timestamp(&self, query_set: &DispatchQuerySet, query_index: u32) {
        if let Some(qs) = query_set.as_custom::<QuerySetWrapper>() {
            self.buffer
                .commands
                .lock()
                .unwrap()
                .push(Command::WriteTimestamp {
                    query_set: qs.inner.clone(),
                    index: query_index,
                });
        }
    }
    fn resolve_query_set(
        &self,
        query_set: &DispatchQuerySet,
        _first: u32,
        _count: u32,
        destination: &DispatchBuffer,
        destination_offset: wgpu::BufferAddress,
    ) {
        if let Some(qs) = query_set.as_custom::<QuerySetWrapper>() {
            self.buffer
                .commands
                .lock()
                .unwrap()
                .push(Command::ResolveQuerySet {
                    query_set: qs.inner.clone(),
                    destination: expand_buffer(destination),
                    destination_offset,
                });
        }
    }
    fn mark_acceleration_structures_built<'a>(
        &self,
        _b: &mut dyn Iterator<Item = &'a wgpu::Blas>,
        _t: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
    }
    fn build_acceleration_structures<'a>(
        &self,
        _b: &mut dyn Iterator<Item = &'a wgpu::BlasBuildEntry<'a>>,
        _t: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
    }
    fn transition_resources<'a>(
        &mut self,
        _b: &mut dyn Iterator<Item = wgpu::BufferTransition<&'a DispatchBuffer>>,
        _t: &mut dyn Iterator<Item = wgpu::TextureTransition<&'a DispatchTexture>>,
    ) {
    }
}

#[derive(Debug)]
pub struct QuerySetWrapper {
    pub inner: Arc<QuerySetBody>,
}

impl QuerySetInterface for QuerySetWrapper {
    fn destroy(&self) {}
    fn ty(&self) -> wgpu::QueryType {
        self.inner.ty
    }
    fn count(&self) -> u32 {
        self.inner.count
    }
}

#[derive(Debug)]
pub struct QueueWriteBufferBody {
    pub data: Mutex<Vec<u8>>,
    pub written: Mutex<bool>,
}

impl QueueWriteBufferInterface for QueueWriteBufferBody {
    fn len(&self) -> usize {
        self.data.lock().unwrap().len()
    }

    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        let guard = self.data.get_mut().unwrap();
        wgpu::WriteOnly::from_mut(guard.as_mut_slice())
    }
}

#[derive(Debug)]
pub struct StubRtPass;

impl Drop for StubRtPass {
    fn drop(&mut self) {}
}

impl RayTracingPassInterface for StubRtPass {
    fn set_pipeline(&mut self, _p: &DispatchRayTracingPipeline) {}
    fn set_bind_group(
        &mut self,
        _i: u32,
        _b: Option<&DispatchBindGroup>,
        _o: &[wgpu::DynamicOffset],
    ) {
    }
    fn set_immediates(&mut self, _o: u32, _d: &[u8]) {}
    fn insert_debug_marker(&mut self, _l: &str) {}
    fn push_debug_group(&mut self, _l: &str) {}
    fn pop_debug_group(&mut self) {}
    fn trace_rays(&mut self, _x: u32, _y: u32, _z: u32) {}
    fn trace_rays_indirect(&mut self, _b: &DispatchBuffer, _o: wgpu::BufferAddress) {}
}

impl SurfaceInterface for SurfaceBody {
    fn get_capabilities(&self, _adapter: &DispatchAdapter) -> wgpu::SurfaceCapabilities {
        wgpu::SurfaceCapabilities {
            formats: vec![
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                wgpu::TextureFormat::Bgra8Unorm,
                wgpu::TextureFormat::Rgba8Unorm,
            ],
            format_capabilities: [
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                wgpu::TextureFormat::Bgra8Unorm,
                wgpu::TextureFormat::Rgba8Unorm,
            ]
            .iter()
            .map(|f| wgpu::SurfaceFormatCapabilities {
                format: *f,
                color_spaces: wgpu::SurfaceColorSpaces::SRGB,
            })
            .collect(),
            present_modes: vec![wgpu::PresentMode::Fifo, wgpu::PresentMode::Immediate],
            alpha_modes: vec![
                wgpu::CompositeAlphaMode::PreMultiplied,
                wgpu::CompositeAlphaMode::Opaque,
            ],
            usages: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        }
    }

    fn configure(&self, _device: &DispatchDevice, config: &wgpu::SurfaceConfiguration) {
        let mut cfg = self.inner.config.lock().unwrap();
        *cfg = Some(SurfaceConfigOwned {
            width: config.width,
            height: config.height,
            format: config.format,
            present_mode: config.present_mode,
            alpha_mode: config.alpha_mode,
        });
    }

    fn get_current_texture(
        &self,
        desc: Option<wgpu::TextureDescriptor<'static>>,
    ) -> (
        Option<DispatchTexture>,
        wgpu::SurfaceStatus,
        DispatchSurfaceOutputDetail,
    ) {
        let cfg = self
            .inner
            .config
            .lock()
            .unwrap()
            .clone()
            .unwrap_or(SurfaceConfigOwned {
                width: 1,
                height: 1,
                format: wgpu::TextureFormat::Bgra8UnormSrgb,
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode: wgpu::CompositeAlphaMode::PreMultiplied,
            });
        let texture_desc = desc.unwrap_or_else(|| wgpu::TextureDescriptor {
            label: Some("recwgpu surface"),
            size: wgpu::Extent3d {
                width: cfg.width,
                height: cfg.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: cfg.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let inner = make_texture_inner(&texture_desc);
        let detail = DispatchSurfaceOutputDetail::custom(SurfaceOutputDetailBody {
            surface: self.inner.clone(),
            texture: Some(inner.clone()),
        });
        (
            Some(DispatchTexture::custom(TextureBody { inner })),
            wgpu::SurfaceStatus::Good,
            detail,
        )
    }
}

impl SurfaceOutputDetailInterface for SurfaceOutputDetailBody {
    fn texture_discard(&self) {
        self.surface
            .discarded
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
    fn texture_release(&self) {}
}
