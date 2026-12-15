use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use wgpu::custom::*;

use crate::encoder::*;
use crate::objects::*;
use crate::types::*;

#[derive(Debug)]
pub struct InstanceBody {
    pub config: Config,
}

#[derive(Debug)]
pub struct AdapterBody {
    pub template: Arc<DeviceTemplate>,
}

#[derive(Debug)]
pub struct DeviceTemplate {
    pub config: Config,
    pub features: wgpu::Features,
    pub limits: wgpu::Limits,
    pub info: wgpu::AdapterInfo,
}

pub struct DeviceBody {
    pub state: Arc<DeviceState>,
    pub queue: Arc<QueueBody>,
}

pub struct QueueBody {
    pub state: Arc<DeviceState>,
}

fn build_pool(threads: usize) -> Option<rayon::ThreadPool> {
    let n = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    if n <= 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n.min(16))
        .build()
        .ok()
}

fn make_device_state(template: &DeviceTemplate, features: wgpu::Features) -> Arc<DeviceState> {
    Arc::new(DeviceState {
        config: template.config.clone(),
        features,
        limits: template.limits.clone(),
        info: template.info.clone(),
        pool: build_pool(template.config.threads),
        submissions: Default::default(),
        start: std::time::Instant::now(),
        lost_callback: Mutex::new(None),
        uncaptured: Mutex::new(None),
        destroyed: Default::default(),
        error_scopes: Mutex::new(Vec::new()),
        unsupported: Mutex::new(UnsupportedLog::default()),
        compute_pool: Arc::new(crate::types::ComputeThreadPool::new()),
        atomic_lock: Arc::new(Mutex::new(())),
    })
}

impl InstanceInterface for InstanceBody {
    fn new(_desc: wgpu::InstanceDescriptor) -> Self
    where
        Self: Sized,
    {
        Self {
            config: Config::default(),
        }
    }

    unsafe fn create_surface(
        &self,
        target: wgpu::SurfaceTargetUnsafe,
    ) -> Result<DispatchSurface, wgpu::CreateSurfaceError> {
        match target {
            wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle,
                raw_window_handle,
            } => Ok(DispatchSurface::custom(SurfaceBody {
                inner: Arc::new(SurfaceInner {
                    window: WrapWindow(raw_window_handle),
                    display: raw_display_handle.map(|d| WrapDisplay(Some(d))),
                    config: Mutex::new(None),
                    discarded: Default::default(),
                    sb_context: Mutex::new(None),
                    sb_context_failed: Default::default(),
                    sb_surface: Mutex::new(None),
                }),
            })),
            other => Err(wgpu::CreateSurfaceError::from_message(format!(
                "recwgpu: unsupported surface target {other:?}"
            ))),
        }
    }

    fn request_adapter(
        &self,
        _options: &wgpu::RequestAdapterOptions<'_, '_>,
    ) -> Pin<Box<dyn RequestAdapterFuture>> {
        let template = Arc::new(DeviceTemplate {
            config: self.config.clone(),
            features: supported_features(),
            limits: wgpu::Limits::default(),
            info: adapter_info(),
        });
        Box::pin(std::future::ready(Ok(DispatchAdapter::custom(
            AdapterBody { template },
        ))))
    }

    fn poll_all_devices(&self, _force_wait: bool) -> bool {
        true
    }

    fn wgsl_language_features(&self) -> wgpu::WgslLanguageFeatures {
        wgpu::WgslLanguageFeatures::empty()
    }

    fn enumerate_adapters(
        &self,
        _backends: wgpu::Backends,
    ) -> Pin<Box<dyn EnumerateAdapterFuture>> {
        let template = Arc::new(DeviceTemplate {
            config: self.config.clone(),
            features: supported_features(),
            limits: wgpu::Limits::default(),
            info: adapter_info(),
        });
        Box::pin(std::future::ready(vec![DispatchAdapter::custom(
            AdapterBody { template },
        )]))
    }
}

impl AdapterInterface for AdapterBody {
    fn request_device(
        &self,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Pin<Box<dyn RequestDeviceFuture>> {
        let state = make_device_state(
            &self.template,
            desc.required_features & supported_features(),
        );
        let _ = &desc.required_limits;
        let queue_state = state.clone();
        let queue = Arc::new(QueueBody { state: queue_state });
        let device = DeviceBody {
            state,
            queue: queue.clone(),
        };
        let res: Result<_, wgpu::RequestDeviceError> = Ok((
            DispatchDevice::custom(device),
            DispatchQueue::custom(QueueWrapper { inner: queue }),
        ));
        Box::pin(std::future::ready(res))
    }

    fn is_surface_supported(&self, surface: &DispatchSurface) -> bool {
        surface.as_custom::<SurfaceBody>().is_some()
    }

    fn features(&self) -> wgpu::Features {
        self.template.features
    }

    fn limits(&self) -> wgpu::Limits {
        self.template.limits.clone()
    }

    fn downlevel_capabilities(&self) -> wgpu::DownlevelCapabilities {
        wgpu::DownlevelCapabilities {
            flags: wgpu::DownlevelFlags::COMPUTE_SHADERS
                | wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE
                | wgpu::DownlevelFlags::VERTEX_STORAGE,
            limits: wgpu::DownlevelLimits::default(),
            shader_model: wgpu::ShaderModel::Sm5,
        }
    }

    fn get_info(&self) -> wgpu::AdapterInfo {
        self.template.info.clone()
    }

    fn get_texture_format_features(
        &self,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureFormatFeatures {
        crate::raster::texture_format_features(format)
    }

    fn get_presentation_timestamp(&self) -> wgpu::PresentationTimestamp {
        wgpu::PresentationTimestamp::INVALID_TIMESTAMP
    }

    fn cooperative_matrix_properties(&self) -> Vec<wgpu::CooperativeMatrixProperties> {
        Vec::new()
    }

    fn ray_tracing_invocation_reorder_mode(&self) -> wgpu::RayTracingInvocationReorderMode {
        wgpu::RayTracingInvocationReorderMode::None
    }
}

impl std::fmt::Debug for DeviceBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceBody")
    }
}

impl std::fmt::Debug for QueueBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QueueBody")
    }
}

#[derive(Debug)]
pub struct QueueWrapper {
    pub inner: Arc<QueueBody>,
}

impl QueueInterface for QueueWrapper {
    fn write_buffer(&self, buffer: &DispatchBuffer, offset: wgpu::BufferAddress, data: &[u8]) {
        let inner = expand_buffer(buffer);
        let mutguard = inner.data.lock().unwrap();
        let mut data_guard = mutguard;
        let start = offset as usize;
        let end = (start + data.len()).min(data_guard.len());
        if end > start {
            data_guard[start..end].copy_from_slice(&data[..end - start]);
        }
    }

    fn create_staging_buffer(&self, size: wgpu::BufferSize) -> Option<DispatchQueueWriteBuffer> {
        Some(DispatchQueueWriteBuffer::custom(QueueWriteBufferBody {
            data: Mutex::new(vec![0u8; size.get() as usize]),
            written: Mutex::new(false),
        }))
    }

    fn validate_write_buffer(
        &self,
        buffer: &DispatchBuffer,
        offset: wgpu::BufferAddress,
        size: wgpu::BufferSize,
    ) -> Option<()> {
        let inner = expand_buffer(buffer);
        if offset + size.get() <= inner.size {
            Some(())
        } else {
            None
        }
    }

    fn write_staging_buffer(
        &self,
        buffer: &DispatchBuffer,
        offset: wgpu::BufferAddress,
        staging_buffer: DispatchQueueWriteBuffer,
    ) {
        if let Some(body) = staging_buffer.as_custom::<QueueWriteBufferBody>() {
            let data = body.data.lock().unwrap();
            let inner = expand_buffer(buffer);
            let mut guard = inner.data.lock().unwrap();
            let start = offset as usize;
            let end = (start + data.len()).min(guard.len());
            if end > start {
                guard[start..end].copy_from_slice(&data[..end - start]);
            }
        }
    }

    fn write_texture(
        &self,
        texture: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        data_layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        let tex = expand_public_texture(texture.texture);
        crate::raster::write_texture_data(
            &tex,
            texture.mip_level,
            texture.origin,
            texture.aspect,
            data,
            &crate::types::TexelCopyBufferLayoutOwned::from(&data_layout),
            size,
        );
    }

    fn submit(
        &self,
        command_buffers: &mut dyn Iterator<Item = DispatchCommandBuffer>,
    ) -> Option<u64> {
        for cb in command_buffers {
            if let Some(wrapper) = cb.as_custom::<CommandBufferWrapper>() {
                let cmds = std::mem::take(&mut *wrapper.buffer.commands.lock().unwrap());
                crate::raster::execute_commands(&self.inner.state, cmds);
            }
        }
        let idx = self
            .inner
            .state
            .submissions
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        Some(idx)
    }

    fn get_timestamp_period(&self) -> f32 {
        1000.0
    }

    fn on_submitted_work_done(&self, callback: BoxSubmittedWorkDoneCallback) {
        callback();
    }

    fn compact_blas(&self, blas: &DispatchBlas) -> (Option<u64>, DispatchBlas) {
        (None, blas.clone())
    }

    fn present(&self, detail: &DispatchSurfaceOutputDetail) {
        self.present_with_damage(detail, &[]);
    }

    fn present_with_damage(
        &self,
        detail: &DispatchSurfaceOutputDetail,
        damage_rects: &[wgpu::Rect<u32>],
    ) {
        if let Some(body) = detail.as_custom::<SurfaceOutputDetailBody>() {
            crate::raster::present_surface(&self.inner.state, body, damage_rects);
        }
    }
}

impl DeviceInterface for DeviceBody {
    fn features(&self) -> wgpu::Features {
        self.state.features
    }

    fn limits(&self) -> wgpu::Limits {
        self.state.limits.clone()
    }

    fn is_surface_supported(&self, surface: &DispatchSurface) -> bool {
        surface.as_custom::<SurfaceBody>().is_some()
    }

    fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.state.info.clone()
    }

    fn queue(&self) -> DispatchQueue {
        DispatchQueue::custom(QueueWrapper {
            inner: self.queue.clone(),
        })
    }

    fn create_shader_module(
        &self,
        desc: wgpu::ShaderModuleDescriptor<'_>,
        _shader_bound_checks: wgpu::ShaderRuntimeChecks,
    ) -> DispatchShaderModule {
        let body = module_body_from_source(desc.label.map(|s| s.to_string()), &desc.source);
        DispatchShaderModule::custom(ShaderModuleWrapper { inner: body })
    }

    unsafe fn create_shader_module_passthrough(
        &self,
        desc: &wgpu::ShaderModuleDescriptorPassthrough<'_>,
    ) -> DispatchShaderModule {
        let body = if let Some(wgsl) = &desc.wgsl {
            module_body_from_source(
                desc.label.map(|s| s.to_string()),
                &wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(wgsl.as_ref())),
            )
        } else if let Some(spirv) = &desc.spirv {
            match parse_spirv(spirv) {
                Ok(m) => Arc::new(ShaderModuleBody {
                    label: desc.label.map(|s| s.to_string()),
                    module: Some(Arc::new(m)),
                    error: None,
                }),
                Err(e) => Arc::new(ShaderModuleBody {
                    label: desc.label.map(|s| s.to_string()),
                    module: None,
                    error: Some(e),
                }),
            }
        } else {
            Arc::new(ShaderModuleBody {
                label: desc.label.map(|s| s.to_string()),
                module: None,
                error: Some(
                    "recwgpu: passthrough shader source unsupported (only WGSL/SPIR-V)".to_string(),
                ),
            })
        };
        DispatchShaderModule::custom(ShaderModuleWrapper { inner: body })
    }

    fn create_bind_group_layout(
        &self,
        desc: &wgpu::BindGroupLayoutDescriptor<'_>,
    ) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(BindGroupLayoutWrapper {
            inner: Arc::new(BindGroupLayoutBody {
                entries: desc.entries.to_vec(),
            }),
        })
    }

    fn create_bind_group(&self, desc: &wgpu::BindGroupDescriptor<'_>) -> DispatchBindGroup {
        let mut entries = HashMap::new();
        for entry in desc.entries {
            let resource = match &entry.resource {
                wgpu::BindingResource::Buffer(binding) => BoundResource::Buffer {
                    buffer: expand_public_buffer(binding.buffer),
                    offset: binding.offset,
                    size: binding.size.map(|s| s.get()).unwrap_or(u64::MAX),
                },
                wgpu::BindingResource::TextureView(view) => {
                    BoundResource::TextureView(expand_public_view(view))
                }
                wgpu::BindingResource::Sampler(sampler) => {
                    BoundResource::Sampler(expand_sampler_public(sampler))
                }
                wgpu::BindingResource::ExternalTexture(_) => {
                    self.state
                        .note_unsupported("external texture sampled as transparent black");
                    BoundResource::TextureView(make_view_inner(
                        make_texture_inner(&wgpu::TextureDescriptor {
                            label: None,
                            size: wgpu::Extent3d {
                                width: 1,
                                height: 1,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_DST,
                            texture_binding_view_dimension: None,
                            view_formats: &[],
                        }),
                        &wgpu::TextureViewDescriptor::default(),
                    ))
                }
                _ => {
                    self.state
                        .note_unsupported("bind group entry external texture / blas / tlas");
                    continue;
                }
            };
            entries.insert(entry.binding, resource);
        }
        DispatchBindGroup::custom(BindGroupWrapper {
            inner: Arc::new(BindGroupBody {
                entries,
                layout: None,
            }),
        })
    }

    fn create_pipeline_layout(
        &self,
        desc: &wgpu::PipelineLayoutDescriptor<'_>,
    ) -> DispatchPipelineLayout {
        let layouts = desc
            .bind_group_layouts
            .iter()
            .map(|bgl| match bgl {
                Some(bgl) => expand_bgl_public(bgl),
                None => Arc::new(BindGroupLayoutBody {
                    entries: Vec::new(),
                }),
            })
            .collect();
        DispatchPipelineLayout::custom(PipelineLayoutWrapper {
            inner: Arc::new(PipelineLayoutBody {
                bind_group_layouts: layouts,
                immediate_size: desc.immediate_size,
            }),
        })
    }

    fn create_render_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> DispatchRenderPipeline {
        DispatchRenderPipeline::custom(RenderPipelineWrapper {
            inner: render_pipeline_body(desc),
        })
    }

    fn create_mesh_pipeline(
        &self,
        desc: &wgpu::MeshPipelineDescriptor<'_>,
    ) -> DispatchRenderPipeline {
        self.state.note_unsupported("create_mesh_pipeline");
        let _ = desc;
        DispatchRenderPipeline::custom(RenderPipelineWrapper {
            inner: Arc::new(RenderPipelineBody {
                label: None,
                vertex_module: Arc::new(ShaderModuleBody {
                    label: None,
                    module: None,
                    error: Some("mesh pipelines unsupported".to_string()),
                }),
                vertex_entry: String::new(),
                vertex_buffers: Vec::new(),
                fragment: None,
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample_count: 1,
                multisample_mask: u64::MAX,
                alpha_to_coverage: false,
                layout: Arc::new(PipelineLayoutBody {
                    bind_group_layouts: Vec::new(),
                    immediate_size: 0,
                }),
                constants: HashMap::new(),
                vertex_jit: None,
            }),
        })
    }

    fn create_compute_pipeline(
        &self,
        desc: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> DispatchComputePipeline {
        let layout = match desc.layout {
            Some(l) => l
                .as_custom::<PipelineLayoutWrapper>()
                .expect("recwgpu: compute pipeline layout is not custom")
                .inner
                .clone(),
            None => Arc::new(PipelineLayoutBody {
                bind_group_layouts: Vec::new(),
                immediate_size: 0,
            }),
        };
        DispatchComputePipeline::custom(ComputePipelineWrapper {
            inner: Arc::new(ComputePipelineBody {
                label: desc.label.map(|s| s.to_string()),
                module: expand_module_public(desc.module),
                entry_point: desc.entry_point.unwrap_or("main").to_string(),
                layout,
                constants: constants_map(&desc.compilation_options),
            }),
        })
    }

    fn create_ray_tracing_pipeline(
        &self,
        _desc: &wgpu::RayTracingPipelineDescriptor<'_>,
    ) -> DispatchRayTracingPipeline {
        self.state.note_unsupported("create_ray_tracing_pipeline");
        DispatchRayTracingPipeline::custom(RayTracingPipelineBody { layout: None })
    }

    unsafe fn create_pipeline_cache(
        &self,
        _desc: &wgpu::PipelineCacheDescriptor<'_>,
    ) -> DispatchPipelineCache {
        DispatchPipelineCache::custom(PipelineCacheBody(Vec::new()))
    }

    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> DispatchBuffer {
        let mapped = if desc.mapped_at_creation {
            Some((wgpu::MapMode::Write, 0..desc.size))
        } else {
            None
        };
        DispatchBuffer::custom(BufferBody {
            inner: Arc::new(BufferInner {
                data: Mutex::new(vec![0u8; desc.size as usize]),
                size: desc.size,
                usage: desc.usage,
                mapped: Mutex::new(mapped),
                destroyed: Default::default(),
            }),
        })
    }

    fn create_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> DispatchTexture {
        DispatchTexture::custom(TextureBody {
            inner: make_texture_inner(desc),
        })
    }

    fn create_external_texture(
        &self,
        _desc: &wgpu::ExternalTextureDescriptor<'_>,
        _planes: &[&wgpu::TextureView],
    ) -> DispatchExternalTexture {
        self.state.note_unsupported("create_external_texture");
        DispatchExternalTexture::custom(StubBody)
    }

    fn create_blas(
        &self,
        _desc: &wgpu::CreateBlasDescriptor<'_>,
        _sizes: wgpu::BlasGeometrySizeDescriptors,
    ) -> (Option<u64>, DispatchBlas) {
        (None, DispatchBlas::custom(StubBody))
    }

    fn create_tlas(&self, _desc: &wgpu::CreateTlasDescriptor<'_>) -> DispatchTlas {
        DispatchTlas::custom(StubBody)
    }

    fn create_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> DispatchSampler {
        DispatchSampler::custom(SamplerBody {
            inner: Arc::new(SamplerInner {
                address_u: desc.address_mode_u,
                address_v: desc.address_mode_v,
                address_w: desc.address_mode_w,
                mag_filter: desc.mag_filter,
                min_filter: desc.min_filter,
                mipmap_filter: desc.mipmap_filter,
                lod_min_clamp: desc.lod_min_clamp,
                lod_max_clamp: desc.lod_max_clamp,
                compare: desc.compare,
            }),
        })
    }

    fn create_query_set(&self, desc: &wgpu::QuerySetDescriptor<'_>) -> DispatchQuerySet {
        DispatchQuerySet::custom(QuerySetWrapper {
            inner: Arc::new(QuerySetBody {
                ty: desc.ty,
                count: desc.count,
                data: Mutex::new(vec![0u64; desc.count as usize]),
            }),
        })
    }

    fn create_command_encoder(
        &self,
        _desc: &wgpu::CommandEncoderDescriptor<'_>,
    ) -> DispatchCommandEncoder {
        DispatchCommandEncoder::custom(CommandEncoderWrapper {
            buffer: Arc::new(CommandBufferBody {
                commands: Mutex::new(Vec::new()),
            }),
        })
    }

    fn create_render_bundle_encoder(
        &self,
        _desc: &wgpu::RenderBundleEncoderDescriptor<'_>,
    ) -> DispatchRenderBundleEncoder {
        DispatchRenderBundleEncoder::custom(RenderBundleEncoderWrapper {
            state: RenderBundleState::default(),
        })
    }

    fn set_device_lost_callback(&self, device_lost_callback: BoxDeviceLostCallback) {
        *self.state.lost_callback.lock().unwrap() = Some(device_lost_callback);
    }

    fn on_uncaptured_error(&self, handler: Arc<dyn wgpu::UncapturedErrorHandler>) {
        *self.state.uncaptured.lock().unwrap() = Some(handler);
    }

    fn push_error_scope(&self, filter: wgpu::ErrorFilter) -> u32 {
        let mut scopes = self.state.error_scopes.lock().unwrap();
        let idx = scopes.len() as u32;
        scopes.push((filter, Vec::new()));
        idx
    }

    fn pop_error_scope(&self, index: u32) -> Pin<Box<dyn PopErrorScopeFuture>> {
        let result = {
            let mut scopes = self.state.error_scopes.lock().unwrap();
            if (index as usize) < scopes.len() {
                let (_, errs) = scopes.remove(index as usize);
                errs.into_iter().next()
            } else {
                None
            }
        };
        Box::pin(std::future::ready(result))
    }

    unsafe fn start_graphics_debugger_capture(&self) {}
    unsafe fn stop_graphics_debugger_capture(&self) {}

    fn poll(
        &self,
        poll_type: wgpu::wgt::PollType<u64>,
    ) -> Result<wgpu::PollStatus, wgpu::PollError> {
        match poll_type {
            wgpu::wgt::PollType::Wait {
                submission_index, ..
            } => match submission_index {
                Some(idx)
                    if idx
                        > self
                            .state
                            .submissions
                            .load(std::sync::atomic::Ordering::SeqCst) =>
                {
                    Err(wgpu::PollError::WrongSubmissionIndex(
                        idx,
                        self.state
                            .submissions
                            .load(std::sync::atomic::Ordering::SeqCst),
                    ))
                }
                _ => Ok(wgpu::PollStatus::WaitSucceeded),
            },
            _ => Ok(wgpu::PollStatus::QueueEmpty),
        }
    }

    fn get_internal_counters(&self) -> wgpu::InternalCounters {
        wgpu::InternalCounters::default()
    }

    fn generate_allocator_report(&self) -> Option<wgpu::AllocatorReport> {
        None
    }

    fn destroy(&self) {
        self.state
            .destroyed
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
}
