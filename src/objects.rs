use std::pin::Pin;
use std::sync::{Arc, Mutex};

use wgpu::custom::*;

use crate::types::*;

pub fn expand_buffer(d: &DispatchBuffer) -> Arc<BufferInner> {
    d.as_custom::<BufferBody>()
        .expect("recwgpu: buffer is not a custom buffer")
        .inner
        .clone()
}

pub fn expand_texture(d: &DispatchTexture) -> Arc<TextureInner> {
    d.as_custom::<TextureBody>()
        .expect("recwgpu: texture is not a custom texture")
        .inner
        .clone()
}

pub fn expand_view(d: &DispatchTextureView) -> Arc<TextureViewInner> {
    d.as_custom::<TextureViewBody>()
        .expect("recwgpu: view is not a custom view")
        .inner
        .clone()
}

pub fn expand_sampler(d: &DispatchSampler) -> Arc<SamplerInner> {
    d.as_custom::<SamplerBody>()
        .expect("recwgpu: sampler is not a custom sampler")
        .inner
        .clone()
}

#[derive(Debug)]
pub struct ShaderModuleWrapper {
    pub inner: Arc<ShaderModuleBody>,
}

impl ShaderModuleInterface for ShaderModuleWrapper {
    fn get_compilation_info(&self) -> Pin<Box<dyn ShaderCompilationInfoFuture>> {
        self.inner.get_compilation_info()
    }
}

pub fn expand_module_public(m: &wgpu::ShaderModule) -> Arc<ShaderModuleBody> {
    m.as_custom::<ShaderModuleWrapper>()
        .expect("recwgpu: shader module is not a custom module")
        .inner
        .clone()
}

pub fn expand_bgl_public(b: &wgpu::BindGroupLayout) -> Arc<BindGroupLayoutBody> {
    b.as_custom::<BindGroupLayoutWrapper>()
        .expect("recwgpu: bind group layout is not custom")
        .inner
        .clone()
}

pub fn expand_bgl(d: &DispatchBindGroupLayout) -> Arc<BindGroupLayoutBody> {
    d.as_custom::<BindGroupLayoutWrapper>()
        .expect("recwgpu: bind group layout is not custom")
        .inner
        .clone()
}

pub fn make_texture_inner(desc: &wgpu::TextureDescriptor<'_>) -> Arc<TextureInner> {
    let mip_count = desc.mip_level_count.max(1);
    let layers = desc.size.depth_or_array_layers.max(1);
    let mut levels = Vec::with_capacity(mip_count as usize);
    for i in 0..mip_count {
        let (w, h, d) = match desc.dimension {
            wgpu::TextureDimension::D1 => (desc.size.width >> i, 1, 1),
            wgpu::TextureDimension::D3 => (
                (desc.size.width >> i).max(1),
                (desc.size.height >> i).max(1),
                (desc.size.depth_or_array_layers >> i).max(1),
            ),
            _ => (
                (desc.size.width >> i).max(1),
                (desc.size.height >> i).max(1),
                layers,
            ),
        };
        let w = w.max(1);
        let h = h.max(1);
        let size = level_byte_size(desc.format, w, h, d) * desc.sample_count.max(1) as usize;
        levels.push(TexLevel {
            width: w,
            height: h,
            depth_layers: d,
            data: Mutex::new(vec![0u8; size]),
        });
    }
    Arc::new(TextureInner {
        size: desc.size,
        mip_level_count: mip_count,
        sample_count: desc.sample_count,
        dimension: desc.dimension,
        format: desc.format,
        usage: desc.usage,
        binding_dim: desc.texture_binding_view_dimension,
        levels,
        destroyed: Default::default(),
    })
}

pub fn make_view_inner(
    texture: Arc<TextureInner>,
    desc: &wgpu::TextureViewDescriptor<'_>,
) -> Arc<TextureViewInner> {
    Arc::new(TextureViewInner {
        format: desc.format.unwrap_or(texture.format),
        dimension: desc.dimension.unwrap_or(match texture.dimension {
            wgpu::TextureDimension::D1 => wgpu::TextureViewDimension::D1,
            wgpu::TextureDimension::D2 if texture.size.depth_or_array_layers > 1 => {
                wgpu::TextureViewDimension::D2Array
            }
            wgpu::TextureDimension::D2 => wgpu::TextureViewDimension::D2,
            wgpu::TextureDimension::D3 => wgpu::TextureViewDimension::D3,
        }),
        base_mip_level: desc.base_mip_level,
        mip_level_count: desc.mip_level_count,
        base_array_layer: desc.base_array_layer,
        array_layer_count: desc.array_layer_count,
        aspect: desc.aspect,
        texture,
    })
}

pub fn parse_wgsl(source: &str) -> Result<naga::Module, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| format!("{e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("{e:?}"))?;
    Ok(module)
}

pub fn parse_spirv(words: &[u32]) -> Result<naga::Module, String> {
    let opts = naga::front::spv::Options {
        adjust_coordinate_space: true,
        strict_capabilities: false,
        ..Default::default()
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module =
        naga::front::spv::parse_u8_slice(&bytes, &opts).map_err(|e| format!("{e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("{e:?}"))?;
    Ok(module)
}

pub fn module_body_from_source(
    label: Option<String>,
    source: &wgpu::ShaderSource<'_>,
) -> Arc<ShaderModuleBody> {
    let (module, error) = match source {
        wgpu::ShaderSource::Wgsl(code) => match parse_wgsl(code) {
            Ok(m) => (Some(m), None),
            Err(e) => (None, Some(e)),
        },
        wgpu::ShaderSource::SpirV(words) => match parse_spirv(words) {
            Ok(m) => (Some(m), None),
            Err(e) => (None, Some(e)),
        },
        other => (None, Some(format!("recwgpu: unsupported shader source {other:?}"))),
    };
    Arc::new(ShaderModuleBody {
        label,
        module: module.map(Arc::new),
        error,
    })
}

impl ShaderModuleBody {
    pub fn get_compilation_info(&self) -> Pin<Box<dyn ShaderCompilationInfoFuture>> {
        let mut messages = Vec::new();
        if let Some(err) = &self.error {
            messages.push(wgpu::CompilationMessage {
                message: err.clone(),
                message_type: wgpu::CompilationMessageType::Error,
                location: None,
            });
        }
        Box::pin(std::future::ready(wgpu::CompilationInfo { messages }))
    }
}

pub struct BufferMappedRangeBody {
    pub buffer: Arc<BufferInner>,
    pub range: std::ops::Range<usize>,
    pub shadow: Vec<u8>,
}

impl std::fmt::Debug for BufferMappedRangeBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BufferMappedRangeBody({:?})", self.range)
    }
}

impl Drop for BufferMappedRangeBody {
    fn drop(&mut self) {
        let mut data = self.buffer.data.lock().unwrap();
        let end = self.range.end.min(data.len());
        let start = self.range.start.min(end);
        data[start..end].copy_from_slice(&self.shadow[..end - start]);
    }
}

impl BufferMappedRangeInterface for BufferMappedRangeBody {
    unsafe fn read_slice(&self) -> &[u8] {
        &self.shadow
    }

    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        wgpu::WriteOnly::from_mut(&mut self.shadow)
    }
}

impl BufferInterface for BufferBody {
    fn map_async(
        &self,
        mode: wgpu::MapMode,
        range: std::ops::Range<wgpu::BufferAddress>,
        callback: BufferMapCallback,
    ) {
        {
            let mut mapped = self.inner.mapped.lock().unwrap();
            *mapped = Some((mode, range));
        }
        callback(Ok(()));
    }

    fn get_mapped_range(
        &self,
        sub_range: std::ops::Range<wgpu::BufferAddress>,
    ) -> Result<DispatchBufferMappedRange, wgpu::MapRangeError> {
        let mapped = self.inner.mapped.lock().unwrap();
        let Some((_, map_range)) = mapped.as_ref().map(|(m, r)| (*m, r.clone())) else {
            return Err(wgpu::MapRangeError::from_message(
                "get_mapped_range on unmapped buffer".to_string(),
            ));
        };
        let start = (sub_range.start.max(map_range.start)) as usize;
        let end = (sub_range.end.min(map_range.end)) as usize;
        drop(mapped);
        let shadow = {
            let data = self.inner.data.lock().unwrap();
            let end = end.min(data.len());
            let start = start.min(end);
            data[start..end].to_vec()
        };
        Ok(DispatchBufferMappedRange::custom(BufferMappedRangeBody {
            buffer: self.inner.clone(),
            range: start..start + shadow.len(),
            shadow,
        }))
    }

    fn unmap(&self) {
        let mut mapped = self.inner.mapped.lock().unwrap();
        *mapped = None;
    }

    fn destroy(&self) {
        self.inner.destroyed.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Ok(mut data) = self.inner.data.lock() {
            data.clear();
            data.shrink_to_fit();
        }
    }

    fn size(&self) -> wgpu::BufferAddress {
        self.inner.size
    }

    fn usage(&self) -> wgpu::BufferUsages {
        self.inner.usage
    }
}

impl TextureInterface for TextureBody {
    fn create_view(
        &self,
        desc: &wgpu::TextureViewDescriptor<'_>,
    ) -> DispatchTextureView {
        DispatchTextureView::custom(TextureViewBody {
            inner: make_view_inner(self.inner.clone(), desc),
        })
    }

    fn destroy(&self) {
        self.inner
            .destroyed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        for level in &self.inner.levels {
            if let Ok(mut data) = level.data.lock() {
                data.clear();
                data.shrink_to_fit();
            }
        }
    }

    fn size(&self) -> wgpu::Extent3d {
        self.inner.size
    }

    fn mip_level_count(&self) -> u32 {
        self.inner.mip_level_count
    }

    fn sample_count(&self) -> u32 {
        self.inner.sample_count
    }

    fn dimension(&self) -> wgpu::TextureDimension {
        self.inner.dimension
    }

    fn format(&self) -> wgpu::TextureFormat {
        self.inner.format
    }

    fn usage(&self) -> wgpu::TextureUsages {
        self.inner.usage
    }

    fn texture_binding_view_dimension(&self) -> Option<wgpu::TextureViewDimension> {
        self.inner.binding_dim
    }
}

impl SamplerInterface for SamplerBody {}

impl TextureViewInterface for TextureViewBody {}

impl BindGroupInterface for BindGroupBody {}

#[derive(Debug)]
pub struct PipelineLayoutWrapper {
    pub inner: Arc<PipelineLayoutBody>,
}

impl PipelineLayoutInterface for PipelineLayoutWrapper {}

pub struct StubWrapper;

impl std::fmt::Debug for StubWrapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StubWrapper")
    }
}

impl ExternalTextureInterface for StubBody {
    fn destroy(&self) {}
}
impl BlasInterface for StubBody {
    fn prepare_compact_async(&self, callback: BlasCompactCallback) {
        callback(Ok(()));
    }
    fn ready_for_compaction(&self) -> bool {
        true
    }
}
impl TlasInterface for StubBody {}
impl CommandBufferInterface for CommandBufferBody {}
impl RenderBundleInterface for RenderBundleBody {}

impl QuerySetInterface for QuerySetBody {
    fn destroy(&self) {}
    fn ty(&self) -> wgpu::QueryType {
        self.ty
    }
    fn count(&self) -> u32 {
        self.count
    }
}

pub struct PipelineCacheBody(pub Vec<u8>);

impl std::fmt::Debug for PipelineCacheBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PipelineCacheBody")
    }
}

impl PipelineCacheInterface for PipelineCacheBody {
    fn get_data(&self) -> Option<Vec<u8>> {
        Some(self.0.clone())
    }
}

pub fn constants_map(
    opts: &wgpu::PipelineCompilationOptions<'_>,
) -> std::collections::HashMap<String, f64> {
    opts.constants
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect()
}

pub fn render_pipeline_body(
    desc: &wgpu::RenderPipelineDescriptor<'_>,
) -> Arc<RenderPipelineBody> {
    let vertex_module = expand_module_public(desc.vertex.module);
    let layout = match desc.layout {
        Some(l) => l
            .as_custom::<PipelineLayoutWrapper>()
            .expect("recwgpu: render pipeline layout is not custom")
            .inner
            .clone(),
        None => Arc::new(PipelineLayoutBody {
            bind_group_layouts: Vec::new(),
            immediate_size: 0,
        }),
    };
    let vertex_buffers = desc
        .vertex
        .buffers
        .iter()
        .map(|b| {
            b.as_ref().map(|b| VertexBufferLayoutOwned {
                array_stride: b.array_stride,
                step_mode: b.step_mode,
                attributes: b
                    .attributes
                    .iter()
                    .map(|a| VertexAttributeOwned {
                        shader_location: a.shader_location,
                        offset: a.offset,
                        format: a.format,
                    })
                    .collect(),
            })
        })
        .collect();
    let fragment = desc.fragment.as_ref().map(|f| FragmentStateOwned {
        module: expand_module_public(f.module),
        entry_point: f.entry_point.unwrap_or("main").to_string(),
        targets: f.targets.iter().map(|t| t.clone()).collect(),
    });
    Arc::new(RenderPipelineBody {
        label: desc.label.map(|s| s.to_string()),
        vertex_module,
        vertex_entry: desc.vertex.entry_point.unwrap_or("main").to_string(),
        vertex_buffers,
        fragment,
        primitive: desc.primitive,
        depth_stencil: desc.depth_stencil.clone(),
        multisample_count: desc.multisample.count,
        multisample_mask: desc.multisample.mask as u64,
        alpha_to_coverage: desc.multisample.alpha_to_coverage_enabled,
        layout,
        constants: constants_map(&desc.vertex.compilation_options),
    })
}

impl RayTracingPipelineInterface for RayTracingPipelineBody {
    fn get_bind_group_layout(&self, index: u32) -> DispatchBindGroupLayout {
        let bgl = self
            .layout
            .as_ref()
            .and_then(|l| l.bind_group_layouts.get(index as usize).cloned())
            .unwrap_or_else(|| Arc::new(BindGroupLayoutBody { entries: Vec::new() }));
        DispatchBindGroupLayout::custom(BindGroupLayoutWrapper { inner: bgl })
    }
}
