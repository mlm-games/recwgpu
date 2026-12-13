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

pub fn expand_public_buffer(b: &wgpu::Buffer) -> Arc<BufferInner> {
    b.as_custom::<BufferBody>()
        .expect("recwgpu: buffer is not custom")
        .inner
        .clone()
}

pub fn expand_public_texture(t: &wgpu::Texture) -> Arc<TextureInner> {
    t.as_custom::<TextureBody>()
        .expect("recwgpu: texture is not custom")
        .inner
        .clone()
}

pub fn expand_public_view(v: &wgpu::TextureView) -> Arc<TextureViewInner> {
    v.as_custom::<TextureViewBody>()
        .expect("recwgpu: texture view is not custom")
        .inner
        .clone()
}

pub fn expand_sampler_public(s: &wgpu::Sampler) -> Arc<SamplerInner> {
    s.as_custom::<SamplerBody>()
        .expect("recwgpu: sampler is not custom")
        .inner
        .clone()
}

fn storage_format_to_wgpu(f: naga::ir::StorageFormat) -> wgpu::TextureFormat {
    use naga::ir::StorageFormat as F;
    use wgpu::TextureFormat as T;
    match f {
        F::R8Unorm => T::R8Unorm,
        F::R8Snorm => T::R8Snorm,
        F::R8Uint => T::R8Uint,
        F::R8Sint => T::R8Sint,
        F::R16Uint => T::R16Uint,
        F::R16Sint => T::R16Sint,
        F::R16Float => T::R16Float,
        F::Rg8Unorm => T::Rg8Unorm,
        F::Rg8Snorm => T::Rg8Snorm,
        F::Rg8Uint => T::Rg8Uint,
        F::Rg8Sint => T::Rg8Sint,
        F::R32Uint => T::R32Uint,
        F::R32Sint => T::R32Sint,
        F::R32Float => T::R32Float,
        F::Rg16Uint => T::Rg16Uint,
        F::Rg16Sint => T::Rg16Sint,
        F::Rg16Float => T::Rg16Float,
        F::Rgba8Unorm => T::Rgba8Unorm,
        F::Rgba8Snorm => T::Rgba8Snorm,
        F::Rgba8Uint => T::Rgba8Uint,
        F::Rgba8Sint => T::Rgba8Sint,
        F::Bgra8Unorm => T::Bgra8Unorm,
        F::Rgb10a2Uint => T::Rgb10a2Uint,
        F::Rgb10a2Unorm => T::Rgb10a2Unorm,
        F::Rg11b10Ufloat => T::Rg11b10Ufloat,
        F::R64Uint => T::R64Uint,
        F::Rg32Uint => T::Rg32Uint,
        F::Rg32Sint => T::Rg32Sint,
        F::Rg32Float => T::Rg32Float,
        F::Rgba16Uint => T::Rgba16Uint,
        F::Rgba16Sint => T::Rgba16Sint,
        F::Rgba16Float => T::Rgba16Float,
        F::Rgba32Uint => T::Rgba32Uint,
        F::Rgba32Sint => T::Rgba32Sint,
        F::Rgba32Float => T::Rgba32Float,
        F::R16Unorm => T::R16Unorm,
        F::R16Snorm => T::R16Snorm,
        F::Rg16Unorm => T::Rg16Unorm,
        F::Rg16Snorm => T::Rg16Snorm,
        F::Rgba16Unorm => T::Rgba16Unorm,
        F::Rgba16Snorm => T::Rgba16Snorm,
    }
}

fn reflect_global_type(
    module: &naga::Module,
    ty: naga::Handle<naga::ir::Type>,
) -> Option<wgpu::BindingType> {
    use naga::ir::{AddressSpace, ImageClass, ImageDimension, ScalarKind, TypeInner};
    let inner = &module.types[ty].inner;
    let pointee = match inner {
        TypeInner::Pointer { base, .. } => &module.types[*base].inner,
        other => other,
    };
    match pointee {
        TypeInner::Image {
            dim,
            arrayed,
            class,
        } => {
            let view_dimension = match dim {
                ImageDimension::D1 => wgpu::TextureViewDimension::D1,
                ImageDimension::D2 => {
                    if *arrayed {
                        wgpu::TextureViewDimension::D2Array
                    } else {
                        wgpu::TextureViewDimension::D2
                    }
                }
                ImageDimension::D3 => wgpu::TextureViewDimension::D3,
                ImageDimension::Cube => {
                    if *arrayed {
                        wgpu::TextureViewDimension::CubeArray
                    } else {
                        wgpu::TextureViewDimension::Cube
                    }
                }
            };
            let not_multisampled = wgpu::TextureViewDimension::D2;
            let _ = not_multisampled;
            Some(match class {
                ImageClass::Depth { multi } => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension,
                    multisampled: *multi,
                },
                ImageClass::Sampled { kind, multi } => wgpu::BindingType::Texture {
                    sample_type: match kind {
                        ScalarKind::Sint => wgpu::TextureSampleType::Sint,
                        ScalarKind::Uint => wgpu::TextureSampleType::Uint,
                        _ => wgpu::TextureSampleType::Float { filterable: true },
                    },
                    view_dimension,
                    multisampled: *multi,
                },
                ImageClass::Storage { format, access } => wgpu::BindingType::StorageTexture {
                    access: if access.contains(naga::ir::StorageAccess::STORE) {
                        wgpu::StorageTextureAccess::WriteOnly
                    } else {
                        wgpu::StorageTextureAccess::ReadOnly
                    },
                    format: storage_format_to_wgpu(*format),
                    view_dimension,
                },
                ImageClass::External => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension,
                    multisampled: false,
                },
            })
        }
        TypeInner::Sampler { comparison } => Some(wgpu::BindingType::Sampler(if *comparison {
            wgpu::SamplerBindingType::Comparison
        } else {
            wgpu::SamplerBindingType::Filtering
        })),
        _ => {
            let _ = AddressSpace::Handle;
            None
        }
    }
}

/// Reflect a bind group layout from shader globals (auto-layout support).
/// Merges visibility across the given (module, stage) pairs.
pub fn reflect_bind_group_layout(
    modules: &[(Arc<naga::Module>, naga::ShaderStage)],
    group: u32,
) -> Arc<BindGroupLayoutBody> {
    use naga::ir::AddressSpace;
    let mut by_binding: std::collections::HashMap<u32, wgpu::BindGroupLayoutEntry> =
        std::collections::HashMap::new();
    for (module, stage) in modules {
        let visibility = match stage {
            naga::ShaderStage::Vertex => wgpu::ShaderStages::VERTEX,
            naga::ShaderStage::Fragment => wgpu::ShaderStages::FRAGMENT,
            naga::ShaderStage::Compute => wgpu::ShaderStages::COMPUTE,
            _ => wgpu::ShaderStages::NONE,
        };
        for (_, global) in module.global_variables.iter() {
            let Some(binding) = &global.binding else {
                continue;
            };
            if binding.group != group {
                continue;
            }
            let ty = match global.space {
                AddressSpace::Uniform | AddressSpace::Immediate => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                AddressSpace::Storage { access } => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: !access.contains(naga::ir::StorageAccess::STORE),
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                AddressSpace::Handle => {
                    let Some(t) = reflect_global_type(module, global.ty) else {
                        continue;
                    };
                    t
                }
                _ => continue,
            };
            let entry = by_binding
                .entry(binding.binding)
                .or_insert(wgpu::BindGroupLayoutEntry {
                    binding: binding.binding,
                    visibility: wgpu::ShaderStages::NONE,
                    ty,
                    count: None,
                });
            entry.visibility |= visibility;
        }
    }
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = by_binding.into_values().collect();
    entries.sort_by_key(|e| e.binding);
    Arc::new(BindGroupLayoutBody { entries })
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
    validator.validate(&module).map_err(|e| format!("{e:?}"))?;
    Ok(module)
}

pub fn parse_spirv(words: &[u32]) -> Result<naga::Module, String> {
    let opts = naga::front::spv::Options {
        adjust_coordinate_space: true,
        strict_capabilities: false,
        ..Default::default()
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = naga::front::spv::parse_u8_slice(&bytes, &opts).map_err(|e| format!("{e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).map_err(|e| format!("{e:?}"))?;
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
        other => (
            None,
            Some(format!("recwgpu: unsupported shader source {other:?}")),
        ),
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
        self.inner
            .destroyed
            .store(true, std::sync::atomic::Ordering::SeqCst);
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
    fn create_view(&self, desc: &wgpu::TextureViewDescriptor<'_>) -> DispatchTextureView {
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

pub fn render_pipeline_body(desc: &wgpu::RenderPipelineDescriptor<'_>) -> Arc<RenderPipelineBody> {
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
    let fragment = desc.fragment.as_ref().map(|f| {
        let module_body = expand_module_public(f.module);
        let entry_point = f.entry_point.unwrap_or("main").to_string();
        let (solid, probe_span, capture_keys, tile_ok, has_deriv, interval_ok) = module_body
            .module
            .as_ref()
            .map(|m| crate::raster::analyze_fragment(m, &entry_point))
            .unwrap_or((false, false, None, false, false, false));
        let jit = module_body.module.as_ref().and_then(|m| {
            let idx = m
                .entry_points
                .iter()
                .position(|e| e.stage == naga::ShaderStage::Fragment && e.name == entry_point)?;
            let empty_keys = std::collections::HashSet::new();
            let keys = capture_keys.as_deref().unwrap_or(&empty_keys);
            crate::jit::compile_entry(m, idx, keys)
        });
        let batch_jit = if std::env::var("RECWGPU_DISABLE_BATCH").as_deref() == Ok("1") {
            None
        } else {
            module_body.module.as_ref().and_then(|m| {
                let idx = m.entry_points.iter().position(|e| {
                    e.stage == naga::ShaderStage::Fragment && e.name == entry_point
                })?;
                let empty_keys = std::collections::HashSet::new();
                let keys = capture_keys.as_deref().unwrap_or(&empty_keys);
                if std::env::var("RECWGPU_BATCH_FORCE").as_deref() == Ok("1") {
                    crate::jit::compile_entry_inner(m, idx, keys, true)
                } else {
                    crate::jit::compile_entry_batch(m, idx, keys)
                }
            })
        };
        FragmentStateOwned {
            module: module_body,
            entry_point,
            targets: f.targets.iter().map(|t| t.clone()).collect(),
            constants: constants_map(&f.compilation_options),
            solid,
            probe_span,
            interval_ok,
            capture_keys,
            tile_ok,
            has_deriv,
            jit,
            batch_jit,
        }
    });
    let vertex_jit = vertex_module.module.as_ref().and_then(|m| {
        let vname = desc.vertex.entry_point.unwrap_or("main");
        let idx = m
            .entry_points
            .iter()
            .position(|e| e.stage == naga::ShaderStage::Vertex && e.name == vname)?;
        crate::jit::compile_entry(m, idx, &std::collections::HashSet::new())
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
        vertex_jit,
    })
}

impl RayTracingPipelineInterface for RayTracingPipelineBody {
    fn get_bind_group_layout(&self, index: u32) -> DispatchBindGroupLayout {
        let bgl = self
            .layout
            .as_ref()
            .and_then(|l| l.bind_group_layouts.get(index as usize).cloned())
            .unwrap_or_else(|| {
                Arc::new(BindGroupLayoutBody {
                    entries: Vec::new(),
                })
            });
        DispatchBindGroupLayout::custom(BindGroupLayoutWrapper { inner: bgl })
    }
}
