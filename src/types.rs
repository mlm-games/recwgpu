use std::collections::{HashMap, VecDeque};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};

use wgpu::custom::*;

#[derive(Clone, Debug)]
pub struct Config {
    pub threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self { threads: 0 }
    }
}

pub struct DeviceState {
    pub config: Config,
    pub features: wgpu::Features,
    pub limits: wgpu::Limits,
    pub info: wgpu::AdapterInfo,
    pub pool: Option<rayon::ThreadPool>,
    pub submissions: std::sync::atomic::AtomicU64,
    pub start: std::time::Instant,
    pub lost_callback: Mutex<Option<Box<dyn FnOnce(wgpu::DeviceLostReason, String) + Send>>>,
    pub uncaptured: Mutex<Option<Arc<dyn wgpu::UncapturedErrorHandler>>>,
    pub destroyed: AtomicBool,
    pub error_scopes: Mutex<Vec<(wgpu::ErrorFilter, Vec<wgpu::Error>)>>,
    pub unsupported: Mutex<UnsupportedLog>,
    pub compute_pool: Arc<ComputeThreadPool>,
    pub atomic_lock: Arc<Mutex<()>>,
}

struct ComputePoolState {
    queue: VecDeque<Box<dyn FnOnce() + Send>>,
    shutdown: bool,
}

struct ComputePoolInner {
    state: Mutex<ComputePoolState>,
    available: Condvar,
}

pub struct ComputeThreadPool {
    inner: Arc<ComputePoolInner>,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    batch_lock: Mutex<()>,
}

impl ComputeThreadPool {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ComputePoolInner {
                state: Mutex::new(ComputePoolState {
                    queue: VecDeque::new(),
                    shutdown: false,
                }),
                available: Condvar::new(),
            }),
            workers: Mutex::new(Vec::new()),
            batch_lock: Mutex::new(()),
        }
    }

    fn ensure_workers(&self, n: usize) -> usize {
        let mut workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        while workers.len() < n.min(1024) {
            let inner = self.inner.clone();
            match std::thread::Builder::new().spawn(move || {
                loop {
                    let job = {
                        let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = state.queue.pop_front() {
                                break job;
                            }
                            if state.shutdown {
                                return;
                            }
                            state = inner
                                .available
                                .wait(state)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            }) {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        workers.len()
    }

    pub fn run_batch(&self, jobs: Vec<Box<dyn FnOnce() + Send>>) {
        let _batch_guard = self.batch_lock.lock().unwrap_or_else(|e| e.into_inner());
        if jobs.is_empty() {
            return;
        }
        let worker_count = self.ensure_workers(jobs.len());
        struct LatchState {
            remaining: usize,
            payload: Option<Box<dyn std::any::Any + Send>>,
        }
        let latch = Arc::new((
            Mutex::new(LatchState {
                remaining: jobs.len(),
                payload: None,
            }),
            Condvar::new(),
        ));
        let wrap = |job: Box<dyn FnOnce() + Send>| -> Box<dyn FnOnce() + Send> {
            let latch = latch.clone();
            Box::new(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                let displaced = {
                    let mut st = latch.0.lock().unwrap_or_else(|e| e.into_inner());
                    let displaced = match result {
                        Err(payload) if st.payload.is_none() => {
                            st.payload = Some(payload);
                            None
                        }
                        Err(payload) => Some(payload),
                        Ok(_) => None,
                    };
                    st.remaining -= 1;
                    latch.1.notify_all();
                    displaced
                };
                drop(displaced);
            })
        };
        let mut overflow: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            for (i, job) in jobs.into_iter().enumerate() {
                let wrapped = wrap(job);
                if i < worker_count {
                    state.queue.push_back(wrapped);
                } else {
                    overflow.push(wrapped);
                }
            }
        }
        self.inner.available.notify_all();
        for job in overflow {
            job();
        }
        let mut st = latch.0.lock().unwrap_or_else(|e| e.into_inner());
        while st.remaining > 0 {
            st = latch.1.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(payload) = st.payload.take() {
            drop(st);
            std::panic::resume_unwind(payload);
        }
    }
}

impl Default for ComputeThreadPool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ComputeThreadPool {
    fn drop(&mut self) {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
        }
        self.inner.available.notify_all();
        let mut workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        for handle in workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
pub struct UnsupportedLog {
    pub messages: Vec<String>,
    pub count: usize,
}

impl DeviceState {
    pub fn note_unsupported(&self, msg: impl Into<String>) {
        let msg = msg.into();
        let mut log = self.unsupported.lock().unwrap();
        log.count += 1;
        log::warn!("recwgpu unsupported: {msg}");
        if log.messages.len() < 64 && !log.messages.contains(&msg) {
            log.messages.push(msg);
        }
    }

    pub fn elapsed_us(&self) -> u64 {
        self.start.elapsed().as_micros() as u64
    }
}

pub fn adapter_info() -> wgpu::AdapterInfo {
    wgpu::AdapterInfo {
        name: "recwgpu (CPU)".to_string(),
        vendor: 0,
        device: 0,
        device_type: wgpu::DeviceType::Cpu,
        driver: "recwgpu".to_string(),
        driver_info: format!("wgpu-cpu backend {}", env!("CARGO_PKG_VERSION")),
        backend: wgpu::Backend::Vulkan,
        subgroup_min_size: 32,
        subgroup_max_size: 32,
        device_pci_bus_id: String::new(),
        transient_saves_memory: None,
        limit_bucket: None,
        queue_families: Vec::new(),
    }
}

pub fn supported_features() -> wgpu::Features {
    wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::VERTEX_WRITABLE_STORAGE
        | wgpu::Features::INDIRECT_FIRST_INSTANCE
        | wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        | wgpu::Features::TEXTURE_COMPRESSION_BC
}

pub struct BufferInner {
    pub data: Mutex<Vec<u8>>,
    pub size: u64,
    pub usage: wgpu::BufferUsages,
    pub mapped: Mutex<Option<(wgpu::MapMode, std::ops::Range<u64>)>>,
    pub destroyed: AtomicBool,
}

impl std::fmt::Debug for BufferInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BufferInner(size={})", self.size)
    }
}

#[derive(Debug)]
pub struct BufferBody {
    pub inner: Arc<BufferInner>,
}

pub struct TexLevel {
    pub width: u32,
    pub height: u32,
    pub depth_layers: u32,
    pub data: Mutex<Vec<u8>>,
}

pub struct TextureInner {
    pub size: wgpu::Extent3d,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: wgpu::TextureDimension,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
    pub binding_dim: Option<wgpu::TextureViewDimension>,
    pub levels: Vec<TexLevel>,
    pub destroyed: AtomicBool,
}

impl std::fmt::Debug for TextureInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TextureInner({:?} {:?})", self.size, self.format)
    }
}

impl TextureInner {
    pub fn level(&self, mip: u32) -> Option<&TexLevel> {
        self.levels.get(mip as usize)
    }

    pub fn level_dims(&self, mip: u32) -> (u32, u32, u32) {
        match self.level(mip) {
            Some(l) => (l.width, l.height, l.depth_layers),
            None => (1, 1, 1),
        }
    }

    pub fn total_samples(&self) -> u32 {
        self.sample_count.max(1)
    }
}

#[derive(Debug)]
pub struct TextureBody {
    pub inner: Arc<TextureInner>,
}

#[derive(Debug, Clone)]
pub struct TextureViewInner {
    pub texture: Arc<TextureInner>,
    pub format: wgpu::TextureFormat,
    pub dimension: wgpu::TextureViewDimension,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
    pub aspect: wgpu::TextureAspect,
}

impl TextureViewInner {
    pub fn mip_count(&self) -> u32 {
        self.mip_level_count.unwrap_or_else(|| {
            self.texture
                .mip_level_count
                .saturating_sub(self.base_mip_level)
                .max(1)
        })
    }

    pub fn layer_count(&self) -> u32 {
        self.array_layer_count.unwrap_or_else(|| {
            let total = match self.texture.dimension {
                wgpu::TextureDimension::D1 | wgpu::TextureDimension::D2 => {
                    self.texture.size.depth_or_array_layers
                }
                wgpu::TextureDimension::D3 => 1,
            };
            total.saturating_sub(self.base_array_layer).max(1)
        })
    }
}

#[derive(Debug)]
pub struct TextureViewBody {
    pub inner: Arc<TextureViewInner>,
}

#[derive(Debug, Clone)]
pub struct SamplerInner {
    pub address_u: wgpu::AddressMode,
    pub address_v: wgpu::AddressMode,
    pub address_w: wgpu::AddressMode,
    pub mag_filter: wgpu::FilterMode,
    pub min_filter: wgpu::FilterMode,
    pub mipmap_filter: wgpu::MipmapFilterMode,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub compare: Option<wgpu::CompareFunction>,
}

#[derive(Debug)]
pub struct SamplerBody {
    pub inner: Arc<SamplerInner>,
}

#[derive(Debug)]
pub struct ShaderModuleBody {
    pub label: Option<String>,
    pub module: Option<Arc<naga::Module>>,
    pub error: Option<String>,
}

#[derive(Debug)]
pub struct BindGroupLayoutBody {
    pub entries: Vec<wgpu::BindGroupLayoutEntry>,
}

#[derive(Debug)]
pub struct BindGroupLayoutWrapper {
    pub inner: Arc<BindGroupLayoutBody>,
}

impl BindGroupLayoutInterface for BindGroupLayoutWrapper {}

#[derive(Clone)]
pub enum BoundResource {
    Buffer {
        buffer: Arc<BufferInner>,
        offset: u64,
        size: u64,
    },
    TextureView(Arc<TextureViewInner>),
    Sampler(Arc<SamplerInner>),
}

impl std::fmt::Debug for BoundResource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoundResource::Buffer { size, .. } => write!(f, "Buffer(size={size})"),
            BoundResource::TextureView(v) => write!(f, "TextureView({:?})", v.format),
            BoundResource::Sampler(_) => write!(f, "Sampler"),
        }
    }
}

#[derive(Debug)]
pub struct BindGroupBody {
    pub entries: HashMap<u32, BoundResource>,
    pub layout: Option<Arc<BindGroupLayoutBody>>,
}

#[derive(Debug)]
pub struct PipelineLayoutBody {
    pub bind_group_layouts: Vec<Arc<BindGroupLayoutBody>>,
    pub immediate_size: u32,
}

#[derive(Debug, Clone)]
pub struct VertexAttributeOwned {
    pub shader_location: u32,
    pub offset: wgpu::BufferAddress,
    pub format: wgpu::VertexFormat,
}

#[derive(Debug, Clone)]
pub struct VertexBufferLayoutOwned {
    pub array_stride: wgpu::BufferAddress,
    pub step_mode: wgpu::VertexStepMode,
    pub attributes: Vec<VertexAttributeOwned>,
}

#[derive(Debug)]
pub struct RenderPipelineBody {
    pub label: Option<String>,
    pub vertex_module: Arc<ShaderModuleBody>,
    pub vertex_entry: String,
    pub vertex_buffers: Vec<Option<VertexBufferLayoutOwned>>,
    pub fragment: Option<FragmentStateOwned>,
    pub primitive: wgpu::PrimitiveState,
    pub depth_stencil: Option<wgpu::DepthStencilState>,
    pub multisample_count: u32,
    pub multisample_mask: u64,
    pub alpha_to_coverage: bool,
    pub layout: Arc<PipelineLayoutBody>,
    pub constants: HashMap<String, f64>,
    pub vertex_jit: Option<Arc<crate::jit::CompiledEntry>>,
}

#[derive(Debug, Clone)]
pub struct FragmentStateOwned {
    pub module: Arc<ShaderModuleBody>,
    pub entry_point: String,
    pub targets: Vec<Option<wgpu::ColorTargetState>>,
    pub constants: HashMap<String, f64>,
    pub solid: bool,
    pub probe_span: bool,
    pub interval_ok: bool,
    pub capture_keys: Option<Arc<std::collections::HashSet<(u8, usize, usize)>>>,
    pub tile_ok: bool,
    pub has_deriv: bool,
    pub jit: Option<Arc<crate::jit::CompiledEntry>>,
    pub batch_jit: Option<Arc<crate::jit::CompiledEntry>>,
}

#[derive(Debug)]
pub struct ComputePipelineBody {
    pub label: Option<String>,
    pub module: Arc<ShaderModuleBody>,
    pub entry_point: String,
    pub layout: Arc<PipelineLayoutBody>,
    pub constants: HashMap<String, f64>,
}

#[derive(Debug)]
pub struct RayTracingPipelineBody {
    pub layout: Option<Arc<PipelineLayoutBody>>,
}

#[derive(Debug)]
pub struct QuerySetBody {
    pub ty: wgpu::QueryType,
    pub count: u32,
    pub data: Mutex<Vec<u64>>,
}

#[derive(Debug)]
pub struct StubBody;

#[derive(Debug, Clone)]
pub struct TexelCopyBufferLayoutOwned {
    pub offset: wgpu::BufferAddress,
    pub bytes_per_row: Option<u32>,
    pub rows_per_image: Option<u32>,
}

impl From<&wgpu::TexelCopyBufferLayout> for TexelCopyBufferLayoutOwned {
    fn from(v: &wgpu::TexelCopyBufferLayout) -> Self {
        Self {
            offset: v.offset,
            bytes_per_row: v.bytes_per_row,
            rows_per_image: v.rows_per_image,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Draw {
    Draw {
        vertices: std::ops::Range<u32>,
        instances: std::ops::Range<u32>,
    },
    DrawIndexed {
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    },
    DrawIndirect {
        buffer: Arc<BufferInner>,
        offset: u64,
        indexed: bool,
    },
    MultiDrawIndirect {
        buffer: Arc<BufferInner>,
        offset: u64,
        count: u32,
        indexed: bool,
        count_buffer: Option<(Arc<BufferInner>, u64)>,
        max_count: u32,
    },
    MeshTasks {
        groups: [u32; 3],
    },
}

#[derive(Debug, Clone, Copy)]
pub struct PassBits {
    pub blend_constant: wgpu::Color,
    pub viewport: Option<(f32, f32, f32, f32, f32, f32)>,
    pub scissor: Option<(u32, u32, u32, u32)>,
    pub stencil_reference: u32,
}

impl Default for PassBits {
    fn default() -> Self {
        Self {
            blend_constant: wgpu::Color::TRANSPARENT,
            viewport: None,
            scissor: None,
            stencil_reference: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DrawSnapshot {
    pub pipeline: Option<Arc<RenderPipelineBody>>,
    pub bind_groups: HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    pub vertex_buffers: Vec<Option<(Arc<BufferInner>, u64, Option<u64>)>>,
    pub index_buffer: Option<(Arc<BufferInner>, wgpu::IndexFormat, u64, Option<u64>)>,
    pub immediates: Vec<u8>,
    pub bits: PassBits,
}

#[derive(Debug, Clone)]
pub struct SnapshotDraw {
    pub snap: DrawSnapshot,
    pub draw: Draw,
}

#[derive(Debug, Clone)]
pub struct RenderBundleState {
    pub pipeline: Option<Arc<RenderPipelineBody>>,
    pub bind_groups: HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    pub vertex_buffers: Vec<Option<(Arc<BufferInner>, u64, Option<u64>)>>,
    pub index_buffer: Option<(Arc<BufferInner>, wgpu::IndexFormat, u64, Option<u64>)>,
    pub immediates: Vec<u8>,
    pub draws: Vec<SnapshotDraw>,
}

impl Default for RenderBundleState {
    fn default() -> Self {
        Self {
            pipeline: None,
            bind_groups: HashMap::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            immediates: Vec::new(),
            draws: Vec::new(),
        }
    }
}

impl RenderPassState {
    pub fn bits(&self) -> PassBits {
        PassBits {
            blend_constant: self.blend_constant,
            viewport: self.viewport,
            scissor: self.scissor,
            stencil_reference: self.stencil_reference,
        }
    }

    pub fn push_draw(&mut self, draw: Draw) {
        let snap = DrawSnapshot {
            pipeline: self.pipeline.clone(),
            bind_groups: self.bind_groups.clone(),
            vertex_buffers: self.vertex_buffers.clone(),
            index_buffer: self.index_buffer.clone(),
            immediates: self.immediates.clone(),
            bits: self.bits(),
        };
        self.draws.push(PassDraw::Own(SnapshotDraw { snap, draw }));
    }
}

impl RenderBundleState {
    pub fn push_draw(&mut self, draw: Draw) {
        let snap = DrawSnapshot {
            pipeline: self.pipeline.clone(),
            bind_groups: self.bind_groups.clone(),
            vertex_buffers: self.vertex_buffers.clone(),
            index_buffer: self.index_buffer.clone(),
            immediates: self.immediates.clone(),
            bits: PassBits::default(),
        };
        self.draws.push(SnapshotDraw { snap, draw });
    }
}

#[derive(Debug)]
pub struct RenderBundleBody {
    pub state: RenderBundleState,
}

#[derive(Debug, Clone)]
pub struct ColorAttachmentOwned {
    pub view: Arc<TextureViewInner>,
    pub resolve_target: Option<Arc<TextureViewInner>>,
    pub load_op: wgpu::LoadOp<wgpu::Color>,
    pub store_op: wgpu::StoreOp,
    pub clear_color: wgpu::Color,
}

#[derive(Debug, Clone)]
pub struct DepthStencilAttachmentOwned {
    pub view: Arc<TextureViewInner>,
    pub depth_load_op: wgpu::LoadOp<f32>,
    pub depth_store_op: wgpu::StoreOp,
    pub depth_clear_value: Option<f32>,
    pub stencil_load_op: wgpu::LoadOp<u32>,
    pub stencil_store_op: wgpu::StoreOp,
    pub stencil_clear_value: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct RenderPassDescOwned {
    pub color_attachments: Vec<Option<ColorAttachmentOwned>>,
    pub depth_stencil_attachment: Option<DepthStencilAttachmentOwned>,
    pub occlusion_query: Option<Arc<QuerySetBody>>,
    pub timestamp_begin: Option<(Arc<QuerySetBody>, u32)>,
    pub timestamp_end: Option<(Arc<QuerySetBody>, u32)>,
}

pub fn write_query_value(qs: &QuerySetBody, idx: u32, value: u64) {
    let mut data = qs.data.lock().unwrap();
    if (idx as usize) < data.len() {
        data[idx as usize] = value;
    }
}

#[derive(Debug, Clone)]
pub enum PassDraw {
    Own(SnapshotDraw),
    Bundle(Box<RenderBundleState>, PassBits),
}

#[derive(Debug, Clone)]
pub struct OcclusionSegment {
    pub query: Arc<QuerySetBody>,
    pub index: u32,
    pub begin: u32,
    pub end: Option<u32>,
}

#[derive(Debug)]
pub struct RenderPassState {
    pub desc: RenderPassDescOwned,
    pub pipeline: Option<Arc<RenderPipelineBody>>,
    pub bind_groups: HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    pub vertex_buffers: Vec<Option<(Arc<BufferInner>, u64, Option<u64>)>>,
    pub index_buffer: Option<(Arc<BufferInner>, wgpu::IndexFormat, u64, Option<u64>)>,
    pub blend_constant: wgpu::Color,
    pub scissor: Option<(u32, u32, u32, u32)>,
    pub viewport: Option<(f32, f32, f32, f32, f32, f32)>,
    pub stencil_reference: u32,
    pub immediates: Vec<u8>,
    pub draws: Vec<PassDraw>,
    pub occlusion_segments: Vec<OcclusionSegment>,
    pub timestamps: Vec<(u32, Arc<QuerySetBody>, u32)>,
}

#[derive(Debug, Clone)]
pub struct ComputeSnapshot {
    pub pipeline: Option<Arc<ComputePipelineBody>>,
    pub bind_groups: HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    pub immediates: Vec<u8>,
}

impl Default for RenderPassState {
    fn default() -> Self {
        Self {
            desc: RenderPassDescOwned {
                color_attachments: Vec::new(),
                depth_stencil_attachment: None,
                occlusion_query: None,
                timestamp_begin: None,
                timestamp_end: None,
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
        }
    }
}

#[derive(Debug)]
pub enum DispatchRec {
    Workgroups {
        x: u32,
        y: u32,
        z: u32,
        snap: ComputeSnapshot,
    },
    Indirect {
        buffer: Arc<BufferInner>,
        offset: u64,
        snap: ComputeSnapshot,
    },
}

#[derive(Debug, Default)]
pub struct ComputePassState {
    pub pipeline: Option<Arc<ComputePipelineBody>>,
    pub bind_groups: HashMap<u32, (Arc<BindGroupBody>, Vec<wgpu::DynamicOffset>)>,
    pub immediates: Vec<u8>,
    pub dispatches: Vec<DispatchRec>,
    pub timestamps: Vec<(u32, Arc<QuerySetBody>, u32)>,
    pub timestamp_begin: Option<(Arc<QuerySetBody>, u32)>,
    pub timestamp_end: Option<(Arc<QuerySetBody>, u32)>,
}

impl ComputePassState {
    pub fn snapshot(&self) -> ComputeSnapshot {
        ComputeSnapshot {
            pipeline: self.pipeline.clone(),
            bind_groups: self.bind_groups.clone(),
            immediates: self.immediates.clone(),
        }
    }
}

#[derive(Debug)]
pub enum Command {
    CopyBufferToBuffer {
        src: Arc<BufferInner>,
        src_offset: u64,
        dst: Arc<BufferInner>,
        dst_offset: u64,
        size: u64,
    },
    CopyBufferToTexture {
        src: Arc<BufferInner>,
        layout: TexelCopyBufferLayoutOwned,
        dst: Arc<TextureInner>,
        dst_mip: u32,
        dst_origin: wgpu::Origin3d,
        aspect: wgpu::TextureAspect,
        size: wgpu::Extent3d,
    },
    CopyTextureToBuffer {
        src: Arc<TextureInner>,
        src_mip: u32,
        src_origin: wgpu::Origin3d,
        aspect: wgpu::TextureAspect,
        dst: Arc<BufferInner>,
        layout: TexelCopyBufferLayoutOwned,
        size: wgpu::Extent3d,
    },
    CopyTextureToTexture {
        src: Arc<TextureInner>,
        src_mip: u32,
        src_origin: wgpu::Origin3d,
        src_aspect: wgpu::TextureAspect,
        dst: Arc<TextureInner>,
        dst_mip: u32,
        dst_origin: wgpu::Origin3d,
        dst_aspect: wgpu::TextureAspect,
        size: wgpu::Extent3d,
    },
    ClearTexture {
        tex: Arc<TextureInner>,
        range: wgpu::ImageSubresourceRange,
    },
    ClearBuffer {
        buf: Arc<BufferInner>,
        offset: u64,
        size: Option<u64>,
    },
    ComputePass(Box<ComputePassState>),
    RenderPass(Box<RenderPassState>),
    WriteTimestamp {
        query_set: Arc<QuerySetBody>,
        index: u32,
    },
    ResolveQuerySet {
        query_set: Arc<QuerySetBody>,
        destination: Arc<BufferInner>,
        destination_offset: u64,
    },
}

#[derive(Debug)]
pub struct CommandBufferBody {
    pub commands: Mutex<Vec<Command>>,
}

#[derive(Debug, Clone)]
pub struct SurfaceConfigOwned {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub present_mode: wgpu::PresentMode,
    pub alpha_mode: wgpu::CompositeAlphaMode,
}

#[derive(Clone, Copy)]
pub struct WrapDisplay(pub Option<raw_window_handle::RawDisplayHandle>);

impl raw_window_handle::HasDisplayHandle for WrapDisplay {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        match self.0 {
            Some(d) => Ok(unsafe { raw_window_handle::DisplayHandle::borrow_raw(d) }),
            None => Err(raw_window_handle::HandleError::NotSupported),
        }
    }
}

#[derive(Clone, Copy)]
pub struct WrapWindow(pub raw_window_handle::RawWindowHandle);

impl raw_window_handle::HasWindowHandle for WrapWindow {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(self.0) })
    }
}

unsafe impl Send for WrapWindow {}
unsafe impl Sync for WrapWindow {}
unsafe impl Send for WrapDisplay {}
unsafe impl Sync for WrapDisplay {}

pub struct SurfaceInner {
    pub window: WrapWindow,
    pub display: Option<WrapDisplay>,
    pub config: Mutex<Option<SurfaceConfigOwned>>,
    pub discarded: AtomicBool,
    pub sb_context: Mutex<Option<softbuffer::Context<WrapDisplay>>>,
    pub sb_context_failed: AtomicBool,
    pub sb_surface: Mutex<Option<softbuffer::Surface<WrapDisplay, WrapWindow>>>,
}

impl std::fmt::Debug for SurfaceInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SurfaceInner")
    }
}

#[derive(Debug)]
pub struct SurfaceBody {
    pub inner: Arc<SurfaceInner>,
}

#[derive(Debug)]
pub struct SurfaceOutputDetailBody {
    pub surface: Arc<SurfaceInner>,
    pub texture: Option<Arc<TextureInner>>,
}

pub fn format_block_dims(format: wgpu::TextureFormat) -> (u32, u32) {
    let (w, h) = format.block_dimensions();
    (w.max(1), h.max(1))
}

pub fn texel_bytes(format: wgpu::TextureFormat) -> usize {
    // block_copy_size(None) reports the depth texel size (4) for the combined
    // format; our storage holds depth (4) + stencil (1) padded to 8.
    if format == wgpu::TextureFormat::Depth32FloatStencil8 {
        return 8;
    }
    format.block_copy_size(None).unwrap_or(4).max(1) as usize
}

pub fn level_byte_size(format: wgpu::TextureFormat, w: u32, h: u32, depth: u32) -> usize {
    let (bw, bh) = format_block_dims(format);
    let blocks_w = (w.max(1)).div_ceil(bw);
    let blocks_h = (h.max(1)).div_ceil(bh);
    texel_bytes(format) * (blocks_w as usize) * (blocks_h as usize) * (depth.max(1) as usize)
}

pub fn row_bytes(format: wgpu::TextureFormat, w: u32) -> usize {
    let (bw, _) = format_block_dims(format);
    (w.max(1)).div_ceil(bw) as usize * texel_bytes(format)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    /// Bytes per row in texture storage for this plane.
    pub storage_row_bytes: usize,
    /// Bytes between array layers in texture storage for this plane.
    pub storage_layer_stride: usize,
    /// Bytes per texel/block of this plane in a packed buffer copy.
    pub block_bytes: usize,
    /// Offset of this plane's texel bytes within a storage texel.
    pub offset_in_texel: usize,
}

pub fn stencil_offset_in_texel(format: wgpu::TextureFormat) -> usize {
    match format {
        wgpu::TextureFormat::Depth32FloatStencil8 => 4,
        _ => 0,
    }
}

/// Single source of truth for plane offset math in texture storage.
/// `level_width`/`level_height` are the full texture level dimensions.
pub fn plane_layout(
    format: wgpu::TextureFormat,
    aspect: wgpu::TextureAspect,
    level_width: u32,
    level_height: u32,
) -> PlaneLayout {
    let (bw, bh) = format_block_dims(format);
    let texel = texel_bytes(format);
    let blocks_w = (level_width.max(1)).div_ceil(bw) as usize;
    let blocks_h = (level_height.max(1)).div_ceil(bh) as usize;
    let storage_row_bytes = blocks_w * texel;
    match aspect {
        wgpu::TextureAspect::DepthOnly => PlaneLayout {
            storage_row_bytes,
            storage_layer_stride: storage_row_bytes * blocks_h,
            block_bytes: 4,
            offset_in_texel: 0,
        },
        wgpu::TextureAspect::StencilOnly => PlaneLayout {
            storage_row_bytes,
            storage_layer_stride: storage_row_bytes * blocks_h,
            block_bytes: 1,
            offset_in_texel: stencil_offset_in_texel(format),
        },
        _ => PlaneLayout {
            storage_row_bytes,
            storage_layer_stride: storage_row_bytes * blocks_h,
            block_bytes: texel,
            offset_in_texel: 0,
        },
    }
}
