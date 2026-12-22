use std::sync::Arc;
use serde::{Deserialize, Serialize};
use crate::color::Color;
use crate::types::GpuType;

pub type HandleId = Arc<str>;

/// Helper to convert any string-like into HandleId without double-allocating if already Arc<str>
#[inline]
pub fn make_id(s: impl AsRef<str>) -> HandleId {
    Arc::from(s.as_ref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Topology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
}

impl From<Topology> for wgpu::PrimitiveTopology {
    fn from(t: Topology) -> Self {
        match t {
            Topology::PointList => wgpu::PrimitiveTopology::PointList,
            Topology::LineList => wgpu::PrimitiveTopology::LineList,
            Topology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
            Topology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
            Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepMode {
    Vertex,
    Instance,
}

impl From<StepMode> for wgpu::VertexStepMode {
    fn from(s: StepMode) -> Self {
        match s {
            StepMode::Vertex => wgpu::VertexStepMode::Vertex,
            StepMode::Instance => wgpu::VertexStepMode::Instance,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndexFormat {
    Uint16,
    Uint32,
}

impl From<IndexFormat> for wgpu::IndexFormat {
    fn from(f: IndexFormat) -> Self {
        match f {
            IndexFormat::Uint16 => wgpu::IndexFormat::Uint16,
            IndexFormat::Uint32 => wgpu::IndexFormat::Uint32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AddressMode {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
}

impl From<AddressMode> for wgpu::AddressMode {
    fn from(a: AddressMode) -> Self {
        match a {
            AddressMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
            AddressMode::Repeat => wgpu::AddressMode::Repeat,
            AddressMode::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterMode {
    Nearest,
    Linear,
}

impl From<FilterMode> for wgpu::FilterMode {
    fn from(f: FilterMode) -> Self {
        match f {
            FilterMode::Nearest => wgpu::FilterMode::Nearest,
            FilterMode::Linear => wgpu::FilterMode::Linear,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DepthFormat {
    Depth32Float,
    Depth24Plus,
    Depth24PlusStencil8,
}

impl DepthFormat {
    /// Returns `true` when this depth format includes a stencil aspect (e.g. `Depth24PlusStencil8`).
    #[inline]
    pub const fn has_stencil(self) -> bool {
        matches!(self, DepthFormat::Depth24PlusStencil8)
    }
}

impl From<DepthFormat> for wgpu::TextureFormat {
    fn from(d: DepthFormat) -> Self {
        match d {
            DepthFormat::Depth32Float => wgpu::TextureFormat::Depth32Float,
            DepthFormat::Depth24Plus => wgpu::TextureFormat::Depth24Plus,
            DepthFormat::Depth24PlusStencil8 => wgpu::TextureFormat::Depth24PlusStencil8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompareFunction {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl From<CompareFunction> for wgpu::CompareFunction {
    fn from(c: CompareFunction) -> Self {
        match c {
            CompareFunction::Never => wgpu::CompareFunction::Never,
            CompareFunction::Less => wgpu::CompareFunction::Less,
            CompareFunction::Equal => wgpu::CompareFunction::Equal,
            CompareFunction::LessEqual => wgpu::CompareFunction::LessEqual,
            CompareFunction::Greater => wgpu::CompareFunction::Greater,
            CompareFunction::NotEqual => wgpu::CompareFunction::NotEqual,
            CompareFunction::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
            CompareFunction::Always => wgpu::CompareFunction::Always,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StencilOperation {
    Keep,
    Zero,
    Replace,
    Invert,
    IncrementClamp,
    DecrementClamp,
    IncrementWrap,
    DecrementWrap,
}

impl From<StencilOperation> for wgpu::StencilOperation {
    fn from(op: StencilOperation) -> Self {
        match op {
            StencilOperation::Keep => wgpu::StencilOperation::Keep,
            StencilOperation::Zero => wgpu::StencilOperation::Zero,
            StencilOperation::Replace => wgpu::StencilOperation::Replace,
            StencilOperation::Invert => wgpu::StencilOperation::Invert,
            StencilOperation::IncrementClamp => wgpu::StencilOperation::IncrementClamp,
            StencilOperation::DecrementClamp => wgpu::StencilOperation::DecrementClamp,
            StencilOperation::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
            StencilOperation::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StencilFaceSpec {
    pub compare: CompareFunction,
    pub fail_op: StencilOperation,
    pub depth_fail_op: StencilOperation,
    pub pass_op: StencilOperation,
}

impl StencilFaceSpec {
    pub const IGNORE: Self = Self {
        compare: CompareFunction::Always,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Keep,
    };

    pub const fn new(
        compare: CompareFunction,
        fail_op: StencilOperation,
        depth_fail_op: StencilOperation,
        pass_op: StencilOperation,
    ) -> Self {
        Self {
            compare,
            fail_op,
            depth_fail_op,
            pass_op,
        }
    }
}

impl Default for StencilFaceSpec {
    fn default() -> Self {
        Self::IGNORE
    }
}

impl From<StencilFaceSpec> for wgpu::StencilFaceState {
    fn from(s: StencilFaceSpec) -> Self {
        wgpu::StencilFaceState {
            compare: s.compare.into(),
            fail_op: s.fail_op.into(),
            depth_fail_op: s.depth_fail_op.into(),
            pass_op: s.pass_op.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StencilSpec {
    pub front: StencilFaceSpec,
    pub back: StencilFaceSpec,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl Default for StencilSpec {
    fn default() -> Self {
        Self {
            front: StencilFaceSpec::IGNORE,
            back: StencilFaceSpec::IGNORE,
            read_mask: 0,
            write_mask: 0,
        }
    }
}

impl From<StencilSpec> for wgpu::StencilState {
    fn from(s: StencilSpec) -> Self {
        wgpu::StencilState {
            front: s.front.into(),
            back: s.back.into(),
            read_mask: s.read_mask,
            write_mask: s.write_mask,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthStencilSpec {
    pub format: DepthFormat,
    pub depth_write_enabled: bool,
    pub depth_compare: CompareFunction,
    #[serde(default)]
    pub stencil: StencilSpec,
    #[serde(default)]
    pub bias_constant: i32,
    #[serde(default)]
    pub bias_slope_scale: f32,
}

impl DepthStencilSpec {
    pub fn new(format: DepthFormat, depth_compare: CompareFunction, depth_write_enabled: bool) -> Self {
        Self {
            format,
            depth_write_enabled,
            depth_compare,
            stencil: StencilSpec::default(),
            bias_constant: 0,
            bias_slope_scale: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthAttachmentSpec {
    pub format: DepthFormat,
    pub clear_depth: Option<f32>,
    #[serde(default)]
    pub clear_stencil: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    None,
    Replace,
    Alpha,
    Add,
}

impl From<BlendMode> for Option<wgpu::BlendState> {
    fn from(b: BlendMode) -> Self {
        match b {
            BlendMode::None => None,
            BlendMode::Replace => Some(wgpu::BlendState::REPLACE),
            BlendMode::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
            BlendMode::Add => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    pub data_type: GpuType,
}

impl FieldSpec {
    pub fn new(name: impl Into<String>, data_type: GpuType) -> Self {
        Self {
            name: name.into(),
            data_type,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ResourceSpec {
    Uniform {
        name: HandleId,
        fields: Vec<FieldSpec>,
        data: Vec<u8>,
    },
    VertexBuffer {
        name: HandleId,
        fields: Vec<FieldSpec>,
        step_mode: StepMode,
    },
    IndexBuffer {
        name: HandleId,
        format: IndexFormat,
        index_count: u32,
    },
    Texture2D {
        name: HandleId,
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    Texture2DArray {
        name: HandleId,
        width: u32,
        height: u32,
        layers: u32,
        mip_level_count: u32,
    },
    Sampler {
        name: HandleId,
        address_mode_u: AddressMode,
        address_mode_v: AddressMode,
        mag_filter: FilterMode,
        min_filter: FilterMode,
        mipmap_filter: FilterMode,
    },
    StorageBuffer {
        name: HandleId,
        element_fields: Vec<FieldSpec>,
        element_size: usize,
        count: usize,
        read_only: bool,
        data: Vec<u8>,
    },
}

impl ResourceSpec {
    #[inline]
    pub fn name(&self) -> &str {
        match self {
            ResourceSpec::Uniform { name, .. } => name.as_ref(),
            ResourceSpec::VertexBuffer { name, .. } => name.as_ref(),
            ResourceSpec::IndexBuffer { name, .. } => name.as_ref(),
            ResourceSpec::Texture2D { name, .. } => name.as_ref(),
            ResourceSpec::Texture2DArray { name, .. } => name.as_ref(),
            ResourceSpec::Sampler { name, .. } => name.as_ref(),
            ResourceSpec::StorageBuffer { name, .. } => name.as_ref(),
        }
    }

    #[inline]
    pub fn handle_id(&self) -> HandleId {
        match self {
            ResourceSpec::Uniform { name, .. } => Arc::clone(name),
            ResourceSpec::VertexBuffer { name, .. } => Arc::clone(name),
            ResourceSpec::IndexBuffer { name, .. } => Arc::clone(name),
            ResourceSpec::Texture2D { name, .. } => Arc::clone(name),
            ResourceSpec::Texture2DArray { name, .. } => Arc::clone(name),
            ResourceSpec::Sampler { name, .. } => Arc::clone(name),
            ResourceSpec::StorageBuffer { name, .. } => Arc::clone(name),
        }
    }
}

fn default_sample_count() -> u32 {
    1
}

fn default_color_writes() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineSpec {
    pub name: HandleId,
    pub topology: Topology,
    pub blend_mode: BlendMode,
    #[serde(default = "default_color_writes")]
    pub color_writes: bool,
    pub cull_mode: Option<CullMode>,
    pub depth_stencil: Option<DepthStencilSpec>,
    #[serde(default = "default_sample_count")]
    pub sample_count: u32,
    #[serde(default)]
    pub varyings: Vec<FieldSpec>,
    #[serde(default)]
    pub wgsl_helpers: String,
    #[serde(default)]
    pub fragment_front_facing: bool,
    pub vertex_code: String,
    pub fragment_code: String,
    pub bound_resources: Vec<HandleId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CullMode {
    Front,
    Back,
}

impl From<CullMode> for wgpu::Face {
    fn from(c: CullMode) -> Self {
        match c {
            CullMode::Front => wgpu::Face::Front,
            CullMode::Back => wgpu::Face::Back,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputePipelineSpec {
    pub name: HandleId,
    pub workgroup_size: [u32; 3],
    pub compute_code: String,
    pub bound_resources: Vec<HandleId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DrawCallSpec {
    pub pipeline_name: HandleId,
    pub vertex_buffer_name: Option<HandleId>,
    pub index_buffer_name: Option<HandleId>,
    pub index_format: Option<IndexFormat>,
    pub vertex_count: Option<u32>,
    pub index_count: Option<u32>,
    pub instance_count: Option<u32>,
    #[serde(default)]
    pub stencil_reference: Option<u32>,
}

impl DrawCallSpec {
    #[inline]
    pub fn new(pipeline_name: impl AsRef<str>) -> Self {
        Self {
            pipeline_name: make_id(pipeline_name),
            vertex_buffer_name: None,
            index_buffer_name: None,
            index_format: None,
            vertex_count: None,
            index_count: None,
            instance_count: None,
            stencil_reference: None,
        }
    }

    #[inline]
    pub fn mesh(mut self, vertex_buffer_name: impl AsRef<str>, vertex_count: u32) -> Self {
        self.vertex_buffer_name = Some(make_id(vertex_buffer_name));
        self.vertex_count = Some(vertex_count);
        self
    }

    #[inline]
    pub fn indices(mut self, index_buffer_name: impl AsRef<str>, format: IndexFormat, index_count: u32) -> Self {
        self.index_buffer_name = Some(make_id(index_buffer_name));
        self.index_format = Some(format);
        self.index_count = Some(index_count);
        self
    }

    #[inline]
    pub fn instances(mut self, count: u32) -> Self {
        self.instance_count = Some(count);
        self
    }

    #[inline]
    pub fn vertices(mut self, count: u32) -> Self {
        self.vertex_count = Some(count);
        self
    }

    #[inline]
    pub fn stencil_reference(mut self, reference: u32) -> Self {
        self.stencil_reference = Some(reference);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeDispatchSpec {
    pub pipeline_name: HandleId,
    pub workgroups: [u32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassSpec {
    pub name: HandleId,
    pub clear_color: Option<Color>,
    pub depth_attachment: Option<DepthAttachmentSpec>,
    #[serde(default = "default_sample_count")]
    pub sample_count: u32,
    pub draw_calls: Vec<DrawCallSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputePassSpec {
    pub name: HandleId,
    pub dispatches: Vec<ComputeDispatchSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SceneSpec {
    pub name: HandleId,
    pub resources: Vec<ResourceSpec>,
    pub pipelines: Vec<PipelineSpec>,
    pub compute_pipelines: Vec<ComputePipelineSpec>,
    pub passes: Vec<PassSpec>,
    pub compute_passes: Vec<ComputePassSpec>,
}

impl SceneSpec {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: make_id(name.into()),
            resources: Vec::new(),
            pipelines: Vec::new(),
            compute_pipelines: Vec::new(),
            passes: Vec::new(),
            compute_passes: Vec::new(),
        }
    }

    pub fn add_resource(&mut self, res: ResourceSpec) {
        self.resources.push(res);
    }

    pub fn add_pipeline(&mut self, pipe: PipelineSpec) {
        if let Some(existing) = self.pipelines.iter_mut().find(|p| p.name == pipe.name) {
            *existing = pipe;
        } else {
            self.pipelines.push(pipe);
        }
    }

    pub fn add_compute_pipeline(&mut self, pipe: ComputePipelineSpec) {
        self.compute_pipelines.push(pipe);
    }

    pub fn add_pass(&mut self, pass: PassSpec) {
        if let Some(existing) = self.passes.iter_mut().find(|p| p.name == pass.name) {
            *existing = pass;
        } else {
            self.passes.push(pass);
        }
    }

    pub fn add_compute_pass(&mut self, pass: ComputePassSpec) {
        self.compute_passes.push(pass);
    }
}
