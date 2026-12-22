pub mod builder;
pub mod color;
pub mod engine;
pub mod layout;
pub mod profile;
pub mod spec;
pub mod surface;
pub mod synthesizer;
pub mod types;

pub use builder::{
    ComputePassBuilder, ComputePassHandle, ComputePipelineBuilder, ComputePipelineHandle,
    IndexBufferHandle, PassBuilder, PassHandle, PipelineBuilder, PipelineHandle, SamplerHandle,
    SceneBuilder, StorageBufferHandle, TextureArrayHandle, TextureHandle, UniformHandle,
    VertexBufferHandle,
};
pub use color::{Color, Extent2D};
pub use engine::{
    AdapterInfo, CompiledComputePipeline, CompiledPipeline, GpuEngine, GpuResourcePool,
};
pub use layout::{GpuLayout, Std140Error, Std140FieldLayout, Std140Layout};
pub use profile::{FrameStats, ProfileReport};
pub use spec::{
    AddressMode, BlendMode, CompareFunction, ComputeDispatchSpec, ComputePassSpec,
    ComputePipelineSpec, CullMode, DepthAttachmentSpec, DepthFormat, DepthStencilSpec,
    DrawCallSpec, FieldSpec, FilterMode, HandleId, IndexFormat, PassSpec, PipelineSpec, ResourceSpec,
    SceneSpec, StencilFaceSpec, StencilOperation, StencilSpec, StepMode, Topology,
};
pub use surface::SurfaceTarget;
pub use synthesizer::{
    BindingKind, PipelineSynthesizer, SynthesizedAttribute, SynthesizedBinding,
    SynthesizedBufferLayout, SynthesizedPipeline,
};
pub use types::{GpuScalarType, GpuType};

// Re-export bytemuck, wgpu, and derive macros so users do not need separate direct dependencies
pub use bytemuck::{self, Pod, Zeroable};
pub use wgpu;
pub use wgpu_dsl_macros::{GpuData, GpuLayout};

/// Common prelude module for single-line importing
pub mod prelude {
    pub use crate::builder::*;
    pub use crate::color::{Color, Extent2D};
    pub use crate::engine::GpuEngine;
    pub use crate::layout::GpuLayout;
    pub use crate::profile::ProfileReport;
    pub use crate::spec::{
        AddressMode, BlendMode, CompareFunction, CullMode, DepthFormat, FilterMode, IndexFormat,
        StencilFaceSpec, StencilOperation, StencilSpec, StepMode, Topology,
    };
    pub use crate::surface::SurfaceTarget;
    pub use crate::types::{GpuScalarType, GpuType};
    pub use bytemuck::{Pod, Zeroable};
    pub use wgpu_dsl_macros::{GpuData, GpuLayout};
}
