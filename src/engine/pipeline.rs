use std::sync::Arc;
use crate::synthesizer::SynthesizedPipeline;

/// A pre-compiled GPU graphics pipeline and its layout descriptors.
pub struct CompiledPipeline {
    pub synthesized: SynthesizedPipeline,
    pub bind_group_layout: Option<Arc<wgpu::BindGroupLayout>>,
    pub render_pipeline: wgpu::RenderPipeline,
}

/// A pre-compiled GPU compute pipeline and its layout descriptors.
pub struct CompiledComputePipeline {
    pub synthesized: SynthesizedPipeline,
    pub bind_group_layout: Option<Arc<wgpu::BindGroupLayout>>,
    pub compute_pipeline: wgpu::ComputePipeline,
}
