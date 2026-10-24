pub mod binding;
pub mod compute;
pub mod emitter;
pub mod error;
pub mod graphics;
pub mod pipeline;
pub mod resource;
pub mod vertex;

pub use binding::{BindingKind, SynthesizedBinding};
pub use compute::ComputeSynthesizer;
pub use emitter::WgslEmitter;
pub use error::SynthesizerError;
pub use graphics::GraphicsSynthesizer;
pub use pipeline::SynthesizedPipeline;
pub use resource::ResourceSynthesizer;
pub use vertex::{SynthesizedAttribute, SynthesizedBufferLayout};

use crate::spec::{ComputePipelineSpec, PipelineSpec, ResourceSpec};

/// Declarative WGSL synthesizer orchestrating graphics and compute pipeline code generation.
pub struct PipelineSynthesizer;

impl PipelineSynthesizer {
    /// Synthesizes a graphics pipeline into full WGSL with vertex and fragment entry points.
    pub fn synthesize(
        pipeline: &PipelineSpec,
        resources: &[ResourceSpec],
    ) -> Result<SynthesizedPipeline, SynthesizerError> {
        GraphicsSynthesizer::synthesize(pipeline, resources)
    }

    /// Synthesizes a general-purpose compute pipeline.
    pub fn synthesize_compute(
        pipeline: &ComputePipelineSpec,
        resources: &[ResourceSpec],
    ) -> Result<SynthesizedPipeline, SynthesizerError> {
        ComputeSynthesizer::synthesize(pipeline, resources)
    }
}
