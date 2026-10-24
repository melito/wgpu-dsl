use crate::spec::HandleId;
use crate::synthesizer::binding::SynthesizedBinding;
use crate::synthesizer::vertex::SynthesizedBufferLayout;

/// Complete synthesized WGSL source code and WebGPU layout bindings.
#[derive(Debug, Clone)]
pub struct SynthesizedPipeline {
    pub name: HandleId,
    pub wgsl_source: String,
    pub bindings: Vec<SynthesizedBinding>,
    pub vertex_layouts: Vec<SynthesizedBufferLayout>,
}
