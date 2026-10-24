use crate::spec::{HandleId, StepMode};
use crate::types::GpuType;

/// Generated vertex layout metadata for a bound vertex buffer.
#[derive(Debug, Clone)]
pub struct SynthesizedBufferLayout {
    pub name: HandleId,
    pub stride: u64,
    pub step_mode: StepMode,
    pub attributes: Vec<SynthesizedAttribute>,
}

impl SynthesizedBufferLayout {
    pub fn to_wgpu_attributes(&self) -> Vec<wgpu::VertexAttribute> {
        self.attributes.iter().map(|a| a.to_wgpu()).collect()
    }
}

/// Generated vertex attribute metadata for a single field inside a vertex struct.
#[derive(Debug, Clone)]
pub struct SynthesizedAttribute {
    pub name: String,
    pub location: u32,
    pub offset: u64,
    pub wgsl_type: String,
    pub data_type: GpuType,
}

impl SynthesizedAttribute {
    pub fn to_wgpu(&self) -> wgpu::VertexAttribute {
        wgpu::VertexAttribute {
            format: (&self.data_type).into(),
            offset: self.offset,
            shader_location: self.location,
        }
    }
}
