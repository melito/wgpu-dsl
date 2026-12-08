use crate::spec::HandleId;

/// Binding category for WGSL and WebGPU pipeline layout generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingKind {
    Uniform,
    Storage { read_only: bool },
    Texture2D,
    Texture2DArray,
    Sampler,
}

impl BindingKind {
    /// Maps binding kind to wgpu::BindingType for layout descriptors.
    pub fn to_binding_type(&self, is_graphics: bool) -> wgpu::BindingType {
        match self {
            Self::Uniform => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Self::Storage { read_only } => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: if is_graphics { true } else { *read_only },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Self::Texture2D => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            Self::Texture2DArray => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            Self::Sampler => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        }
    }

    /// Returns the default shader stage visibility for this binding kind.
    pub fn default_visibility(&self, fallback: wgpu::ShaderStages) -> wgpu::ShaderStages {
        match self {
            Self::Texture2D | Self::Texture2DArray | Self::Sampler => wgpu::ShaderStages::FRAGMENT,
            _ => fallback,
        }
    }
}

/// Generated WGSL metadata for a single bound resource (Uniform, StorageBuffer, Texture, or Sampler).
#[derive(Debug, Clone)]
pub struct SynthesizedBinding {
    pub name: HandleId,
    pub group: u32,
    pub binding: u32,
    pub kind: BindingKind,
    pub wgsl_struct_name: Option<String>,
}

impl SynthesizedBinding {
    /// Converts synthesized binding directly into a `wgpu::BindGroupLayoutEntry`.
    pub fn to_layout_entry(&self, fallback_visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
        let is_graphics = fallback_visibility.contains(wgpu::ShaderStages::VERTEX)
            || fallback_visibility.contains(wgpu::ShaderStages::FRAGMENT);

        wgpu::BindGroupLayoutEntry {
            binding: self.binding,
            visibility: self.kind.default_visibility(fallback_visibility),
            ty: self.kind.to_binding_type(is_graphics),
            count: None,
        }
    }
}
