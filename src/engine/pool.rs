use std::collections::HashMap;
use crate::engine::pipeline::{CompiledComputePipeline, CompiledPipeline};
use crate::spec::{HandleId, IndexFormat};
use crate::synthesizer::{BindingKind, SynthesizedBinding};

/// Zero-lock unified GPU resource cache and allocation pool.
#[derive(Default)]
pub struct GpuResourcePool {
    pub pipelines: HashMap<(HandleId, wgpu::TextureFormat, u32), CompiledPipeline>,
    pub compute_pipelines: HashMap<HandleId, CompiledComputePipeline>,
    pub bind_groups: HashMap<HandleId, wgpu::BindGroup>,
    pub uniform_buffers: HashMap<HandleId, wgpu::Buffer>,
    pub vertex_buffers: HashMap<HandleId, (wgpu::Buffer, usize)>,
    pub index_buffers: HashMap<HandleId, (wgpu::Buffer, usize, IndexFormat)>,
    pub textures: HashMap<HandleId, (wgpu::Texture, wgpu::TextureView, u32, u32)>,
    pub texture_arrays: HashMap<HandleId, (wgpu::Texture, wgpu::TextureView, u32, u32, u32, u32)>,
    pub samplers: HashMap<HandleId, wgpu::Sampler>,
    pub storage_buffers: HashMap<HandleId, (wgpu::Buffer, usize)>,
    pub uploaded_revs: HashMap<HandleId, u64>,
}

impl GpuResourcePool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops cached bind groups so pipelines rebind any recreated textures or resized buffers.
    pub fn invalidate_bind_groups(&mut self) {
        self.bind_groups.clear();
    }

    /// Clears all cached GPU pipelines, buffers, and descriptor sets.
    pub fn clear(&mut self) {
        self.pipelines.clear();
        self.compute_pipelines.clear();
        self.bind_groups.clear();
        self.uniform_buffers.clear();
        self.vertex_buffers.clear();
        self.index_buffers.clear();
        self.textures.clear();
        self.texture_arrays.clear();
        self.samplers.clear();
        self.storage_buffers.clear();
        self.uploaded_revs.clear();
    }

    /// Creates a `wgpu::BindGroupEntry` directly from a synthesized binding descriptor.
    pub fn bind_group_entry<'a>(&'a self, binding: &SynthesizedBinding) -> Option<wgpu::BindGroupEntry<'a>> {
        match binding.kind {
            BindingKind::Uniform => self.uniform_buffers.get(&binding.name).map(|buf| {
                wgpu::BindGroupEntry {
                    binding: binding.binding,
                    resource: buf.as_entire_binding(),
                }
            }),
            BindingKind::Texture2D => self.textures.get(&binding.name).map(|(_, view, _, _)| {
                wgpu::BindGroupEntry {
                    binding: binding.binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }
            }),
            BindingKind::Texture2DArray => self.texture_arrays.get(&binding.name).map(|(_, view, _, _, _, _)| {
                wgpu::BindGroupEntry {
                    binding: binding.binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }
            }),
            BindingKind::Sampler => self.samplers.get(&binding.name).map(|sampler| {
                wgpu::BindGroupEntry {
                    binding: binding.binding,
                    resource: wgpu::BindingResource::Sampler(sampler),
                }
            }),
            BindingKind::Storage { .. } => self.storage_buffers.get(&binding.name).map(|(buf, _)| {
                wgpu::BindGroupEntry {
                    binding: binding.binding,
                    resource: buf.as_entire_binding(),
                }
            }),
        }
    }
}
