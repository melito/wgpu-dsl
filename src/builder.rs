use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_RESOURCE_REV: AtomicU64 = AtomicU64::new(1);
use bytemuck::Pod;

use crate::color::Color;
use crate::layout::GpuLayout;
use crate::spec::{
    make_id, AddressMode, BlendMode, CompareFunction, ComputeDispatchSpec, ComputePassSpec,
    ComputePipelineSpec, CullMode, DepthAttachmentSpec, DepthFormat, DepthStencilSpec,
    DrawCallSpec, FilterMode, HandleId, IndexFormat, PassSpec, PipelineSpec, ResourceSpec,
    SceneSpec, StencilSpec, StepMode, Topology,
};

/// Typed handle to a bound GPU Uniform resource.
#[derive(Debug, Clone)]
pub struct UniformHandle {
    pub name: HandleId,
    pub byte_size: usize,
}

/// Typed handle to a bound GPU Vertex Buffer resource.
#[derive(Debug, Clone)]
pub struct VertexBufferHandle {
    pub name: HandleId,
    pub vertex_count: u32,
    pub byte_size: usize,
    pub step_mode: StepMode,
}

/// Typed handle to a bound GPU Index Buffer resource.
#[derive(Debug, Clone)]
pub struct IndexBufferHandle {
    pub name: HandleId,
    pub format: IndexFormat,
    pub index_count: u32,
    pub byte_size: usize,
}

/// Typed handle to a bound GPU 2D Texture resource.
#[derive(Debug, Clone)]
pub struct TextureHandle {
    pub name: HandleId,
    pub width: u32,
    pub height: u32,
}

/// Typed handle to a bound GPU 2D Texture Array resource (`texture_2d_array<f32>`).
#[derive(Debug, Clone)]
pub struct TextureArrayHandle {
    pub name: HandleId,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub mip_level_count: u32,
}

/// Typed handle to a bound GPU Sampler resource.
#[derive(Debug, Clone)]
pub struct SamplerHandle {
    pub name: HandleId,
}

/// Typed handle to a GPU Storage Buffer resource (Read/Write or ReadOnly).
#[derive(Debug, Clone)]
pub struct StorageBufferHandle {
    pub name: HandleId,
    pub element_count: usize,
    pub byte_size: usize,
    pub read_only: bool,
    pub initial_data: Vec<u8>,
}

/// Typed handle to a compiled graphics pipeline.
#[derive(Debug, Clone)]
pub struct PipelineHandle {
    pub name: HandleId,
}

/// Typed handle to a compiled compute pipeline.
#[derive(Debug, Clone)]
pub struct ComputePipelineHandle {
    pub name: HandleId,
}

/// Typed handle to a graphics render pass.
#[derive(Debug, Clone)]
pub struct PassHandle {
    pub name: HandleId,
}

/// Typed handle to a compute pass.
#[derive(Debug, Clone)]
pub struct ComputePassHandle {
    pub name: HandleId,
}

// -----------------------------------------------------------------------------
// Conversions from Handle Tuples to DrawCallSpec
// -----------------------------------------------------------------------------

impl From<&PipelineHandle> for DrawCallSpec {
    #[inline]
    fn from(p: &PipelineHandle) -> Self {
        DrawCallSpec::new(&p.name)
    }
}

impl From<(&PipelineHandle, u32)> for DrawCallSpec {
    #[inline]
    fn from((p, count): (&PipelineHandle, u32)) -> Self {
        DrawCallSpec::new(&p.name).vertices(count)
    }
}

impl From<(&PipelineHandle, &VertexBufferHandle)> for DrawCallSpec {
    #[inline]
    fn from((p, v): (&PipelineHandle, &VertexBufferHandle)) -> Self {
        DrawCallSpec::new(&p.name).mesh(&v.name, v.vertex_count)
    }
}

impl From<(&PipelineHandle, &VertexBufferHandle, u32)> for DrawCallSpec {
    #[inline]
    fn from((p, v, instances): (&PipelineHandle, &VertexBufferHandle, u32)) -> Self {
        DrawCallSpec::new(&p.name)
            .mesh(&v.name, v.vertex_count)
            .instances(instances)
    }
}

impl From<(&PipelineHandle, &VertexBufferHandle, &IndexBufferHandle)> for DrawCallSpec {
    #[inline]
    fn from((p, v, i): (&PipelineHandle, &VertexBufferHandle, &IndexBufferHandle)) -> Self {
        DrawCallSpec::new(&p.name)
            .mesh(&v.name, v.vertex_count)
            .indices(&i.name, i.format, i.index_count)
    }
}

impl From<(&PipelineHandle, &VertexBufferHandle, &IndexBufferHandle, u32)> for DrawCallSpec {
    #[inline]
    fn from((p, v, i, instances): (&PipelineHandle, &VertexBufferHandle, &IndexBufferHandle, u32)) -> Self {
        DrawCallSpec::new(&p.name)
            .mesh(&v.name, v.vertex_count)
            .indices(&i.name, i.format, i.index_count)
            .instances(instances)
    }
}

// -----------------------------------------------------------------------------
// SceneBuilder
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct SceneBuilder {
    pub spec: SceneSpec,
    pub raw_vertex_buffers: HashMap<HandleId, (Vec<u8>, u32, StepMode)>,
    pub raw_index_buffers: HashMap<HandleId, (Vec<u8>, u32, IndexFormat)>,
    pub raw_textures: HashMap<HandleId, (Vec<u8>, u32, u32)>,
    pub raw_storage_buffers: HashMap<HandleId, Vec<u8>>,
    resource_revs: HashMap<HandleId, u64>,
}

impl SceneBuilder {
    pub fn new(name: impl AsRef<str>) -> Self {
        Self {
            spec: SceneSpec::new(name.as_ref()),
            raw_vertex_buffers: HashMap::new(),
            raw_index_buffers: HashMap::new(),
            raw_textures: HashMap::new(),
            raw_storage_buffers: HashMap::new(),
            resource_revs: HashMap::new(),
        }
    }

    fn bump_rev(&mut self, id: &HandleId) -> u64 {
        let rev = NEXT_RESOURCE_REV.fetch_add(1, Ordering::Relaxed);
        self.resource_revs.insert(Arc::clone(id), rev);
        rev
    }

    /// Monotonic revision counter for a named resource (0 if never registered via builder methods).
    pub fn resource_rev(&self, name: &HandleId) -> u64 {
        self.resource_revs.get(name).copied().unwrap_or(0)
    }

    pub fn uniform<T: Pod + GpuLayout>(&mut self, name: impl AsRef<str>, data: &T) -> UniformHandle {
        let id = make_id(name);
        let bytes = bytemuck::bytes_of(data).to_vec();
        let byte_size = bytes.len();

        self.spec.add_resource(ResourceSpec::Uniform {
            name: Arc::clone(&id),
            fields: T::fields(),
            data: bytes,
        });
        self.bump_rev(&id);

        UniformHandle { name: id, byte_size }
    }

    pub fn update_uniform<T: Pod + GpuLayout>(&mut self, handle: &UniformHandle, data: &T) {
        let bytes = bytemuck::bytes_of(data);
        if let Some(res) = self.spec.resources.iter_mut().find(|r| r.name() == handle.name.as_ref()) {
            if let ResourceSpec::Uniform { data: d, .. } = res {
                if d.len() == bytes.len() {
                    d.copy_from_slice(bytes);
                } else {
                    *d = bytes.to_vec();
                }
            }
        }
        self.bump_rev(&handle.name);
    }

    pub fn vertex_buffer<T: Pod + GpuLayout>(&mut self, name: impl AsRef<str>, data: &[T]) -> VertexBufferHandle {
        let id = make_id(name);
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let vertex_count = data.len() as u32;
        let byte_size = bytes.len();

        self.raw_vertex_buffers.insert(Arc::clone(&id), (bytes.to_vec(), vertex_count, StepMode::Vertex));
        self.bump_rev(&id);

        self.spec.add_resource(ResourceSpec::VertexBuffer {
            name: Arc::clone(&id),
            fields: T::fields(),
            step_mode: StepMode::Vertex,
        });

        VertexBufferHandle {
            name: id,
            vertex_count,
            byte_size,
            step_mode: StepMode::Vertex,
        }
    }

    pub fn instance_buffer<T: Pod + GpuLayout>(&mut self, name: impl AsRef<str>, data: &[T]) -> VertexBufferHandle {
        let id = make_id(name);
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let vertex_count = data.len() as u32;
        let byte_size = bytes.len();

        self.raw_vertex_buffers.insert(Arc::clone(&id), (bytes.to_vec(), vertex_count, StepMode::Instance));
        self.bump_rev(&id);

        self.spec.add_resource(ResourceSpec::VertexBuffer {
            name: Arc::clone(&id),
            fields: T::fields(),
            step_mode: StepMode::Instance,
        });

        VertexBufferHandle {
            name: id,
            vertex_count,
            byte_size,
            step_mode: StepMode::Instance,
        }
    }

    pub fn update_vertex_buffer<T: Pod + GpuLayout>(&mut self, handle: &mut VertexBufferHandle, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let vertex_count = data.len() as u32;
        handle.vertex_count = vertex_count;
        handle.byte_size = bytes.len();

        if let Some((buf, vc, sm)) = self.raw_vertex_buffers.get_mut(&handle.name) {
            if buf.capacity() >= bytes.len() && buf.capacity() <= bytes.len().saturating_mul(2).max(4096) {
                buf.clear();
                buf.extend_from_slice(bytes);
            } else {
                *buf = bytes.to_vec();
            }
            *vc = vertex_count;
            *sm = handle.step_mode;
        } else {
            self.raw_vertex_buffers.insert(Arc::clone(&handle.name), (bytes.to_vec(), vertex_count, handle.step_mode));
        }
        self.bump_rev(&handle.name);
    }

    pub fn index_buffer_u16(&mut self, name: impl AsRef<str>, indices: &[u16]) -> IndexBufferHandle {
        let id = make_id(name);
        let bytes: &[u8] = bytemuck::cast_slice(indices);
        let index_count = indices.len() as u32;
        let byte_size = bytes.len();

        self.raw_index_buffers.insert(Arc::clone(&id), (bytes.to_vec(), index_count, IndexFormat::Uint16));
        self.bump_rev(&id);

        self.spec.add_resource(ResourceSpec::IndexBuffer {
            name: Arc::clone(&id),
            format: IndexFormat::Uint16,
            index_count,
        });

        IndexBufferHandle {
            name: id,
            format: IndexFormat::Uint16,
            index_count,
            byte_size,
        }
    }

    pub fn index_buffer_u32(&mut self, name: impl AsRef<str>, indices: &[u32]) -> IndexBufferHandle {
        let id = make_id(name);
        let bytes: &[u8] = bytemuck::cast_slice(indices);
        let index_count = indices.len() as u32;
        let byte_size = bytes.len();

        self.raw_index_buffers.insert(Arc::clone(&id), (bytes.to_vec(), index_count, IndexFormat::Uint32));
        self.bump_rev(&id);

        self.spec.add_resource(ResourceSpec::IndexBuffer {
            name: Arc::clone(&id),
            format: IndexFormat::Uint32,
            index_count,
        });

        IndexBufferHandle {
            name: id,
            format: IndexFormat::Uint32,
            index_count,
            byte_size,
        }
    }

    pub fn update_index_buffer_u16(&mut self, handle: &mut IndexBufferHandle, indices: &[u16]) {
        let bytes: &[u8] = bytemuck::cast_slice(indices);
        let index_count = indices.len() as u32;
        handle.index_count = index_count;
        handle.byte_size = bytes.len();

        if let Some((buf, ic, fmt)) = self.raw_index_buffers.get_mut(&handle.name) {
            if buf.capacity() >= bytes.len() && buf.capacity() <= bytes.len().saturating_mul(2).max(4096) {
                buf.clear();
                buf.extend_from_slice(bytes);
            } else {
                *buf = bytes.to_vec();
            }
            *ic = index_count;
            *fmt = IndexFormat::Uint16;
        } else {
            self.raw_index_buffers.insert(Arc::clone(&handle.name), (bytes.to_vec(), index_count, IndexFormat::Uint16));
        }

        if let Some(res) = self.spec.resources.iter_mut().find(|r| r.name() == handle.name.as_ref()) {
            if let ResourceSpec::IndexBuffer { index_count: count, .. } = res {
                *count = index_count;
            }
        }
        self.bump_rev(&handle.name);
    }

    pub fn update_index_buffer_u32(&mut self, handle: &mut IndexBufferHandle, indices: &[u32]) {
        let bytes: &[u8] = bytemuck::cast_slice(indices);
        let index_count = indices.len() as u32;
        handle.index_count = index_count;
        handle.byte_size = bytes.len();

        if let Some((buf, ic, fmt)) = self.raw_index_buffers.get_mut(&handle.name) {
            if buf.capacity() >= bytes.len() && buf.capacity() <= bytes.len().saturating_mul(2).max(4096) {
                buf.clear();
                buf.extend_from_slice(bytes);
            } else {
                *buf = bytes.to_vec();
            }
            *ic = index_count;
            *fmt = IndexFormat::Uint32;
        } else {
            self.raw_index_buffers.insert(Arc::clone(&handle.name), (bytes.to_vec(), index_count, IndexFormat::Uint32));
        }

        if let Some(res) = self.spec.resources.iter_mut().find(|r| r.name() == handle.name.as_ref()) {
            if let ResourceSpec::IndexBuffer { index_count: count, .. } = res {
                *count = index_count;
            }
        }
        self.bump_rev(&handle.name);
    }

    pub fn texture_2d(
        &mut self,
        name: impl AsRef<str>,
        width: u32,
        height: u32,
        rgba_data: &[u8],
    ) -> TextureHandle {
        let id = make_id(name);

        self.spec.add_resource(ResourceSpec::Texture2D {
            name: Arc::clone(&id),
            width,
            height,
            data: rgba_data.to_vec(),
        });
        self.bump_rev(&id);

        TextureHandle {
            name: id,
            width,
            height,
        }
    }

    pub fn texture_2d_array(
        &mut self,
        name: impl AsRef<str>,
        width: u32,
        height: u32,
        layers: u32,
        mip_level_count: u32,
    ) -> TextureArrayHandle {
        assert!(width > 0 && height > 0, "texture_2d_array width and height must be > 0");
        assert!(layers > 0, "texture_2d_array layers must be > 0");
        assert!(mip_level_count > 0, "texture_2d_array mip_level_count must be > 0");
        let id = make_id(name);
        self.spec.add_resource(ResourceSpec::Texture2DArray {
            name: Arc::clone(&id),
            width,
            height,
            layers,
            mip_level_count,
        });

        TextureArrayHandle {
            name: id,
            width,
            height,
            layers,
            mip_level_count,
        }
    }

    pub fn update_texture_2d(&mut self, handle: &TextureHandle, rgba_data: &[u8]) {
        if let Some(res) = self.spec.resources.iter_mut().find(|r| r.name() == handle.name.as_ref()) {
            if let ResourceSpec::Texture2D { data, .. } = res {
                if data.len() == rgba_data.len() {
                    data.copy_from_slice(rgba_data);
                } else {
                    *data = rgba_data.to_vec();
                }
            }
        }
        self.bump_rev(&handle.name);
    }

    /// Replace a 2D texture's dimensions and pixel contents in place.
    pub fn replace_texture_2d(
        &mut self,
        handle: &mut TextureHandle,
        width: u32,
        height: u32,
        rgba_data: &[u8],
    ) {
        handle.width = width;
        handle.height = height;

        if let Some(res) = self.spec.resources.iter_mut().find(|r| r.name() == handle.name.as_ref()) {
            if let ResourceSpec::Texture2D { width: w, height: h, data, .. } = res {
                *w = width;
                *h = height;
                if data.len() == rgba_data.len() {
                    data.copy_from_slice(rgba_data);
                } else {
                    *data = rgba_data.to_vec();
                }
            }
        }
        self.bump_rev(&handle.name);
    }

    pub fn sampler_linear(&mut self, name: impl AsRef<str>) -> SamplerHandle {
        let id = make_id(name);
        self.spec.add_resource(ResourceSpec::Sampler {
            name: Arc::clone(&id),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
        });

        SamplerHandle { name: id }
    }

    pub fn sampler_nearest(&mut self, name: impl AsRef<str>) -> SamplerHandle {
        let id = make_id(name);
        self.spec.add_resource(ResourceSpec::Sampler {
            name: Arc::clone(&id),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
        });

        SamplerHandle { name: id }
    }

    pub fn sampler(
        &mut self,
        name: impl AsRef<str>,
        address_mode: AddressMode,
        filter_mode: FilterMode,
    ) -> SamplerHandle {
        let id = make_id(name);
        self.spec.add_resource(ResourceSpec::Sampler {
            name: Arc::clone(&id),
            address_mode_u: address_mode,
            address_mode_v: address_mode,
            mag_filter: filter_mode,
            min_filter: filter_mode,
            mipmap_filter: filter_mode,
        });

        SamplerHandle { name: id }
    }

    pub fn storage_buffer<T: Pod + GpuLayout>(
        &mut self,
        name: impl AsRef<str>,
        elements: &[T],
    ) -> StorageBufferHandle {
        let id = make_id(name);
        let bytes = bytemuck::cast_slice(elements).to_vec();
        let element_count = elements.len();
        let byte_size = bytes.len();

        self.spec.add_resource(ResourceSpec::StorageBuffer {
            name: Arc::clone(&id),
            element_fields: T::fields(),
            element_size: std::mem::size_of::<T>(),
            count: element_count,
            read_only: false,
            data: bytes.clone(),
        });

        self.raw_storage_buffers.insert(Arc::clone(&id), bytes.clone());
        self.bump_rev(&id);

        StorageBufferHandle {
            name: id,
            element_count,
            byte_size,
            read_only: false,
            initial_data: bytes,
        }
    }

    pub fn update_storage_buffer<T: Pod + GpuLayout>(
        &mut self,
        handle: &mut StorageBufferHandle,
        elements: &[T],
    ) {
        let bytes = bytemuck::cast_slice(elements).to_vec();
        let element_count = elements.len();
        handle.element_count = element_count;
        handle.byte_size = bytes.len();
        handle.initial_data = bytes.clone();

        self.raw_storage_buffers.insert(Arc::clone(&handle.name), bytes.clone());

        if let Some(res) = self.spec.resources.iter_mut().find(|r| r.name() == handle.name.as_ref()) {
            if let ResourceSpec::StorageBuffer { count, data, .. } = res {
                *count = element_count;
                *data = bytes;
            }
        }
        self.bump_rev(&handle.name);
    }

    pub fn empty_storage_buffer<T: Pod + GpuLayout>(
        &mut self,
        name: impl AsRef<str>,
        count: usize,
    ) -> StorageBufferHandle {
        let id = make_id(name);
        let byte_size = count * std::mem::size_of::<T>();
        let bytes = vec![0u8; byte_size];

        self.spec.add_resource(ResourceSpec::StorageBuffer {
            name: Arc::clone(&id),
            element_fields: T::fields(),
            element_size: std::mem::size_of::<T>(),
            count,
            read_only: false,
            data: bytes.clone(),
        });

        self.raw_storage_buffers.insert(Arc::clone(&id), bytes.clone());
        self.bump_rev(&id);

        StorageBufferHandle {
            name: id,
            element_count: count,
            byte_size,
            read_only: false,
            initial_data: bytes,
        }
    }

    pub fn pipeline(&mut self, name: impl AsRef<str>) -> PipelineBuilder<'_> {
        PipelineBuilder {
            scene: self,
            name: make_id(name),
            topology: Topology::TriangleList,
            blend_mode: BlendMode::Replace,
            color_writes: true,
            cull_mode: None,
            depth_stencil: None,
            sample_count: 1,
            varyings: Vec::new(),
            wgsl_helpers: String::new(),
            fragment_front_facing: false,
            vertex_code: String::new(),
            fragment_code: String::new(),
            bound_resources: Vec::new(),
        }
    }

    pub fn compute(&mut self, name: impl AsRef<str>) -> ComputePipelineBuilder<'_> {
        ComputePipelineBuilder {
            scene: self,
            name: make_id(name),
            workgroup_size: [64, 1, 1],
            compute_code: String::new(),
            bound_resources: Vec::new(),
        }
    }

    pub fn pass(&mut self, name: impl AsRef<str>) -> PassBuilder<'_> {
        PassBuilder {
            scene: self,
            name: make_id(name),
            clear_color: None,
            depth_attachment: None,
            sample_count: 1,
            draw_calls: Vec::new(),
        }
    }

    pub fn compute_pass(&mut self, name: impl AsRef<str>) -> ComputePassBuilder<'_> {
        ComputePassBuilder {
            scene: self,
            name: make_id(name),
            dispatches: Vec::new(),
        }
    }
}

pub struct PipelineBuilder<'a> {
    scene: &'a mut SceneBuilder,
    name: HandleId,
    topology: Topology,
    blend_mode: BlendMode,
    color_writes: bool,
    cull_mode: Option<CullMode>,
    depth_stencil: Option<DepthStencilSpec>,
    sample_count: u32,
    varyings: Vec<crate::spec::FieldSpec>,
    wgsl_helpers: String,
    fragment_front_facing: bool,
    vertex_code: String,
    fragment_code: String,
    bound_resources: Vec<HandleId>,
}

impl<'a> PipelineBuilder<'a> {
    pub fn topology(mut self, topology: Topology) -> Self {
        self.topology = topology;
        self
    }

    pub fn blend(mut self, blend: BlendMode) -> Self {
        self.blend_mode = blend;
        self
    }

    /// Enable or disable color target writes (`false` maps to `wgpu::ColorWrites::EMPTY`,
    /// useful for stencil-only or depth-only passes).
    pub fn color_writes(mut self, enabled: bool) -> Self {
        self.color_writes = enabled;
        self
    }

    pub fn cull(mut self, cull: CullMode) -> Self {
        self.cull_mode = Some(cull);
        self
    }

    pub fn sample_count(mut self, sample_count: u32) -> Self {
        assert!(sample_count >= 1, "sample_count must be >= 1");
        self.sample_count = sample_count;
        self
    }

    pub fn depth_test(mut self, enabled: bool) -> Self {
        if enabled {
            self.depth_stencil = Some(DepthStencilSpec::new(
                DepthFormat::Depth32Float,
                CompareFunction::Less,
                true,
            ));
        } else {
            self.depth_stencil = None;
        }
        self
    }

    pub fn depth_stencil(
        mut self,
        format: DepthFormat,
        compare: CompareFunction,
        write_enabled: bool,
    ) -> Self {
        let prev_stencil = self.depth_stencil.as_ref().map(|ds| ds.stencil).unwrap_or_default();
        let prev_bias = self.depth_stencil.as_ref().map(|ds| (ds.bias_constant, ds.bias_slope_scale));
        let mut spec = DepthStencilSpec::new(format, compare, write_enabled);
        spec.stencil = prev_stencil;
        if let Some((c, s)) = prev_bias {
            spec.bias_constant = c;
            spec.bias_slope_scale = s;
        }
        self.depth_stencil = Some(spec);
        self
    }

    /// Configure front/back stencil test & operations on this pipeline's depth-stencil state.
    /// If `depth_stencil` was not yet configured, initializes it with `Depth24PlusStencil8`.
    pub fn stencil(mut self, stencil: StencilSpec) -> Self {
        if let Some(ref mut ds) = self.depth_stencil {
            ds.stencil = stencil;
        } else {
            let mut spec = DepthStencilSpec::new(
                DepthFormat::Depth24PlusStencil8,
                CompareFunction::Always,
                false,
            );
            spec.stencil = stencil;
            self.depth_stencil = Some(spec);
        }
        self
    }

    pub fn depth_bias(mut self, constant: i32, slope_scale: f32) -> Self {
        if let Some(ref mut ds) = self.depth_stencil {
            ds.bias_constant = constant;
            ds.bias_slope_scale = slope_scale;
        } else {
            self.depth_stencil = Some(DepthStencilSpec {
                format: DepthFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::LessEqual,
                stencil: StencilSpec::default(),
                bias_constant: constant,
                bias_slope_scale: slope_scale,
            });
        }
        self
    }

    /// Declare an explicit `VertexOutput` varying field (disabling automatic 1:1 `VertexInput` passthrough).
    pub fn varying(mut self, name: impl Into<String>, data_type: crate::types::GpuType) -> Self {
        self.varyings.push(crate::spec::FieldSpec::new(name, data_type));
        self
    }

    /// Attach WGSL helper functions/constants emitted before `vs_main` and `fs_main`.
    pub fn wgsl_helpers(mut self, helpers: impl Into<String>) -> Self {
        self.wgsl_helpers = helpers.into();
        self
    }

    /// Expose `@builtin(front_facing) front_facing: bool` in the fragment shader.
    pub fn front_facing(mut self, enabled: bool) -> Self {
        self.fragment_front_facing = enabled;
        self
    }

    pub fn bind(mut self, handle: &UniformHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn bind_buffer(mut self, handle: &VertexBufferHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn bind_texture(mut self, handle: &TextureHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn bind_texture_array(mut self, handle: &TextureArrayHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn bind_sampler(mut self, handle: &SamplerHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn bind_storage(mut self, handle: &StorageBufferHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn vertex(mut self, code: impl Into<String>) -> Self {
        self.vertex_code = code.into();
        self
    }

    pub fn fragment(mut self, code: impl Into<String>) -> Self {
        self.fragment_code = code.into();
        self
    }

    pub fn finish(self) -> PipelineHandle {
        let handle = PipelineHandle { name: Arc::clone(&self.name) };
        self.scene.spec.add_pipeline(PipelineSpec {
            name: self.name,
            topology: self.topology,
            blend_mode: self.blend_mode,
            color_writes: self.color_writes,
            cull_mode: self.cull_mode,
            depth_stencil: self.depth_stencil,
            sample_count: self.sample_count,
            varyings: self.varyings,
            wgsl_helpers: self.wgsl_helpers,
            fragment_front_facing: self.fragment_front_facing,
            vertex_code: self.vertex_code,
            fragment_code: self.fragment_code,
            bound_resources: self.bound_resources,
        });
        handle
    }
}

pub struct ComputePipelineBuilder<'a> {
    scene: &'a mut SceneBuilder,
    name: HandleId,
    workgroup_size: [u32; 3],
    compute_code: String,
    bound_resources: Vec<HandleId>,
}

impl<'a> ComputePipelineBuilder<'a> {
    pub fn workgroup_size(mut self, x: u32, y: u32, z: u32) -> Self {
        self.workgroup_size = [x, y, z];
        self
    }

    pub fn bind(mut self, handle: &UniformHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn bind_storage(mut self, handle: &StorageBufferHandle) -> Self {
        self.bound_resources.push(Arc::clone(&handle.name));
        self
    }

    pub fn compute(mut self, code: impl Into<String>) -> Self {
        self.compute_code = code.into();
        self
    }

    pub fn finish(self) -> ComputePipelineHandle {
        let handle = ComputePipelineHandle { name: Arc::clone(&self.name) };
        self.scene.spec.add_compute_pipeline(ComputePipelineSpec {
            name: self.name,
            workgroup_size: self.workgroup_size,
            compute_code: self.compute_code,
            bound_resources: self.bound_resources,
        });
        handle
    }
}

pub struct PassBuilder<'a> {
    scene: &'a mut SceneBuilder,
    name: HandleId,
    clear_color: Option<Color>,
    depth_attachment: Option<DepthAttachmentSpec>,
    sample_count: u32,
    draw_calls: Vec<DrawCallSpec>,
}

impl<'a> PassBuilder<'a> {
    pub fn clear(mut self, color: impl Into<Color>) -> Self {
        self.clear_color = Some(color.into());
        self
    }

    pub fn depth_attachment(mut self, format: DepthFormat, clear_depth: f32) -> Self {
        self.depth_attachment = Some(DepthAttachmentSpec {
            format,
            clear_depth: Some(clear_depth),
            clear_stencil: if format.has_stencil() { Some(0) } else { None },
        });
        self
    }

    pub fn depth_stencil_attachment(
        mut self,
        format: DepthFormat,
        clear_depth: f32,
        clear_stencil: u32,
    ) -> Self {
        self.depth_attachment = Some(DepthAttachmentSpec {
            format,
            clear_depth: Some(clear_depth),
            clear_stencil: if format.has_stencil() {
                Some(clear_stencil)
            } else {
                None
            },
        });
        self
    }

    pub fn sample_count(mut self, sample_count: u32) -> Self {
        assert!(sample_count >= 1, "sample_count must be >= 1");
        self.sample_count = sample_count;
        self
    }

    /// Generic draw call accepting any type or tuple convertible into `DrawCallSpec`.
    #[inline]
    pub fn draw(mut self, call: impl Into<DrawCallSpec>) -> Self {
        self.draw_calls.push(call.into());
        self
    }

    /// Adds a procedural (bufferless) draw call with explicit vertex count.
    #[inline]
    pub fn draw_procedural(self, pipeline: &PipelineHandle, vertex_count: u32) -> Self {
        self.draw((pipeline, vertex_count))
    }

    /// Adds a draw call explicitly binding a named vertex buffer.
    #[inline]
    pub fn draw_buffer(self, pipeline: &PipelineHandle, buffer: &VertexBufferHandle) -> Self {
        self.draw((pipeline, buffer))
    }

    /// Adds an instanced draw call (draws `instance_count` instances).
    #[inline]
    pub fn draw_instanced(
        self,
        pipeline: &PipelineHandle,
        mesh: &VertexBufferHandle,
        instance_count: u32,
    ) -> Self {
        self.draw((pipeline, mesh, instance_count))
    }

    /// Adds an indexed draw call binding vertex and index buffers.
    #[inline]
    pub fn draw_indexed(
        self,
        pipeline: &PipelineHandle,
        vertex_buffer: &VertexBufferHandle,
        index_buffer: &IndexBufferHandle,
    ) -> Self {
        self.draw((pipeline, vertex_buffer, index_buffer))
    }

    /// Adds an indexed instanced draw call.
    #[inline]
    pub fn draw_indexed_instanced(
        self,
        pipeline: &PipelineHandle,
        vertex_buffer: &VertexBufferHandle,
        index_buffer: &IndexBufferHandle,
        instance_count: u32,
    ) -> Self {
        self.draw((pipeline, vertex_buffer, index_buffer, instance_count))
    }

    /// Adds an indexed draw call with explicit index range count.
    #[inline]
    pub fn draw_indexed_range(
        self,
        pipeline: &PipelineHandle,
        vertex_buffer: &VertexBufferHandle,
        index_buffer: &IndexBufferHandle,
        index_count: u32,
    ) -> Self {
        self.draw(
            DrawCallSpec::new(&pipeline.name)
                .mesh(&vertex_buffer.name, vertex_buffer.vertex_count)
                .indices(&index_buffer.name, index_buffer.format, index_count),
        )
    }

    pub fn finish(self) -> PassHandle {
        let handle = PassHandle { name: Arc::clone(&self.name) };
        self.scene.spec.add_pass(PassSpec {
            name: self.name,
            clear_color: self.clear_color,
            depth_attachment: self.depth_attachment,
            sample_count: self.sample_count,
            draw_calls: self.draw_calls,
        });
        handle
    }
}

pub struct ComputePassBuilder<'a> {
    scene: &'a mut SceneBuilder,
    name: HandleId,
    dispatches: Vec<ComputeDispatchSpec>,
}

impl<'a> ComputePassBuilder<'a> {
    pub fn dispatch(mut self, pipeline: &ComputePipelineHandle, x: u32, y: u32, z: u32) -> Self {
        self.dispatches.push(ComputeDispatchSpec {
            pipeline_name: Arc::clone(&pipeline.name),
            workgroups: [x, y, z],
        });
        self
    }

    pub fn finish(self) -> ComputePassHandle {
        let handle = ComputePassHandle { name: Arc::clone(&self.name) };
        self.scene.spec.add_compute_pass(ComputePassSpec {
            name: self.name,
            dispatches: self.dispatches,
        });
        handle
    }
}

impl SceneBuilder {
    /// Declares a Vertex/Instance Buffer with dynamic schema `FieldSpec` metadata and raw interleaved bytes.
    pub fn raw_buffer_with_fields(
        &mut self,
        name: impl AsRef<str>,
        fields: Vec<crate::spec::FieldSpec>,
        bytes: &[u8],
        vertex_count: u32,
        step_mode: StepMode,
    ) -> VertexBufferHandle {
        let id = make_id(name);
        self.spec.resources.push(ResourceSpec::VertexBuffer {
            name: Arc::clone(&id),
            fields,
            step_mode,
        });
        self.raw_vertex_buffers.insert(Arc::clone(&id), (bytes.to_vec(), vertex_count, step_mode));
        self.bump_rev(&id);
        VertexBufferHandle {
            name: id,
            vertex_count,
            byte_size: bytes.len(),
            step_mode,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_2d_does_not_duplicate_pixels_and_tracks_revisions() {
        let mut scene = SceneBuilder::new("rev_test");
        let mut tex = scene.texture_2d("albedo", 2, 2, &[255u8; 16]);
        assert!(scene.raw_textures.is_empty(), "raw_textures must not hold a duplicate copy");
        let r1 = scene.resource_rev(&tex.name);
        assert!(r1 > 0);

        scene.update_texture_2d(&tex, &[128u8; 16]);
        assert!(scene.raw_textures.is_empty());
        let r2 = scene.resource_rev(&tex.name);
        assert!(r2 > r1);

        scene.replace_texture_2d(&mut tex, 4, 4, &[64u8; 64]);
        assert!(scene.raw_textures.is_empty());
        assert_eq!((tex.width, tex.height), (4, 4));
        let r3 = scene.resource_rev(&tex.name);
        assert!(r3 > r2);

        let mut ib = scene.index_buffer_u32("ib", &[0, 1, 2]);
        let ir1 = scene.resource_rev(&ib.name);
        scene.update_index_buffer_u32(&mut ib, &[0, 1, 2, 2, 3, 0]);
        let ir2 = scene.resource_rev(&ib.name);
        assert!(ir2 > ir1);
    }
}
