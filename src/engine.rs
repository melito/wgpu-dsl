pub mod adapter;
pub mod pipeline;
pub mod pool;

pub use adapter::AdapterInfo;
pub use pipeline::{CompiledComputePipeline, CompiledPipeline};
pub use pool::GpuResourcePool;

use std::sync::Arc;
#[cfg(feature = "wasm")]
use web_time::Instant;
#[cfg(not(feature = "wasm"))]
use std::time::Instant;
use bytemuck::Pod;
use wgpu::util::DeviceExt;

use crate::builder::{
    ComputePassHandle, PassHandle, SceneBuilder, StorageBufferHandle, TextureArrayHandle,
};
use crate::profile::ProfileReport;
use crate::spec::{ComputePipelineSpec, HandleId, IndexFormat, PipelineSpec, ResourceSpec};
use crate::synthesizer::PipelineSynthesizer;

/// GPU Engine managing hardware context, adapter selection, and cached pipeline/resource execution.
pub struct GpuEngine {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub pool: GpuResourcePool,
}

impl GpuEngine {
    /// Lists all physical GPUs / graphics adapters detected on the system.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn list_adapters() -> Vec<AdapterInfo> {
        AdapterInfo::list_adapters()
    }

    /// Initializes with default high-performance adapter.
    pub async fn new() -> Result<Self, Box<dyn std::error::Error>> {
        Self::with_options(wgpu::PowerPreference::HighPerformance, false).await
    }

    /// Helper to find a specific device type or fallback to power preference.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn request_by_type(
        device_type: wgpu::DeviceType,
        fallback_preference: wgpu::PowerPreference,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let matched = instance
            .enumerate_adapters(wgpu::Backends::all())
            .into_iter()
            .find(|a| a.get_info().device_type == device_type);

        if let Some(adapter) = matched {
            Self::from_adapter(instance, adapter).await
        } else {
            Self::with_options(fallback_preference, false).await
        }
    }

    /// Initializes by explicitly searching for a dedicated Discrete GPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn request_discrete() -> Result<Self, Box<dyn std::error::Error>> {
        Self::request_by_type(wgpu::DeviceType::DiscreteGpu, wgpu::PowerPreference::HighPerformance).await
    }

    /// Initializes requesting a low-power (integrated) GPU or software fallback.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn request_low_power() -> Result<Self, Box<dyn std::error::Error>> {
        Self::request_by_type(wgpu::DeviceType::IntegratedGpu, wgpu::PowerPreference::LowPower).await
    }

    /// Initializes requesting a software / CPU adapter.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn request_cpu() -> Result<Self, Box<dyn std::error::Error>> {
        Self::request_by_type(wgpu::DeviceType::Cpu, wgpu::PowerPreference::LowPower).await
    }

    /// Initializes a local hardware GPU, falling back to a software / CPU adapter
    /// (e.g. Mesa Lavapipe / llvmpipe via `force_fallback_adapter: true`) when no hardware GPU is available.
    pub async fn new_with_fallback() -> Result<Self, Box<dyn std::error::Error>> {
        if let Ok(engine) = Self::with_options(wgpu::PowerPreference::HighPerformance, false).await {
            return Ok(engine);
        }
        Self::with_options(wgpu::PowerPreference::LowPower, true).await
    }

    /// Initializes with specific power preference and fallback options.
    pub async fn with_options(
        power_preference: wgpu::PowerPreference,
        force_fallback: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference,
                compatible_surface: None,
                force_fallback_adapter: force_fallback,
            })
            .await
            ?;

        Self::from_adapter(instance, adapter).await
    }

    /// Initializes from a specific pre-selected `wgpu::Adapter`.
    pub async fn from_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("GpuEngine Device"),
                ..Default::default()
            })
            .await?;

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            pool: GpuResourcePool::new(),
        })
    }

    /// Initializes from pre-existing handles (e.g. from `wgpu-remote` over QUIC/iroh, custom instances, or external devices).
    pub fn from_parts(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
    ) -> Self {
        Self {
            instance,
            adapter,
            device,
            queue,
            pool: GpuResourcePool::new(),
        }
    }

    /// Returns metadata about the currently selected GPU adapter.
    pub fn adapter_info(&self) -> AdapterInfo {
        let info = self.adapter.get_info();
        AdapterInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor_id: info.vendor,
            device_id: info.device,
            driver_info: info.driver_info,
        }
    }

    /// Gets or creates a cached GPU Uniform buffer, uploading data via zero-alloc DMA if changed.
    pub fn upload_uniform_buffer(&mut self, name: &HandleId, data: &[u8]) {
        self.pool.uploaded_revs.remove(name);
        self.upload_uniform_buffer_inner(name, data);
    }

    fn upload_uniform_buffer_if_dirty(&mut self, name: &HandleId, data: &[u8], rev: u64) {
        if rev != 0
            && self.pool.uniform_buffers.contains_key(name)
            && self.pool.uploaded_revs.get(name) == Some(&rev)
        {
            return;
        }
        self.upload_uniform_buffer_inner(name, data);
        if rev != 0 {
            self.pool.uploaded_revs.insert(Arc::clone(name), rev);
        }
    }

    fn upload_uniform_buffer_inner(&mut self, name: &HandleId, data: &[u8]) {
        let mut padded = data.to_vec();
        let rem = padded.len() % 16;
        if rem != 0 || padded.is_empty() {
            padded.resize(padded.len() + (16 - rem) % 16 + if padded.is_empty() { 16 } else { 0 }, 0);
        }

        if let Some(buf) = self.pool.uniform_buffers.get(name) {
            self.queue.write_buffer(buf, 0, &padded);
        } else {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name.as_ref()),
                size: padded.len() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, &padded);
            self.pool.uniform_buffers.insert(Arc::clone(name), buffer);
        }
    }

    /// Gets or creates a cached GPU Vertex buffer, updating content if data fits.
    pub fn upload_vertex_buffer(&mut self, name: &HandleId, data: &[u8]) {
        self.pool.uploaded_revs.remove(name);
        self.upload_vertex_buffer_inner(name, data);
    }

    fn upload_vertex_buffer_if_dirty(&mut self, name: &HandleId, data: &[u8], rev: u64) {
        if rev != 0
            && self.pool.vertex_buffers.contains_key(name)
            && self.pool.uploaded_revs.get(name) == Some(&rev)
        {
            return;
        }
        self.upload_vertex_buffer_inner(name, data);
        if rev != 0 {
            self.pool.uploaded_revs.insert(Arc::clone(name), rev);
        }
    }

    fn upload_vertex_buffer_inner(&mut self, name: &HandleId, data: &[u8]) {
        let min_size = ((data.len() as u64 + 3) & !3).max(16);
        if let Some((buf, capacity)) = self.pool.vertex_buffers.get_mut(name) {
            if data.len() <= *capacity {
                if !data.is_empty() {
                    self.queue.write_buffer(buf, 0, data);
                }
                return;
            }
        }

        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name.as_ref()),
            size: min_size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !data.is_empty() {
            self.queue.write_buffer(&buffer, 0, data);
        }
        self.pool.vertex_buffers.insert(Arc::clone(name), (buffer, min_size as usize));
    }

    /// Gets or creates a cached GPU Index buffer, updating content if data fits.
    pub fn upload_index_buffer(&mut self, name: &HandleId, data: &[u8], format: IndexFormat) {
        self.pool.uploaded_revs.remove(name);
        self.upload_index_buffer_inner(name, data, format);
    }

    fn upload_index_buffer_if_dirty(&mut self, name: &HandleId, data: &[u8], format: IndexFormat, rev: u64) {
        if rev != 0
            && self.pool.index_buffers.contains_key(name)
            && self.pool.uploaded_revs.get(name) == Some(&rev)
        {
            return;
        }
        self.upload_index_buffer_inner(name, data, format);
        if rev != 0 {
            self.pool.uploaded_revs.insert(Arc::clone(name), rev);
        }
    }

    fn upload_index_buffer_inner(&mut self, name: &HandleId, data: &[u8], format: IndexFormat) {
        let min_size = ((data.len() as u64 + 3) & !3).max(16);
        if let Some((buf, capacity, _)) = self.pool.index_buffers.get_mut(name) {
            if data.len() <= *capacity {
                if !data.is_empty() {
                    self.queue.write_buffer(buf, 0, data);
                }
                return;
            }
        }

        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name.as_ref()),
            size: min_size,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !data.is_empty() {
            self.queue.write_buffer(&buffer, 0, data);
        }
        self.pool.index_buffers.insert(Arc::clone(name), (buffer, min_size as usize, format));
    }

    /// Gets or creates a cached 2D Texture, updating pixels in-place via DMA when dimensions match.
    pub fn upload_texture_2d(&mut self, name: &HandleId, width: u32, height: u32, data: &[u8]) {
        self.pool.uploaded_revs.remove(name);
        self.upload_texture_2d_inner(name, width, height, data);
    }

    fn upload_texture_2d_if_dirty(&mut self, name: &HandleId, width: u32, height: u32, data: &[u8], rev: u64) {
        if rev != 0
            && self.pool.textures.contains_key(name)
            && self.pool.uploaded_revs.get(name) == Some(&rev)
        {
            return;
        }
        self.upload_texture_2d_inner(name, width, height, data);
        if rev != 0 {
            self.pool.uploaded_revs.insert(Arc::clone(name), rev);
        }
    }

    fn upload_texture_2d_inner(&mut self, name: &HandleId, width: u32, height: u32, data: &[u8]) {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        if let Some((tex, _, existing_w, existing_h)) = self.pool.textures.get(name) {
            if *existing_w == size.width && *existing_h == size.height {
                if !data.is_empty() {
                    self.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(size.width * 4),
                            rows_per_image: Some(size.height),
                        },
                        size,
                    );
                }
                return;
            }
        }

        let texture = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some(name.as_ref()),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            data,
        );

        let replaced = self.pool.textures.contains_key(name);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.pool.textures.insert(Arc::clone(name), (texture, view, size.width, size.height));
        if replaced {
            self.pool.invalidate_bind_groups();
        }
    }

    /// Ensures a cached `Texture2DArray` (`Rgba8Unorm`, `D2Array` view) exists with the requested geometry.
    pub fn ensure_texture_2d_array(
        &mut self,
        name: &HandleId,
        width: u32,
        height: u32,
        layers: u32,
        mip_level_count: u32,
    ) {
        if let Some((_, _, ew, eh, el, em)) = self.pool.texture_arrays.get(name) {
            if *ew == width && *eh == height && *el == layers && *em == mip_level_count {
                return;
            }
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(name.as_ref()),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let replaced = self.pool.texture_arrays.contains_key(name);
        self.pool.texture_arrays.insert(
            Arc::clone(name),
            (texture, view, width, height, layers, mip_level_count),
        );
        if replaced {
            self.pool.invalidate_bind_groups();
        }
    }

    /// Upload an RGBA8 pixel slice into a single `layer` of a `Texture2DArray`,
    /// optionally generating a box-filtered mipmap chain up to `handle.mip_level_count`.
    pub fn upload_texture_2d_array_layer(
        &mut self,
        handle: &TextureArrayHandle,
        layer: u32,
        rgba: &[u8],
        generate_mips: bool,
    ) -> bool {
        let expected = (handle.width as usize) * (handle.height as usize) * 4;
        if layer >= handle.layers || rgba.len() < expected {
            return false;
        }
        self.ensure_texture_2d_array(
            &handle.name,
            handle.width,
            handle.height,
            handle.layers,
            handle.mip_level_count,
        );
        let Some((tex, _, _, _, _, mip_count)) = self.pool.texture_arrays.get(&handle.name) else {
            return false;
        };
        let levels = if generate_mips { *mip_count } else { 1 };
        let mut cur_w = handle.width;
        let mut cur_h = handle.height;
        let mut cur_buf = rgba[..expected].to_vec();

        for mip in 0..levels {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &cur_buf,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(cur_w * 4),
                    rows_per_image: Some(cur_h),
                },
                wgpu::Extent3d {
                    width: cur_w,
                    height: cur_h,
                    depth_or_array_layers: 1,
                },
            );
            if mip + 1 >= levels || (cur_w == 1 && cur_h == 1) {
                break;
            }
            let next_w = (cur_w / 2).max(1);
            let next_h = (cur_h / 2).max(1);
            let mut next_buf = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
            for y in 0..next_h {
                let sy0 = (y * 2).min(cur_h - 1) as usize;
                let sy1 = (y * 2 + 1).min(cur_h - 1) as usize;
                for x in 0..next_w {
                    let sx0 = (x * 2).min(cur_w - 1) as usize;
                    let sx1 = (x * 2 + 1).min(cur_w - 1) as usize;
                    let i00 = (sy0 * (cur_w as usize) + sx0) * 4;
                    let i10 = (sy0 * (cur_w as usize) + sx1) * 4;
                    let i01 = (sy1 * (cur_w as usize) + sx0) * 4;
                    let i11 = (sy1 * (cur_w as usize) + sx1) * 4;
                    let dst = ((y as usize) * (next_w as usize) + (x as usize)) * 4;
                    for c in 0..4 {
                        let sum = cur_buf[i00 + c] as u32
                            + cur_buf[i10 + c] as u32
                            + cur_buf[i01 + c] as u32
                            + cur_buf[i11 + c] as u32;
                        next_buf[dst + c] = ((sum + 2) / 4) as u8;
                    }
                }
            }
            cur_w = next_w;
            cur_h = next_h;
            cur_buf = next_buf;
        }
        true
    }

    /// Gets or creates a cached GPU Sampler.
    pub fn create_sampler(
        &mut self,
        name: &HandleId,
        address_mode_u: crate::spec::AddressMode,
        address_mode_v: crate::spec::AddressMode,
        mag_filter: crate::spec::FilterMode,
        min_filter: crate::spec::FilterMode,
        mipmap_filter: crate::spec::FilterMode,
    ) {
        if !self.pool.samplers.contains_key(name) {
            let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(name.as_ref()),
                address_mode_u: address_mode_u.into(),
                address_mode_v: address_mode_v.into(),
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: mag_filter.into(),
                min_filter: min_filter.into(),
                mipmap_filter: mipmap_filter.into(),
                ..Default::default()
            });
            self.pool.samplers.insert(Arc::clone(name), sampler);
        }
    }

    /// Uploads and synchronizes GPU storage buffers across frames.
    pub fn upload_storage_buffer(&mut self, name: &HandleId, data: &[u8]) {
        self.pool.uploaded_revs.remove(name);
        self.upload_storage_buffer_inner(name, data);
    }

    fn upload_storage_buffer_if_dirty(&mut self, name: &HandleId, data: &[u8], rev: u64) {
        if rev != 0
            && self.pool.storage_buffers.contains_key(name)
            && self.pool.uploaded_revs.get(name) == Some(&rev)
        {
            return;
        }
        self.upload_storage_buffer_inner(name, data);
        if rev != 0 {
            self.pool.uploaded_revs.insert(Arc::clone(name), rev);
        }
    }

    fn upload_storage_buffer_inner(&mut self, name: &HandleId, data: &[u8]) {
        let min_size = ((data.len() as u64 + 3) & !3).max(16);
        if let Some((buf, capacity)) = self.pool.storage_buffers.get_mut(name) {
            if data.len() <= *capacity {
                if !data.is_empty() {
                    self.queue.write_buffer(buf, 0, data);
                }
                return;
            }
        }

        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name.as_ref()),
            size: min_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !data.is_empty() {
            self.queue.write_buffer(&buffer, 0, data);
        }
        let replaced = self.pool.storage_buffers.contains_key(name);
        self.pool.storage_buffers.insert(Arc::clone(name), (buffer, min_size as usize));
        if replaced {
            self.pool.invalidate_bind_groups();
        }
    }

    /// Compiles or retrieves a cached render pipeline for a given graphics pipeline spec.
    pub fn compile_pipeline(
        &mut self,
        pipeline: &PipelineSpec,
        resources: &[ResourceSpec],
        target_format: wgpu::TextureFormat,
        sample_count_override: Option<u32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let sample_count = sample_count_override.unwrap_or(pipeline.sample_count);
        let cache_key = (Arc::clone(&pipeline.name), target_format, sample_count);

        if !self.pool.pipelines.contains_key(&cache_key) {
            let synthesized = PipelineSynthesizer::synthesize(pipeline, resources)
                .map_err(|e| format!("Synthesizer error in pipeline '{}': {}", pipeline.name, e))?;

            let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(synthesized.name.as_ref()),
                source: wgpu::ShaderSource::Wgsl(synthesized.wgsl_source.as_str().into()),
            });

            let entries: Vec<_> = synthesized.bindings.iter()
                .map(|b| b.to_layout_entry(wgpu::ShaderStages::VERTEX_FRAGMENT))
                .collect();

            let bind_group_layout = (!entries.is_empty()).then(|| {
                Arc::new(self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(&format!("{}_BindGroupLayout", pipeline.name)),
                    entries: &entries,
                }))
            });

            let raw_attrs: Vec<Vec<wgpu::VertexAttribute>> = synthesized.vertex_layouts.iter()
                .map(|l| l.to_wgpu_attributes())
                .collect();

            let vertex_layouts: Vec<wgpu::VertexBufferLayout> = synthesized.vertex_layouts.iter()
                .enumerate()
                .map(|(i, l)| wgpu::VertexBufferLayout {
                    array_stride: l.stride,
                    step_mode: l.step_mode.into(),
                    attributes: &raw_attrs[i],
                })
                .collect();

            let bgl_refs: Vec<&wgpu::BindGroupLayout> = bind_group_layout.as_ref().map(|b| &**b).into_iter().collect();
            let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{}_PipelineLayout", pipeline.name)),
                bind_group_layouts: &bgl_refs,
                push_constant_ranges: &[],
            });

            let depth_stencil_state = pipeline.depth_stencil.as_ref().map(|ds| wgpu::DepthStencilState {
                format: ds.format.into(),
                depth_write_enabled: ds.depth_write_enabled,
                depth_compare: ds.depth_compare.into(),
                stencil: ds.stencil.into(),
                bias: wgpu::DepthBiasState {
                    constant: ds.bias_constant,
                    slope_scale: ds.bias_slope_scale,
                    clamp: 0.0,
                },
            });

            let write_mask = if pipeline.color_writes {
                wgpu::ColorWrites::ALL
            } else {
                wgpu::ColorWrites::empty()
            };

            let render_pipeline = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(pipeline.name.as_ref()),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &vertex_layouts,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: if pipeline.color_writes {
                            pipeline.blend_mode.into()
                        } else {
                            None
                        },
                        write_mask,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: pipeline.topology.into(),
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: pipeline.cull_mode.map(Into::into),
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: depth_stencil_state,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            });

            self.pool.pipelines.insert(
                cache_key,
                CompiledPipeline {
                    synthesized,
                    bind_group_layout,
                    render_pipeline,
                },
            );
        }

        Ok(())
    }

    /// Compiles or retrieves a cached compute pipeline.
    pub fn compile_compute_pipeline(
        &mut self,
        pipeline: &ComputePipelineSpec,
        resources: &[ResourceSpec],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cache_key = Arc::clone(&pipeline.name);

        if !self.pool.compute_pipelines.contains_key(&cache_key) {
            let synthesized = PipelineSynthesizer::synthesize_compute(pipeline, resources)
                .map_err(|e| format!("Synthesizer error in compute pipeline '{}': {}", pipeline.name, e))?;

            let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(synthesized.name.as_ref()),
                source: wgpu::ShaderSource::Wgsl(synthesized.wgsl_source.as_str().into()),
            });

            let entries: Vec<_> = synthesized.bindings.iter()
                .map(|b| b.to_layout_entry(wgpu::ShaderStages::COMPUTE))
                .collect();

            let bind_group_layout = (!entries.is_empty()).then(|| {
                Arc::new(self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(&format!("{}_Compute_BindGroupLayout", pipeline.name)),
                    entries: &entries,
                }))
            });

            let bgl_refs: Vec<&wgpu::BindGroupLayout> = bind_group_layout.as_ref().map(|b| &**b).into_iter().collect();
            let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{}_Compute_PipelineLayout", pipeline.name)),
                bind_group_layouts: &bgl_refs,
                push_constant_ranges: &[],
            });

            let compute_pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(pipeline.name.as_ref()),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });

            self.pool.compute_pipelines.insert(
                cache_key,
                CompiledComputePipeline {
                    synthesized,
                    bind_group_layout,
                    compute_pipeline,
                },
            );
        }

        Ok(())
    }

    /// Prepares and caches `BindGroup` for a pipeline without descriptor thrashing.
    pub fn prepare_bind_group(
        &mut self,
        cache_key: &HandleId,
        bind_group_layout: &wgpu::BindGroupLayout,
        bindings: &[crate::synthesizer::SynthesizedBinding],
        scene: &SceneBuilder,
    ) -> Result<(), Box<dyn std::error::Error>> {
        for b in bindings {
            let res = scene.spec.resources.iter().find(|r| r.name() == b.name.as_ref()).unwrap();
            match res {
                ResourceSpec::Uniform { name, data, .. } => {
                    self.upload_uniform_buffer_if_dirty(name, data, scene.resource_rev(name));
                }
                ResourceSpec::Texture2D { name, width, height, data } => {
                    self.upload_texture_2d_if_dirty(name, *width, *height, data, scene.resource_rev(name));
                }
                ResourceSpec::Texture2DArray { name, width, height, layers, mip_level_count } => {
                    self.ensure_texture_2d_array(name, *width, *height, *layers, *mip_level_count);
                }
                ResourceSpec::Sampler { name, address_mode_u, address_mode_v, mag_filter, min_filter, mipmap_filter } => {
                    self.create_sampler(name, *address_mode_u, *address_mode_v, *mag_filter, *min_filter, *mipmap_filter);
                }
                ResourceSpec::StorageBuffer { name, .. } => {
                    let data = scene.raw_storage_buffers.get(name).map(|v| v.as_slice()).unwrap_or(&[]);
                    self.upload_storage_buffer_if_dirty(name, data, scene.resource_rev(name));
                }
                _ => {}
            }
        }

        if !self.pool.bind_groups.contains_key(cache_key) {
            let bind_group_entries: Vec<_> = bindings.iter()
                .filter_map(|b| self.pool.bind_group_entry(b))
                .collect();

            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(cache_key.as_ref()),
                layout: bind_group_layout,
                entries: &bind_group_entries,
            });

            self.pool.bind_groups.insert(Arc::clone(cache_key), bind_group);
        }
        Ok(())
    }

    /// Executes a composite compute pass on the GPU.
    pub async fn execute_compute_pass(
        &mut self,
        scene: &SceneBuilder,
        pass_handle: &ComputePassHandle,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.execute_compute_pass_with_profile(scene, pass_handle).await.map(|_| ())
    }

    /// Executes a composite compute pass and returns a detailed `ProfileReport`.
    pub async fn execute_compute_pass_with_profile(
        &mut self,
        scene: &SceneBuilder,
        pass_handle: &ComputePassHandle,
    ) -> Result<ProfileReport, Box<dyn std::error::Error>> {
        let total_start = Instant::now();

        let pass = scene.spec.compute_passes.iter().find(|p| p.name == pass_handle.name)
            .ok_or_else(|| format!("Compute pass '{}' not found in scene", pass_handle.name))?;

        let record_start = Instant::now();

        // 1. Pre-warm pipelines and bind groups
        for dispatch in &pass.dispatches {
            let pipeline_spec = scene.spec.compute_pipelines.iter().find(|p| p.name == dispatch.pipeline_name)
                .ok_or_else(|| format!("Compute pipeline '{}' not found", dispatch.pipeline_name))?;

            self.compile_compute_pipeline(pipeline_spec, &scene.spec.resources)?;
            let compiled = self.pool.compute_pipelines.get(&pipeline_spec.name).unwrap();
            let bgl_clone = compiled.bind_group_layout.clone();
            let name_clone = compiled.synthesized.name.clone();
            let bindings_clone = compiled.synthesized.bindings.clone();

            if let Some(bgl) = bgl_clone {
                self.prepare_bind_group(&name_clone, &bgl, &bindings_clone, scene)?;
            }
        }

        // 2. Record Compute Pass
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(pass.name.as_ref()),
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(pass.name.as_ref()),
                timestamp_writes: None,
            });

            for dispatch in &pass.dispatches {
                let compiled = self.pool.compute_pipelines.get(&dispatch.pipeline_name).unwrap();
                let bind_group = self.pool.bind_groups.get(&compiled.synthesized.name);

                cpass.set_pipeline(&compiled.compute_pipeline);
                if let Some(bg) = bind_group {
                    cpass.set_bind_group(0, bg, &[]);
                }
                cpass.dispatch_workgroups(dispatch.workgroups[0], dispatch.workgroups[1], dispatch.workgroups[2]);
            }
        }

        let cpu_record_duration = record_start.elapsed();

        let gpu_start = Instant::now();
        self.queue.submit(std::iter::once(encoder.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let gpu_execution_duration = gpu_start.elapsed();

        let total_duration = total_start.elapsed();

        Ok(ProfileReport {
            pass_name: pass.name.to_string(),
            adapter_name: self.adapter_info().name,
            cpu_record_duration,
            gpu_execution_duration,
            readback_duration: None,
            total_duration,
            draw_call_count: 0,
            compute_dispatch_count: pass.dispatches.len(),
            vertex_count: 0,
            readback_bytes: 0,
        })
    }

    /// Reads back data from a GPU storage buffer to the CPU.
    pub async fn read_storage_buffer<T: Pod>(
        &mut self,
        scene: &SceneBuilder,
        handle: &StorageBufferHandle,
    ) -> Result<Vec<T>, Box<dyn std::error::Error>> {
        if !self.pool.storage_buffers.contains_key(&handle.name) {
            let initial_data = scene.raw_storage_buffers.get(&handle.name).map(|v| v.as_slice()).unwrap_or(&[]);
            self.upload_storage_buffer(&handle.name, initial_data);
        }

        let (storage_buf, _) = self.pool.storage_buffers.get(&handle.name).unwrap();
        let byte_size = (handle.element_count * std::mem::size_of::<T>()) as u64;

        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Read Buffer"),
            size: byte_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Storage Buffer Readback Encoder"),
        });

        encoder.copy_buffer_to_buffer(storage_buf, 0, &staging_buffer, 0, byte_size);
        self.queue.submit(std::iter::once(encoder.finish()));

        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = futures::channel::oneshot::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        rx.await?.map_err(|e| format!("Staging map error: {:?}", e))?;

        let data = buffer_slice.get_mapped_range();
        let result: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buffer.unmap();

        Ok(result)
    }

    /// Renders a composite scene pass to an offscreen RGBA image buffer (Headless).
    pub async fn render_to_image(
        &mut self,
        scene: &SceneBuilder,
        pass_handle: &PassHandle,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let (pixels, _) = self.render_to_image_with_profile(scene, pass_handle, width, height).await?;
        Ok(pixels)
    }

    /// Renders a composite scene pass to an offscreen RGBA image buffer and returns a `ProfileReport`.
    pub async fn render_to_image_with_profile(
        &mut self,
        scene: &SceneBuilder,
        pass_handle: &PassHandle,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, ProfileReport), Box<dyn std::error::Error>> {
        let total_start = Instant::now();

        let pass = scene.spec.passes.iter().find(|p| p.name == pass_handle.name)
            .ok_or_else(|| format!("Pass '{}' not found in scene", pass_handle.name))?;

        let format = wgpu::TextureFormat::Rgba8Unorm;
        let sample_count = pass.sample_count;
        let texture_desc = wgpu::TextureDescriptor {
            label: Some("Offscreen Target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let target_texture = self.device.create_texture(&texture_desc);
        let target_view = target_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let msaa_view = if sample_count > 1 {
            let msaa_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Offscreen MSAA Target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            Some(msaa_texture.create_view(&wgpu::TextureViewDescriptor::default()))
        } else {
            None
        };

        let depth_view = if let Some(depth_spec) = &pass.depth_attachment {
            let depth_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Depth Target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: depth_spec.format.into(),
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            Some(depth_texture.create_view(&wgpu::TextureViewDescriptor::default()))
        } else {
            None
        };

        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = (unpadded_bytes_per_row + align - 1) & !(align - 1);
        let buffer_size = (padded_bytes_per_row * height) as u64;

        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Readback Buffer"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let record_start = Instant::now();
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Headless Render Encoder"),
        });

        let vertex_count = self.record_render_pass_internal(
            scene,
            pass,
            &target_view,
            msaa_view.as_ref(),
            depth_view.as_ref(),
            format,
            &mut encoder,
        )?;

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &output_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let cpu_record_duration = record_start.elapsed();

        let gpu_start = Instant::now();
        self.queue.submit(std::iter::once(encoder.finish()));
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let gpu_execution_duration = gpu_start.elapsed();

        let readback_start = Instant::now();
        let buffer_slice = output_buffer.slice(..);
        let (tx, rx) = futures::channel::oneshot::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        rx.await?.map_err(|e| format!("Buffer map error: {:?}", e))?;

        let data = buffer_slice.get_mapped_range();
        let total_raw_bytes = (width * height * bytes_per_pixel) as usize;
        let mut unpadded_rgba = Vec::with_capacity(total_raw_bytes);

        for row in 0..height {
            let start = (row * padded_bytes_per_row) as usize;
            let end = start + (width * bytes_per_pixel) as usize;
            unpadded_rgba.extend_from_slice(&data[start..end]);
        }

        drop(data);
        output_buffer.unmap();
        let readback_duration = readback_start.elapsed();
        let total_duration = total_start.elapsed();

        let report = ProfileReport {
            pass_name: pass.name.to_string(),
            adapter_name: self.adapter_info().name,
            cpu_record_duration,
            gpu_execution_duration,
            readback_duration: Some(readback_duration),
            total_duration,
            draw_call_count: pass.draw_calls.len(),
            compute_dispatch_count: 0,
            vertex_count,
            readback_bytes: total_raw_bytes,
        };

        Ok((unpadded_rgba, report))
    }

    /// Internal command recorder to draw a pass onto any given `TextureView` with optional MSAA & depth buffer.
    pub(crate) fn record_render_pass_internal(
        &mut self,
        scene: &SceneBuilder,
        pass: &crate::spec::PassSpec,
        target_view: &wgpu::TextureView,
        msaa_view: Option<&wgpu::TextureView>,
        depth_view: Option<&wgpu::TextureView>,
        target_format: wgpu::TextureFormat,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<u32, Box<dyn std::error::Error>> {
        let pass_samples = pass.sample_count;
        // 1a. Compile pipelines and upload all referenced GPU resources first so any
        //     texture/storage reallocation invalidates bind groups BEFORE pass bind groups are built.
        for draw in &pass.draw_calls {
            let pipeline_spec = scene.spec.pipelines.iter().find(|p| p.name == draw.pipeline_name)
                .ok_or_else(|| format!("Pipeline '{}' not found in scene", draw.pipeline_name))?;

            self.compile_pipeline(pipeline_spec, &scene.spec.resources, target_format, Some(pass_samples))?;
            let bindings_clone = self
                .pool
                .pipelines
                .get(&(Arc::clone(&pipeline_spec.name), target_format, pass_samples))
                .unwrap()
                .synthesized
                .bindings
                .clone();

            for b in &bindings_clone {
                if let Some(res) = scene.spec.resources.iter().find(|r| r.name() == b.name.as_ref()) {
                    match res {
                        ResourceSpec::Uniform { name, data, .. } => {
                            self.upload_uniform_buffer_if_dirty(name, data, scene.resource_rev(name));
                        }
                        ResourceSpec::Texture2D { name, width, height, data } => {
                            self.upload_texture_2d_if_dirty(name, *width, *height, data, scene.resource_rev(name));
                        }
                        ResourceSpec::Texture2DArray { name, width, height, layers, mip_level_count } => {
                            self.ensure_texture_2d_array(name, *width, *height, *layers, *mip_level_count);
                        }
                        ResourceSpec::Sampler { name, address_mode_u, address_mode_v, mag_filter, min_filter, mipmap_filter } => {
                            self.create_sampler(name, *address_mode_u, *address_mode_v, *mag_filter, *min_filter, *mipmap_filter);
                        }
                        ResourceSpec::StorageBuffer { name, .. } => {
                            let data = scene.raw_storage_buffers.get(name).map(|v| v.as_slice()).unwrap_or(&[]);
                            self.upload_storage_buffer_if_dirty(name, data, scene.resource_rev(name));
                        }
                        _ => {}
                    }
                }
            }

            // Pre-warm all vertex buffers bound to this pipeline
            for res_name in &pipeline_spec.bound_resources {
                if let Some((vertex_data, _, _)) = scene.raw_vertex_buffers.get(res_name) {
                    self.upload_vertex_buffer_if_dirty(res_name, vertex_data, scene.resource_rev(res_name));
                }
            }

            if let Some(vb_name) = &draw.vertex_buffer_name {
                if let Some((vertex_data, _, _)) = scene.raw_vertex_buffers.get(vb_name) {
                    self.upload_vertex_buffer_if_dirty(vb_name, vertex_data, scene.resource_rev(vb_name));
                }
            }

            if let Some(ib_name) = &draw.index_buffer_name {
                let (index_data, _, format) = scene.raw_index_buffers.get(ib_name).unwrap();
                self.upload_index_buffer_if_dirty(ib_name, index_data, *format, scene.resource_rev(ib_name));
            }
        }

        // 1b. Now build any missing BindGroups cleanly after all resources are uploaded.
        for draw in &pass.draw_calls {
            let compiled = self.pool.pipelines.get(&(Arc::clone(&draw.pipeline_name), target_format, pass_samples)).unwrap();
            let bgl_clone = compiled.bind_group_layout.clone();
            let name_clone = compiled.synthesized.name.clone();
            let bindings_clone = compiled.synthesized.bindings.clone();

            if let Some(bgl) = bgl_clone {
                self.prepare_bind_group(&name_clone, &bgl, &bindings_clone, scene)?;
            }
        }

        let load_op = match pass.clear_color {
            Some(color) => wgpu::LoadOp::Clear(color.into()),
            None => wgpu::LoadOp::Load,
        };

        let depth_attachment = depth_view.map(|view| {
            let depth_spec = pass.depth_attachment.as_ref();
            let clear_val = depth_spec.and_then(|d| d.clear_depth).unwrap_or(1.0);
            let stencil_ops = if depth_spec.is_some_and(|d| d.format.has_stencil()) {
                let clear_stencil = depth_spec.and_then(|d| d.clear_stencil).unwrap_or(0);
                Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_stencil),
                    store: wgpu::StoreOp::Discard,
                })
            } else {
                None
            };
            wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_val),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops,
            }
        });

        let (color_view, resolve_target) = match msaa_view {
            Some(mv) => (mv, Some(target_view)),
            None => (target_view, None),
        };

        let mut total_vertices = 0u32;
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(pass.name.as_ref()),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: load_op,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: depth_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        for draw in &pass.draw_calls {
            let pipeline_spec = scene.spec.pipelines.iter().find(|p| p.name == draw.pipeline_name).unwrap();
            let compiled = self.pool.pipelines.get(&(Arc::clone(&pipeline_spec.name), target_format, pass_samples)).unwrap();
            let bind_group = self.pool.bind_groups.get(&compiled.synthesized.name);

            let instance_count = draw.instance_count.unwrap_or(1);
            if instance_count == 0 {
                continue;
            }

            if let Some(ib_name) = &draw.index_buffer_name {
                let (_, index_count, _) = scene.raw_index_buffers.get(ib_name).unwrap();
                if draw.index_count.unwrap_or(*index_count) == 0 {
                    continue;
                }
            }

            render_pass.set_pipeline(&compiled.render_pipeline);
            if let Some(stencil_ref) = draw.stencil_reference {
                render_pass.set_stencil_reference(stencil_ref);
            } else if pipeline_spec
                .depth_stencil
                .as_ref()
                .is_some_and(|ds| ds.format.has_stencil())
            {
                render_pass.set_stencil_reference(0);
            }
            if let Some(bg) = bind_group {
                render_pass.set_bind_group(0, bg, &[]);
            }

            let mut bound_vb_count = 0u32;
            let mut primary_vertex_count = 0u32;

            for res_name in &pipeline_spec.bound_resources {
                if let Some((_, vertex_count, step_mode)) = scene.raw_vertex_buffers.get(res_name) {
                    let effective_name = if bound_vb_count == 0 {
                        draw.vertex_buffer_name.as_ref().unwrap_or(res_name)
                    } else {
                        res_name
                    };
                    if let Some((vb, _)) = self.pool.vertex_buffers.get(effective_name) {
                        render_pass.set_vertex_buffer(bound_vb_count, vb.slice(..));
                        if *step_mode == crate::spec::StepMode::Vertex && primary_vertex_count == 0 {
                            primary_vertex_count = scene
                                .raw_vertex_buffers
                                .get(effective_name)
                                .map(|(_, c, _)| *c)
                                .unwrap_or(*vertex_count);
                        }
                        bound_vb_count += 1;
                    }
                }
            }

            if bound_vb_count == 0 {
                if let Some(vb_name) = &draw.vertex_buffer_name {
                    if let Some((vb, _)) = self.pool.vertex_buffers.get(vb_name) {
                        render_pass.set_vertex_buffer(0, vb.slice(..));
                        let (_, v_count, _) = scene.raw_vertex_buffers.get(vb_name).unwrap();
                        primary_vertex_count = *v_count;
                        bound_vb_count = 1;
                    }
                }
            }

            if let Some(ib_name) = &draw.index_buffer_name {
                let (index_buffer, _, format) = self.pool.index_buffers.get(ib_name).unwrap();
                let (_, index_count, _) = scene.raw_index_buffers.get(ib_name).unwrap();
                let actual_index_count = draw.index_count.unwrap_or(*index_count);

                render_pass.set_index_buffer(index_buffer.slice(..), (*format).into());
                render_pass.draw_indexed(0..actual_index_count, 0, 0..instance_count);
                total_vertices += actual_index_count * instance_count;
            } else if bound_vb_count > 0 {
                let actual_vertex_count = draw.vertex_count.unwrap_or(primary_vertex_count);
                if actual_vertex_count > 0 {
                    render_pass.draw(0..actual_vertex_count, 0..instance_count);
                    total_vertices += actual_vertex_count * instance_count;
                }
            } else {
                let actual_vertex_count = draw.vertex_count.unwrap_or(3);
                if actual_vertex_count > 0 {
                    render_pass.draw(0..actual_vertex_count, 0..instance_count);
                    total_vertices += actual_vertex_count * instance_count;
                }
            }
        }

        Ok(total_vertices)
    }

    /// Internal command recorder to draw a pass onto any given `TextureView` using cached pipelines & bind groups.
    /// Renders a composite scene pass directly to a given `wgpu::TextureView` (e.g. Surface texture or Canvas).
    pub fn render_to_view(
        &mut self,
        scene: &SceneBuilder,
        pass_handle: &PassHandle,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
    ) -> Result<ProfileReport, Box<dyn std::error::Error>> {
        let total_start = Instant::now();
        let pass = scene.spec.passes.iter().find(|p| p.name == pass_handle.name)
            .ok_or_else(|| format!("Pass '{}' not found in scene", pass_handle.name))?;

        let record_start = Instant::now();
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(pass.name.as_ref()),
        });

        let vertex_count = self.record_render_pass_internal(
            scene,
            pass,
            target_view,
            None,
            None,
            target_format,
            &mut encoder,
        )?;
        let cpu_record_duration = record_start.elapsed();

        let gpu_start = Instant::now();
        self.queue.submit(std::iter::once(encoder.finish()));
        let gpu_execution_duration = gpu_start.elapsed();

        let total_duration = total_start.elapsed();
        Ok(ProfileReport {
            pass_name: pass.name.to_string(),
            adapter_name: self.adapter_info().name,
            cpu_record_duration,
            gpu_execution_duration,
            readback_duration: None,
            total_duration,
            draw_call_count: pass.draw_calls.len(),
            compute_dispatch_count: 0,
            vertex_count,
            readback_bytes: 0,
        })
    }

    pub fn record_render_pass(
        &mut self,
        scene: &SceneBuilder,
        pass: &crate::spec::PassSpec,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<u32, Box<dyn std::error::Error>> {
        self.record_render_pass_internal(scene, pass, target_view, None, None, target_format, encoder)
    }
}

#[cfg(feature = "remote")]
impl GpuEngine {
    /// Connects to a remote GPU server over QUIC via `wgpu-remote` and initializes the engine.
    pub async fn connect_remote_quic(
        addr: &str,
        ca_cert_path: impl AsRef<std::path::Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let instance = wgpu_remote::connect_quic(addr, ca_cert_path).await?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            ?;
        Self::from_adapter(instance, adapter).await
    }

    /// Connects to a remote GPU server over QUIC with a custom server name for TLS SAN verification.
    pub async fn connect_remote_quic_with_server_name(
        addr: &str,
        ca_cert_path: impl AsRef<std::path::Path>,
        server_name: &str,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let instance = wgpu_remote::connect_quic_with_server_name(addr, ca_cert_path, server_name).await?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            ?;
        Self::from_adapter(instance, adapter).await
    }
}
