use crate::builder::{PassHandle, SceneBuilder};
use crate::color::Extent2D;
use crate::engine::GpuEngine;

/// Manages surface presentation, swapchain reconfiguration, MSAA, and depth buffer lifecycle for window/canvas rendering.
pub struct SurfaceTarget<'a> {
    pub surface: wgpu::Surface<'a>,
    pub config: wgpu::SurfaceConfiguration,
    pub msaa_texture: Option<(wgpu::Texture, wgpu::TextureView, u32)>,
    pub depth_texture: Option<(wgpu::Texture, wgpu::TextureView, u32)>,
}

impl<'a> SurfaceTarget<'a> {
    /// Creates and configures a new `SurfaceTarget` for a window or canvas surface.
    pub fn new(
        engine: &GpuEngine,
        surface: wgpu::Surface<'a>,
        extent: Extent2D,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_srgb_preference(engine, surface, extent, true)
    }

    fn new_with_srgb_preference(
        engine: &GpuEngine,
        surface: wgpu::Surface<'a>,
        extent: Extent2D,
        prefer_srgb: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let caps = surface.get_capabilities(&engine.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb() == prefer_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or("Surface reported no supported texture formats")?;
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let max_dim = engine.device.limits().max_texture_dimension_2d.max(1);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: extent.width.clamp(1, max_dim),
            height: extent.height.clamp(1, max_dim),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        surface.configure(&engine.device, &config);

        Ok(Self {
            surface,
            config,
            msaa_texture: None,
            depth_texture: None,
        })
    }

    /// Initializes both a `GpuEngine` and `SurfaceTarget` bound to a browser `<canvas>` element.
    /// Tries native WebGPU first, falling back gracefully to surface-first WebGL2.
    #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
    pub async fn from_canvas(
        canvas: web_sys::HtmlCanvasElement,
        extent: Extent2D,
    ) -> Result<(GpuEngine, SurfaceTarget<'static>), Box<dyn std::error::Error>> {
        let primary_webgpu = async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU,
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .map_err(|e| format!("WebGPU request_adapter failed: {e}"))?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("GpuEngine Canvas WebGPU Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("WebGPU request_device failed: {e}"))?;
            Ok::<_, String>((instance, adapter, device, queue))
        };

        let (engine, surface) = match primary_webgpu.await {
            Ok((instance, adapter, device, queue)) => {
                let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas))?;
                let engine = GpuEngine::from_parts(
                    instance,
                    adapter,
                    std::sync::Arc::new(device),
                    std::sync::Arc::new(queue),
                );
                (engine, surface)
            }
            Err(_primary_err) => {
                let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::GL | wgpu::Backends::BROWSER_WEBGPU,
                    ..Default::default()
                });
                let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas))?;
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: Some(&surface),
                        force_fallback_adapter: false,
                    })
                    .await?;
                let limits =
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
                let (device, queue) = adapter
                    .request_device(&wgpu::DeviceDescriptor {
                        label: Some("GpuEngine Canvas WebGL2 Device"),
                        required_features: wgpu::Features::empty(),
                        required_limits: limits,
                        ..Default::default()
                    })
                    .await?;
                let engine = GpuEngine::from_parts(
                    instance,
                    adapter,
                    std::sync::Arc::new(device),
                    std::sync::Arc::new(queue),
                );
                (engine, surface)
            }
        };

        // Prefer non-sRGB swapchain on web canvases for canonical sRGB shader output parity
        // across WebGPU and WebGL2 (falling back to sRGB if that is the only available format).
        let target = SurfaceTarget::<'static>::new_with_srgb_preference(&engine, surface, extent, false)?;
        Ok((engine, target))
    }

    /// Returns 4 when the adapter/surface format supports 4× MSAA (non-GL backend), otherwise 1.
    pub fn preferred_sample_count(&self, engine: &GpuEngine) -> u32 {
        let is_gl = engine.adapter.get_info().backend == wgpu::Backend::Gl;
        if !is_gl
            && engine
                .adapter
                .get_texture_format_features(self.config.format)
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
        {
            4
        } else {
            1
        }
    }

    /// Resizes the surface swapchain, MSAA color target, and depth buffer.
    pub fn resize(&mut self, engine: &GpuEngine, extent: Extent2D) {
        if extent.width > 0 && extent.height > 0 {
            let max_dim = engine.device.limits().max_texture_dimension_2d.max(1);
            self.config.width = extent.width.clamp(1, max_dim);
            self.config.height = extent.height.clamp(1, max_dim);
            self.surface.configure(&engine.device, &self.config);
            self.msaa_texture = None;
            self.depth_texture = None; // Recreated on next frame
        }
    }

    /// Renders a single scene pass directly onto the window/canvas surface swapchain.
    pub fn render_frame(
        &mut self,
        engine: &mut GpuEngine,
        scene: &SceneBuilder,
        pass_handle: &PassHandle,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.render_passes(engine, scene, std::slice::from_ref(pass_handle))
    }

    /// Renders one or more sequential scene passes (e.g. main scene + depth-cleared overlay)
    /// into the same swapchain frame with automatic surface recovery, MSAA, and depth management.
    pub fn render_passes(
        &mut self,
        engine: &mut GpuEngine,
        scene: &SceneBuilder,
        pass_handles: &[PassHandle],
    ) -> Result<(), Box<dyn std::error::Error>> {
        if pass_handles.is_empty() {
            return Ok(());
        }
        let mut passes = Vec::with_capacity(pass_handles.len());
        for ph in pass_handles {
            let pass = scene
                .spec
                .passes
                .iter()
                .find(|p| p.name == ph.name)
                .ok_or_else(|| format!("Pass '{}' not found in scene", ph.name))?;
            passes.push(pass);
        }

        let output = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&engine.device, &self.config);
                self.msaa_texture = None;
                self.depth_texture = None;
                match self.surface.get_current_texture() {
                    Ok(f) => f,
                    Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => return Ok(()),
                    Err(e) => return Err(Box::new(e)),
                }
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(e) => return Err(Box::new(e)),
        };

        let fw = output.texture.width().max(1);
        let fh = output.texture.height().max(1);
        if self.config.width != fw || self.config.height != fh {
            self.config.width = fw;
            self.config.height = fh;
            self.msaa_texture = None;
            self.depth_texture = None;
        }

        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sample_count = passes[0].sample_count;

        // Ensure MSAA resolve color target exists when sample_count > 1
        if sample_count > 1 {
            let needs_recreate = match &self.msaa_texture {
                Some((tex, _, sc)) => {
                    tex.width() != self.config.width
                        || tex.height() != self.config.height
                        || *sc != sample_count
                }
                None => true,
            };
            if needs_recreate {
                let msaa_tex = engine.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Surface MSAA Target"),
                    size: wgpu::Extent3d {
                        width: self.config.width,
                        height: self.config.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.config.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let msaa_view = msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.msaa_texture = Some((msaa_tex, msaa_view, sample_count));
            }
        } else {
            self.msaa_texture = None;
        }

        // Ensure depth texture exists if any pass requests a depth attachment
        if let Some(depth_spec) = passes.iter().find_map(|p| p.depth_attachment.as_ref()) {
            let desired_format: wgpu::TextureFormat = depth_spec.format.into();
            let needs_recreate = match &self.depth_texture {
                Some((tex, _, sc)) => {
                    tex.width() != self.config.width
                        || tex.height() != self.config.height
                        || *sc != sample_count
                        || tex.format() != desired_format
                }
                None => true,
            };

            if needs_recreate {
                let depth_tex = engine.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Surface Depth Target"),
                    size: wgpu::Extent3d {
                        width: self.config.width,
                        height: self.config.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format: depth_spec.format.into(),
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.depth_texture = Some((depth_tex, depth_view, sample_count));
            }
        }

        let msaa_view_ref = self.msaa_texture.as_ref().map(|(_, v, _)| v);
        let depth_view_ref = self.depth_texture.as_ref().map(|(_, v, _)| v);

        let mut encoder = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Surface Frame Encoder"),
        });

        for pass in passes {
            engine.record_render_pass_internal(
                scene,
                pass,
                &view,
                msaa_view_ref,
                depth_view_ref,
                self.config.format,
                &mut encoder,
            )?;
        }

        engine.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        Ok(())
    }
}
