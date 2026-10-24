use crate::builder::{PassHandle, SceneBuilder};
use crate::color::Extent2D;
use crate::engine::GpuEngine;

/// Manages surface presentation, swapchain reconfiguration, and depth buffer lifecycle for window rendering.
pub struct SurfaceTarget<'a> {
    pub surface: wgpu::Surface<'a>,
    pub config: wgpu::SurfaceConfiguration,
    pub depth_texture: Option<(wgpu::Texture, wgpu::TextureView)>,
}

impl<'a> SurfaceTarget<'a> {
    /// Creates and configures a new `SurfaceTarget` for a window surface.
    pub fn new(
        engine: &GpuEngine,
        surface: wgpu::Surface<'a>,
        extent: Extent2D,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let caps = surface.get_capabilities(&engine.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: extent.width,
            height: extent.height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        surface.configure(&engine.device, &config);

        Ok(Self {
            surface,
            config,
            depth_texture: None,
        })
    }

    /// Resizes the surface swapchain and depth buffer.
    pub fn resize(&mut self, engine: &GpuEngine, extent: Extent2D) {
        if extent.width > 0 && extent.height > 0 {
            self.config.width = extent.width;
            self.config.height = extent.height;
            self.surface.configure(&engine.device, &self.config);
            self.depth_texture = None; // Recreated on next frame
        }
    }

    /// Renders a scene pass directly onto the window surface swapchain with automatic depth buffer management.
    pub fn render_frame(
        &mut self,
        engine: &mut GpuEngine,
        scene: &SceneBuilder,
        pass_handle: &PassHandle,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let pass = scene.spec.passes.iter().find(|p| p.name == pass_handle.name)
            .ok_or_else(|| format!("Pass '{}' not found in scene", pass_handle.name))?;

        let output = self.surface.get_current_texture()?;
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Ensure depth texture exists if pass requests a depth attachment
        if let Some(depth_spec) = &pass.depth_attachment {
            let needs_recreate = match &self.depth_texture {
                Some((tex, _)) => tex.width() != self.config.width || tex.height() != self.config.height,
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
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: depth_spec.format.into(),
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.depth_texture = Some((depth_tex, depth_view));
            }
        }

        let depth_view_ref = self.depth_texture.as_ref().map(|(_, v)| v);

        let mut encoder = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Surface Frame Encoder"),
        });

        engine.record_render_pass_internal(
            scene,
            pass,
            &view,
            depth_view_ref,
            self.config.format,
            &mut encoder,
        )?;

        engine.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        Ok(())
    }
}
