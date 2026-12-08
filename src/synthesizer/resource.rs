use std::sync::Arc;
use crate::layout::Std140Layout;
use crate::spec::{FieldSpec, HandleId, ResourceSpec, StepMode};
use crate::synthesizer::binding::{BindingKind, SynthesizedBinding};
use crate::synthesizer::emitter::WgslEmitter;
use crate::synthesizer::vertex::{SynthesizedAttribute, SynthesizedBufferLayout};

/// Resource synthesizer handling individual WGSL variable and layout generation for GPU resources.
pub struct ResourceSynthesizer;

impl ResourceSynthesizer {
    /// Synthesizes a Uniform Buffer resource, generating its std140 struct and `@binding` declaration.
    pub fn synthesize_uniform(
        emitter: &mut WgslEmitter,
        name: &HandleId,
        fields: &[FieldSpec],
        binding_idx: u32,
    ) -> SynthesizedBinding {
        let struct_name = format!("{}_Uniform", capitalize(name));
        let std140 = Std140Layout::from_fields(fields);

        let struct_fields: Vec<_> = std140
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.data_type.wgsl_name(), Some(f.align)))
            .collect();

        emitter.emit_struct(
            &struct_name,
            struct_fields.iter().map(|(n, t, a)| (*n, t.as_str(), *a)),
        );

        emitter.emit_resource_var(0, binding_idx, Some("uniform"), name, &struct_name);

        SynthesizedBinding {
            name: Arc::clone(name),
            group: 0,
            binding: binding_idx,
            kind: BindingKind::Uniform,
            wgsl_struct_name: Some(struct_name),
        }
    }

    /// Synthesizes a 2D Texture binding.
    pub fn synthesize_texture_2d(
        emitter: &mut WgslEmitter,
        name: &HandleId,
        binding_idx: u32,
    ) -> SynthesizedBinding {
        emitter.emit_resource_var(0, binding_idx, None, name, "texture_2d<f32>");

        SynthesizedBinding {
            name: Arc::clone(name),
            group: 0,
            binding: binding_idx,
            kind: BindingKind::Texture2D,
            wgsl_struct_name: None,
        }
    }

    /// Synthesizes a 2D Texture Array binding (`texture_2d_array<f32>`).
    pub fn synthesize_texture_2d_array(
        emitter: &mut WgslEmitter,
        name: &HandleId,
        binding_idx: u32,
    ) -> SynthesizedBinding {
        emitter.emit_resource_var(0, binding_idx, None, name, "texture_2d_array<f32>");

        SynthesizedBinding {
            name: Arc::clone(name),
            group: 0,
            binding: binding_idx,
            kind: BindingKind::Texture2DArray,
            wgsl_struct_name: None,
        }
    }

    /// Synthesizes a Sampler binding.
    pub fn synthesize_sampler(
        emitter: &mut WgslEmitter,
        name: &HandleId,
        binding_idx: u32,
    ) -> SynthesizedBinding {
        emitter.emit_resource_var(0, binding_idx, None, name, "sampler");

        SynthesizedBinding {
            name: Arc::clone(name),
            group: 0,
            binding: binding_idx,
            kind: BindingKind::Sampler,
            wgsl_struct_name: None,
        }
    }

    /// Synthesizes a Storage Buffer resource, supporting structured element arrays.
    pub fn synthesize_storage_buffer(
        emitter: &mut WgslEmitter,
        name: &HandleId,
        element_fields: &[FieldSpec],
        read_only: bool,
        binding_idx: u32,
        is_graphics: bool,
    ) -> SynthesizedBinding {
        let struct_name = format!("{}_Element", capitalize(name));

        if !element_fields.is_empty() {
            let std140 = Std140Layout::from_fields(element_fields);
            let struct_fields: Vec<_> = std140
                .fields
                .iter()
                .map(|f| (f.name.as_str(), f.data_type.wgsl_name(), Some(f.align)))
                .collect();

            emitter.emit_struct(
                &struct_name,
                struct_fields.iter().map(|(n, t, a)| (*n, t.as_str(), *a)),
            );
        }

        let elem_type = if element_fields.is_empty() {
            "f32".to_string()
        } else {
            struct_name.clone()
        };

        let qualifier = if is_graphics || read_only {
            "storage, read"
        } else {
            "storage, read_write"
        };

        let array_type = format!("array<{}>", elem_type);
        emitter.emit_resource_var(0, binding_idx, Some(qualifier), name, &array_type);

        SynthesizedBinding {
            name: Arc::clone(name),
            group: 0,
            binding: binding_idx,
            kind: BindingKind::Storage { read_only },
            wgsl_struct_name: Some(elem_type),
        }
    }

    /// Synthesizes vertex layout and shader locations for a bound Vertex Buffer.
    pub fn synthesize_vertex_buffer(
        name: &HandleId,
        fields: &[FieldSpec],
        step_mode: StepMode,
        start_location: u32,
    ) -> (SynthesizedBufferLayout, u32) {
        let mut attributes = Vec::new();
        let mut current_offset = 0u64;
        let mut current_location = start_location;

        for f in fields {
            attributes.push(SynthesizedAttribute {
                name: f.name.clone(),
                location: current_location,
                offset: current_offset,
                wgsl_type: f.data_type.wgsl_name(),
                data_type: f.data_type.clone(),
            });
            current_offset += f.data_type.byte_size() as u64;
            current_location += 1;
        }

        let layout = SynthesizedBufferLayout {
            name: Arc::clone(name),
            stride: current_offset,
            step_mode,
            attributes,
        };

        (layout, current_location)
    }

    /// Dispatches resource synthesis for any `ResourceSpec` variant.
    pub fn dispatch(
        spec: &ResourceSpec,
        emitter: &mut WgslEmitter,
        binding_idx: &mut u32,
        location_idx: &mut u32,
        is_graphics: bool,
        bindings: &mut Vec<SynthesizedBinding>,
        vertex_layouts: &mut Vec<SynthesizedBufferLayout>,
    ) {
        match spec {
            ResourceSpec::Uniform { name, fields, .. } => {
                bindings.push(Self::synthesize_uniform(emitter, name, fields, *binding_idx));
                *binding_idx += 1;
            }
            ResourceSpec::Texture2D { name, .. } => {
                bindings.push(Self::synthesize_texture_2d(emitter, name, *binding_idx));
                *binding_idx += 1;
            }
            ResourceSpec::Texture2DArray { name, .. } => {
                bindings.push(Self::synthesize_texture_2d_array(emitter, name, *binding_idx));
                *binding_idx += 1;
            }
            ResourceSpec::Sampler { name, .. } => {
                bindings.push(Self::synthesize_sampler(emitter, name, *binding_idx));
                *binding_idx += 1;
            }
            ResourceSpec::StorageBuffer {
                name,
                element_fields,
                read_only,
                ..
            } => {
                bindings.push(Self::synthesize_storage_buffer(
                    emitter,
                    name,
                    element_fields,
                    *read_only,
                    *binding_idx,
                    is_graphics,
                ));
                *binding_idx += 1;
            }
            ResourceSpec::VertexBuffer {
                name,
                fields,
                step_mode,
            } => {
                let (layout, next_loc) =
                    Self::synthesize_vertex_buffer(name, fields, *step_mode, *location_idx);
                vertex_layouts.push(layout);
                *location_idx = next_loc;
            }
            ResourceSpec::IndexBuffer { .. } => {}
        }
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}
