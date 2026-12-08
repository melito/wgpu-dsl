use std::sync::Arc;
use crate::spec::{PipelineSpec, ResourceSpec};
use crate::synthesizer::emitter::WgslEmitter;
use crate::synthesizer::error::SynthesizerError;
use crate::synthesizer::pipeline::SynthesizedPipeline;
use crate::synthesizer::resource::ResourceSynthesizer;

/// Checks if a WGSL type represents an integer or integer vector,
/// which requires `@interpolate(flat)` when output from a vertex shader in WebGPU.
fn is_integral_wgsl_type(ty: &str) -> bool {
    let t = ty.trim();
    t == "u32"
        || t == "i32"
        || (t.starts_with("vec") && (t.contains("<u32>") || t.contains("<i32>")))
}

/// Synthesizes graphics pipelines into complete WGSL shaders and layout bindings.
pub struct GraphicsSynthesizer;

impl GraphicsSynthesizer {
    pub fn synthesize(
        pipeline: &PipelineSpec,
        resources: &[ResourceSpec],
    ) -> Result<SynthesizedPipeline, SynthesizerError> {
        let mut emitter = WgslEmitter::new();
        let mut bindings = Vec::new();
        let mut vertex_layouts = Vec::new();
        let mut binding_index = 0u32;
        let mut location_index = 0u32;

        // 1. Synthesize all bound resources
        for res_name in &pipeline.bound_resources {
            let res = resources
                .iter()
                .find(|r| r.name() == res_name.as_ref())
                .ok_or_else(|| SynthesizerError::ResourceNotFound(res_name.to_string()))?;

            ResourceSynthesizer::dispatch(
                res,
                &mut emitter,
                &mut binding_index,
                &mut location_index,
                true,
                &mut bindings,
                &mut vertex_layouts,
            );
        }

        // 2. Synthesize VertexInput Struct (supports procedural & multi-buffer layouts)
        let mut vertex_input_fields: Vec<(String, &str, Option<usize>)> = vec![
            ("@builtin(vertex_index) vertex_index".to_string(), "u32", None),
            ("@builtin(instance_index) instance_index".to_string(), "u32", None),
        ];
        for layout in &vertex_layouts {
            for attr in &layout.attributes {
                vertex_input_fields.push((
                    format!("@location({}) {}", attr.location, attr.name),
                    attr.wgsl_type.as_str(),
                    None,
                ));
            }
        }
        let input_fields: Vec<(&str, &str, Option<usize>)> = vertex_input_fields
            .iter()
            .map(|(name, ty, align)| (name.as_str(), *ty, *align))
            .collect();
        emitter.emit_struct("VertexInput", input_fields);

        // 3. Synthesize VertexOutput Struct with @interpolate(flat) for integer fields
        let mut vertex_output_fields: Vec<(String, String, Option<usize>)> = vec![
            ("@builtin(position) clip_pos".to_string(), "vec4<f32>".to_string(), None),
        ];
        if !pipeline.varyings.is_empty() {
            for (loc, v) in pipeline.varyings.iter().enumerate() {
                let wgsl_ty = v.data_type.wgsl_name();
                let location_tag = if is_integral_wgsl_type(&wgsl_ty) {
                    format!("@location({}) @interpolate(flat) {}", loc, v.name)
                } else {
                    format!("@location({}) {}", loc, v.name)
                };
                vertex_output_fields.push((location_tag, wgsl_ty, None));
            }
        } else {
            for layout in &vertex_layouts {
                for attr in &layout.attributes {
                    let location_tag = if is_integral_wgsl_type(&attr.wgsl_type) {
                        format!("@location({}) @interpolate(flat) {}", attr.location, attr.name)
                    } else {
                        format!("@location({}) {}", attr.location, attr.name)
                    };
                    vertex_output_fields.push((location_tag, attr.wgsl_type.clone(), None));
                }
            }
        }
        let output_fields: Vec<(&str, &str, Option<usize>)> = vertex_output_fields
            .iter()
            .map(|(name, ty, align)| (name.as_str(), ty.as_str(), *align))
            .collect();
        emitter.emit_struct("VertexOutput", output_fields);

        // 3b. Emit optional shared WGSL helper functions/constants
        if !pipeline.wgsl_helpers.trim().is_empty() {
            emitter.emit_raw(&pipeline.wgsl_helpers);
        }

        // 4. Synthesize Vertex Entry Point
        let mut vs_body = String::new();
        vs_body.push_str("var out: VertexOutput;\n");
        if pipeline.varyings.is_empty() {
            for layout in &vertex_layouts {
                for attr in &layout.attributes {
                    vs_body.push_str(&format!("out.{} = in.{};\n", attr.name, attr.name));
                }
            }
        }
        vs_body.push_str(pipeline.vertex_code.trim());
        vs_body.push_str("\nreturn out;");

        emitter.emit_function(
            &["vertex"],
            "vs_main",
            &[("in", "VertexInput")],
            Some("VertexOutput"),
            &vs_body,
        );

        // 5. Synthesize Fragment Entry Point
        let mut fs_params: Vec<(&str, &str)> = vec![("in", "VertexOutput")];
        if pipeline.fragment_front_facing {
            fs_params.push(("@builtin(front_facing) front_facing", "bool"));
        }
        emitter.emit_function(
            &["fragment"],
            "fs_main",
            &fs_params,
            Some("@location(0) vec4<f32>"),
            pipeline.fragment_code.trim(),
        );

        Ok(SynthesizedPipeline {
            name: Arc::clone(&pipeline.name),
            wgsl_source: emitter.finish(),
            bindings,
            vertex_layouts,
        })
    }
}
