use std::sync::Arc;
use crate::spec::{ComputePipelineSpec, ResourceSpec};
use crate::synthesizer::emitter::WgslEmitter;
use crate::synthesizer::error::SynthesizerError;
use crate::synthesizer::pipeline::SynthesizedPipeline;
use crate::synthesizer::resource::ResourceSynthesizer;

/// Synthesizes compute pipelines into complete WGSL compute shaders and layout bindings.
pub struct ComputeSynthesizer;

impl ComputeSynthesizer {
    pub fn synthesize(
        pipeline: &ComputePipelineSpec,
        resources: &[ResourceSpec],
    ) -> Result<SynthesizedPipeline, SynthesizerError> {
        let mut emitter = WgslEmitter::new();
        let mut bindings = Vec::new();
        let mut vertex_layouts = Vec::new();
        let mut binding_index = 0u32;
        let mut location_index = 0u32;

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
                false,
                &mut bindings,
                &mut vertex_layouts,
            );
        }

        let [wx, wy, wz] = pipeline.workgroup_size;
        let workgroup_attr = format!("compute @workgroup_size({}, {}, {})", wx, wy, wz);

        emitter.emit_function(
            &[&workgroup_attr],
            "cs_main",
            &[
                ("@builtin(global_invocation_id) global_id", "vec3<u32>"),
                ("@builtin(local_invocation_id) local_id", "vec3<u32>"),
                ("@builtin(workgroup_id) workgroup_id", "vec3<u32>"),
            ],
            None,
            pipeline.compute_code.trim(),
        );

        Ok(SynthesizedPipeline {
            name: Arc::clone(&pipeline.name),
            wgsl_source: emitter.finish(),
            bindings,
            vertex_layouts: Vec::new(),
        })
    }
}
