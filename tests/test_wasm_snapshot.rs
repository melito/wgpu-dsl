#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::*;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test_configure!(run_in_browser);

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
async fn test_wasm_scene_and_synthesizer_snapshot() {
    use snaptest_core::calculate_sha256;
    use wgpu_dsl::prelude::*;

    #[repr(C)]
    #[derive(Copy, Clone, GpuData)]
    struct WasmVertex {
        pos: [f32; 2],
        uv: [f32; 2],
    }

    let mut scene = SceneBuilder::new("wasm_scene");
    let mesh = scene.vertex_buffer("v_mesh", &[WasmVertex { pos: [0.0, 0.0], uv: [0.5, 0.5] }]);
    let _pipeline = scene.pipeline("wasm_pipe")
        .bind_buffer(&mesh)
        .vertex("out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);")
        .fragment("return vec4<f32>(1.0, 0.5, 0.2, 1.0);")
        .finish();

    let synthesized = wgpu_dsl::PipelineSynthesizer::synthesize(&scene.spec.pipelines[0], &scene.spec.resources).unwrap();
    let hash = calculate_sha256(synthesized.wgsl_source.as_bytes());
    assert!(!hash.is_empty());
    assert!(synthesized.wgsl_source.contains("struct VertexInput"));
    assert!(synthesized.wgsl_source.contains("fn vs_main"));
}
