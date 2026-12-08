use wgpu_dsl::prelude::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct UniformConfig {
    opacity: f32,
}

fn count_differing_pixels(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(pa, pb)| pa != pb)
        .count()
}

#[tokio::test]
async fn test_visual_snapshot_diff_and_fingerprinting() {
    let mut engine = GpuEngine::new().await.expect("GPU engine initialization failed");
    let mut scene = SceneBuilder::new("snapshot_scene");

    let uniforms = scene.uniform("u_config", &UniformConfig { opacity: 1.0 });

    let vertices = [
        Vertex { pos: [-0.6, -0.6], color: [1.0, 0.0, 0.0, 1.0] },
        Vertex { pos: [ 0.6, -0.6], color: [0.0, 1.0, 0.0, 1.0] },
        Vertex { pos: [ 0.0,  0.6], color: [0.0, 0.0, 1.0, 1.0] },
    ];
    let mesh = scene.vertex_buffer("v_mesh", &vertices);

    let pipeline = scene.pipeline("triangle_pipe")
        .bind(&uniforms)
        .bind_buffer(&mesh)
        .vertex(r#"
            out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
            out.color = in.color;
        "#)
        .fragment(r#"
            return in.color * u_config.opacity;
        "#)
        .finish();

    let pass = scene.pass("snapshot_pass")
        .clear(Color::rgba(0.05, 0.05, 0.05, 1.0))
        .draw((&pipeline, &mesh))
        .finish();

    let width = 256u32;
    let height = 256u32;

    // 1. Initial baseline snapshot render
    let (pixels_frame1, _profile1) = engine.render_to_image_with_profile(&scene, &pass, width, height).await.unwrap();
    assert_eq!(pixels_frame1.len(), (width * height * 4) as usize);

    // 2. Render second identical frame and verify 0 pixel diff
    let (pixels_frame2, _profile2) = engine.render_to_image_with_profile(&scene, &pass, width, height).await.unwrap();
    assert_eq!(
        count_differing_pixels(&pixels_frame1, &pixels_frame2),
        0,
        "Identical scenes must produce identical frames"
    );

    // 3. Mutate scene uniform and verify pixel delta is detected
    let mut scene_mutated = SceneBuilder::new("mutated_scene");
    let mutated_uniforms = scene_mutated.uniform("u_config", &UniformConfig { opacity: 0.4 });
    let mutated_mesh = scene_mutated.vertex_buffer("v_mesh", &vertices);

    let mutated_pipeline = scene_mutated.pipeline("triangle_pipe")
        .bind(&mutated_uniforms)
        .bind_buffer(&mutated_mesh)
        .vertex(r#"
            out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
            out.color = in.color;
        "#)
        .fragment(r#"
            return in.color * u_config.opacity;
        "#)
        .finish();

    let mutated_pass = scene_mutated.pass("snapshot_pass")
        .clear(Color::rgba(0.05, 0.05, 0.05, 1.0))
        .draw((&mutated_pipeline, &mutated_mesh))
        .finish();

    let (pixels_mutated, _profile3) = engine.render_to_image_with_profile(&scene_mutated, &mutated_pass, width, height).await.unwrap();
    assert!(
        count_differing_pixels(&pixels_frame1, &pixels_mutated) > 0,
        "Visual diff must detect modified opacity"
    );
}
