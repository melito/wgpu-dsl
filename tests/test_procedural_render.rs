use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct GradientUniform {
    color_a: [f32; 4],
    color_b: [f32; 4],
}

#[tokio::test]
async fn test_fullscreen_procedural_triangle_render() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("procedural_fullscreen_scene");

    let colors = scene.uniform(
        "colors",
        &GradientUniform {
            color_a: [1.0, 0.0, 0.0, 1.0], // Red
            color_b: [0.0, 0.0, 1.0, 1.0], // Blue
        },
    );

    // Procedural Full-Screen Triangle: generated purely using @builtin(vertex_index)
    let fullscreen_pipeline = scene.pipeline("fullscreen_gradient")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .bind(&colors)
        .vertex(r#"
            // Generate full-screen triangle covering [-1, 1] clip space
            let x = f32((in.vertex_index << 1u) & 2u);
            let y = f32(in.vertex_index & 2u);
            out.clip_pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
        "#)
        .fragment(r#"
            let uv = in.clip_pos.xy / 64.0;
            return mix(colors.color_a, colors.color_b, uv.x);
        "#)
        .finish();

    let pass = scene.pass("fullscreen_pass")
        .clear(Color::BLACK)
        .draw_procedural(&fullscreen_pipeline, 3)
        .finish();

    let extent = Extent2D::new(64, 64);
    let (pixels, profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    println!("Procedural Profile: {}", profile.summary());
    assert_eq!(profile.vertex_count, 3);
    assert_eq!(profile.draw_call_count, 1);

    // Left edge (x=0) should be mostly Red
    let left_idx = (32 * extent.width * 4) as usize;
    assert!(pixels[left_idx] > 200, "Left edge must be red");

    // Right edge (x=63) should be mostly Blue
    let right_idx = ((32 * extent.width + 63) * 4) as usize;
    assert!(pixels[right_idx + 2] > 200, "Right edge must be blue");

    println!("Successfully rendered procedural full-screen triangle without vertex buffers!");
}
