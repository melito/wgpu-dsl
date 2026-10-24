use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct TexturedVertex {
    pos: [f32; 2],
    uv: [f32; 2],
}

#[tokio::test]
async fn test_textured_quad_and_sampling() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("textured_quad_scene");

    // 2x2 test texture:
    // [0, 0] = Red (255, 0, 0, 255)
    // [1, 0] = Green (0, 255, 0, 255)
    // [0, 1] = Blue (0, 0, 255, 255)
    // [1, 1] = Yellow (255, 255, 0, 255)
    #[rustfmt::skip]
    let checker_rgba: [u8; 16] = [
        255, 0,   0,   255,   0,   255, 0,   255,
        0,   0,   255, 255,   255, 255, 0,   255,
    ];

    let texture = scene.texture_2d("t_diffuse", 2, 2, &checker_rgba);
    let sampler = scene.sampler_nearest("s_diffuse");

    let quad_vertices = [
        TexturedVertex { pos: [-1.0,  1.0], uv: [0.0, 0.0] }, // Top-Left: Red
        TexturedVertex { pos: [-1.0, -1.0], uv: [0.0, 1.0] }, // Bottom-Left: Blue
        TexturedVertex { pos: [ 1.0, -1.0], uv: [1.0, 1.0] }, // Bottom-Right: Yellow
        TexturedVertex { pos: [ 1.0,  1.0], uv: [1.0, 0.0] }, // Top-Right: Green
    ];
    let quad_mesh = scene.vertex_buffer("quad_mesh", &quad_vertices);

    let quad_indices: [u16; 6] = [0, 1, 2, 2, 3, 0];
    let index_buf = scene.index_buffer_u16("quad_indices", &quad_indices);

    let textured_pipeline = scene.pipeline("textured_quad_pipeline")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .bind_buffer(&quad_mesh)
        .bind_texture(&texture)
        .bind_sampler(&sampler)
        .vertex(r#"
            out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
            out.uv = in.uv;
        "#)
        .fragment(r#"
            return textureSample(t_diffuse, s_diffuse, in.uv);
        "#)
        .finish();

    let pass = scene.pass("textured_pass")
        .clear(Color::BLACK)
        .draw_indexed(&textured_pipeline, &quad_mesh, &index_buf)
        .finish();

    let extent = Extent2D::new(64, 64);
    let (pixels, profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    println!("Textured Profile: {}", profile.summary());
    assert_eq!(profile.vertex_count, 6);
    assert_eq!(profile.draw_call_count, 1);

    // Top-Left quadrant sample (x=16, y=16) -> Red
    let tl_idx = ((16 * extent.width + 16) * 4) as usize;
    assert!(pixels[tl_idx] > 200, "Top-Left quadrant must be Red");

    // Top-Right quadrant sample (x=48, y=16) -> Green
    let tr_idx = ((16 * extent.width + 48) * 4) as usize;
    assert!(pixels[tr_idx + 1] > 200, "Top-Right quadrant must be Green");

    // Bottom-Left quadrant sample (x=16, y=48) -> Blue
    let bl_idx = ((48 * extent.width + 16) * 4) as usize;
    assert!(pixels[bl_idx + 2] > 200, "Bottom-Left quadrant must be Blue");

    // Bottom-Right quadrant sample (x=48, y=48) -> Yellow (Red + Green)
    let br_idx = ((48 * extent.width + 48) * 4) as usize;
    assert!(pixels[br_idx] > 200 && pixels[br_idx + 1] > 200, "Bottom-Right quadrant must be Yellow");

    println!("Successfully rendered textured mesh with sampled 2D texture and sampler!");
}
