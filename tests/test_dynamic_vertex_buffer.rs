use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 3],
}

#[tokio::test]
async fn test_dynamic_vertex_buffer_updates_across_frames() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("dynamic_geometry_scene");

    // Frame 1 Geometry: Red Triangle on the left (-0.5)
    let initial_vertices = [
        Vertex { pos: [-0.5, 0.5], color: [1.0, 0.0, 0.0] },
        Vertex { pos: [-0.8, -0.5], color: [1.0, 0.0, 0.0] },
        Vertex { pos: [-0.2, -0.5], color: [1.0, 0.0, 0.0] },
    ];
    let mut dynamic_mesh = scene.vertex_buffer("dynamic_mesh", &initial_vertices);

    let pipeline = scene.pipeline("draw_dynamic")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .bind_buffer(&dynamic_mesh)
        .vertex("out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);")
        .fragment("return vec4<f32>(in.color, 1.0);")
        .finish();

    let pass = scene.pass("main_pass")
        .clear(Color::BLACK)
        .draw(&pipeline)
        .finish();

    let extent = Extent2D::new(64, 64);

    // Frame 1 Render: Left area is RED, Right area is BLACK
    let (pixels_f1, _) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    // Left center (16, 32) should be Red
    let left_idx = ((32 * extent.width + 16) * 4) as usize;
    assert_eq!(pixels_f1[left_idx], 255, "Frame 1: Left area should be RED");
    assert_eq!(pixels_f1[left_idx + 1], 0);

    // Right center (48, 32) should be Black
    let right_idx = ((32 * extent.width + 48) * 4) as usize;
    assert_eq!(pixels_f1[right_idx], 0, "Frame 1: Right area should be BLACK");

    // Frame 2: Dynamically shift vertices to the right (+0.5) and change color to BLUE
    let shifted_vertices = [
        Vertex { pos: [0.5, 0.5], color: [0.0, 0.0, 1.0] },
        Vertex { pos: [0.2, -0.5], color: [0.0, 0.0, 1.0] },
        Vertex { pos: [0.8, -0.5], color: [0.0, 0.0, 1.0] },
    ];
    scene.update_vertex_buffer(&mut dynamic_mesh, &shifted_vertices);

    // Frame 2 Render: Left area becomes BLACK, Right area becomes BLUE!
    let (pixels_f2, _) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    // Left center should now be Black
    assert_eq!(pixels_f2[left_idx], 0, "Frame 2: Left area should now be BLACK");
    assert_eq!(pixels_f2[left_idx + 2], 0);

    // Right center should now be Blue
    assert_eq!(pixels_f2[right_idx], 0, "Frame 2: Right area should have 0 Red");
    assert_eq!(pixels_f2[right_idx + 2], 255, "Frame 2: Right area should now be BLUE");

    println!("Successfully verified dynamic vertex buffer update across frames!");
}
