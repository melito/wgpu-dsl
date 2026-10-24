use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct Vertex3D {
    pos: [f32; 3], // x, y, z
    color: [f32; 3],
}

#[tokio::test]
async fn test_3d_depth_testing_and_occlusion() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("depth_test_scene");

    // Triangle 1: Near triangle (z = 0.2, Bright Green)
    let near_vertices = [
        Vertex3D { pos: [-0.6, -0.6, 0.2], color: [0.0, 1.0, 0.0] },
        Vertex3D { pos: [ 0.6, -0.6, 0.2], color: [0.0, 1.0, 0.0] },
        Vertex3D { pos: [ 0.0,  0.6, 0.2], color: [0.0, 1.0, 0.0] },
    ];
    let near_mesh = scene.vertex_buffer("near_mesh", &near_vertices);

    // Triangle 2: Far triangle (z = 0.8, Bright Red) - completely overlaps behind Triangle 1
    let far_vertices = [
        Vertex3D { pos: [-0.6, -0.6, 0.8], color: [1.0, 0.0, 0.0] },
        Vertex3D { pos: [ 0.6, -0.6, 0.8], color: [1.0, 0.0, 0.0] },
        Vertex3D { pos: [ 0.0,  0.6, 0.8], color: [1.0, 0.0, 0.0] },
    ];
    let far_mesh = scene.vertex_buffer("far_mesh", &far_vertices);

    let depth_pipeline = scene.pipeline("depth_tested_pipeline")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .depth_test(true)
        .bind_buffer(&near_mesh)
        .vertex("out.clip_pos = vec4<f32>(in.pos, 1.0);")
        .fragment("return vec4<f32>(in.color, 1.0);")
        .finish();

    // Render Near triangle FIRST, then Far triangle SECOND.
    // Without depth testing, Far triangle (Red) would overwrite Near triangle (Green).
    // With depth testing (Compare::Less), Far triangle (z=0.8) is rejected by Near triangle (z=0.2).
    let pass = scene.pass("depth_pass")
        .clear(Color::BLACK)
        .depth_attachment(DepthFormat::Depth32Float, 1.0)
        .draw_buffer(&depth_pipeline, &near_mesh)
        .draw_buffer(&depth_pipeline, &far_mesh)
        .finish();

    let extent = Extent2D::new(64, 64);
    let (pixels, profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    println!("Depth Profile: {}", profile.summary());
    assert_eq!(profile.vertex_count, 6);
    assert_eq!(profile.draw_call_count, 2);

    // Center pixel (32, 32) MUST BE GREEN (R=0, G=255, B=0), NOT Red!
    let center_idx = ((32 * extent.width + 32) * 4) as usize;
    let (r, g, b, a) = (pixels[center_idx], pixels[center_idx + 1], pixels[center_idx + 2], pixels[center_idx + 3]);
    assert_eq!(r, 0, "Red channel must be 0 because the far triangle was occluded");
    assert_eq!(g, 255, "Green channel must be 255 from the near front-facing triangle");
    assert_eq!(b, 0, "Blue channel must be 0");
    assert_eq!(a, 255, "Alpha channel must be 255");

    println!("Successfully verified 3D depth buffer testing and occlusion on hardware!");
}
