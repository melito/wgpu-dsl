use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 3],
}

#[tokio::test]
async fn test_indexed_quad_render() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("indexed_quad_scene");

    // 4 shared vertices of a square quad
    let vertices = [
        Vertex { pos: [-0.6, 0.6], color: [1.0, 1.0, 0.0] },  // 0: Top-Left (Yellow)
        Vertex { pos: [-0.6, -0.6], color: [1.0, 1.0, 0.0] }, // 1: Bottom-Left (Yellow)
        Vertex { pos: [0.6, -0.6], color: [1.0, 1.0, 0.0] },  // 2: Bottom-Right (Yellow)
        Vertex { pos: [0.6, 0.6], color: [1.0, 1.0, 0.0] },   // 3: Top-Right (Yellow)
    ];
    let quad_mesh = scene.vertex_buffer("quad_mesh", &vertices);

    // 6 indices forming 2 triangles: [0, 1, 2] and [2, 3, 0]
    let indices: [u16; 6] = [0, 1, 2, 2, 3, 0];
    let index_buf = scene.index_buffer_u16("quad_indices", &indices);

    let pipeline = scene.pipeline("draw_quad")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .bind_buffer(&quad_mesh)
        .vertex("out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);")
        .fragment("return vec4<f32>(in.color, 1.0);")
        .finish();

    let pass = scene.pass("quad_pass")
        .clear(Color::BLACK)
        .draw_indexed(&pipeline, &quad_mesh, &index_buf)
        .finish();

    let extent = Extent2D::new(64, 64);
    let (pixels, profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    println!("Indexed Render Profile: {}", profile.summary());
    assert_eq!(profile.vertex_count, 6); // 6 indices drawn
    assert_eq!(profile.draw_call_count, 1);

    // Center pixel (32, 32) is Yellow (R=255, G=255, B=0)
    let center_idx = ((32 * extent.width + 32) * 4) as usize;
    let (r, g, b, a) = (pixels[center_idx], pixels[center_idx + 1], pixels[center_idx + 2], pixels[center_idx + 3]);
    assert_eq!(r, 255, "Red channel must be 255");
    assert_eq!(g, 255, "Green channel must be 255");
    assert_eq!(b, 0, "Blue channel must be 0");
    assert_eq!(a, 255, "Alpha channel must be 255");

    // Outside corner pixel (2, 2) is background Black
    let corner_idx = ((2 * extent.width + 2) * 4) as usize;
    assert_eq!(pixels[corner_idx], 0);
    assert_eq!(pixels[corner_idx + 1], 0);
    assert_eq!(pixels[corner_idx + 2], 0);

    println!("Successfully rendered indexed quad with 4 shared vertices and 6 indices!");
}
