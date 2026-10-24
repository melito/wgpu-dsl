use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct MeshVertex {
    pos: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct InstanceData {
    offset: [f32; 2],
    color: [f32; 3],
}

#[tokio::test]
async fn test_multi_buffer_hardware_instancing() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("instancing_scene");

    // Slot 0: Unit Quad Vertex Mesh (StepMode::Vertex)
    let quad_vertices = [
        MeshVertex { pos: [-0.05, -0.05] },
        MeshVertex { pos: [ 0.05, -0.05] },
        MeshVertex { pos: [ 0.05,  0.05] },
        MeshVertex { pos: [-0.05,  0.05] },
    ];
    let quad_indices: [u16; 6] = [0, 1, 2, 0, 2, 3];

    let mesh_buf = scene.vertex_buffer("quad_mesh", &quad_vertices);
    let index_buf = scene.index_buffer_u16("quad_indices", &quad_indices);

    // Slot 1: 100 Instances in a 10x10 grid (StepMode::Instance)
    let mut instances = Vec::new();
    for y in 0..10 {
        for x in 0..10 {
            let offset_x = -0.9 + (x as f32) * 0.2;
            let offset_y = -0.9 + (y as f32) * 0.2;
            let r = (x as f32) / 10.0;
            let g = (y as f32) / 10.0;
            let b = 1.0 - r;
            instances.push(InstanceData {
                offset: [offset_x, offset_y],
                color: [r, g, b],
            });
        }
    }
    let instance_count = instances.len() as u32;
    let inst_buf = scene.instance_buffer("instance_stream", &instances);

    // Pipeline binding BOTH Slot 0 (Mesh) and Slot 1 (Instance Stream)
    let instanced_pipeline = scene.pipeline("instanced_quad_pipeline")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .bind_buffer(&mesh_buf)
        .bind_buffer(&inst_buf)
        .vertex(r#"
            out.clip_pos = vec4<f32>(in.pos + in.offset, 0.0, 1.0);
        "#)
        .fragment(r#"
            return vec4<f32>(in.color, 1.0);
        "#)
        .finish();

    let pass = scene.pass("instanced_pass")
        .clear(Color::BLACK)
        .draw_indexed_instanced(&instanced_pipeline, &mesh_buf, &index_buf, instance_count)
        .finish();

    let extent = Extent2D::new(128, 128);
    let (pixels, profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    println!("Instanced Profile: {}", profile.summary());
    assert_eq!(profile.draw_call_count, 1);
    assert_eq!(profile.vertex_count, 6 * 100); // 6 indices * 100 instances = 600 vertices processed

    // Center pixel of the first instance at (x=0, y=0) which is at normalized device coord (-0.9, -0.9)
    // In raster image (128x128), (-0.9, -0.9) corresponds to ~(6, 121) in screen coords
    // Let's verify that the output has non-black rendered pixels
    let non_black_pixels = pixels.chunks(4).filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
    assert!(non_black_pixels > 0, "Instanced draw must produce visible rendered fragments");

    println!("Successfully verified multi-buffer hardware instancing (100 instances in 1 draw call)!");
}
