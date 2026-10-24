use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct CameraUniform {
    zoom: f32,
}

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 3],
}

#[tokio::test]
async fn test_gpu_discovery_and_declarative_render() {
    let adapters = GpuEngine::list_adapters();
    assert!(!adapters.is_empty(), "At least one GPU/software adapter must be detected");

    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let active_info = engine.adapter_info();
    println!("Selected active GPU: {} ({})", active_info.name, active_info.backend);

    let mut scene = SceneBuilder::new("multi_layer_scene");

    let camera = scene.uniform("camera", &CameraUniform { zoom: 1.0 });

    let red_triangle_vertices = [
        Vertex { pos: [0.0, 0.8], color: [1.0, 0.0, 0.0] },
        Vertex { pos: [-0.8, -0.8], color: [1.0, 0.0, 0.0] },
        Vertex { pos: [0.8, -0.8], color: [1.0, 0.0, 0.0] },
    ];
    let red_mesh = scene.vertex_buffer("red_mesh", &red_triangle_vertices);

    let green_triangle_vertices = [
        Vertex { pos: [0.0, 0.3], color: [0.0, 1.0, 0.0] },
        Vertex { pos: [-0.3, -0.3], color: [0.0, 1.0, 0.0] },
        Vertex { pos: [0.3, -0.3], color: [0.0, 1.0, 0.0] },
    ];
    let green_mesh = scene.vertex_buffer("green_mesh", &green_triangle_vertices);

    let red_pipeline = scene.pipeline("draw_red")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .bind(&camera)
        .bind_buffer(&red_mesh)
        .vertex("out.clip_pos = vec4<f32>(in.pos * camera.zoom, 0.0, 1.0);")
        .fragment("return vec4<f32>(in.color, 1.0);")
        .finish();

    let green_pipeline = scene.pipeline("draw_green")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .bind(&camera)
        .bind_buffer(&green_mesh)
        .vertex("out.clip_pos = vec4<f32>(in.pos * camera.zoom, 0.0, 1.0);")
        .fragment("return vec4<f32>(in.color, 1.0);")
        .finish();

    let pass = scene.pass("composite_pass")
        .clear(Color::BLACK)
        .draw(&red_pipeline)
        .draw(&green_pipeline)
        .finish();

    let extent = Extent2D::new(64, 64);

    // Frame 1: Cold start (includes initial WGSL synthesis & driver shader compilation)
    let (_, cold_profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.expect("Failed to render pass");
    println!("\n[Frame 1 - Cold Start (with JIT Driver Shader Compilation)]");
    println!("  Summary: {}", cold_profile.summary());

    // Frame 2: Warm execution (zero locks, zero driver allocation)
    let (pixels, warm_profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.expect("Failed to render pass");
    println!("\n[Frame 2 - Warm Execution (Zero-Lock Pool)]");
    println!("  Summary: {}", warm_profile.summary());
    println!("{:#?}", warm_profile);

    assert_eq!(pixels.len(), extent.total_bytes_rgba8());
    assert_eq!(warm_profile.draw_call_count, 2);
    assert_eq!(warm_profile.vertex_count, 6);

    // Center pixel (32, 32) is green
    let center_idx = ((32 * extent.width + 32) * 4) as usize;
    let (r, g, b, a) = (pixels[center_idx], pixels[center_idx + 1], pixels[center_idx + 2], pixels[center_idx + 3]);
    assert_eq!(r, 0);
    assert_eq!(g, 255);
    assert_eq!(b, 0);
    assert_eq!(a, 255);

    // Save snapshot
    let img: image::RgbaImage = image::ImageBuffer::from_raw(extent.width, extent.height, pixels).unwrap();
    img.save("test_composite_snapshot.png").unwrap();
    println!("\nSuccessfully saved composite test snapshot to test_composite_snapshot.png");
}
