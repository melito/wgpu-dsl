use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct ParticleElement {
    pos: [f32; 2],    // offset 0, size 8
    _pad: [f32; 2],   // offset 8, size 8 -> pads to 16 bytes for vec4 color
    color: [f32; 4],  // offset 16, size 16
}

#[tokio::test]
async fn test_storage_buffer_in_graphics_render() {
    let layout = ParticleElement::std140_layout();
    println!("{}", layout.format_table("ParticleElement"));
    assert!(ParticleElement::validate_std140::<ParticleElement>().is_ok());

    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("storage_render_scene");

    // Create a storage buffer of 4 vertices forming a full quad
    let initial_elements = [
        ParticleElement { pos: [-0.8, -0.8], _pad: [0.0; 2], color: [1.0, 0.0, 0.0, 1.0] }, // Red
        ParticleElement { pos: [ 0.8, -0.8], _pad: [0.0; 2], color: [1.0, 0.0, 0.0, 1.0] }, // Red
        ParticleElement { pos: [-0.8,  0.8], _pad: [0.0; 2], color: [1.0, 0.0, 0.0, 1.0] }, // Red
        ParticleElement { pos: [ 0.8,  0.8], _pad: [0.0; 2], color: [1.0, 0.0, 0.0, 1.0] }, // Red
    ];
    let mut storage_handle = scene.storage_buffer("particles", &initial_elements);

    // Render pipeline binding the storage buffer directly to both vertex and fragment stages
    let pipeline = scene.pipeline("storage_render_pipeline")
        .topology(Topology::TriangleStrip)
        .bind_storage(&storage_handle)
        .vertex(r#"
            let elem = particles[in.vertex_index];
            out.clip_pos = vec4<f32>(elem.pos, 0.0, 1.0);
        "#)
        .fragment(r#"
            return particles[0].color;
        "#)
        .finish();

    let pass = scene.pass("storage_render_pass")
        .clear(Color::BLACK)
        .draw_procedural(&pipeline, 4)
        .finish();

    let extent = Extent2D::new(64, 64);

    // Frame 1: Initial storage buffer (Red color)
    let (pixels_f1, _) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();
    let center_idx = ((32 * extent.width + 32) * 4) as usize;
    let (r1, g1, b1, _) = (pixels_f1[center_idx], pixels_f1[center_idx + 1], pixels_f1[center_idx + 2], pixels_f1[center_idx + 3]);
    println!("Frame 1 center color: R={}, G={}, B={}", r1, g1, b1);
    assert_eq!(r1, 255, "Red must be 255 from particles[0].color");
    assert_eq!(g1, 0, "Green must be 0");
    assert_eq!(b1, 0, "Blue must be 0");

    // Frame 2: Dynamic CPU update to storage buffer (turn everything pure Cyan: [0, 1, 1, 1])
    let updated_elements = [
        ParticleElement { pos: [-0.8, -0.8], _pad: [0.0; 2], color: [0.0, 1.0, 1.0, 1.0] },
        ParticleElement { pos: [ 0.8, -0.8], _pad: [0.0; 2], color: [0.0, 1.0, 1.0, 1.0] },
        ParticleElement { pos: [-0.8,  0.8], _pad: [0.0; 2], color: [0.0, 1.0, 1.0, 1.0] },
        ParticleElement { pos: [ 0.8,  0.8], _pad: [0.0; 2], color: [0.0, 1.0, 1.0, 1.0] },
    ];
    scene.update_storage_buffer(&mut storage_handle, &updated_elements);

    let (pixels_f2, _) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();
    let (r2, g2, b2, _) = (pixels_f2[center_idx], pixels_f2[center_idx + 1], pixels_f2[center_idx + 2], pixels_f2[center_idx + 3]);
    println!("Frame 2 updated color: R={}, G={}, B={}", r2, g2, b2);
    assert_eq!(r2, 0, "Red must be 0 after update to pure cyan");
    assert_eq!(g2, 255, "Green must be 255 after update to pure cyan");
    assert_eq!(b2, 255, "Blue must be 255 after update to pure cyan");

    println!("Successfully verified storage buffer bindings and dynamic updates in graphics rendering!");
}
