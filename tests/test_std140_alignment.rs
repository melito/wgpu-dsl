use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct CorrectComplexUniform {
    transform: [f32; 16], // 64 bytes, align 16 (offsets 0..64)
    light_pos: [f32; 3],  // 12 bytes, align 16 (offsets 64..76)
    _pad0: f32,           // 4 bytes, align 4  (offsets 76..80)
    color: [f32; 4],      // 16 bytes, align 16 (offsets 80..96)
    intensity: f32,       // 4 bytes, align 4 (offsets 96..100)
    _pad1: f32,           // 4 bytes, align 4 (offsets 100..104)
    _pad2: f32,           // 4 bytes, align 4 (offsets 104..108)
    _pad3: f32,           // 4 bytes, align 4 (offsets 108..112)
}

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct BadUnalignedUniform {
    intensity: f32,       // 4 bytes in Rust (offset 0)
    light_pos: [f32; 3],  // Rust puts this at offset 4 (size 12 -> total 16).
                          // BUT WGSL std140 requires light_pos (vec3) to start at offset 16 (12 bytes padding)!
                          // Total std140 size = 32 bytes.
}

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct SimpleUniform {
    scale: f32,
}

#[tokio::test]
async fn test_std140_layout_computation_and_safety() {
    // 1. Validate CorrectComplexUniform layout
    let layout = CorrectComplexUniform::std140_layout();
    println!("{}", layout.format_table("CorrectComplexUniform"));

    assert_eq!(layout.total_size, 112);
    assert_eq!(layout.struct_alignment, 16);
    assert_eq!(layout.fields.len(), 8);

    // Verify field offsets match std140
    assert_eq!(layout.fields[0].name, "transform");
    assert_eq!(layout.fields[0].offset, 0);
    assert_eq!(layout.fields[0].align, 16);

    assert_eq!(layout.fields[1].name, "light_pos");
    assert_eq!(layout.fields[1].offset, 64);
    assert_eq!(layout.fields[1].align, 16);

    assert_eq!(layout.fields[2].name, "_pad0");
    assert_eq!(layout.fields[2].offset, 76);
    assert_eq!(layout.fields[2].align, 4);

    assert_eq!(layout.fields[3].name, "color");
    assert_eq!(layout.fields[3].offset, 80);
    assert_eq!(layout.fields[3].align, 16);

    assert_eq!(layout.fields[4].name, "intensity");
    assert_eq!(layout.fields[4].offset, 96);
    assert_eq!(layout.fields[4].align, 4);

    assert_eq!(layout.fields[5].name, "_pad1");
    assert_eq!(layout.fields[5].offset, 100);
    assert_eq!(layout.fields[5].align, 4);

    // Validate std140 against Rust struct size
    assert!(CorrectComplexUniform::validate_std140::<CorrectComplexUniform>().is_ok());

    // 2. Test Detection of Size and Alignment Discrepancy on BadUnalignedUniform
    let bad_layout = BadUnalignedUniform::std140_layout();
    println!("{}", bad_layout.format_table("BadUnalignedUniform"));
    assert_eq!(bad_layout.total_size, 32); // std140 requires 32 bytes

    let err = BadUnalignedUniform::validate_std140::<BadUnalignedUniform>().unwrap_err();
    println!("Safely detected mismatch: {}", err);
    match err {
        Std140Error::SizeMismatch { rust_size, std140_size, padding_needed, .. } => {
            assert_eq!(rust_size, 16);
            assert_eq!(std140_size, 32);
            assert_eq!(padding_needed, 16);
        }
        _ => panic!("Expected SizeMismatch error"),
    }

    // 3. Test SimpleUniform with single f32 (requires 16-byte buffer minimum in WebGPU)
    let simple_layout = SimpleUniform::std140_layout();
    assert_eq!(simple_layout.total_size, 16); // padded from 4 to 16
    assert_eq!(simple_layout.fields[0].offset, 0);

    // 4. Render on hardware using CorrectComplexUniform in shader
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("std140_scene");

    let uniform_data = CorrectComplexUniform {
        transform: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
        light_pos: [0.0, 1.0, 0.0],
        _pad0: 0.0,
        color: [1.0, 0.5, 0.0, 1.0], // Orange
        intensity: 2.0,
        _pad1: 0.0,
        _pad2: 0.0,
        _pad3: 0.0,
    };

    let u_handle = scene.uniform("u_complex", &uniform_data);

    let pipeline = scene.pipeline("std140_pipeline")
        .topology(Topology::TriangleList)
        .bind(&u_handle)
        .vertex(r#"
            var positions = array<vec2<f32>, 3>(
                vec2<f32>(-1.0, -1.0),
                vec2<f32>( 3.0, -1.0),
                vec2<f32>(-1.0,  3.0)
            );
            out.clip_pos = u_complex.transform * vec4<f32>(positions[in.vertex_index], 0.0, 1.0);
        "#)
        .fragment(r#"
            return u_complex.color * (u_complex.intensity / 2.0);
        "#)
        .finish();

    let pass = scene.pass("std140_pass")
        .clear(Color::BLACK)
        .draw_procedural(&pipeline, 3)
        .finish();

    let extent = Extent2D::new(32, 32);
    let (pixels, profile) = engine.render_to_image_with_profile(&scene, &pass, extent.width, extent.height).await.unwrap();

    println!("std140 Render Profile: {}", profile.summary());

    // Center pixel (16, 16) is Orange (R=255, G=128, B=0)
    let center_idx = ((16 * extent.width + 16) * 4) as usize;
    assert_eq!(pixels[center_idx], 255);
    assert!((pixels[center_idx + 1] as i32 - 127).abs() <= 1);
    assert_eq!(pixels[center_idx + 2], 0);
    assert_eq!(pixels[center_idx + 3], 255);

    println!("Successfully verified WGSL std140 Struct Alignment & Padding Safety!");
}
