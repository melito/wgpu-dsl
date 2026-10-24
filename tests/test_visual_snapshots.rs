use snaptest_core::{calculate_sha256, compare_rgba_images, DiffOptions};
use image::RgbaImage;
use std::fs;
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
    let (pixels_frame1, profile1) = engine.render_to_image_with_profile(&scene, &pass, width, height).await.unwrap();
    let hash1 = calculate_sha256(&pixels_frame1);
    println!("Baseline Frame Snapshot SHA-256: {} (Rendered in {:?})", hash1, profile1.total_duration);
    assert!(!hash1.is_empty());

    let img1 = RgbaImage::from_raw(width, height, pixels_frame1.clone()).expect("Failed to create RgbaImage from raw frame 1");
    img1.save("snapshot_baseline.png").expect("Failed to save baseline snapshot");
    println!("Saved baseline snapshot to: snapshot_baseline.png");

    // 2. Render second identical frame and verify 0 pixel diff via snaptest-core
    let (pixels_frame2, _profile2) = engine.render_to_image_with_profile(&scene, &pass, width, height).await.unwrap();
    let hash2 = calculate_sha256(&pixels_frame2);
    assert_eq!(hash1, hash2, "Identical scenes must produce identical snapshot hashes");

    let img2 = RgbaImage::from_raw(width, height, pixels_frame2).expect("Failed to create RgbaImage from raw frame 2");
    let diff = compare_rgba_images(&img1, &img2, Some(DiffOptions::default()), hash2.clone(), Some(hash1.clone())).unwrap();
    assert!(diff.is_match, "Identical frame comparison must be a match");
    assert_eq!(diff.mismatch_pixels, 0, "Identical frame comparison must have 0 mismatch pixels");
    assert_eq!(diff.mismatch_percentage, 0.0, "Identical frame mismatch percentage must be 0.0%");

    // 3. Mutate scene uniform and verify snaptest detects the visual delta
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
    let hash_mutated = calculate_sha256(&pixels_mutated);
    assert_ne!(hash1, hash_mutated, "Mutated scene must produce a different snapshot hash");

    let img_mutated = RgbaImage::from_raw(width, height, pixels_mutated).expect("Failed to create RgbaImage from mutated frame");
    img_mutated.save("snapshot_mutated.png").expect("Failed to save mutated snapshot");
    println!("Saved mutated snapshot to: snapshot_mutated.png");

    let mutated_diff = compare_rgba_images(&img1, &img_mutated, Some(DiffOptions::default()), hash_mutated, Some(hash1)).unwrap();
    println!(
        "Mutated Visual Diff: {} pixels different ({:.2}%)",
        mutated_diff.mismatch_pixels,
        mutated_diff.mismatch_percentage
    );
    assert!(!mutated_diff.is_match, "Mutated snapshot must not match original");
    assert!(mutated_diff.mismatch_pixels > 0, "Visual diff must detect modified opacity");

    if let Some(diff_bytes) = &mutated_diff.diff_png_bytes {
        fs::write("snapshot_diff_overlay.png", diff_bytes).expect("Failed to save diff overlay PNG");
        println!("Saved visual diff overlay to: snapshot_diff_overlay.png (divergent pixels highlighted in neon magenta #ff007f)");
    }

    println!("Snaptest visual snapshot & regression verification passed successfully!");
}
