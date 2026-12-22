use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, GpuData)]
struct Pos3 {
    pos: [f32; 3],
}

fn quad_cw(min_x: f32, max_x: f32, min_y: f32, max_y: f32, z: f32) -> [Pos3; 6] {
    // Clockwise in NDC (+Y up) => back-facing (wgpu front_face is CCW)
    [
        Pos3 { pos: [min_x, min_y, z] },
        Pos3 { pos: [min_x, max_y, z] },
        Pos3 { pos: [max_x, max_y, z] },
        Pos3 { pos: [min_x, min_y, z] },
        Pos3 { pos: [max_x, max_y, z] },
        Pos3 { pos: [max_x, min_y, z] },
    ]
}

fn quad_ccw(min_x: f32, max_x: f32, min_y: f32, max_y: f32, z: f32) -> [Pos3; 6] {
    // Counter-clockwise in NDC (+Y up) => front-facing
    [
        Pos3 { pos: [min_x, min_y, z] },
        Pos3 { pos: [max_x, min_y, z] },
        Pos3 { pos: [max_x, max_y, z] },
        Pos3 { pos: [min_x, min_y, z] },
        Pos3 { pos: [max_x, max_y, z] },
        Pos3 { pos: [min_x, max_y, z] },
    ]
}

#[tokio::test]
async fn test_two_sided_stencil_wrap_and_hollow_cancellation() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    let mut scene = SceneBuilder::new("stencil_section_cap_test");

    // Outer backface quad [-0.8, 0.8] -> increments stencil (0 -> 1)
    // Inner frontface quad [-0.35, 0.35] -> decrements stencil (1 -> 0)
    // Resulting stencil: 0 outside, 1 in the hollow ring rim, 0 inside the inner hole!
    let mut stencil_verts = Vec::new();
    stencil_verts.extend_from_slice(&quad_cw(-0.8, 0.8, -0.8, 0.8, 0.5));
    stencil_verts.extend_from_slice(&quad_ccw(-0.35, 0.35, -0.35, 0.35, 0.4));
    let stencil_vb = scene.vertex_buffer("stencil_vb", &stencil_verts);

    let full_quad = quad_ccw(-1.0, 1.0, -1.0, 1.0, 0.2);
    let cap_vb = scene.vertex_buffer("cap_vb", &full_quad);

    let stencil_count_pipe = scene
        .pipeline("stencil_count")
        .topology(Topology::TriangleList)
        .color_writes(false)
        .depth_stencil(DepthFormat::Depth24PlusStencil8, CompareFunction::Always, false)
        .stencil(StencilSpec {
            front: StencilFaceSpec::new(
                CompareFunction::Always,
                StencilOperation::Keep,
                StencilOperation::Keep,
                StencilOperation::DecrementWrap,
            ),
            back: StencilFaceSpec::new(
                CompareFunction::Always,
                StencilOperation::Keep,
                StencilOperation::Keep,
                StencilOperation::IncrementWrap,
            ),
            read_mask: 0xFF,
            write_mask: 0xFF,
        })
        .bind_buffer(&stencil_vb)
        .vertex("out.clip_pos = vec4<f32>(in.pos, 1.0);")
        .fragment("return vec4<f32>(1.0, 0.0, 0.0, 1.0);")
        .finish();

    let cap_pipe = scene
        .pipeline("stencil_cap")
        .topology(Topology::TriangleList)
        .blend(BlendMode::Replace)
        .depth_stencil(DepthFormat::Depth24PlusStencil8, CompareFunction::Less, true)
        .stencil(StencilSpec {
            front: StencilFaceSpec::new(
                CompareFunction::NotEqual,
                StencilOperation::Keep,
                StencilOperation::Keep,
                StencilOperation::Zero,
            ),
            back: StencilFaceSpec::IGNORE,
            read_mask: 0xFF,
            write_mask: 0xFF,
        })
        .bind_buffer(&cap_vb)
        .vertex("out.clip_pos = vec4<f32>(in.pos, 1.0);")
        .fragment("return vec4<f32>(0.0, 1.0, 0.0, 1.0);")
        .finish();

    let pass = scene
        .pass("stencil_pass")
        .clear(Color::BLACK)
        .depth_stencil_attachment(DepthFormat::Depth24PlusStencil8, 1.0, 0)
        .draw_buffer(&stencil_count_pipe, &stencil_vb)
        .draw(
            DrawCallSpec::new(&cap_pipe.name)
                .mesh(&cap_vb.name, cap_vb.vertex_count)
                .stencil_reference(0),
        )
        .finish();

    let extent = Extent2D::new(64, 64);
    let (pixels, _) = engine
        .render_to_image_with_profile(&scene, &pass, extent.width, extent.height)
        .await
        .unwrap();

    let px = |x: u32, y: u32| -> [u8; 4] {
        let idx = ((y * extent.width + x) * 4) as usize;
        [pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]]
    };

    // Outside corner (2, 2): black (stencil = 0)
    assert_eq!(px(2, 2), [0, 0, 0, 255], "Outside region must stay clear black");

    // Solid rim at x=12, y=32 (NDC x = -0.625, y = 0): green (stencil = 1 != 0)
    assert_eq!(px(12, 32), [0, 255, 0, 255], "Solid rim must be filled by stencil cap");

    // Hollow inner cavity center (32, 32) (NDC 0, 0): black (stencil = +1 - 1 = 0)
    assert_eq!(
        px(32, 32),
        [0, 0, 0, 255],
        "Hollow cavity center must cancel back to stencil 0 and stay un-capped"
    );
}
