use wgpu_dsl::*;

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, GpuData)]
struct SimulationParams {
    dt: f32,
    multiplier: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, GpuData)]
struct Particle {
    pos: [f32; 2],
    vel: [f32; 2],
}

#[tokio::test]
async fn test_declarative_compute_pipeline() {
    let mut engine = GpuEngine::new().await.expect("Failed to initialize GPU engine");
    println!("Active GPU for compute test: {}", engine.adapter_info().name);

    let mut scene = SceneBuilder::new("particle_simulation");

    let params = scene.uniform(
        "params",
        &SimulationParams {
            dt: 0.5,
            multiplier: 2.0,
        },
    );

    let count = 1024;
    let mut initial_particles = Vec::with_capacity(count);
    for i in 0..count {
        initial_particles.push(Particle {
            pos: [i as f32, (i * 2) as f32],
            vel: [1.0, 2.0],
        });
    }

    let particles = scene.storage_buffer("particles", &initial_particles);

    let sim_pipeline = scene.compute("update_particles")
        .workgroup_size(64, 1, 1)
        .bind(&params)
        .bind_storage(&particles)
        .compute(r#"
            let idx = global_id.x;
            if (idx < arrayLength(&particles)) {
                particles[idx].pos = particles[idx].pos + particles[idx].vel * params.dt * params.multiplier;
            }
        "#)
        .finish();

    let compute_pass = scene.compute_pass("step_simulation")
        .dispatch(&sim_pipeline, (count as u32) / 64, 1, 1)
        .finish();

    let profile = engine.execute_compute_pass_with_profile(&scene, &compute_pass).await.expect("Compute pass execution failed");

    println!("Compute Performance: {}", profile.summary());
    println!("{:#?}", profile);

    let computed_particles = engine.read_storage_buffer::<Particle>(&scene, &particles).await.expect("Storage buffer readback failed");

    assert_eq!(computed_particles.len(), count);

    for (i, p) in computed_particles.iter().enumerate() {
        let expected_x = (i as f32) + 1.0;
        let expected_y = ((i * 2) as f32) + 2.0;

        assert!((p.pos[0] - expected_x).abs() < 1e-4, "Mismatch at idx {} x: {} vs {}", i, p.pos[0], expected_x);
        assert!((p.pos[1] - expected_y).abs() < 1e-4, "Mismatch at idx {} y: {} vs {}", i, p.pos[1], expected_y);
    }

    println!("Successfully simulated and verified {} particles on GPU!", count);
}
