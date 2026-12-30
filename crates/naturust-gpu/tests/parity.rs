use naturust::{
    arm_swing, drive_from_poses, Condition, Drive, Options, Point, Points, Side, SwayModel,
    VertexMap, VertexMapOptions, Volume,
};
use naturust_gpu::{Backend, GpuBatch, GpuError, GpuVertexMap, ModelSpec};

fn bounce_sequence() -> (Vec<Drive>, Vec<f64>) {
    let phase = |i: usize| 2.0 * std::f64::consts::PI * 2.5 * i as f64 / 60.0;
    let (positions, rotations): (Vec<_>, Vec<_>) = (0..24)
        .map(|i| {
            let yaw = 0.14 * phase(i).sin();
            let roll = 0.06 * (2.0 * phase(i)).cos();
            let (cy, sy) = (yaw.cos(), yaw.sin());
            let (cr, sr) = (roll.cos(), roll.sin());
            // R_y(yaw) * R_z(roll)
            let rot = [
                [cy * cr, -cy * sr, sy],
                [sr, cr, 0.0],
                [-sy * cr, sy * sr, cy],
            ];
            (
                [
                    0.015 * phase(i).sin(),
                    1.19 + 0.045 * phase(i).cos(),
                    0.02 * (2.0 * phase(i)).sin(),
                ],
                rot,
            )
        })
        .unzip();
    let drives = drive_from_poses(&positions, &rotations, 60.0, true).unwrap();
    let arms: Vec<f64> = (0..24)
        .map(|i| {
            let deg = 28.0 * phase(i).sin();
            arm_swing(deg, -deg)
        })
        .collect();
    (drives, arms)
}

fn all_case_specs() -> Vec<ModelSpec> {
    let mut specs = Vec::new();
    for &volume in &Volume::ALL {
        for &condition in &Condition::ALL {
            for &side in &[Side::Left, Side::Right] {
                specs.push(ModelSpec::new(
                    volume,
                    condition,
                    Options {
                        side,
                        softness: 1.0,
                        damping: 1.0,
                    },
                ));
            }
        }
    }
    // Extra tuned cases (including 400_bra and 743.54)
    for (v, c, side, softness, damping) in [
        (Volume::Ml400, Condition::Bra, Side::Left, 1.5, 0.5),
        (Volume::Ml400, Condition::Bra, Side::Right, 1.8, 0.35),
        (Volume::Ml743_54, Condition::None, Side::Left, 1.7, 0.4),
        (Volume::Ml984_55, Condition::Bikini, Side::Right, 2.0, 0.25),
    ] {
        specs.push(ModelSpec::new(
            v,
            c,
            Options {
                side,
                softness,
                damping,
            },
        ));
    }
    specs
}

fn verify_backend_matches_cpu(backend: Backend, max_allowed_err_m: f64) {
    let specs = all_case_specs();
    let (drives_loop, arms_loop) = bounce_sequence();
    let dt = 1.0 / 60.0;

    let mut ref_models: Vec<SwayModel> = specs
        .iter()
        .map(|s| SwayModel::new(s.volume, s.condition, true, s.options).unwrap())
        .collect();

    let mut gpu = GpuBatch::new(backend, &specs, true).expect("init backend");
    let mut gpu_out = vec![Points::default(); specs.len()];
    let mut max_err = 0.0f64;

    for frame in 0..48 {
        // Test mid-motion tune() on frame 20 for a few models
        if frame == 20 {
            for &(idx, soft, damp) in &[(0, Some(1.4), Some(0.6)), (26, Some(1.6), Some(0.5))] {
                ref_models[idx].tune(soft, damp).unwrap();
                gpu.tune(idx, soft, damp).unwrap();
            }
        }
        // Test reset_all() on frame 35
        if frame == 35 {
            for m in &mut ref_models {
                m.reset();
            }
            gpu.reset_all().unwrap();
        }

        let frame_drives: Vec<Drive> = (0..specs.len())
            .map(|i| drives_loop[(frame + i) % drives_loop.len()])
            .collect();
        let frame_arms: Vec<f64> = (0..specs.len())
            .map(|i| arms_loop[(frame + i) % arms_loop.len()])
            .collect();

        gpu.step(dt, &frame_drives, &frame_arms, &mut gpu_out)
            .expect("gpu step");

        for (i, m) in ref_models.iter_mut().enumerate() {
            let expected = m.step(dt, &frame_drives[i], frame_arms[i]).unwrap();
            for p in Point::ALL {
                let a = expected[p];
                let b = gpu_out[i][p];
                for axis in 0..3 {
                    let err = (a[axis] - b[axis]).abs();
                    assert!(
                        err <= max_allowed_err_m,
                        "backend={backend:?} frame={frame} model={i} ({:?}/{:?}/{:?}) point={:?} axis={axis}: cpu={} gpu={} err={err}",
                        specs[i].volume,
                        specs[i].condition,
                        specs[i].options.side,
                        p,
                        a[axis],
                        b[axis]
                    );
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
        }
    }
    eprintln!(
        "[{backend:?} / {}] 76 models x 48 frames (all 36 cases + tuned + reset) max_err = {max_err:.3e} m ({:.3e} mm)",
        gpu.device_info().name,
        max_err * 1000.0
    );
}

fn verify_vertex_map_matches_cpu(backend: Backend, max_allowed_err_m: f64) {
    let mut model = SwayModel::new(
        Volume::Ml400,
        Condition::Bra,
        true,
        Options {
            side: Side::Left,
            softness: 1.3,
            damping: 0.7,
        },
    )
    .unwrap();
    let (drives, arms) = bounce_sequence();
    let mut disp = Points::default();
    for i in 0..15 {
        disp = model.step(1.0 / 60.0, &drives[i], arms[i]).unwrap();
    }
    let rest = *model.rest();
    let tip = rest[Point::N3];

    // Generate 2,048 vertices spanning near and far from the 19 surface points.
    let vertices: Vec<[f64; 3]> = (0..2048)
        .map(|i| {
            let p = rest.as_array()[i % 19];
            let s = (i as f64 / 2048.0 - 0.5) * 0.08;
            let t = ((i * 37 % 2048) as f64 / 2048.0 - 0.5) * 0.08;
            [p[0] + s, p[1] + t, p[2] + 0.5 * s]
        })
        .collect();

    let vmap = VertexMap::new(
        &vertices,
        tip,
        &rest,
        VertexMapOptions {
            size: 1.08,
            spread: 0.022,
            reach: 0.05,
        },
    )
    .unwrap();

    let yaw = 0.35f64;
    let rot = [
        [yaw.cos(), 0.0, yaw.sin()],
        [0.0, 1.0, 0.0],
        [-yaw.sin(), 0.0, yaw.cos()],
    ];

    let mut cpu_out = vec![[0.0; 3]; vertices.len()];
    let mut gpu_out = vec![[0.0; 3]; vertices.len()];
    let mut gpu_vmap = GpuVertexMap::new(backend, &vmap).expect("init gpu vertex map");

    for maybe_rot in [None, Some(&rot)] {
        vmap.apply(&disp, maybe_rot, &mut cpu_out).unwrap();
        gpu_vmap.apply(&disp, maybe_rot, &mut gpu_out).unwrap();
        let mut max_err = 0.0f64;
        for (v, (a, b)) in cpu_out.iter().zip(&gpu_out).enumerate() {
            for axis in 0..3 {
                let err = (a[axis] - b[axis]).abs();
                assert!(
                    err <= max_allowed_err_m,
                    "backend={backend:?} rot={} v={v} axis={axis}: cpu={} gpu={} err={err}",
                    maybe_rot.is_some(),
                    a[axis],
                    b[axis]
                );
                max_err = max_err.max(err);
            }
        }
        eprintln!(
            "[{backend:?} VertexMap rot={}] 2048 verts max_err = {max_err:.3e} m",
            maybe_rot.is_some()
        );
    }
}

#[test]
fn adult_check_is_enforced() {
    let specs = [ModelSpec::new(Volume::Ml400, Condition::Bra, Options::default())];
    assert!(matches!(
        GpuBatch::new(Backend::Cpu, &specs, false),
        Err(GpuError::Model(naturust::Error::NotAdult))
    ));
}

#[test]
fn cpu_kernel_core_matches_sway_model_all_36_cases() {
    verify_backend_matches_cpu(Backend::Cpu, 1e-15);
    verify_vertex_map_matches_cpu(Backend::Cpu, 1e-15);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_backend_matches_sway_model_all_36_cases() {
    verify_backend_matches_cpu(Backend::Cuda, 1e-12);
    verify_vertex_map_matches_cpu(Backend::Cuda, 1e-14);
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_backend_matches_sway_model_all_36_cases() {
    verify_backend_matches_cpu(Backend::Vulkan, 1e-12);
    verify_vertex_map_matches_cpu(Backend::Vulkan, 1e-14);
}
