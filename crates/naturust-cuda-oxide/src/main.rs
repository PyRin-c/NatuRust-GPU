//! Benchmark & parity runner for `naturust-cuda-oxide` (NVIDIA/cuda-rust pure-Rust SIMT kernels).
//!
//! Run inside `crates/naturust-cuda-oxide`:
//! ```text
//! cargo oxide run --release -- --adult --people 10000 --frames 60
//! ```

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use naturust::{arm_swing, drive_from_poses, Condition, Options, Point, Side, SwayModel, Volume};
use naturust_cuda_oxide::CudaOxideBatch;
use naturust_gpu::layout::{GpuStepInput, GpuStepOutput, ModelSpec};

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut adult = false;
    let mut people: usize = 10_000;
    let mut frames: usize = 60;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--adult" => adult = true,
            "--people" => {
                people = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .expect("--people expects a positive integer");
            }
            "--frames" => {
                frames = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .expect("--frames expects an integer >= 2");
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
    }
    if !adult {
        eprintln!("--adult is required");
        return ExitCode::from(2);
    }

    let phase = |i: usize| 2.0 * std::f64::consts::PI * 2.5 * i as f64 / 60.0;
    let (positions, rotations): (Vec<_>, Vec<_>) = (0..24)
        .map(|i| {
            let yaw = 0.10 * phase(i).sin();
            (
                [0.0, 1.19 + 0.04 * phase(i).cos(), 0.0],
                [
                    [yaw.cos(), 0.0, yaw.sin()],
                    [0.0, 1.0, 0.0],
                    [-yaw.sin(), 0.0, yaw.cos()],
                ],
            )
        })
        .unzip();
    let drives = drive_from_poses(&positions, &rotations, 60.0, true).unwrap();
    let arms: Vec<f64> = (0..24)
        .map(|i| {
            let deg = 20.0 * phase(i).sin();
            arm_swing(deg, -deg)
        })
        .collect();
    let loop_inputs: Vec<GpuStepInput> = drives
        .iter()
        .zip(&arms)
        .map(|(d, &a)| GpuStepInput::from_drive(d, a))
        .collect();

    let mut specs = Vec::with_capacity(people * 2);
    for p in 0..people {
        let vol = Volume::ALL[(p / 4) % Volume::ALL.len()];
        let cond = Condition::ALL[p % Condition::ALL.len()];
        for side in [Side::Left, Side::Right] {
            specs.push(ModelSpec::new(
                vol,
                cond,
                Options {
                    side,
                    softness: 1.0,
                    damping: 1.0,
                },
            ));
        }
    }

    let mut batch = CudaOxideBatch::new(0, &specs, true).expect("init CudaOxideBatch");
    let mut inputs = vec![GpuStepInput::default(); specs.len()];
    let mut outputs = vec![GpuStepOutput::default(); specs.len()];
    let dt = 1.0 / 60.0;

    let mut times_ms = Vec::with_capacity(frames);
    for f in 0..frames {
        for person in 0..people {
            let inp = loop_inputs[(person + f) % loop_inputs.len()];
            inputs[2 * person] = inp;
            inputs[2 * person + 1] = inp;
        }
        let t0 = Instant::now();
        batch.step_raw(dt, &inputs, &mut outputs).expect("step_raw");
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut sorted = times_ms[2.min(frames - 1)..].to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];

    // Verify person 0 left breast against CPU SwayModel
    let mut ref_m =
        SwayModel::new(specs[0].volume, specs[0].condition, true, specs[0].options).unwrap();
    let mut ref_last = naturust::Points::default();
    for f in 0..frames {
        ref_last = ref_m
            .step(dt, &drives[f % drives.len()], arms[f % arms.len()])
            .unwrap();
    }
    let gpu_last = outputs[0].to_points();
    let mut max_err_mm = 0.0f64;
    for pt in Point::ALL {
        for a in 0..3 {
            max_err_mm = max_err_mm.max((ref_last[pt][a] - gpu_last[pt][a]).abs() * 1000.0);
        }
    }

    println!(
        "[cuda-oxide] {people} people ({} models) | median {median:.3} ms | {:.3} us/person | max_err {max_err_mm:.2e} mm",
        specs.len(),
        median * 1e3 / people as f64
    );

    ExitCode::SUCCESS
}
