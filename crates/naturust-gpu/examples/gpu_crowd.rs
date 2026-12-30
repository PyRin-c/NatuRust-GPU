//! GPU crowd throughput & accuracy benchmark for NatuRust (CUDA, Vulkan Compute, and CPU).
//!
//! ```text
//! cargo run --release -p naturust-gpu --example gpu_crowd -- --adult [--backend auto|cuda|vulkan|cpu|all] [--people 10000] [--frames 120]
//! ```

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use naturust::{arm_swing, drive_from_poses, Condition, Drive, Options, Point, Side, SwayModel, Volume};
use naturust_gpu::{available_backends, Backend, GpuBatch, GpuStepInput, GpuStepOutput, ModelSpec};

const FRAME_BUDGET_MS: f64 = 16.7;

fn bounce_loop() -> (Vec<Drive>, Vec<f64>) {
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
    let arms = (0..24)
        .map(|i| {
            let deg = 20.0 * phase(i).sin();
            arm_swing(deg, -deg)
        })
        .collect();
    (drives, arms)
}

fn build_crowd_specs(people: usize) -> Vec<ModelSpec> {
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
    specs
}

fn median_and_p95(ms: &[f64]) -> (f64, f64) {
    let mut s = ms.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    let rank = (0.95 * n as f64).ceil() as usize;
    (median, s[rank.max(1) - 1])
}

fn run_benchmark(backend: Backend, people: usize, frames: usize) {
    let specs = build_crowd_specs(people);
    let models = specs.len();
    let (drives_loop, arms_loop) = bounce_loop();
    let loop_inputs: Vec<GpuStepInput> = drives_loop
        .iter()
        .zip(&arms_loop)
        .map(|(d, &a)| GpuStepInput::from_drive(d, a))
        .collect();

    let mut batch = match GpuBatch::new(backend, &specs, true) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[{backend:?}] skipped: {e}");
            return;
        }
    };

    let mut inputs = vec![GpuStepInput::default(); models];
    let mut outputs = vec![GpuStepOutput::default(); models];
    let dt = 1.0 / 60.0;
    let mut frame_ms = Vec::with_capacity(frames);

    for f in 0..frames {
        for person in 0..people {
            let inp = loop_inputs[(person + f) % loop_inputs.len()];
            inputs[2 * person] = inp;
            inputs[2 * person + 1] = inp;
        }
        let t0 = Instant::now();
        batch.step_raw(dt, &inputs, &mut outputs).expect("step_raw");
        std::hint::black_box(&outputs);
        frame_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    // Drop warmup frame 0 (and 1 if enough frames)
    let skip = if frames > 5 { 2 } else { 1 };
    let (median, p95) = median_and_p95(&frame_ms[skip..]);

    // Spot-check accuracy of person 0 (left) against CPU SwayModel
    let mut ref_m = SwayModel::new(specs[0].volume, specs[0].condition, true, specs[0].options).unwrap();
    let mut ref_last = naturust::Points::default();
    for f in 0..frames {
        ref_last = ref_m
            .step(dt, &drives_loop[f % drives_loop.len()], arms_loop[f % arms_loop.len()])
            .unwrap();
    }
    let gpu_last = outputs[0].to_points();
    let mut max_err_mm = 0.0f64;
    for pt in Point::ALL {
        for a in 0..3 {
            max_err_mm = max_err_mm.max((ref_last[pt][a] - gpu_last[pt][a]).abs() * 1000.0);
        }
    }

    let est_60fps_people = ((FRAME_BUDGET_MS / median) * people as f64) as usize;
    println!(
        "[{:<6}] {:<32} | {:>7} people ({:>7} models) | median {:>7.3} ms | p95 {:>7.3} ms | {:>6.3} us/person | est @60fps: ~{:>7} people | max_err {:.2e} mm",
        format!("{backend:?}"),
        batch.device_info().name,
        people,
        models,
        median,
        p95,
        median * 1e3 / people as f64,
        est_60fps_people,
        max_err_mm
    );
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut adult = false;
    let mut backend_arg = "all".to_string();
    let mut people: usize = 10_000;
    let mut frames: usize = 60;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--adult" => adult = true,
            "--backend" => {
                backend_arg = args.next().unwrap_or_else(|| "all".to_string());
            }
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
        eprintln!("--adult is required (this model is for adult bodies only)");
        return ExitCode::from(2);
    }

    println!("Available backends:");
    for info in available_backends() {
        println!("  - {:?}: {}", info.backend, info.name);
    }
    println!();

    match backend_arg.as_str() {
        "auto" => run_benchmark(Backend::Auto, people, frames),
        "cuda" => run_benchmark(Backend::Cuda, people, frames),
        "vulkan" => run_benchmark(Backend::Vulkan, people, frames),
        "cpu" => run_benchmark(Backend::Cpu, people, frames),
        "all" => {
            run_benchmark(Backend::Cuda, people, frames);
            run_benchmark(Backend::Vulkan, people, frames);
            run_benchmark(Backend::Cpu, people.min(2000), frames.min(20));
        }
        other => {
            eprintln!("unknown backend: {other} (expected auto|cuda|vulkan|cpu|all)");
            return ExitCode::from(2);
        }
    }

    ExitCode::SUCCESS
}
