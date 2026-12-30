//! Interactive local Web-GUI server for live RTX 5080 parallel verification & scaling benchmarks.
//!
//! Zero external crate dependencies (standard library HTTP/1.1 + embedded HTML5/Canvas dashboard).
//! Does NOT allocate GPU batch VRAM until requested from the GUI.
//!
//! ```text
//! cargo run --release -p naturust-gpu --example gpu_gui -- --adult [--port 8765] [--open]
//! cargo run --release -p naturust-gpu --example gpu_gui -- --adult --check
//! ```

use std::env;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, ExitCode};
use std::time::Instant;

use naturust::{
    arm_swing, drive_from_poses, Condition, Drive, Options, Point, Points, Side, SwayModel, Volume,
};
use naturust_gpu::{available_backends, Backend, GpuBatch, GpuStepInput, GpuStepOutput, ModelSpec};

static HTML_PAGE: &str = include_str!("gpu_gui.html");

const DT: f64 = 1.0 / 60.0;
const BUDGET_60FPS_MS: f64 = 16.7;
const BUDGET_90FPS_MS: f64 = 11.111;

struct GpuTelemetry {
    gpu_name: String,
    vram_used_mb: u64,
    vram_total_mb: u64,
    vram_free_mb: u64,
    gpu_util: u64,
    temp_c: u64,
}

fn query_nvidia_smi() -> GpuTelemetry {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output();

    if let Ok(o) = out {
        if o.status.success() {
            let text = String::from_utf8_lossy(&o.stdout);
            if let Some(line) = text.lines().next() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 6 {
                    return GpuTelemetry {
                        gpu_name: parts[0].to_string(),
                        vram_used_mb: parts[1].parse().unwrap_or(0),
                        vram_total_mb: parts[2].parse().unwrap_or(0),
                        vram_free_mb: parts[3].parse().unwrap_or(0),
                        gpu_util: parts[4].parse().unwrap_or(0),
                        temp_c: parts[5].parse().unwrap_or(0),
                    };
                }
            }
        }
    }

    let fallback = available_backends()
        .into_iter()
        .next()
        .map(|b| b.name)
        .unwrap_or_else(|| "Unknown GPU".to_string());
    GpuTelemetry {
        gpu_name: fallback,
        vram_used_mb: 0,
        vram_total_mb: 0,
        vram_free_mb: 0,
        gpu_util: 0,
        temp_c: 0,
    }
}

fn motion_loop(kind: &str) -> (Vec<Drive>, Vec<f64>) {
    let (frames, hz, amp_y, amp_x, amp_z, yaw_amp, arm_deg) = match kind {
        "run" => (24usize, 3.2f64, 0.068, 0.018, 0.025, 0.16, 42.0),
        "dance" => (36, 1.5, 0.024, 0.028, 0.016, 0.22, 24.0),
        "impulse" => (30, 2.0, 0.085, 0.008, 0.010, 0.06, 18.0),
        _ => (24, 2.5, 0.040, 0.000, 0.000, 0.10, 20.0), // bounce
    };
    let phase = |i: usize| 2.0 * std::f64::consts::PI * hz * i as f64 / 60.0;
    let (positions, rotations): (Vec<_>, Vec<_>) = (0..frames)
        .map(|i| {
            let ph = phase(i);
            let y_off = if kind == "impulse" {
                let s = ph.sin();
                amp_y * s * s.abs()
            } else {
                amp_y * ph.cos()
            };
            let yaw = yaw_amp * ph.sin();
            (
                [amp_x * ph.sin(), 1.19 + y_off, amp_z * (2.0 * ph).sin()],
                [
                    [yaw.cos(), 0.0, yaw.sin()],
                    [0.0, 1.0, 0.0],
                    [-yaw.sin(), 0.0, yaw.cos()],
                ],
            )
        })
        .unzip();
    let drives = drive_from_poses(&positions, &rotations, 60.0, true).unwrap();
    let arms = (0..frames)
        .map(|i| {
            let deg = arm_deg * phase(i).sin();
            arm_swing(deg, -deg)
        })
        .collect();
    (drives, arms)
}

#[inline]
fn person_case(p: usize) -> (Volume, Condition) {
    // Cycle volume (mod 9) and condition (mod 4) with coprime strides so the first 36 people cover all 36 cases.
    // Person 0 is 400 mL + Bra (Readout400 active).
    let vol = Volume::ALL[(p + 3) % Volume::ALL.len()];
    let cond = Condition::ALL[(p + 1) % Condition::ALL.len()];
    (vol, cond)
}

fn build_specs(people: usize, softness: f64, damping: f64) -> Vec<ModelSpec> {
    let mut specs = Vec::with_capacity(people * 2);
    for p in 0..people {
        let (vol, cond) = person_case(p);
        for side in [Side::Left, Side::Right] {
            specs.push(ModelSpec::new(
                vol,
                cond,
                Options {
                    side,
                    softness,
                    damping,
                },
            ));
        }
    }
    specs
}

fn estimate_batch_vram_mb(models: usize) -> f64 {
    let per_model = std::mem::size_of::<naturust_gpu::GpuModelState>()
        + std::mem::size_of::<GpuStepInput>()
        + std::mem::size_of::<GpuStepOutput>();
    let coeffs = 36 * std::mem::size_of::<naturust_gpu::GpuCaseCoeffs>()
        + std::mem::size_of::<naturust_gpu::GpuReadout400Coeffs>();
    (models * per_model + coeffs) as f64 / (1024.0 * 1024.0)
}

struct ActiveSim {
    backend_name: &'static str,
    people: usize,
    batch: GpuBatch,
    drives_loop: Vec<Drive>,
    arms_loop: Vec<f64>,
    loop_inputs: Vec<GpuStepInput>,
    inputs: Vec<GpuStepInput>,
    outputs: Vec<GpuStepOutput>,
    ref_left: SwayModel,
    /// Standing rest shapes indexed by `case_id = vol * 4 + cond`, `[left, right]`.
    rest_by_case: Vec<[Points; 2]>,
    frame: usize,
}

fn parse_backend(s: &str) -> (Backend, &'static str) {
    match s {
        "vulkan" => (Backend::Vulkan, "vulkan"),
        "cpu" => (Backend::Cpu, "cpu"),
        _ => (Backend::Cuda, "cuda"),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn format_points_array(pts: &Points) -> String {
    let mut s = String::with_capacity(512);
    s.push('[');
    for (i, p) in pts.as_array().iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "[{:.5},{:.5},{:.5}]", p[0], p[1], p[2]);
    }
    s.push(']');
    s
}

/// Compact flat 57-number array in millimetres (1 decimal place) for fast gallery streaming.
fn append_moved_mm_flat(out: &mut String, rest: &Points, disp: &[f64; 57]) {
    out.push('[');
    let r_arr = rest.as_array();
    for i in 0..19 {
        if i > 0 {
            out.push(',');
        }
        let x = (r_arr[i][0] + disp[3 * i]) * 1000.0;
        let y = (r_arr[i][1] + disp[3 * i + 1]) * 1000.0;
        let z = (r_arr[i][2] + disp[3 * i + 2]) * 1000.0;
        let _ = write!(out, "{x:.1},{y:.1},{z:.1}");
    }
    out.push(']');
}

fn append_rest_mm_flat(out: &mut String, rest: &Points) {
    out.push('[');
    for (i, r) in rest.as_array().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{:.1},{:.1},{:.1}",
            r[0] * 1000.0,
            r[1] * 1000.0,
            r[2] * 1000.0
        );
    }
    out.push(']');
}

fn parse_query(path: &str) -> (&str, Vec<(&str, &str)>) {
    match path.split_once('?') {
        Some((route, q)) => {
            let pairs = q.split('&').filter_map(|kv| kv.split_once('=')).collect();
            (route, pairs)
        }
        None => (path, Vec::new()),
    }
}

fn query_val<'a>(pairs: &[(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    pairs.iter().find(|&&(k, _)| k == key).map(|&(_, v)| v)
}

fn run_sweep_point(backend: Backend, backend_name: &str, people: usize) -> Result<String, String> {
    let specs = build_specs(people, 1.0, 1.0);
    let models = specs.len();
    let (drives_loop, arms_loop) = motion_loop("bounce");
    let loop_inputs: Vec<GpuStepInput> = drives_loop
        .iter()
        .zip(&arms_loop)
        .map(|(d, &a)| GpuStepInput::from_drive(d, a))
        .collect();

    let mut batch = GpuBatch::new(backend, &specs, true).map_err(|e| e.to_string())?;
    let mut inputs = vec![GpuStepInput::default(); models];
    let mut outputs = vec![GpuStepOutput::default(); models];
    let frames = 20usize;
    let mut times = Vec::with_capacity(frames);

    for f in 0..frames {
        for p in 0..people {
            let inp = loop_inputs[(p + f) % loop_inputs.len()];
            inputs[2 * p] = inp;
            inputs[2 * p + 1] = inp;
        }
        let t0 = Instant::now();
        batch
            .step_raw(DT, &inputs, &mut outputs)
            .map_err(|e| e.to_string())?;
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut sorted = times[2..].to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let rank95 = ((0.95 * sorted.len() as f64).ceil() as usize).max(1) - 1;
    let p95 = sorted[rank95];

    let mut ref_m = SwayModel::new(specs[0].volume, specs[0].condition, true, specs[0].options)
        .map_err(|e| e.to_string())?;
    let mut ref_last = Points::default();
    for f in 0..frames {
        ref_last = ref_m
            .step(
                DT,
                &drives_loop[f % drives_loop.len()],
                arms_loop[f % arms_loop.len()],
            )
            .map_err(|e| e.to_string())?;
    }
    let gpu_last = outputs[0].to_points();
    let mut max_err_mm = 0.0f64;
    for pt in Point::ALL {
        for a in 0..3 {
            max_err_mm = max_err_mm.max((ref_last[pt][a] - gpu_last[pt][a]).abs() * 1000.0);
        }
    }

    let us_per_person = median * 1e3 / people as f64;
    let est_60 = ((BUDGET_60FPS_MS / median) * people as f64) as usize;
    let est_90 = ((BUDGET_90FPS_MS / median) * people as f64) as usize;
    let vram_mb = estimate_batch_vram_mb(models);

    Ok(format!(
        "{{\"backend\":\"{backend_name}\",\"people\":{people},\"models\":{models},\"median_ms\":{median:.4},\"p95_ms\":{p95:.4},\"us_per_person\":{us_per_person:.4},\"est_60fps\":{est_60},\"est_90fps\":{est_90},\"vram_mb\":{vram_mb:.2},\"max_err_mm\":{max_err_mm:.4e}}}"
    ))
}

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn build_rest_by_case() -> Vec<[Points; 2]> {
    let mut out = Vec::with_capacity(36);
    for &vol in &Volume::ALL {
        for &cond in &Condition::ALL {
            let l = *SwayModel::new(
                vol,
                cond,
                true,
                Options {
                    side: Side::Left,
                    ..Default::default()
                },
            )
            .unwrap()
            .rest();
            let r = *SwayModel::new(
                vol,
                cond,
                true,
                Options {
                    side: Side::Right,
                    ..Default::default()
                },
            )
            .unwrap()
            .rest();
            out.push([l, r]);
        }
    }
    out
}

fn format_rest_catalog_json(rest_by_case: &[[Points; 2]]) -> String {
    let mut s = String::with_capacity(36 * 700);
    s.push('[');
    for (i, [l, r]) in rest_by_case.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let cy = l[Point::N3][1] * 1000.0;
        let cz = l[Point::N3][2] * 600.0;
        let _ = write!(s, "{{\"cy\":{cy:.1},\"cz\":{cz:.1},\"l\":");
        append_rest_mm_flat(&mut s, l);
        s.push_str(",\"r\":");
        append_rest_mm_flat(&mut s, r);
        s.push('}');
    }
    s.push(']');
    s
}

fn handle_client(mut stream: TcpStream, active: &mut Option<ActiveSim>) {
    let mut reader = BufReader::new(&stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }

    let mut parts = request_line.split_whitespace();
    let _method = parts.next().unwrap_or("GET");
    let raw_path = parts.next().unwrap_or("/");
    let (route, query) = parse_query(raw_path);

    match route {
        "/" => send_response(&mut stream, "200 OK", "text/html; charset=utf-8", HTML_PAGE),

        "/favicon.ico" => {
            let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
            let _ = stream.flush();
        }

        "/api/info" => {
            let t = query_nvidia_smi();
            let body = format!(
                "{{\"gpu_name\":\"{}\",\"vram_used_mb\":{},\"vram_total_mb\":{},\"vram_free_mb\":{},\"gpu_util\":{},\"temp_c\":{},\"active\":{}}}",
                json_escape(&t.gpu_name),
                t.vram_used_mb,
                t.vram_total_mb,
                t.vram_free_mb,
                t.gpu_util,
                t.temp_c,
                active.is_some()
            );
            send_response(&mut stream, "200 OK", "application/json", &body);
        }

        "/api/release" => {
            *active = None;
            send_response(
                &mut stream,
                "200 OK",
                "application/json",
                "{\"released\":true}",
            );
        }

        "/api/configure" => {
            *active = None;

            let (backend, backend_name) =
                parse_backend(query_val(&query, "backend").unwrap_or("cuda"));
            let people: usize = query_val(&query, "people")
                .and_then(|v| v.parse().ok())
                .unwrap_or(10_000)
                .clamp(1, 500_000);
            let motion = query_val(&query, "motion").unwrap_or("bounce");
            let softness: f64 = query_val(&query, "softness")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(1.0)
                .clamp(1.0, 2.0);
            let damping: f64 = query_val(&query, "damping")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(1.0)
                .clamp(0.25, 1.0);

            let t0 = Instant::now();
            let specs = build_specs(people, softness, damping);
            let models = specs.len();
            let (drives_loop, arms_loop) = motion_loop(motion);
            let loop_inputs: Vec<GpuStepInput> = drives_loop
                .iter()
                .zip(&arms_loop)
                .map(|(d, &a)| GpuStepInput::from_drive(d, a))
                .collect();

            match GpuBatch::new(backend, &specs, true) {
                Ok(batch) => {
                    let ref_left =
                        SwayModel::new(specs[0].volume, specs[0].condition, true, specs[0].options)
                            .unwrap();
                    let rest_by_case = build_rest_by_case();
                    let rest_catalog = format_rest_catalog_json(&rest_by_case);
                    let dev_name = batch.device_info().name.clone();
                    let init_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let vram_mb = estimate_batch_vram_mb(models);

                    *active = Some(ActiveSim {
                        backend_name,
                        people,
                        batch,
                        drives_loop,
                        arms_loop,
                        loop_inputs,
                        inputs: vec![GpuStepInput::default(); models],
                        outputs: vec![GpuStepOutput::default(); models],
                        ref_left,
                        rest_by_case,
                        frame: 0,
                    });

                    let body = format!(
                        "{{\"backend\":\"{backend_name}\",\"device\":\"{}\",\"people\":{people},\"models\":{models},\"init_ms\":{init_ms:.2},\"vram_mb\":{vram_mb:.2},\"rest_catalog\":{rest_catalog}}}",
                        json_escape(&dev_name)
                    );
                    send_response(&mut stream, "200 OK", "application/json", &body);
                }
                Err(e) => {
                    let body = format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string()));
                    send_response(
                        &mut stream,
                        "500 Internal Server Error",
                        "application/json",
                        &body,
                    );
                }
            }
        }

        "/api/step" => {
            let Some(sim) = active.as_mut() else {
                send_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"no active simulation; call /api/configure first\"}",
                );
                return;
            };

            let sample_max: usize = query_val(&query, "sample")
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096)
                .clamp(1, 16384);
            let spotlight_id: usize = query_val(&query, "spotlight")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
                .min(sim.people.saturating_sub(1));
            let gallery_offset: usize = query_val(&query, "gallery_offset")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
                .min(sim.people.saturating_sub(1));
            let gallery_count: usize = query_val(&query, "gallery_count")
                .and_then(|v| v.parse().ok())
                .unwrap_or(36)
                .clamp(0, 144);

            let loop_len = sim.loop_inputs.len();
            let f = sim.frame;
            for p in 0..sim.people {
                let inp = sim.loop_inputs[(p + f) % loop_len];
                sim.inputs[2 * p] = inp;
                sim.inputs[2 * p + 1] = inp;
            }

            let t0 = Instant::now();
            if let Err(e) = sim.batch.step_raw(DT, &sim.inputs, &mut sim.outputs) {
                let body = format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string()));
                send_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "application/json",
                    &body,
                );
                return;
            }
            let step_ms = t0.elapsed().as_secs_f64() * 1e3;

            // Always verify Person #0 Left against CPU SwayModel for exact parity tracking.
            let ref_pts = sim
                .ref_left
                .step(
                    DT,
                    &sim.drives_loop[f % loop_len],
                    sim.arms_loop[f % loop_len],
                )
                .unwrap();
            let p0_disp = sim.outputs[0].to_points();
            let mut max_err_mm = 0.0f64;
            for pt in Point::ALL {
                for a in 0..3 {
                    max_err_mm = max_err_mm.max((ref_pts[pt][a] - p0_disp[pt][a]).abs() * 1000.0);
                }
            }

            // Build Spotlight for the selected person (`spotlight_id`).
            let (sp_vol, sp_cond) = person_case(spotlight_id);
            let sp_cid = sp_vol as usize * 4 + sp_cond as usize;
            let [sp_rest_l, sp_rest_r] = &sim.rest_by_case[sp_cid];
            let sp_disp_l = sim.outputs[2 * spotlight_id].to_points();
            let sp_disp_r = sim.outputs[2 * spotlight_id + 1].to_points();
            let left_moved = Points::from(std::array::from_fn(|i| {
                let r = sp_rest_l.as_array()[i];
                let d = sp_disp_l.as_array()[i];
                [r[0] + d[0], r[1] + d[1], r[2] + d[2]]
            }));
            let right_moved = Points::from(std::array::from_fn(|i| {
                let r = sp_rest_r.as_array()[i];
                let d = sp_disp_r.as_array()[i];
                [r[0] + d[0], r[1] + d[1], r[2] + d[2]]
            }));

            // Build scrollable mini-screen gallery batch (`gallery_offset .. gallery_end`).
            let gallery_end = (gallery_offset + gallery_count).min(sim.people);
            let mut gallery_json = String::with_capacity((gallery_end - gallery_offset) * 760);
            gallery_json.push('[');
            for (k, p) in (gallery_offset..gallery_end).enumerate() {
                if k > 0 {
                    gallery_json.push(',');
                }
                let (vol, cond) = person_case(p);
                let cid = vol as usize * 4 + cond as usize;
                let [rl, rr] = &sim.rest_by_case[cid];
                let dl = &sim.outputs[2 * p].points;
                let dr = &sim.outputs[2 * p + 1].points;
                let tip_l = (dl[42] * dl[42] + dl[43] * dl[43] + dl[44] * dl[44]).sqrt() * 1000.0;
                let tip_r = (dr[42] * dr[42] + dr[43] * dr[43] + dr[44] * dr[44]).sqrt() * 1000.0;
                let _ = write!(
                    gallery_json,
                    "{{\"id\":{p},\"cid\":{cid},\"vol\":{},\"cond\":\"{}\",\"tip_l\":{tip_l:.1},\"tip_r\":{tip_r:.1},\"l\":",
                    vol.ml(),
                    cond.name()
                );
                append_moved_mm_flat(&mut gallery_json, rl, dl);
                gallery_json.push_str(",\"r\":");
                append_moved_mm_flat(&mut gallery_json, rr, dr);
                gallery_json.push('}');
            }
            gallery_json.push(']');

            // Build crowd heatmap sample across all `people`.
            let n_samples = sim.people.min(sample_max);
            let mut heatmap = String::with_capacity(n_samples * 6);
            heatmap.push('[');
            let mut max_disp_mm = 0.0f64;
            for s in 0..n_samples {
                if s > 0 {
                    heatmap.push(',');
                }
                let person_idx = (s * sim.people) / n_samples;
                let pts = &sim.outputs[2 * person_idx].points;
                let (dx, dy, dz) = (pts[42], pts[43], pts[44]);
                let mm = (dx * dx + dy * dy + dz * dz).sqrt() * 1000.0;
                if mm > max_disp_mm {
                    max_disp_mm = mm;
                }
                let _ = write!(heatmap, "{mm:.1}");
            }
            heatmap.push(']');

            let center_y = sp_rest_l[Point::N3][1];
            let center_z = sp_rest_l[Point::N3][2] * 0.6;
            let us_per_person = step_ms * 1e3 / sim.people as f64;
            let est_60 = ((BUDGET_60FPS_MS / step_ms) * sim.people as f64) as usize;
            let est_90 = ((BUDGET_90FPS_MS / step_ms) * sim.people as f64) as usize;
            sim.frame += 1;

            let body = format!(
                "{{\"backend\":\"{}\",\"frame\":{},\"people\":{},\"models\":{},\"step_ms\":{step_ms:.4},\"us_per_person\":{us_per_person:.4},\"est_60fps\":{est_60},\"est_90fps\":{est_90},\"max_err_mm\":{max_err_mm:.4e},\"max_disp_mm\":{max_disp_mm:.2},\"heatmap\":{heatmap},\"gallery\":{gallery_json},\"spotlight\":{{\"id\":{spotlight_id},\"vol\":{},\"cond\":\"{}\",\"center\":[0.0,{center_y:.5},{center_z:.5}],\"left\":{{\"rest\":{},\"moved\":{}}},\"right\":{{\"rest\":{},\"moved\":{}}}}}}}",
                sim.backend_name,
                sim.frame,
                sim.people,
                sim.people * 2,
                sp_vol.ml(),
                sp_cond.name(),
                format_points_array(sp_rest_l),
                format_points_array(&left_moved),
                format_points_array(sp_rest_r),
                format_points_array(&right_moved),
            );
            send_response(&mut stream, "200 OK", "application/json", &body);
        }

        "/api/sweep" => {
            *active = None;
            let target = query_val(&query, "target").unwrap_or("both");
            let mut entries = Vec::new();
            let cuda_counts = [1_000usize, 5_000, 10_000, 20_000, 35_000, 50_000, 100_000];
            let vk_counts = [1_000usize, 5_000, 10_000, 20_000, 50_000];

            if target == "both" || target == "cuda" {
                for &p in &cuda_counts {
                    match run_sweep_point(Backend::Cuda, "cuda", p) {
                        Ok(item) => entries.push(item),
                        Err(e) => {
                            let body = format!(
                                "{{\"error\":\"CUDA sweep at {p} people failed: {}\"}}",
                                json_escape(&e)
                            );
                            send_response(
                                &mut stream,
                                "500 Internal Server Error",
                                "application/json",
                                &body,
                            );
                            return;
                        }
                    }
                }
            }
            if target == "both" || target == "vulkan" {
                for &p in &vk_counts {
                    match run_sweep_point(Backend::Vulkan, "vulkan", p) {
                        Ok(item) => entries.push(item),
                        Err(e) => {
                            let body = format!(
                                "{{\"error\":\"Vulkan sweep at {p} people failed: {}\"}}",
                                json_escape(&e)
                            );
                            send_response(
                                &mut stream,
                                "500 Internal Server Error",
                                "application/json",
                                &body,
                            );
                            return;
                        }
                    }
                }
            }
            let body = format!("{{\"results\":[{}]}}", entries.join(","));
            send_response(&mut stream, "200 OK", "application/json", &body);
        }

        _ => send_response(&mut stream, "404 Not Found", "text/plain", "not found"),
    }
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut adult = false;
    let mut port: u16 = 8765;
    let mut open_browser = false;
    let mut check_only = false;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--adult" => adult = true,
            "--port" => {
                port = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .expect("--port expects a valid port number");
            }
            "--open" => open_browser = true,
            "--check" => check_only = true,
            "--help" | "-h" => {
                println!("usage: gpu_gui --adult [--port 8765] [--open] [--check]");
                return ExitCode::SUCCESS;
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

    if check_only {
        println!("gpu_gui binary ready (zero VRAM allocated in --check mode).");
        for info in available_backends() {
            println!("  backend {:?}: {}", info.backend, info.name);
        }
        return ExitCode::SUCCESS;
    }

    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        panic!("failed to bind {addr}: {e}");
    });
    let url = format!("http://{addr}/");
    println!("NatuRust-GPU GUI running at {url}");
    println!("(VRAM is not allocated until you click '初期化＆開始' or '自動スケーリング計測' in the browser.)");
    println!("Press Ctrl+C to stop.");

    if open_browser {
        #[cfg(windows)]
        let _ = Command::new("cmd").args(["/C", "start", "", &url]).spawn();
    }

    let mut active: Option<ActiveSim> = None;
    for stream in listener.incoming().flatten() {
        handle_client(stream, &mut active);
    }
    ExitCode::SUCCESS
}
