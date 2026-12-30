//! Pure-Rust, allocation-free, `no_std`-friendly single-model physics step kernel.
//!
//! This exact implementation serves two roles:
//! 1. Reference specification tested on CPU against `naturust::SwayModel` across all 36 cases.
//! 2. Shared kernel body directly callable by `NVIDIA/cuda-rust` (`cuda-oxide`) `#[kernel]`
//!    functions (which compile pure Rust directly to GPU PTX).

use crate::layout::{
    GpuCaseCoeffs, GpuModelState, GpuReadout400Coeffs, GpuStepInput, GpuStepOutput, DOF,
    FLAG_HAS_READOUT400, FLAG_IS_743_54, HISTORY_BASE_FEATURES, HISTORY_TOTAL_FEATURES,
    MAX_READOUT_FEATURES, OUTPUTS, POINTS, R400_MEMORY_FEATURES, R400_STATE_FEATURES, STRAPS,
};

const GRAVITY: f64 = 9.80665;
const MAX_STEP: f64 = 0.002;
const FORCE_LAG: f64 = 0.015;
const ENERGY_LAG: f64 = 0.13;
const HIST_LAGS: [f64; 3] = [0.018, 0.075, 0.24];
const HIST_CASCADE: f64 = 0.030;

#[inline(always)]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn saturate(x: f64) -> f64 {
    x / (1.0 + x * x).sqrt()
}

#[inline(always)]
fn bend(t: f64, limit: f64) -> f64 {
    let r = t / limit;
    t / (1.0 + r * r).sqrt()
}

#[inline(always)]
fn hinge(x: f64, w: f64) -> f64 {
    0.5 * (x + (x * x + w * w).sqrt())
}

#[inline(always)]
fn hinge_slope(x: f64, w: f64) -> f64 {
    0.5 * (1.0 + x / (x * x + w * w).sqrt())
}

#[inline(always)]
fn positive(x: f64) -> f64 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

#[inline(always)]
fn lag_scalar(y: f64, u0: f64, u1: f64, dt: f64, tau: f64) -> f64 {
    let q = dt / tau;
    let e = (-q).exp();
    let m = -(-q).exp_m1() / q;
    e * y + (m - e) * u0 + (1.0 - m) * u1
}

#[inline(always)]
fn force_at_rest(c: &GpuCaseCoeffs, d: &[f64; 9]) -> [f64; 3] {
    let r = c.center;
    let w = [d[3], d[4], d[5]];
    let a = [d[6], d[7], d[8]];
    let euler = cross(a, r);
    let centrifugal = cross(w, cross(w, r));
    [
        d[0] - euler[0] - centrifugal[0],
        d[1] - euler[1] - centrifugal[1] + GRAVITY,
        d[2] - euler[2] - centrifugal[2],
    ]
}

#[inline(always)]
fn solve_5x5(mut m: [[f64; DOF]; DOF], mut y: [f64; DOF]) -> [f64; DOF] {
    let mut k = 0;
    while k < DOF {
        let mut j = k + 1;
        while j < DOF {
            let q = m[j][k] / m[k][k];
            let mut i = k;
            while i < DOF {
                m[j][i] -= q * m[k][i];
                i += 1;
            }
            y[j] -= q * y[k];
            j += 1;
        }
        k += 1;
    }
    let mut x = [0.0; DOF];
    let mut k = DOF;
    while k > 0 {
        k -= 1;
        let mut sum = 0.0;
        let mut j = k + 1;
        while j < DOF {
            sum += m[k][j] * x[j];
            j += 1;
        }
        x[k] = (y[k] - sum) / m[k][k];
    }
    x
}

#[inline(always)]
fn dynamics_substep(
    c: &GpuCaseCoeffs,
    state: &mut GpuModelState,
    h: f64,
    drive: &[f64; 9],
    arm: f64,
) {
    let z = state.z;
    let v = state.v;
    let f = [drive[0], drive[1], drive[2]];
    let w = [drive[3], drive[4], drive[5]];
    let a = [drive[6], drive[7], drive[8]];

    let mut r = c.center;
    let mut rv = [0.0; 3];
    for i in 0..3 {
        let mut sr = 0.0;
        let mut srv = 0.0;
        for k in 0..DOF {
            let fk = c.force[k * 3 + i];
            sr += fk * z[k];
            srv += fk * v[k];
        }
        r[i] += sr;
        rv[i] = srv;
    }

    let euler = cross(a, r);
    let centrifugal = cross(w, cross(w, r));
    let coriolis = cross(w, rv);
    let u = [
        f[0] - euler[0] - centrifugal[0] - 2.0 * coriolis[0],
        f[1] - euler[1] - centrifugal[1] - 2.0 * coriolis[1] + GRAVITY,
        f[2] - euler[2] - centrifugal[2] - 2.0 * coriolis[2],
    ];

    let ww = [
        w[0] * w[0],
        w[1] * w[1],
        w[2] * w[2],
        w[0] * w[1],
        w[1] * w[2],
        w[0] * w[2],
    ];

    let softness = state.softness;
    let damping = state.damping;
    let k_soft = 1.0 / softness.sqrt();

    let mut g = [0.0; DOF];
    let mut m = [[0.0; DOF]; DOF];
    for k in 0..DOF {
        let mut ss = 0.0;
        for j in 0..6 {
            ss += c.spin_squared[k * 6 + j] * ww[j];
        }
        let mut fu = 0.0;
        for i in 0..3 {
            fu += c.force[k * 3 + i] * u[i] + c.spin[k * 3 + i] * a[i];
        }
        let mut kz = 0.0;
        for j in 0..DOF {
            kz += (c.stiffness[k * DOF + j] / softness) * z[j];
            let diag = if k == j { 1.0 } else { 0.0 };
            m[k][j] = diag + h * (c.damping[k * DOF + j] * damping);
        }
        g[k] = c.arm[k] * arm + ss + fu - kz;
    }

    for s in 0..STRAPS {
        let mut d_strap = [0.0; DOF];
        let mut dot_dz = 0.0;
        for k in 0..DOF {
            let dk = c.strap_dir[s * DOF + k] * k_soft;
            d_strap[k] = dk;
            dot_dz += dk * z[k];
        }
        let slack = c.strap_slack[s];
        let preload = hinge(-slack, c.corner);
        let stretch = dot_dz - slack;
        let tension = hinge(stretch, c.corner) - preload;
        let hd = h * (c.strap_damping[s] * damping) * hinge_slope(stretch, c.corner);
        for k in 0..DOF {
            g[k] -= d_strap[k] * tension;
            for j in 0..DOF {
                m[k][j] += hd * d_strap[k] * d_strap[j];
            }
        }
    }

    let mut z2 = 0.0;
    for k in 0..DOF {
        z2 += z[k] * z[k];
    }
    let size = z2.sqrt();
    if size > c.stop_radius {
        for k in 0..DOF {
            g[k] -= c.stop_stiffness * (size - c.stop_radius) / size * z[k];
        }
    }

    let mut rhs = [0.0; DOF];
    for k in 0..DOF {
        rhs[k] = v[k] + h * g[k];
    }
    let new_v = solve_5x5(m, rhs);
    state.v = new_v;
    for k in 0..DOF {
        state.z[k] = z[k] + h * new_v[k];
    }
}

#[inline(always)]
fn history_features(d: &[f64; 9], p: f64) -> [f64; HISTORY_BASE_FEATURES] {
    let a = saturate(d[0] / 5.0);
    let b = saturate((d[1] + GRAVITY) / 5.0);
    let c = saturate(d[2] / 5.0);
    let u = saturate(d[3] / 2.5);
    let v = saturate(d[4] / 2.5);
    let w = saturate(d[5] / 2.5);
    let x = saturate(d[6] / 25.0);
    let y = saturate(d[7] / 25.0);
    let z = saturate(d[8] / 25.0);
    [
        a,
        b,
        c,
        p,
        p * p.abs(),
        p * p,
        b * b.abs(),
        a * a,
        c * c,
        b * p,
        u,
        v,
        w,
        x,
        y,
        z,
        v * v,
        v * w,
        u * v,
        u * u,
        w * w,
        y * y,
        y * v,
        v * p,
        y * p,
        u * p,
        w * p,
        v * a,
        v * b,
        v * c,
        y * a,
        y * b,
        y * c,
        v.abs() * v,
        y.abs() * y,
        y * z,
        v * z,
        y * w,
        x * v,
        v * v * v,
        v * v * y,
        y * y * v,
        b * b,
        b * c,
        a * c,
        a * b,
        p * a,
        p * c,
        p * y * y,
    ]
}

/// Advance a single `GpuModelState` by `dt` seconds and write its 19-point displacement to `out`.
///
/// Matches `naturust::SwayModel::step` for all 36 cases (including `743.54 mL` and `400_bra`).
#[inline(always)]
pub fn step_one_model(
    cases: &[GpuCaseCoeffs],
    r400: &GpuReadout400Coeffs,
    state: &mut GpuModelState,
    input: &GpuStepInput,
    dt: f64,
    out: &mut GpuStepOutput,
) {
    let c = &cases[state.case_id as usize];
    let mut d = input.d;
    let mut p = input.arm;
    let is_right = state.side != 0;
    if is_right {
        d[0] = -d[0];
        d[4] = -d[4];
        d[5] = -d[5];
        d[7] = -d[7];
        d[8] = -d[8];
        p = -p;
    }

    if state.has_last != 0 {
        let d0 = state.last_d;
        let p0 = state.last_p;
        let n_f = (dt / MAX_STEP - 1e-9).ceil();
        let n = if n_f < 1.0 { 1usize } else { n_f as usize };
        let h = dt / (n as f64);
        for i in 0..n {
            let q = (i as f64 + 0.5) / (n as f64);
            let mut drive = [0.0; 9];
            for k in 0..9 {
                drive[k] = d0[k] + (d[k] - d0[k]) * q;
            }
            dynamics_substep(c, state, h, &drive, p0 + (p - p0) * q);
        }
        if (c.flags & FLAG_IS_743_54) == 0 {
            let f0 = force_at_rest(c, &d0);
            let f1 = force_at_rest(c, &d);
            for i in 0..3 {
                state.force[i] = lag_scalar(state.force[i], f0[i], f1[i], dt, FORCE_LAG);
            }
        }
    }
    state.last_d = d;
    state.last_p = p;
    state.has_last = 1;

    // 1. Base readout
    let z = state.z;
    let v = state.v;
    let mut rf = [0.0; MAX_READOUT_FEATURES];
    for k in 0..DOF {
        rf[k] = z[k];
    }
    rf[DOF] = p;
    let mut bent = [0.0; DOF];
    for k in 0..DOF {
        bent[k] = bend(z[k], c.bend_limit);
    }
    let mut n = DOF + 1;
    for i in 0..DOF {
        for j in i..DOF {
            rf[n] = bent[i] * bent[j];
            n += 1;
        }
    }
    let n_feat = c.readout_features as usize;
    if n_feat == MAX_READOUT_FEATURES {
        rf[n] = p * p.abs();
        rf[n + 1] = p * p;
        n += 2;
        for k in 0..DOF {
            rf[n] = bend(v[k], 0.9);
            n += 1;
        }
        for i in 0..3 {
            rf[n] = bend(state.force[i], 23.0);
            n += 1;
        }
    }

    let mut xyz = [0.0; OUTPUTS];
    for f_idx in 0..n_feat {
        let xf = rf[f_idx];
        let base = f_idx * OUTPUTS;
        for o in 0..OUTPUTS {
            xyz[o] += xf * c.readout_weights[base + o];
        }
    }
    for point in 0..POINTS {
        let o0 = 3 * point;
        let dx = xyz[o0];
        let dy = xyz[o0 + 1];
        let dz = xyz[o0 + 2];
        let size = (dx * dx + dy * dy + dz * dz).sqrt();
        let cap = c.readout_limit[point];
        if size > cap {
            let scale = cap + 0.5 * cap * (1.0 - (-(size - cap) / (0.5 * cap)).exp());
            xyz[o0] = dx * scale / size;
            xyz[o0 + 1] = dy * scale / size;
            xyz[o0 + 2] = dz * scale / size;
        }
    }

    // 2. Optional Readout400 (only 400 mL + Bra)
    if (c.flags & FLAG_HAS_READOUT400) != 0 {
        let base_xyz = xyz;
        let x: [f64; 7] = [
            p,
            d[0],
            d[1] + GRAVITY,
            d[2],
            d[6] * 0.1,
            d[7] * 0.1,
            d[8] * 0.1,
        ];
        let mut energy = 0.0;
        for i in 1..7 {
            energy += x[i] * x[i];
        }
        energy += r400.arm_weight * p * p;
        if state.has_r400 == 0 {
            state.r400_last_x = x;
            state.r400_last_energy = energy;
            state.r400_energy = energy;
            for l in 0..3 {
                for j in 0..7 {
                    state.r400_lags[l * 7 + j] = x[j];
                }
            }
            state.has_r400 = 1;
        } else {
            let new_energy = lag_scalar(
                state.r400_energy,
                state.r400_last_energy,
                energy,
                dt,
                ENERGY_LAG,
            );
            for l in 0..3 {
                let tau = r400.tau[l];
                for j in 0..7 {
                    let idx = l * 7 + j;
                    state.r400_lags[idx] =
                        lag_scalar(state.r400_lags[idx], state.r400_last_x[j], x[j], dt, tau);
                }
            }
            state.r400_last_x = x;
            state.r400_last_energy = energy;
            state.r400_energy = new_energy;
        }

        let q = state.r400_energy;
        let gate = 1.0 / (1.0 + positive(q) / (r400.level * r400.level));
        let a0 = state.r400_lags[0];
        let b0 = state.r400_lags[7];
        let l30 = state.r400_lags[14];
        let arm_f = [a0, b0, l30, p - a0];
        let mut mf = [0.0; R400_MEMORY_FEATURES];
        mf[0] = arm_f[0];
        mf[1] = arm_f[1];
        mf[2] = arm_f[2];
        mf[3] = arm_f[3];
        for i in 0..3 {
            let s0 = state.r400_lags[i * 7];
            mf[4 + i] = s0 * s0.abs();
            mf[7 + i] = s0 * s0;
        }
        for i in 0..4 {
            mf[10 + i] = gate * arm_f[i];
        }
        for i in 0..6 {
            mf[14 + i] = gate * state.r400_lags[1 + i] * 0.1;
            mf[20 + i] = gate * state.r400_lags[7 + 1 + i] * 0.1;
        }

        let mut msum = [0.0; OUTPUTS];
        for f_idx in 0..R400_MEMORY_FEATURES {
            let xf = mf[f_idx];
            let base = f_idx * OUTPUTS;
            for o in 0..OUTPUTS {
                msum[o] += xf * r400.memory_weights[base + o];
            }
        }
        for o in 0..OUTPUTS {
            xyz[o] += 0.001 * msum[o];
        }

        let r = positive(q) / (r400.vertical_level * r400.vertical_level);
        let weight = 1.0 / (1.0 + r * r);
        for i in 0..POINTS {
            let k = 3 * i + 1;
            xyz[k] += weight * ((1.0 + r400.vertical[i]) * base_xyz[k] - xyz[k]);
        }

        let mut sf = [0.0; R400_STATE_FEATURES];
        for i in 0..DOF {
            sf[i] = saturate(z[i] / 0.009);
            sf[DOF + i] = saturate(v[i] / 0.28);
        }
        sf[10] = p;
        sf[11] = a0;
        sf[12] = b0;
        sf[13] = l30;
        sf[14] = p.abs() * p;
        sf[15] = p * p;
        for i in 0..6 {
            sf[16 + i] = 0.1 * state.r400_lags[1 + i];
            sf[22 + i] = 0.1 * state.r400_lags[7 + 1 + i];
        }
        let mut ssum = [0.0; OUTPUTS];
        for f_idx in 0..R400_STATE_FEATURES {
            let xf = sf[f_idx];
            let base = f_idx * OUTPUTS;
            for o in 0..OUTPUTS {
                ssum[o] += xf * r400.state_weights[base + o];
            }
        }
        for o in 0..OUTPUTS {
            xyz[o] += 0.001 * ssum[o];
        }

        let s = q / 16.0;
        let ratio = 1.0 - r400.vertical_soften / (1.0 + s * s);
        for i in 0..POINTS {
            xyz[3 * i + 1] *= ratio;
        }
    }

    // 3. History
    let hf = history_features(&d, p);
    if state.has_history == 0 {
        state.hist_last = hf;
        for l in 0..3 {
            for j in 0..HISTORY_BASE_FEATURES {
                state.hist_single[l * HISTORY_BASE_FEATURES + j] = hf[j];
                state.hist_triple[l * HISTORY_BASE_FEATURES + j] = hf[j];
            }
        }
        state.has_history = 1;
    } else {
        for l in 0..3 {
            let q = dt / HIST_LAGS[l];
            let e = (-q).exp();
            let m = -(-q).exp_m1() / q;
            let base = l * HISTORY_BASE_FEATURES;
            for j in 0..HISTORY_BASE_FEATURES {
                let y0 = state.hist_single[base + j];
                state.hist_single[base + j] = e * y0 + (m - e) * state.hist_last[j] + (1.0 - m) * hf[j];
            }
        }
        let qc = dt / HIST_CASCADE;
        let ec = (-qc).exp();
        let mc = -(-qc).exp_m1() / qc;
        for j in 0..HISTORY_BASE_FEATURES {
            let mut before = state.hist_last[j];
            let mut now = hf[j];
            for stage in 0..3 {
                let idx = stage * HISTORY_BASE_FEATURES + j;
                let prev = state.hist_triple[idx];
                let next = ec * prev + (mc - ec) * before + (1.0 - mc) * now;
                before = prev;
                now = next;
                state.hist_triple[idx] = next;
            }
        }
        state.hist_last = hf;
    }

    let mut hsum = [0.0; OUTPUTS];
    for l in 0..3 {
        for j in 0..HISTORY_BASE_FEATURES {
            let f_idx = l * HISTORY_BASE_FEATURES + j;
            let xf = state.hist_single[f_idx];
            let wbase = f_idx * OUTPUTS;
            for o in 0..OUTPUTS {
                hsum[o] += xf * c.history_weights[wbase + o];
            }
        }
    }
    for j in 0..HISTORY_BASE_FEATURES {
        let f_idx = 3 * HISTORY_BASE_FEATURES + j;
        let xf = state.hist_triple[2 * HISTORY_BASE_FEATURES + j];
        let wbase = f_idx * OUTPUTS;
        for o in 0..OUTPUTS {
            hsum[o] += xf * c.history_weights[wbase + o];
        }
    }
    let _ = HISTORY_TOTAL_FEATURES;
    let cap = c.history_cap_mm;
    for o in 0..OUTPUTS {
        let sum = hsum[o];
        let low = if sum < cap { sum } else { cap };
        let clamped = if low > -cap { low } else { -cap };
        xyz[o] += 0.001 * clamped;
    }

    let sign = if is_right { -1.0 } else { 1.0 };
    for i in 0..POINTS {
        out.points[3 * i] = sign * xyz[3 * i];
        out.points[3 * i + 1] = xyz[3 * i + 1];
        out.points[3 * i + 2] = xyz[3 * i + 2];
    }
}

/// Apply sparse `VertexMap` weights to one vertex `v`.
#[inline(always)]
pub fn apply_vertex_one(
    starts: &[u32],
    point_indices: &[u32],
    weights: &[f64],
    displacement: &[f64; OUTPUTS],
    size: f64,
    rotation: Option<&[f64; 9]>,
    v: usize,
) -> [f64; 3] {
    let start = starts[v] as usize;
    let end = starts[v + 1] as usize;
    let mut sum = [0.0; 3];
    let mut idx = start;
    while idx < end {
        let p = point_indices[idx] as usize;
        let w = weights[idx];
        sum[0] += w * displacement[3 * p];
        sum[1] += w * displacement[3 * p + 1];
        sum[2] += w * displacement[3 * p + 2];
        idx += 1;
    }
    let local = [size * sum[0], size * sum[1], size * sum[2]];
    match rotation {
        Some(r) => [
            r[0] * local[0] + r[1] * local[1] + r[2] * local[2],
            r[3] * local[0] + r[4] * local[1] + r[5] * local[2],
            r[6] * local[0] + r[7] * local[1] + r[8] * local[2],
        ],
        None => local,
    }
}
