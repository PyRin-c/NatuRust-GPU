// NatuRust f64 SIMT CUDA kernels (matches crates/naturust-gpu/src/layout.rs & kernel_core.rs).
#include <math.h>
#include <stdint.h>

static constexpr int DOF = 5;
static constexpr int STRAPS = 12;
static constexpr int POINTS = 19;
static constexpr int OUTPUTS = 57;
static constexpr int MAX_READOUT_FEATURES = 31;
static constexpr int HISTORY_BASE_FEATURES = 49;
static constexpr int HISTORY_TOTAL_FEATURES = 196;
static constexpr int R400_MEMORY_FEATURES = 26;
static constexpr int R400_STATE_FEATURES = 28;

static constexpr uint32_t FLAG_IS_743_54 = 1u << 0;
static constexpr uint32_t FLAG_HAS_READOUT400 = 1u << 1;

static constexpr double GRAVITY = 9.80665;
static constexpr double MAX_STEP = 0.002;
static constexpr double FORCE_LAG = 0.015;
static constexpr double ENERGY_LAG = 0.13;
static constexpr double HIST_CASCADE = 0.030;

struct GpuCaseCoeffs {
    uint32_t flags;
    uint32_t readout_features;

    double center[3];
    double corner;
    double stop_radius;
    double stop_stiffness;

    double force[15];
    double spin[15];
    double spin_squared[30];
    double arm[5];
    double stiffness[25];
    double damping[25];
    double strap_dir[60];
    double strap_slack[12];
    double strap_damping[12];

    double bend_limit;
    double readout_limit[19];
    double readout_weights[MAX_READOUT_FEATURES * OUTPUTS];

    double history_cap_mm;
    double history_weights[HISTORY_TOTAL_FEATURES * OUTPUTS];
};

struct GpuReadout400Coeffs {
    double tau[3];
    double level;
    double arm_weight;
    double vertical_level;
    double vertical_soften;
    double vertical[19];
    double memory_weights[R400_MEMORY_FEATURES * OUTPUTS];
    double state_weights[R400_STATE_FEATURES * OUTPUTS];
};

struct GpuModelState {
    uint32_t case_id;
    uint32_t side;
    uint32_t has_last;
    uint32_t has_history;
    uint32_t has_r400;
    uint32_t _pad;

    double softness;
    double damping;

    double z[DOF];
    double v[DOF];
    double force[3];
    double last_d[9];
    double last_p;

    double hist_last[HISTORY_BASE_FEATURES];
    double hist_single[3 * HISTORY_BASE_FEATURES];
    double hist_triple[3 * HISTORY_BASE_FEATURES];

    double r400_last_x[7];
    double r400_last_energy;
    double r400_energy;
    double r400_lags[21];
};

struct GpuStepInput {
    double d[9];
    double arm;
};

struct GpuStepOutput {
    double points[OUTPUTS];
};

static_assert(sizeof(GpuModelState) == 3208, "GpuModelState size mismatch with Rust");
static_assert(sizeof(GpuStepInput) == 80, "GpuStepInput size mismatch with Rust");
static_assert(sizeof(GpuStepOutput) == 456, "GpuStepOutput size mismatch with Rust");

__device__ __forceinline__ void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ __forceinline__ double saturate(double x) {
    return x / sqrt(1.0 + x * x);
}

__device__ __forceinline__ double bend(double t, double limit) {
    double r = t / limit;
    return t / sqrt(1.0 + r * r);
}

__device__ __forceinline__ double hinge(double x, double w) {
    return 0.5 * (x + sqrt(x * x + w * w));
}

__device__ __forceinline__ double hinge_slope(double x, double w) {
    return 0.5 * (1.0 + x / sqrt(x * x + w * w));
}

__device__ __forceinline__ double positive(double x) {
    return x > 0.0 ? x : 0.0;
}

__device__ __forceinline__ double lag_scalar(double y, double u0, double u1, double dt, double tau) {
    double q = dt / tau;
    double e = exp(-q);
    double m = -expm1(-q) / q;
    return e * y + (m - e) * u0 + (1.0 - m) * u1;
}

__device__ __forceinline__ void force_at_rest(const GpuCaseCoeffs* c, const double d[9], double out[3]) {
    double r[3] = {c->center[0], c->center[1], c->center[2]};
    double w[3] = {d[3], d[4], d[5]};
    double a[3] = {d[6], d[7], d[8]};
    double euler[3], wr[3], cent[3];
    cross3(a, r, euler);
    cross3(w, r, wr);
    cross3(w, wr, cent);
    out[0] = d[0] - euler[0] - cent[0];
    out[1] = d[1] - euler[1] - cent[1] + GRAVITY;
    out[2] = d[2] - euler[2] - cent[2];
}

__device__ __forceinline__ void solve_5x5(double m[DOF][DOF], double y[DOF], double x[DOF]) {
    for (int k = 0; k < DOF; ++k) {
        for (int j = k + 1; j < DOF; ++j) {
            double q = m[j][k] / m[k][k];
            for (int i = k; i < DOF; ++i) {
                m[j][i] -= q * m[k][i];
            }
            y[j] -= q * y[k];
        }
    }
    for (int k = DOF - 1; k >= 0; --k) {
        double sum = 0.0;
        for (int j = k + 1; j < DOF; ++j) {
            sum += m[k][j] * x[j];
        }
        x[k] = (y[k] - sum) / m[k][k];
    }
}

__device__ __forceinline__ void dynamics_substep(
    const GpuCaseCoeffs* c,
    GpuModelState* st,
    double h,
    const double drive[9],
    double arm
) {
    double z[DOF], v[DOF];
    for (int k = 0; k < DOF; ++k) {
        z[k] = st->z[k];
        v[k] = st->v[k];
    }
    double f[3] = {drive[0], drive[1], drive[2]};
    double w[3] = {drive[3], drive[4], drive[5]};
    double a[3] = {drive[6], drive[7], drive[8]};

    double r[3], rv[3];
    for (int i = 0; i < 3; ++i) {
        double sr = 0.0, srv = 0.0;
        for (int k = 0; k < DOF; ++k) {
            double fk = c->force[k * 3 + i];
            sr += fk * z[k];
            srv += fk * v[k];
        }
        r[i] = c->center[i] + sr;
        rv[i] = srv;
    }

    double euler[3], wr[3], cent[3], cor[3];
    cross3(a, r, euler);
    cross3(w, r, wr);
    cross3(w, wr, cent);
    cross3(w, rv, cor);
    double u[3] = {
        f[0] - euler[0] - cent[0] - 2.0 * cor[0],
        f[1] - euler[1] - cent[1] - 2.0 * cor[1] + GRAVITY,
        f[2] - euler[2] - cent[2] - 2.0 * cor[2]
    };

    double ww[6] = {
        w[0] * w[0], w[1] * w[1], w[2] * w[2],
        w[0] * w[1], w[1] * w[2], w[0] * w[2]
    };

    double softness = st->softness;
    double damping = st->damping;
    double k_soft = 1.0 / sqrt(softness);

    double g[DOF];
    double m[DOF][DOF];
    for (int k = 0; k < DOF; ++k) {
        double ss = 0.0;
        for (int j = 0; j < 6; ++j) {
            ss += c->spin_squared[k * 6 + j] * ww[j];
        }
        double fu = 0.0;
        for (int i = 0; i < 3; ++i) {
            fu += c->force[k * 3 + i] * u[i] + c->spin[k * 3 + i] * a[i];
        }
        double kz = 0.0;
        for (int j = 0; j < DOF; ++j) {
            kz += (c->stiffness[k * DOF + j] / softness) * z[j];
            double diag = (k == j) ? 1.0 : 0.0;
            m[k][j] = diag + h * (c->damping[k * DOF + j] * damping);
        }
        g[k] = c->arm[k] * arm + ss + fu - kz;
    }

    for (int s = 0; s < STRAPS; ++s) {
        double d_strap[DOF];
        double dot_dz = 0.0;
        for (int k = 0; k < DOF; ++k) {
            double dk = c->strap_dir[s * DOF + k] * k_soft;
            d_strap[k] = dk;
            dot_dz += dk * z[k];
        }
        double slack = c->strap_slack[s];
        double preload = hinge(-slack, c->corner);
        double stretch = dot_dz - slack;
        double tension = hinge(stretch, c->corner) - preload;
        double hd = h * (c->strap_damping[s] * damping) * hinge_slope(stretch, c->corner);
        for (int k = 0; k < DOF; ++k) {
            g[k] -= d_strap[k] * tension;
            for (int j = 0; j < DOF; ++j) {
                m[k][j] += hd * d_strap[k] * d_strap[j];
            }
        }
    }

    double z2 = 0.0;
    for (int k = 0; k < DOF; ++k) {
        z2 += z[k] * z[k];
    }
    double size = sqrt(z2);
    if (size > c->stop_radius) {
        for (int k = 0; k < DOF; ++k) {
            g[k] -= c->stop_stiffness * (size - c->stop_radius) / size * z[k];
        }
    }

    double rhs[DOF], new_v[DOF];
    for (int k = 0; k < DOF; ++k) {
        rhs[k] = v[k] + h * g[k];
    }
    solve_5x5(m, rhs, new_v);
    for (int k = 0; k < DOF; ++k) {
        st->v[k] = new_v[k];
        st->z[k] = z[k] + h * new_v[k];
    }
}

__device__ __forceinline__ void history_features(const double d[9], double p, double hf[HISTORY_BASE_FEATURES]) {
    double a = saturate(d[0] / 5.0);
    double b = saturate((d[1] + GRAVITY) / 5.0);
    double c = saturate(d[2] / 5.0);
    double u = saturate(d[3] / 2.5);
    double v = saturate(d[4] / 2.5);
    double w = saturate(d[5] / 2.5);
    double x = saturate(d[6] / 25.0);
    double y = saturate(d[7] / 25.0);
    double z = saturate(d[8] / 25.0);

    hf[0] = a;
    hf[1] = b;
    hf[2] = c;
    hf[3] = p;
    hf[4] = p * fabs(p);
    hf[5] = p * p;
    hf[6] = b * fabs(b);
    hf[7] = a * a;
    hf[8] = c * c;
    hf[9] = b * p;
    hf[10] = u;
    hf[11] = v;
    hf[12] = w;
    hf[13] = x;
    hf[14] = y;
    hf[15] = z;
    hf[16] = v * v;
    hf[17] = v * w;
    hf[18] = u * v;
    hf[19] = u * u;
    hf[20] = w * w;
    hf[21] = y * y;
    hf[22] = y * v;
    hf[23] = v * p;
    hf[24] = y * p;
    hf[25] = u * p;
    hf[26] = w * p;
    hf[27] = v * a;
    hf[28] = v * b;
    hf[29] = v * c;
    hf[30] = y * a;
    hf[31] = y * b;
    hf[32] = y * c;
    hf[33] = fabs(v) * v;
    hf[34] = fabs(y) * y;
    hf[35] = y * z;
    hf[36] = v * z;
    hf[37] = y * w;
    hf[38] = x * v;
    hf[39] = v * v * v;
    hf[40] = v * v * y;
    hf[41] = y * y * v;
    hf[42] = b * b;
    hf[43] = b * c;
    hf[44] = a * c;
    hf[45] = a * b;
    hf[46] = p * a;
    hf[47] = p * c;
    hf[48] = p * y * y;
}

extern "C" __global__ void step_models_kernel(
    const GpuCaseCoeffs* __restrict__ cases,
    const GpuReadout400Coeffs* __restrict__ r400,
    GpuModelState* __restrict__ states,
    const GpuStepInput* __restrict__ inputs,
    GpuStepOutput* __restrict__ outputs,
    double dt,
    uint32_t model_count
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= model_count) {
        return;
    }

    GpuModelState* st = &states[idx];
    const GpuCaseCoeffs* c = &cases[st->case_id];
    const GpuStepInput inp = inputs[idx];

    double d[9];
    for (int k = 0; k < 9; ++k) {
        d[k] = inp.d[k];
    }
    double p = inp.arm;
    bool is_right = (st->side != 0u);
    if (is_right) {
        d[0] = -d[0];
        d[4] = -d[4];
        d[5] = -d[5];
        d[7] = -d[7];
        d[8] = -d[8];
        p = -p;
    }

    if (st->has_last != 0u) {
        double d0[9];
        for (int k = 0; k < 9; ++k) {
            d0[k] = st->last_d[k];
        }
        double p0 = st->last_p;
        double n_f = ceil(dt / MAX_STEP - 1e-9);
        int n = (n_f < 1.0) ? 1 : (int)n_f;
        double h = dt / (double)n;
        for (int i = 0; i < n; ++i) {
            double q = ((double)i + 0.5) / (double)n;
            double drive[9];
            for (int k = 0; k < 9; ++k) {
                drive[k] = d0[k] + (d[k] - d0[k]) * q;
            }
            dynamics_substep(c, st, h, drive, p0 + (p - p0) * q);
        }
        if ((c->flags & FLAG_IS_743_54) == 0u) {
            double f0[3], f1[3];
            force_at_rest(c, d0, f0);
            force_at_rest(c, d, f1);
            for (int i = 0; i < 3; ++i) {
                st->force[i] = lag_scalar(st->force[i], f0[i], f1[i], dt, FORCE_LAG);
            }
        }
    }
    for (int k = 0; k < 9; ++k) {
        st->last_d[k] = d[k];
    }
    st->last_p = p;
    st->has_last = 1u;

    // 1. Base readout
    double rf[MAX_READOUT_FEATURES];
    for (int k = 0; k < DOF; ++k) {
        rf[k] = st->z[k];
    }
    rf[DOF] = p;
    double bent[DOF];
    for (int k = 0; k < DOF; ++k) {
        bent[k] = bend(st->z[k], c->bend_limit);
    }
    int n_pos = DOF + 1;
    for (int i = 0; i < DOF; ++i) {
        for (int j = i; j < DOF; ++j) {
            rf[n_pos++] = bent[i] * bent[j];
        }
    }
    int n_feat = (int)c->readout_features;
    if (n_feat == MAX_READOUT_FEATURES) {
        rf[n_pos++] = p * fabs(p);
        rf[n_pos++] = p * p;
        for (int k = 0; k < DOF; ++k) {
            rf[n_pos++] = bend(st->v[k], 0.9);
        }
        for (int i = 0; i < 3; ++i) {
            rf[n_pos++] = bend(st->force[i], 23.0);
        }
    }

    double xyz[OUTPUTS];
    for (int o = 0; o < OUTPUTS; ++o) {
        double acc = 0.0;
        for (int f_idx = 0; f_idx < n_feat; ++f_idx) {
            acc += rf[f_idx] * c->readout_weights[f_idx * OUTPUTS + o];
        }
        xyz[o] = acc;
    }
    for (int pt = 0; pt < POINTS; ++pt) {
        int o0 = 3 * pt;
        double dx = xyz[o0];
        double dy = xyz[o0 + 1];
        double dz = xyz[o0 + 2];
        double size = sqrt(dx * dx + dy * dy + dz * dz);
        double cap = c->readout_limit[pt];
        if (size > cap) {
            double scale = cap + 0.5 * cap * (1.0 - exp(-(size - cap) / (0.5 * cap)));
            xyz[o0] = dx * scale / size;
            xyz[o0 + 1] = dy * scale / size;
            xyz[o0 + 2] = dz * scale / size;
        }
    }

    // 2. Optional Readout400 (only 400 mL + Bra)
    if ((c->flags & FLAG_HAS_READOUT400) != 0u) {
        double base_y[POINTS];
        for (int i = 0; i < POINTS; ++i) {
            base_y[i] = xyz[3 * i + 1];
        }
        double x[7] = {
            p, d[0], d[1] + GRAVITY, d[2],
            d[6] * 0.1, d[7] * 0.1, d[8] * 0.1
        };
        double energy = 0.0;
        for (int i = 1; i < 7; ++i) {
            energy += x[i] * x[i];
        }
        energy += r400->arm_weight * p * p;

        if (st->has_r400 == 0u) {
            for (int j = 0; j < 7; ++j) {
                st->r400_last_x[j] = x[j];
            }
            st->r400_last_energy = energy;
            st->r400_energy = energy;
            for (int l = 0; l < 3; ++l) {
                for (int j = 0; j < 7; ++j) {
                    st->r400_lags[l * 7 + j] = x[j];
                }
            }
            st->has_r400 = 1u;
        } else {
            double new_energy = lag_scalar(st->r400_energy, st->r400_last_energy, energy, dt, ENERGY_LAG);
            for (int l = 0; l < 3; ++l) {
                double tau = r400->tau[l];
                for (int j = 0; j < 7; ++j) {
                    int li = l * 7 + j;
                    st->r400_lags[li] = lag_scalar(st->r400_lags[li], st->r400_last_x[j], x[j], dt, tau);
                }
            }
            for (int j = 0; j < 7; ++j) {
                st->r400_last_x[j] = x[j];
            }
            st->r400_last_energy = energy;
            st->r400_energy = new_energy;
        }

        double q = st->r400_energy;
        double gate = 1.0 / (1.0 + positive(q) / (r400->level * r400->level));
        double a0 = st->r400_lags[0];
        double b0 = st->r400_lags[7];
        double l30 = st->r400_lags[14];
        double arm_f[4] = {a0, b0, l30, p - a0};

        double mf[R400_MEMORY_FEATURES];
        for (int i = 0; i < 4; ++i) mf[i] = arm_f[i];
        for (int i = 0; i < 3; ++i) {
            double s0 = st->r400_lags[i * 7];
            mf[4 + i] = s0 * fabs(s0);
            mf[7 + i] = s0 * s0;
        }
        for (int i = 0; i < 4; ++i) mf[10 + i] = gate * arm_f[i];
        for (int i = 0; i < 6; ++i) {
            mf[14 + i] = gate * st->r400_lags[1 + i] * 0.1;
            mf[20 + i] = gate * st->r400_lags[8 + i] * 0.1;
        }

        for (int o = 0; o < OUTPUTS; ++o) {
            double acc = 0.0;
            for (int f_idx = 0; f_idx < R400_MEMORY_FEATURES; ++f_idx) {
                acc += mf[f_idx] * r400->memory_weights[f_idx * OUTPUTS + o];
            }
            xyz[o] += 0.001 * acc;
        }

        double rv = positive(q) / (r400->vertical_level * r400->vertical_level);
        double weight = 1.0 / (1.0 + rv * rv);
        for (int i = 0; i < POINTS; ++i) {
            int k = 3 * i + 1;
            xyz[k] += weight * ((1.0 + r400->vertical[i]) * base_y[i] - xyz[k]);
        }

        double sf[R400_STATE_FEATURES];
        for (int i = 0; i < DOF; ++i) {
            sf[i] = saturate(st->z[i] / 0.009);
            sf[DOF + i] = saturate(st->v[i] / 0.28);
        }
        sf[10] = p;
        sf[11] = a0;
        sf[12] = b0;
        sf[13] = l30;
        sf[14] = fabs(p) * p;
        sf[15] = p * p;
        for (int i = 0; i < 6; ++i) {
            sf[16 + i] = 0.1 * st->r400_lags[1 + i];
            sf[22 + i] = 0.1 * st->r400_lags[8 + i];
        }
        for (int o = 0; o < OUTPUTS; ++o) {
            double acc = 0.0;
            for (int f_idx = 0; f_idx < R400_STATE_FEATURES; ++f_idx) {
                acc += sf[f_idx] * r400->state_weights[f_idx * OUTPUTS + o];
            }
            xyz[o] += 0.001 * acc;
        }

        double s = q / 16.0;
        double ratio = 1.0 - r400->vertical_soften / (1.0 + s * s);
        for (int i = 0; i < POINTS; ++i) {
            xyz[3 * i + 1] *= ratio;
        }
    }

    // 3. History
    double hf[HISTORY_BASE_FEATURES];
    history_features(d, p, hf);
    if (st->has_history == 0u) {
        for (int j = 0; j < HISTORY_BASE_FEATURES; ++j) {
            st->hist_last[j] = hf[j];
            for (int l = 0; l < 3; ++l) {
                st->hist_single[l * HISTORY_BASE_FEATURES + j] = hf[j];
                st->hist_triple[l * HISTORY_BASE_FEATURES + j] = hf[j];
            }
        }
        st->has_history = 1u;
    } else {
        const double hist_lags[3] = {0.018, 0.075, 0.24};
        for (int l = 0; l < 3; ++l) {
            double q = dt / hist_lags[l];
            double e = exp(-q);
            double m = -expm1(-q) / q;
            int base = l * HISTORY_BASE_FEATURES;
            for (int j = 0; j < HISTORY_BASE_FEATURES; ++j) {
                double y0 = st->hist_single[base + j];
                st->hist_single[base + j] = e * y0 + (m - e) * st->hist_last[j] + (1.0 - m) * hf[j];
            }
        }
        double qc = dt / HIST_CASCADE;
        double ec = exp(-qc);
        double mc = -expm1(-qc) / qc;
        for (int j = 0; j < HISTORY_BASE_FEATURES; ++j) {
            double before = st->hist_last[j];
            double now = hf[j];
            for (int stage = 0; stage < 3; ++stage) {
                int sidx = stage * HISTORY_BASE_FEATURES + j;
                double prev = st->hist_triple[sidx];
                double next = ec * prev + (mc - ec) * before + (1.0 - mc) * now;
                before = prev;
                now = next;
                st->hist_triple[sidx] = next;
            }
        }
        for (int j = 0; j < HISTORY_BASE_FEATURES; ++j) {
            st->hist_last[j] = hf[j];
        }
    }

    double cap = c->history_cap_mm;
    double sign = is_right ? -1.0 : 1.0;
    GpuStepOutput* out = &outputs[idx];
    for (int o = 0; o < OUTPUTS; ++o) {
        double acc = 0.0;
        for (int f_idx = 0; f_idx < 147; ++f_idx) {
            acc += st->hist_single[f_idx] * c->history_weights[f_idx * OUTPUTS + o];
        }
        for (int j = 0; j < HISTORY_BASE_FEATURES; ++j) {
            int f_idx = 147 + j;
            acc += st->hist_triple[98 + j] * c->history_weights[f_idx * OUTPUTS + o];
        }
        double low = (acc < cap) ? acc : cap;
        double clamped = (low > -cap) ? low : -cap;
        double val = xyz[o] + 0.001 * clamped;
        out->points[o] = ((o % 3) == 0) ? (sign * val) : val;
    }
}

extern "C" __global__ void reset_models_kernel(GpuModelState* __restrict__ states, uint32_t model_count) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= model_count) {
        return;
    }
    GpuModelState* st = &states[idx];
    st->has_last = 0u;
    st->has_history = 0u;
    st->has_r400 = 0u;
    for (int k = 0; k < DOF; ++k) {
        st->z[k] = 0.0;
        st->v[k] = 0.0;
    }
    for (int i = 0; i < 3; ++i) st->force[i] = 0.0;
    for (int i = 0; i < 9; ++i) st->last_d[i] = 0.0;
    st->last_p = 0.0;
    for (int i = 0; i < HISTORY_BASE_FEATURES; ++i) st->hist_last[i] = 0.0;
    for (int i = 0; i < 3 * HISTORY_BASE_FEATURES; ++i) {
        st->hist_single[i] = 0.0;
        st->hist_triple[i] = 0.0;
    }
    for (int i = 0; i < 7; ++i) st->r400_last_x[i] = 0.0;
    st->r400_last_energy = 0.0;
    st->r400_energy = 0.0;
    for (int i = 0; i < 21; ++i) st->r400_lags[i] = 0.0;
}

extern "C" __global__ void tune_model_kernel(
    GpuModelState* __restrict__ states,
    uint32_t index,
    uint32_t set_soft,
    double softness,
    uint32_t set_damp,
    double damping
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (set_soft != 0u) states[index].softness = softness;
        if (set_damp != 0u) states[index].damping = damping;
    }
}

extern "C" __global__ void apply_vertex_map_kernel(
    const uint32_t* __restrict__ starts,
    const uint32_t* __restrict__ point_indices,
    const double* __restrict__ weights,
    const double* __restrict__ displacement,
    double size,
    const double* __restrict__ rotation,
    uint32_t has_rotation,
    uint32_t vertex_count,
    double* __restrict__ out_xyz
) {
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vertex_count) {
        return;
    }
    uint32_t start = starts[v];
    uint32_t end = starts[v + 1];
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (uint32_t idx = start; idx < end; ++idx) {
        uint32_t p = point_indices[idx];
        double w = weights[idx];
        sx += w * displacement[3 * p];
        sy += w * displacement[3 * p + 1];
        sz += w * displacement[3 * p + 2];
    }
    double lx = size * sx;
    double ly = size * sy;
    double lz = size * sz;
    if (has_rotation != 0u) {
        out_xyz[3 * v]     = rotation[0] * lx + rotation[1] * ly + rotation[2] * lz;
        out_xyz[3 * v + 1] = rotation[3] * lx + rotation[4] * ly + rotation[5] * lz;
        out_xyz[3 * v + 2] = rotation[6] * lx + rotation[7] * ly + rotation[8] * lz;
    } else {
        out_xyz[3 * v]     = lx;
        out_xyz[3 * v + 1] = ly;
        out_xyz[3 * v + 2] = lz;
    }
}
