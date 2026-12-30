//! Decodes `naturust/data/coefficients.bin` into the flat GPU tables (`[GpuCaseCoeffs; 36]` and
//! `GpuReadout400Coeffs`) once and caches them for all backends.

use std::sync::OnceLock;

use naturust::{Condition, Volume};

use crate::layout::{
    GpuCaseCoeffs, GpuReadout400Coeffs, CASES, FLAG_HAS_READOUT400, FLAG_IS_743_54,
    HISTORY_TOTAL_FEATURES, MAX_READOUT_FEATURES, OUTPUTS, POINTS, R400_MEMORY_FEATURES,
    R400_STATE_FEATURES,
};

static BINARY: &[u8] = include_bytes!("../../naturust/data/coefficients.bin");
const HEADER: usize = 12;

/// All 36 cases packed in GPU layout, plus the `400_bra` extra readout table.
pub struct PackedCoefficients {
    pub cases: Vec<GpuCaseCoeffs>,
    pub readout400: GpuReadout400Coeffs,
}

/// Returns the cached decoded GPU coefficient tables.
pub fn packed_coefficients() -> &'static PackedCoefficients {
    static TABLES: OnceLock<PackedCoefficients> = OnceLock::new();
    TABLES.get_or_init(decode_all)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn f64(&mut self) -> f64 {
        let (head, rest) = self.0.split_at(8);
        self.0 = rest;
        f64::from_le_bytes(head.try_into().expect("8 bytes"))
    }

    fn fill(&mut self, dst: &mut [f64]) {
        for slot in dst {
            *slot = self.f64();
        }
    }

    fn skip(&mut self, count: usize) {
        self.0 = &self.0[count * 8..];
    }
}

fn decode_all() -> PackedCoefficients {
    let word = |at: usize| u32::from_le_bytes(BINARY[at..at + 4].try_into().expect("4 bytes"));
    assert_eq!(&BINARY[..4], b"NATR", "coefficients.bin: bad magic");
    assert_eq!(
        (word(4), word(8)),
        (1, CASES as u32),
        "coefficients.bin: bad header"
    );

    let mut r = Reader(&BINARY[HEADER..]);
    let mut cases = Vec::with_capacity(CASES);
    let mut readout400: Option<GpuReadout400Coeffs> = None;

    for &volume in &Volume::ALL {
        let is_743_54 = volume == Volume::Ml743_54;
        let features = if is_743_54 { 21 } else { 31 };

        for &condition in &Condition::ALL {
            let has_r400 = (volume, condition) == (Volume::Ml400, Condition::Bra);
            let mut flags = 0u32;
            if is_743_54 {
                flags |= FLAG_IS_743_54;
            }
            if has_r400 {
                flags |= FLAG_HAS_READOUT400;
            }

            let mut c = GpuCaseCoeffs {
                flags,
                readout_features: features as u32,
                center: [0.0; 3],
                corner: 0.0,
                stop_radius: 0.0,
                stop_stiffness: 0.0,
                force: [0.0; 15],
                spin: [0.0; 15],
                spin_squared: [0.0; 30],
                arm: [0.0; 5],
                stiffness: [0.0; 25],
                damping: [0.0; 25],
                strap_dir: [0.0; 60],
                strap_slack: [0.0; 12],
                strap_damping: [0.0; 12],
                bend_limit: 0.0,
                readout_limit: [0.0; 19],
                readout_weights: [0.0; MAX_READOUT_FEATURES * OUTPUTS],
                history_cap_mm: 0.0,
                history_weights: [0.0; HISTORY_TOTAL_FEATURES * OUTPUTS],
            };

            // Dynamics
            r.fill(&mut c.center);
            r.fill(&mut c.force);
            r.fill(&mut c.spin);
            r.fill(&mut c.spin_squared);
            r.fill(&mut c.arm);
            r.fill(&mut c.stiffness);
            r.fill(&mut c.damping);
            for s in 0..12 {
                r.fill(&mut c.strap_dir[s * 5..(s + 1) * 5]);
                c.strap_slack[s] = r.f64();
                c.strap_damping[s] = r.f64();
            }
            c.corner = r.f64();
            c.stop_radius = r.f64();
            c.stop_stiffness = r.f64();

            // Readout
            c.bend_limit = r.f64();
            // Skip `rest: [[f64; 3]; 19]` (not needed for displacement step; available via SwayModel::rest).
            r.skip(POINTS * 3);
            r.fill(&mut c.readout_limit);
            r.fill(&mut c.readout_weights[..features * OUTPUTS]);

            // History
            c.history_cap_mm = r.f64();
            r.fill(&mut c.history_weights);

            // Optional Readout400 (only for 400 mL + Bra)
            if has_r400 {
                let mut r4 = GpuReadout400Coeffs {
                    tau: [0.0; 3],
                    level: 0.0,
                    arm_weight: 0.0,
                    vertical_level: 0.0,
                    vertical_soften: 0.0,
                    vertical: [0.0; 19],
                    memory_weights: [0.0; R400_MEMORY_FEATURES * OUTPUTS],
                    state_weights: [0.0; R400_STATE_FEATURES * OUTPUTS],
                };
                r.fill(&mut r4.tau);
                r4.level = r.f64();
                r4.arm_weight = r.f64();
                r.fill(&mut r4.memory_weights);
                r.fill(&mut r4.vertical);
                r4.vertical_level = r.f64();
                r.fill(&mut r4.state_weights);
                r4.vertical_soften = r.f64();
                readout400 = Some(r4);
            }

            cases.push(c);
        }
    }

    assert!(r.0.is_empty(), "coefficients.bin: trailing bytes");
    PackedCoefficients {
        cases,
        readout400: readout400.expect("400_bra readout400 case missing"),
    }
}
