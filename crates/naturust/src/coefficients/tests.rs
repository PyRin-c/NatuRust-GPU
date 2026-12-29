use std::path::PathBuf;
use std::ptr;

use super::{case_len, coefficients, Coefficients, BINARY, HEADER, OUTPUTS};
use crate::{Condition, Point, Volume};

enum Json {
    Number(f64),
    Text(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn parse(text: &str) -> Json {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            at: 0,
        };
        parser.value()
    }

    fn get(&self, path: &str) -> &Json {
        path.split('.').fold(self, |json, key| match json {
            Json::Object(fields) => &fields.iter().find(|(k, _)| k == key).unwrap().1,
            _ => panic!("{key} is not in an object"),
        })
    }

    fn items(&self) -> &[Json] {
        match self {
            Json::Array(items) => items,
            _ => panic!("not an array"),
        }
    }

    fn number(&self) -> f64 {
        match self {
            Json::Number(x) => *x,
            _ => panic!("not a number"),
        }
    }

    fn numbers(&self) -> Vec<f64> {
        self.items().iter().map(Json::number).collect()
    }

    fn rows(&self) -> Vec<Vec<f64>> {
        self.items().iter().map(Json::numbers).collect()
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn peek(&mut self) -> u8 {
        while self.bytes[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
        self.bytes[self.at]
    }

    fn expect(&mut self, byte: u8) {
        assert_eq!(self.peek(), byte, "at byte {}", self.at);
        self.at += 1;
    }

    fn value(&mut self) -> Json {
        match self.peek() {
            b'{' => {
                self.at += 1;
                let mut fields = Vec::new();
                while self.peek() != b'}' {
                    let Json::Text(key) = self.value() else {
                        panic!("object key is not a string")
                    };
                    self.expect(b':');
                    fields.push((key, self.value()));
                    if self.peek() == b',' {
                        self.at += 1;
                    }
                }
                self.at += 1;
                Json::Object(fields)
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                while self.peek() != b']' {
                    items.push(self.value());
                    if self.peek() == b',' {
                        self.at += 1;
                    }
                }
                self.at += 1;
                Json::Array(items)
            }
            b'"' => {
                let start = self.at + 1;
                let end = start + self.bytes[start..].iter().position(|&b| b == b'"').unwrap();
                self.at = end + 1;
                Json::Text(String::from_utf8(self.bytes[start..end].to_vec()).unwrap())
            }
            _ => {
                let start = self.at;
                while matches!(
                    self.bytes[self.at],
                    b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'
                ) {
                    self.at += 1;
                }
                let text = std::str::from_utf8(&self.bytes[start..self.at]).unwrap();
                Json::Number(text.parse().unwrap())
            }
        }
    }
}

fn load(volume: Volume, condition: Condition) -> Json {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../src/natupy/data")
        .join(format!("{}_{}.json", volume.ml(), condition));
    Json::parse(&std::fs::read_to_string(&path).unwrap())
}

struct Case<'a> {
    name: String,
    json: &'a Json,
}

impl Case<'_> {
    fn same(&self, what: &str, got: f64, want: f64) {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{} {what}: got {got:e}, want {want:e}",
            self.name
        );
    }

    fn same_all(&self, what: &str, got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "{} {what}: length", self.name);
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            self.same(&format!("{what}[{i}]"), g, w);
        }
    }

    fn same_rows<const C: usize>(&self, what: &str, got: &[[f64; C]], path: &str) {
        let want = self.json.get(path).rows();
        assert_eq!(got.len(), want.len(), "{} {what}: rows", self.name);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            self.same_all(&format!("{what}[{i}]"), g, w);
        }
    }

    fn same_number(&self, got: f64, path: &str) {
        self.same(path, got, self.json.get(path).number());
    }

    fn same_columns(&self, what: &str, got: &[f64], want: &[Vec<f64>]) {
        assert_eq!(want.len(), OUTPUTS, "{} {what}: outputs", self.name);
        let features = want[0].len();
        assert_eq!(
            got.len(),
            OUTPUTS * features,
            "{} {what}: length",
            self.name
        );
        for (output, row) in want.iter().enumerate() {
            for (feature, &w) in row.iter().enumerate() {
                let g = got[feature * OUTPUTS + output];
                self.same(&format!("{what}[{output}][{feature}]"), g, w);
            }
        }
    }

    fn check(&self, c: &Coefficients) {
        let d = &c.dynamics;
        self.same_all(
            "center",
            &d.center,
            &self.json.get("dynamics.center").numbers(),
        );
        self.same_rows("force", &d.force, "dynamics.force");
        self.same_rows("spin", &d.spin, "dynamics.spin");
        self.same_rows("spin_squared", &d.spin_squared, "dynamics.spin_squared");
        self.same_all("arm", &d.arm, &self.json.get("dynamics.arm").numbers());
        self.same_rows("stiffness", &d.stiffness, "dynamics.stiffness");
        self.same_rows("damping", &d.damping, "dynamics.damping");
        let straps = self.json.get("dynamics.straps").items();
        assert_eq!(straps.len(), d.straps.len());
        for (i, (got, want)) in d.straps.iter().zip(straps).enumerate() {
            self.same_all(
                &format!("straps[{i}].direction"),
                &got.direction,
                &want.get("direction").numbers(),
            );
            self.same(
                &format!("straps[{i}].slack"),
                got.slack,
                want.get("slack").number(),
            );
            self.same(
                &format!("straps[{i}].damping"),
                got.damping,
                want.get("damping").number(),
            );
        }
        self.same_number(d.corner, "dynamics.corner");
        self.same_number(d.stop_radius, "dynamics.stop.radius");
        self.same_number(d.stop_stiffness, "dynamics.stop.stiffness");

        let r = &c.readout;
        self.same_number(r.bend_limit, "readout.bend_limit");
        let mut weights = Vec::new();
        for (i, point) in Point::ALL.into_iter().enumerate() {
            let p = format!("readout.points.{point:?}");
            self.same_all(
                &format!("{p}.rest"),
                &r.rest[i],
                &self.json.get(&format!("{p}.rest")).numbers(),
            );
            self.same_number(r.limit[i], &format!("{p}.limit"));
            weights.extend(self.json.get(&format!("{p}.weights")).rows());
        }
        assert_eq!(r.features, weights[0].len(), "{} features", self.name);
        self.same_columns("readout.weights", &r.weights, &weights);

        self.same_number(c.history.cap_mm, "history.cap_mm");
        self.same_columns(
            "history.weights",
            &c.history.weights,
            &self.json.get("history.weights").rows(),
        );

        let Some(x) = &c.readout400 else { return };
        self.same_all(
            "tau",
            &x.tau,
            &self.json.get("readout400.memory.tau").numbers(),
        );
        self.same_number(x.level, "readout400.memory.level");
        self.same_number(x.arm_weight, "readout400.memory.arm_weight");
        self.same_columns(
            "memory_weights",
            &x.memory_weights,
            &self.json.get("readout400.memory_weights").rows(),
        );
        self.same_all(
            "vertical",
            &x.vertical,
            &self.json.get("readout400.vertical").numbers(),
        );
        self.same_number(x.vertical_level, "readout400.vertical_level");
        self.same_columns(
            "state_weights",
            &x.state_weights,
            &self.json.get("readout400.state_weights").rows(),
        );
        self.same_number(x.vertical_soften, "readout400.vertical_soften");
    }
}

#[test]
fn every_value_has_the_bits_of_the_json_value() {
    for volume in Volume::ALL {
        for condition in Condition::ALL {
            let json = load(volume, condition);
            let case = Case {
                name: format!("{} mL {condition}", volume.ml()),
                json: &json,
            };
            case.check(coefficients(volume, condition));
        }
    }
}

#[test]
fn only_400_ml_bra_has_the_extra_readout() {
    for volume in Volume::ALL {
        for condition in Condition::ALL {
            let expected = (volume, condition) == (Volume::Ml400, Condition::Bra);
            assert_eq!(
                coefficients(volume, condition).readout400.is_some(),
                expected
            );
        }
    }
}

#[test]
fn each_case_is_decoded_once_and_shared() {
    let first = coefficients(Volume::Ml635_07, Condition::Sports);
    let again = std::thread::spawn(|| {
        coefficients(Volume::Ml635_07, Condition::Sports) as *const _ as usize
    })
    .join()
    .unwrap();
    assert_eq!(first as *const Coefficients as usize, again);
    assert!(!ptr::eq(
        first,
        coefficients(Volume::Ml635_07, Condition::Bikini)
    ));
}

#[test]
fn the_cases_fill_the_whole_file() {
    let values: usize = Volume::ALL
        .iter()
        .flat_map(|&v| Condition::ALL.map(|c| case_len(v, c)))
        .sum();
    assert_eq!(BINARY.len(), HEADER + 8 * values);
}
