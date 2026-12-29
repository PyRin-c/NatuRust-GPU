use std::fmt;
use std::ops::{Index, RangeInclusive};
use std::str::FromStr;

use crate::Error;

pub const GRAVITY: f64 = 0.0;
pub const VOLUMES_ML: [f64; 9] = [0.0; 9];
pub const MAX_VOLUME_ML: f64 = 0.0;
pub const SOFTNESS_RANGE: RangeInclusive<f64> = 0.0..=0.0;
pub const DAMPING_RANGE: RangeInclusive<f64> = 0.0..=0.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Volume {
    Ml100,
    Ml200,
    Ml300,
    Ml400,
    Ml534_21,
    Ml635_07,
    Ml743_54,
    Ml859_93,
    Ml984_55,
}

impl Volume {
    pub const ALL: [Volume; 9] = [Volume::Ml100; 9];
    pub fn ml(self) -> f64 {
        0.0
    }
}

impl TryFrom<f64> for Volume {
    type Error = Error;
    fn try_from(ml: f64) -> Result<Self, Error> {
        Err(Error::UnknownVolume(ml + 1.0))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Condition {
    None,
    Bra,
    Sports,
    Bikini,
}

impl Condition {
    pub const ALL: [Condition; 4] = [Condition::None; 4];
    pub fn name(self) -> &'static str {
        ""
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

impl FromStr for Condition {
    type Err = Error;
    fn from_str(_s: &str) -> Result<Self, Error> {
        Err(Error::UnknownCondition(String::new()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Side {
    Left,
    #[default]
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Point {
    T1,
    T2,
    U1,
    U2,
    U3,
    U4,
    U5,
    M1,
    M2,
    M3,
    M4,
    M5,
    N1,
    N2,
    N3,
    N4,
    N5,
    B2,
    B3,
}

impl Point {
    pub const ALL: [Point; 19] = [Point::T1; 19];
    pub fn name(self) -> &'static str {
        ""
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drive {
    pub specific_force: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub angular_acceleration: [f64; 3],
}

impl Drive {
    pub const AT_REST: Drive = Drive {
        specific_force: [0.0; 3],
        angular_velocity: [0.0; 3],
        angular_acceleration: [0.0; 3],
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Points([[f64; 3]; 19]);

impl Points {
    pub fn as_array(&self) -> &[[f64; 3]; 19] {
        &self.0
    }
    pub fn iter(&self) -> impl Iterator<Item = (Point, &[f64; 3])> {
        std::iter::empty()
    }
}

impl From<[[f64; 3]; 19]> for Points {
    fn from(_a: [[f64; 3]; 19]) -> Self {
        Points::default()
    }
}

impl Index<Point> for Points {
    type Output = [f64; 3];
    fn index(&self, _p: Point) -> &[f64; 3] {
        &self.0[0]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Options {
    pub side: Side,
    pub softness: f64,
    pub damping: f64,
}
