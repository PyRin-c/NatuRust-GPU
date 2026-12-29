use crate::Drive;
use crate::{Condition, Error, Options, Points, Side, Volume};

/// Displacement of 19 surface points on one breast of an adult body.
#[derive(Debug, Clone)]
pub struct SwayModel {
    volume: Volume,
    condition: Condition,
    options: Options,
    rest: Points,
}

impl SwayModel {
    pub fn new(
        volume: Volume,
        condition: Condition,
        _adult: bool,
        options: Options,
    ) -> Result<Self, Error> {
        Ok(SwayModel {
            volume,
            condition,
            options,
            rest: Points::default(),
        })
    }

    pub fn step(&mut self, _dt: f64, _drive: &Drive, _arm: f64) -> Result<Points, Error> {
        Ok(Points::default())
    }

    pub fn tune(&mut self, _softness: Option<f64>, _damping: Option<f64>) -> Result<(), Error> {
        Ok(())
    }

    pub fn reset(&mut self) {}

    pub fn rest(&self) -> &Points {
        &self.rest
    }

    pub fn positions(&self, _displacement: &Points) -> Points {
        Points::default()
    }

    pub fn volume(&self) -> Volume {
        self.volume
    }

    pub fn condition(&self) -> Condition {
        self.condition
    }

    pub fn side(&self) -> Side {
        self.options.side
    }

    pub fn softness(&self) -> f64 {
        self.options.softness
    }

    pub fn damping(&self) -> f64 {
        self.options.damping
    }
}
