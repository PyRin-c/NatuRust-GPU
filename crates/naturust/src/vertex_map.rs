use crate::{Error, Point, Points};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexMapOptions {
    pub size: f64,
    pub spread: f64,
    pub reach: f64,
}

impl Default for VertexMapOptions {
    fn default() -> Self {
        VertexMapOptions {
            size: 1.0,
            spread: 0.022,
            reach: 0.05,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VertexMap {
    len: usize,
}

impl VertexMap {
    pub fn new(
        vertices: &[[f64; 3]],
        _tip: [f64; 3],
        _rest: &Points,
        _options: VertexMapOptions,
    ) -> Result<Self, Error> {
        Ok(VertexMap {
            len: vertices.len(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn weights(&self, _vertex: usize) -> impl Iterator<Item = (Point, f64)> + '_ {
        std::iter::empty()
    }

    pub fn apply(
        &self,
        _displacement: &Points,
        _rotation: Option<&[[f64; 3]; 3]>,
        _out: &mut [[f64; 3]],
    ) -> Result<(), Error> {
        Ok(())
    }
}
