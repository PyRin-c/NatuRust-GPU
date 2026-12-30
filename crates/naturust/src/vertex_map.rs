use crate::{Error, Point, Points};

/// Weights below or at this value are dropped.
const MIN_WEIGHT: f64 = 1e-4;

/// Options for [`VertexMap::new`]. The default is size 1.0, spread 0.022 m and reach 0.05 m.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexMapOptions {
    /// Height of the character divided by 1.70 m, the height of the body the model was made
    /// from. When it is not 1, also divide the chest positions by `size` before passing them
    /// to `drive_from_poses`.
    pub size: f64,
    /// Width in model metres of the Gaussian that blends neighbouring points.
    pub spread: f64,
    /// Distance in model metres from the nearest point at which a vertex stops moving.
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

/// Spreads the displacement of the 19 points over the vertices of a mesh.
///
/// This only joins the 19 points smoothly. It does not make the model more accurate, and it
/// adds no motion between the points that the model does not compute.
///
/// Build one per side: for the right side, pass the right model's `rest` and
/// the right tip. The map does not change after it is built.
#[derive(Debug, Clone)]
pub struct VertexMap {
    size: f64,
    /// `weights[starts[v]..starts[v + 1]]` are the nonzero weights of vertex `v`.
    starts: Vec<usize>,
    weights: Vec<(Point, f64)>,
}

impl VertexMap {
    /// Computes the weights of each vertex once.
    ///
    /// `vertices` and `tip`, the tip on the same side, are world positions in the rest pose,
    /// with the body facing +z and +y up. `rest` is the model's rest positions.
    pub fn new(
        vertices: &[[f64; 3]],
        tip: [f64; 3],
        rest: &Points,
        options: VertexMapOptions,
    ) -> Result<Self, Error> {
        validate(vertices, tip, rest, options)?;
        let mut starts = Vec::with_capacity(vertices.len() + 1);
        let mut weights = Vec::new();
        starts.push(0);
        for vertex in vertices {
            push_weights(vertex, &tip, rest, &options, &mut weights);
            starts.push(weights.len());
        }
        weights.shrink_to_fit();
        Ok(VertexMap {
            size: options.size,
            starts,
            weights,
        })
    }

    /// The number of vertices.
    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The body height scale (`options.size`) this map was built with.
    pub fn size(&self) -> f64 {
        self.size
    }

    /// The nonzero weights of one vertex, in [`Point`] order.
    ///
    /// # Panics
    ///
    /// If `vertex` is not less than [`len`](Self::len).
    pub fn weights(&self, vertex: usize) -> impl Iterator<Item = (Point, f64)> + '_ {
        self.weights[self.starts[vertex]..self.starts[vertex + 1]]
            .iter()
            .copied()
    }

    /// Writes into `out` the displacement in metres to add to each skinned vertex.
    ///
    /// The result is in the model's axes, or in the world's when `rotation` is given; pass the
    /// chest rotation of the frame, indexed `[row][column]`. Vertices out of reach get 0.
    /// Does not allocate.
    pub fn apply(
        &self,
        displacement: &Points,
        rotation: Option<&[[f64; 3]; 3]>,
        out: &mut [[f64; 3]],
    ) -> Result<(), Error> {
        if out.len() != self.len() {
            return Err(Error::LengthMismatch {
                expected: self.len(),
                actual: out.len(),
            });
        }
        for (v, slot) in out.iter_mut().enumerate() {
            let mut sum = [0.0; 3];
            for (point, w) in self.weights(v) {
                let d = displacement[point];
                for a in 0..3 {
                    sum[a] += w * d[a];
                }
            }
            let local = sum.map(|s| self.size * s);
            *slot = match rotation {
                Some(r) => r.map(|row| (0..3).fold(0.0, |sum, a| sum + row[a] * local[a])),
                None => local,
            };
        }
        Ok(())
    }
}

fn validate(
    vertices: &[[f64; 3]],
    tip: [f64; 3],
    rest: &Points,
    options: VertexMapOptions,
) -> Result<(), Error> {
    let positive = |x: f64| x.is_finite() && x > 0.0;
    let finite = |p: &[f64; 3]| p.iter().all(|x| x.is_finite());
    let reason = if !positive(options.size) {
        "size must be positive and finite"
    } else if !positive(options.spread) {
        "spread must be positive and finite"
    } else if !positive(options.reach) {
        "reach must be positive and finite"
    } else if !vertices.iter().all(finite) {
        "vertices must be finite"
    } else if !finite(&tip) {
        "tip must be finite"
    } else if !rest.as_array().iter().all(finite) {
        "rest must be finite"
    } else {
        return Ok(());
    };
    Err(Error::InvalidVertexMap { reason })
}

/// `vertex_weights()` of `examples/character.py`, with the same order of operations.
fn push_weights(
    vertex: &[f64; 3],
    tip: &[f64; 3],
    rest: &Points,
    options: &VertexMapOptions,
    out: &mut Vec<(Point, f64)>,
) {
    let n3 = rest[Point::N3];
    let local: [f64; 3] = std::array::from_fn(|a| (vertex[a] - tip[a]) / options.size + n3[a]);
    let distance = rest.as_array().map(|p| {
        let mut sum = 0.0;
        for a in 0..3 {
            let x = local[a] - p[a];
            sum += x * x;
        }
        sum.sqrt()
    });
    let gauss = distance.map(|d| {
        let x = d / options.spread;
        (-0.5 * (x * x)).exp()
    });
    let nearest = distance.iter().copied().fold(f64::INFINITY, f64::min);
    let q = f64::max(0.0, 1.0 - nearest / options.reach);
    let fade = q * q * (3.0 - 2.0 * q);
    let sum = gauss.iter().fold(0.0, |s, g| s + g);
    let total = if sum == 0.0 { 1.0 } else { sum };
    out.extend(
        Point::ALL
            .into_iter()
            .zip(gauss)
            .map(|(point, g)| (point, fade * g / total))
            .filter(|&(_, w)| w > MIN_WEIGHT),
    );
}
