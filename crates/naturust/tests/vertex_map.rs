use naturust::{Error, Point, Points, VertexMap, VertexMapOptions};

const TOL: f64 = 1e-12;
const TIP: [f64; 3] = [0.095, 1.13, 0.12];

// Every point 1 m from the next, except B3, which sits 0.02 m from B2. A Gaussian of
// spread 0.022 underflows to exactly 0 at 1 m, so a vertex sees at most the points near it.
fn sparse_rest() -> Points {
    let mut rest = [[0.0; 3]; 19];
    for (k, p) in rest.iter_mut().enumerate() {
        *p = [k as f64, 0.5, -0.25];
    }
    rest[Point::B3 as usize] = [17.02, 0.5, -0.25];
    Points::from(rest)
}

// A vertex whose `local` position (SPEC 4.8 step 1) is `rest[point] + offset`.
fn vertex_at(rest: &Points, point: Point, offset: [f64; 3], size: f64) -> [f64; 3] {
    let n3 = rest[Point::N3];
    let p = rest[point];
    [0, 1, 2].map(|a| TIP[a] + size * (p[a] + offset[a] - n3[a]))
}

fn weights_of(map: &VertexMap, vertex: usize) -> Vec<(Point, f64)> {
    map.weights(vertex).collect()
}

fn assert_weights(actual: &[(Point, f64)], expected: &[(Point, f64)]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
    for ((p, w), (q, x)) in actual.iter().zip(expected) {
        assert_eq!(p, q, "{actual:?} vs {expected:?}");
        assert!((w - x).abs() < TOL, "{p:?}: {w} vs {x}");
    }
}

fn smoothstep(q: f64) -> f64 {
    q * q * (3.0 - 2.0 * q)
}

fn gauss(d: f64) -> f64 {
    (-0.5 * (d / 0.022) * (d / 0.022)).exp()
}

#[test]
fn vertex_on_an_isolated_point_takes_all_of_it() {
    let rest = sparse_rest();
    for size in [1.0, 0.94] {
        let options = VertexMapOptions {
            size,
            ..Default::default()
        };
        let vertices = [
            vertex_at(&rest, Point::N1, [0.0; 3], size),
            vertex_at(&rest, Point::N3, [0.0; 3], size),
        ];
        let map = VertexMap::new(&vertices, TIP, &rest, options).unwrap();
        assert_weights(&weights_of(&map, 0), &[(Point::N1, 1.0)]);
        assert_weights(&weights_of(&map, 1), &[(Point::N3, 1.0)]);
    }
}

#[test]
fn vertex_on_one_of_two_close_points_shares_by_gaussian() {
    let rest = sparse_rest();
    let vertices = [vertex_at(&rest, Point::B2, [0.0; 3], 1.0)];
    let map = VertexMap::new(&vertices, TIP, &rest, VertexMapOptions::default()).unwrap();
    let g = gauss(0.02);
    assert_weights(
        &weights_of(&map, 0),
        &[(Point::B2, 1.0 / (1.0 + g)), (Point::B3, g / (1.0 + g))],
    );
}

#[test]
fn vertex_inside_reach_fades_with_distance_to_the_nearest_point() {
    let rest = sparse_rest();
    let vertices = [
        vertex_at(&rest, Point::M2, [0.01, 0.0, 0.0], 1.0),
        vertex_at(&rest, Point::B2, [0.01, 0.0, 0.0], 1.0),
    ];
    let map = VertexMap::new(&vertices, TIP, &rest, VertexMapOptions::default()).unwrap();
    // q = 1 - 0.01 / 0.05 = 0.8, fade = 0.64 * 1.4 = 0.896.
    assert_weights(&weights_of(&map, 0), &[(Point::M2, 0.896)]);
    // Halfway between B2 and B3: equal Gaussians, so each gets half the fade.
    assert_weights(
        &weights_of(&map, 1),
        &[(Point::B2, 0.448), (Point::B3, 0.448)],
    );
}

#[test]
fn vertex_outside_reach_has_no_weights() {
    let rest = sparse_rest();
    let vertices = [
        vertex_at(&rest, Point::N1, [0.06, 0.0, 0.0], 1.0),
        vertex_at(&rest, Point::N1, [0.0, 0.5, 0.0], 1.0),
    ];
    let map = VertexMap::new(&vertices, TIP, &rest, VertexMapOptions::default()).unwrap();
    assert_eq!(weights_of(&map, 0), []);
    assert_eq!(weights_of(&map, 1), []);
}

#[test]
fn reach_and_spread_options_change_the_weights() {
    let rest = sparse_rest();
    let options = VertexMapOptions {
        size: 1.0,
        spread: 0.044,
        reach: 0.1,
    };
    let vertices = [vertex_at(&rest, Point::B2, [0.0; 3], 1.0)];
    let map = VertexMap::new(&vertices, TIP, &rest, options).unwrap();
    let g = (-0.5f64 * (0.02 / 0.044) * (0.02 / 0.044)).exp();
    assert_weights(
        &weights_of(&map, 0),
        &[(Point::B2, 1.0 / (1.0 + g)), (Point::B3, g / (1.0 + g))],
    );

    let far = [vertex_at(&rest, Point::N1, [0.06, 0.0, 0.0], 1.0)];
    let map = VertexMap::new(&far, TIP, &rest, options).unwrap();
    assert_weights(&weights_of(&map, 0), &[(Point::N1, smoothstep(0.4))]);
}

#[test]
fn weights_at_or_below_1e_4_are_dropped_and_the_rest_not_renormalised() {
    let rest = sparse_rest();
    // fade(q) for q = 1 - d / 0.05; d = 0.0498 gives about 4.8e-5, d = 0.0495 about 3e-4.
    let vertices = [
        vertex_at(&rest, Point::U3, [0.0498, 0.0, 0.0], 1.0),
        vertex_at(&rest, Point::U3, [0.0495, 0.0, 0.0], 1.0),
    ];
    let map = VertexMap::new(&vertices, TIP, &rest, VertexMapOptions::default()).unwrap();
    assert_eq!(weights_of(&map, 0), []);
    assert_weights(
        &weights_of(&map, 1),
        &[(Point::U3, smoothstep(1.0 - 0.0495 / 0.05))],
    );
}

#[test]
fn apply_scales_by_size_and_rotates_into_the_world() {
    let rest = sparse_rest();
    let size = 0.94;
    let options = VertexMapOptions {
        size,
        ..Default::default()
    };
    let vertices = [
        vertex_at(&rest, Point::B2, [0.01, 0.0, 0.0], size),
        vertex_at(&rest, Point::N1, [0.0, 0.5, 0.0], size),
    ];
    let map = VertexMap::new(&vertices, TIP, &rest, options).unwrap();
    let mut d = [[0.0; 3]; 19];
    d[Point::B2 as usize] = [0.001, -0.002, 0.003];
    d[Point::B3 as usize] = [0.003, 0.004, -0.001];
    let displacement = Points::from(d);
    let local = [0, 1, 2].map(|a| size * (0.448 * d[17][a] + 0.448 * d[18][a]));

    let mut out = [[f64::NAN; 3]; 2];
    map.apply(&displacement, None, &mut out).unwrap();
    for a in 0..3 {
        assert!((out[0][a] - local[a]).abs() < TOL, "{out:?}");
    }
    assert_eq!(out[1], [0.0; 3]);

    let (c, s) = (0.3f64.cos(), 0.3f64.sin());
    let r = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]];
    let world = [0, 1, 2].map(|i| r[i][0] * local[0] + r[i][1] * local[1] + r[i][2] * local[2]);
    let mut out = [[f64::NAN; 3]; 2];
    map.apply(&displacement, Some(&r), &mut out).unwrap();
    for a in 0..3 {
        assert!((out[0][a] - world[a]).abs() < TOL, "{out:?}");
    }
    assert_eq!(out[1], [0.0; 3]);
}

// A rest with points a few cm apart, so most vertices get several weights.
fn dense_rest() -> Points {
    let mut rest = [[0.0; 3]; 19];
    for (k, p) in rest.iter_mut().enumerate() {
        let k = k as f64;
        *p = [
            0.08 + 0.011 * (k % 5.0),
            -0.03 + 0.009 * (k * 0.7).sin(),
            0.06 + 0.013 * (k / 5.0).floor(),
        ];
    }
    Points::from(rest)
}

fn mirror(p: [f64; 3]) -> [f64; 3] {
    [-p[0], p[1], p[2]]
}

fn mirror_points(p: &Points) -> Points {
    Points::from(p.as_array().map(mirror))
}

#[test]
fn v3_mirrored_inputs_give_mirrored_output() {
    let rest = dense_rest();
    let tip = rest[Point::N3];
    let mut vertices = Vec::new();
    for i in 0..12 {
        for j in 0..12 {
            for k in 0..4 {
                let off = [i as f64 - 5.5, j as f64 - 5.5, k as f64 - 1.5].map(|x| 0.008 * x);
                vertices.push([0, 1, 2].map(|a| tip[a] + 0.03 + off[a]));
            }
        }
    }
    let displacement = Points::from(std::array::from_fn(|k| {
        let k = k as f64;
        [0.001 * k.sin(), 0.002 * k.cos(), -0.0015 * (0.5 * k).sin()]
    }));
    let (c, s) = (0.4f64.cos(), 0.4f64.sin());
    let r = [
        [c, -s * 0.6, s * 0.8],
        [s * 0.6, c, 0.1],
        [-s * 0.8, 0.2, c],
    ];
    let mrm = [
        [r[0][0], -r[0][1], -r[0][2]],
        [-r[1][0], r[1][1], r[1][2]],
        [-r[2][0], r[2][1], r[2][2]],
    ];
    let options = VertexMapOptions {
        size: 0.94,
        ..Default::default()
    };

    let left = VertexMap::new(&vertices, tip, &rest, options).unwrap();
    let mirrored: Vec<_> = vertices.iter().copied().map(mirror).collect();
    let right = VertexMap::new(&mirrored, mirror(tip), &mirror_points(&rest), options).unwrap();
    let weighted = (0..left.len())
        .filter(|&v| left.weights(v).count() > 1)
        .count();
    assert!(
        weighted > 50,
        "only {weighted} vertices have several weights"
    );

    for (rl, rr) in [(None, None), (Some(&r), Some(&mrm))] {
        let mut out_l = vec![[0.0; 3]; vertices.len()];
        let mut out_r = vec![[0.0; 3]; vertices.len()];
        left.apply(&displacement, rl, &mut out_l).unwrap();
        right
            .apply(&mirror_points(&displacement), rr, &mut out_r)
            .unwrap();
        assert!(out_l.iter().any(|v| *v != [0.0; 3]));
        for (l, r) in out_l.iter().zip(&out_r) {
            assert_eq!(mirror(*l), *r);
        }
    }
}

#[test]
fn len_counts_vertices_and_zero_vertices_are_accepted() {
    let rest = dense_rest();
    let map = VertexMap::new(&[], TIP, &rest, VertexMapOptions::default()).unwrap();
    assert_eq!(map.len(), 0);
    assert!(map.is_empty());
    map.apply(&Points::default(), None, &mut []).unwrap();

    let map = VertexMap::new(&[TIP; 3], TIP, &rest, VertexMapOptions::default()).unwrap();
    assert_eq!(map.len(), 3);
    assert!(!map.is_empty());
}

#[test]
#[should_panic]
fn weights_panics_out_of_range() {
    let map = VertexMap::new(&[TIP], TIP, &dense_rest(), VertexMapOptions::default()).unwrap();
    let _ = map.weights(1).count();
}

#[test]
fn bad_options_are_invalid_vertex_map() {
    let rest = dense_rest();
    let bad = [0.0, -1.0, f64::NAN, f64::INFINITY];
    let base = VertexMapOptions::default();
    for x in bad {
        for options in [
            VertexMapOptions { size: x, ..base },
            VertexMapOptions { spread: x, ..base },
            VertexMapOptions { reach: x, ..base },
        ] {
            let err = VertexMap::new(&[TIP], TIP, &rest, options).unwrap_err();
            assert!(
                matches!(err, Error::InvalidVertexMap { .. }),
                "{options:?}: {err:?}"
            );
        }
    }
}

#[test]
fn non_finite_vertices_tip_or_rest_are_invalid_vertex_map() {
    let rest = dense_rest();
    let options = VertexMapOptions::default();
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for a in 0..3 {
            let mut v = TIP;
            v[a] = x;
            let mut r = *rest.as_array();
            r[Point::B3 as usize][a] = x;
            for result in [
                VertexMap::new(&[TIP, v], TIP, &rest, options),
                VertexMap::new(&[TIP], v, &rest, options),
                VertexMap::new(&[TIP], TIP, &Points::from(r), options),
            ] {
                assert!(
                    matches!(result, Err(Error::InvalidVertexMap { .. })),
                    "{result:?}"
                );
            }
        }
    }
}

#[test]
fn apply_rejects_out_of_the_wrong_length_and_leaves_it_alone() {
    let map = VertexMap::new(&[TIP; 3], TIP, &dense_rest(), VertexMapOptions::default()).unwrap();
    for n in [0, 2, 4] {
        let mut out = vec![[7.0; 3]; n];
        let err = map.apply(&Points::default(), None, &mut out).unwrap_err();
        assert_eq!(
            err,
            Error::LengthMismatch {
                expected: 3,
                actual: n
            }
        );
        assert!(out.iter().all(|v| *v == [7.0; 3]));
    }
}

#[test]
fn vertex_map_is_clone_send_sync() {
    fn check<T: Clone + Send + Sync + 'static>() {}
    check::<VertexMap>();
    check::<VertexMapOptions>();
}

#[test]
fn default_options_follow_spec() {
    assert_eq!(
        VertexMapOptions::default(),
        VertexMapOptions {
            size: 1.0,
            spread: 0.022,
            reach: 0.05
        }
    );
}

#[test]
fn rotated_zero_is_positive_zero_like_the_reference_sum() {
    let rest = sparse_rest();
    let far = [vertex_at(&rest, Point::N1, [0.0, 0.5, 0.0], 1.0)];
    let map = VertexMap::new(&far, TIP, &rest, VertexMapOptions::default()).unwrap();
    let r = [[-1.0, -0.5, -0.25], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut out = [[f64::NAN; 3]];
    map.apply(&Points::from([[0.001; 3]; 19]), Some(&r), &mut out)
        .unwrap();
    assert_eq!(out[0].map(f64::to_bits), [0.0f64.to_bits(); 3]);
}
