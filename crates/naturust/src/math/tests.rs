//! Expected values are natupy.model's helpers on Python 3.11, printed with repr().
use super::*;

#[test]
fn dot_adds_left_to_right_without_compensation() {
    // A compensated sum gives 1.5.
    assert_eq!(dot(&[1.0, 1e16, -1e16, 0.5], &[1.0; 4]), 0.5);
}

#[test]
fn cross_matches_the_reference() {
    assert_eq!(
        cross(&[0.1, -2.5, 3.7], &[4.2, 0.3, -1.1]),
        [1.64, 15.65, 10.53]
    );
}

#[test]
fn saturate_matches_the_reference() {
    assert_eq!(saturate(0.3), 0.2873478855663454);
    assert_eq!(saturate(-1e3), -0.999999500000375);
}

#[test]
fn hinge_and_its_slope_match_the_reference() {
    assert_eq!(hinge(-0.004, 0.003), 0.0005);
    assert_eq!(hinge(0.02, 0.003), 0.02011187420807834);
    assert_eq!(hinge_slope(-0.004, 0.003), 0.09999999999999998);
    assert_eq!(hinge_slope(0.02, 0.003), 0.9944681764341488);
}

#[test]
fn lag_matches_the_reference() {
    // exp and exp_m1 come from the platform's libm, whose last bits differ between systems.
    let y = lag(&[0.5, -1.0], &[0.1, 2.0], &[0.9, -3.0], 1.0 / 120.0, 0.018);
    let want = [0.5113971283597787, -0.8859400241376619];
    for (got, want) in y.into_iter().zip(want) {
        assert!((got - want).abs() < 1e-15, "{got:?}, want {want:?}");
    }
}

#[test]
fn weighted_sums_add_each_output_left_to_right_without_compensation() {
    // `[feature * 2 + output]`; compensated sums give 0.5 and 1.5.
    let w = [1.0, 0.5, 1e16, -1e16, -1e16, 1e16, 0.5, 1.0];
    assert_eq!(weighted_sums::<2>(&w, &[1.0; 4]), [0.5, 1.0]);
    assert_eq!(weighted_sums::<2>(&w, &[2.0, 0.0, 0.0, 3.0]), [3.5, 4.0]);
}
