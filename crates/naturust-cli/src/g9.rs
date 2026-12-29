/// Formats `x` like Python's `f"{x:.9g}"`.
pub fn format_g9(x: f64) -> String {
    x.to_string()
}

#[cfg(test)]
mod tests {
    use super::format_g9;

    #[test]
    fn matches_python_on_the_generated_pairs() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/g9.txt");
        let text = std::fs::read_to_string(path).unwrap();
        let mut count = 0;
        for line in text.lines() {
            let (bits, want) = line.split_once(' ').unwrap();
            let x = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
            assert_eq!(format_g9(x), want, "bits {bits}");
            count += 1;
        }
        assert!(count >= 10_000, "only {count} pairs");
    }
}
