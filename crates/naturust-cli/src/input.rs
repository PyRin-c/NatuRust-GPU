use std::fs;
use std::io::{self, Read};
use std::path::Path;

use naturust::Drive;

pub const COLUMNS: [&str; 11] = [
    "t", "fx", "fy", "fz", "wx", "wy", "wz", "ax", "ay", "az", "p",
];

pub struct Row {
    pub t: f64,
    pub drive: Drive,
    pub arm: f64,
}

/// Reads the CSV at `path`, or standard input for `-`, and checks that `t` increases.
pub fn read(path: &Path) -> Result<Vec<Row>, String> {
    let bytes = if path.as_os_str() == "-" {
        let mut bytes = Vec::new();
        io::stdin()
            .lock()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("cannot read standard input: {e}"))?;
        bytes
    } else {
        fs::read(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?
    };
    // The csv crate drops one leading BOM, as Python's utf-8-sig does.
    let rows = parse(&bytes)?;
    if rows.len() < 2 {
        return Err(format!(
            "the input needs at least two rows and the columns {}",
            COLUMNS.join(",")
        ));
    }
    for (i, pair) in rows.windows(2).enumerate() {
        if pair[1].t <= pair[0].t {
            return Err(format!(
                "row {}: t must increase ({} after {})",
                i + 2,
                pair[1].t,
                pair[0].t
            ));
        }
    }
    Ok(rows)
}

fn parse(bytes: &[u8]) -> Result<Vec<Row>, String> {
    let mut reader = csv::ReaderBuilder::new().flexible(true).from_reader(bytes);
    let header = reader
        .headers()
        .map_err(|e| format!("cannot read the header: {e}"))?;
    let names: Vec<&str> = header.iter().collect();
    // A repeated column takes its last value, as in the reference implementation.
    let found = COLUMNS.map(|c| names.iter().rposition(|h| *h == c));
    let missing: Vec<&str> = COLUMNS
        .into_iter()
        .zip(found)
        .filter_map(|(c, at)| at.is_none().then_some(c))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "the header needs the columns {}; missing {}",
            COLUMNS.join(","),
            missing.join(",")
        ));
    }
    let index = found.map(Option::unwrap_or_default);
    reader
        .records()
        .enumerate()
        .map(|(i, record)| {
            let row = i + 1;
            let record = record.map_err(|e| format!("row {row}: {e}"))?;
            let mut values = [0.0; 11];
            for ((value, column), &at) in values.iter_mut().zip(COLUMNS).zip(&index) {
                let cell = record
                    .get(at)
                    .ok_or_else(|| format!("row {row}: no value for the column {column}"))?;
                *value = parse_value(cell).ok_or_else(|| {
                    format!("row {row}: {column} is not a finite number: {cell:?}")
                })?;
            }
            let [t, fx, fy, fz, wx, wy, wz, ax, ay, az, p] = values;
            Ok(Row {
                t,
                drive: Drive {
                    specific_force: [fx, fy, fz],
                    angular_velocity: [wx, wy, wz],
                    angular_acceleration: [ax, ay, az],
                },
                arm: p,
            })
        })
        .collect()
}

fn parse_value(cell: &str) -> Option<f64> {
    cell.trim().parse::<f64>().ok().filter(|x| x.is_finite())
}
