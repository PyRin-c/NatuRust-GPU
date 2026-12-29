//! `naturust`: a CSV of thorax input to a CSV of displacements in millimetres.

mod g9;
mod input;

use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use naturust::{Condition, Error, Options, Point, Side, SwayModel, Volume};

#[derive(Parser)]
#[command(name = "naturust", version, about)]
struct Args {
    /// CSV with the header t,fx,fy,fz,wx,wy,wz,ax,ay,az,p (use - for stdin)
    input: PathBuf,
    /// Output CSV (use - for stdout)
    #[arg(short, long, default_value = "-")]
    output: PathBuf,
    /// mL of one breast: 100, 200, 300, 400, 534.21, 635.07, 743.54, 859.93 or 984.55
    #[arg(long, allow_negative_numbers = true)]
    volume: f64,
    #[arg(long, value_enum, default_value_t = ConditionArg::None)]
    condition: ConditionArg,
    #[arg(long, value_enum, default_value_t = SideArg::L)]
    side: SideArg,
    /// 1 (standard) to 2: larger = stronger sway
    #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
    softness: f64,
    /// 1 (standard) down to 0.25: smaller = longer sway
    #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
    damping: f64,
    /// Required: confirms that the body is an adult
    #[arg(long)]
    adult: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum ConditionArg {
    None,
    Bra,
    Sports,
    Bikini,
}

#[derive(Clone, Copy, ValueEnum)]
enum SideArg {
    #[value(name = "L")]
    L,
    #[value(name = "R")]
    R,
}

enum Failure {
    Message(String),
    /// The reader of standard output went away; there is nobody left to tell.
    ClosedPipe,
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Failure::Message(message)
    }
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(()) | Err(Failure::ClosedPipe) => ExitCode::SUCCESS,
        Err(Failure::Message(message)) => {
            let _ = writeln!(io::stderr(), "naturust: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &Args) -> Result<(), Failure> {
    let mut model = build_model(args).map_err(|e| match e {
        Error::NotAdult => "this model is for adult bodies only; pass --adult to confirm".into(),
        e => e.to_string(),
    })?;
    let rows = input::read(&args.input)?;
    let text = render(&mut model, &rows)?;
    write_output(&args.output, text.as_bytes())
}

fn build_model(args: &Args) -> Result<SwayModel, Error> {
    let condition = match args.condition {
        ConditionArg::None => Condition::None,
        ConditionArg::Bra => Condition::Bra,
        ConditionArg::Sports => Condition::Sports,
        ConditionArg::Bikini => Condition::Bikini,
    };
    let side = match args.side {
        SideArg::L => Side::Left,
        SideArg::R => Side::Right,
    };
    let options = Options {
        side,
        softness: args.softness,
        damping: args.damping,
    };
    SwayModel::new(
        Volume::try_from(args.volume)?,
        condition,
        args.adult,
        options,
    )
}

fn render(model: &mut SwayModel, rows: &[input::Row]) -> Result<String, String> {
    let mut text = String::from("t");
    for point in Point::ALL {
        for axis in ["x", "y", "z"] {
            write!(text, ",{}_{axis}_mm", point.name()).expect("writing to a String");
        }
    }
    text.push('\n');
    for (i, row) in rows.iter().enumerate() {
        let dt = if i == 0 {
            rows[1].t - row.t
        } else {
            row.t - rows[i - 1].t
        };
        let moved = model
            .step(dt, &row.drive, row.arm)
            .map_err(|e| format!("row {}: {e}", i + 1))?;
        if moved
            .iter()
            .flat_map(|(_, xyz)| xyz)
            .any(|x| !x.is_finite())
        {
            return Err(format!("row {}: the result is not finite", i + 1));
        }
        text.push_str(&g9::format_g9(row.t));
        for x in moved.iter().flat_map(|(_, xyz)| xyz) {
            write!(text, ",{:.6}", 1000.0 * x).expect("writing to a String");
        }
        text.push('\n');
    }
    Ok(text)
}

fn write_output(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    let (result, name) = if path.as_os_str() == "-" {
        let mut stdout = io::stdout().lock();
        let result = stdout.write_all(bytes).and_then(|()| stdout.flush());
        (result, "standard output".to_string())
    } else {
        let mut file =
            File::create(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let result = file.write_all(bytes).and_then(|()| file.flush());
        (result, path.display().to_string())
    };
    result.map_err(|e| match e.kind() {
        io::ErrorKind::BrokenPipe => Failure::ClosedPipe,
        _ => Failure::Message(format!("cannot write {name}: {e}")),
    })
}
