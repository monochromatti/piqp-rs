//! Solves problem files and prints one line of results for each.
//!
//! ```sh
//! cargo run --release --example benchmark -- [KEY=VALUE]... FILE...
//! ```
//!
//! `scripts/benchmark.py` writes the files. Each is a sequence of 64-bit
//! little-endian floats: `n`, `p`, `m`; then the number of entries, column pointers,
//! row indices and values of `P`, `A` and `G`; then `c`, `b`, `h_lower`, `h_upper`,
//! `x_lower` and `x_upper`.

use piqp::{CscMatrix, KktForm, Problem, Settings, Solver};
use std::error::Error;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let mut settings = Settings::default();
    println!("name\tstatus\titerations\tobjective\tprimal\tdual\tgap\tsetup\tsolve");
    for argument in std::env::args().skip(1) {
        if let Some((key, value)) = argument.split_once('=') {
            set(&mut settings, key, value)?;
            continue;
        }
        let problem = read(Path::new(&argument))?;
        let start = Instant::now();
        let mut solver = Solver::new(&problem, settings)?;
        let setup = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let solution = solver.solve();
        let solve = start.elapsed().as_secs_f64();
        let info = solution.info;
        println!(
            "{}\t{:?}\t{}\t{:.12e}\t{:.2e}\t{:.2e}\t{:.2e}\t{setup:.6}\t{solve:.6}",
            Path::new(&argument)
                .file_stem()
                .unwrap_or_default()
                .display(),
            solution.status,
            info.iterations,
            info.primal_objective,
            info.primal_residual,
            info.dual_residual,
            info.duality_gap,
        );
    }
    Ok(())
}

fn set(settings: &mut Settings, key: &str, value: &str) -> Result<(), Box<dyn Error>> {
    match key {
        "kkt" => {
            settings.kkt_form = match (value, value.strip_prefix("inequalities:")) {
                ("full", _) => KktForm::Full,
                ("equalities", _) => KktForm::CondenseEqualities,
                ("inequalities", _) => KktForm::CondenseInequalities,
                ("all", _) => KktForm::CondenseAll,
                (_, Some(width)) => KktForm::CondenseInequalitiesUpTo(width.parse()?),
                _ => {
                    return Err(
                        "kkt is full, equalities, inequalities, inequalities:N or all".into(),
                    );
                }
            }
        }
        "eps" => {
            let eps: f64 = value.parse()?;
            (settings.eps_abs, settings.eps_gap_abs) = (eps, eps);
            (settings.eps_rel, settings.eps_gap_rel) = (0.1 * eps, 0.1 * eps);
        }
        "tau" => settings.tau = value.parse()?,
        "scaling" => settings.scaling_iter = value.parse()?,
        "scale_cost" => settings.scale_cost = value.parse()?,
        "refine" => settings.always_refine = value.parse()?,
        "max_iter" => settings.max_iter = value.parse()?,
        "setup_memory_limit" => settings.setup_memory_limit = Some(value.parse()?),
        _ => return Err(format!("unknown setting {key}").into()),
    }
    Ok(())
}

fn read(path: &Path) -> Result<Problem, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let mut numbers = bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b));
    let mut take = |count: usize| -> Vec<f64> { numbers.by_ref().take(count).collect() };
    let sizes = take(3);
    let [n, p, m] = [0, 1, 2].map(|i| sizes[i] as usize);
    let mut matrix = |rows: usize| {
        let entries = take(1)[0] as usize;
        let mut indices = |count| take(count).into_iter().map(|v| v as usize).collect();
        let (col_ptr, row_idx) = (indices(n + 1), indices(entries));
        CscMatrix::new(rows, n, col_ptr, row_idx, take(entries))
    };
    let (hessian, a, g) = (matrix(n)?, matrix(p)?, matrix(m)?);
    Ok(Problem {
        p: hessian,
        a,
        g,
        c: take(n),
        b: take(p),
        h_lower: take(m),
        h_upper: take(m),
        x_lower: take(n),
        x_upper: take(n),
    })
}
