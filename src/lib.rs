//! Proximal interior-point solver for convex quadratic programs.

#![forbid(unsafe_code)]

mod kkt;
mod ldlt;
mod problem;
mod scaled;
mod settings;
mod solution;
mod solver;
mod sparse;
mod vector;

pub use kkt::KktForm;
pub use problem::{INFINITE, Problem};
pub use settings::Settings;
pub use solution::{Info, Solution, Status};
pub use solver::Solver;
pub use sparse::CscMatrix;

/// Why there is no solver for a problem, or why a change was rejected.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum Error {
    /// A matrix is malformed.
    #[error("invalid matrix: {0}")]
    Matrix(String),
    /// The sizes of the problem data disagree.
    #[error("{rule}: found {found}, expected {expected}")]
    Dimension {
        /// The rule that the data breaks.
        rule: &'static str,
        /// The size of the data.
        found: usize,
        /// The size that the rest of the problem implies.
        expected: usize,
    },
    /// A value of the problem is not allowed.
    #[error("invalid value: {0}")]
    Value(&'static str),
    /// An update changed the pattern of the named matrix.
    #[error("the pattern of {0} differs from that of the first problem")]
    Pattern(&'static str),
    /// A setting is outside its range.
    #[error("setting `{0}` {1}")]
    Setting(&'static str, &'static str),
    /// [`Settings::deadline`] passed before the problem was ready.
    #[error("the deadline passed during the setup")]
    TimeLimit,
    /// The estimated memory for assembling the KKT pattern exceeds the limit.
    #[error("KKT setup exceeds the {limit_bytes}-byte limit (estimated {estimated_bytes} bytes)")]
    SetupMemoryLimit {
        /// Estimated bytes for pattern assembly, entry maps and cached products,
        /// capped at `usize::MAX`.
        estimated_bytes: usize,
        /// The configured setup memory limit.
        limit_bytes: usize,
    },
    /// The linear system is too large to analyse.
    #[error("factorization: {0}")]
    Factorization(String),
}

impl Error {
    fn check_size(rule: &'static str, found: usize, expected: usize) -> Result<(), Self> {
        if found == expected {
            Ok(())
        } else {
            Err(Self::Dimension {
                rule,
                found,
                expected,
            })
        }
    }
}
