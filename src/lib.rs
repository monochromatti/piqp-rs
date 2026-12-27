//! Proximal interior-point solver for convex quadratic programs.

#[allow(dead_code)]
mod ldlt;
#[allow(dead_code)]
mod sparse;

pub use sparse::CscMatrix;

/// Why a problem or its settings were rejected.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// A matrix is malformed.
    #[error("invalid matrix: {0}")]
    Matrix(String),
}
