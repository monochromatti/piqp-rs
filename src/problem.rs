//! The quadratic program as the caller states it.

use crate::{CscMatrix, Error};

/// Limits of at least this size are treated as absent.
pub const INFINITE: f64 = 1e30;

/// The convex quadratic program
///
/// ```text
/// minimize    ½ xᵀ P x + cᵀ x
/// subject to  A x = b
///             h_lower ≤ G x ≤ h_upper
///             x_lower ≤ x ≤ x_upper
/// ```
///
/// `P` must be positive semidefinite. Only its upper triangle is read, so it
/// may hold the whole matrix or that triangle alone. A limit may be infinite,
/// and limits of 10³⁰ or more count as infinite. The constraints may be linearly
/// dependent.
///
/// The solver scales the variables and constraints itself. Limits on single
/// variables belong in `x_lower` and `x_upper`, where they are cheaper than rows
/// of `G`.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    /// Curvature of the objective, `n × n`.
    pub p: CscMatrix,
    /// Linear objective, length `n`.
    pub c: Vec<f64>,
    /// Equality constraints, one per row.
    pub a: CscMatrix,
    /// Right-hand sides of the equalities.
    pub b: Vec<f64>,
    /// Inequality constraints, one per row.
    pub g: CscMatrix,
    /// Lower limits of the rows of `G`.
    pub h_lower: Vec<f64>,
    /// Upper limits of the rows of `G`.
    pub h_upper: Vec<f64>,
    /// Lower limits of the variables, length `n`.
    pub x_lower: Vec<f64>,
    /// Upper limits of the variables, length `n`.
    pub x_upper: Vec<f64>,
}

impl Problem {
    /// The problem without constraints. Its dimension is the length of `c`.
    pub fn new(p: CscMatrix, c: Vec<f64>) -> Self {
        let n = c.len();
        Self {
            p,
            c,
            a: CscMatrix::zeros(0, n),
            b: Vec::new(),
            g: CscMatrix::zeros(0, n),
            h_lower: Vec::new(),
            h_upper: Vec::new(),
            x_lower: vec![f64::NEG_INFINITY; n],
            x_upper: vec![f64::INFINITY; n],
        }
    }

    /// Sets the constraints `A x = b`.
    pub fn equalities(self, a: CscMatrix, b: Vec<f64>) -> Self {
        Self { a, b, ..self }
    }

    /// Sets the constraints `h_lower ≤ G x ≤ h_upper`.
    pub fn inequalities(self, g: CscMatrix, h_lower: Vec<f64>, h_upper: Vec<f64>) -> Self {
        Self {
            g,
            h_lower,
            h_upper,
            ..self
        }
    }

    /// Sets the limits `x_lower ≤ x ≤ x_upper`.
    pub fn bounds(self, x_lower: Vec<f64>, x_upper: Vec<f64>) -> Self {
        Self {
            x_lower,
            x_upper,
            ..self
        }
    }

    /// Checks dimensions and values. Convexity is not checked.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let (n, p, m) = (self.c.len(), self.b.len(), self.h_lower.len());
        let sizes = [
            ("P has as many rows as c", self.p.nrows(), n),
            ("P has as many columns as c", self.p.ncols(), n),
            ("A has as many rows as b", self.a.nrows(), p),
            ("A has as many columns as c", self.a.ncols(), n),
            ("G has as many rows as h_lower", self.g.nrows(), m),
            ("G has as many columns as c", self.g.ncols(), n),
            ("h_upper is as long as h_lower", self.h_upper.len(), m),
            ("x_lower is as long as c", self.x_lower.len(), n),
            ("x_upper is as long as c", self.x_upper.len(), n),
        ];
        for (rule, found, expected) in sizes {
            if found != expected {
                return Err(Error::Dimension {
                    rule,
                    found,
                    expected,
                });
            }
        }
        let matrices = [&self.p, &self.a, &self.g];
        let entries = matrices.iter().flat_map(|matrix| matrix.values());
        if !entries.chain(&self.c).chain(&self.b).all(|v| v.is_finite()) {
            return Err(Error::Value("P, c, A, b and G must be finite"));
        }
        let lower = self.h_lower.iter().chain(&self.x_lower);
        let upper = self.h_upper.iter().chain(&self.x_upper);
        if !lower.clone().all(|&v| v < INFINITE) || !upper.clone().all(|&v| v > -INFINITE) {
            return Err(Error::Value(
                "lower limits must be below infinity and upper limits above minus infinity",
            ));
        }
        Ok(())
    }
}
