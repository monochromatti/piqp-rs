//! The result of a solve.

use crate::Error;

/// How a solve ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The solution has the requested accuracy.
    Solved,
    /// The iteration limit was reached. The solution is the last iterate.
    MaxIterations,
    /// [`Settings::deadline`](crate::Settings::deadline) passed. The solution is
    /// the last iterate.
    TimeLimit,
    /// No point satisfies the constraints. The multipliers of the solution prove
    /// it: with `z = z_upper - z_lower` and `w = x_upper_z - x_lower_z`, they give
    /// `Aᵀ y + Gᵀ z + w = 0`, while the same combination of the right-hand sides is
    /// negative. Their largest entry is one.
    ///
    /// The sum is zero only up to rounding errors, so the proof has a finite
    /// reach. It covers at least the points ten times as large as the last
    /// iterate.
    PrimalInfeasible,
    /// The objective falls without limit, if any point satisfies the constraints.
    /// `x` is a direction of such descent, with a largest entry of one.
    DualInfeasible,
    /// The linear systems could not be solved accurately enough.
    NumericalFailure,
}

/// Progress of a solve, in the units of the problem.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Info {
    /// Newton steps taken, including those before a restart.
    pub iterations: usize,
    /// `½ xᵀ P x + cᵀ x`.
    pub primal_objective: f64,
    /// The bound on the objective that the multipliers give.
    pub dual_objective: f64,
    /// Distance between the two objectives.
    pub duality_gap: f64,
    /// Largest violation of a constraint.
    pub primal_residual: f64,
    /// Approximation to the largest absolute component of the Lagrangian gradient.
    ///
    /// The solver checks stationarity separately on the returned values. This
    /// estimate can round to the tolerance even when the exact check fails.
    pub dual_residual: f64,
    /// Mean product of a slack and its multiplier, in scaled units.
    pub mu: f64,
    /// Weight of the proximal term in the variables.
    pub rho: f64,
    /// Weight of the proximal term in the multipliers.
    pub delta: f64,
}

/// The result of a solve, in the units of the problem.
///
/// The multipliers are not negative, except those of the equalities, and satisfy
/// `P x + c + Aᵀ y + Gᵀ (z_upper - z_lower) + x_upper_z - x_lower_z = 0`. The
/// multiplier of an infinite limit is zero.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// How the solve ended. Check this before using the values.
    pub status: Status,
    /// The variables.
    pub x: Vec<f64>,
    /// Multipliers of the equalities.
    pub y: Vec<f64>,
    /// Multipliers of `h_lower ≤ G x`.
    pub z_lower: Vec<f64>,
    /// Multipliers of `G x ≤ h_upper`.
    pub z_upper: Vec<f64>,
    /// Multipliers of `x_lower ≤ x`.
    pub x_lower_z: Vec<f64>,
    /// Multipliers of `x ≤ x_upper`.
    pub x_upper_z: Vec<f64>,
    /// Residuals and objectives at the last iterate.
    pub info: Info,
}

impl Solution {
    pub(crate) fn zeros(n: usize, p: usize, m: usize) -> Self {
        Self {
            status: Status::MaxIterations,
            x: vec![0.; n],
            y: vec![0.; p],
            z_lower: vec![0.; m],
            z_upper: vec![0.; m],
            x_lower_z: vec![0.; n],
            x_upper_z: vec![0.; n],
            info: Info::default(),
        }
    }

    /// Checks that the values can serve as a guess for a problem of this size.
    pub(crate) fn check_guess(&self, n: usize, p: usize, m: usize) -> Result<(), Error> {
        for (rule, values, expected) in [
            ("length of x in the guess", &self.x, n),
            ("length of y in the guess", &self.y, p),
            ("length of z_lower in the guess", &self.z_lower, m),
            ("length of z_upper in the guess", &self.z_upper, m),
            ("length of x_lower_z in the guess", &self.x_lower_z, n),
            ("length of x_upper_z in the guess", &self.x_upper_z, n),
        ] {
            check_guess(rule, values, expected)?;
        }
        Ok(())
    }
}

pub(crate) fn check_guess(
    rule: &'static str,
    values: &[f64],
    expected: usize,
) -> Result<(), Error> {
    Error::check_size(rule, values.len(), expected)?;
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Value("a guess must be finite"))
    }
}
