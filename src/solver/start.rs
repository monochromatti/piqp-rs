//! Where the iterations start.
//!
//! An interior-point method needs a point whose slacks `s` and multipliers `z` are
//! positive and whose products `s z` are nearly equal. The map that provides both
//! keeps the difference `v = s - z` of each pair and sets its product to `μ`:
//!
//! ```text
//! s - z = v,  s z = μ    gives    s = (v + √(v² + 4 μ)) / 2,  z = s - v.
//! ```
//!
//! For `μ → 0` it becomes the projection `s = max(v, 0)`, `z = max(-v, 0)`.
//!
//! The cold start applies the map to the solution of one linear system. The warm
//! start applies it to a guess, as Chen, Goulart and Jones propose in "A
//! warmstarting technique for general conic optimization in interior point
//! methods" (arXiv 2512.00693). With `μ` near the residual that the projected guess
//! leaves in the new problem, the change of `s` and `z` is of the same size as the
//! error that is already there.

use super::Solver;
use crate::kkt::SolveCheck;
use crate::ldlt::FactorError;
use crate::scaled::PrimalDual;
use crate::vector::largest;
use std::iter::zip;

/// Smallest product `s z` at the start.
const SMALLEST_PRODUCT: f64 = 1e-10;
/// Product `s z` of a warm start, relative to the residual of the guess.
const WARM_PRODUCT: f64 = 0.1;
/// Smallest slack in the estimate of the multipliers.
const SMALLEST_SLACK: f64 = 1e-4;

impl Solver {
    /// Chooses the starting point without a guess. One linear solve with
    /// `s = z = 1` minimizes the objective plus penalties on the constraints and
    /// slacks. It gives `s = -z`, so the signs still have to be corrected.
    ///
    /// The paper shifts all entries of `s` and `z` by the most negative one, after
    /// which one large violation has moved every entry far away. Here the mean
    /// product after such a shift only serves as the target `μ` of the map.
    pub(super) fn cold_start(&mut self) -> Result<(), FactorError> {
        self.point.x.fill(0.);
        self.point.y.fill(0.);
        self.point.s.fill(1.);
        self.point.z.fill(1.);
        self.problem.evaluate_x(&self.point.x, &mut self.rhs);
        self.rhs.z.copy_from_slice(&self.problem.h);
        self.rhs.s.fill(0.);
        self.solve_rhs()?;
        self.point.x.copy_from_slice(&self.step.x);
        self.point.y.copy_from_slice(&self.step.y);
        let (s, z) = (&self.step.s, &self.step.z);
        let shift = |values: &[f64]| values.iter().fold(0f64, |shift, v| shift.max(-v));
        let (shift_s, shift_z) = (shift(s), shift(z));
        let sum: f64 = zip(s, z).map(|(s, z)| (s + shift_s) * (z + shift_z)).sum();
        let mu = (sum / z.len() as f64).max(SMALLEST_PRODUCT);
        for (k, z) in z.iter().enumerate() {
            (self.point.z[k], self.point.s[k]) = pair(*z, mu);
        }
        Ok(())
    }

    /// Moves the guess in `x`, `y` and `z` into the interior. The slacks follow from
    /// `x`, so a limit that the guess exceeds has a negative one, which the
    /// projection turns into a multiplier.
    pub(super) fn warm_start(&mut self) {
        self.set_slacks();
        self.map_pairs(0.);
        self.evaluate();
        let PrimalDual { x, y, z } = &self.residual;
        let error = largest(&[x, y, z].map(|r| largest(r)));
        self.map_pairs((WARM_PRODUCT * error).max(SMALLEST_PRODUCT));
    }

    /// Estimates `y` and `z` for a guess of `x` alone. They are the forces that hold
    /// `x` in place against the slope of the objective. One linear solve finds
    /// them, for constraints that yield in proportion to their slack: those near
    /// their limit take most of the force.
    pub(super) fn estimate_multipliers(&mut self) {
        self.set_slacks();
        for s in &mut self.point.s {
            *s = s.max(SMALLEST_SLACK);
        }
        self.point.z.fill(1.);
        self.problem.evaluate_x(&self.point.x, &mut self.rhs);
        self.rhs.z.fill(0.);
        self.rhs.s.fill(0.);
        if self.solve_rhs().is_err() {
            // The variables alone still help.
            self.step.y.fill(0.);
            self.step.z.fill(0.);
        }
        self.point.y.copy_from_slice(&self.step.y);
        for (z, dz) in zip(&mut self.point.z, &self.step.z) {
            *z = dz.max(0.);
        }
    }

    /// Factorizes at `point` and solves `K step = rhs`.
    fn solve_rhs(&mut self) -> Result<(), FactorError> {
        self.retry_factorized(|s| {
            let mut factored = s.kkt.factorize(
                &s.problem,
                &s.point,
                s.state.weights.dual,
                s.state.weights.primal,
                s.state.shift(),
                s.settings.deadline(),
            )?;
            Ok(factored.solve(&s.problem, &s.rhs, SolveCheck::Checked, &mut s.step))
        })
    }

    /// `s = h - H x`, which may be negative.
    fn set_slacks(&mut self) {
        let (problem, point) = (&self.problem, &mut self.point);
        let rows = &mut self.rows.values;
        problem.set_row_values(&point.pd.x, rows);
        for (s, (h, value)) in zip(&mut point.s, zip(&problem.h, problem.limit_values(rows))) {
            *s = h - value;
        }
    }

    /// Applies the map to every pair.
    fn map_pairs(&mut self, mu: f64) {
        for (s, z) in zip(&mut self.point.s, &mut self.point.pd.z) {
            (*s, *z) = pair(*s - *z, mu);
        }
    }
}

/// The numbers `a, b ≥ 0` with the given `a - b` and `a b`.
fn pair(difference: f64, product: f64) -> (f64, f64) {
    // The larger root first, which adds numbers of the same sign.
    let root = (difference.abs() + (difference * difference + 4. * product).sqrt()) / 2.;
    let other = if root > 0. { product / root } else { 0. };
    if difference > 0. {
        (root, other)
    } else {
        (other, root)
    }
}
