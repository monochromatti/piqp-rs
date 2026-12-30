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

use super::{Guess, Solver, Start, Status};
use crate::kkt::SolveCheck;
use crate::ldlt::FactorError;
use crate::scaled::Point;
use crate::vector::largest;
use std::iter::zip;

/// Smallest product `s z` at the start.
const SMALLEST_PRODUCT: f64 = 1e-10;
/// Product `s z` of a warm start, relative to the residual of the guess.
const WARM_PRODUCT: f64 = 0.1;
/// Smallest slack in the estimate of the multipliers.
const SMALLEST_SLACK: f64 = 1e-4;

/// Assuming the observed contraction persists, will the error reach one
/// tolerance unit within the remaining work? Compare in log space to avoid
/// forming the potentially tiny power (now / before)^remaining.
fn worth_continuing(before: f64, now: f64, remaining: usize) -> bool {
    remaining > 0
        && before.is_finite()
        && now > 0.
        && now < before
        && now.ln() <= remaining as f64 * (before / now).ln()
}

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
        let Point { x, y, z, s } = &self.step;
        self.point.x.copy_from_slice(x);
        self.point.y.copy_from_slice(y);
        let shift = |values: &[f64]| values.iter().fold(0f64, |shift, v| shift.max(-v));
        let (shift_s, shift_z) = (shift(s), shift(z));
        let sum: f64 = zip(s, z).map(|(s, z)| (s + shift_s) * (z + shift_z)).sum();
        let mu = (sum / z.len() as f64).max(SMALLEST_PRODUCT);
        for (k, z) in z.iter().enumerate() {
            (self.point.z[k], self.point.s[k]) = pair(*z, mu);
        }
        Ok(())
    }

    /// A rejected prediction may have changed every component of the point.
    /// Reload the saved solution before preparing the ordinary warm start.
    pub(super) fn warm_attempt(&mut self, guess: Guess) -> Option<Status> {
        match guess {
            Guess::PreviousSolution if self.predict_warm() => return Some(Status::Solved),
            Guess::PreviousSolution => self.problem.load(&self.solution, &mut self.point),
            Guess::Supplied => {}
        }
        self.warm_start();
        self.iterate(Start::Warm)
    }

    /// Moves the guess in `x`, `y` and `z` into the interior. The slacks follow from
    /// `x`, so a limit that the guess exceeds has a negative one, which the
    /// projection turns into a multiplier.
    fn warm_start(&mut self) {
        self.set_slacks();
        self.map_pairs(0.);
        self.evaluate();
        let Point { x, y, z, .. } = &self.residual;
        let error = largest(&[x, y, z].map(|r| largest(r)));
        self.map_pairs((WARM_PRODUCT * error).max(SMALLEST_PRODUCT));
    }

    /// Predicts a point for new vectors by projected chord iterations. The last
    /// factors usually belong to the penultimate iterate. Solve for the defect
    /// in the new equations with zero change in the complementarity products,
    /// then project the pairs back into the interior. Only keep a point that
    /// passes the same optimality tests as any other iterate.
    fn predict_warm(&mut self) -> bool {
        if !self.kkt.can_reuse(self.state.shift()) || self.settings.deadline().passed() {
            return false;
        }
        // Each Newton step needs at least one solve and one evaluation.
        // Allow at most that many corrections, ignoring the saved factorizations.
        let budget = self.previous_steps.min(self.settings.max_iter);
        let mut before = None;
        for remaining in (0..=budget).rev() {
            self.evaluate();
            let quality = &self.state.quality;
            if self.settings.accepts(quality) {
                let Point { x, y, z, s } = &self.point;
                return x.iter().chain(y).chain(z).chain(s).all(|v| v.is_finite());
            }
            let now = self.settings.error_ratio(quality);
            if remaining == 0
                || !now.is_finite()
                || self.settings.deadline().passed()
                || before.is_some_and(|last| !worth_continuing(last, now, remaining))
            {
                return false;
            }
            before = Some(now);
            let Some(mut factors) = self.kkt.previous(self.state.shift()) else {
                return false;
            };
            self.rhs.x.copy_from_slice(&self.residual.x);
            self.rhs.y.copy_from_slice(&self.residual.y);
            self.rhs.z.copy_from_slice(&self.residual.z);
            self.rhs.s.fill(0.);
            if !factors.solve(
                &self.problem,
                &self.rhs,
                SolveCheck::Unchecked,
                &mut self.step,
            ) {
                return false;
            }
            let (v, d) = (&mut self.point, &self.step);
            for (value, delta) in [
                (&mut v.x, &d.x),
                (&mut v.y, &d.y),
                (&mut v.z, &d.z),
                (&mut v.s, &d.s),
            ] {
                crate::vector::add_scaled(value, 1., delta);
            }
            // Near a tie the map moves each component by at most sqrt(product).
            // A full warm-start product would disturb an already accurate point.
            self.map_pairs(f64::EPSILON * f64::EPSILON);
        }
        false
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
                s.state.dual.weight,
                s.state.primal.weight,
                s.state.shift(),
                s.settings.deadline(),
            )?;
            Ok(factored.solve(&s.problem, &s.rhs, SolveCheck::Checked, &mut s.step))
        })
    }

    /// `s = h - H x`, which may be negative.
    fn set_slacks(&mut self) {
        let (problem, Point { x, s, .. }) = (&self.problem, &mut self.point);
        let rows = &mut self.rows.values;
        problem.set_row_values(x, rows);
        for (s, (h, value)) in zip(s, zip(&problem.h, problem.limit_values(rows))) {
            *s = h - value;
        }
    }

    /// Applies the map to every pair.
    fn map_pairs(&mut self, mu: f64) {
        for (s, z) in zip(&mut self.point.s, &mut self.point.z) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_must_fit_the_remaining_work() {
        // A quarter of the previous error gives 16 -> 4 -> 1.
        assert!(worth_continuing(64., 16., 2));
        assert!(!worth_continuing(64., 16., 1));
        // Slow progress can still be worthwhile near the target.
        assert!(worth_continuing(1.5, 1.2, 1));
        assert!(!worth_continuing(1.5, 1.2, 0));
        assert!(!worth_continuing(2., 2., 100));
        assert!(!worth_continuing(2., 3., 100));
        assert!(!worth_continuing(f64::INFINITY, 2., 10));
        assert!(!worth_continuing(4., f64::NAN, 10));
    }
}
