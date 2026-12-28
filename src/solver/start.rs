//! Where the iterations start.
//!
//! An interior-point method needs a point whose slacks `s` and multipliers `z` are
//! positive and whose products `s z` are nearly equal. The map that provides both
//! keeps the difference `v = s - z` of each pair and sets its product to `μ`:
//!
//! ```text
//! s - z = v,  s z = μ    gives    s = (v + √(v² + 4 μ)) / 2,  z = s - v.
//! ```

use super::Solver;
use crate::scaled::Point;
use std::iter::zip;

/// Smallest product `s z` at the start.
const SMALLEST_PRODUCT: f64 = 1e-10;

impl Solver {
    /// Chooses the starting point. One linear solve with
    /// `s = z = 1` minimizes the objective plus penalties on the constraints and
    /// slacks. It gives `s = -z`, so the signs still have to be corrected.
    ///
    /// The paper shifts all entries of `s` and `z` by the most negative one, after
    /// which one large violation has moved every entry far away. Here the mean
    /// product after such a shift only serves as the target `μ` of the map.
    pub(super) fn start(&mut self) -> bool {
        self.point.x.fill(0.);
        self.point.s.fill(1.);
        self.point.z.fill(1.);
        let solved = self.factorized(|solver| {
            let (problem, rhs) = (&solver.problem, &mut solver.rhs);
            problem.evaluate_x(&solver.point.x, rhs);
            rhs.z.copy_from_slice(&problem.h);
            rhs.s.fill(0.);
            solver.kkt.solve(problem, rhs, &mut solver.step)
        });
        if !solved {
            return false;
        }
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
        true
    }
}

/// The positive numbers `a` and `b` with the given `a - b` and `a b`.
fn pair(difference: f64, product: f64) -> (f64, f64) {
    // The larger root first, which adds numbers of the same sign.
    let root = (difference.abs() + (difference * difference + 4. * product).sqrt()) / 2.;
    let other = product / root;
    if difference > 0. {
        (root, other)
    } else {
        (other, root)
    }
}
