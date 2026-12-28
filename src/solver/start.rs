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
use crate::kkt::Point;
use crate::scaled::{ScaledProblem, largest};
use crate::{Error, Solution};

/// Smallest product `s z` at the start.
const SMALLEST_PRODUCT: f64 = 1e-10;
/// Product `s z` of a warm start, relative to the residual of the guess.
const WARM_PRODUCT: f64 = 0.1;
/// Smallest slack in the estimate of the multipliers.
const SMALLEST_SLACK: f64 = 1e-4;

/// A guess of the solution, from which [`Solver::solve_from`] starts.
///
/// A slice of variables or an earlier [`Solution`] converts into a guess.
#[derive(Clone, Copy, Debug)]
pub struct Guess<'a> {
    /// The variables.
    pub x: &'a [f64],
    /// The multipliers. Without them, the solver estimates them from `x`, which
    /// costs as much as the standard starting point.
    pub multipliers: Option<Multipliers<'a>>,
}

/// A guess of all multipliers, with the signs of [`Solution`].
///
/// Negative multipliers of inequalities and multipliers of infinite limits count
/// as zero.
#[derive(Clone, Copy, Debug)]
pub struct Multipliers<'a> {
    /// Multipliers of the equalities.
    pub y: &'a [f64],
    /// Multipliers of `h_lower ≤ G x`.
    pub z_lower: &'a [f64],
    /// Multipliers of `G x ≤ h_upper`.
    pub z_upper: &'a [f64],
    /// Multipliers of `x_lower ≤ x`.
    pub x_lower_z: &'a [f64],
    /// Multipliers of `x ≤ x_upper`.
    pub x_upper_z: &'a [f64],
}

impl<'a> From<&'a [f64]> for Guess<'a> {
    fn from(x: &'a [f64]) -> Self {
        Self {
            x,
            multipliers: None,
        }
    }
}

impl<'a, const N: usize> From<&'a [f64; N]> for Guess<'a> {
    fn from(x: &'a [f64; N]) -> Self {
        x.as_slice().into()
    }
}

impl<'a> From<&'a Vec<f64>> for Guess<'a> {
    fn from(x: &'a Vec<f64>) -> Self {
        x.as_slice().into()
    }
}

impl<'a> From<&'a Solution> for Guess<'a> {
    fn from(solution: &'a Solution) -> Self {
        Self {
            x: &solution.x,
            multipliers: Some(Multipliers {
                y: &solution.y,
                z_lower: &solution.z_lower,
                z_upper: &solution.z_upper,
                x_lower_z: &solution.x_lower_z,
                x_upper_z: &solution.x_upper_z,
            }),
        }
    }
}

impl Guess<'_> {
    pub(super) fn validate(&self, problem: &ScaledProblem) -> Result<(), Error> {
        let check = |rule, values: &[f64], expected| {
            if values.len() != expected {
                return Err(Error::Dimension {
                    rule,
                    found: values.len(),
                    expected,
                });
            }
            if values.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err(Error::Value("a guess must be finite"))
            }
        };
        let (n, p, m) = (problem.n, problem.p, problem.m);
        check("the guess of x is as long as c", self.x, n)?;
        if let Some(guess) = &self.multipliers {
            check("the guess of y is as long as b", guess.y, p)?;
            check("the guess of z_lower has a value per row", guess.z_lower, m)?;
            check("the guess of z_upper has a value per row", guess.z_upper, m)?;
            check("the guess of x_lower_z is as long as c", guess.x_lower_z, n)?;
            check("the guess of x_upper_z is as long as c", guess.x_upper_z, n)?;
        }
        Ok(())
    }

    /// Converts the guess to the units of the scaled problem. Leaves the slacks,
    /// and without multipliers also `y` and `z`, as they are.
    pub(super) fn load(&self, problem: &ScaledProblem, point: &mut Point) {
        for ((x, guess), scale) in point.x.iter_mut().zip(self.x).zip(&problem.x_scale) {
            *x = guess / scale;
        }
        let Some(guess) = &self.multipliers else {
            return;
        };
        for ((y, guess), scale) in point.y.iter_mut().zip(guess.y).zip(&problem.equality_scale) {
            *y = guess * problem.cost_scale / scale;
        }
        for (z, limit) in point.z.iter_mut().zip(&problem.limits) {
            let guess = match (limit.row.checked_sub(problem.m), limit.sign < 0.) {
                (None, true) => guess.z_lower[limit.row],
                (None, false) => guess.z_upper[limit.row],
                (Some(j), true) => guess.x_lower_z[j],
                (Some(j), false) => guess.x_upper_z[j],
            };
            *z = guess.max(0.) * problem.cost_scale / problem.row_scale[limit.row];
        }
    }
}

impl Solver {
    /// Chooses the starting point without a guess. One linear solve with
    /// `s = z = 1` minimizes the objective plus penalties on the constraints and
    /// slacks. It gives `s = -z`, so the signs still have to be corrected.
    ///
    /// The paper shifts all entries of `s` and `z` by the most negative one, after
    /// which one large violation has moved every entry far away. Here the mean
    /// product after such a shift only serves as the target `μ` of the map.
    pub(super) fn cold_start(&mut self) -> bool {
        self.point.s.fill(1.);
        self.point.z.fill(1.);
        let solved = self.with_factorization(|solver| {
            for (r, c) in solver.rhs.x.iter_mut().zip(&solver.problem.c) {
                *r = -c;
            }
            solver.rhs.y.copy_from_slice(&solver.problem.b);
            solver.rhs.z.copy_from_slice(&solver.problem.h);
            solver.rhs.s.fill(0.);
            solver
                .kkt
                .solve(&solver.problem, &solver.rhs, &mut solver.step)
        });
        if !solved {
            return false;
        }
        let (point, step) = (&mut self.point, &self.step);
        point.x.copy_from_slice(&step.x);
        point.y.copy_from_slice(&step.y);
        if step.z.is_empty() {
            return true;
        }
        let shift = |values: &[f64]| values.iter().fold(0f64, |shift, v| shift.max(-v));
        let (shift_s, shift_z) = (shift(&step.s), shift(&step.z));
        let products = step.s.iter().zip(&step.z);
        let sum: f64 = products.map(|(s, z)| (s + shift_s) * (z + shift_z)).sum();
        let mu = (sum / step.z.len() as f64).max(SMALLEST_PRODUCT);
        for ((s, z), &v) in point.s.iter_mut().zip(&mut point.z).zip(&step.z) {
            (*z, *s) = pair(v, mu);
        }
        true
    }

    /// Moves the guess in `x`, `y` and `z` into the interior. The slacks follow from
    /// `x`, so a limit that the guess exceeds has a negative one, which the
    /// projection turns into a multiplier.
    pub(super) fn warm_start(&mut self) {
        self.set_slacks();
        let Point { s, z, .. } = &mut self.point;
        for (s, z) in s.iter_mut().zip(z) {
            let v = *s - *z;
            (*s, *z) = (v.max(0.), (-v).max(0.));
        }
        self.evaluate();
        let Point { x, y, z, .. } = &self.residual;
        let error = largest([x, y, z].into_iter().flatten().copied());
        let mu = (WARM_PRODUCT * error).max(SMALLEST_PRODUCT);
        let Point { s, z, .. } = &mut self.point;
        for (s, z) in s.iter_mut().zip(z) {
            (*s, *z) = pair(*s - *z, mu);
        }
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
        let solved = self.with_factorization(|solver| {
            let (problem, x, rhs) = (&solver.problem, &solver.point.x, &mut solver.rhs);
            for (r, c) in rhs.x.iter_mut().zip(&problem.c) {
                *r = -c;
            }
            problem.hessian.add_symmetric_mul(-1., x, &mut rhs.x);
            rhs.y.copy_from_slice(&problem.b);
            problem.at.add_transpose_mul(-1., x, &mut rhs.y);
            rhs.z.fill(0.);
            rhs.s.fill(0.);
            solver.kkt.solve(problem, rhs, &mut solver.step)
        });
        let blocks = [
            (&mut self.point.y, &self.step.y, f64::NEG_INFINITY),
            (&mut self.point.z, &self.step.z, 0.),
        ];
        for (out, step, smallest) in blocks {
            for (out, v) in out.iter_mut().zip(step) {
                // Without an estimate, the warm start still has the variables.
                *out = if solved { v.max(smallest) } else { 0. };
            }
        }
    }

    /// `s = h - H x`, which may be negative.
    fn set_slacks(&mut self) {
        let problem = &self.problem;
        problem.rows(&self.point.x, &mut self.rows);
        let limits = problem.limits.iter().zip(&problem.h);
        for (s, (limit, h)) in self.point.s.iter_mut().zip(limits) {
            *s = h - limit.sign * self.rows[limit.row];
        }
    }
}

/// The positive numbers `a` and `b` with the given `a - b` and `a b`.
fn pair(difference: f64, product: f64) -> (f64, f64) {
    // The larger root first, which adds numbers of the same sign.
    let root = (difference.abs() + (difference * difference + 4. * product).sqrt()) / 2.;
    if difference > 0. {
        (root, product / root)
    } else {
        (product / root, root)
    }
}
