//! The linear system of a Newton step.
//!
//! In the notation of the paper, with the inequalities `H x + s = h`, each step
//! solves
//!
//! ```text
//! (P + ρ) Δx + Aᵀ Δy + Hᵀ Δz          = r_x
//!  A Δx      - δ Δy                   = r_y
//!  H Δx              - δ Δz + Δs      = r_z
//!                      s Δz + z Δs    = r_s
//! ```
//!
//! The last equation gives `Δs`, which leaves `H Δx - (s/z + δ) Δz = q` with
//! `q = r_z - r_s / z`. Write `w = 1 / (s/z + δ)`. The limits `k` of one row share
//! its coefficients `g` and enter the first equation only through their net force
//! `ν = Σ sign Δz`. Adding them up gives one equation for each row,
//!
//! ```text
//! g Δx - ν / d = t / d,    d = Σ w,    t = Σ sign w q.
//! ```
//!
//! A row that limits one variable `x_j` has the single coefficient `β`, so its
//! force `ν = d β Δx_j - t` goes into the diagonal of the first equation. The
//! remaining system in `(Δx, Δy, ν)`,
//!
//! ```text
//! P + ρ + β² d   Aᵀ   Gᵀ
//! A             -δ
//! G                  -1/d
//! ```
//!
//! is symmetric and quasi-definite. Both constraint blocks have the form
//! `B Δx - C ν = r` with a diagonal `C`, the compliance. [`KktForm`] says in which of
//! them `ν = C⁻¹ (B Δx - r)` is also eliminated, which adds `Bᵀ C⁻¹ B` to the block in
//! `x`.

use crate::Error;
use crate::ldlt::Ldlt;
use crate::scaled::{Point, ScaledProblem};
use crate::sparse::{CscMatrix, largest};
use std::iter::zip;
use std::mem::{replace, swap};
use std::ops::Range;

/// Which multipliers are eliminated from the linear system of each step.
///
/// Elimination gives a smaller matrix, which pays off when the rows of the
/// eliminated constraints have few entries. A row with `r` entries adds a dense
/// block of `r × r` to the matrix.
///
/// It also loses accuracy, because the weights of the eliminated constraints
/// grow without bound near the solution. This matters most for the equalities
/// of badly scaled linear programs, some of which only `Full` solves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KktForm {
    /// Keep all multipliers. A safe choice for every pattern.
    #[default]
    Full,
    /// Eliminate the multipliers of `A x = b`.
    CondenseEqualities,
    /// Eliminate the multipliers of the rows of `G`.
    CondenseInequalities,
    /// Eliminate both, which leaves a positive definite matrix in `x`.
    CondenseAll,
}

/// The multipliers of `A` or `G` in the reduced system.
struct Block {
    /// Their place behind `Δx`. Eliminated ones come last.
    range: Range<usize>,
    eliminated: bool,
    /// `δ` for `A` and `1/d` for `G`. Infinite for a row without limits, which has no
    /// force.
    compliance: Vec<f64>,
}

pub(crate) struct KktSystem {
    factors: Ldlt,
    /// The position in the factorized matrix of each of its terms.
    position: Vec<usize>,
    /// Order of the factorized matrix.
    size: usize,
    /// Of `A` and `G`.
    blocks: [Block; 2],
    /// `ρ + β² d` for each variable.
    curvature: Vec<f64>,
    /// Added to every diagonal element of the factorized matrix, in the
    /// direction of its sign. Refinement removes its effect.
    shift: f64,

    /// `w` for each limit, and `d` and `t` for each row.
    limit_weight: Vec<f64>,
    row_weight: Vec<f64>,
    row_load: Vec<f64>,
    /// `s` and `z` of the last factorization.
    s: Vec<f64>,
    z: Vec<f64>,

    /// Vectors `(Δx, Δy, ν)` of the reduced system.
    rhs: Vec<f64>,
    solution: Vec<f64>,
    correction: Vec<f64>,
    error: Vec<f64>,
}

impl KktSystem {
    pub fn new(problem: &ScaledProblem, form: KktForm) -> Result<Self, Error> {
        let (n, p, m) = (problem.n, problem.p, problem.m);
        let (y, force, kept) = match form {
            KktForm::Full => (0..p, p..p + m, p + m),
            KktForm::CondenseEqualities => (m..m + p, 0..m, m),
            KktForm::CondenseInequalities => (0..p, p..p + m, p),
            KktForm::CondenseAll => (0..p, p..p + m, 0),
        };
        let blocks = [y, force].map(|range| Block {
            eliminated: range.end > kept,
            compliance: vec![1.; range.len()],
            range,
        });
        let curvature = vec![0.; n];
        let mut places = Vec::new();
        for_each_term(problem, &curvature, &blocks, 0., |i, j, _| {
            places.push((i, j));
        });
        let (pattern, position) = CscMatrix::from_places(n + kept, n + kept, places);
        let (limits, unknowns) = (2 * (m + n), || vec![0.; n + p + m]);
        Ok(Self {
            factors: Ldlt::new(&pattern)?,
            position,
            size: n + kept,
            blocks,
            curvature,
            shift: 0.,
            limit_weight: Vec::with_capacity(limits),
            row_weight: vec![0.; m + n],
            row_load: vec![0.; m + n],
            s: Vec::with_capacity(limits),
            z: Vec::with_capacity(limits),
            rhs: unknowns(),
            solution: unknowns(),
            correction: unknowns(),
            error: unknowns(),
        })
    }

    /// Factorizes the matrix at a point. With `shifted`, a small multiple of the
    /// identity makes the pivots safer, and `solve` refines its solutions.
    /// Returns false if a pivot vanishes.
    pub fn factorize(
        &mut self,
        problem: &ScaledProblem,
        point: &Point,
        [rho, delta]: [f64; 2],
        shifted: bool,
    ) -> bool {
        self.s.clone_from(&point.s);
        self.z.clone_from(&point.z);
        self.limit_weight.clear();
        self.row_weight.fill(0.);
        for (limit, (s, z)) in zip(&problem.limits, zip(&self.s, &self.z)) {
            let w = 1. / (s / z + delta);
            self.limit_weight.push(w);
            self.row_weight[limit.row] += w;
        }
        let (d, beta) = (&self.row_weight, problem.beta());
        for j in 0..problem.n {
            self.curvature[j] = rho + beta[j] * beta[j] * d[problem.m + j];
        }
        let [equalities, inequalities] = &mut self.blocks;
        equalities.compliance.fill(delta);
        for (c, d) in zip(&mut inequalities.compliance, d) {
            *c = 1. / d;
        }
        self.shift = if shifted { 1e-8 } else { 0. };

        let matrix = self.factors.values_mut();
        matrix.fill(0.);
        let mut position = self.position.iter();
        for_each_term(
            problem,
            &self.curvature,
            &self.blocks,
            self.shift,
            |_, _, v| {
                matrix[*position.next().expect("the pattern has all terms")] += v;
            },
        );
        self.factors.factorize()
    }

    /// Solves for the step. Returns false if it is not finite.
    pub fn solve(&mut self, problem: &ScaledProblem, r: &Point, step: &mut Point) -> bool {
        let (n, m, beta) = (problem.n, problem.m, problem.beta());
        self.row_load.fill(0.);
        for (k, limit) in problem.limits.iter().enumerate() {
            let q = r.z[k] - r.s[k] / self.z[k];
            step.z[k] = q;
            self.row_load[limit.row] += limit.sign * self.limit_weight[k] * q;
        }
        let (x, multipliers) = self.rhs.split_at_mut(n);
        for j in 0..n {
            x[j] = r.x[j] + beta[j] * self.row_load[m + j];
        }
        let [y, force] = self.blocks.each_ref().map(|block| block.range.clone());
        multipliers[y.clone()].copy_from_slice(&r.y);
        for (out, (t, d)) in zip(
            &mut multipliers[force.clone()],
            zip(&self.row_load, &self.row_weight),
        ) {
            *out = if *d > 0. { t / d } else { 0. };
        }

        if !self.solve_reduced(problem) {
            return false;
        }
        let (x, multipliers) = self.solution.split_at(n);
        step.x.copy_from_slice(x);
        step.y.copy_from_slice(&multipliers[y]);
        let force = &multipliers[force];

        // Divide the force of each row among its limits.
        let mut k = 0;
        for limits in problem.limits.chunk_by(|a, b| a.row == b.row) {
            let row = limits[0].row;
            let w = &self.limit_weight[k..k + limits.len()];
            let dz = &mut step.z[k..k + limits.len()];
            if let Some(j) = row.checked_sub(m) {
                for i in 0..limits.len() {
                    dz[i] = w[i] * (limits[i].sign * (beta[j] * x[j]) - dz[i]);
                }
            } else if let [lower, upper] = dz {
                // In terms of the force, which avoids subtracting nearly equal
                // numbers.
                let shared = w[0] * w[1] * (*lower + *upper);
                *lower = (-w[0] * force[row] - shared) / (w[0] + w[1]);
                *upper = (w[1] * force[row] - shared) / (w[0] + w[1]);
            } else {
                dz[0] = limits[0].sign * force[row];
            }
            k += limits.len();
        }
        for k in 0..self.s.len() {
            step.s[k] = (r.s[k] - self.s[k] * step.z[k]) / self.z[k];
        }
        // A sum is finite only if all its terms are.
        let blocks = [&step.x, &step.y, &step.z, &step.s];
        blocks.into_iter().flatten().sum::<f64>().is_finite()
    }

    /// Solves the reduced system for `rhs`. Iterative refinement repeats the
    /// solve for the remaining error while that error falls quickly.
    fn solve_reduced(&mut self, problem: &ScaledProblem) -> bool {
        let accurate = if self.shift == 0. { 1e-8 } else { 1e-12 };
        let target = accurate * (1. + norm(&self.rhs));
        self.error.copy_from_slice(&self.rhs);
        self.apply_inverse(problem);
        swap(&mut self.solution, &mut self.correction);
        let mut error = self.remaining_error(problem);
        for _ in 0..10 {
            if error <= target || !error.is_finite() {
                break;
            }
            self.apply_inverse(problem);
            for (new, old) in zip(&mut self.correction, &self.solution) {
                *new += old;
            }
            swap(&mut self.solution, &mut self.correction);
            let previous = replace(&mut error, self.remaining_error(problem));
            if error > previous || error.is_nan() {
                // `correction` holds the previous solution.
                swap(&mut self.solution, &mut self.correction);
                error = previous;
                break;
            }
            if 5. * error > previous {
                break;
            }
        }
        error.is_finite() && (error <= target || self.shift > 0.)
    }

    /// `correction = K⁻¹ error` for the factorized matrix `K`.
    fn apply_inverse(&mut self, problem: &ScaledProblem) {
        let n = problem.n;
        let eliminated = || {
            let blocks = zip(&self.blocks, [&problem.at, &problem.gt]);
            blocks.filter(|(block, _)| block.eliminated)
        };
        self.correction.copy_from_slice(&self.error);
        for (block, rows) in eliminated() {
            // r_x + Bᵀ C⁻¹ r
            let (x, multipliers) = self.correction.split_at_mut(n);
            let r = &mut multipliers[block.range.clone()];
            for (r, c) in zip(&mut *r, &block.compliance) {
                *r /= c + self.shift;
            }
            rows.add_mul(1., r, x);
        }
        self.factors.solve(&mut self.correction[..self.size]);
        for (block, rows) in eliminated() {
            // ν = C⁻¹ (B Δx - r)
            let (x, multipliers) = self.correction.split_at_mut(n);
            let force = &mut multipliers[block.range.clone()];
            force.fill(0.);
            rows.add_transpose_mul(1., x, force);
            let r = &self.error[n..][block.range.clone()];
            for (force, (r, c)) in zip(force, zip(r, &block.compliance)) {
                *force = (*force - r) / (c + self.shift);
            }
        }
    }

    /// Sets `error = rhs - K solution` for the matrix `K` without the shift, and
    /// returns its norm.
    fn remaining_error(&mut self, problem: &ScaledProblem) -> f64 {
        let n = problem.n;
        let (x, multipliers) = self.solution.split_at(n);
        let (error_x, error) = self.error.split_at_mut(n);
        let (rhs_x, rhs) = self.rhs.split_at(n);
        error_x.copy_from_slice(rhs_x);
        problem.hessian.add_symmetric_mul(-1., x, error_x);
        for (e, (d, x)) in zip(&mut *error_x, zip(&self.curvature, x)) {
            *e -= d * x;
        }
        for (block, rows) in zip(&self.blocks, [&problem.at, &problem.gt]) {
            let (range, c) = (&block.range, &block.compliance);
            let (force, rhs) = (&multipliers[range.clone()], &rhs[range.clone()]);
            let error = &mut error[range.clone()];
            rows.add_mul(-1., force, error_x);
            for i in 0..c.len() {
                error[i] = rhs[i] + c[i] * force[i];
            }
            rows.add_transpose_mul(-1., x, error);
            // A row without limits is not part of the system.
            for (error, _) in zip(error, c).filter(|(_, c)| c.is_infinite()) {
                *error = 0.;
            }
        }
        norm(&self.error)
    }
}

/// Calls `add(i, j, v)` for every term `v` of the factorized matrix, whose element
/// `(i, j)` of the upper triangle is the sum of its terms. The places and their
/// order depend on the pattern alone.
fn for_each_term(
    problem: &ScaledProblem,
    curvature: &[f64],
    blocks: &[Block; 2],
    shift: f64,
    mut add: impl FnMut(usize, usize, f64),
) {
    for (j, d) in curvature.iter().enumerate() {
        for (i, v) in problem.hessian.column(j) {
            add(i, j, v);
        }
        add(j, j, d + shift);
    }
    for (block, rows) in zip(blocks, [&problem.at, &problem.gt]) {
        for (r, c) in block.compliance.iter().map(|c| c + shift).enumerate() {
            if block.eliminated {
                for (j, vj) in rows.column(r) {
                    for (i, vi) in rows.column(r).take_while(|&(i, _)| i <= j) {
                        add(i, j, 1. / c * vi * vj);
                    }
                }
            } else {
                // Without limits, the row becomes `-ν = 0`.
                let (scale, c) = if c.is_finite() { (1., c) } else { (0., 1.) };
                let k = problem.n + block.range.start + r;
                rows.column(r).for_each(|(j, v)| add(j, k, scale * v));
                add(k, k, -c);
            }
        }
    }
}

fn norm(v: &[f64]) -> f64 {
    largest(v.iter().copied())
}
