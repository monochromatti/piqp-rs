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
//!
//! The factors belong to a matrix `F` that differs from the system matrix `K` by rounding
//! errors and sometimes by a shift of the pivots. Generalized conjugate residuals
//! (Eisenstat, Elman and Schultz, 1983) remove the difference. Each step improves the
//! solution `v` with the error `e = b - K v` along one direction,
//!
//! ```text
//! p = F⁻¹ e,    v += α p    with the α that minimizes |e - α K p|,
//! ```
//!
//! after it makes `K p` orthogonal to those of the earlier directions. Repeating
//! `v += F⁻¹ e` alone would hardly improve the parts of `v` for which the shift exceeds
//! `K`. Here, each direction can remove one such part.

use crate::Error;
use crate::ldlt::{EntryPlace, FactorError, Ldlt};
use crate::scaled::{Point, ScaledProblem};
use crate::settings::Deadline;
use crate::sparse::{CscMatrix, UpperTriangular};
use crate::vector::{add_scaled, all_finite, dot, largest, scale};
use std::iter::zip;
use std::mem::{swap, take};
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

/// Whether pivots are shifted during factorization (and solutions then refined).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shift {
    None,
    Small,
}

/// Whether [`Factored::solve`] checks and refines the residual of the solution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SolveCheck {
    Unchecked,
    Checked,
}

/// How a constraint block enters the factorized matrix.
enum BlockStorage {
    /// Kept explicitly in the KKT matrix; `places` holds the positions of `B`.
    Kept { places: Vec<EntryPlace> },
    /// Eliminated via `Bᵀ C⁻¹ B`; `places` and `products` hold `B_ri B_rj` (`i ≤ j`).
    Eliminated {
        places: Vec<EntryPlace>,
        products: Vec<f64>,
    },
}

/// The multipliers of `A` or `G` in the reduced system.
struct Block {
    /// Their place behind `Δx`. Eliminated ones come last.
    range: Range<usize>,
    /// `δ` for `A` and `1/d` for `G`. Infinite for a row without limits.
    compliance: Vec<f64>,
    storage: BlockStorage,
}

struct Blocks {
    equalities: Block,
    inequalities: Block,
}

impl Blocks {
    fn paired<'a>(&'a self, problem: &'a ScaledProblem) -> [(&'a Block, &'a CscMatrix); 2] {
        [
            (&self.equalities, &problem.at),
            (&self.inequalities, &problem.gt),
        ]
    }
}

/// The error of an accurate solution, relative to the right-hand side.
const ACCURATE: f64 = 1e-8;
/// The error at which refinement ends.
const REFINED: f64 = 1e-12;
/// The largest number of directions along which a solution is improved.
const DIRECTIONS: usize = 5;

/// A direction `p` and its image `K p`, which has the length one.
#[derive(Clone, Default)]
struct Direction {
    step: Vec<f64>,
    image: Vec<f64>,
}

/// Estimates from the fixed pattern, in scalar arithmetic operations.
struct Work {
    factor: f64,
    solve: f64,
    multiply: f64,
}

impl Work {
    /// After the first prediction, compare additional passes with rebuilding
    /// the ordinary warm start and taking `steps` Newton steps. The warm
    /// start evaluates twice. Each step evaluates once and checks one
    /// linear solve. With a shift every solve checks the linear residual.
    /// This counts sparse kernels only, omitting optional refinement and
    /// vector operations. It estimates relative work, not elapsed time.
    fn prediction_budget(&self, has_limits: bool, shifted: bool, steps: usize) -> usize {
        let solves = if has_limits { 2. } else { 1. };
        let checks = if shifted { solves } else { 1. };
        let restart = 2. * self.multiply
            + steps as f64 * (self.factor + solves * self.solve + (1. + checks) * self.multiply);
        let pass = self.solve + self.multiply * if shifted { 2. } else { 1. };
        (restart / pass.max(1.)) as usize
    }
}

pub(crate) struct KktSystem {
    factors: Ldlt,
    work: Work,
    /// The places in the factorized matrix of the entries of `P` and of the diagonal.
    hessian: Vec<EntryPlace>,
    diagonal: Vec<EntryPlace>,
    blocks: Blocks,
    /// `ρ + β² d` for each variable.
    curvature: Vec<f64>,
    /// Added to the size of every pivot. Refinement removes its effect.
    shift: f64,
    /// Whether the error of the last checked solution is small.
    accurate: bool,
    /// A successful factorization with the current matrices and limit identities.
    valid: bool,

    /// `w` for each limit, and `d` and `t` for each row.
    limit_weight: Vec<f64>,
    row_weight: Vec<f64>,
    row_load: Vec<f64>,
    /// `s` and `1/z` of the last factorization.
    s: Vec<f64>,
    z_inverse: Vec<f64>,

    /// Vectors `(Δx, Δy, ν)` of the reduced system.
    rhs: Vec<f64>,
    solution: Vec<f64>,
    correction: Vec<f64>,
    error: Vec<f64>,
    directions: Vec<Direction>,
}

/// A [`KktSystem`] that has been successfully factorized and is ready to solve.
pub(crate) struct Factored<'a>(&'a mut KktSystem);

impl KktSystem {
    pub fn new(problem: &ScaledProblem, form: KktForm, deadline: Deadline) -> Result<Self, Error> {
        deadline.check()?;
        let (n, p, m) = (problem.n, problem.p, problem.m);
        let (y, force, kept) = match form {
            KktForm::Full => (0..p, p..p + m, p + m),
            KktForm::CondenseEqualities => (m..m + p, 0..m, m),
            KktForm::CondenseInequalities => (0..p, p..p + m, p),
            KktForm::CondenseAll => (0..p, p..p + m, 0),
        };
        // The terms of the matrix: `P`, both blocks and the diagonal.
        let entries = [problem.hessian.nnz(), problem.at.nnz(), problem.gt.nnz()];
        let mut terms = Vec::with_capacity(entries.iter().sum::<usize>() + n + kept);
        problem
            .hessian
            .entries()
            .for_each(|(i, j, _)| terms.push((i, j)));
        let mut ends = [0; 2];
        for (end, (range, rows)) in zip(&mut ends, [(&y, &problem.at), (&force, &problem.gt)]) {
            if range.end > kept {
                for_each_product(rows, |i, j, _| terms.push((i, j)));
            } else {
                let entries = rows.entries();
                entries.for_each(|(j, r, _)| terms.push((j, n + range.start + r)));
            }
            *end = terms.len();
        }
        terms.extend((0..n + kept).map(|k| (k, k)));
        deadline.check()?;

        let (pattern, position) = UpperTriangular::from_places(n + kept, terms);
        let (factors, place) = Ldlt::new(&pattern, deadline)?;
        let places: Vec<EntryPlace> = position.into_iter().map(|k| place[k]).collect();
        let block = |range: Range<usize>, places: &[EntryPlace]| {
            let storage = if range.end > kept {
                BlockStorage::Eliminated {
                    places: places.to_vec(),
                    products: vec![0.; places.len()],
                }
            } else {
                BlockStorage::Kept {
                    places: places.to_vec(),
                }
            };
            Block {
                compliance: vec![1.; range.len()],
                storage,
                range,
            }
        };
        let start = problem.hessian.nnz();
        let (limits, unknowns) = (2 * (m + n), || vec![0.; n + p + m]);
        // A symmetric or paired forward/transpose product uses at most
        // two multiply-adds per entry of P, A and G.
        let (factor, solve) = factors.work();
        let mut system = Self {
            work: Work {
                factor,
                solve,
                multiply: 4. * entries.iter().sum::<usize>() as f64,
            },
            factors,
            hessian: places[..start].to_vec(),
            diagonal: places[ends[1]..].to_vec(),
            blocks: Blocks {
                equalities: block(y, &places[start..ends[0]]),
                inequalities: block(force, &places[ends[0]..ends[1]]),
            },
            curvature: vec![0.; n],
            shift: 0.,
            valid: false,
            accurate: true,
            limit_weight: Vec::with_capacity(limits),
            row_weight: vec![0.; m + n],
            row_load: vec![0.; m + n],
            s: Vec::with_capacity(limits),
            z_inverse: Vec::with_capacity(limits),
            rhs: unknowns(),
            solution: unknowns(),
            correction: unknowns(),
            error: unknowns(),
            directions: vec![
                Direction {
                    step: unknowns(),
                    image: unknowns(),
                };
                DIRECTIONS
            ],
        };
        system.update(problem);
        Ok(system)
    }

    /// Follows a change in the values of the problem. Its patterns must be those of the
    /// first one.
    pub fn update(&mut self, problem: &ScaledProblem) {
        self.valid = false;
        for (block, rows) in [
            (&mut self.blocks.equalities, &problem.at),
            (&mut self.blocks.inequalities, &problem.gt),
        ] {
            if let BlockStorage::Eliminated { products, .. } = &mut block.storage {
                let mut products = products.iter_mut();
                for_each_product(rows, |_, _, v| {
                    *products.next().expect("the pattern has all products") = v;
                });
            }
        }
    }

    /// Factorizes the matrix at a point. With [`Shift::Small`], a small shift makes the
    /// pivots safer, and [`Factored::solve`] refines its solutions.
    pub fn factorize(
        &mut self,
        problem: &ScaledProblem,
        point: &Point,
        rho: f64,
        delta: f64,
        shift: Shift,
        deadline: Deadline,
    ) -> Result<Factored<'_>, FactorError> {
        self.valid = false;
        self.s.clone_from(&point.s);
        self.z_inverse.clear();
        self.z_inverse.extend(point.z.iter().map(|z| 1. / z));
        let weight = |(s, z_inverse): (&f64, &f64)| 1. / (s * z_inverse + delta);
        self.limit_weight.clear();
        self.limit_weight
            .extend(zip(&self.s, &self.z_inverse).map(weight));
        self.row_weight.fill(0.);
        for (limit, w) in zip(&problem.limits, &self.limit_weight) {
            self.row_weight[limit.row()] += w;
        }
        let (d, d_variables) = self.row_weight.split_at(problem.m);
        for (curvature, (beta, d)) in zip(&mut self.curvature, zip(&problem.beta, d_variables)) {
            *curvature = rho + beta * beta * d;
        }
        self.blocks.equalities.compliance.fill(delta);
        for (c, d) in zip(&mut self.blocks.inequalities.compliance, d) {
            *c = 1. / d;
        }
        self.shift = match shift {
            Shift::None => 0.,
            Shift::Small => 1e-8,
        };

        let mut matrix = self.factors.clear_values(deadline)?;
        for (&place, v) in zip(&self.hessian, problem.hessian.values()) {
            matrix[place] = *v;
        }
        let (variables, multipliers) = self.diagonal.split_at(problem.n);
        for (&place, curvature) in zip(variables, &self.curvature) {
            matrix[place] += curvature;
        }
        for (block, rows) in self.blocks.paired(problem) {
            match &block.storage {
                BlockStorage::Eliminated { places, products } => {
                    let mut terms = zip(places, products);
                    for (r, c) in block.compliance.iter().enumerate() {
                        let weight = 1. / (c + self.shift);
                        let length = rows.column(r).len();
                        for (&place, product) in terms.by_ref().take(length * (length + 1) / 2) {
                            matrix[place] += weight * product;
                        }
                    }
                }
                BlockStorage::Kept { places } => {
                    for (&place, v) in zip(places, rows.values()) {
                        matrix[place] = *v;
                    }
                    let diagonal = &multipliers[block.range.clone()];
                    for (r, (&place, c)) in zip(diagonal, &block.compliance).enumerate() {
                        matrix[place] = -c;
                        if c.is_infinite() {
                            // A row without limits is not part of the system: it becomes
                            // `-ν = 0`.
                            matrix[place] = -1.;
                            for &place in &places[rows.col_ptr()[r]..rows.col_ptr()[r + 1]] {
                                matrix[place] = 0.;
                            }
                        }
                    }
                }
            }
        }
        self.factors.factorize(self.shift, deadline)?;
        self.valid = true;
        Ok(Factored(self))
    }

    pub fn prediction_budget(&self, has_limits: bool, steps: usize) -> usize {
        self.work
            .prediction_budget(has_limits, self.shift != 0., steps)
    }

    pub fn can_reuse(&self, required: Shift) -> bool {
        self.valid && (required == Shift::None || self.shift != 0.)
    }

    /// Reuses the last linearization only while its matrix and limit layout survive.
    pub fn previous(&mut self, required: Shift) -> Option<Factored<'_>> {
        if self.can_reuse(required) {
            Some(Factored(self))
        } else {
            None
        }
    }

    /// Whether the last checked solution solves its system with a small error. A
    /// solution of a shifted factorization counts even if it does not.
    pub fn is_accurate(&self) -> bool {
        self.accurate
    }

    /// Solves the reduced system for `rhs`. Returns false if the solution is checked but
    /// not accurate.
    fn solve_reduced(&mut self, problem: &ScaledProblem, check: SolveCheck) -> bool {
        self.error.copy_from_slice(&self.rhs);
        self.apply_inverse(problem);
        swap(&mut self.solution, &mut self.correction);
        if self.shift == 0. && check == SolveCheck::Unchecked {
            return true;
        }
        let size = 1. + largest(&self.rhs);
        let target = size * if self.shift == 0. { ACCURATE } else { REFINED };
        let mut error = self.remaining_error(problem);
        for k in 0..DIRECTIONS {
            if error <= target || !error.is_finite() || !self.improve(problem, k) {
                break;
            }
            error = self.remaining_error(problem);
        }
        self.accurate = error <= ACCURATE * size;
        self.accurate || (error.is_finite() && self.shift > 0.)
    }

    /// Improves the solution along direction `k`, which it finds from the error and the
    /// earlier directions. Returns false if there is none.
    fn improve(&mut self, problem: &ScaledProblem, k: usize) -> bool {
        self.apply_inverse(problem);
        let mut new = take(&mut self.directions[k]);
        swap(&mut new.step, &mut self.correction);
        self.multiply(problem, &new.step, &mut new.image);
        for old in &self.directions[..k] {
            let share = dot(&new.image, &old.image);
            add_scaled(&mut new.image, -share, &old.image);
            add_scaled(&mut new.step, -share, &old.step);
        }
        let inverse = 1. / dot(&new.image, &new.image).sqrt();
        let found = inverse.is_finite() && inverse > 0.;
        if found {
            scale(&mut new.image, inverse);
            scale(&mut new.step, inverse);
            let length = dot(&self.error, &new.image);
            add_scaled(&mut self.solution, length, &new.step);
        }
        self.directions[k] = new;
        found
    }

    /// `correction = F⁻¹ error` for the factorized matrix `F`.
    fn apply_inverse(&mut self, problem: &ScaledProblem) {
        let n = problem.n;
        self.correction.copy_from_slice(&self.error);
        for (block, rows) in self.blocks.paired(problem) {
            if matches!(block.storage, BlockStorage::Eliminated { .. }) {
                // r_x + Bᵀ C⁻¹ r
                let (x, multipliers) = self.correction.split_at_mut(n);
                let r = &mut multipliers[block.range.clone()];
                for (r, c) in zip(&mut *r, &block.compliance) {
                    *r /= c + self.shift;
                }
                rows.add_mul(1., r, x);
            }
        }
        self.factors
            .solve(&mut self.correction[..self.diagonal.len()]);
        for (block, rows) in self.blocks.paired(problem) {
            if matches!(block.storage, BlockStorage::Eliminated { .. }) {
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
    }

    /// Sets `error = rhs - K solution` and returns its norm.
    fn remaining_error(&mut self, problem: &ScaledProblem) -> f64 {
        let mut error = take(&mut self.error);
        self.multiply(problem, &self.solution, &mut error);
        for (error, rhs) in zip(&mut error, &self.rhs) {
            *error = rhs - *error;
        }
        self.error = error;
        largest(&self.error)
    }

    /// `out = K v` for the matrix without the shift.
    fn multiply(&self, problem: &ScaledProblem, v: &[f64], out: &mut [f64]) {
        let (x, multipliers) = v.split_at(problem.n);
        let (product_x, product) = out.split_at_mut(problem.n);
        for (out, (d, x)) in zip(&mut *product_x, zip(&self.curvature, x)) {
            *out = d * x;
        }
        problem.hessian.add_symmetric_mul(1., x, product_x);
        for (block, rows) in self.blocks.paired(problem) {
            let force = &multipliers[block.range.clone()];
            let product = &mut product[block.range.clone()];
            rows.mul_both(force, product_x, x, product);
            for (product, (c, force)) in zip(product, zip(&block.compliance, force)) {
                // A row without limits is not part of the system. Its right-hand
                // side is zero.
                *product = if c.is_finite() {
                    *product - c * force
                } else {
                    0.
                };
            }
        }
    }
}

impl Factored<'_> {
    /// Solves for the step. Returns false if it is not finite or, with
    /// [`SolveCheck::Checked`], if it is not accurate.
    pub fn solve(
        &mut self,
        problem: &ScaledProblem,
        r: &Point,
        check: SolveCheck,
        step: &mut Point,
    ) -> bool {
        let kkt = &mut *self.0;
        let (n, m, beta) = (problem.n, problem.m, &problem.beta);
        for (q, (rz, (rs, z_inverse))) in zip(&mut step.z, zip(&r.z, zip(&r.s, &kkt.z_inverse))) {
            *q = rz - rs * z_inverse;
        }
        kkt.row_load.fill(0.);
        for (limit, (w, q)) in zip(&problem.limits, zip(&kkt.limit_weight, &step.z)) {
            kkt.row_load[limit.row()] += limit.sign() * (w * q);
        }
        let (load, load_variables) = kkt.row_load.split_at(m);
        let (x, multipliers) = kkt.rhs.split_at_mut(n);
        for (x, (r, (beta, t))) in zip(x, zip(&r.x, zip(beta, load_variables))) {
            *x = r + beta * t;
        }
        let y = kkt.blocks.equalities.range.clone();
        let force = kkt.blocks.inequalities.range.clone();
        multipliers[y.clone()].copy_from_slice(&r.y);
        for (out, (t, d)) in zip(&mut multipliers[force.clone()], zip(load, &kkt.row_weight)) {
            *out = if *d > 0. { t / d } else { 0. };
        }

        if !kkt.solve_reduced(problem, check) {
            return false;
        }
        let (x, multipliers) = kkt.solution.split_at(n);
        step.x.copy_from_slice(x);
        step.y.copy_from_slice(&multipliers[y]);
        let force = &multipliers[force];

        // Divide the force of each row among its limits.
        let of_rows = problem.inequality_limits;
        let (limits, limits_variables) = problem.limits.split_at(of_rows);
        let (w, w_variables) = kkt.limit_weight.split_at(of_rows);
        let (dz, dz_variables) = step.z.split_at_mut(of_rows);
        let mut k = 0;
        for limits in limits.chunk_by(|a, b| a.row() == b.row()) {
            let force = force[limits[0].row()];
            let (w, dz) = (&w[k..], &mut dz[k..]);
            if limits.len() == 2 {
                // In terms of the force, which avoids subtracting nearly equal
                // numbers.
                let shared = w[0] * w[1] * (dz[0] + dz[1]);
                dz[0] = (-w[0] * force - shared) / (w[0] + w[1]);
                dz[1] = (w[1] * force - shared) / (w[0] + w[1]);
            } else {
                dz[0] = limits[0].sign() * force;
            }
            k += limits.len();
        }
        for (limit, (w, dz)) in zip(limits_variables, zip(w_variables, dz_variables)) {
            let j = limit.row() - m;
            *dz = w * (limit.sign() * (beta[j] * x[j]) - *dz);
        }
        let pairs = zip(zip(&r.s, &kkt.s), zip(&step.z, &kkt.z_inverse));
        for (ds, ((r, s), (dz, z_inverse))) in zip(&mut step.s, pairs) {
            *ds = (r - s * dz) * z_inverse;
        }
        // An infinite `Δz` gives such a `Δs`.
        [&step.x, &step.y, &step.s]
            .into_iter()
            .all(|v| all_finite(v))
    }
}

/// Calls `add(i, j, v)` for every product `v = B_ri B_rj` with `i ≤ j`, row by row.
fn for_each_product(rows: &CscMatrix, mut add: impl FnMut(usize, usize, f64)) {
    for r in 0..rows.ncols() {
        for (j, vj) in rows.column(r) {
            for (i, vi) in rows.column(r).take_while(|&(i, _)| i <= j) {
                add(i, j, vi * vj);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Problem, Settings};

    #[test]
    fn prediction_work_tracks_the_linear_solver() {
        let work = Work {
            factor: 80.,
            solve: 10.,
            multiply: 10.,
        };
        assert_eq!(work.prediction_budget(true, false, 1), 7);
        assert_eq!(work.prediction_budget(false, false, 1), 6);
        assert_eq!(work.prediction_budget(true, true, 1), 5);
        assert_eq!(work.prediction_budget(true, false, 2), 13);
        let empty = Work {
            factor: 0.,
            solve: 0.,
            multiply: 0.,
        };
        assert_eq!(empty.prediction_budget(false, false, 1), 0);
    }

    /// `min ½ xᵀ P x` without constraints, for a diagonal `P` that is not scaled.
    fn unconstrained(diagonal: &[f64]) -> ScaledProblem {
        let n = diagonal.len();
        let entries = diagonal.iter().enumerate().map(|(j, &v)| (j, j, v));
        let p = CscMatrix::from_triplets(n, n, entries).unwrap();
        let settings = Settings {
            scaling_iter: 0,
            ..Settings::default()
        }
        .validate()
        .unwrap();
        ScaledProblem::new(&Problem::new(p, vec![0.; n]), &settings).unwrap()
    }

    #[test]
    fn refinement_removes_a_shift_that_exceeds_the_matrix() {
        // The shift is 1e-8. Repeating `v += F⁻¹ e` would leave 0.9 of the error in the
        // last variable each time. One direction for each distinct element is enough.
        let diagonal = [1., 1e-8, 3e-9, 1e-9];
        let problem = unconstrained(&diagonal);
        let mut system = KktSystem::new(&problem, KktForm::Full, Deadline(None)).unwrap();
        let (point, mut step) = (Point::new(&problem), Point::new(&problem));
        let mut factored = system
            .factorize(&problem, &point, 0., 1., Shift::Small, Deadline(None))
            .unwrap();
        let mut r = Point::new(&problem);
        r.x.fill(1.);
        assert!(factored.solve(&problem, &r, SolveCheck::Checked, &mut step));
        for (x, d) in zip(&step.x, diagonal) {
            assert!((d * x - 1.).abs() < 1e-11, "{:?}", step.x);
        }
    }
}
