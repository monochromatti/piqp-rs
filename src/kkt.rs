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
//! is symmetric and quasi-definite. [`KktForm`] says which of `Δy` and `ν` are also
//! eliminated before the factorization.

use crate::Error;
use crate::ldlt::Ldlt;
use crate::scaled::{ScaledProblem, largest};
use crate::sparse::CscMatrix;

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

/// The four blocks of an iterate, a residual or a step.
#[derive(Clone, Debug, Default)]
pub(crate) struct Point {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// One entry for each finite limit, as in `s`.
    pub z: Vec<f64>,
    pub s: Vec<f64>,
}

impl Point {
    pub fn new(problem: &ScaledProblem) -> Self {
        let limits = 2 * (problem.m + problem.n);
        let mut point = Self {
            x: vec![0.; problem.n],
            y: vec![0.; problem.p],
            z: Vec::with_capacity(limits),
            s: Vec::with_capacity(limits),
        };
        point.resize(problem);
        point
    }
    /// Follows a change in the number of finite limits.
    pub fn resize(&mut self, problem: &ScaledProblem) {
        self.z.resize(problem.limits.len(), 0.);
        self.s.resize(problem.limits.len(), 0.);
    }
}

/// Where the entries of a constraint matrix go in the factorized matrix.
#[derive(Clone, Debug)]
enum Coupling {
    /// One position for each entry, and one for each diagonal element.
    Rows {
        entries: Vec<usize>,
        diagonal: Vec<usize>,
    },
    /// One position for each product of two entries of the same row.
    Condensed { products: Vec<usize> },
}

/// A vector `(Δx, Δy, ν)` of the reduced system.
#[derive(Clone, Debug, Default)]
struct Reduced {
    x: Vec<f64>,
    y: Vec<f64>,
    force: Vec<f64>,
}

impl Reduced {
    fn new(problem: &ScaledProblem) -> Self {
        Self {
            x: vec![0.; problem.n],
            y: vec![0.; problem.p],
            force: vec![0.; problem.m],
        }
    }
    fn norm(&self) -> f64 {
        largest(
            [&self.x, &self.y, &self.force]
                .into_iter()
                .flatten()
                .copied(),
        )
    }
    fn blocks_with<'a>(&'a mut self, other: &'a Self) -> [(&'a mut Vec<f64>, &'a Vec<f64>); 3] {
        [
            (&mut self.x, &other.x),
            (&mut self.y, &other.y),
            (&mut self.force, &other.force),
        ]
    }
    fn add(&mut self, other: &Self) {
        for (a, b) in self.blocks_with(other) {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        }
    }
    fn copy_from(&mut self, other: &Self) {
        for (a, b) in self.blocks_with(other) {
            a.copy_from_slice(b);
        }
    }
}

pub(crate) struct KktSystem {
    factors: Ldlt,
    hessian: Vec<usize>,
    /// Diagonal of the block in `x`.
    diagonal: Vec<usize>,
    equalities: Coupling,
    inequalities: Coupling,

    delta: f64,
    /// `ρ + β² d` for each variable.
    curvature: Vec<f64>,
    /// `1/d` for each row of `G`, or infinity for a row without limits.
    compliance: Vec<f64>,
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

    unknowns: Vec<f64>,
    rhs: Reduced,
    solution: Reduced,
    correction: Reduced,
    error: Reduced,
}

impl KktSystem {
    pub fn new(problem: &ScaledProblem, form: KktForm) -> Result<Self, Error> {
        let (n, p, m) = (problem.n, problem.p, problem.m);
        let condense_y = matches!(form, KktForm::CondenseEqualities | KktForm::CondenseAll);
        let condense_z = matches!(form, KktForm::CondenseInequalities | KktForm::CondenseAll);

        // Every term of the matrix, as a place in its upper triangle.
        let mut places: Vec<(usize, usize)> = Vec::new();
        for j in 0..n {
            places.extend(problem.hessian.column(j).map(|(i, _)| (i, j)));
        }
        places.extend((0..n).map(|j| (j, j)));
        let mut size = n;
        for (rows, condense) in [(&problem.at, condense_y), (&problem.gt, condense_z)] {
            for r in 0..rows.ncols() {
                let entries = rows.column(r).map(|(j, _)| j);
                if condense {
                    for j in entries.clone() {
                        places.extend(rows.column(r).map(|(i, _)| (i, j)).take_while(|c| c.0 <= j));
                    }
                } else {
                    places.extend(entries.map(|j| (j, size + r)));
                }
            }
            if !condense {
                places.extend((size..size + rows.ncols()).map(|k| (k, k)));
                size += rows.ncols();
            }
        }
        let (pattern, position) = pattern(size, &places)?;
        let factors = Ldlt::new(&pattern)?;
        let mut position = position.into_iter();
        let mut take = |count: usize| -> Vec<usize> { position.by_ref().take(count).collect() };

        let hessian = take(problem.hessian.nnz());
        let diagonal = take(n);
        let mut coupling = |rows: &CscMatrix, condense: bool| {
            if condense {
                let lengths = rows.col_ptr().windows(2).map(|w| w[1] - w[0]);
                Coupling::Condensed {
                    products: take(lengths.map(|r| r * (r + 1) / 2).sum()),
                }
            } else {
                Coupling::Rows {
                    entries: take(rows.nnz()),
                    diagonal: take(rows.ncols()),
                }
            }
        };
        let equalities = coupling(&problem.at, condense_y);
        let inequalities = coupling(&problem.gt, condense_z);
        let limits = 2 * (m + n);
        Ok(Self {
            factors,
            hessian,
            diagonal,
            equalities,
            inequalities,
            delta: 0.,
            curvature: vec![0.; n],
            compliance: vec![0.; m],
            shift: 0.,
            limit_weight: Vec::with_capacity(limits),
            row_weight: vec![0.; m + n],
            row_load: vec![0.; m + n],
            s: Vec::with_capacity(limits),
            z: Vec::with_capacity(limits),
            unknowns: vec![0.; n + p + m],
            rhs: Reduced::new(problem),
            solution: Reduced::new(problem),
            correction: Reduced::new(problem),
            error: Reduced::new(problem),
        })
    }

    /// Factorizes the matrix at `(s, z)`. With `shifted`, a small multiple of the
    /// identity makes the pivots safer, and `solve` refines its solutions.
    /// Returns false if a pivot vanishes.
    pub fn factorize(
        &mut self,
        problem: &ScaledProblem,
        rho: f64,
        delta: f64,
        s: &[f64],
        z: &[f64],
        shifted: bool,
    ) -> bool {
        self.delta = delta;
        self.s.clear();
        self.s.extend_from_slice(s);
        self.z.clear();
        self.z.extend_from_slice(z);
        self.limit_weight.clear();
        self.row_weight.fill(0.);
        for ((limit, s), z) in problem.limits.iter().zip(s).zip(z) {
            let w = 1. / (s / z + delta);
            self.limit_weight.push(w);
            self.row_weight[limit.row] += w;
        }
        let (rows, variables) = self.row_weight.split_at(problem.m);
        for ((v, d), scale) in self
            .curvature
            .iter_mut()
            .zip(variables)
            .zip(&problem.variable_row)
        {
            *v = rho + scale * scale * d;
        }
        for (v, d) in self.compliance.iter_mut().zip(rows) {
            *v = 1. / d;
        }
        self.shift = if shifted { 1e-8 } else { 0. };

        let k = self.factors.values_mut();
        k.fill(0.);
        for (&at, v) in self.hessian.iter().zip(problem.hessian.values()) {
            k[at] += v;
        }
        for (&at, v) in self.diagonal.iter().zip(&self.curvature) {
            k[at] += v + self.shift;
        }
        let equality = |_| delta + self.shift;
        add_coupling(k, &self.equalities, &problem.at, equality);
        let row = |r: usize| self.compliance[r] + self.shift;
        add_coupling(k, &self.inequalities, &problem.gt, row);
        self.factors.factorize().is_ok()
    }

    /// Solves for the step. Returns false if it is not finite.
    pub fn solve(&mut self, problem: &ScaledProblem, r: &Point, step: &mut Point) -> bool {
        let m = problem.m;
        self.row_load.fill(0.);
        for (k, limit) in problem.limits.iter().enumerate() {
            let q = r.z[k] - r.s[k] / self.z[k];
            step.z[k] = q;
            self.row_load[limit.row] += limit.sign * self.limit_weight[k] * q;
        }
        self.rhs.y.copy_from_slice(&r.y);
        for j in 0..problem.n {
            self.rhs.x[j] = r.x[j] + problem.variable_row[j] * self.row_load[m + j];
        }
        for i in 0..m {
            let d = self.row_weight[i];
            self.rhs.force[i] = if d > 0. { self.row_load[i] / d } else { 0. };
        }

        if !self.solve_reduced(problem) {
            return false;
        }
        step.x.copy_from_slice(&self.solution.x);
        step.y.copy_from_slice(&self.solution.y);

        // Divide the force of each row among its limits. For two limits, using the
        // force avoids subtracting nearly equal numbers.
        let mut k = 0;
        for limits in problem.limits.chunk_by(|a, b| a.row == b.row) {
            let row = limits[0].row;
            let w = &self.limit_weight[k..k + limits.len()];
            let q = &mut step.z[k..k + limits.len()];
            if row >= m {
                let j = row - m;
                let value = problem.variable_row[j] * step.x[j];
                for ((q, w), limit) in q.iter_mut().zip(w).zip(limits) {
                    *q = w * (limit.sign * value - *q);
                }
            } else {
                let force = self.solution.force[row];
                match q {
                    [q] => *q = limits[0].sign * force,
                    [a, b] => {
                        let d = w[0] + w[1];
                        let shared = w[0] * w[1] * (*a + *b);
                        *a = (w[0] * limits[0].sign * force - shared) / d;
                        *b = (w[1] * limits[1].sign * force - shared) / d;
                    }
                    _ => unreachable!("a row has a lower and an upper limit"),
                }
            }
            k += limits.len();
        }
        for (k, ds) in step.s.iter_mut().enumerate() {
            *ds = (r.s[k] - self.s[k] * step.z[k]) / self.z[k];
        }
        // A sum is finite only if all its terms are.
        let blocks = [&step.x, &step.y, &step.z, &step.s];
        blocks.into_iter().flatten().sum::<f64>().is_finite()
    }

    /// Solves the reduced system for `rhs`. Iterative refinement repeats the
    /// solve for the remaining error while that error falls quickly.
    fn solve_reduced(&mut self, problem: &ScaledProblem) -> bool {
        self.error.copy_from(&self.rhs);
        self.apply_inverse(problem);
        std::mem::swap(&mut self.solution, &mut self.correction);
        let accurate = if self.shift == 0. { 1e-8 } else { 1e-12 };
        let target = accurate * (1. + self.rhs.norm());
        self.compute_error(problem);
        let mut error = self.error.norm();
        for _ in 0..10 {
            if error <= target || !error.is_finite() {
                break;
            }
            self.apply_inverse(problem);
            self.correction.add(&self.solution);
            std::mem::swap(&mut self.solution, &mut self.correction);
            self.compute_error(problem);
            let previous = std::mem::replace(&mut error, self.error.norm());
            if error > previous || error.is_nan() {
                // `correction` holds the previous solution.
                std::mem::swap(&mut self.solution, &mut self.correction);
                error = previous;
                break;
            }
            if 5. * error > previous {
                break;
            }
        }
        error.is_finite() && (error <= target || self.shift > 0.)
    }

    /// `correction = K⁻¹ error` for the factorized matrix `K`. Changes `error`.
    fn apply_inverse(&mut self, problem: &ScaledProblem) {
        let (n, p) = (problem.n, problem.p);
        let equality = 1. / (self.delta + self.shift);
        let (error, out) = (&mut self.error, &mut self.correction);
        let u = &mut self.unknowns;
        let mut size = n;
        // Eliminated multipliers move their right-hand side into that of `x`.
        if let Coupling::Condensed { .. } = self.equalities {
            problem.at.add_mul(equality, &error.y, &mut error.x);
        } else {
            u[size..size + p].copy_from_slice(&error.y);
            size += p;
        }
        if let Coupling::Condensed { .. } = self.inequalities {
            for ((v, e), c) in out.force.iter_mut().zip(&error.force).zip(&self.compliance) {
                *v = e / (c + self.shift);
            }
            problem.gt.add_mul(1., &out.force, &mut error.x);
        } else {
            u[size..size + problem.m].copy_from_slice(&error.force);
            size += problem.m;
        }
        u[..n].copy_from_slice(&error.x);
        self.factors.solve(&mut u[..size]);

        out.x.copy_from_slice(&u[..n]);
        let mut at = n;
        if let Coupling::Condensed { .. } = self.equalities {
            out.y.fill(0.);
            problem.at.add_transpose_mul(1., &out.x, &mut out.y);
            for (y, e) in out.y.iter_mut().zip(&error.y) {
                *y = (*y - e) * equality;
            }
        } else {
            out.y.copy_from_slice(&u[at..at + p]);
            at += p;
        }
        if let Coupling::Condensed { .. } = self.inequalities {
            out.force.fill(0.);
            problem.gt.add_transpose_mul(1., &out.x, &mut out.force);
            for ((v, e), c) in out.force.iter_mut().zip(&error.force).zip(&self.compliance) {
                *v = (*v - e) / (c + self.shift);
            }
        } else {
            out.force.copy_from_slice(&u[at..at + problem.m]);
        }
    }

    /// `error = rhs - K solution` for the matrix `K` without the shift.
    fn compute_error(&mut self, problem: &ScaledProblem) {
        let (error, v) = (&mut self.error, &self.solution);
        error.x.copy_from_slice(&self.rhs.x);
        problem.hessian.add_symmetric_mul(-1., &v.x, &mut error.x);
        for ((e, d), x) in error.x.iter_mut().zip(&self.curvature).zip(&v.x) {
            *e -= d * x;
        }
        problem.at.add_mul(-1., &v.y, &mut error.x);
        problem.gt.add_mul(-1., &v.force, &mut error.x);
        for ((e, r), y) in error.y.iter_mut().zip(&self.rhs.y).zip(&v.y) {
            *e = r + self.delta * y;
        }
        problem.at.add_transpose_mul(-1., &v.x, &mut error.y);
        error.force.fill(0.);
        problem.gt.add_transpose_mul(-1., &v.x, &mut error.force);
        for (i, e) in error.force.iter_mut().enumerate() {
            // A row without limits has no force.
            *e = if self.compliance[i].is_finite() {
                *e + self.rhs.force[i] + self.compliance[i] * v.force[i]
            } else {
                0.
            };
        }
    }
}

/// Adds the rows of `A` or `G`, whose multipliers have the diagonal
/// `-compliance`. A row of infinite compliance carries no force and is left out.
fn add_coupling(
    k: &mut [f64],
    coupling: &Coupling,
    rows: &CscMatrix,
    compliance: impl Fn(usize) -> f64,
) {
    match coupling {
        Coupling::Rows { entries, diagonal } => {
            for (r, &at) in diagonal.iter().enumerate() {
                let c = compliance(r);
                let active = c.is_finite();
                k[at] = if active { -c } else { -1. };
                let range = rows.col_ptr()[r]..rows.col_ptr()[r + 1];
                for (&at, v) in entries[range.clone()].iter().zip(&rows.values()[range]) {
                    k[at] = if active { *v } else { 0. };
                }
            }
        }
        Coupling::Condensed { products } => {
            let mut products = products.iter();
            for r in 0..rows.ncols() {
                let weight = 1. / compliance(r);
                let values = &rows.values()[rows.col_ptr()[r]..rows.col_ptr()[r + 1]];
                for (last, vj) in values.iter().enumerate() {
                    for (vi, &at) in values[..=last].iter().zip(products.by_ref()) {
                        k[at] += weight * vi * vj;
                    }
                }
            }
        }
    }
}

/// The matrix with the given `(row, column)` places, and the position of each
/// place among its entries.
fn pattern(size: usize, places: &[(usize, usize)]) -> Result<(CscMatrix, Vec<usize>), Error> {
    let mut order: Vec<usize> = (0..places.len()).collect();
    order.sort_unstable_by_key(|&k| (places[k].1, places[k].0));
    let mut position = vec![0; places.len()];
    let (mut col_ptr, mut row_idx) = (vec![0; size + 1], Vec::new());
    let mut last = None;
    for k in order {
        if last != Some(places[k]) {
            last = Some(places[k]);
            row_idx.push(places[k].0);
            col_ptr[places[k].1 + 1] += 1;
        }
        position[k] = row_idx.len() - 1;
    }
    for j in 0..size {
        col_ptr[j + 1] += col_ptr[j];
    }
    let values = vec![0.; row_idx.len()];
    Ok((
        CscMatrix::new(size, size, col_ptr, row_idx, values)?,
        position,
    ))
}
