//! The scaled problem on which the iterations run.
//!
//! All inequalities take the one-sided form of the paper, `H x + s = h` with
//! `s ≥ 0`. The rows of `G` and the variables are numbered together: row `i < m`
//! is row `i` of `G`, and row `m + j` is variable `j`. Each finite limit `k` belongs
//! to a row and has a sign, `+1` for an upper limit and `-1` for a lower one, so
//! row `k` of `H` is that row times the sign.
//!
//! Ruiz equilibration (2001) scales the problem to `D P D · γ`, `E A D` and
//! `F [G; I] D`, with positive diagonal `D`, `E` and `F` and a factor `γ` on the
//! objective. Every row and column of
//!
//! ```text
//! P  Aᵀ Gᵀ I
//! A
//! G
//! I
//! ```
//!
//! then has a largest entry close to one. Only this module knows the factors:
//! norms, objectives and [`Solution`]s are in the units of the caller.

mod optimality;

use crate::problem::INFINITE;
use crate::sparse::{dot, largest};
use crate::{CscMatrix, Error, Problem, Settings, Solution};
pub(crate) use optimality::{Quality, Violation};
use std::iter::zip;

/// One finite limit of a row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limit {
    pub row: usize,
    pub sign: f64,
}

/// An iterate, a residual or a step.
#[derive(Clone, Debug)]
pub(crate) struct Point {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// One entry for each finite limit, as in `s`.
    pub z: Vec<f64>,
    pub s: Vec<f64>,
}

impl Point {
    pub fn new(problem: &ScaledProblem) -> Self {
        let limits = 2 * problem.f.len();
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

    /// The mean product `μ = sᵀ z / m`, which is zero without limits.
    pub fn mean_product(&self) -> f64 {
        dot(&self.s, &self.z) / self.s.len().max(1) as f64
    }

    /// Becomes `a - b`, except for the slacks.
    pub fn set_difference(&mut self, a: &Self, b: &Self) {
        let blocks = [
            (&mut self.x, &a.x, &b.x),
            (&mut self.y, &a.y, &b.y),
            (&mut self.z, &a.z, &b.z),
        ];
        for (out, a, b) in blocks {
            for (out, (a, b)) in zip(out, zip(a, b)) {
                *out = a - b;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ScaledProblem {
    /// Variables, equalities and rows of `G`.
    pub n: usize,
    pub p: usize,
    pub m: usize,
    /// The upper triangle of `P`.
    pub hessian: CscMatrix,
    /// `Aᵀ` and `[Gᵀ I]`, whose columns are the rows of the constraints.
    pub at: CscMatrix,
    pub gt: CscMatrix,
    pub c: Vec<f64>,
    pub b: Vec<f64>,
    /// The right-hand side of each limit, times its sign.
    pub h: Vec<f64>,
    /// Finite limits by increasing row, the lower limit of a row first.
    pub limits: Vec<Limit>,

    d: Vec<f64>,
    e: Vec<f64>,
    f: Vec<f64>,
    gamma: f64,
    /// `P`, `A` and `G` of the first problem, whose patterns must not change.
    original: [CscMatrix; 3],
    /// The position in `at` and `gt` of each entry of `A` and `G`.
    position: [Vec<usize>; 2],
    /// Factors of one pass of equilibration, for `d`, `e` and `f`.
    factors: [Vec<f64>; 3],
}

impl ScaledProblem {
    pub fn new(problem: &Problem, settings: &Settings) -> Result<Self, Error> {
        problem.validate()?;
        let (n, p, m) = (problem.c.len(), problem.b.len(), problem.h_lower.len());
        let upper = upper_triangle(&problem.p).map(|(i, j, _)| (i, j));
        let (hessian, _) = CscMatrix::from_places(n, n, upper.collect());
        let rows = problem.a.entries().map(|(i, j, _)| (j, i));
        let (at, a_position) = CscMatrix::from_places(n, p, rows.collect());
        let rows = problem.g.entries().map(|(i, j, _)| (j, i));
        let rows = rows.chain((0..n).map(|j| (j, m + j)));
        let (gt, g_position) = CscMatrix::from_places(n, m + n, rows.collect());
        let mut scaled = Self {
            n,
            p,
            m,
            hessian,
            at,
            gt,
            c: vec![0.; n],
            b: vec![0.; p],
            h: Vec::with_capacity(2 * (m + n)),
            limits: Vec::with_capacity(2 * (m + n)),
            d: vec![0.; n],
            e: vec![0.; p],
            f: vec![0.; m + n],
            gamma: 1.,
            original: [&problem.p, &problem.a, &problem.g].map(CscMatrix::clone),
            position: [a_position, g_position],
            factors: [vec![0.; n], vec![0.; p], vec![0.; m + n]],
        };
        scaled.set_values(problem, settings);
        Ok(scaled)
    }

    /// Takes new values for the same patterns, and scales them afresh.
    pub fn update(&mut self, problem: &Problem, settings: &Settings) -> Result<(), Error> {
        problem.validate()?;
        let next = [("P", &problem.p), ("A", &problem.a), ("G", &problem.g)];
        for (original, (name, matrix)) in zip(&self.original, next) {
            if !original.same_pattern(matrix) {
                return Err(Error::Pattern(name));
            }
        }
        self.set_values(problem, settings);
        Ok(())
    }

    fn set_values(&mut self, problem: &Problem, settings: &Settings) {
        for (v, (_, _, next)) in zip(self.hessian.values_mut(), upper_triangle(&problem.p)) {
            *v = next;
        }
        self.gt.values_mut().fill(1.);
        let constraints = [(&mut self.at, &problem.a), (&mut self.gt, &problem.g)];
        for ((rows, next), position) in zip(constraints, &self.position) {
            for (&k, &v) in zip(position, next.values()) {
                rows.values_mut()[k] = v;
            }
        }
        self.c.copy_from_slice(&problem.c);
        self.equilibrate(settings);

        self.b.copy_from_slice(&problem.b);
        multiply(&mut self.b, &self.e);
        self.limits.clear();
        self.h.clear();
        let lower = problem.h_lower.iter().chain(&problem.x_lower);
        let upper = problem.h_upper.iter().chain(&problem.x_upper);
        for (row, (&lower, &upper)) in zip(lower, upper).enumerate() {
            for (sign, value) in [(-1., lower), (1., upper)] {
                if value.abs() < INFINITE {
                    self.limits.push(Limit { row, sign });
                    self.h.push(sign * value * self.f[row]);
                }
            }
        }
    }

    fn equilibrate(&mut self, settings: &Settings) {
        for factors in [&mut self.d, &mut self.e, &mut self.f] {
            factors.fill(1.);
        }
        self.gamma = 1.;
        for _ in 0..settings.scaling_iter {
            // The largest entries of the columns and rows become the factors.
            let [d, e, f] = &mut self.factors;
            set_column_norms(&self.hessian, d);
            for (rows, norms) in [(&self.at, &mut *e), (&self.gt, &mut *f)] {
                norms.fill(0.);
                rows.entries().for_each(|(j, i, v)| {
                    d[j] = d[j].max(v.abs());
                    norms[i] = norms[i].max(v.abs());
                });
            }
            let mut change = 0f64;
            for factor in [&mut *d, &mut *e, &mut *f].into_iter().flatten() {
                *factor = 1. / limited(*factor).sqrt();
                change = change.max((1. - *factor).abs());
            }
            self.hessian.scale(d, d);
            self.at.scale(d, e);
            self.gt.scale(d, f);
            multiply(&mut self.c, d);
            multiply(&mut self.d, d);
            multiply(&mut self.e, e);
            multiply(&mut self.f, f);
            if settings.scale_cost {
                self.scale_cost();
            }
            if change < 1e-3 {
                break;
            }
        }
    }

    /// Scales the objective by the mean size of the columns of `P` that are not
    /// empty, or by the largest cost coefficient if that is greater.
    fn scale_cost(&mut self) {
        let columns = &mut self.factors[0];
        set_column_norms(&self.hessian, columns);
        let filled = columns.iter().filter(|&&v| v > 0.).count();
        let mean = limited(columns.iter().sum::<f64>() / filled.max(1) as f64);
        let largest = mean.max(largest(self.c.iter().copied()));
        let factor = 1. / limited(largest);
        for v in self.hessian.values_mut().iter_mut().chain(&mut self.c) {
            *v *= factor;
        }
        self.gamma *= factor;
    }

    /// The entry of each row that limits a variable.
    pub fn beta(&self) -> &[f64] {
        &self.gt.values()[self.gt.nnz() - self.n..]
    }

    /// `H x`, one value for each limit.
    pub fn limit_values(&self, x: &[f64]) -> impl Iterator<Item = f64> {
        let (mut last, mut value) = (usize::MAX, 0.);
        self.limits.iter().map(move |&Limit { row, sign }| {
            if row != last {
                value = self.gt.column(row).map(|(j, v)| v * x[j]).sum();
                last = row;
            }
            sign * value
        })
    }

    /// `out += Hᵀ z`.
    pub fn add_limit_forces(&self, z: &[f64], out: &mut [f64]) {
        let mut z = z.iter();
        for limits in self.limits.chunk_by(|a, b| a.row == b.row) {
            let force: f64 = zip(limits, &mut z).map(|(limit, z)| limit.sign * z).sum();
            for (j, v) in self.gt.column(limits[0].row) {
                out[j] += v * force;
            }
        }
    }

    /// Largest entry of the variables `D x`.
    pub fn x_norm(&self, x: &[f64]) -> f64 {
        largest(zip(x, &self.d).map(|(x, d)| x * d))
    }

    /// Largest entry of the multipliers `E y / γ` and `F z / γ`.
    pub fn multiplier_norm(&self, y: &[f64], z: &[f64]) -> f64 {
        let y = zip(y, &self.e).map(|(y, e)| y * e);
        let z = zip(z, &self.limits).map(|(z, limit)| z * self.f[limit.row]);
        largest(y.chain(z)) / self.gamma
    }

    /// Largest entry of the gradient `D⁻¹ r / γ`.
    pub fn dual_norm(&self, r: &[f64]) -> f64 {
        largest(zip(r, &self.d).map(|(r, d)| r / d)) / self.gamma
    }

    /// Largest entry of the constraint values `E⁻¹ y` and `F⁻¹ z`.
    pub fn primal_norm(&self, y: &[f64], z: &[f64]) -> f64 {
        let y = zip(y, &self.e).map(|(y, e)| y / e);
        let z = zip(z, &self.limits).map(|(z, limit)| z / self.f[limit.row]);
        largest(y.chain(z))
    }

    /// Reads a guess, except for the slacks. Negative multipliers of limits count as
    /// zero.
    pub fn load(&self, guess: &Solution, out: &mut Point) {
        self.load_x(&guess.x, out);
        for (out, (y, e)) in zip(&mut out.y, zip(&guess.y, &self.e)) {
            *out = y * self.gamma / e;
        }
        let z = [
            &guess.z_lower,
            &guess.z_upper,
            &guess.x_lower_z,
            &guess.x_upper_z,
        ];
        for (out, limit) in zip(&mut out.z, &self.limits) {
            let (block, i) = self.place(limit);
            *out = z[block][i].max(0.) * self.gamma / self.f[limit.row];
        }
    }

    /// Reads the variables of a guess.
    pub fn load_x(&self, x: &[f64], out: &mut Point) {
        for (out, (x, d)) in zip(&mut out.x, zip(x, &self.d)) {
            *out = x / d;
        }
    }

    /// Writes a point as a solution.
    pub fn store(&self, point: &Point, out: &mut Solution) {
        for (out, (x, d)) in zip(&mut out.x, zip(&point.x, &self.d)) {
            *out = x * d;
        }
        for (out, (y, e)) in zip(&mut out.y, zip(&point.y, &self.e)) {
            *out = y * e / self.gamma;
        }
        let mut z = [
            &mut out.z_lower,
            &mut out.z_upper,
            &mut out.x_lower_z,
            &mut out.x_upper_z,
        ];
        z.iter_mut().for_each(|z| z.fill(0.));
        for (value, limit) in zip(&point.z, &self.limits) {
            let (block, i) = self.place(limit);
            z[block][i] = value * self.f[limit.row] / self.gamma;
        }
    }

    /// Which of `[z_lower, z_upper, x_lower_z, x_upper_z]` holds the multiplier of a
    /// limit, and where.
    fn place(&self, limit: &Limit) -> (usize, usize) {
        let upper = usize::from(limit.sign > 0.);
        match limit.row.checked_sub(self.m) {
            None => (upper, limit.row),
            Some(j) => (2 + upper, j),
        }
    }
}

fn upper_triangle(matrix: &CscMatrix) -> impl Iterator<Item = (usize, usize, f64)> {
    matrix.entries().filter(|(i, j, _)| i <= j)
}

/// Largest entry of each column of the symmetric matrix with this upper triangle.
fn set_column_norms(upper: &CscMatrix, norms: &mut [f64]) {
    norms.fill(0.);
    upper.entries().for_each(|(i, j, v)| {
        norms[i] = norms[i].max(v.abs());
        norms[j] = norms[j].max(v.abs());
    });
}

/// Empty rows keep their scale, and very large entries are reduced in steps.
fn limited(norm: f64) -> f64 {
    if norm < 1e-4 { 1. } else { norm.min(1e4) }
}

fn multiply(values: &mut [f64], factors: &[f64]) {
    for (v, factor) in zip(values, factors) {
        *v *= factor;
    }
}
