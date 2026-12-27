//! The scaled problem on which the iterations run.
//!
//! All inequalities take the one-sided form of the paper, `H x + s = h` with
//! `s ≥ 0`. The rows of `G` and the variables are numbered together: row `i < m`
//! is row `i` of `G`, and row `m + j` is variable `j`. Each finite limit `k` belongs
//! to a row and has a sign, `+1` for an upper limit and `-1` for a lower one, so
//! row `k` of `H` is that row times the sign.
//!
//! Ruiz equilibration (2001) scales the problem to `D P D · γ`, `E A D`, `F G D`
//! and `B D` for the variables' limits, with positive diagonal `D`, `E`, `F`, `B` and
//! a factor `γ` on the objective. Every row and column of
//!
//! ```text
//! P  Aᵀ Gᵀ I
//! A
//! G
//! I
//! ```
//!
//! then has a largest entry close to one.

use crate::problem::INFINITE;
use crate::{CscMatrix, Error, Problem};

/// One finite limit of a row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limit {
    pub row: usize,
    pub sign: f64,
}

/// A matrix in the layout of the solver, and where its values come from.
#[derive(Clone, Debug)]
struct Source {
    /// The caller's matrix. Its pattern must not change.
    original: CscMatrix,
    /// The position in `original` of each stored value.
    position: Vec<usize>,
}

impl Source {
    fn reload(&self, next: &CscMatrix, out: &mut CscMatrix) {
        for (v, &k) in out.values_mut().iter_mut().zip(&self.position) {
            *v = next.values()[k];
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
    pub c: Vec<f64>,
    pub at: CscMatrix,
    pub b: Vec<f64>,
    pub gt: CscMatrix,
    /// Row `m + j` is `variable_row[j] * x[j]`.
    pub variable_row: Vec<f64>,
    /// Finite limits by increasing row, the lower limit of a row first.
    pub limits: Vec<Limit>,
    /// The right-hand side of each limit, times its sign.
    pub h: Vec<f64>,
    /// `D`, `E`, `F` followed by `B`, and `γ`.
    pub x_scale: Vec<f64>,
    pub equality_scale: Vec<f64>,
    pub row_scale: Vec<f64>,
    pub cost_scale: f64,
    sources: [Source; 3],
    /// Largest absolute entry of each column and row during equilibration.
    norms: [Vec<f64>; 3],
}

impl ScaledProblem {
    pub fn new(problem: &Problem, iterations: usize, scale_cost: bool) -> Result<Self, Error> {
        problem.validate()?;
        let (n, p, m) = (problem.c.len(), problem.b.len(), problem.h_lower.len());
        let (hessian, p_position) = problem.p.upper_triangle();
        let (at, a_position) = problem.a.transpose();
        let (gt, g_position) = problem.g.transpose();
        let source = |original: &CscMatrix, position| Source {
            original: original.clone(),
            position,
        };
        let mut scaled = Self {
            n,
            p,
            m,
            hessian,
            c: vec![0.; n],
            at,
            b: vec![0.; p],
            gt,
            variable_row: vec![0.; n],
            limits: Vec::with_capacity(2 * (m + n)),
            h: Vec::with_capacity(2 * (m + n)),
            x_scale: vec![0.; n],
            equality_scale: vec![0.; p],
            row_scale: vec![0.; m + n],
            cost_scale: 1.,
            sources: [
                source(&problem.p, p_position),
                source(&problem.a, a_position),
                source(&problem.g, g_position),
            ],
            norms: [vec![0.; n], vec![0.; p], vec![0.; m + n]],
        };
        scaled.load(problem, iterations, scale_cost);
        Ok(scaled)
    }

    /// Takes new values for the same patterns, and scales them afresh.
    pub fn update(
        &mut self,
        problem: &Problem,
        iterations: usize,
        scale_cost: bool,
    ) -> Result<(), Error> {
        problem.validate()?;
        let next = [("P", &problem.p), ("A", &problem.a), ("G", &problem.g)];
        for (source, (name, matrix)) in self.sources.iter().zip(next) {
            if !source.original.same_pattern(matrix) {
                return Err(Error::Pattern(name));
            }
        }
        self.load(problem, iterations, scale_cost);
        Ok(())
    }

    fn load(&mut self, problem: &Problem, iterations: usize, scale_cost: bool) {
        self.sources[0].reload(&problem.p, &mut self.hessian);
        self.sources[1].reload(&problem.a, &mut self.at);
        self.sources[2].reload(&problem.g, &mut self.gt);
        self.c.copy_from_slice(&problem.c);
        self.equilibrate(iterations, scale_cost);

        for ((b, &value), &scale) in self.b.iter_mut().zip(&problem.b).zip(&self.equality_scale) {
            *b = value * scale;
        }
        self.limits.clear();
        self.h.clear();
        let lower = problem.h_lower.iter().chain(&problem.x_lower);
        let upper = problem.h_upper.iter().chain(&problem.x_upper);
        for (row, (&lower, &upper)) in lower.zip(upper).enumerate() {
            for (sign, value) in [(-1., lower), (1., upper)] {
                if value.abs() < INFINITE {
                    self.limits.push(Limit { row, sign });
                    self.h.push(sign * value * self.row_scale[row]);
                }
            }
        }
    }

    fn equilibrate(&mut self, iterations: usize, scale_cost: bool) {
        self.x_scale.fill(1.);
        self.equality_scale.fill(1.);
        self.row_scale.fill(1.);
        self.variable_row.fill(1.);
        self.cost_scale = 1.;
        for _ in 0..iterations {
            let [columns, equalities, rows] = &mut self.norms;
            columns.copy_from_slice(&self.variable_row);
            rows[self.m..].copy_from_slice(&self.variable_row);
            let raise = |norm: &mut f64, v: f64| *norm = norm.max(v.abs());
            for j in 0..self.n {
                for (i, v) in self.hessian.column(j) {
                    raise(&mut columns[i], v);
                    raise(&mut columns[j], v);
                }
            }
            for (matrix, norms) in [(&self.at, &mut *equalities), (&self.gt, &mut *rows)] {
                for (r, norm) in norms.iter_mut().take(matrix.ncols()).enumerate() {
                    *norm = 0.;
                    for (i, v) in matrix.column(r) {
                        raise(&mut columns[i], v);
                        raise(norm, v);
                    }
                }
            }
            // The norms become the factors of this pass.
            let mut change = 0f64;
            for norm in columns
                .iter_mut()
                .chain(equalities.iter_mut())
                .chain(rows.iter_mut())
            {
                *norm = 1. / limited(*norm).sqrt();
                change = change.max((1. - *norm).abs());
            }
            self.hessian.scale(columns, columns);
            self.at.scale(columns, equalities);
            self.gt.scale(columns, &rows[..self.m]);
            for (j, &d) in columns.iter().enumerate() {
                self.c[j] *= d;
                self.variable_row[j] *= d * rows[self.m + j];
                self.x_scale[j] *= d;
            }
            multiply(&mut self.equality_scale, equalities);
            multiply(&mut self.row_scale, rows);
            if scale_cost {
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
        let columns = &mut self.norms[0];
        columns.fill(0.);
        for j in 0..self.n {
            for (i, v) in self.hessian.column(j) {
                columns[i] = columns[i].max(v.abs());
                columns[j] = columns[j].max(v.abs());
            }
        }
        let filled = columns.iter().filter(|&&v| v > 0.).count();
        let mean = limited(columns.iter().sum::<f64>() / filled.max(1) as f64);
        let largest = self.c.iter().fold(mean, |max, v| max.max(v.abs()));
        let factor = 1. / limited(largest);
        self.hessian
            .values_mut()
            .iter_mut()
            .for_each(|v| *v *= factor);
        self.c.iter_mut().for_each(|v| *v *= factor);
        self.cost_scale *= factor;
    }

    /// `out = [G x; B D x]`, the value of every row.
    pub fn rows(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.);
        let (rows, variables) = out.split_at_mut(self.m);
        self.gt.add_transpose_mul(1., x, rows);
        for ((out, &scale), &x) in variables.iter_mut().zip(&self.variable_row).zip(x) {
            *out = scale * x;
        }
    }

    /// `rows = Σ sign · z` over the limits of each row, then `out += Hᵀ z`.
    pub fn add_limit_forces(&self, z: &[f64], rows: &mut [f64], out: &mut [f64]) {
        rows.fill(0.);
        for (limit, &z) in self.limits.iter().zip(z) {
            rows[limit.row] += limit.sign * z;
        }
        let (rows, variables) = rows.split_at(self.m);
        self.gt.add_mul(1., rows, out);
        for ((out, &scale), &force) in out.iter_mut().zip(&self.variable_row).zip(variables) {
            *out += scale * force;
        }
    }

    /// Largest entry of a dual residual in the caller's units.
    pub fn dual_norm(&self, r: &[f64]) -> f64 {
        largest(r.iter().zip(&self.x_scale).map(|(r, d)| r / d)) / self.cost_scale
    }

    /// Largest entry of an equality residual in the caller's units.
    pub fn equality_norm(&self, r: &[f64]) -> f64 {
        largest(r.iter().zip(&self.equality_scale).map(|(r, e)| r / e))
    }

    /// Largest value of a limit, slack or residual in the caller's units.
    pub fn limit_norm(&self, r: &[f64]) -> f64 {
        let scale = self.limits.iter().map(|limit| self.row_scale[limit.row]);
        largest(r.iter().zip(scale).map(|(r, f)| r / f))
    }
}

/// The largest absolute value. NaN if a value is NaN.
pub(crate) fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0., |max: f64, v| {
        if max.is_nan() || v.abs() <= max {
            max
        } else {
            v.abs()
        }
    })
}

/// Empty rows keep their scale, and very large entries are reduced in steps.
fn limited(norm: f64) -> f64 {
    if norm < 1e-4 { 1. } else { norm.min(1e4) }
}

fn multiply(values: &mut [f64], factors: &[f64]) {
    for (v, f) in values.iter_mut().zip(factors) {
        *v *= f;
    }
}
