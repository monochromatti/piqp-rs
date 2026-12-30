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
mod stationarity;
use stationarity::Roundoff;
pub(crate) use stationarity::Stationarity;

use crate::problem::INFINITE;
use crate::settings::ValidatedSettings;
use crate::sparse::UpperTriangular;
use crate::vector::{dot, larger, largest, largest_product, multiply, subtract};
use crate::{CscMatrix, Error, Problem, Solution};
pub(crate) use optimality::{Quality, Violation};
use std::iter::zip;

/// Whether a finite limit is a lower (`-1`) or upper (`+1`) bound.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Sign(f32);

impl Sign {
    const LOWER: Self = Self(-1.);
    const UPPER: Self = Self(1.);
}

/// Which kind of constraint a [`Limit`] belongs to.
#[derive(Clone, Copy)]
pub(crate) enum LimitTarget {
    Inequality(usize),
    Variable(usize),
}

/// One finite limit of a row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Limit {
    // Every step reads all limits several times, so they are small.
    row: u32,
    sign: Sign,
}

impl Limit {
    pub fn row(&self) -> usize {
        self.row as usize
    }
    pub fn sign(&self) -> f64 {
        f64::from(self.sign.0)
    }
    pub fn is_upper(&self) -> bool {
        self.sign.0 > 0.
    }
    pub fn target(&self, m: usize) -> LimitTarget {
        match self.row().checked_sub(m) {
            None => LimitTarget::Inequality(self.row()),
            Some(j) => LimitTarget::Variable(j),
        }
    }
}

/// Variables and multipliers `(x, y, z)`, paired with slacks `s` when `S = Vec<f64>`
/// or slackless (`S = ()`) for a proximal center or residual.
#[derive(Clone, Debug)]
pub(crate) struct Point<S = Vec<f64>> {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// One entry for each finite limit.
    pub z: Vec<f64>,
    pub s: S,
}

impl Point<()> {
    pub fn without_slacks(problem: &ScaledProblem) -> Self {
        let mut point = Self {
            x: vec![0.; problem.n],
            y: vec![0.; problem.p],
            z: Vec::with_capacity(2 * problem.f.len()),
            s: (),
        };
        point.resize(problem);
        point
    }
    pub fn resize(&mut self, problem: &ScaledProblem) {
        self.z.resize(problem.limits.len(), 0.);
    }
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
    pub fn resize(&mut self, problem: &ScaledProblem) {
        self.z.resize(problem.limits.len(), 0.);
        self.s.resize(problem.limits.len(), 0.);
    }
    /// The mean product `μ = sᵀ z / m`, which is zero without limits.
    pub fn mean_product(&self) -> f64 {
        dot(&self.s, &self.z) / self.s.len().max(1) as f64
    }
}

impl<S> Point<S> {
    /// Becomes `a - b`, except for the slacks.
    pub fn set_difference<A, B>(&mut self, a: &Point<A>, b: &Point<B>) {
        subtract(&mut self.x, &a.x, &b.x);
        subtract(&mut self.y, &a.y, &b.y);
        subtract(&mut self.z, &a.z, &b.z);
    }
}

/// Scratch buffers with one entry for each row of `G` and each variable.
pub(crate) struct RowBuffers {
    pub net: Vec<f64>,
    pub values: Vec<f64>,
}

/// What changed in the scaled data that the KKT system caches.
#[must_use]
pub(crate) enum ProblemChange {
    VectorsOnly,
    LimitLayout,
    Matrices,
}

#[derive(Clone, Debug)]
pub(crate) struct ScaledProblem {
    /// Variables, equalities and rows of `G`.
    pub n: usize,
    pub p: usize,
    pub m: usize,
    /// The upper triangle of `P`.
    pub hessian: UpperTriangular,
    /// `Aᵀ` and `Gᵀ`, whose columns are the rows of the constraints.
    pub at: CscMatrix,
    pub gt: CscMatrix,
    /// The only entry of each row that limits a variable.
    pub beta: Vec<f64>,
    pub c: Vec<f64>,
    pub b: Vec<f64>,
    /// The right-hand side of each limit, times its sign.
    pub h: Vec<f64>,
    /// Finite limits by increasing row, the lower limit of a row first.
    pub limits: Vec<Limit>,
    /// How many leading entries of `limits` belong to rows of `G` (`row < m`).
    pub inequality_limits: usize,

    d: Vec<f64>,
    e: Vec<f64>,
    f: Vec<f64>,
    gamma: f64,
    /// `D⁻¹` and `E⁻¹`, and the entries of `F` and `F⁻¹` for each limit.
    d_inverse: Vec<f64>,
    e_inverse: Vec<f64>,
    limit_f: Vec<f64>,
    limit_f_inverse: Vec<f64>,
    /// The largest entries of `c`, `b` and `h`, in the units of the caller.
    size_c: f64,
    size_bh: f64,
    /// `P`, `A` and `G` as the caller stated them. Their patterns must not change.
    original: [CscMatrix; 3],
    original_c: Vec<f64>,
    roundoff: Roundoff,
    /// The passes of equilibration that led to the present factors, if these depend
    /// on the matrices alone.
    equilibrated: Option<usize>,
    /// The position in `at` and `gt` of each entry of `A` and `G`.
    position: [Vec<usize>; 2],
    /// Largest entries of the columns and rows, for `d`, `e` and `f`.
    norms: [Vec<f64>; 3],
}

impl ScaledProblem {
    pub fn new(problem: &Problem, settings: &ValidatedSettings) -> Result<Self, Error> {
        problem.validate()?;
        let (n, p, m) = (problem.c.len(), problem.b.len(), problem.h_lower.len());
        if u32::try_from(m + n).is_err() {
            let message = "the problem has more than 2³² rows and variables";
            return Err(Error::Factorization(message.into()));
        }
        let (at, a_position) = problem.a.transposed_pattern();
        let (gt, g_position) = problem.g.transposed_pattern();
        let limits = || Vec::with_capacity(2 * (m + n));
        let mut scaled = Self {
            n,
            p,
            m,
            hessian: problem.p.upper_triangle(),
            at,
            gt,
            beta: vec![0.; n],
            c: vec![0.; n],
            b: vec![0.; p],
            h: limits(),
            limits: Vec::with_capacity(2 * (m + n)),
            inequality_limits: 0,
            d: vec![0.; n],
            e: vec![0.; p],
            f: vec![0.; m + n],
            gamma: 1.,
            d_inverse: vec![0.; n],
            e_inverse: vec![0.; p],
            limit_f: limits(),
            limit_f_inverse: limits(),
            size_c: 0.,
            size_bh: 0.,
            original: [&problem.p, &problem.a, &problem.g].map(CscMatrix::clone),
            original_c: problem.c.clone(),
            roundoff: Roundoff::default(),
            equilibrated: None,
            position: [a_position, g_position],
            norms: [vec![0.; n], vec![0.; p], vec![0.; m + n]],
        };
        scaled.set_matrices(settings, &problem.c);
        scaled.set_vectors(problem);
        Ok(scaled)
    }

    /// Applies new data with the original sparsity patterns.
    pub fn update(
        &mut self,
        problem: &Problem,
        settings: &ValidatedSettings,
    ) -> Result<ProblemChange, Error> {
        problem.validate()?;
        let next = [("P", &problem.p), ("A", &problem.a), ("G", &problem.g)];
        for (original, (name, matrix)) in zip(&self.original, next) {
            if !original.same_pattern(matrix) {
                return Err(Error::Pattern(name));
            }
        }
        let same = zip(&self.original, next).all(|(old, (_, new))| old.values() == new.values());
        let reuse =
            same && self.equilibrated == Some(settings.scaling_iter) && !settings.scale_cost;
        if !reuse {
            for (original, (_, matrix)) in zip(&mut self.original, next) {
                original.values_mut().copy_from_slice(matrix.values());
            }
            self.set_matrices(settings, &problem.c);
        }
        let same_limits = self.set_vectors(problem);
        Ok(if !reuse {
            ProblemChange::Matrices
        } else if !same_limits {
            ProblemChange::LimitLayout
        } else {
            ProblemChange::VectorsOnly
        })
    }

    /// Scales the original matrices.
    fn set_matrices(&mut self, settings: &ValidatedSettings, c: &[f64]) {
        let [p, a, g] = &self.original;
        let upper = p.entries().filter(|(i, j, _)| i <= j);
        for (v, (_, _, next)) in zip(self.hessian.values_mut(), upper) {
            *v = next;
        }
        for ((rows, next), position) in zip([(&mut self.at, a), (&mut self.gt, g)], &self.position)
        {
            for (&k, &v) in zip(position, next.values()) {
                rows.values_mut()[k] = v;
            }
        }
        let [sums, _, counts] = &mut self.norms;
        self.roundoff = Roundoff::new(&self.original, sums, counts);
        self.equilibrate(settings, c);
        self.equilibrated = (!settings.scale_cost).then_some(settings.scaling_iter);

        self.hessian.scale(self.gamma, &self.d);
        self.at.scale(1., &self.d, &self.e);
        let (f, f_variables) = self.f.split_at(self.m);
        self.gt.scale(1., &self.d, f);
        for (beta, (d, f)) in zip(&mut self.beta, zip(&self.d, f_variables)) {
            *beta = d * f;
        }
        for (inverse, factors) in [
            (&mut self.d_inverse, &self.d),
            (&mut self.e_inverse, &self.e),
        ] {
            for (inverse, factor) in zip(inverse, factors) {
                *inverse = 1. / factor;
            }
        }
    }

    /// Returns whether every finite limit kept its row and sign.
    fn set_vectors(&mut self, problem: &Problem) -> bool {
        self.original_c.copy_from_slice(&problem.c);
        for (c, (next, d)) in zip(&mut self.c, zip(&problem.c, &self.d)) {
            *c = next * d * self.gamma;
        }
        self.b.copy_from_slice(&problem.b);
        multiply(&mut self.b, &self.e);
        let mut unchanged = true;
        self.h.clear();
        self.limit_f.clear();
        self.limit_f_inverse.clear();
        let lower = problem.h_lower.iter().chain(&problem.x_lower);
        let upper = problem.h_upper.iter().chain(&problem.x_upper);
        let mut inequality_limits = 0;
        for (row, ((&lower, &upper), f)) in zip(zip(lower, upper), &self.f).enumerate() {
            let inverse = 1. / f;
            for (sign, value) in [(Sign::LOWER, lower), (Sign::UPPER, upper)] {
                if value.abs() < INFINITE {
                    if row < self.m {
                        inequality_limits += 1;
                    }
                    let limit = Limit {
                        row: row as u32,
                        sign,
                    };
                    if let Some(old) = self.limits.get_mut(self.h.len()) {
                        unchanged &= *old == limit;
                        *old = limit;
                    } else {
                        unchanged = false;
                        self.limits.push(limit);
                    }
                    self.h.push(f64::from(sign.0) * value * f);
                    self.limit_f.push(*f);
                    self.limit_f_inverse.push(inverse);
                }
            }
        }
        self.inequality_limits = inequality_limits;
        self.size_c = self.dual_norm(&self.c);
        self.size_bh = self.primal_norm(&self.b, &self.h);
        unchanged &= self.limits.len() == self.h.len();
        self.limits.truncate(self.h.len());
        unchanged
    }

    /// Finds the factors for the matrices, which still are those of the caller.
    fn equilibrate(&mut self, settings: &ValidatedSettings, c: &[f64]) {
        for factors in [&mut self.d, &mut self.e, &mut self.f] {
            factors.fill(1.);
        }
        self.gamma = 1.;
        for _ in 0..settings.scaling_iter {
            // The largest entries of the columns and rows become the factors.
            let [d, e, f] = &mut self.norms;
            set_column_norms(&self.hessian, self.gamma, &self.d, d);
            let (f_rows, f_variables) = f.split_at_mut(self.m);
            for (rows, factors, norms) in
                [(&self.at, &self.e, &mut e[..]), (&self.gt, &self.f, f_rows)]
            {
                rows.raise_norms(&self.d, factors, d, norms);
            }
            let variables = zip(&self.d, &self.f[self.m..]);
            for ((beta, norm), d) in zip(zip(variables, f_variables), &mut *d) {
                *norm = beta.0 * beta.1;
                *d = d.max(*norm);
            }
            let mut change = 0f64;
            for (factors, norms) in [(&mut self.d, d), (&mut self.e, e), (&mut self.f, f)] {
                for norm in &mut *norms {
                    *norm = 1. / limited(*norm).sqrt();
                }
                multiply(factors, norms);
                for factor in &mut *norms {
                    *factor -= 1.;
                }
                change = change.max(largest(norms));
            }
            if settings.scale_cost {
                self.scale_cost(c);
            }
            if change < 1e-3 {
                break;
            }
        }
    }

    /// Scales the objective by the mean size of the columns of `P` that are not
    /// empty, or by the largest cost coefficient if that is greater.
    fn scale_cost(&mut self, c: &[f64]) {
        let columns = &mut self.norms[0];
        set_column_norms(&self.hessian, self.gamma, &self.d, columns);
        let filled = columns.iter().filter(|&&v| v > 0.).count();
        let mean = limited(columns.iter().sum::<f64>() / filled.max(1) as f64);
        let largest = mean.max(largest_product(c, &self.d) * self.gamma);
        self.gamma /= limited(largest);
    }

    /// `G x` and `β x`, the values of all rows.
    pub fn set_row_values(&self, x: &[f64], out: &mut [f64]) {
        let (rows, variables) = out.split_at_mut(self.m);
        rows.fill(0.);
        self.gt.add_transpose_mul(1., x, rows);
        self.set_variable_values(x, variables);
    }

    fn set_variable_values(&self, x: &[f64], out: &mut [f64]) {
        for (out, (beta, x)) in zip(out, zip(&self.beta, x)) {
            *out = beta * x;
        }
    }

    /// `H x`, one value for each limit, from the values of the rows.
    pub fn limit_values(&self, rows: &[f64]) -> impl Iterator<Item = f64> {
        self.limits
            .iter()
            .map(|limit| limit.sign() * rows[limit.row()])
    }

    /// The net force of the limits of each row.
    fn set_row_forces(&self, z: &[f64], out: &mut [f64]) {
        out.fill(0.);
        for (limit, z) in zip(&self.limits, z) {
            out[limit.row()] += limit.sign() * z;
        }
    }

    /// Largest entry of the variables `D x`.
    pub fn x_norm(&self, x: &[f64]) -> f64 {
        largest_product(x, &self.d)
    }

    /// Largest entry of the multipliers `E y / γ` and `F z / γ`.
    pub fn multiplier_norm(&self, y: &[f64], z: &[f64]) -> f64 {
        let norms = [
            largest_product(y, &self.e),
            largest_product(z, &self.limit_f),
        ];
        largest(&norms) / self.gamma
    }

    /// Largest entry of the gradient `D⁻¹ r / γ`.
    pub fn dual_norm(&self, r: &[f64]) -> f64 {
        largest_product(r, &self.d_inverse) / self.gamma
    }

    /// Largest entry of the equality constraint values `E⁻¹ y`.
    pub fn equality_norm(&self, y: &[f64]) -> f64 {
        largest_product(y, &self.e_inverse)
    }

    /// Largest entry of the inequality constraint or slack values `F⁻¹ z`.
    pub fn slack_norm(&self, z: &[f64]) -> f64 {
        largest_product(z, &self.limit_f_inverse)
    }

    /// Largest entry of the constraint values `E⁻¹ y` and `F⁻¹ z`.
    pub fn primal_norm(&self, y: &[f64], z: &[f64]) -> f64 {
        larger(self.equality_norm(y), self.slack_norm(z))
    }

    /// Reads a guess, except for the slacks. Negative multipliers of limits count as
    /// zero.
    pub fn load<S>(&self, guess: &Solution, out: &mut Point<S>) {
        self.load_x(&guess.x, out);
        for (out, (y, e)) in zip(&mut out.y, zip(&guess.y, &self.e)) {
            *out = y * self.gamma / e;
        }
        for (out, limit) in zip(&mut out.z, &self.limits) {
            let value = match (limit.target(self.m), limit.is_upper()) {
                (LimitTarget::Inequality(i), false) => guess.z_lower[i],
                (LimitTarget::Inequality(i), true) => guess.z_upper[i],
                (LimitTarget::Variable(j), false) => guess.x_lower_z[j],
                (LimitTarget::Variable(j), true) => guess.x_upper_z[j],
            };
            *out = value.max(0.) * self.gamma / self.f[limit.row()];
        }
    }

    /// Reads the variables of a guess.
    pub fn load_x<S>(&self, x: &[f64], out: &mut Point<S>) {
        for (out, (x, d)) in zip(&mut out.x, zip(x, &self.d)) {
            *out = x / d;
        }
    }

    /// Writes a point as a solution.
    pub fn store<S>(&self, point: &Point<S>, out: &mut Solution) {
        for (out, (x, d)) in zip(&mut out.x, zip(&point.x, &self.d)) {
            *out = x * d;
        }
        for (out, (y, e)) in zip(&mut out.y, zip(&point.y, &self.e)) {
            *out = y * e / self.gamma;
        }
        out.z_lower.fill(0.);
        out.z_upper.fill(0.);
        out.x_lower_z.fill(0.);
        out.x_upper_z.fill(0.);
        for (value, limit) in zip(&point.z, &self.limits) {
            let scaled = value * self.f[limit.row()] / self.gamma;
            match (limit.target(self.m), limit.is_upper()) {
                (LimitTarget::Inequality(i), false) => out.z_lower[i] = scaled,
                (LimitTarget::Inequality(i), true) => out.z_upper[i] = scaled,
                (LimitTarget::Variable(j), false) => out.x_lower_z[j] = scaled,
                (LimitTarget::Variable(j), true) => out.x_upper_z[j] = scaled,
            }
        }
    }
}

/// Largest entry of each column of `γ D S D` for the symmetric matrix `S`.
fn set_column_norms(upper: &UpperTriangular, gamma: f64, d: &[f64], norms: &mut [f64]) {
    norms.fill(0.);
    upper.entries().for_each(|(i, j, v)| {
        let size = (gamma * v * d[i] * d[j]).abs();
        norms[i] = larger(norms[i], size);
        norms[j] = larger(norms[j], size);
    });
}

/// Empty rows keep their scale, and very large entries are reduced in steps.
fn limited(norm: f64) -> f64 {
    if norm < 1e-4 { 1. } else { norm.min(1e4) }
}
