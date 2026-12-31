//! Stationarity of the values returned to the caller.
//!
//! The scaled residual can lose the small difference between large forces.
//! Unscaling the multipliers rounds them again. If roundoff can affect the
//! stopping decision, recompute the gradient from the original data and
//! the same binary64 values that we would return. Feed its negative back
//! into the scaled Newton equations as well as reporting its norm.

mod certificate;
mod exact;

use std::iter::zip;

use super::{Point, ScaledProblem, Violation};
use crate::settings::ValidatedSettings;
use crate::vector::{larger, largest};
use crate::{CscMatrix, Solution};

/// First-order roundoff estimate for the two matrix products. A dot product
/// of length k contributes about k times machine precision times the sum of
/// absolute products. Include the fixed work of scaling the coefficients,
/// converting the variables and multipliers, and adding the gradient terms.
#[derive(Clone, Debug, Default)]
pub(super) struct Roundoff {
    curvature: f64,
    forces: f64,
}

const SCALAR_OPS: f64 = 8.;

fn symmetric(p: &CscMatrix, mut visit: impl FnMut(usize, usize, f64)) {
    for (i, j, value) in p.entries().filter(|(i, j, _)| i <= j) {
        visit(i, j, value);
        if i != j {
            visit(j, i, value);
        }
    }
}

impl Roundoff {
    // Absorb the unscaling factors into the matrix norms once. This keeps
    // each coefficient paired with its own scale and leaves only infinity
    // norms of the scaled iterates to compute at each Newton step.
    pub(super) fn new(problem: &mut ScaledProblem) -> Self {
        let [p, a, g] = &problem.original;
        let [sums, _, counts] = &mut problem.norms;
        let (f_rows, f_variables) = problem.f.split_at(problem.m);
        let counts = &mut counts[..sums.len()];
        counts.fill(SCALAR_OPS);
        sums.fill(0.);
        symmetric(p, |i, j, value| {
            sums[i] += value.abs() * problem.d[j];
            counts[i] += 1.;
        });
        let curvature = crate::vector::largest_product(sums, counts);
        let mut forces = 0_f64;
        for (j, &bound) in f_variables.iter().enumerate() {
            let count = a.column(j).len() + g.column(j).len();
            let norm: f64 = a
                .column(j)
                .map(|(i, v)| v.abs() * problem.e[i])
                .sum::<f64>()
                + g.column(j).map(|(i, v)| v.abs() * f_rows[i]).sum::<f64>();
            // Variable bounds contribute an identity row.
            forces = forces.max((count as f64 + SCALAR_OPS) * (norm + bound));
        }
        Self {
            curvature: curvature * f64::EPSILON,
            forces: forces * f64::EPSILON / problem.gamma,
        }
    }

    fn estimate(&self, problem: &ScaledProblem, v: &Point) -> f64 {
        self.curvature * largest(&v.x)
            + self.forces * larger(largest(&v.y), largest(&v.z))
            + SCALAR_OPS * f64::EPSILON * problem.size_c
    }
}

/// Scratch space separate from the last solution, which a warm start may still need.
pub(crate) struct Stationarity {
    candidate: Solution,
    // Strict upper entries (column, position in P), grouped by row.
    mirrored: Vec<(usize, usize)>,
    px: Sum,
    force: Sum,
}

/// Nonoverlapping partial sums, in increasing order of magnitude. Each
/// addition stores the rounding error for later cancellation (FastTwoSum).
/// At most one new part per summand, including the low half of a product.
struct Sum(Vec<f64>);

impl Sum {
    fn add(&mut self, mut x: f64) {
        if x == 0. {
            return;
        }
        self.0.retain_mut(|y| {
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, y);
            }
            let sum = x + *y;
            *y -= sum - x;
            x = sum;
            *y != 0.
        });
        if x != 0. {
            self.0.push(x);
        }
    }

    fn add_product(&mut self, coefficient: f64, value: f64) {
        let high = coefficient * value;
        self.add(high);
        self.add(coefficient.mul_add(value, -high));
    }

    fn value(&self) -> f64 {
        self.0.iter().sum()
    }
}

/// The three stationarity contributions in caller units. Both checks
/// consume exactly these terms, including the same triangle of P.
struct Row<P, F> {
    cost: f64,
    bounds: [f64; 2],
    curvature: P,
    force: F,
}

fn rows<'a>(
    problem: &'a ScaledProblem,
    v: &'a Solution,
    mirrored: &'a [(usize, usize)],
) -> impl Iterator<
    Item = Row<impl Iterator<Item = (f64, f64)> + 'a, impl Iterator<Item = (f64, f64)> + 'a>,
> + 'a {
    let [p, a, g] = &problem.original;
    let row_index = |(_, k)| p.row_idx()[k];
    let mut reflected = mirrored
        .chunk_by(move |&a, &b| row_index(a) == row_index(b))
        .peekable();
    problem
        .original_c
        .iter()
        .enumerate()
        .map(move |(j, &cost)| {
            let reflected = reflected
                .next_if(|chunk| row_index(chunk[0]) == j)
                .unwrap_or(&[]);
            let curvature = p
                .column(j)
                .take_while(move |&(i, _)| i <= j)
                .map(|(i, a)| (a, v.x[i]))
                .chain(reflected.iter().map(|&(i, k)| (p.values()[k], v.x[i])));
            let force = a.column(j).map(|(i, a)| (a, v.y[i])).chain(
                g.column(j)
                    .flat_map(|(i, a)| [(a, v.z_upper[i]), (-a, v.z_lower[i])]),
            );
            Row {
                cost,
                bounds: [v.x_upper_z[j], -v.x_lower_z[j]],
                curvature,
                force,
            }
        })
}

impl Stationarity {
    pub fn new(problem: &ScaledProblem) -> Self {
        let [p, a, g] = &problem.original;
        let mut counts = vec![0; problem.n];
        symmetric(p, |i, _, _| counts[i] += 2);
        // Both finite sides of each inequality can contribute, as can the
        // two variable bounds and the cost. Reserve once for the largest column.
        let capacity = counts
            .iter()
            .enumerate()
            .map(|(j, px)| px + 2 * a.column(j).len() + 4 * g.column(j).len() + 3)
            .max()
            .unwrap_or(0);
        let mut mirrored: Vec<_> = p
            .entries()
            .enumerate()
            .filter_map(|(k, (i, j, _))| (i < j).then_some((j, k)))
            .collect();
        mirrored.sort_unstable_by_key(|&(j, k)| (p.row_idx()[k], j));
        Self {
            candidate: Solution::zeros(problem.n, problem.p, problem.m),
            mirrored,
            px: Sum(Vec::with_capacity(counts.into_iter().max().unwrap_or(0))),
            force: Sum(Vec::with_capacity(capacity)),
        }
    }

    /// Checks the stationarity of exactly the values we would export.
    pub fn certifies(
        &mut self,
        problem: &ScaledProblem,
        point: &Point,
        settings: &ValidatedSettings,
    ) -> bool {
        let v = &mut self.candidate;
        problem.store(point, v);
        if v.check_guess(problem.n, problem.p, problem.m).is_err() {
            return false;
        }
        certificate::certifies(
            || rows(problem, v, &self.mirrored),
            settings,
            problem.size_c,
        )
    }

    pub(super) fn refine(
        &mut self,
        problem: &ScaledProblem,
        point: &Point,
        settings: &ValidatedSettings,
        dual: Violation,
        residual: &mut [f64],
    ) -> Violation {
        if problem.roundoff.estimate(problem, point) < (dual.size - settings.allowed(dual)).abs() {
            return dual;
        }
        let v = &mut self.candidate;
        problem.store(point, v);
        let mut terms = problem.size_c;
        let mut size = 0.;
        for (j, (r, row)) in zip(residual, rows(problem, v, &self.mirrored)).enumerate() {
            let force = &mut self.force;
            force.0.clear();
            for bound in row.bounds {
                force.add(bound);
            }
            for (coefficient, value) in row.force {
                force.add_product(coefficient, value);
            }
            let px = &mut self.px;
            px.0.clear();
            for (coefficient, value) in row.curvature {
                px.add_product(coefficient, value);
            }
            terms = larger(terms, larger(px.value().abs(), force.value().abs()));
            for &part in &px.0 {
                force.add(part);
            }
            force.add(row.cost);
            let value = force.value();
            size = larger(size, value.abs());
            *r = -value * (problem.d[j] * problem.gamma);
        }
        Violation { size, terms }
    }
}
