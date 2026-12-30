//! Stationarity of the values returned to the caller.
//!
//! The scaled residual can lose the small difference between large forces.
//! Unscaling the multipliers rounds them again. If roundoff can affect the
//! stopping decision, recompute the gradient from the original data and
//! the same binary64 values that we would return. Feed its negative back
//! into the scaled Newton equations as well as reporting its norm.

use super::{Point, ScaledProblem, Violation};
use crate::vector::{larger, largest};
use crate::{CscMatrix, Solution};
use qd::Quad;
use std::iter::zip;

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

impl Roundoff {
    pub(super) fn new([p, a, g]: &[CscMatrix; 3], sums: &mut [f64], counts: &mut [f64]) -> Self {
        let counts = &mut counts[..sums.len()];
        counts.fill(SCALAR_OPS);
        sums.fill(0.);
        for (i, j, value) in p.entries().filter(|(i, j, _)| i <= j) {
            sums[i] += value.abs();
            counts[i] += 1.;
            if i != j {
                sums[j] += value.abs();
                counts[j] += 1.;
            }
        }
        let curvature = crate::vector::largest_product(sums, counts);
        let mut forces = 0_f64;
        for j in 0..sums.len() {
            let count = a.column(j).len() + g.column(j).len();
            let norm: f64 = a.column(j).chain(g.column(j)).map(|(_, v)| v.abs()).sum();
            // Variable bounds contribute an identity row.
            forces = forces.max((count as f64 + SCALAR_OPS) * (norm + 1.));
        }
        Self {
            curvature: curvature * f64::EPSILON,
            forces: forces * f64::EPSILON,
        }
    }

    fn estimate(&self, problem: &ScaledProblem, v: &Point) -> f64 {
        self.curvature * problem.x_norm(&v.x)
            + self.forces * problem.multiplier_norm(&v.y, &v.z)
            + SCALAR_OPS * f64::EPSILON * problem.size_c
    }
}

/// Scratch space separate from the last solution, which a warm start may still need.
pub(crate) struct Stationarity {
    candidate: Solution,
    px: Vec<Quad>,
}

/// Keep the rounding error of each product as the low part.
fn product(x: f64, y: f64) -> Quad {
    let high = x * y;
    Quad(high, x.mul_add(y, -high))
}

impl Stationarity {
    pub fn new(problem: &ScaledProblem) -> Self {
        Self {
            candidate: Solution::zeros(problem.n, problem.p, problem.m),
            px: vec![Quad::ZERO; problem.n],
        }
    }

    pub fn refine(
        &mut self,
        problem: &ScaledProblem,
        point: &Point,
        tolerance: f64,
        dual: &mut Violation,
        residual: &mut [f64],
    ) {
        if problem.roundoff.estimate(problem, point) < (dual.size - tolerance).abs() {
            return;
        }
        let v = &mut self.candidate;
        problem.store(point, v);
        let [p, a, g] = &problem.original;
        let px = &mut self.px;
        px.fill(Quad::ZERO);
        for (i, j, value) in p.entries().filter(|(i, j, _)| i <= j) {
            px[i] = px[i].add_accurate(product(value, v.x[j]));
            if i != j {
                px[j] = px[j].add_accurate(product(value, v.x[i]));
            }
        }
        let mut terms = largest(&problem.original_c);
        for (j, r) in residual.iter_mut().enumerate() {
            let mut force =
                Quad::from_f64(v.x_upper_z[j]).sub_accurate(Quad::from_f64(v.x_lower_z[j]));
            for (i, value) in a.column(j) {
                force = force.add_accurate(product(value, v.y[i]));
            }
            for (i, value) in g.column(j) {
                force = force
                    .add_accurate(product(value, v.z_upper[i]))
                    .sub_accurate(product(value, v.z_lower[i]));
            }
            terms = larger(terms, larger(px[j].0.abs(), force.0.abs()));
            *r = -px[j]
                .add_accurate(force)
                .add_accurate(Quad::from_f64(problem.original_c[j]))
                .0;
        }
        *dual = Violation {
            size: largest(residual),
            terms,
        };
        for (r, d) in zip(residual, &problem.d) {
            *r *= d * problem.gamma;
        }
    }
}
