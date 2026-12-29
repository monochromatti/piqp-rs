//! Sparse `L D Lᵀ` factorization with a fixed order of elimination.
//!
//! The matrices of the solver are symmetric quasi-definite: positive definite
//! in the variables and negative definite in the multipliers. Such a matrix has
//! an `L D Lᵀ` factorization with diagonal `D` for every symmetric permutation
//! (Vanderbei, 1995), so one fill-reducing order, chosen from the pattern, serves
//! all iterations.
//!
//! The columns of `L` are divided into blocks. [`pattern`] decides which columns share
//! one, [`dense`] eliminates the columns of a block, and [`factor`] takes the blocks in
//! turn and changes the later ones. A single column is a block of width one.

mod dense;
mod factor;
mod order;
mod pattern;

use crate::Error;
use crate::settings::Deadline;
use crate::sparse::CscMatrix;
use factor::Factor;
use order::elimination_order;
use pattern::Pattern;

/// A symmetric matrix of fixed pattern and its factors.
pub(crate) struct Ldlt(Factor);

impl Ldlt {
    /// Orders and analyses the pattern of a symmetric matrix, given by its
    /// upper triangle, and allocates all memory. Also returns the place of each
    /// entry of the pattern among the [values](Self::values_mut).
    pub fn new(upper: &CscMatrix, deadline: Deadline) -> Result<(Self, Vec<u32>), Error> {
        if u32::try_from(upper.nnz()).is_err() {
            let message = "the matrix has more than 2³² entries";
            return Err(Error::Factorization(message.into()));
        }
        deadline.check()?;
        let order = elimination_order(upper)?;
        deadline.check()?;
        let pattern = Pattern::new(upper, &order);
        deadline.check()?;
        let entries = upper.entries().map(|(i, j, _)| (i, j));
        let (factor, places) = Factor::new(pattern, entries)?;
        Ok((Self(factor), places))
    }

    /// The values to factorize next. All must be set, and those that are no place of
    /// an entry must be zero, because the factors replace them.
    pub fn values_mut(&mut self) -> &mut [f64] {
        self.0.values_mut()
    }

    /// Computes `L` and `D` from the values. Each pivot moves away from zero by `shift`
    /// when it is known. Added to the diagonal of the matrix, a small shift would be lost
    /// beside large values that later cancel. Returns false if a pivot is zero or the
    /// deadline passes.
    pub fn factorize(&mut self, shift: f64, deadline: Deadline) -> bool {
        self.0.factorize(shift, deadline)
    }

    /// Replaces the right-hand side `b` by the solution.
    pub fn solve(&mut self, b: &mut [f64]) {
        self.0.solve(b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// A quasi-definite matrix from a cheap deterministic sequence.
    fn sample(n: usize, negative: usize) -> CscMatrix {
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let positive = n - negative;
        let mut entries = Vec::new();
        // The diagonal of the positive block exceeds the rest of its row, which
        // makes the block positive definite.
        let mut row_sum = vec![0.; n];
        for j in 0..n {
            for i in 0..j {
                // No entry couples two negative rows, as in a KKT matrix.
                if i < positive && next() < 0.15 {
                    let v = 2. * next() - 1.;
                    entries.push((i, j, v));
                    if j < positive {
                        row_sum[i] += v.abs();
                        row_sum[j] += v.abs();
                    }
                }
            }
        }
        for (j, sum) in row_sum.into_iter().enumerate() {
            let sign = if j < positive { 1. } else { -1. };
            entries.push((j, j, sign * (1. + sum + next())));
        }
        CscMatrix::from_triplets(n, n, entries).unwrap()
    }

    /// The positive definite matrix `n I + S`, where `S` has an entry of one at each
    /// place `i < j` that `connected` selects.
    fn shifted_graph(n: usize, connected: impl Fn(usize, usize) -> bool) -> CscMatrix {
        let edges = (0..n).flat_map(|j| (0..j).map(move |i| (i, j)));
        let edges = edges.filter(|&(i, j)| connected(i, j));
        let entries = edges.map(|(i, j)| (i, j, 1.));
        let diagonal = (0..n).map(|j| (j, j, n as f64));
        CscMatrix::from_triplets(n, n, entries.chain(diagonal)).unwrap()
    }

    fn set_values(factors: &mut Ldlt, places: &[u32], entries: &[f64]) {
        let values = factors.values_mut();
        values.fill(0.);
        for (&place, v) in places.iter().zip(entries) {
            values[place as usize] = *v;
        }
    }

    fn factorize(factors: &mut Ldlt, places: &[u32], entries: &[f64]) -> bool {
        set_values(factors, places, entries);
        factors.factorize(0., Deadline(None))
    }

    #[test]
    fn solution_satisfies_the_original_system() {
        // The first columns of the last factor are long and have gaps: they contain
        // every second of the later rows, and the later columns contain all.
        let gaps = shifted_graph(100, |i, j| i >= 5 || (j >= 5 && j % 2 == 0));
        for matrix in [
            sample(1, 0),
            sample(12, 5),
            sample(60, 25),
            sample(400, 150),
            gaps,
        ] {
            let n = matrix.ncols();
            let (mut factors, places) = Ldlt::new(&matrix, Deadline(None)).unwrap();
            assert!(factorize(&mut factors, &places, matrix.values()));
            let b: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
            let mut x = b.clone();
            factors.solve(&mut x);
            let mut residual = b.clone();
            matrix.add_symmetric_mul(-1., &x, &mut residual);
            assert!(residual.iter().all(|r| r.abs() < 1e-11), "{residual:?}");
        }
    }

    #[test]
    fn refactorization_uses_the_new_values() {
        let mut matrix = sample(30, 10);
        let (mut factors, places) = Ldlt::new(&matrix, Deadline(None)).unwrap();
        assert!(factorize(&mut factors, &places, matrix.values()));
        for (k, v) in matrix.values_mut().iter_mut().enumerate() {
            *v *= 1. + 0.1 * (k as f64).cos();
        }
        assert!(factorize(&mut factors, &places, matrix.values()));
        let mut x = vec![1.; 30];
        factors.solve(&mut x);
        let mut residual = vec![1.; 30];
        matrix.add_symmetric_mul(-1., &x, &mut residual);
        assert!(residual.iter().all(|r| r.abs() < 1e-12));
    }

    #[test]
    fn the_analysis_ends_at_the_deadline() {
        let expired = Deadline(Some(Instant::now()));
        let result = Ldlt::new(&sample(12, 5), expired);
        assert_eq!(result.err(), Some(Error::TimeLimit));
    }

    #[test]
    fn a_shift_survives_large_values_that_cancel() {
        // The second pivot is 1e10 - 1e10, and 1e10 + 1e-8 rounds to 1e10.
        let matrix = CscMatrix::from_rows(&[[1e10, 1e10], [0., 1e10]]);
        let (mut factors, places) = Ldlt::new(&matrix, Deadline(None)).unwrap();
        assert!(!factorize(&mut factors, &places, matrix.values()));
        set_values(&mut factors, &places, matrix.values());
        assert!(factors.factorize(1e-8, Deadline(None)));
        let mut x = [0., 1.];
        factors.solve(&mut x);
        assert!((x[1] * 1e-8 - 1.).abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn a_zero_pivot_is_reported_and_leaves_the_storage_usable() {
        // [1 1; 1 1] is singular, [1 1; 1 3] is not.
        let matrix = CscMatrix::from_rows(&[[1., 1.], [0., 1.]]);
        let (mut factors, places) = Ldlt::new(&matrix, Deadline(None)).unwrap();
        assert!(!factorize(&mut factors, &places, &[1., 1., 1.]));
        assert!(factorize(&mut factors, &places, &[1., 1., 3.]));
        let mut x = vec![3., 5.];
        factors.solve(&mut x);
        assert!((x[0] - 2.).abs() < 1e-15 && (x[1] - 1.).abs() < 1e-15);
    }
}
