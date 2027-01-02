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
use crate::sparse::UpperPattern;
use factor::Factor;
use order::elimination_order;
use pattern::Pattern;
use std::ops::{Index, IndexMut};

/// Why a factorization did not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FactorError {
    /// A pivot vanished or became non-finite.
    Singular,
    /// [`Settings::deadline`](crate::Settings::deadline) passed.
    TimeLimit,
}

/// The position of a matrix entry inside an [`Ldlt`] factor's storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct EntryPlace(u32);

/// Mutable view of the values to factorize next, indexed only by [`EntryPlace`].
pub(crate) struct ValuesMut<'a>(&'a mut [f64]);

impl Index<EntryPlace> for ValuesMut<'_> {
    type Output = f64;

    #[inline(always)]
    fn index(&self, place: EntryPlace) -> &f64 {
        &self.0[place.0 as usize]
    }
}

impl IndexMut<EntryPlace> for ValuesMut<'_> {
    #[inline(always)]
    fn index_mut(&mut self, place: EntryPlace) -> &mut f64 {
        &mut self.0[place.0 as usize]
    }
}

/// A symmetric matrix of fixed pattern and its factors.
pub(crate) struct Ldlt(Factor);

pub(crate) fn check_pattern_size(entries: usize) -> Result<(), Error> {
    u32::try_from(entries)
        .map(|_| ())
        .map_err(|_| Error::Factorization("the matrix has more than u32::MAX entries".into()))
}

impl Ldlt {
    /// Orders and analyses the pattern of a symmetric matrix and allocates all memory.
    /// Also returns the place of each entry of the pattern among the
    /// [values](Self::clear_values).
    pub fn new(
        upper: &UpperPattern<'_>,
        deadline: Deadline,
    ) -> Result<(Self, Vec<EntryPlace>), Error> {
        check_pattern_size(upper.row_idx.len())?;
        deadline.check()?;
        let order = elimination_order(upper)?;
        deadline.check()?;
        let pattern = Pattern::new(upper, &order);
        deadline.check()?;
        let (factor, places) = Factor::new(pattern, upper.entries())?;
        Ok((Self(factor), places))
    }

    /// Zeroes all stored entries and returns a view to fill before [`factorize`](Self::factorize).
    pub fn clear_values(&mut self, deadline: Deadline) -> Result<ValuesMut<'_>, FactorError> {
        self.0.clear_values(deadline)
    }

    /// Computes `L` and `D` from the values. Each pivot moves away from zero by `shift`
    /// when it is known. Added to the diagonal of the matrix, a small shift would be lost
    /// beside large values that later cancel.
    pub fn factorize(&mut self, shift: f64, deadline: Deadline) -> Result<(), FactorError> {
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
    use crate::sparse::{CscMatrix, UpperTriangular};
    use std::time::Instant;

    /// A quasi-definite matrix from a cheap deterministic sequence.
    fn sample(n: usize, negative: usize) -> UpperTriangular {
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
        CscMatrix::from_triplets(n, n, entries)
            .unwrap()
            .upper_triangle()
    }

    /// The positive definite matrix `n I + S`, where `S` has an entry of one at each
    /// place `i < j` that `connected` selects.
    fn shifted_graph(n: usize, connected: impl Fn(usize, usize) -> bool) -> UpperTriangular {
        let edges = (0..n).flat_map(|j| (0..j).map(move |i| (i, j)));
        let edges = edges.filter(|&(i, j)| connected(i, j));
        let entries = edges.map(|(i, j)| (i, j, 1.));
        let diagonal = (0..n).map(|j| (j, j, n as f64));
        CscMatrix::from_triplets(n, n, entries.chain(diagonal))
            .unwrap()
            .upper_triangle()
    }

    fn set_values(factors: &mut Ldlt, places: &[EntryPlace], entries: &[f64]) {
        let mut values = factors.clear_values(Deadline(None)).unwrap();
        for (&place, v) in places.iter().zip(entries) {
            values[place] = *v;
        }
    }

    fn factorize(
        factors: &mut Ldlt,
        places: &[EntryPlace],
        entries: &[f64],
    ) -> Result<(), FactorError> {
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
            let (mut factors, places) = Ldlt::new(&matrix.pattern(), Deadline(None)).unwrap();
            assert_eq!(factorize(&mut factors, &places, matrix.values()), Ok(()));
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
        let (mut factors, places) = Ldlt::new(&matrix.pattern(), Deadline(None)).unwrap();
        assert_eq!(factorize(&mut factors, &places, matrix.values()), Ok(()));
        for (k, v) in matrix.values_mut().iter_mut().enumerate() {
            *v *= 1. + 0.1 * (k as f64).cos();
        }
        assert_eq!(factorize(&mut factors, &places, matrix.values()), Ok(()));
        let mut x = vec![1.; 30];
        factors.solve(&mut x);
        let mut residual = vec![1.; 30];
        matrix.add_symmetric_mul(-1., &x, &mut residual);
        assert!(residual.iter().all(|r| r.abs() < 1e-12));
    }

    #[test]
    fn the_analysis_ends_at_the_deadline() {
        let expired = Deadline(Some(Instant::now()));
        let result = Ldlt::new(&sample(12, 5).pattern(), expired);
        assert_eq!(result.err(), Some(Error::TimeLimit));
    }

    #[test]
    fn a_shift_survives_large_values_that_cancel() {
        // The second pivot is 1e10 - 1e10, and 1e10 + 1e-8 rounds to 1e10.
        let matrix = CscMatrix::from_rows(&[[1e10, 1e10], [0., 1e10]]).upper_triangle();
        let (mut factors, places) = Ldlt::new(&matrix.pattern(), Deadline(None)).unwrap();
        assert_eq!(
            factorize(&mut factors, &places, matrix.values()),
            Err(FactorError::Singular)
        );
        set_values(&mut factors, &places, matrix.values());
        assert_eq!(factors.factorize(1e-8, Deadline(None)), Ok(()));
        let mut x = [0., 1.];
        factors.solve(&mut x);
        assert!((x[1] * 1e-8 - 1.).abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn a_zero_pivot_is_reported_and_leaves_the_storage_usable() {
        // [1 1; 1 1] is singular, [1 1; 1 3] is not.
        let matrix = CscMatrix::from_rows(&[[1., 1.], [0., 1.]]).upper_triangle();
        let (mut factors, places) = Ldlt::new(&matrix.pattern(), Deadline(None)).unwrap();
        assert_eq!(
            factorize(&mut factors, &places, &[1., 1., 1.]),
            Err(FactorError::Singular)
        );
        assert_eq!(factorize(&mut factors, &places, &[1., 1., 3.]), Ok(()));
        let mut x = vec![3., 5.];
        factors.solve(&mut x);
        assert!((x[0] - 2.).abs() < 1e-15 && (x[1] - 1.).abs() < 1e-15);
    }
}
