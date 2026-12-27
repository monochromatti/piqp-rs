//! Sparse `L D Lᵀ` factorization with a fixed pivot order, by `faer`.
//!
//! The matrices of the solver are symmetric quasi-definite: positive definite
//! in the variables and negative definite in the multipliers. Such a matrix has
//! an `L D Lᵀ` factorization with diagonal `D` for every symmetric permutation
//! (Vanderbei, 1995), so one fill-reducing order, chosen from the pattern, serves
//! all iterations. `faer` works on dense blocks where the fill is large enough.

use crate::Error;
use crate::sparse::CscMatrix;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::cholesky::{
    LdltRef, SymbolicCholesky, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side, Spec};

/// A symmetric matrix of fixed pattern and its factors.
pub(crate) struct Ldlt {
    /// The upper triangle of the matrix by columns.
    size: usize,
    col_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    values: Vec<f64>,
    analysis: SymbolicCholesky<u32>,
    factor: Vec<f64>,
    work: MemBuffer,
}

/// A pivot was zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ZeroPivot;

impl Ldlt {
    /// Orders and analyses the pattern of a symmetric matrix, given by its
    /// upper triangle, and allocates all memory.
    pub fn new(upper: &CscMatrix) -> Result<Self, Error> {
        let failed = |error: String| Error::Factorization(error);
        let size = upper.ncols();
        if u32::try_from(upper.nnz()).is_err() {
            return Err(failed("the matrix has more than 2³² entries".into()));
        }
        let narrow = |v: &[usize]| -> Vec<u32> { v.iter().map(|&i| i as u32).collect() };
        let (col_ptr, row_idx) = (narrow(upper.col_ptr()), narrow(upper.row_idx()));
        let pattern = SymbolicSparseColMatRef::new_checked(size, size, &col_ptr, None, &row_idx);
        let analysis = factorize_symbolic_cholesky(
            pattern,
            Side::Upper,
            SymmetricOrdering::Amd,
            Default::default(),
        )
        .map_err(|error| failed(error.to_string()))?;
        let work = analysis
            .factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Spec::default())
            .or(analysis.solve_in_place_scratch::<f64>(1, Par::Seq));
        Ok(Self {
            size,
            values: vec![0.; row_idx.len()],
            factor: vec![0.; analysis.len_val()],
            work: MemBuffer::new(work),
            col_ptr,
            row_idx,
            analysis,
        })
    }

    /// The values of the upper triangle to factorize next.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Computes `L` and `D` from the values.
    pub fn factorize(&mut self) -> Result<(), ZeroPivot> {
        let (n, stack) = (self.size, MemStack::new(&mut self.work));
        let pattern =
            SymbolicSparseColMatRef::new_checked(n, n, &self.col_ptr, None, &self.row_idx);
        let matrix = SparseColMatRef::new(pattern, &self.values);
        self.analysis
            .factorize_numeric_ldlt(
                &mut self.factor,
                matrix,
                Side::Upper,
                Default::default(),
                Par::Seq,
                stack,
                Spec::default(),
            )
            .map(|_| ())
            .map_err(|_| ZeroPivot)
    }

    /// Replaces the right-hand side `b` by the solution.
    pub fn solve(&mut self, b: &mut [f64]) {
        let b = MatMut::from_column_major_slice_mut(b, self.size, 1);
        let stack = MemStack::new(&mut self.work);
        LdltRef::new(&self.analysis, &self.factor).solve_in_place_with_conj(
            Conj::No,
            b,
            Par::Seq,
            stack,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn solution_satisfies_the_original_system() {
        for (n, negative) in [(1, 0), (12, 5), (60, 25), (400, 150)] {
            let matrix = sample(n, negative);
            let mut factors = Ldlt::new(&matrix).unwrap();
            factors.values_mut().copy_from_slice(matrix.values());
            factors.factorize().unwrap();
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
        let mut factors = Ldlt::new(&matrix).unwrap();
        factors.values_mut().copy_from_slice(matrix.values());
        factors.factorize().unwrap();
        for (k, v) in matrix.values_mut().iter_mut().enumerate() {
            *v *= 1. + 0.1 * (k as f64).cos();
        }
        factors.values_mut().copy_from_slice(matrix.values());
        factors.factorize().unwrap();
        let mut x = vec![1.; 30];
        factors.solve(&mut x);
        let mut residual = vec![1.; 30];
        matrix.add_symmetric_mul(-1., &x, &mut residual);
        assert!(residual.iter().all(|r| r.abs() < 1e-12));
    }

    #[test]
    fn a_zero_pivot_is_reported_and_leaves_the_storage_usable() {
        // [1 1; 1 1] is singular, [1 1; 1 3] is not.
        let matrix = CscMatrix::from_rows(&[[1., 1.], [0., 1.]]);
        let mut factors = Ldlt::new(&matrix).unwrap();
        factors.values_mut().fill(1.);
        assert_eq!(factors.factorize(), Err(ZeroPivot));
        factors.values_mut()[2] = 3.;
        factors.factorize().unwrap();
        let mut x = vec![3., 5.];
        factors.solve(&mut x);
        assert!((x[0] - 2.).abs() < 1e-15 && (x[1] - 1.).abs() < 1e-15);
    }
}
