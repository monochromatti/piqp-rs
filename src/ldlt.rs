//! Sparse `L D Lᵀ` factorization with a fixed pivot order.
//!
//! The matrices of the solver are symmetric quasi-definite: positive definite
//! in the variables and negative definite in the multipliers. Such a matrix has
//! an `L D Lᵀ` factorization with diagonal `D` for every symmetric permutation
//! (Vanderbei, 1995), so one fill-reducing order, chosen from the pattern, serves
//! all iterations.
//!
//! `faer` finds the pattern of `L`. Where the fill is large, it also factorizes, in
//! dense blocks. A factor with few entries in each column has no such blocks, and
//! [`SparseFactors`] handles it with less effort for each entry.

mod order;
mod sparse;

use crate::Error;
use crate::sparse::CscMatrix;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::{
    LdltRef, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side, Spec};
use order::elimination_order;
use sparse::SparseFactors;

/// A symmetric matrix of fixed pattern and its factors.
pub(crate) enum Ldlt {
    Sparse(SparseFactors),
    Blocks(Box<BlockFactors>),
}

impl Ldlt {
    /// Orders and analyses the pattern of a symmetric matrix, given by its
    /// upper triangle, and allocates all memory. Also returns the place of each
    /// entry of the pattern among the [values](Self::values_mut).
    pub fn new(upper: &CscMatrix) -> Result<(Self, Vec<u32>), Error> {
        let failed = |error: String| Error::Factorization(error);
        let size = upper.ncols();
        if u32::try_from(upper.nnz()).is_err() {
            return Err(failed("the matrix has more than 2³² entries".into()));
        }
        let narrow = |v: &[usize]| -> Vec<u32> { v.iter().map(|&i| i as u32).collect() };
        let (col_ptr, row_idx) = (narrow(upper.col_ptr()), narrow(upper.row_idx()));
        let pattern = SymbolicSparseColMatRef::new_checked(size, size, &col_ptr, None, &row_idx);
        let order = elimination_order(upper)?;
        let mut inverse = vec![0; size];
        for (new, &old) in order.iter().enumerate() {
            inverse[old as usize] = new as u32;
        }
        let analysis = factorize_symbolic_cholesky(
            pattern,
            Side::Upper,
            SymmetricOrdering::Custom(PermRef::new_checked(&order, &inverse, size)),
            Default::default(),
        )
        .map_err(|error| failed(error.to_string()))?;
        if let SymbolicCholeskyRaw::Simplicial(factor) = analysis.raw() {
            let factors = SparseFactors::new(&order, factor.col_ptr(), factor.row_idx());
            let places = factors.places(upper.entries().map(|(i, j, _)| (i, j)));
            return Ok((Self::Sparse(factors), places));
        }
        let places = (0..row_idx.len() as u32).collect();
        let factors = BlockFactors::new(size, col_ptr, row_idx, analysis);
        Ok((Self::Blocks(Box::new(factors)), places))
    }

    /// The values to factorize next. All must be set, and those that are no place of
    /// an entry must be zero, because the factors replace them.
    pub fn values_mut(&mut self) -> &mut [f64] {
        match self {
            Self::Sparse(factors) => factors.values_mut(),
            Self::Blocks(factors) => &mut factors.values,
        }
    }

    /// Computes `L` and `D` from the values. Returns false if a pivot is zero.
    pub fn factorize(&mut self) -> bool {
        match self {
            Self::Sparse(factors) => factors.factorize(),
            Self::Blocks(factors) => factors.factorize(),
        }
    }

    /// Replaces the right-hand side `b` by the solution.
    pub fn solve(&mut self, b: &mut [f64]) {
        match self {
            Self::Sparse(factors) => factors.solve(b),
            Self::Blocks(factors) => factors.solve(b),
        }
    }
}

/// Factorization by `faer`.
pub(crate) struct BlockFactors {
    size: usize,
    /// The upper triangle by columns.
    col_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    values: Vec<f64>,
    analysis: SymbolicCholesky<u32>,
    factor: Vec<f64>,
    work: MemBuffer,
}

impl BlockFactors {
    fn new(
        size: usize,
        col_ptr: Vec<u32>,
        row_idx: Vec<u32>,
        analysis: SymbolicCholesky<u32>,
    ) -> Self {
        let work = analysis
            .factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Spec::default())
            .or(analysis.solve_in_place_scratch::<f64>(1, Par::Seq));
        Self {
            size,
            values: vec![0.; row_idx.len()],
            factor: vec![0.; analysis.len_val()],
            work: MemBuffer::new(work),
            col_ptr,
            row_idx,
            analysis,
        }
    }

    fn factorize(&mut self) -> bool {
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
            .is_ok()
    }

    fn solve(&mut self, b: &mut [f64]) {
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

    /// The positive definite matrix `n I + S`, where `S` has an entry of one at each
    /// place `i < j` that `connected` selects.
    fn shifted_graph(n: usize, connected: impl Fn(usize, usize) -> bool) -> CscMatrix {
        let edges = (0..n).flat_map(|j| (0..j).map(move |i| (i, j)));
        let edges = edges.filter(|&(i, j)| connected(i, j));
        let entries = edges.map(|(i, j)| (i, j, 1.));
        let diagonal = (0..n).map(|j| (j, j, n as f64));
        CscMatrix::from_triplets(n, n, entries.chain(diagonal)).unwrap()
    }

    fn factorize(factors: &mut Ldlt, places: &[u32], entries: &[f64]) -> bool {
        let values = factors.values_mut();
        values.fill(0.);
        for (&place, v) in places.iter().zip(entries) {
            values[place as usize] = *v;
        }
        factors.factorize()
    }

    #[test]
    fn solution_satisfies_the_original_system() {
        // The first columns of the last factor are long and have gaps: they contain
        // every second of the later rows, and the later columns contain all.
        let gaps = shifted_graph(100, |i, j| i >= 5 || (j >= 5 && j % 2 == 0));
        for (matrix, blocks) in [
            (sample(1, 0), false),
            (sample(12, 5), false),
            (sample(60, 25), false),
            (sample(400, 150), true),
            (gaps, false),
        ] {
            let n = matrix.ncols();
            let (mut factors, places) = Ldlt::new(&matrix).unwrap();
            assert_eq!(matches!(factors, Ldlt::Blocks(_)), blocks);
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
        let (mut factors, places) = Ldlt::new(&matrix).unwrap();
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
    fn a_zero_pivot_is_reported_and_leaves_the_storage_usable() {
        // [1 1; 1 1] is singular, [1 1; 1 3] is not.
        let matrix = CscMatrix::from_rows(&[[1., 1.], [0., 1.]]);
        let (mut factors, places) = Ldlt::new(&matrix).unwrap();
        assert!(!factorize(&mut factors, &places, &[1., 1., 1.]));
        assert!(factorize(&mut factors, &places, &[1., 1., 3.]));
        let mut x = vec![3., 5.];
        factors.solve(&mut x);
        assert!((x[0] - 2.).abs() < 1e-15 && (x[1] - 1.).abs() < 1e-15);
    }
}
