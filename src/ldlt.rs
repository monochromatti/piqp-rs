//! Sparse `L D Lᵀ` factorization with a fixed pivot order.
//!
//! The matrices of the solver are symmetric quasi-definite: positive definite
//! in the variables and negative definite in the multipliers. Such a matrix has
//! an `L D Lᵀ` factorization with diagonal `D` for every symmetric permutation
//! (Vanderbei, 1995), so one fill-reducing order, chosen from the pattern, serves
//! all iterations.
//!
//! The pattern of `L` follows from the elimination tree. It is computed once,
//! and every numerical factorization then works in the same storage. Row `k` of
//! `L` solves `L₀ D₀ l = a`, where `L₀ D₀ L₀ᵀ` factorizes the leading block and
//! `a` is the part of column `k` above the diagonal.

use crate::Error;
use crate::sparse::CscMatrix;

/// A symmetric matrix of fixed pattern, its fill-reducing order and factors.
#[derive(Clone, Debug)]
pub(crate) struct Ldlt {
    /// `order[k]` is the row that is eliminated in step `k`.
    order: Vec<usize>,
    /// The upper triangle of the reordered matrix.
    matrix: CscMatrix,
    /// Where each entry of the original matrix is stored in `matrix`.
    position: Vec<usize>,
    /// The strictly lower triangle of `L` by columns.
    col_ptr: Vec<usize>,
    row_idx: Vec<u32>,
    values: Vec<f64>,
    /// The pattern of `L` by rows, columns increasing.
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    inverse_pivots: Vec<f64>,
    /// Zero between calls, except in `solve`.
    work: Vec<f64>,
    /// Entries of each column of `L` that are already computed.
    filled: Vec<usize>,
}

/// The first elimination step whose pivot was zero or not finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ZeroPivot(pub usize);

impl Ldlt {
    /// Orders and analyses the pattern of a symmetric matrix, given by its
    /// upper triangle.
    pub fn new(upper: &CscMatrix) -> Result<Self, Error> {
        let n = upper.ncols();
        let order = if n == 0 {
            Vec::new()
        } else {
            let control = amd::Control::default();
            amd::order(n, upper.col_ptr(), upper.row_idx(), &control)
                .map_err(|status| Error::Matrix(format!("ordering failed: {status:?}")))?
                .0
        };
        let (matrix, position) = permute(upper, &order);
        let (row_ptr, col_idx) = row_pattern(&matrix);
        let mut col_ptr = vec![0; n + 1];
        for &j in &col_idx {
            col_ptr[j as usize + 1] += 1;
        }
        for j in 0..n {
            col_ptr[j + 1] += col_ptr[j];
        }
        let mut row_idx = vec![0; col_idx.len()];
        let mut filled = vec![0; n];
        for k in 0..n {
            for &j in &col_idx[row_ptr[k]..row_ptr[k + 1]] {
                let j = j as usize;
                row_idx[col_ptr[j] + filled[j]] = k as u32;
                filled[j] += 1;
            }
        }
        Ok(Self {
            order,
            matrix,
            position,
            col_ptr,
            values: vec![0.; row_idx.len()],
            row_idx,
            row_ptr,
            col_idx,
            inverse_pivots: vec![0.; n],
            work: vec![0.; n],
            filled,
        })
    }

    /// Stores the value of entry `k` of the original upper triangle.
    pub fn set(&mut self, k: usize, value: f64) {
        self.matrix.values_mut()[self.position[k]] = value;
    }

    /// Entries of `L` below the diagonal.
    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Computes `L` and `D` from the stored values.
    pub fn factorize(&mut self) -> Result<(), ZeroPivot> {
        self.filled.fill(0);
        let y = &mut self.work;
        for k in 0..self.inverse_pivots.len() {
            let mut pivot = 0.;
            for (i, v) in self.matrix.column(k) {
                if i == k {
                    pivot = v;
                } else {
                    y[i] = v;
                }
            }
            for &j in &self.col_idx[self.row_ptr[k]..self.row_ptr[k + 1]] {
                let j = j as usize;
                let yj = std::mem::take(&mut y[j]);
                let start = self.col_ptr[j];
                let end = start + self.filled[j];
                for (&i, &l) in self.row_idx[start..end]
                    .iter()
                    .zip(&self.values[start..end])
                {
                    y[i as usize] -= l * yj;
                }
                let l = yj * self.inverse_pivots[j];
                pivot -= l * yj;
                self.values[end] = l;
                self.filled[j] += 1;
            }
            if pivot == 0. || !pivot.is_finite() {
                y.fill(0.);
                return Err(ZeroPivot(k));
            }
            self.inverse_pivots[k] = 1. / pivot;
        }
        Ok(())
    }

    /// Replaces the right-hand side `b` by the solution of the original system.
    pub fn solve(&mut self, b: &mut [f64]) {
        let n = b.len();
        let x = &mut self.work;
        for (x, &i) in x.iter_mut().zip(&self.order) {
            *x = b[i];
        }
        let column = |j: usize| {
            let range = self.col_ptr[j]..self.col_ptr[j + 1];
            self.row_idx[range.clone()].iter().zip(&self.values[range])
        };
        for j in 0..n {
            let xj = x[j];
            for (&i, &l) in column(j) {
                x[i as usize] -= l * xj;
            }
        }
        for j in (0..n).rev() {
            let below: f64 = column(j).map(|(&i, &l)| l * x[i as usize]).sum();
            x[j] = x[j] * self.inverse_pivots[j] - below;
        }
        for (x, &i) in x.iter_mut().zip(&self.order) {
            b[i] = std::mem::take(x);
        }
    }
}

/// The upper triangle of the reordered matrix, and where each entry went.
fn permute(upper: &CscMatrix, order: &[usize]) -> (CscMatrix, Vec<usize>) {
    let n = order.len();
    let mut step = vec![0; n];
    for (k, &i) in order.iter().enumerate() {
        step[i] = k;
    }
    let mut target: Vec<(usize, usize, usize)> = Vec::with_capacity(upper.nnz());
    for j in 0..n {
        for k in upper.col_ptr()[j]..upper.col_ptr()[j + 1] {
            let (a, b) = (step[upper.row_idx()[k]], step[j]);
            target.push((a.max(b), a.min(b), k));
        }
    }
    target.sort_unstable();
    let mut position = vec![0; target.len()];
    for (at, &(_, _, k)) in target.iter().enumerate() {
        position[k] = at;
    }
    let entries = target.iter().map(|&(c, r, k)| (r, c, upper.values()[k]));
    let matrix = CscMatrix::from_triplets(n, n, entries).expect("a permutation keeps entries");
    (matrix, position)
}

/// The columns of the nonzeros in every row of `L`, without the diagonal.
///
/// The parent of `j` in the elimination tree is the first row below the
/// diagonal in column `j` of `L`. Row `k` of `L` holds the nodes on the paths
/// from the nonzeros of column `k` of the upper triangle towards `k`.
fn row_pattern(matrix: &CscMatrix) -> (Vec<usize>, Vec<u32>) {
    const NONE: usize = usize::MAX;
    let n = matrix.ncols();
    let (mut parent, mut visited) = (vec![NONE; n], vec![NONE; n]);
    let (mut row_ptr, mut col_idx) = (vec![0], Vec::new());
    for k in 0..n {
        visited[k] = k;
        for (mut j, _) in matrix.column(k) {
            while visited[j] != k {
                visited[j] = k;
                col_idx.push(j as u32);
                if parent[j] == NONE {
                    parent[j] = k;
                }
                j = parent[j];
            }
        }
        // Increasing columns: a column only changes rows below it.
        col_idx[row_ptr[k]..].sort_unstable();
        row_ptr.push(col_idx.len());
    }
    (row_ptr, col_idx)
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
        let mut entries = Vec::new();
        for j in 0..n {
            for i in 0..j {
                // No entry couples two negative rows, as in a KKT matrix.
                if i < n - negative && next() < 0.15 {
                    entries.push((i, j, 2. * next() - 1.));
                }
            }
            let sign = if j < n - negative { 1. } else { -1. };
            entries.push((j, j, sign * (1. + 8. * next())));
        }
        CscMatrix::from_triplets(n, n, entries).unwrap()
    }

    #[test]
    fn solution_satisfies_the_original_system() {
        for (n, negative) in [(0, 0), (1, 0), (12, 5), (60, 25)] {
            let matrix = sample(n, negative);
            let mut factors = Ldlt::new(&matrix).unwrap();
            factors.factorize().unwrap();
            let b: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
            let mut x = b.clone();
            factors.solve(&mut x);
            let mut residual = b.clone();
            matrix.add_symmetric_mul(-1., &x, &mut residual);
            assert!(residual.iter().all(|r| r.abs() < 1e-12), "{residual:?}");
        }
    }

    #[test]
    fn refactorization_uses_the_new_values() {
        let mut matrix = sample(30, 10);
        let mut factors = Ldlt::new(&matrix).unwrap();
        factors.factorize().unwrap();
        for (k, v) in matrix.values_mut().iter_mut().enumerate() {
            *v *= 1. + 0.1 * (k as f64).cos();
            factors.set(k, *v);
        }
        factors.factorize().unwrap();
        let mut x = vec![1.; 30];
        factors.solve(&mut x);
        let mut residual = vec![1.; 30];
        matrix.add_symmetric_mul(-1., &x, &mut residual);
        assert!(residual.iter().all(|r| r.abs() < 1e-12));
    }

    #[test]
    fn a_zero_pivot_is_reported_and_leaves_the_storage_usable() {
        let matrix = CscMatrix::from_rows(&[[1., 1.], [0., 1.]]);
        let mut factors = Ldlt::new(&matrix).unwrap();
        assert_eq!(factors.factorize(), Err(ZeroPivot(1)));
        factors.set(2, 3.);
        factors.factorize().unwrap();
        let mut x = vec![3., 5.];
        factors.solve(&mut x);
        assert!((x[0] - 2.).abs() < 1e-15 && (x[1] - 1.).abs() < 1e-15);
    }
}
