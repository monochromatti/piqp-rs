//! Compressed sparse column matrices and the products the solver needs.

use crate::Error;

/// A sparse matrix in compressed sparse column form.
///
/// The rows of column `j` are `row_idx[col_ptr[j]..col_ptr[j + 1]]`, strictly
/// increasing, with their values at the same positions. A stored value may be
/// zero: it keeps its place in the pattern, so that a later
/// [update](crate::Solver::update) can change it.
#[derive(Clone, Debug, PartialEq)]
pub struct CscMatrix {
    nrows: usize,
    ncols: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CscMatrix {
    /// Checks and takes over the three arrays of a compressed column matrix.
    pub fn new(
        nrows: usize,
        ncols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, Error> {
        let fail = |message: &str| Err(Error::Matrix(message.into()));
        if col_ptr.len() != ncols + 1 || col_ptr[0] != 0 {
            return fail("column pointers must start at zero and have one entry more than columns");
        }
        if col_ptr.windows(2).any(|w| w[0] > w[1]) {
            return fail("column pointers must not decrease");
        }
        if col_ptr[ncols] != row_idx.len() || row_idx.len() != values.len() {
            return fail("row indices, values and the last column pointer must agree");
        }
        for w in col_ptr.windows(2) {
            let rows = &row_idx[w[0]..w[1]];
            if rows.windows(2).any(|r| r[0] >= r[1]) || rows.last().is_some_and(|&r| r >= nrows) {
                return fail("row indices must be strictly increasing and inside the matrix");
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return fail("values must be finite");
        }
        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Assembles a matrix from `(row, column, value)` entries in any order.
    /// Entries at the same place are added, and zeros are kept in the pattern.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        entries: impl IntoIterator<Item = (usize, usize, f64)>,
    ) -> Result<Self, Error> {
        let mut entries: Vec<_> = entries.into_iter().collect();
        if entries.iter().any(|&(r, c, _)| r >= nrows || c >= ncols) {
            return Err(Error::Matrix("entry outside the matrix".into()));
        }
        entries.sort_by_key(|&(r, c, _)| (c, r));
        let mut col_ptr = vec![0; ncols + 1];
        let (mut row_idx, mut values) = (Vec::new(), Vec::<f64>::new());
        let mut last = None;
        for (r, c, v) in entries {
            if last == Some((r, c)) {
                *values.last_mut().expect("an entry precedes its duplicate") += v;
                continue;
            }
            last = Some((r, c));
            row_idx.push(r);
            values.push(v);
            col_ptr[c + 1] += 1;
        }
        for j in 0..ncols {
            col_ptr[j + 1] += col_ptr[j];
        }
        Self::new(nrows, ncols, col_ptr, row_idx, values)
    }

    /// The nonzeros of a dense matrix given row by row.
    ///
    /// ```
    /// let a = piqp::CscMatrix::from_rows(&[[1., -2.], [0., 3.]]);
    /// assert_eq!((a.nrows(), a.ncols(), a.nnz()), (2, 2, 3));
    /// ```
    ///
    /// # Panics
    /// If a value is not finite.
    pub fn from_rows<const N: usize>(rows: &[[f64; N]]) -> Self {
        let entries = rows
            .iter()
            .enumerate()
            .flat_map(|(r, row)| row.iter().enumerate().map(move |(c, &v)| (r, c, v)));
        Self::from_triplets(rows.len(), N, entries.filter(|e| e.2 != 0.))
            .expect("rows contain finite values")
    }

    /// A matrix without stored entries.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            col_ptr: vec![0; ncols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// The number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }
    /// The number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }
    /// The number of stored entries, including stored zeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
    /// Where each column starts in the row indices and values.
    pub fn col_ptr(&self) -> &[usize] {
        &self.col_ptr
    }
    /// The row of every stored entry.
    pub fn row_idx(&self) -> &[usize] {
        &self.row_idx
    }
    /// The value of every stored entry.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// The values, to change in place. The pattern stays fixed.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// The rows and values of one column.
    pub(crate) fn column(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + Clone + '_ {
        let range = self.col_ptr[j]..self.col_ptr[j + 1];
        let rows = self.row_idx[range.clone()].iter().copied();
        rows.zip(self.values[range].iter().copied())
    }

    pub(crate) fn same_pattern(&self, other: &Self) -> bool {
        self.nrows == other.nrows && self.col_ptr == other.col_ptr && self.row_idx == other.row_idx
    }

    /// The entries on and above the diagonal, and the position in `self` of
    /// each.
    pub(crate) fn upper_triangle(&self) -> (Self, Vec<usize>) {
        let mut out = Self::zeros(self.nrows, self.ncols);
        let mut source = Vec::new();
        for j in 0..self.ncols {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                if self.row_idx[k] <= j {
                    out.row_idx.push(self.row_idx[k]);
                    out.values.push(self.values[k]);
                    source.push(k);
                }
            }
            out.col_ptr[j + 1] = source.len();
        }
        (out, source)
    }

    /// The transpose, and the position in `self` of each of its entries.
    pub(crate) fn transpose(&self) -> (Self, Vec<usize>) {
        let nnz = self.nnz();
        let mut out = Self {
            nrows: self.ncols,
            ncols: self.nrows,
            col_ptr: vec![0; self.nrows + 1],
            row_idx: vec![0; nnz],
            values: vec![0.; nnz],
        };
        for &r in &self.row_idx {
            out.col_ptr[r + 1] += 1;
        }
        for j in 0..self.nrows {
            out.col_ptr[j + 1] += out.col_ptr[j];
        }
        let mut next = out.col_ptr.clone();
        let mut source = vec![0; nnz];
        for j in 0..self.ncols {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                let at = &mut next[self.row_idx[k]];
                out.row_idx[*at] = j;
                out.values[*at] = self.values[k];
                source[*at] = k;
                *at += 1;
            }
        }
        (out, source)
    }

    /// `out += scale * self * x`.
    pub(crate) fn add_mul(&self, scale: f64, x: &[f64], out: &mut [f64]) {
        for (j, &xj) in x.iter().enumerate() {
            let xj = scale * xj;
            for (i, v) in self.column(j) {
                out[i] += v * xj;
            }
        }
    }

    /// `out += scale * selfᵀ * x`.
    pub(crate) fn add_transpose_mul(&self, scale: f64, x: &[f64], out: &mut [f64]) {
        for (j, out_j) in out.iter_mut().enumerate() {
            let sum: f64 = self.column(j).map(|(i, v)| v * x[i]).sum();
            *out_j += scale * sum;
        }
    }

    /// `out += scale * S * x` for the symmetric matrix `S` whose upper
    /// triangle is `self`.
    pub(crate) fn add_symmetric_mul(&self, scale: f64, x: &[f64], out: &mut [f64]) {
        for j in 0..self.ncols {
            let xj = scale * x[j];
            let mut sum = 0.;
            for (i, v) in self.column(j) {
                out[i] += v * xj;
                if i != j {
                    sum += v * x[i];
                }
            }
            out[j] += scale * sum;
        }
    }

    /// Multiplies row `i` by `rows[i]` and column `j` by `cols[j]`.
    pub(crate) fn scale(&mut self, rows: &[f64], cols: &[f64]) {
        for (j, &cj) in cols.iter().enumerate() {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                self.values[k] *= rows[self.row_idx[k]] * cj;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_agree_with_the_dense_matrix() {
        let a = CscMatrix::from_rows(&[[1., 0., 2.], [0., -3., 4.]]);
        let mut y = vec![1., 1.];
        a.add_mul(2., &[1., 2., 3.], &mut y);
        assert_eq!(y, [15., 13.]);
        let mut x = vec![0.; 3];
        a.add_transpose_mul(-1., &[1., 2.], &mut x);
        assert_eq!(x, [-1., 6., -10.]);
        let (t, source) = a.transpose();
        assert_eq!(t, CscMatrix::from_rows(&[[1., 0.], [0., -3.], [2., 4.]]));
        assert!(
            source
                .iter()
                .zip(t.values())
                .all(|(&k, &v)| a.values()[k] == v)
        );
    }

    #[test]
    fn symmetric_product_uses_both_triangles() {
        let (u, _) = CscMatrix::from_rows(&[[2., 1.], [1., 5.]]).upper_triangle();
        assert_eq!(u.nnz(), 3);
        let mut y = vec![0.; 2];
        u.add_symmetric_mul(1., &[3., 4.], &mut y);
        assert_eq!(y, [10., 23.]);
    }

    #[test]
    fn invalid_matrices_are_rejected() {
        assert!(CscMatrix::new(2, 1, vec![0, 2], vec![1, 0], vec![1., 1.]).is_err());
        assert!(CscMatrix::new(2, 1, vec![0, 1], vec![2], vec![1.]).is_err());
        assert!(CscMatrix::new(2, 1, vec![0, 1], vec![0], vec![f64::NAN]).is_err());
        assert!(CscMatrix::from_triplets(1, 1, [(0, 1, 1.)]).is_err());
        let sum = CscMatrix::from_triplets(1, 1, [(0, 0, 1.), (0, 0, 2.)]).unwrap();
        assert_eq!(sum.values(), [3.]);
    }
}
