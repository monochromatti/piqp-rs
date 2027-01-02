//! Compressed sparse column matrices, and the products and norms the solver needs.

use crate::Error;
use crate::vector::larger;
use std::iter::zip;
use std::ops::{Deref, Range};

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
        let entries: Vec<_> = entries.into_iter().collect();
        if entries.iter().any(|&(i, j, _)| i >= nrows || j >= ncols) {
            return Err(Error::Matrix("entry outside the matrix".into()));
        }
        let places = entries.iter().map(|&(i, j, _)| (i, j)).collect();
        let (mut out, position) = Self::from_places(nrows, ncols, places);
        for (k, (_, _, v)) in zip(position, entries) {
            out.values[k] += v;
        }
        if out.values.iter().all(|v| v.is_finite()) {
            Ok(out)
        } else {
            Err(Error::Matrix("values must be finite".into()))
        }
    }

    /// The zero matrix whose pattern holds the given `(row, column)` places, and the
    /// position of each place among its entries.
    pub(crate) fn from_places(
        nrows: usize,
        ncols: usize,
        places: Vec<(usize, usize)>,
    ) -> (Self, Vec<usize>) {
        let by_row = sorted_by_key(0..places.len(), nrows, |k| places[k].0);
        let order = sorted_by_key(by_row.into_iter(), ncols, |k| places[k].1);
        let mut out = Self::zeros(nrows, ncols);
        out.row_idx.reserve(places.len());
        let mut position = vec![0; places.len()];
        let mut last = None;
        for k in order {
            let (i, j) = places[k];
            if last.replace((i, j)) != Some((i, j)) {
                out.row_idx.push(i);
                out.col_ptr[j + 1] += 1;
            }
            position[k] = out.row_idx.len() - 1;
        }
        for j in 0..ncols {
            out.col_ptr[j + 1] += out.col_ptr[j];
        }
        out.values = vec![0.; out.row_idx.len()];
        (out, position)
    }

    /// The entries on and above the diagonal of a square matrix.
    pub(crate) fn upper_triangle(&self) -> UpperTriangular {
        debug_assert_eq!(self.nrows, self.ncols);
        let mut out = Self::zeros(self.nrows, self.ncols);
        out.row_idx.reserve(self.nnz());
        out.values.reserve(self.nnz());
        for j in 0..self.ncols {
            for (i, v) in self.column(j).take_while(|&(i, _)| i <= j) {
                out.row_idx.push(i);
                out.values.push(v);
            }
            out.col_ptr[j + 1] = out.nnz();
        }
        UpperTriangular(out)
    }

    /// The transposed pattern with zero values, and the position in it of each entry.
    pub(crate) fn transposed_pattern(&self) -> (Self, Vec<usize>) {
        let mut out = Self::zeros(self.ncols, self.nrows);
        for &i in &self.row_idx {
            out.col_ptr[i + 1] += 1;
        }
        for i in 0..self.nrows {
            out.col_ptr[i + 1] += out.col_ptr[i];
        }
        out.row_idx = vec![0; self.nnz()];
        out.values = vec![0.; self.nnz()];
        let mut next = out.col_ptr.clone();
        let position = self.entries().map(|(i, j, _)| {
            let k = next[i];
            next[i] += 1;
            out.row_idx[k] = j;
            k
        });
        let position = position.collect();
        (out, position)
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

    /// All stored entries as `(row, column, value)`, column by column.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        (0..self.ncols).flat_map(|j| self.column(j).map(move |(i, v)| (i, j, v)))
    }

    pub(crate) fn range(&self, j: usize) -> Range<usize> {
        self.col_ptr[j]..self.col_ptr[j + 1]
    }
    /// The rows and values of one column.
    pub(crate) fn column(&self, j: usize) -> impl ExactSizeIterator<Item = (usize, f64)> + '_ {
        let (rows, values) = (&self.row_idx[self.range(j)], &self.values[self.range(j)]);
        zip(rows, values).map(|(&i, &v)| (i, v))
    }

    pub(crate) fn same_pattern(&self, other: &Self) -> bool {
        self.nrows == other.nrows && self.col_ptr == other.col_ptr && self.row_idx == other.row_idx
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

    /// `out += self * x` and `out_t = selfᵀ * x_t` in one pass.
    pub(crate) fn mul_both(&self, x: &[f64], out: &mut [f64], x_t: &[f64], out_t: &mut [f64]) {
        for (w, (&xj, out_t)) in zip(self.col_ptr.windows(2), zip(x, out_t)) {
            let mut sum = 0.;
            for (&i, &v) in zip(&self.row_idx[w[0]..w[1]], &self.values[w[0]..w[1]]) {
                sum += v * x_t[i];
                out[i] += v * xj;
            }
            *out_t = sum;
        }
    }

    /// Multiplies row `i` by `rows[i]` and column `j` by `factor * cols[j]`.
    pub(crate) fn scale(&mut self, factor: f64, rows: &[f64], cols: &[f64]) {
        for (j, &cj) in cols.iter().enumerate() {
            for k in self.range(j) {
                self.values[k] *= rows[self.row_idx[k]] * cj * factor;
            }
        }
    }

    /// The largest entries of each row and column after [`scale`](Self::scale) with these
    /// factors. Row norms only grow from their present value.
    pub(crate) fn raise_norms(
        &self,
        rows: &[f64],
        cols: &[f64],
        row_norms: &mut [f64],
        col_norms: &mut [f64],
    ) {
        for (j, (cj, col_norm)) in zip(cols, col_norms).enumerate() {
            let mut norm = 0.;
            for (i, v) in self.column(j) {
                let size = (v * rows[i] * cj).abs();
                row_norms[i] = larger(row_norms[i], size);
                norm = larger(norm, size);
            }
            *col_norm = norm;
        }
    }
}

/// The upper triangle (`i ≤ j`) of a square symmetric [`CscMatrix`].
#[derive(Clone, Debug)]
#[repr(transparent)]
pub(crate) struct UpperTriangular(CscMatrix);

/// The upper triangle's compressed-column structure, without numeric values.
#[derive(Clone, Copy)]
pub(crate) struct UpperPattern<'a> {
    pub col_ptr: &'a [usize],
    pub row_idx: &'a [usize],
}

impl UpperPattern<'_> {
    pub fn ncols(&self) -> usize {
        self.col_ptr.len() - 1
    }

    pub fn entries(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.col_ptr
            .windows(2)
            .enumerate()
            .flat_map(|(j, w)| self.row_idx[w[0]..w[1]].iter().map(move |&i| (i, j)))
    }
}

impl Deref for UpperTriangular {
    type Target = CscMatrix;

    #[inline]
    fn deref(&self) -> &CscMatrix {
        &self.0
    }
}

impl UpperTriangular {
    /// The zero upper triangle holding the given `(row, column)` places with `row ≤ column`,
    /// and the position of each place among its entries.
    #[cfg(test)]
    pub fn from_places(n: usize, places: Vec<(usize, usize)>) -> (Self, Vec<usize>) {
        debug_assert!(places.iter().all(|&(i, j)| i <= j && j < n));
        let (matrix, position) = CscMatrix::from_places(n, n, places);
        (Self(matrix), position)
    }

    #[cfg(test)]
    pub fn pattern(&self) -> UpperPattern<'_> {
        UpperPattern {
            col_ptr: self.col_ptr(),
            row_idx: self.row_idx(),
        }
    }

    pub fn values_mut(&mut self) -> &mut [f64] {
        self.0.values_mut()
    }

    /// Scales symmetrically to `factor * D * S * D`.
    pub fn scale(&mut self, factor: f64, factors: &[f64]) {
        self.0.scale(factor, factors, factors);
    }

    /// `out += scale * S * x` for the symmetric matrix `S` whose upper triangle is `self`.
    pub fn add_symmetric_mul(&self, scale: f64, x: &[f64], out: &mut [f64]) {
        for (j, w) in self.0.col_ptr.windows(2).enumerate() {
            let xj = scale * x[j];
            let (mut rows, mut values) = (&self.0.row_idx[w[0]..w[1]], &self.0.values[w[0]..w[1]]);
            // The diagonal comes last. It counts once.
            if let (Some((&i, above)), Some((v, values_above))) =
                (rows.split_last(), values.split_last())
                && i == j
            {
                out[j] += v * xj;
                (rows, values) = (above, values_above);
            }
            let mut sum = 0.;
            for (&i, &v) in zip(rows, values) {
                out[i] += v * xj;
                sum += v * x[i];
            }
            out[j] += scale * sum;
        }
    }
}

/// Sorts items by a key below `keys` in linear time. Equal keys keep their order.
pub(crate) fn sorted_by_key(
    items: impl ExactSizeIterator<Item = usize> + Clone,
    keys: usize,
    key: impl Fn(usize) -> usize,
) -> Vec<usize> {
    // Where the next item of each key goes.
    let mut next = vec![0; keys + 1];
    for item in items.clone() {
        next[key(item) + 1] += 1;
    }
    for k in 0..keys {
        next[k + 1] += next[k];
    }
    let mut sorted = vec![0; items.len()];
    for item in items {
        let next = &mut next[key(item)];
        sorted[*next] = item;
        *next += 1;
    }
    sorted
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
    }

    #[test]
    fn symmetric_product_uses_both_triangles() {
        let u = CscMatrix::from_rows(&[[2., 1.], [0., 5.]]).upper_triangle();
        let mut y = vec![0.; 2];
        u.add_symmetric_mul(1., &[3., 4.], &mut y);
        assert_eq!(y, [10., 23.]);
    }

    #[test]
    fn places_know_their_position() {
        let (matrix, position) = CscMatrix::from_places(2, 2, vec![(1, 1), (0, 0), (0, 1), (1, 1)]);
        let places: Vec<_> = matrix.entries().map(|(i, j, _)| (i, j)).collect();
        assert_eq!(places, [(0, 0), (0, 1), (1, 1)]);
        assert_eq!(position, [2, 0, 1, 2]);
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
