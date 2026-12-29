//! The pattern of the factor, divided into blocks of columns.
//!
//! Neighbouring columns of `L` often have almost the same rows below them. A block stores
//! such columns as one dense matrix, with zeros where they differ. It then finds the
//! places of its changes only once for all of its columns.
//!
//! One rule decides which columns share a block. The time to eliminate `w` columns with
//! `r` rows below them, and to solve with them, is close to
//!
//! ```text
//! t(w, r) = ENTRY w (w + r) + CHANGE r (r + 1) / 2 + PRODUCT w (w + r)² / 2,
//! ```
//!
//! and a block joins its parent in the elimination tree if that takes less time.

use crate::sparse::{CscMatrix, sorted_by_key};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::cholesky::simplicial;
use std::iter::zip;

/// Blocks in the order of elimination.
///
/// They are sorted by their height in the elimination tree, which is the longest way up
/// from a leaf, then by their numbers of columns and rows. A block changes only higher
/// ones.
pub(super) struct Pattern {
    /// The place in the original matrix of each column.
    pub order: Vec<u32>,
    pub blocks: Vec<Shape>,
    /// The rows below each block, increasing.
    pub rows: Vec<u32>,
}

/// The height, columns and rows of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub height: usize,
    pub width: usize,
    /// The number of rows below its columns.
    pub length: usize,
}

/// The time that a block takes for each number that it stores, for each entry that it
/// changes, and for each product, in one factorization and two solves. The unit is about
/// a nanosecond, but only the ratios matter. They are a fit to 156 measured shapes.
const ENTRY: f64 = 3.1;
const CHANGE: f64 = 1.;
const PRODUCT: f64 = 0.02;

impl Shape {
    /// The number of rows of the matrix that stores the block.
    pub fn rows(&self) -> usize {
        self.width + self.length
    }

    /// The size of that matrix.
    pub fn entries(&self) -> usize {
        self.width * self.rows()
    }
}

/// The time that a block takes.
fn time(width: usize, length: usize) -> f64 {
    let (w, r) = (width as f64, length as f64);
    let (entries, changes) = (w * (w + r), r * (r + 1.) / 2.);
    ENTRY * entries + CHANGE * changes + PRODUCT * entries * (w + r) / 2.
}

/// A block before its rows are known.
struct Draft {
    width: usize,
    length: usize,
    parent: Option<usize>,
    /// Whether it is a part of its parent.
    joined: bool,
}

impl Pattern {
    /// Divides the factor of a symmetric matrix, given by its upper triangle and an
    /// order of elimination.
    pub fn new(upper: &CscMatrix, order: &[u32]) -> Self {
        let n = order.len();
        let (parent, count) = elimination_tree(upper, order);

        // Parents come after their children, so a child is complete when it joins.
        let draft = |(parent, count): (&Option<usize>, &usize)| Draft {
            width: 1,
            length: count - 1,
            parent: *parent,
            joined: false,
        };
        let mut drafts: Vec<Draft> = zip(&parent, &count).map(draft).collect();
        for c in 0..n {
            let (children, parents) = drafts.split_at_mut(c + 1);
            let child = &mut children[c];
            let Some(p) = child.parent else { continue };
            let parent = &mut parents[p - c - 1];
            let apart = time(child.width, child.length) + time(parent.width, parent.length);
            if time(child.width + parent.width, parent.length) < apart {
                parent.width += child.width;
                child.joined = true;
            }
        }
        // The last column of the block of each column.
        let mut top: Vec<usize> = (0..n).collect();
        for c in (0..n).rev() {
            if let (true, Some(p)) = (drafts[c].joined, drafts[c].parent) {
                top[c] = top[p];
            }
        }
        let mut height = vec![0; n];
        for c in 0..n {
            if let (false, Some(p)) = (drafts[c].joined, drafts[c].parent) {
                height[top[p]] = height[top[p]].max(height[c] + 1);
            }
        }

        // Sort the blocks, and with them their columns.
        let kept: Vec<usize> = (0..n).filter(|&c| top[c] == c).collect();
        let sorted = sorted_by_key(kept.into_iter(), n + 1, |c| drafts[c].length);
        let sorted = sorted_by_key(sorted.into_iter(), n + 1, |c| drafts[c].width);
        let sorted = sorted_by_key(sorted.into_iter(), n + 1, |c| height[c]);
        let mut place = vec![0; n];
        for (new, &c) in sorted.iter().enumerate() {
            place[c] = new;
        }
        let block_of = |j: usize| place[top[j]];
        let columns = sorted_by_key(0..n, sorted.len(), block_of);
        let shape = |&c: &usize| Shape {
            height: height[c],
            width: drafts[c].width,
            length: drafts[c].length,
        };
        let mut pattern = Self {
            order: columns.iter().map(|&j| order[j]).collect(),
            blocks: sorted.iter().map(shape).collect(),
            rows: Vec::new(),
        };
        let parents: Vec<_> = sorted
            .iter()
            .map(|&c| drafts[c].parent.map(|p| place[top[p]]))
            .collect();
        pattern.find_rows(upper, &parents);
        pattern
    }

    /// The rows of a block are those of its columns in the matrix and those of its
    /// children.
    fn find_rows(&mut self, upper: &CscMatrix, parents: &[Option<usize>]) {
        let lower = permuted(upper, &inverse(&self.order), |low, high| (high, low));
        let mut seen = vec![usize::MAX; lower.ncols()];
        // The last child of each block, and the child before each one.
        let (mut child, mut sibling) =
            (vec![None; self.blocks.len()], vec![None; self.blocks.len()]);
        let mut starts = Vec::with_capacity(self.blocks.len() + 1);
        let mut first = 0;
        for (b, shape) in self.blocks.iter().enumerate() {
            let (start, end) = (self.rows.len(), first + shape.width);
            starts.push(start);
            for &row in &lower.row_idx()[lower.col_ptr()[first]..lower.col_ptr()[end]] {
                if row >= end && seen[row] != b {
                    seen[row] = b;
                    self.rows.push(row as u32);
                }
            }
            let mut next = child[b];
            while let Some(c) = next {
                next = sibling[c];
                for k in starts[c]..starts[c + 1] {
                    let row = self.rows[k];
                    if row as usize >= end && seen[row as usize] != b {
                        seen[row as usize] = b;
                        self.rows.push(row);
                    }
                }
            }
            self.rows[start..].sort_unstable();
            assert_eq!(self.rows.len() - start, shape.length, "rows of a block");
            if let Some(parent) = parents[b] {
                sibling[b] = child[parent].replace(b);
            }
            first = end;
        }
    }
}

/// The place of each node in an order.
pub(super) fn inverse(order: &[u32]) -> Vec<usize> {
    let mut rank = vec![0; order.len()];
    for (new, &old) in order.iter().enumerate() {
        rank[old as usize] = new;
    }
    rank
}

/// The pattern of a symmetric matrix after its nodes move to the places `rank`. `place`
/// takes the lower and the higher node of each entry.
fn permuted(
    upper: &CscMatrix,
    rank: &[usize],
    place: impl Fn(usize, usize) -> (usize, usize),
) -> CscMatrix {
    let entries = upper.entries().map(|(i, j, _)| (rank[i], rank[j]));
    let places = entries.map(|(i, j)| place(i.min(j), i.max(j))).collect();
    CscMatrix::from_places(rank.len(), rank.len(), places).0
}

/// The parent of each column of `L` in the elimination tree, and its number of entries.
fn elimination_tree(upper: &CscMatrix, order: &[u32]) -> (Vec<Option<usize>>, Vec<usize>) {
    let n = order.len();
    let matrix = permuted(upper, &inverse(order), |low, high| (low, high));
    let narrow = |v: &[usize]| -> Vec<u32> { v.iter().map(|&i| i as u32).collect() };
    let (col_ptr, row_idx) = (narrow(matrix.col_ptr()), narrow(matrix.row_idx()));
    let (mut parent, mut count) = (vec![0i32; n], vec![0u32; n]);
    let scratch = simplicial::prefactorize_symbolic_cholesky_scratch::<u32>(n, row_idx.len());
    simplicial::prefactorize_symbolic_cholesky(
        &mut parent,
        &mut count,
        SymbolicSparseColMatRef::new_checked(n, n, &col_ptr, None, &row_idx),
        MemStack::new(&mut MemBuffer::new(scratch)),
    );
    // A root has the parent -1.
    let parent = parent.into_iter().map(|p| usize::try_from(p).ok());
    let count = count.into_iter().map(|c| c as usize);
    (parent.collect(), count.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The widths and lengths of the blocks of a matrix with the given edges `i < j`.
    fn shapes(n: usize, edges: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
        let entries = edges.chain((0..n).map(|j| (j, j)));
        let upper = CscMatrix::from_triplets(n, n, entries.map(|(i, j)| (i, j, 1.))).unwrap();
        let order: Vec<u32> = (0..n as u32).collect();
        let pattern = Pattern::new(&upper, &order);
        let blocks = pattern.blocks.iter();
        blocks.map(|shape| (shape.width, shape.length)).collect()
    }

    #[test]
    fn columns_share_a_block_only_if_that_saves_time() {
        let n = 30;
        let all = |j: usize| (0..j).map(move |i| (i, j));
        // Most columns of a full matrix share one block. The last few do not, because a
        // block also stores the unused half of its triangle.
        let full = shapes(n, (0..n).flat_map(all));
        assert!(full[0].0 > n / 2 && full.len() < n / 4, "{full:?}");
        // A single zero does not matter.
        let almost = (0..n).flat_map(all).filter(|edge| *edge != (0, n - 1));
        assert_eq!(shapes(n, almost), full);
        // Columns that share only one row stay apart.
        let star = shapes(n, (0..n - 1).map(|i| (i, n - 1)));
        assert_eq!(star, [vec![(1, 1); n - 1], vec![(1, 0)]].concat());
        assert_eq!(shapes(n, std::iter::empty()), vec![(1, 0); n]);
    }
}
