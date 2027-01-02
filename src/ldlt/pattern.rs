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

use crate::sparse::{UpperPattern, sorted_by_key};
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
    /// Divides the factor of a symmetric matrix given an order of elimination.
    pub fn new(upper: &UpperPattern<'_>, order: &[u32]) -> Self {
        let n = order.len();
        let mut edges = Vec::with_capacity(upper.row_idx.len());
        let entries = upper.entries().filter(|(i, j)| i != j);
        entries.for_each(|(i, j)| edges.push([i as u32, j as u32]));
        renumber(&mut edges, &inverse(order));
        let before = Neighbours::new(n, edges.iter().map(|&[low, high]| [high, low]));
        let parent = elimination_tree(&before, n);
        drop(before);

        // In postorder, each subtree is the range that ends with its root. This does not
        // change the entries of `L`.
        let place = postorder(&parent);
        renumber(&mut edges, &place);
        let after = Neighbours::new(n, edges.iter().copied());
        drop(edges);
        let (mut order, old) = (order.to_vec(), order);
        let (mut parent, old_parent) = (vec![None; n], parent);
        for (&new, (&node, p)) in zip(&place, zip(old, old_parent)) {
            order[new as usize] = node;
            parent[new as usize] = p.map(|p| place[p] as usize);
        }
        let count = count_entries(&after, &parent);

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
        let mut sorted: Vec<usize> = (0..n).filter(|&c| top[c] == c).collect();
        sorted.sort_by_key(|&c| (height[c], drafts[c].width, drafts[c].length));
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
            rows: Vec::with_capacity(sorted.iter().map(|&c| drafts[c].length).sum()),
        };
        let parents: Vec<_> = sorted
            .iter()
            .map(|&c| drafts[c].parent.map(|p| place[top[p]]))
            .collect();
        pattern.find_rows(&after, &columns, &parents);
        pattern
    }

    /// The rows of a block are those of its columns in the matrix and those of its
    /// children. `columns` are the nodes of the graph in the final order.
    fn find_rows(&mut self, after: &Neighbours, columns: &[usize], parents: &[Option<usize>]) {
        let mut rank = vec![0; columns.len()];
        for (new, &node) in zip(0.., columns) {
            rank[node] = new;
        }
        let mut seen = vec![usize::MAX; self.order.len()];
        // The last child of each block, and the child before each one.
        let (mut child, mut sibling) =
            (vec![None; self.blocks.len()], vec![None; self.blocks.len()]);
        let mut starts = Vec::with_capacity(self.blocks.len() + 1);
        let mut first = 0;
        for (b, shape) in self.blocks.iter().enumerate() {
            let (start, end) = (self.rows.len(), first + shape.width);
            starts.push(start);
            for &node in &columns[first..end] {
                for neighbour in after.of(node) {
                    let row = rank[neighbour];
                    if row as usize >= end && seen[row as usize] != b {
                        seen[row as usize] = b;
                        self.rows.push(row);
                    }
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
pub(super) fn inverse(order: &[u32]) -> Vec<u32> {
    let mut rank = vec![0; order.len()];
    for (new, &old) in zip(0.., order) {
        rank[old as usize] = new;
    }
    rank
}

/// Moves the nodes of a graph to the places `rank`. Then the lower node of each edge
/// comes first.
fn renumber(edges: &mut [[u32; 2]], rank: &[u32]) {
    for edge in edges {
        let [i, j] = edge.map(|node| rank[node as usize]);
        *edge = [i.min(j), i.max(j)];
    }
}

/// For each node of the graph of a matrix, some of its neighbours in any order.
struct Neighbours {
    starts: Vec<u32>,
    nodes: Vec<u32>,
}

impl Neighbours {
    /// Lists the second node of each edge at the first one.
    fn new(n: usize, edges: impl ExactSizeIterator<Item = [u32; 2]> + Clone) -> Self {
        // Where the next neighbour of each node goes. In the end, that is where those of
        // the next node start.
        let mut starts = vec![0; n + 2];
        for [node, _] in edges.clone() {
            starts[node as usize + 2] += 1;
        }
        for j in 0..n {
            starts[j + 2] += starts[j + 1];
        }
        let mut nodes = vec![0; edges.len()];
        for [node, neighbour] in edges {
            let next = &mut starts[node as usize + 1];
            nodes[*next as usize] = neighbour;
            *next += 1;
        }
        Self { starts, nodes }
    }

    fn of(&self, node: usize) -> impl Iterator<Item = usize> {
        let neighbours = self.starts[node] as usize..self.starts[node + 1] as usize;
        self.nodes[neighbours].iter().map(|&i| i as usize)
    }
}

/// The parent of each column of `L` in the elimination tree: the first row below its
/// diagonal.
fn elimination_tree(before: &Neighbours, n: usize) -> Vec<Option<usize>> {
    let mut parent = vec![None; n];
    // Shortcuts to the last ancestor so far.
    let mut ancestor: Vec<usize> = (0..n).collect();
    for j in 0..n {
        for i in before.of(j) {
            let top = find(&mut ancestor, i);
            if top != j {
                parent[top] = Some(j);
                ancestor[top] = j;
            }
        }
    }
    parent
}

/// The last node on the way from `i`. Shortens the way for later calls.
fn find(ancestor: &mut [usize], mut i: usize) -> usize {
    while ancestor[i] != i {
        ancestor[i] = ancestor[ancestor[i]];
        i = ancestor[i];
    }
    i
}

/// The number of nodes in the subtree below each node, itself included.
fn subtree_sizes(parent: &[Option<usize>]) -> Vec<usize> {
    let mut size = vec![1; parent.len()];
    for j in 0..parent.len() {
        if let Some(p) = parent[j] {
            size[p] += size[j];
        }
    }
    size
}

/// The places of the nodes when each subtree takes neighbouring ones and ends with its
/// root.
fn postorder(parent: &[Option<usize>]) -> Vec<u32> {
    let size = subtree_sizes(parent);
    let mut place = vec![0; parent.len()];
    // One more than the last free place, below each node and for the roots.
    let (mut free, mut free_roots) = (vec![0; parent.len()], parent.len() as u32);
    for j in (0..parent.len()).rev() {
        let free_above = parent[j].map_or(&mut free_roots, |p| &mut free[p]);
        place[j] = *free_above - 1;
        *free_above -= size[j] as u32;
        free[j] = place[j];
    }
    place
}

/// The number of entries of each column of `L`.
///
/// Row `i` of `L` holds the columns on the ways up the tree from the entries of the
/// matrix in that row to `i`. The number of ways through a column is a sum over its
/// subtree if each way adds one where it starts and takes one away where it meets an
/// earlier way (Gilbert, Ng and Peyton, 1994). This does not visit the entries of `L`.
/// The columns must be in postorder.
fn count_entries(after: &Neighbours, parent: &[Option<usize>]) -> Vec<usize> {
    let n = parent.len();
    let size = subtree_sizes(parent);
    // The diagonal is a way of its own. It starts at a leaf and else at the children,
    // of which all but one end there.
    let mut change: Vec<isize> = size.iter().map(|&size| isize::from(size == 1)).collect();
    let mut last = vec![None; n];
    let mut ancestor: Vec<usize> = (0..n).collect();
    for j in 0..n {
        for i in after.of(j) {
            // An earlier entry in the subtree of `j` has a way through `j`.
            let before = last[i].replace(j);
            if before.is_none_or(|before| before + size[j] <= j) {
                change[j] += 1;
                if let Some(before) = before {
                    change[find(&mut ancestor, before)] -= 1;
                }
            }
        }
        if let Some(p) = parent[j] {
            change[p] -= 1;
            ancestor[j] = p;
        }
    }
    for j in 0..n {
        if let Some(p) = parent[j] {
            change[p] += change[j];
        }
    }
    change.into_iter().map(|count| count as usize).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The widths and lengths of the blocks of a matrix with the given edges `i < j`.
    fn shapes(n: usize, edges: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
        let entries = edges.chain((0..n).map(|j| (j, j)));
        let upper = crate::sparse::CscMatrix::from_triplets(n, n, entries.map(|(i, j)| (i, j, 1.)))
            .unwrap()
            .upper_triangle();
        let order: Vec<u32> = (0..n as u32).collect();
        let pattern = Pattern::new(&upper.pattern(), &order);
        let blocks = pattern.blocks.iter();
        blocks.map(|shape| (shape.width, shape.length)).collect()
    }

    #[test]
    fn counts_match_an_elimination_entry_by_entry() {
        for spread in [2, 5, 11] {
            let n = 40;
            let edges = |j: usize| (0..j).filter(move |i| (i * i + 7 * j) % (spread * 5) < 2);
            let mut edges: Vec<_> = (0..n)
                .flat_map(|j| edges(j).map(move |i| [i as u32, j as u32]))
                .collect();
            let rank: Vec<u32> = (0..n as u32).map(|j| (j * 17 + 3) % n as u32).collect();
            let tree = |edges: &[[u32; 2]]| {
                let turned = edges.iter().map(|&[low, high]| [high, low]);
                elimination_tree(&Neighbours::new(n, turned), n)
            };
            renumber(&mut edges, &rank);
            let place = postorder(&tree(&edges));
            renumber(&mut edges, &place);
            let parent = tree(&edges);
            let after = Neighbours::new(n, edges.iter().copied());

            // Eliminating a column connects all rows below it.
            let mut rows: Vec<Vec<usize>> = (0..n).map(|j| after.of(j).collect()).collect();
            let mut counts = Vec::new();
            for j in 0..n {
                rows[j].sort_unstable();
                rows[j].dedup();
                let (first, others) = (rows[j].first().copied(), rows[j].clone());
                assert_eq!(parent[j], first);
                if let Some(p) = first {
                    rows[p].extend(&others[1..]);
                }
                counts.push(1 + others.len());
            }
            assert_eq!(count_entries(&after, &parent), counts);
        }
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
