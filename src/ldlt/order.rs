//! The elimination order.
//!
//! Eliminating a node of the graph of a matrix connects all its neighbours. An order
//! of approximate minimum degree (AMD; Amestoy, Davis and Duff, 1996) keeps these new
//! connections few. `faer` finds one, but its time grows with the square of the
//! number of rows in which a variable appears. Two kinds of nodes go first instead,
//! which leaves a smaller graph for AMD:
//!
//! - Leaves, which have one neighbour. Eliminating one connects nothing, and may turn
//!   its neighbour into a leaf. The residual of each row of a least-squares problem is
//!   a leaf.
//! - Rows that limit the same few variables. Eliminating one of them connects the
//!   variables, and eliminating the others then adds nothing. Rows that differ from
//!   their neighbours stay: to eliminate all rows first would lose accuracy, as with
//!   [`KktForm::CondenseAll`](crate::KktForm::CondenseAll).

use crate::Error;
use crate::sparse::UpperPattern;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::amd;

/// A group of `c` rows leaves if it has at most this times `c` variables. Their new
/// connections then do not outnumber those of the rows by much.
const VARIABLES_PER_ROW: usize = 4;

/// `faer` leaves a node to the end if it has more than this times `√n` neighbours. Its
/// default of 10 is slow if there are many nodes just below that limit.
const DENSE: f64 = 5.;

// AMD uses signed indices for the symmetric graph, which stores each edge twice.
const MAX_AMD_EDGES: usize = i32::MAX as usize / 2;

/// Chooses the order for a symmetric matrix.
pub(super) fn elimination_order(upper: &UpperPattern<'_>) -> Result<Vec<u32>, Error> {
    let n = upper.ncols();
    let mut order = leaves(upper);
    let mut stays = vec![true; n];
    order.iter().for_each(|&j| stays[j as usize] = false);
    let nodes: Vec<usize> = (0..n).filter(|&j| stays[j]).collect();
    let is_leaf: Vec<bool> = stays.iter().map(|stays| !stays).collect();
    // The earlier neighbours of a node, without the leaves.
    let neighbours = |j: usize| {
        let rows = &upper.row_idx[upper.col_ptr[j]..upper.col_ptr[j + 1]];
        let is_leaf = &is_leaf;
        rows.iter().copied().filter(move |&i| i != j && !is_leaf[i])
    };

    // The column of a node without later neighbours holds all of them. Two such nodes
    // are not neighbours.
    let mut last = vec![true; n];
    for &j in &nodes {
        neighbours(j).for_each(|i| last[i] = false);
    }
    let same = |&i: &usize, &j: &usize| last[i] && last[j] && neighbours(i).eq(neighbours(j));
    let mut connected = vec![Vec::new(); n];
    let mut clique_edges = 0;
    for group in nodes.chunk_by(same).filter(|group| group.len() > 1) {
        let around: Vec<usize> = neighbours(group[0]).collect();
        if around.len() <= VARIABLES_PER_ROW * group.len() {
            let width = around.len() as u128;
            let edges = width * width.saturating_sub(1) / 2;
            clique_edges += edges;
            if edges > MAX_AMD_EDGES as u128 || clique_edges > u32::MAX as u128 {
                return Err(order_size_overflow());
            }
            for &j in group {
                stays[j] = false;
                order.push(j as u32);
            }
            for (k, &j) in around.iter().enumerate() {
                connected[j].extend_from_slice(&around[..k]);
            }
        }
    }

    // The others keep their sequence in the smaller graph.
    let nodes: Vec<usize> = nodes.into_iter().filter(|&j| stays[j]).collect();
    let mut rank = vec![0; n];
    let mut col_ptr = Vec::with_capacity(nodes.len() + 1);
    col_ptr.push(0);
    let (mut row_idx, mut column) = (Vec::with_capacity(upper.row_idx.len()), Vec::new());
    for (k, &j) in nodes.iter().enumerate() {
        rank[j] = k as u32;
        column.clear();
        column.extend(neighbours(j).filter(|&i| stays[i]).map(|i| rank[i]));
        column.extend(connected[j].iter().map(|&i| rank[i]));
        column.sort_unstable();
        column.dedup();
        let end = row_idx
            .len()
            .checked_add(column.len())
            .ok_or_else(order_size_overflow)?;
        if end > MAX_AMD_EDGES {
            return Err(order_size_overflow());
        }
        row_idx.extend_from_slice(&column);
        col_ptr.push(end as u32);
    }
    let rest = minimum_degree(&col_ptr, &row_idx)?;
    order.extend(rest.iter().map(|&k| nodes[k as usize] as u32));
    Ok(order)
}

/// The nodes that have at most one neighbour when all before them are gone.
fn leaves(upper: &UpperPattern<'_>) -> Vec<u32> {
    // The exclusive or of the neighbours of a node with one neighbour is that one.
    let mut neighbours = vec![(0u32, 0u32); upper.ncols()];
    for (i, j) in upper.entries().filter(|&(i, j)| i != j) {
        for (node, other) in [(i, j), (j, i)] {
            neighbours[node].0 += 1;
            neighbours[node].1 ^= other as u32;
        }
    }
    let is_leaf = |&j: &u32| neighbours[j as usize].0 <= 1;
    // The caller adds the other nodes.
    let mut leaves = Vec::with_capacity(upper.ncols());
    leaves.extend((0..upper.ncols() as u32).filter(is_leaf));
    let mut k = 0;
    while k < leaves.len() {
        let j = leaves[k];
        k += 1;
        // The neighbour of a leaf may have left before it.
        if let (1, i) = neighbours[j as usize] {
            let (count, others) = &mut neighbours[i as usize];
            *count -= 1;
            *others ^= j;
            if *count == 1 {
                leaves.push(i);
            }
        }
    }
    leaves
}

/// The order of approximate minimum degree for a graph, given by the earlier
/// neighbours of each node.
fn minimum_degree(col_ptr: &[u32], row_idx: &[u32]) -> Result<Vec<u32>, Error> {
    let n = col_ptr.len() - 1;
    if n >= i32::MAX as usize {
        return Err(order_size_overflow());
    }
    let pattern = SymbolicSparseColMatRef::new_checked(n, n, col_ptr, None, row_idx);
    let mut work = MemBuffer::try_new(amd::order_scratch::<u32>(n, row_idx.len()))
        .map_err(|_| Error::Factorization("could not allocate AMD ordering workspace".into()))?;
    let (mut order, mut inverse) = (vec![0; n], vec![0; n]);
    let control = amd::Control {
        dense: DENSE,
        ..Default::default()
    };
    let stack = MemStack::new(&mut work);
    amd::order(&mut order, &mut inverse, pattern, control, stack)
        .map_err(|error| Error::Factorization(error.to_string()))?;
    Ok(order)
}

fn order_size_overflow() -> Error {
    Error::Factorization("AMD ordering graph exceeds the index limit".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(n: usize, edges: &[(usize, usize)]) -> Vec<u32> {
        let (upper, _) = crate::sparse::UpperTriangular::from_places(n, edges.to_vec());
        let order = elimination_order(&upper.pattern()).unwrap();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(0..n as u32), "{order:?}");
        order
    }

    #[test]
    fn every_node_has_one_place() {
        assert!(order(0, &[]).is_empty());
        order(3, &[]);
        order(4, &[(0, 0), (0, 1), (1, 1), (0, 3), (2, 3)]);
    }

    #[test]
    fn leaves_go_first() {
        // Without its leaves 0 and 1, node 2 is a leaf of the triangle 3, 4, 5.
        let edges = [(0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)];
        assert_eq!(order(6, &edges)[..3], [0, 1, 2]);
    }

    #[test]
    fn repeated_rows_go_first() {
        // Rows 5 and 6 limit the variables 0 to 3, and row 4 limits none.
        let rows = |r| (0..4).map(move |j| (j, r));
        let edges: Vec<_> = rows(5).chain(rows(6)).collect();
        assert_eq!(order(7, &edges)[..3], [4, 5, 6]);
        // One row alone is left to AMD, which starts with the variables.
        assert_ne!(order(5, &rows(4).collect::<Vec<_>>())[0], 4);
    }
}
