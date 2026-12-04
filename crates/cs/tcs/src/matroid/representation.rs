//! Graphic and exact column-matroid constructors.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::RationalFunction;
use symrs_algebra::linear::matrix::RationalFunctionMatrix;
use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_algebra::modular::Zp64;

use super::{Matroid, bits, cardinality, ground_set, position, require_enumeration, table_states};
use crate::graph::UndirectedGraph;
use crate::{Result, TcsError, TcsLimits};

impl Matroid {
    /// Constructs the cycle matroid of a simple graph, labeled by edge index.
    pub fn from_graph(graph: &UndirectedGraph, limits: TcsLimits) -> Result<Self> {
        let edges = graph.edges();
        Ok(Self::graphic(edges, graphic_states(edges.len(), limits)?))
    }

    /// Constructs a cycle matroid from undirected edges on vertices `0..order`.
    /// Loops and parallel edges are valid, and each edge occurrence has its own
    /// label (its index in `edges`). Isolated vertices do not affect ranks.
    pub fn from_graph_edges(
        order: usize,
        edges: &[(usize, usize)],
        limits: TcsLimits,
    ) -> Result<Self> {
        let states = graphic_states(edges.len(), limits)?;
        if edges.iter().any(|&(u, v)| u >= order || v >= order) {
            return Err(TcsError::InvalidInput(
                "graphic matroid edge endpoint is out of range",
            ));
        }
        Ok(Self::graphic(edges, states))
    }

    /// Constructs the column matroid of a rational matrix.
    /// Every row must have one entry per label in `ground`, in input order.
    pub fn from_rational_matrix(
        ground: &[usize],
        rows: &[Vec<BigRational>],
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, columns, states) = matrix_input(ground, rows, limits)?;
        let entries = rows
            .iter()
            .flatten()
            .map(|value| {
                if value.denom().is_zero() {
                    return Err(TcsError::InvalidInput(
                        "rational matrix entry has zero denominator",
                    ));
                }
                let (numerator, denominator) = value.clone().into_raw();
                Ok(RationalFunction::from_rational(BigRational::new(
                    numerator,
                    denominator,
                )))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ranks = vec![0; states];
        if !entries.is_empty() {
            for (mask, rank) in ranks.iter_mut().enumerate().skip(1) {
                let entries = entries
                    .chunks_exact(ground.len())
                    .flat_map(|row| bits(mask).map(|bit| row[columns[position(bit)]].clone()))
                    .collect();
                let submatrix = RationalFunctionMatrix::new(rows.len(), cardinality(mask), entries)
                    .expect("selected entries form a rectangular matrix");
                *rank = submatrix
                    .rank()
                    .expect("elimination over rational constants") as u8;
            }
        }
        Ok(Self {
            ground,
            ranks: ranks.into_boxed_slice(),
        })
    }

    /// Constructs the column matroid of a matrix over `field`.
    /// Every row must have one entry per label in `ground`, in input order.
    /// Entries are reduced modulo the field characteristic.
    pub fn from_zp64_matrix(
        ground: &[usize],
        field: Zp64,
        rows: &[Vec<u64>],
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, columns, states) = matrix_input(ground, rows, limits)?;
        let mut ranks = vec![0; states];
        if !rows.is_empty() {
            for (mask, rank) in ranks.iter_mut().enumerate().skip(1) {
                let columns = &columns;
                let entries = rows.iter().enumerate().flat_map(|(i, row)| {
                    bits(mask)
                        .enumerate()
                        .map(move |(j, bit)| (i, j, row[columns[position(bit)]]))
                });
                let submatrix =
                    SparseMatrixZp64::from_triplets(field, rows.len(), cardinality(mask), entries)
                        .expect("selected entries lie within the submatrix");
                *rank = submatrix.rank() as u8;
            }
        }
        Ok(Self {
            ground,
            ranks: ranks.into_boxed_slice(),
        })
    }

    fn graphic(edges: &[(usize, usize)], states: usize) -> Self {
        let mut vertices: Vec<_> = edges.iter().flat_map(|&(u, v)| [u, v]).collect();
        vertices.sort_unstable();
        vertices.dedup();
        let index = |vertex| {
            vertices
                .binary_search(&vertex)
                .expect("edge endpoint is present")
        };
        let edges: Vec<_> = edges.iter().map(|&(u, v)| (index(u), index(v))).collect();
        let mut component = Vec::with_capacity(vertices.len());
        let ranks = (0..states)
            .map(|mask| {
                component.clear();
                component.extend(0..vertices.len());
                let mut rank = 0;
                for bit in bits(mask) {
                    let (u, v) = edges[position(bit)];
                    let (left, right) = (component[u], component[v]);
                    if left != right {
                        for c in &mut component {
                            if *c == right {
                                *c = left;
                            }
                        }
                        rank += 1;
                    }
                }
                rank
            })
            .collect();
        Self {
            ground: (0..edges.len()).collect(),
            ranks,
        }
    }
}

fn graphic_states(edge_count: usize, limits: TcsLimits) -> Result<usize> {
    let states = table_states(edge_count)?;
    require_enumeration(limits, states, (edge_count + 1) * (2 * edge_count + 1))?;
    Ok(states)
}

fn matrix_input<T>(
    column_labels: &[usize],
    rows: &[Vec<T>],
    limits: TcsLimits,
) -> Result<(Box<[usize]>, Vec<usize>, usize)> {
    let (ground, states) = ground_set(column_labels)?;
    let (height, width) = (rows.len(), ground.len());
    limits.require_matrix(height, width)?;
    let work_per_subset = height
        .max(1)
        .checked_mul(width + 1)
        .and_then(|entries| entries.checked_mul(height.min(width) + 1))
        .ok_or(TcsError::LimitExceeded("matroid matrix elimination work"))?;
    require_enumeration(limits, states, work_per_subset)?;
    if rows.iter().any(|row| row.len() != width) {
        return Err(TcsError::InvalidInput(
            "matroid matrix row does not match the ground set",
        ));
    }
    let mut columns: Vec<_> = (0..width).collect();
    columns.sort_unstable_by_key(|&column| column_labels[column]);
    Ok((ground, columns, states))
}
