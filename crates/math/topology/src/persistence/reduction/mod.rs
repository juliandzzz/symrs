//! Sparse boundary reduction over a validated prime field.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use symrs_algebra::modular::Zp64;

use super::{
    FilteredSimplex, FiltrationValue, PersistenceAlgorithm, PersistenceDiagram,
    PersistenceInterval, boundary_faces,
};

type Column = BTreeMap<usize, u64>;

pub(super) fn reduce<F: FiltrationValue>(
    simplices: &[FilteredSimplex<F>],
    field: Zp64,
    algorithm: PersistenceAlgorithm,
) -> PersistenceDiagram<F> {
    let indices: HashMap<_, _> = simplices
        .iter()
        .enumerate()
        .map(|(i, simplex)| (simplex.vertices(), i))
        .collect();
    let mut order: Vec<_> = (0..simplices.len()).collect();
    if algorithm == PersistenceAlgorithm::Clearing {
        order.sort_unstable_by_key(|&i| (Reverse(simplices[i].dimension()), i));
    }

    let mut reduced_by_pivot = vec![None; simplices.len()];
    let mut deaths = vec![None; simplices.len()];
    let mut births = vec![false; simplices.len()];
    for i in order {
        // The next higher degree has already been reduced, so this birth need not be reduced.
        if algorithm == PersistenceAlgorithm::Clearing && deaths[i].is_some() {
            continue;
        }
        let mut column = boundary_column(simplices[i].vertices(), &indices, field);
        loop {
            let Some((&pivot, &coefficient)) = column.last_key_value() else {
                births[i] = true;
                break;
            };
            let Some(reduced) = &reduced_by_pivot[pivot] else {
                deaths[pivot] = Some(i);
                reduced_by_pivot[pivot] = Some(normalize_pivot(column, coefficient, field));
                break;
            };
            subtract_scaled(&mut column, reduced, coefficient, field);
        }
    }

    let intervals = simplices
        .iter()
        .enumerate()
        .filter(|(i, _)| births[*i] || deaths[*i].is_some())
        .map(|(i, simplex)| PersistenceInterval {
            degree: simplex.dimension(),
            birth: simplex.birth.clone(),
            death: deaths[i].map(|j| simplices[j].birth.clone()),
        });
    PersistenceDiagram::from_intervals(intervals)
}

fn boundary_column(vertices: &[usize], indices: &HashMap<&[usize], usize>, field: Zp64) -> Column {
    boundary_faces(vertices)
        .enumerate()
        .map(|(position, face)| {
            let sign = if position % 2 == 0 { 1 } else { field.neg(1) };
            (indices[face.as_slice()], sign)
        })
        .collect()
}

fn normalize_pivot(mut column: Column, coefficient: u64, field: Zp64) -> Column {
    let inverse = field.inv(coefficient).expect("pivots are nonzero");
    for entry in column.values_mut() {
        *entry = field.mul(*entry, inverse);
    }
    column
}

fn subtract_scaled(column: &mut Column, reduced: &Column, scale: u64, field: Zp64) {
    for (&row, &coefficient) in reduced {
        let entry = column.entry(row).or_insert(0);
        *entry = field.sub(*entry, field.mul(scale, coefficient));
        if *entry == 0 {
            column.remove(&row);
        }
    }
}
