//! Truncated Newton grids and fiber interpolation for dense Brown images.

use super::Zp64;

pub(super) struct GridPoint {
    pub(super) offsets: Box<[usize]>,
    pub(super) weight: usize,
}

pub(super) fn interpolation_grid(
    axes: &[(usize, usize)],
    degree: usize,
    limit: usize,
) -> Option<Vec<GridPoint>> {
    let mut grid = Vec::new();
    let mut offsets = vec![0; axes.len()];
    let mut weight = 0;
    loop {
        if grid.len() == limit {
            return None;
        }
        grid.push(GridPoint {
            offsets: offsets.clone().into_boxed_slice(),
            weight,
        });
        let mut advanced = false;
        for (offset, &(_, bound)) in offsets.iter_mut().zip(axes).rev() {
            if *offset < bound && weight < degree {
                *offset += 1;
                weight += 1;
                advanced = true;
                break;
            }
            weight -= *offset;
            *offset = 0;
        }
        if !advanced {
            return Some(grid);
        }
    }
}

/// Convert evaluations on a translated lower set to monomial coefficients.
/// Each axis uses the same inverse differences since its nodes are consecutive.
pub(super) fn interpolate(
    field: Zp64,
    grid: &[GridPoint],
    origins: &[u64],
    inverse_deltas: &[u64],
    rows: &mut [Vec<u64>],
) -> Result<(), symrs_core::Cancelled> {
    let mut orders = Vec::with_capacity(origins.len());
    for axis in 0..origins.len() {
        let mut order: Vec<_> = (0..grid.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            let (a, b) = (&grid[a].offsets, &grid[b].offsets);
            a[..axis]
                .cmp(&b[..axis])
                .then_with(|| a[axis + 1..].cmp(&b[axis + 1..]))
                .then_with(|| a[axis].cmp(&b[axis]))
        });
        for fiber in grid_fibers(grid, &order, axis) {
            symrs_core::check_cancelled()?;
            newton_differences(field, fiber, inverse_deltas, rows);
        }
        orders.push(order);
    }
    for (axis, order) in orders.iter().enumerate() {
        let origin = origins[axis];
        for fiber in grid_fibers(grid, order, axis) {
            for root in (0..fiber.len() - 1).rev() {
                symrs_core::check_cancelled()?;
                let v = field.add(origin, root as u64);
                for pair in fiber[root..].windows(2) {
                    let [target, source] = rows.get_disjoint_mut([pair[0], pair[1]]).unwrap();
                    for (value, &coefficient) in target.iter_mut().zip(source.iter()) {
                        *value = field.sub(*value, field.mul(v, coefficient));
                    }
                }
            }
        }
    }
    Ok(())
}

fn grid_fibers<'a>(
    grid: &'a [GridPoint],
    order: &'a [usize],
    axis: usize,
) -> impl Iterator<Item = &'a [usize]> {
    order.chunk_by(move |&a, &b| {
        let (a, b) = (&grid[a].offsets, &grid[b].offsets);
        a[..axis] == b[..axis] && a[axis + 1..] == b[axis + 1..]
    })
}

fn newton_differences(field: Zp64, fiber: &[usize], inverse_deltas: &[u64], rows: &mut [Vec<u64>]) {
    for level in 1..fiber.len() {
        for index in (level..fiber.len()).rev() {
            let [row, predecessor] = rows
                .get_disjoint_mut([fiber[index], fiber[index - 1]])
                .expect("distinct grid rows");
            for (value, &prior) in row.iter_mut().zip(predecessor.iter()) {
                *value = field.mul(field.sub(*value, prior), inverse_deltas[level - 1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_respects_individual_degrees_total_degree_and_point_budget() {
        let axes = [(0, 2), (4, 1)];
        let grid = interpolation_grid(&axes, 2, 5).unwrap();
        let points: Vec<_> = grid.iter().map(|p| (&*p.offsets, p.weight)).collect();
        assert_eq!(
            points,
            [
                (&[0, 0][..], 0),
                (&[0, 1], 1),
                (&[1, 0], 1),
                (&[1, 1], 2),
                (&[2, 0], 2)
            ]
        );
        assert!(interpolation_grid(&axes, 2, 4).is_none());
    }
}
