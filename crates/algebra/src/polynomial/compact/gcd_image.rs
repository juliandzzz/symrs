use rayon::prelude::*;

use crate::modular::Zp64;

// shortcut: bound dense line and interpolation work until a sparse image algorithm is needed.
const MAX_LINE_DEGREE: u64 = 512;
const MAX_UNIVARIATE_LINE_DEGREE: u64 = 16_384;
const MAX_GRID_POINTS: usize = 4_096;
const MAX_GRID_ENTRIES: usize = 262_144;
const MAX_OUTPUT_EXPONENTS: usize = 1_048_576;
const MAX_IMAGE_WORK: usize = 32_000_000;
const MIN_PARALLEL_LINE_WORK: usize = 64_000;
const MIN_PARALLEL_LINES: usize = 4;

type FieldTerm = (Box<[u32]>, u64);
type FieldImage = (u64, Vec<FieldTerm>);

pub(super) fn gcd_image(
    field: Zp64,
    left: &[FieldTerm],
    right: &[FieldTerm],
    arity: usize,
    total_degrees: (u64, u64),
    attempt: u64,
) -> Option<FieldImage> {
    let (left_degree, right_degree) = total_degrees;
    let max_degree = if arity == 1 {
        MAX_UNIVARIATE_LINE_DEGREE
    } else {
        MAX_LINE_DEGREE
    };
    if left_degree.max(right_degree) > max_degree {
        return None;
    }
    let (left_degree, right_degree) = (left_degree as usize, right_degree as usize);
    let line_work = specialization_work(left, arity)
        .saturating_add(specialization_work(right, arity))
        .saturating_add((left_degree + 1) * (right_degree + 1));
    if line_work > MAX_IMAGE_WORK {
        return None;
    }

    let (slopes, origins) = line_coordinates(field, arity.saturating_sub(1), attempt);
    let mut line = LineGcd::new(field, &slopes, (left_degree, right_degree));
    let first = line.at(left, right, &origins)?.to_vec();
    let degree = first.len() - 1;
    if degree == 0 {
        return Some((0, vec![(vec![0; arity].into_boxed_slice(), 1)]));
    }

    let axes = interpolation_axes(left, right, arity, degree);
    if axes
        .iter()
        .any(|&(_, bound)| bound as u64 >= field.characteristic())
    {
        return None;
    }
    let point_limit = MAX_GRID_POINTS
        .min(MAX_GRID_ENTRIES / (degree + 1 + 2 * axes.len()))
        .min(MAX_IMAGE_WORK / line_work);
    let grid = interpolation_grid(&axes, degree, point_limit)?;
    let mut work = grid.len() * line_work;
    let mut orders = Vec::with_capacity(axes.len());
    for axis in 0..axes.len() {
        let mut order: Vec<_> = (0..grid.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            let (a, b) = (&grid[a].offsets, &grid[b].offsets);
            a[..axis]
                .cmp(&b[..axis])
                .then_with(|| a[axis + 1..].cmp(&b[axis + 1..]))
                .then_with(|| a[axis].cmp(&b[axis]))
        });
        for fiber in grid_fibers(&grid, &order, axis) {
            work = work.saturating_add((degree + 1) * fiber.len() * (fiber.len() - 1));
        }
        if work > MAX_IMAGE_WORK {
            return None;
        }
        orders.push(order);
    }

    let mut rows = Vec::with_capacity(grid.len());
    rows.push(first);
    let evaluate = |(line, shifts): &mut (LineGcd<'_>, Vec<u64>), point: &GridPoint| {
        for (&(axis, _), &offset) in axes.iter().zip(&point.offsets) {
            shifts[axis] = field.add(origins[axis], offset as u64);
        }
        let value = line.at(left, right, shifts)?;
        (value.len() == degree + 1).then(|| value.to_vec())
    };
    let points = &grid[1..];
    if points.len() >= MIN_PARALLEL_LINES
        && points.len() * line_work >= MIN_PARALLEL_LINE_WORK
        && rayon::current_num_threads() > 1
    {
        rows.resize_with(grid.len(), Vec::new);
        points.par_iter().zip(&mut rows[1..]).try_for_each_init(
            || {
                (
                    LineGcd::new(field, &slopes, (left_degree, right_degree)),
                    origins.clone(),
                )
            },
            |scratch, (point, row)| {
                *row = evaluate(scratch, point)?;
                Some(())
            },
        )?;
    } else {
        let mut scratch = (line, origins.clone());
        for point in points {
            rows.push(evaluate(&mut scratch, point)?);
        }
    }

    let max_axis_degree = axes.iter().map(|&(_, bound)| bound).max().unwrap_or(0);
    let mut inverse_deltas: Vec<_> = (1..=max_axis_degree as u64).collect();
    field.batch_inv(&mut inverse_deltas)?;
    for (axis, order) in orders.iter().enumerate() {
        for fiber in grid_fibers(&grid, order, axis) {
            newton_differences(field, fiber, &inverse_deltas, &mut rows);
        }
    }
    // The highest t coefficient is the value of the leading homogeneous part in
    // the line direction, independent of the shifts. Lower coefficients have
    // correspondingly less shift degree, in either the Newton or monomial basis.
    if grid.iter().zip(&rows).any(|(point, row)| {
        row[degree - point.weight + 1..]
            .iter()
            .any(|&coefficient| coefficient != 0)
    }) {
        return None;
    }
    for (axis, order) in orders.iter().enumerate() {
        let coordinate = axes[axis].0;
        for fiber in grid_fibers(&grid, order, axis) {
            undo_shift(
                field,
                slopes[coordinate],
                origins[coordinate],
                fiber,
                &grid,
                &mut rows,
            );
        }
    }

    let mut terms = Vec::new();
    let output_limit = MAX_OUTPUT_EXPONENTS / arity;
    let mut exponents = vec![0; arity];
    for (point, row) in grid.iter().zip(rows) {
        for (&(axis, _), &offset) in axes.iter().zip(&point.offsets) {
            exponents[axis + 1] = offset as u32;
        }
        for (power, coefficient) in row.into_iter().enumerate() {
            if coefficient != 0 {
                if terms.len() == output_limit {
                    return None;
                }
                exponents[0] = power as u32;
                terms.push((exponents.clone().into_boxed_slice(), coefficient));
            }
        }
    }
    Some((degree as u64, terms))
}

fn specialization_work(terms: &[FieldTerm], arity: usize) -> usize {
    terms
        .iter()
        .filter(|(_, c)| *c != 0)
        .fold(0_usize, |work, (exponents, _)| {
            let affine_degree = exponents.iter().skip(1).map(|&e| e as usize).sum::<usize>();
            work.saturating_add(arity)
                .saturating_add((affine_degree + 1) * (affine_degree + 2) / 2)
        })
}

fn line_coordinates(field: Zp64, count: usize, mut state: u64) -> (Vec<u64>, Vec<u64>) {
    let mut draw = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        field.normalize(z ^ (z >> 31))
    };
    (
        (0..count).map(|_| draw()).collect(),
        (0..count).map(|_| draw()).collect(),
    )
}

struct LineGcd<'a> {
    field: Zp64,
    slopes: &'a [u64],
    degrees: (usize, usize),
    left: Vec<u64>,
    right: Vec<u64>,
    term: Vec<u64>,
}

impl<'a> LineGcd<'a> {
    fn new(field: Zp64, slopes: &'a [u64], degrees: (usize, usize)) -> Self {
        let capacity = degrees.0.max(degrees.1) + 1;
        Self {
            field,
            slopes,
            degrees,
            left: Vec::with_capacity(capacity),
            right: Vec::with_capacity(capacity),
            term: Vec::with_capacity(capacity),
        }
    }

    fn at(&mut self, left: &[FieldTerm], right: &[FieldTerm], shifts: &[u64]) -> Option<&[u64]> {
        let field = self.field;
        let lines = self.slopes.iter().copied().zip(shifts.iter().copied());
        self.left.clear();
        self.left.resize(self.degrees.0 + 1, 0);
        self.right.clear();
        self.right.resize(self.degrees.1 + 1, 0);
        specialize(field, left, lines.clone(), &mut self.term, &mut self.left);
        specialize(field, right, lines, &mut self.term, &mut self.right);
        // Equality of both input degrees forces degree preservation for each of
        // their exact factors, regardless of the prime or any unlucky line gcd.
        if self.left[self.degrees.0] == 0 || self.right[self.degrees.1] == 0 {
            return None;
        }
        Some(monic_gcd(field, &mut self.left, &mut self.right))
    }
}

fn specialize(
    field: Zp64,
    terms: &[FieldTerm],
    lines: impl Iterator<Item = (u64, u64)> + Clone,
    term: &mut Vec<u64>,
    output: &mut [u64],
) {
    for (exponents, coefficient) in terms {
        if *coefficient == 0 {
            continue;
        }
        term.clear();
        term.push(*coefficient);
        for (&exponent, (slope, shift)) in exponents.iter().skip(1).zip(lines.clone()) {
            for _ in 0..exponent {
                term.push(0);
                for index in (1..term.len()).rev() {
                    term[index] = field.add(
                        field.mul(shift, term[index]),
                        field.mul(slope, term[index - 1]),
                    );
                }
                term[0] = field.mul(shift, term[0]);
            }
        }
        let offset = exponents.first().copied().unwrap_or(0) as usize;
        for (sum, &value) in output[offset..].iter_mut().zip(term.iter()) {
            *sum = field.add(*sum, value);
        }
    }
}

fn monic_gcd<'a>(
    field: Zp64,
    mut left: &'a mut Vec<u64>,
    mut right: &'a mut Vec<u64>,
) -> &'a [u64] {
    while let Some(&leading) = right.last() {
        if right.len() == 1 {
            right[0] = 1;
            return right;
        }
        let inverse = field.inv(leading).expect("nonzero Euclidean divisor");
        while left.len() >= right.len() {
            let factor = field.mul(
                left.pop().expect("dividend contains divisor degree"),
                inverse,
            );
            let offset = left.len() + 1 - right.len();
            for (slot, &coefficient) in left[offset..].iter_mut().zip(right.iter()) {
                *slot = field.sub(*slot, field.mul(factor, coefficient));
            }
            while left.last() == Some(&0) {
                left.pop();
            }
        }
        std::mem::swap(&mut left, &mut right);
    }
    let inverse = field.inv(left[left.len() - 1]).expect("nonzero line gcd");
    for coefficient in left.iter_mut() {
        *coefficient = field.mul(*coefficient, inverse);
    }
    left
}

fn interpolation_axes(
    left: &[FieldTerm],
    right: &[FieldTerm],
    arity: usize,
    degree: usize,
) -> Vec<(usize, usize)> {
    let bounds = |terms: &[FieldTerm]| {
        let mut degrees = vec![0_u32; arity - 1];
        for (exponents, _) in terms.iter().filter(|(_, c)| *c != 0) {
            for (d, &e) in degrees.iter_mut().zip(&exponents[1..]) {
                *d = (*d).max(e);
            }
        }
        degrees
    };
    bounds(left)
        .into_iter()
        .zip(bounds(right))
        .enumerate()
        .filter_map(|(axis, (a, b))| {
            let bound = degree.min(a.min(b) as usize);
            (bound != 0).then_some((axis, bound))
        })
        .collect()
}

struct GridPoint {
    offsets: Box<[usize]>,
    weight: usize,
}

fn interpolation_grid(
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

fn undo_shift(
    field: Zp64,
    slope: u64,
    origin: u64,
    fiber: &[usize],
    grid: &[GridPoint],
    rows: &mut [Vec<u64>],
) {
    // Nested Newton factors are (x_i - slope*t - origin - j) in original coordinates.
    let negative_slope = field.neg(slope);
    for root in (0..fiber.len() - 1).rev() {
        let negative_root = field.neg(field.add(origin, root as u64));
        for pair in fiber[root..].windows(2) {
            let (target, source) = (pair[0], pair[1]);
            let [target, row] = rows
                .get_disjoint_mut([target, source])
                .expect("distinct grid rows");
            for (power, &coefficient) in row[..row.len() - grid[source].weight].iter().enumerate() {
                target[power] = field.add(target[power], field.mul(negative_root, coefficient));
                target[power + 1] =
                    field.add(target[power + 1], field.mul(negative_slope, coefficient));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    const LARGE_PRIME: u64 = 18_446_744_073_709_551_557;

    fn terms<const N: usize>(data: &[([u32; N], u64)]) -> Vec<FieldTerm> {
        data.iter()
            .map(|(e, c)| (Box::from(e.as_slice()), *c))
            .collect()
    }

    fn times(field: Zp64, left: &[FieldTerm], right: &[FieldTerm]) -> Vec<FieldTerm> {
        let mut product = BTreeMap::new();
        for (a, c) in left {
            for (b, d) in right {
                let powers: Box<[u32]> = a.iter().zip(b).map(|(i, j)| i + j).collect();
                let coefficient = product.entry(powers).or_insert(0);
                *coefficient = field.add(*coefficient, field.mul(*c, *d));
            }
        }
        product.into_iter().filter(|(_, c)| *c != 0).collect()
    }

    fn assert_same_up_to_scalar(field: Zp64, image: Vec<FieldTerm>, expected: &[FieldTerm]) {
        let image: BTreeMap<_, _> = image.into_iter().collect();
        let scale = field.div(image[&expected[0].0], expected[0].1).unwrap();
        assert_eq!(image.len(), expected.len());
        for (powers, expected) in expected {
            assert_eq!(
                image[powers],
                field.mul(scale, *expected),
                "coefficient of {powers:?}"
            );
        }
    }

    #[test]
    fn recovers_mixed_terms_in_original_coordinates_over_full_width_field() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let common = terms(&[
            ([3, 0, 0], 5),
            ([1, 0, 2], 3),
            ([0, 3, 0], 2),
            ([0, 2, 1], 4),
            ([0, 1, 0], 11),
            ([0, 0, 0], 13),
        ]);
        let left = times(field, &common, &terms(&[([1, 0, 0], 1), ([0, 0, 0], 3)]));
        let right = times(field, &common, &terms(&[([2, 0, 0], 1), ([0, 0, 0], 5)]));
        for attempt in 0..4 {
            let (degree, image) = gcd_image(field, &left, &right, 3, (4, 5), attempt).unwrap();
            assert_eq!(degree, 3);
            assert_same_up_to_scalar(field, image, &common);
        }
    }

    #[test]
    fn interpolation_ignores_variables_missing_from_either_input() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let common = terms(&[([3, 0, 0, 0], 5), ([0, 0, 2, 0], 3), ([0, 0, 0, 0], 11)]);
        let left = times(
            field,
            &common,
            &terms(&[([0, 2, 0, 0], 1), ([0, 0, 0, 0], 3)]),
        );
        let right = times(
            field,
            &common,
            &terms(&[([0, 0, 0, 1], 1), ([0, 0, 0, 0], 5)]),
        );
        assert_eq!(interpolation_axes(&left, &right, 4, 3), [(1, 2)]);
        let (degree, image) = gcd_image(field, &left, &right, 4, (5, 4), 0).unwrap();
        assert_eq!(degree, 3);
        assert_same_up_to_scalar(field, image, &common);
    }

    #[test]
    fn accepts_coprime_line_without_needing_a_grid() {
        let field = Zp64::new(2).unwrap();
        let left = terms(&[([1, 0], 1)]);
        let right = terms(&[([1, 0], 1), ([0, 0], 1)]);
        assert_eq!(
            gcd_image(field, &left, &right, 2, (1, 1), 0),
            Some((0, terms(&[([0, 0], 1)])))
        );
        assert_eq!(
            gcd_image(field, &terms(&[([], 1)]), &terms(&[([], 1)]), 0, (0, 0), 0),
            Some((0, terms(&[([], 1)])))
        );
    }

    #[test]
    fn rejects_degree_drop_even_when_specializations_are_coprime() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let left = terms(&[([2, 0], 0), ([0, 0], 1)]);
        let right = terms(&[([1, 0], 1)]);
        assert!(gcd_image(field, &left, &right, 2, (2, 1), 0).is_none());

        let (slopes, _) = line_coordinates(field, 1, 0);
        let left = terms(&[([1, 0], field.neg(slopes[0])), ([0, 1], 1)]);
        assert!(gcd_image(field, &left, &right, 2, (1, 1), 0).is_none());
    }

    #[test]
    fn rejects_an_accidental_common_factor_present_at_only_one_shift() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let (slopes, origins) = line_coordinates(field, 1, 0);
        let left = terms(&[([1, 0], 1), ([0, 1], 1)]);
        let right = terms(&[
            ([1, 0], field.sub(1, slopes[0])),
            ([0, 1], 2),
            ([0, 0], field.neg(origins[0])),
        ]);
        assert!(gcd_image(field, &left, &right, 2, (1, 1), 0).is_none());
    }

    #[test]
    fn frobenius_can_create_a_degree_preserving_alias_on_every_line() {
        let field = Zp64::new(5).unwrap();
        let a = terms(&[([1, 0], 1), ([0, 1], 1)]);
        let b = terms(&[([5, 0], 1), ([0, 1], 1)]);
        let attempt = (0..)
            .find(|&attempt| line_coordinates(field, 1, attempt).0[0] != 4)
            .unwrap();
        // All points on any admissible line satisfy t^5 = t. Even a
        // consistent grid gives only a degree bound and a factor proposal.
        let (degree, image) = gcd_image(field, &a, &b, 2, (1, 5), attempt).unwrap();
        assert_eq!(degree, 1);
        assert_same_up_to_scalar(field, image, &a);
    }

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

    #[test]
    fn interpolates_when_consecutive_shift_nodes_wrap_in_the_field() {
        let field = Zp64::new(5).unwrap();
        let attempt = (0..100)
            .find(|&attempt| {
                let (slopes, origins) = line_coordinates(field, 1, attempt);
                slopes[0] != 4 && origins[0] == 4
            })
            .unwrap();
        let common = terms(&[([1, 0], 1), ([0, 1], 1), ([0, 0], 1)]);
        let left = times(field, &common, &terms(&[([1, 0], 1)]));
        let right = times(field, &common, &terms(&[([1, 0], 1), ([0, 0], 1)]));
        let (degree, image) = gcd_image(field, &left, &right, 2, (2, 2), attempt).unwrap();
        assert_eq!(degree, 1);
        assert_same_up_to_scalar(field, image, &common);
    }

    #[test]
    fn univariate_input_uses_a_larger_dense_degree_cap() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let left = terms(&[([9_000], 1), ([1_024], 2)]);
        let right = terms(&[([1_024], 5)]);
        let image = gcd_image(field, &left, &right, 1, (9_000, 1_024), 0);
        assert_eq!(image, Some((1_024, terms(&[([1_024], 1)]))));
    }

    #[test]
    fn declines_before_allocating_an_oversized_dense_line() {
        let field = Zp64::new(LARGE_PRIME).unwrap();
        let degree = MAX_LINE_DEGREE + 1;
        let left = terms(&[([degree as u32, 0], 1)]);
        let right = terms(&[([1, 0], 1)]);
        assert!(gcd_image(field, &left, &right, 2, (degree, 1), 0).is_none());
    }
}
