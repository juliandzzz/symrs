//! Monotone Cartesian products shared by Laurent polynomials and sparse series.

use std::{cmp::Reverse, collections::BinaryHeap};

/// Each operand must be sorted, and `key` must be monotone in both inputs.
/// The shorter operand supplies rows, but `key` always sees operands in order.
pub(crate) fn product_pairs<'a, T, K: Ord, E>(
    left: &'a [T],
    right: &'a [T],
    key: impl Fn(&T, &T) -> Result<K, E>,
    overflow: impl Fn() -> E,
) -> impl Iterator<Item = Result<(K, &'a T, &'a T), E>> {
    let transpose = left.len() > right.len();
    let pair = move |row: usize, column: usize| {
        let (i, j) = if transpose {
            (column, row)
        } else {
            (row, column)
        };
        left.get(i).zip(right.get(j))
    };
    let mut heap = BinaryHeap::new();
    let mut previous = None;
    try_stream(move || {
        let mut schedule = |row, column| -> Result<(), E> {
            if let Some((a, b)) = pair(row, column) {
                heap.try_reserve(1).map_err(|_| overflow())?;
                heap.push(Reverse((key(a, b)?, row, column)));
            }
            Ok(())
        };
        // Opening the next row only after the current row's first element
        // has been emitted keeps even initialization lazy. Each successor
        // index is at most the length of the corresponding slice.
        if let Some((row, column)) = previous.take() {
            schedule(row, column + 1)?;
            if column == 0 {
                schedule(row + 1, 0)?;
            }
        } else {
            schedule(0, 0)?;
        }
        let Some(Reverse((degree, row, column))) = heap.pop() else {
            return Ok(None);
        };
        previous = Some((row, column));
        let (a, b) = pair(row, column).expect("only existing pairs enter the heap");
        Ok(Some((degree, a, b)))
    })
}

/// Emit the first failure once. No later term can be trusted after a failed key
/// computation or a failed coefficient in a collision group.
pub(crate) fn try_stream<T, E>(
    mut advance: impl FnMut() -> Result<Option<T>, E>,
) -> impl Iterator<Item = Result<T, E>> {
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let next = advance().transpose();
        done = !matches!(next, Some(Ok(_)));
        next
    })
}
