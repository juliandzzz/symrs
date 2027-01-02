use num_bigint::BigInt;
use num_traits::Zero;

pub(super) fn contains(outer: &[usize], inner: &[usize]) -> bool {
    inner.len() <= outer.len() && inner.iter().zip(outer).all(|(small, large)| small <= large)
}

pub(super) fn lattice_count(
    outer: &[usize],
    inner: &[usize],
    content: &[usize],
) -> Result<BigInt, super::SymmetricError> {
    if !contains(outer, inner) || !contains(outer, content) {
        return Ok(BigInt::zero());
    }
    // Only the skew cells are materialized. Each entry points at the cell
    // above it if that cell also belongs to the skew shape.
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(super::weight(content))
        .map_err(|_| super::SymmetricError::SizeOverflow)?;
    let mut previous_start = 0;
    for (row, &width) in outer.iter().enumerate() {
        let start = inner.get(row).copied().unwrap_or(0);
        let row_start = cells.len();
        for column in (start..width).rev() {
            crate::check_cancelled()?;
            let above = (row != 0 && column >= inner.get(row - 1).copied().unwrap_or(0))
                .then(|| previous_start + (outer[row - 1] - column - 1));
            cells.push((above, column + 1 < width));
        }
        previous_start = row_start;
    }
    let mut remaining = content.to_vec();
    let mut word = vec![0; cells.len()];
    let mut count = BigInt::zero();
    let mut depth = 0;
    loop {
        crate::check_cancelled()?;
        if let Some(&(above, has_right)) = cells.get(depth) {
            let last = word[depth];
            if last != 0 {
                remaining[last - 1] += 1;
            }
            let lower = last.max(above.map_or(0, |i| word[i]));
            let upper = if has_right {
                word[depth - 1]
            } else {
                content.len()
            };
            let choice = (lower..upper).find(|&i| {
                remaining[i] != 0
                    && (i == 0 || content[i] - remaining[i] < content[i - 1] - remaining[i - 1])
            });
            if let Some(i) = choice {
                word[depth] = i + 1;
                remaining[i] -= 1;
                depth += 1;
                continue;
            }
            word[depth] = 0;
        } else {
            count += 1;
        }
        if depth == 0 {
            return Ok(count);
        }
        depth -= 1;
    }
}
