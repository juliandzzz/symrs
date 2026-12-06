pub(super) fn contains(outer: &[usize], inner: &[usize]) -> bool {
    inner.len() <= outer.len() && inner.iter().zip(outer).all(|(small, large)| small <= large)
}

pub(super) fn lattice_count(outer: &[usize], inner: &[usize], content: &[usize]) -> u64 {
    if !contains(outer, inner) || !contains(outer, content) {
        return 0;
    }
    let cells: Vec<_> = outer
        .iter()
        .enumerate()
        .flat_map(|(row, &width)| {
            let start = inner.get(row).copied().unwrap_or(0);
            (start..width).rev().map(move |column| (row, column))
        })
        .collect();
    let mut entries: Vec<_> = outer.iter().map(|&width| vec![0; width]).collect();
    let mut remaining = content.to_vec();
    count_reading_words(&cells, &mut entries, content, &mut remaining)
}

fn count_reading_words(
    cells: &[(usize, usize)],
    entries: &mut [Vec<usize>],
    content: &[usize],
    remaining: &mut [usize],
) -> u64 {
    let Some((&(row, column), rest)) = cells.split_first() else {
        return 1;
    };
    let above = if row == 0 {
        0
    } else {
        entries[row - 1][column]
    };
    let right = entries[row]
        .get(column + 1)
        .copied()
        .unwrap_or(content.len());
    let mut count = 0;
    for value in above + 1..=right {
        let index = value - 1;
        if remaining[index] == 0 {
            continue;
        }
        if index != 0
            && content[index] - remaining[index] == content[index - 1] - remaining[index - 1]
        {
            continue;
        }
        entries[row][column] = value;
        remaining[index] -= 1;
        count += count_reading_words(rest, entries, content, remaining);
        remaining[index] += 1;
    }
    count
}
