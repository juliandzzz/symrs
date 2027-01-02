//! Cross-check against the classical mod-2 lambda algebra, not the free resolution.

use std::collections::BTreeSet;

use super::{AdamsRectangle, AdamsResolution, column_rank, rank, toggle};

type Word = Vec<usize>;

#[test]
fn sphere_ext_dimensions_agree_with_lambda_algebra_through_stem_twelve() {
    let sphere = AdamsResolution::sphere(AdamsRectangle::new(8, 20)).unwrap();
    for stem in 0..=12 {
        for s in 0..=8 {
            let row = words(s, stem);
            let incoming = if s > 0 {
                lambda_rank(&words(s - 1, stem + 1), &row)
            } else {
                0
            };
            let outgoing = if stem > 0 {
                lambda_rank(&row, &words(s + 1, stem - 1))
            } else {
                0
            };
            assert_eq!(
                rank(&sphere, s, (s + stem) as i32),
                row.len() - incoming - outgoing,
                "s={s}, stem={stem}"
            );
        }
    }
}

fn lambda_rank(source: &[Word], target: &[Word]) -> usize {
    column_rank(
        target.len(),
        source.iter().map(|word| {
            let mut image = Vec::new();
            for (position, &index) in word.iter().enumerate() {
                // d λ_i = ∑_{j>0} binom(i-j,j) λ_{i-j} λ_{j-1}.
                for j in 1..=index / 2 {
                    if odd_binomial(index - j, j) {
                        let expanded = [
                            &word[..position],
                            &[index - j, j - 1],
                            &word[position + 1..],
                        ]
                        .concat();
                        for term in reduce(expanded) {
                            toggle(
                                &mut image,
                                target.binary_search(&term).expect("admissible lambda word"),
                            );
                        }
                    }
                }
            }
            image
        }),
    )
}

fn words(length: usize, stem: usize) -> Vec<Word> {
    fn enumerate(
        mut length: usize,
        stem: usize,
        bound: usize,
        prefix: &mut Word,
        out: &mut Vec<Word>,
    ) {
        if length == 0 {
            if stem == 0 {
                out.push(prefix.clone());
            }
            return;
        }
        length -= 1;
        for index in 0..=stem.min(bound) {
            prefix.push(index);
            enumerate(length, stem - index, 2 * index, prefix, out);
            prefix.pop();
        }
    }
    let mut result = Vec::new();
    enumerate(length, stem, stem, &mut Vec::new(), &mut result);
    result
}

fn reduce(word: Word) -> BTreeSet<Word> {
    let Some(i) = word.windows(2).position(|pair| 2 * pair[0] < pair[1]) else {
        return BTreeSet::from([word]);
    };
    let a = word[i];
    let excess = word[i + 1] - (2 * a + 1);
    let mut result = BTreeSet::new();
    // λ_a λ_(2a+1+n) = ∑ binom(n-j-1,j) λ_(a+n-j) λ_(2a+1+j).
    for j in 0..excess {
        if odd_binomial(excess - j - 1, j) {
            let expanded = [&word[..i], &[a + excess - j, 2 * a + 1 + j], &word[i + 2..]].concat();
            for term in reduce(expanded) {
                if !result.remove(&term) {
                    result.insert(term);
                }
            }
        }
    }
    result
}

fn odd_binomial(n: usize, k: usize) -> bool {
    k & n == k
}
