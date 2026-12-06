//! Exact tensor data and a determinant-space reference implementation for chemistry tests.

use super::{BigRational, Reference, Rhf, So, TensorEquation, TensorInput, V, Zero, ratio};
use TensorInput::*;

pub(super) fn evaluate(
    equation: &TensorEquation,
    output: &[usize],
    n: usize,
    reference: Reference,
) -> BigRational {
    let extent = if reference == So { 2 * n } else { n };
    equation
        .terms
        .iter()
        .map(|term| {
            (0..extent.pow(u32::try_from(term.dummy_spaces.len()).unwrap()))
                .map(|mut assignment| {
                    let mut indices = output.to_vec();
                    for &space in &term.dummy_spaces {
                        let index = assignment % extent + if space == V { extent } else { 0 };
                        indices.push(index);
                        assignment /= extent;
                    }
                    term.factors
                        .iter()
                        .fold(term.coefficient.clone(), |value, factor| {
                            value
                                * entry(
                                    factor.tensor,
                                    &factor
                                        .axes
                                        .iter()
                                        .map(|&axis| indices[axis])
                                        .collect::<Vec<_>>(),
                                    reference,
                                )
                        })
                })
                .sum::<BigRational>()
        })
        .sum()
}

fn entry(tensor: TensorInput, indices: &[usize], reference: Reference) -> BigRational {
    match (tensor, indices) {
        (Fock | Singles, &[p, q]) => {
            let one_body = if tensor == Fock {
                spatial_fock
            } else {
                spatial_t1
            };
            match reference {
                So if p % 2 == q % 2 => one_body(p / 2, q / 2),
                So => BigRational::zero(),
                Rhf => one_body(p, q),
            }
        }
        (SpinInteraction, &[p, q, r, s]) => spin_antisym(&spatial_integral, [p, q, r, s]),
        (SpinDoubles, &[p, q, r, s]) => spin_antisym(&spatial_t2, [p, q, r, s]),
        (SpatialInteraction, &[p, q, r, s]) => spatial_integral([p, q, r, s]),
        (SpatialDoubles, &[p, q, r, s]) => spatial_t2([p, q, r, s]),
        (InverseGap, &[a, b, i, j]) => match reference {
            So => gap([a / 2, b / 2, i / 2, j / 2]),
            Rhf => gap([a, b, i, j]),
        },
        (Kronecker, &[i, j]) => ratio(i64::from(i == j), 1),
        _ => unreachable!(),
    }
}

fn spin_antisym(
    spatial: &impl Fn([usize; 4]) -> BigRational,
    [p, q, r, s]: [usize; 4],
) -> BigRational {
    let direct = if p % 2 == r % 2 && q % 2 == s % 2 {
        spatial([p / 2, q / 2, r / 2, s / 2])
    } else {
        BigRational::zero()
    };
    let exchange = if p % 2 == s % 2 && q % 2 == r % 2 {
        spatial([p / 2, q / 2, s / 2, r / 2])
    } else {
        BigRational::zero()
    };
    direct - exchange
}

fn spatial_fock(p: usize, q: usize) -> BigRational {
    ratio(i64::try_from((p + 2) * (q + 2)).unwrap() - 3, 5)
}

fn spatial_t1(p: usize, q: usize) -> BigRational {
    ratio(i64::try_from(p + 2 * q + 1).unwrap(), 7)
}

fn spatial_t2([p, q, r, s]: [usize; 4]) -> BigRational {
    ratio(
        i64::try_from((p + 2 * r + 1) * (q + 2 * s + 1)).unwrap() + 1,
        11,
    )
}

pub(super) fn spatial_integral([p, q, r, s]: [usize; 4]) -> BigRational {
    let pair = |i: usize, j: usize| (i.min(j) + 1) * (i.max(j) + 2);
    ratio(
        i64::try_from((pair(p, r) * pair(q, s) + pair(p, r) + pair(q, s)) % 13).unwrap() - 4,
        9,
    )
}

pub(super) fn gap([a, b, i, j]: [usize; 4]) -> BigRational {
    ratio(
        1,
        i64::try_from(i + j).unwrap() - i64::try_from(a + b).unwrap(),
    )
}

type Operator = Vec<OperatorTerm>;
type OperatorTerm = (BigRational, Vec<(usize, bool)>);

pub(super) fn concrete_h_t() -> (Operator, Operator) {
    let v = |p, q, r, s| entry(SpinInteraction, &[p, q, r, s], So);
    let f = |p, q| entry(Fock, &[p, q], So);
    let reference = (0..2)
        .map(|p| f(p, p) - (0..2).map(|q| v(p, q, p, q)).sum::<BigRational>() * ratio(1, 2))
        .sum::<BigRational>();
    let mut h = vec![(-reference, vec![])];
    let mut t = Vec::new();
    for p in 0..4 {
        for q in 0..4 {
            h.push((
                f(p, q) - (0..2).map(|i| v(p, i, q, i)).sum::<BigRational>(),
                vec![(p, true), (q, false)],
            ));
            if p >= 2 && q < 2 {
                t.push((entry(Singles, &[p, q], So), vec![(p, true), (q, false)]));
            }
            for r in 0..4 {
                for s in 0..4 {
                    let word = vec![(p, true), (q, true), (s, false), (r, false)];
                    h.push((v(p, q, r, s) * ratio(1, 4), word.clone()));
                    if p >= 2 && q >= 2 && r < 2 && s < 2 {
                        t.push((entry(SpinDoubles, &[p, q, r, s], So) * ratio(1, 4), word));
                    }
                }
            }
        }
    }
    (h, t)
}

pub(super) fn exp_t(t: &Operator, state: &[BigRational], sign: i64) -> Vec<BigRational> {
    let t1 = apply(t, state);
    let t2 = apply(t, &t1);
    state
        .iter()
        .zip(t1)
        .zip(t2)
        .map(|((v, first), second)| v + first * ratio(sign, 1) + second * ratio(1, 2))
        .collect()
}

pub(super) fn apply(operator: &[OperatorTerm], state: &[BigRational]) -> Vec<BigRational> {
    let mut result = vec![BigRational::zero(); state.len()];
    for (coefficient, word) in operator
        .iter()
        .filter(|(coefficient, _)| !coefficient.is_zero())
    {
        for (determinant, amplitude) in state
            .iter()
            .enumerate()
            .filter(|(_, amplitude)| !amplitude.is_zero())
        {
            if let Some((destination, sign)) = apply_word(word, determinant) {
                result[destination] += coefficient * amplitude * ratio(sign, 1);
            }
        }
    }
    result
}

fn apply_word(word: &[(usize, bool)], mut determinant: usize) -> Option<(usize, i64)> {
    let mut sign = 1;
    for &(orbital, creation) in word.iter().rev() {
        let bit = 1 << orbital;
        if (determinant & bit != 0) == creation {
            return None;
        }
        if (determinant & (bit - 1)).count_ones() % 2 == 1 {
            sign = -sign;
        }
        determinant ^= bit;
    }
    Some((determinant, sign))
}

pub(super) fn dot(left: &[BigRational], right: &[BigRational]) -> BigRational {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}
