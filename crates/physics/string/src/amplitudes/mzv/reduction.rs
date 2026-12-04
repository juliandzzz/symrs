use std::collections::BTreeMap;
use std::sync::LazyLock;

use super::{
    Mzv, MzvError, MzvGenerator, MzvPolynomial, double_shuffle, from_word, shuffle, stuffle,
    to_word,
};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

const MAX_ALL_DEPTHS: u32 = 8;
const MAX_DOUBLE: u32 = 10;
static REDUCTIONS: LazyLock<BTreeMap<Vec<u32>, MzvPolynomial>> = LazyLock::new(build_table);

impl Mzv {
    /// Reduces the value to fixed rational polynomial coordinates.
    ///
    /// All depths are supported through weight eight, depth two at weights nine
    /// and ten, depth one at odd weights through nine, and depth one at any
    /// positive even weight. The empty index reduces to `1`.
    ///
    /// # Errors
    /// Returns [`MzvError::UnsupportedReduction`] outside this range.
    pub fn reduce(&self) -> Result<MzvPolynomial, MzvError> {
        match self.indices() {
            [] => Ok(MzvPolynomial::one()),
            &[weight] if weight.is_multiple_of(2) => MzvPolynomial::even_zeta(weight),
            &[weight] if let Some(generator) = odd_zeta(weight) => {
                Ok(MzvPolynomial::generator(generator))
            }
            indices
                if self.weight() <= MAX_ALL_DEPTHS
                    || (self.weight() <= MAX_DOUBLE && indices.len() == 2) =>
            {
                Ok(REDUCTIONS[indices].clone())
            }
            indices => Err(MzvError::UnsupportedReduction {
                weight: self.weight(),
                depth: indices.len(),
            }),
        }
    }
}

fn build_table() -> BTreeMap<Vec<u32>, MzvPolynomial> {
    let mut by_weight = BTreeMap::from([(2, vec![vec![2]])]);
    for weight in 3..=MAX_DOUBLE {
        let indices = if weight <= MAX_ALL_DEPTHS {
            next_admissible(&by_weight[&(weight - 1)])
        } else {
            std::iter::once(vec![weight])
                .chain((1..weight - 1).map(|first| vec![first, weight - first]))
                .collect()
        };
        by_weight.insert(weight, indices);
    }

    let mut reductions = BTreeMap::new();
    for (&weight, indices) in &by_weight {
        let mut equations = Equations::new(indices);
        let previous = by_weight.get(&(weight - 1)).map(Vec::as_slice);
        add_linear_relations(&mut equations, weight, indices, previous);
        add_product_relations(&mut equations, weight, &by_weight, &reductions);
        reductions.extend(indices.iter().cloned().zip(equations.solve()));
    }
    reductions
}

fn next_admissible(previous: &[Vec<u32>]) -> Vec<Vec<u32>> {
    previous
        .iter()
        .flat_map(|indices| {
            let mut increased = indices.clone();
            increased[0] += 1;
            let prefixed = std::iter::once(1).chain(indices.iter().copied()).collect();
            [increased, prefixed]
        })
        .collect()
}

fn add_linear_relations(
    equations: &mut Equations<'_>,
    weight: u32,
    indices: &[Vec<u32>],
    previous: Option<&[Vec<u32>]>,
) {
    let single = if let Some(generator) = odd_zeta(weight) {
        MzvPolynomial::generator(generator)
    } else {
        MzvPolynomial::positive_even_zeta(weight)
    };
    equations.add([(vec![weight], BigInt::one())], single);
    if let Some((index, generator)) = match weight {
        8 => Some((vec![3, 5], MzvGenerator::Z35)),
        10 => Some((vec![3, 7], MzvGenerator::Z37)),
        _ => None,
    } {
        equations.add(
            [(index, BigInt::one())],
            MzvPolynomial::generator(generator),
        );
    }
    if weight <= MAX_ALL_DEPTHS {
        for index in indices {
            let mut dual = to_word(index);
            dual.reverse();
            for letter in &mut dual {
                *letter = !*letter;
            }
            equations.add(
                [
                    (index.clone(), BigInt::one()),
                    (from_word(&dual), -BigInt::one()),
                ],
                MzvPolynomial::zero(),
            );
        }
    }
    // The IKZ regularization operator fixes polynomials of degree at most one.
    // Hence the single trailing-one divergence cancels in this difference.
    for index in previous.into_iter().flatten() {
        if weight <= MAX_ALL_DEPTHS || index.len() == 1 {
            equations.add(double_shuffle(&[1], index), MzvPolynomial::zero());
        }
    }
}

fn add_product_relations(
    equations: &mut Equations<'_>,
    weight: u32,
    by_weight: &BTreeMap<u32, Vec<Vec<u32>>>,
    reductions: &BTreeMap<Vec<u32>, MzvPolynomial>,
) {
    for left_weight in 2..=weight / 2 {
        for a in &by_weight[&left_weight] {
            for b in &by_weight[&(weight - left_weight)] {
                if (weight > MAX_ALL_DEPTHS && (a.len() != 1 || b.len() != 1))
                    || (2 * left_weight == weight && a > b)
                {
                    continue;
                }
                let product = reductions[a].times(&reductions[b]);
                equations.add(shuffle(a, b), product.clone());
                equations.add(stuffle(a, b), product);
            }
        }
    }
}

fn odd_zeta(weight: u32) -> Option<MzvGenerator> {
    match weight {
        3 => Some(MzvGenerator::Z3),
        5 => Some(MzvGenerator::Z5),
        7 => Some(MzvGenerator::Z7),
        9 => Some(MzvGenerator::Z9),
        _ => None,
    }
}

struct Equations<'a> {
    columns: BTreeMap<&'a [u32], usize>,
    pivots: Vec<Option<Equation>>,
}

struct Equation {
    lhs: Vec<BigRational>,
    rhs: MzvPolynomial,
}

impl<'a> Equations<'a> {
    fn new(indices: &'a [Vec<u32>]) -> Self {
        Self {
            columns: indices
                .iter()
                .enumerate()
                .map(|(i, index)| (index.as_slice(), i))
                .collect(),
            pivots: (0..indices.len()).map(|_| None).collect(),
        }
    }

    fn add(&mut self, terms: impl IntoIterator<Item = (Vec<u32>, BigInt)>, mut rhs: MzvPolynomial) {
        let mut lhs = vec![BigRational::zero(); self.pivots.len()];
        for (index, coefficient) in terms {
            lhs[self.columns[index.as_slice()]] += coefficient;
        }
        for (col, pivot) in self.pivots.iter_mut().enumerate() {
            if lhs[col].is_zero() {
                continue;
            }
            if let Some(row) = pivot {
                let scale = -&lhs[col];
                for (value, coefficient) in lhs[col..].iter_mut().zip(&row.lhs[col..]) {
                    *value += &scale * coefficient;
                }
                rhs.add_scaled(&row.rhs, &scale);
            } else {
                let scale = lhs[col].recip();
                for value in &mut lhs[col..] {
                    *value *= &scale;
                }
                *pivot = Some(Equation {
                    lhs,
                    rhs: rhs.scaled(&scale),
                });
                return;
            }
        }
        assert!(rhs.terms().is_empty(), "inconsistent MZV relations");
    }

    fn solve(self) -> Vec<MzvPolynomial> {
        let mut solved = vec![MzvPolynomial::zero(); self.pivots.len()];
        for (col, pivot) in self.pivots.into_iter().enumerate().rev() {
            let Equation { lhs, mut rhs } = pivot.expect("MZV relations have full rank");
            for (coefficient, higher) in lhs.into_iter().zip(&solved).skip(col + 1) {
                rhs.add_scaled(higher, &(-coefficient));
            }
            solved[col] = rhs;
        }
        solved
    }
}
