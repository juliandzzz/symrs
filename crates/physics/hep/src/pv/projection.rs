use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_traits::Signed;
use symrs_algebra::{RationalFunction, RationalFunctionMatrix, RationalFunctionMatrixError};
use symrs_core::{Expr, ExprView, Symbol, substitute};

use crate::index::Index;
use crate::kinematics::{Momentum, dot};
use crate::tensor::{TensorExpr, TensorTerm};

use super::{TensorReductionError, metric_factor, pairings, pairs, tensor_sum, visit_subsets};

pub(super) struct Projection<'a> {
    external: &'a [Momentum],
    inverse_gram: Vec<Expr>,
    transverse_dimension: Expr,
}

impl<'a> Projection<'a> {
    pub(super) fn new(
        external: &'a [Momentum],
        inverse_gram: Vec<Expr>,
        transverse_dimension: Expr,
    ) -> Self {
        Self {
            external,
            inverse_gram,
            transverse_dimension,
        }
    }

    pub(super) fn moment(
        &self,
        slots: &[(&Momentum, &Index)],
    ) -> Result<TensorExpr, TensorReductionError> {
        if slots.is_empty() {
            return Ok(TensorExpr::one());
        }
        let rank = slots.len();
        let vacuum = self.external.is_empty();
        if vacuum && rank % 2 == 1 {
            return Ok(TensorExpr::zero());
        }
        let full_span = !vacuum && self.transverse_dimension == Expr::integer(0);
        let unique: BTreeSet<_> = slots.iter().map(|&(momentum, _)| momentum).collect();
        let longitudinal: BTreeMap<_, _> = unique
            .into_iter()
            .map(|momentum| (momentum, self.longitudinal(momentum)))
            .collect();
        let vectors: Vec<_> = slots
            .iter()
            .map(|&(momentum, index)| self.parallel_vector(index, &longitudinal[momentum]))
            .collect();
        let mut weights = BTreeMap::new();
        let mut terms = Vec::new();
        let min = if vacuum { rank } else { 0 };
        let max = if full_span { 0 } else { rank };
        for count in (min..=max).step_by(2) {
            visit_subsets(rank, count, |subset| {
                let parallel = vectors
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| subset.binary_search(i).is_err())
                    .fold(TensorExpr::one(), |product, (_, vector)| {
                        product.mul(vector)
                    });
                if count == 0 {
                    terms.push(parallel);
                    return Ok::<(), TensorReductionError>(());
                }
                let mut transverse = subset.to_vec();
                transverse.sort_unstable_by_key(|&i| (slots[i].0, i));
                let labels: Vec<_> = transverse.iter().map(|&i| slots[i].0).collect();
                let metric_weights = match weights.entry(labels) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let coefficients = transverse_weights(
                            entry.key(),
                            &self.transverse_dimension,
                            |left, right| self.transverse_dot(left, right, &longitudinal[left]),
                        )?;
                        entry.insert(coefficients)
                    }
                };
                for (pairing, coefficient) in metric_weights {
                    let term = pairs(pairing).fold(parallel.clone(), |product, (i, j)| {
                        let metric =
                            self.transverse_metric(slots[transverse[i]].1, slots[transverse[j]].1);
                        product.mul(&metric)
                    });
                    terms.push(term.scale(coefficient.clone()));
                }
                Ok(())
            })?;
        }
        Ok(tensor_sum(&terms))
    }

    fn longitudinal(&self, momentum: &Momentum) -> Vec<Expr> {
        let products: Vec<_> = self.external.iter().map(|p| dot(momentum, p)).collect();
        (0..products.len())
            .map(|i| {
                let start = i * products.len();
                let row = &self.inverse_gram[start..start + products.len()];
                Expr::add(
                    row.iter()
                        .zip(&products)
                        .map(|(g, qp)| Expr::mul([g.clone(), qp.clone()])),
                )
            })
            .collect()
    }

    fn parallel_vector(&self, index: &Index, coefficients: &[Expr]) -> TensorExpr {
        let terms: Vec<_> = self
            .external
            .iter()
            .zip(coefficients)
            .map(|(p, coefficient)| {
                TensorExpr::momentum(p.clone(), index.clone()).scale(coefficient.clone())
            })
            .collect();
        tensor_sum(&terms)
    }

    fn transverse_dot(&self, left: &Momentum, right: &Momentum, parallel: &[Expr]) -> Expr {
        Expr::add(
            std::iter::once(dot(left, right)).chain(
                self.external
                    .iter()
                    .zip(parallel)
                    .map(|(p, a)| Expr::mul([Expr::integer(-1), a.clone(), dot(p, right)])),
            ),
        )
    }

    fn transverse_metric(&self, left: &Index, right: &Index) -> TensorExpr {
        let metric = TensorExpr::from_term(TensorTerm::new(
            Expr::integer(1),
            vec![metric_factor(left, right)],
        ));
        let mut terms = vec![metric];
        for (i, p) in self.external.iter().enumerate() {
            let start = i * self.external.len();
            let row = &self.inverse_gram[start..start + self.external.len()];
            let vectors = self.parallel_vector(left, row);
            terms.push(
                vectors
                    .mul(&TensorExpr::momentum(p.clone(), right.clone()))
                    .scale(Expr::integer(-1)),
            );
        }
        tensor_sum(&terms)
    }
}

// Equal loop labels make pairings in the same slot-permutation orbit share
// a coefficient. Contracting a representative with each whole orbit gives
// the smaller exact Gram system, with one N per closed metric cycle.
fn transverse_weights(
    labels: &[&Momentum],
    dimension: &Expr,
    product: impl Fn(&Momentum, &Momentum) -> Expr,
) -> Result<Vec<(Vec<usize>, Expr)>, TensorReductionError> {
    let mut orbits = BTreeMap::<_, Vec<_>>::new();
    for pairing in pairings(labels.len()) {
        let mut signature: Vec<_> = pairs(&pairing)
            .map(|(i, j)| (labels[i], labels[j]))
            .collect();
        signature.sort_unstable();
        orbits.entry(signature).or_default().push(pairing);
    }
    let products: Vec<_> = orbits
        .keys()
        .map(|signature| Expr::mul(signature.iter().map(|&(left, right)| product(left, right))))
        .collect();
    let components: Vec<_> = orbits.into_values().collect();
    let coefficients = if let [only] = products.as_slice() {
        // One orbit has row sum N(N+2)...(N+2k-2), by isolating
        // the partner of the first slot in a complete contraction.
        let normalization = Expr::mul(
            (0..labels.len())
                .step_by(2)
                .map(|offset| Expr::add([dimension.clone(), Expr::integer(offset)])),
        );
        vec![Expr::mul([only.clone(), Expr::pow(normalization, -1)?])]
    } else {
        matching_coefficients(&components, &products, dimension)?
    };
    Ok(components
        .into_iter()
        .zip(coefficients)
        .filter(|(_, c)| *c != Expr::integer(0))
        .flat_map(|(orbit, coefficient)| {
            orbit
                .into_iter()
                .map(move |pairing| (pairing, coefficient.clone()))
        })
        .collect())
}

fn matching_coefficients(
    orbits: &[Vec<Vec<usize>>],
    products: &[Expr],
    dimension: &Expr,
) -> Result<Vec<Expr>, TensorReductionError> {
    let formal = Symbol::new("__pv_transverse_dimension");
    let (n, fixed_positive_integer) = match dimension.view() {
        ExprView::Rational(n) => (
            RationalFunction::from_rational(n.clone()),
            n.is_integer() && n.is_positive(),
        ),
        _ => (RationalFunction::variable(formal.clone()), false),
    };
    let max_cycles = orbits[0][0].len() / 2;
    let mut powers = vec![RationalFunction::one()];
    for i in 0..max_cycles {
        powers.push(powers[i].mul(&n)?);
    }
    let rows = orbits
        .iter()
        .map(|left| {
            orbits
                .iter()
                .map(|right| {
                    let mut multiplicities = vec![0; max_cycles + 1];
                    for pairing in right {
                        multiplicities[metric_cycles(&left[0], pairing)] += 1;
                    }
                    multiplicities
                        .into_iter()
                        .zip(&powers)
                        .filter(|&(count, _)| count != 0)
                        .try_fold(RationalFunction::zero(), |sum, (count, power)| {
                            sum.add(&power.mul(&RationalFunction::from_rational(
                                num_rational::BigRational::from_integer(count.into()),
                            ))?)
                        })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let system = RationalFunctionMatrix::from_rows(rows.clone())?;
    let (inverse, basis) = match system.inverse() {
        Ok(inverse) => (inverse, (0..orbits.len()).collect::<Vec<_>>()),
        Err(RationalFunctionMatrixError::Singular) if fixed_positive_integer => {
            // At small positive integer N the metric tensors may be dependent.
            // Keep a maximal independent principal system. The omitted equations
            // follow from the transverse Gram identities at that dimension.
            let basis = independent_orbits(rows.clone())?;
            let principal = RationalFunctionMatrix::from_rows(
                basis
                    .iter()
                    .map(|&i| basis.iter().map(|&j| rows[i][j].clone()).collect())
                    .collect(),
            )?;
            (principal.inverse()?, basis)
        }
        Err(error) => return Err(error.into()),
    };
    let replacement = HashMap::from([(Expr::symbol(formal.name()), dimension.clone())]);
    let mut coefficients = vec![Expr::integer(0); orbits.len()];
    for (row, &target) in basis.iter().enumerate() {
        let mut summands = Vec::new();
        for (column, &source) in basis.iter().enumerate() {
            let inverse_entry = inverse[(row, column)].to_expr()?;
            let coefficient = substitute(&inverse_entry, &replacement)?;
            summands.push(Expr::mul([coefficient, products[source].clone()]));
        }
        coefficients[target] = Expr::add(summands);
    }
    Ok(coefficients)
}

fn metric_cycles(left: &[usize], right: &[usize]) -> usize {
    let mut visited = vec![false; left.len()];
    let mut cycles = 0;
    for first in 0..left.len() {
        if visited[first] {
            continue;
        }
        cycles += 1;
        let mut i = first;
        while !visited[i] {
            visited[i] = true;
            visited[right[i]] = true;
            i = left[right[i]];
        }
    }
    cycles
}

fn independent_orbits(
    mut rows: Vec<Vec<RationalFunction>>,
) -> Result<Vec<usize>, TensorReductionError> {
    let mut basis = Vec::new();
    for i in 0..rows.len() {
        let pivot = rows[i][i].clone();
        if pivot.is_zero() {
            continue;
        }
        basis.push(i);
        for j in i + 1..rows.len() {
            let multiplier = rows[j][i].div(&pivot)?;
            for k in i + 1..rows.len() {
                rows[j][k] = rows[j][k].sub(&multiplier.mul(&rows[i][k])?)?;
            }
        }
    }
    Ok(basis)
}
