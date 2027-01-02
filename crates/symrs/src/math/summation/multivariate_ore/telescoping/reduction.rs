//! BCCL cyclic vectors and reduction-based telescoping (arXiv:1805.03445).

use std::collections::{BTreeMap, VecDeque};

use num_bigint::BigInt;
use num_rational::BigRational;

use super::super::OreAction;
use super::hermite::{Hermite, Residue};
use super::{
    Budget, Error, LeftGroebnerBasis, OreLimits, OrePolynomial, ReductionSearch, Result, Space,
    Telescoper,
};
use crate::RationalFunction as Rat;

/// Normal form `input = D_x primitive + remainder` modulo the supplied ideal.
/// The remainder is zero exactly for total derivatives in the quotient.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HermiteReduction {
    pub primitive: OrePolynomial,
    pub remainder: OrePolynomial,
}

/// Generalized Hermite reduction in a rational D-finite quotient.
/// `operator` selects the ordinary derivative to reduce modulo. The two output
/// operators are checked against `input` by exact left reduction.
pub fn hermite_reduce(
    ideal: &LeftGroebnerBasis,
    operator: usize,
    input: &OrePolynomial,
    limits: OreLimits,
) -> Result<HermiteReduction> {
    ideal.telescoping_setup(&[operator], [])?;
    if !matches!(ideal.action(operator), OreAction::Differential(_)) {
        return Err(Error::InvalidElimination);
    }
    let mut budget = Budget::new(limits);
    let normal = ideal.normal_form(input, limits)?;
    let standard = ideal
        .standard_with_budget(&mut budget)?
        .ok_or(Error::InfiniteRank)?;
    if normal.is_zero() {
        return Ok(HermiteReduction {
            primitive: OrePolynomial::default(),
            remainder: normal,
        });
    }
    let mut cyclic = Cyclic::new(ideal, operator, &standard, usize::MAX, &mut budget)?;
    let (result, _) = cyclic.reduce(&normal, &mut budget)?;
    let image = ideal.act(operator, &result.primitive, &mut budget)?;
    if image.add(&result.remainder)? != normal {
        return Err(Error::VerificationFailed);
    }
    Ok(result)
}

impl ReductionSearch<'_> {
    pub(super) fn differential(&self, budget: &mut Budget) -> Result<Option<Telescoper>> {
        let mut cyclic = Cyclic::new(
            self.ideal,
            self.internal,
            self.standard,
            self.limits.matrix_entries,
            budget,
        )?;
        let mut span = Space::new(self.limits.matrix_entries);
        let mut nodes: Vec<Node> = Vec::new();
        let mut pending = VecDeque::from([(0u32, None::<(usize, usize)>)]);
        while let Some((degree, edge)) = pending.pop_front() {
            budget.step()?;
            let (powers, input) = if let Some((parent, action)) = edge {
                let mut m = nodes[parent].powers.clone();
                let index = self.external[action];
                m[index] += 1;
                (
                    m,
                    self.ideal
                        .act(index, &nodes[parent].value.remainder, budget)?,
                )
            } else {
                let zero = vec![0; self.standard[0].len()];
                (zero.clone(), OrePolynomial::monomial(zero, Rat::one()))
            };
            let (value, residues) = cyclic.reduce(&input, budget)?;
            let node = nodes.len();
            nodes.push(Node {
                powers,
                edge,
                value,
            });
            if let Some(relation) = span.insert(residues)? {
                return self.certificate(nodes, relation, budget).map(Some);
            }
            if degree < self.limits.order {
                // Nondecreasing extensions enumerate each commutative monomial once.
                for action in edge.map_or(0, |(_, i)| i)..self.external.len() {
                    budget.step()?;
                    pending.push_back((degree + 1, Some((node, action))));
                }
            }
        }
        Ok(None)
    }

    fn certificate(
        &self,
        nodes: Vec<Node>,
        mut relation: BTreeMap<usize, Rat>,
        budget: &mut Budget,
    ) -> Result<Telescoper> {
        // Each node stores just the local primitive. Replay G_i = T_i G_parent + Q_i
        // once, and only on the ancestry of nonzero terms of the final relation.
        let last = nodes.len() - 1;
        let mut needed = vec![false; nodes.len()];
        for i in (0..nodes.len()).rev() {
            budget.step()?;
            needed[i] |= i == last || relation.contains_key(&i);
            if needed[i]
                && let Some((parent, _)) = nodes[i].edge
            {
                needed[parent] = true;
            }
        }
        let mut operator = OrePolynomial::default();
        let mut primitive = OrePolynomial::default();
        let mut replay = BTreeMap::new();
        for (i, node) in nodes.into_iter().enumerate() {
            if !needed[i] {
                continue;
            }
            budget.step()?;
            let mut flux = node.value.primitive;
            if let Some((parent, action)) = node.edge {
                flux = flux.add(&self.ideal.act(
                    self.external[action],
                    &replay[&parent],
                    budget,
                )?)?;
            }
            let weight = if i == last {
                Some(Rat::one())
            } else {
                relation.remove(&i).map(|w| w.neg())
            };
            if let Some(w) = weight {
                operator.insert(node.powers, w.clone().into())?;
                primitive = primitive.add(&flux.scale(w)?)?;
            }
            replay.insert(i, flux);
        }
        self.verified(operator, primitive)
    }
}

struct Node {
    powers: Vec<u32>,
    edge: Option<(usize, usize)>,
    value: HermiteReduction,
}

struct Cyclic {
    orbit: Vec<OrePolynomial>,
    span: Space<Vec<u32>>,
    hermite: Hermite,
}

impl Cyclic {
    fn new(
        ideal: &LeftGroebnerBasis,
        op: usize,
        standard: &[Vec<u32>],
        entries: usize,
        budget: &mut Budget,
    ) -> Result<Self> {
        let x = ideal.action(op).variable();
        let one = OrePolynomial::monomial(vec![0; standard[0].len()], Rat::one());
        if let Some(basis) = Self::trial(ideal, op, one, standard.len(), entries, budget)? {
            return Ok(basis);
        }
        // Katz vector v(X): (D + d/dX)^j v(0) = e_j. Its Wronskian is
        // nonzero at X = 0, hence v(x-c) is cyclic for all but finitely many c.
        let mut jets = vec![OrePolynomial::default(); standard.len()];
        let mut factorial = BigInt::from(1);
        for (i, exponent) in standard.iter().enumerate() {
            budget.step()?;
            let mut term = OrePolynomial::monomial(
                exponent.clone(),
                Rat::from_rational(BigRational::new(1.into(), factorial.clone())),
            );
            jets[i] = jets[i].add(&term)?;
            for (j, jet) in jets.iter_mut().skip(i + 1).enumerate() {
                let scale = BigRational::new((-1).into(), (j + 1).into());
                term = ideal
                    .act(op, &term, budget)?
                    .scale(Rat::from_rational(scale))?;
                *jet = jet.add(&term)?;
            }
            factorial *= i + 1;
        }
        let mut shift = Rat::variable(x.clone());
        loop {
            let mut vector = OrePolynomial::default();
            for jet in jets.iter().rev() {
                budget.step()?;
                vector = vector.scale(&shift)?.add(jet)?;
            }
            if let Some(basis) = Self::trial(ideal, op, vector, standard.len(), entries, budget)? {
                return Ok(basis);
            }
            shift = shift.sub(&Rat::one())?;
        }
    }

    fn trial(
        ideal: &LeftGroebnerBasis,
        op: usize,
        mut term: OrePolynomial,
        rank: usize,
        entries: usize,
        budget: &mut Budget,
    ) -> Result<Option<Self>> {
        let mut span = Space::new(entries);
        let mut orbit = Vec::new();
        loop {
            budget.step()?;
            if let Some(relation) = span.insert(coordinates(&term)?)? {
                if orbit.len() != rank {
                    return Ok(None);
                }
                let mut coefficients = vec![Rat::zero(); rank + 1];
                coefficients[rank] = Rat::one();
                for (i, c) in relation {
                    coefficients[i] = c.neg();
                }
                let x = ideal.action(op).variable().clone();
                let hermite = Hermite::new(x, coefficients, entries, budget)?;
                return Ok(Some(Self {
                    orbit,
                    span,
                    hermite,
                }));
            }
            let next = ideal.act(op, &term, budget)?;
            orbit.push(term);
            term = next;
        }
    }

    fn reduce(
        &mut self,
        input: &OrePolynomial,
        budget: &mut Budget,
    ) -> Result<(HermiteReduction, Residue)> {
        let mut coefficients = self.span.coordinates(coordinates(input)?)?;
        let mut scalar = Rat::zero();
        let mut primitive = OrePolynomial::default();
        // Integration by parts in the cyclic basis: a D^j γ = D(a D^(j−1) γ) − a' D^(j−1) γ.
        while let Some((j, c)) = coefficients.pop_last() {
            budget.step()?;
            if j == 0 {
                scalar = c;
                break;
            }
            primitive = primitive.add(&self.orbit[j - 1].scale(&c)?)?;
            let lower = coefficients.entry(j - 1).or_default();
            *lower = self.hermite.integrate_by_parts(&c, lower)?;
        }
        let (residues, correction) = self.hermite.reduce(scalar, budget)?;
        for (v, c) in self.orbit.iter().zip(correction) {
            if !c.is_zero() {
                primitive = primitive.sub(&v.scale(c)?)?;
            }
        }
        let remainder = self.orbit[0].scale(self.hermite.value(&residues, budget)?)?;
        Ok((
            HermiteReduction {
                primitive,
                remainder,
            },
            residues,
        ))
    }
}

fn coordinates(p: &OrePolynomial) -> Result<BTreeMap<Vec<u32>, Rat>> {
    p.terms()
        .map(|(m, c)| {
            Ok((
                m.to_vec(),
                c.as_rational_function().ok_or(Error::InvalidRing)?.clone(),
            ))
        })
        .collect()
}
