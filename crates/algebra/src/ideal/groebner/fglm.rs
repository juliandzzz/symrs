//! Exact FGLM: find lexicographic dependencies in the grevlex quotient.

use std::{
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::packed::{BasisRow, ScaledRow, check_term_count, record_bits, record_step};
use super::{
    GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats, MonomialOrder,
    canonical_support, record_basis_growth, resource_error,
};
use crate::{Monomial, PackedMonomial, Polynomial, PolynomialError, Symbol};

type Vector = BTreeMap<PackedMonomial, BigRational>;

type Predecessor = Option<(usize, Rc<Vector>)>;

enum Visit {
    Dependent(Vector),
    Independent(Rc<Vector>),
}

pub(super) fn convert(
    grevlex_basis: &[Polynomial],
    variables: &[Symbol],
    limits: &GroebnerLimits,
) -> Result<Option<Vec<Polynomial>>, GroebnerBasisError> {
    if grevlex_basis == [Polynomial::one()] {
        return Ok(Some(vec![Polynomial::one()]));
    }
    let reducers: Vec<_> = grevlex_basis
        .iter()
        .map(|p| {
            ScaledRow::from_polynomial(p, variables, MonomialOrder::Grevlex)
                .into_basis()
                .expect("nonzero basis row")
        })
        .collect();
    let heads: Vec<_> = reducers.iter().map(|row| row.leading_monomial()).collect();
    let Some(axis_degrees) = finite_axis_degrees(&heads, variables.len()) else {
        return Ok(None);
    };
    // Each axis contributes this many independent standard monomials even
    // before counting mixed terms. Reject a quotient that cannot fit the budget.
    let dimension_lower_bound = axis_degrees
        .iter()
        .fold(1_u64, |n, &d| n + u64::from(d - 1));
    if dimension_lower_bound > u64::try_from(limits.max_reduction_steps).unwrap_or(u64::MAX) {
        return Err(resource_error(
            GroebnerResource::ReductionSteps,
            limits.max_reduction_steps,
        ));
    }

    let mut exponents = vec![0; variables.len()];
    let directions: Vec<_> = (0..variables.len())
        .map(|index| {
            exponents[index] = 1;
            let monomial = PackedMonomial::new(&exponents);
            exponents[index] = 0;
            monomial
        })
        .collect();
    let mut pending = BTreeMap::from([(PackedMonomial::zero(variables.len()), None)]);
    let mut quotient = Quotient::new(limits, reducers, &directions);
    let mut leading = Vec::new();
    let mut polynomials = Vec::new();
    while let Some((monomial, predecessor)) = pending.pop_first() {
        if leading
            .iter()
            .any(|head| monomial.div_exact(head).is_some())
        {
            continue;
        }
        match quotient.visit(monomial.clone(), predecessor)? {
            Visit::Dependent(relation) => {
                // Earlier independent monomials are lex-smaller and standard. Every
                // dependence is exact in Q[x]/I, and the discovered border covers
                // every monomial outside the lex staircase. Thus these monic
                // relations are exactly the reduced lex basis (FGLM).
                leading.push(monomial);
                let polynomial = Polynomial {
                    variables: variables.to_vec(),
                    terms: relation
                        .into_iter()
                        .map(|(m, c)| (Monomial(m.exponents().collect()), c))
                        .collect(),
                };
                polynomials.push(canonical_support(polynomial));
            }
            Visit::Independent(coordinates) => {
                for (axis, variable) in directions.iter().enumerate() {
                    let next = monomial
                        .mul(variable)
                        .ok_or(PolynomialError::ExponentOverflow)?;
                    pending
                        .entry(next)
                        .or_insert_with(|| Some((axis, Rc::clone(&coordinates))));
                }
            }
        }
    }
    Ok(Some(polynomials))
}

struct Quotient<'a> {
    limits: &'a GroebnerLimits,
    stats: GroebnerStats,
    terms: usize,
    reducers: Vec<BasisRow>,
    directions: &'a [PackedMonomial],
    columns: Vec<HashMap<PackedMonomial, Vector>>,
    pivots: BTreeMap<PackedMonomial, Pivot>,
}

struct Pivot {
    coordinates: Vector,
    expression: Vector,
}

impl<'a> Quotient<'a> {
    fn new(
        limits: &'a GroebnerLimits,
        reducers: Vec<BasisRow>,
        directions: &'a [PackedMonomial],
    ) -> Self {
        Self {
            limits,
            stats: GroebnerStats::default(),
            terms: 0,
            reducers,
            directions,
            columns: vec![HashMap::new(); directions.len()],
            pivots: BTreeMap::new(),
        }
    }

    fn visit(
        &mut self,
        monomial: PackedMonomial,
        predecessor: Predecessor,
    ) -> Result<Visit, GroebnerBasisError> {
        record_step(&mut self.stats, self.limits, false)?;
        let coordinates = match predecessor {
            Some((axis, previous)) => self.multiply_by_variable(axis, &previous)?,
            None => Vector::from([(monomial.clone(), BigRational::one())]),
        };
        if let Some(relation) = self.insert(monomial, coordinates.clone())? {
            Ok(Visit::Dependent(relation))
        } else {
            self.record_terms(coordinates.len())?;
            Ok(Visit::Independent(Rc::new(coordinates)))
        }
    }

    fn multiply_by_variable(
        &mut self,
        axis: usize,
        coordinates: &Vector,
    ) -> Result<Vector, GroebnerBasisError> {
        // Each cache entry is a column of the exact source multiplication
        // matrix: NF(x_i * s) for a source-standard monomial s. This avoids
        // reduction of increasingly high-degree lex powers from scratch.
        let mut product = Vector::new();
        for (standard, coefficient) in coordinates {
            if !self.columns[axis].contains_key(standard) {
                let monomial = standard
                    .mul(&self.directions[axis])
                    .ok_or(PolynomialError::ExponentOverflow)?;
                let column: Vector = ScaledRow::monomial(monomial, MonomialOrder::Grevlex)
                    .reduce(self.reducers.iter(), self.limits, &mut self.stats)?
                    .into_rational_terms()
                    .collect();
                self.record_terms(column.len().max(1))?;
                self.columns[axis].insert(standard.clone(), column);
            }
            record_step(&mut self.stats, self.limits, true)?;
            subtract_multiple(
                &mut product,
                &self.columns[axis][standard],
                &-coefficient,
                self.limits,
                &mut self.stats,
            )?;
        }
        Ok(product)
    }

    fn insert(
        &mut self,
        monomial: PackedMonomial,
        mut coordinates: Vector,
    ) -> Result<Option<Vector>, GroebnerBasisError> {
        let mut expression = Vector::from([(monomial, BigRational::one())]);
        while let Some((head, scalar)) = coordinates.first_key_value() {
            let head = head.clone();
            let scalar = scalar.clone();
            if let Some(pivot) = self.pivots.get(&head) {
                record_step(&mut self.stats, self.limits, true)?;
                subtract_multiple(
                    &mut coordinates,
                    &pivot.coordinates,
                    &scalar,
                    self.limits,
                    &mut self.stats,
                )?;
                subtract_multiple(
                    &mut expression,
                    &pivot.expression,
                    &scalar,
                    self.limits,
                    &mut self.stats,
                )?;
            } else {
                for coefficient in coordinates.values_mut().chain(expression.values_mut()) {
                    *coefficient /= &scalar;
                    record_bits(
                        coefficient.numer().bits().max(coefficient.denom().bits()),
                        self.limits,
                        &mut self.stats,
                    )?;
                }
                self.record_terms(coordinates.len().saturating_add(expression.len()))?;
                self.pivots.insert(
                    head,
                    Pivot {
                        coordinates,
                        expression,
                    },
                );
                return Ok(None);
            }
        }
        self.record_terms(expression.len())?;
        Ok(Some(expression))
    }

    fn record_terms(&mut self, added: usize) -> Result<(), GroebnerBasisError> {
        record_basis_growth(&mut self.terms, added, self.limits, &mut self.stats)
    }
}

fn subtract_multiple(
    destination: &mut Vector,
    source: &Vector,
    factor: &BigRational,
    limits: &GroebnerLimits,
    stats: &mut GroebnerStats,
) -> Result<(), GroebnerBasisError> {
    for (m, coefficient) in source {
        let product = coefficient * factor;
        let result = destination
            .remove(m)
            .map_or_else(|| -&product, |old| old - &product);
        if !result.is_zero() {
            record_bits(
                result.numer().bits().max(result.denom().bits()),
                limits,
                stats,
            )?;
            destination.insert(m.clone(), result);
        }
    }
    check_term_count(destination.len(), limits, stats)
}

fn finite_axis_degrees(heads: &[&PackedMonomial], arity: usize) -> Option<Vec<u32>> {
    let mut degrees = vec![None; arity];
    for head in heads {
        let mut support = head
            .exponents()
            .enumerate()
            .filter(|&(_, exponent)| exponent != 0);
        if let Some((axis, degree)) = support.next()
            && support.next().is_none()
        {
            let d = &mut degrees[axis];
            *d = Some(d.map_or(degree, |earlier: u32| earlier.min(degree)));
        }
    }
    degrees.into_iter().collect()
}
