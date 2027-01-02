//! Creative telescoping in a finite-rank quotient.

mod discrete;
mod hermite;
mod reduction;

pub use reduction::{HermiteReduction, hermite_reduce};

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use symrs_algebra::extension::AlgebraicExtension;
use symrs_algebra::{
    RationalFunctionField,
    linear::{
        exact_field::FieldError,
        online_basis::{OnlineBasis, PivotDirection},
    },
};

use crate::math::{RationalFunctionMatrix, structures::algebraic_field::AlgebraicScalarField};
use crate::{Expr, Polynomial, RationalFunction, Symbol};

use super::{Budget, Error, LeftGroebnerBasis, OreLimits, OrePolynomial, Result};

/// An integrated/summed operator and the common denominator for its certificate
/// coefficients. A denominator can include both internal and external variables.
/// Without a prescribed certificate space, one-variable reductions determine
/// their own poles. The coupled search can infer trial denominators from the action.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Elimination {
    operator: usize,
    denominator: Option<Polynomial>,
}

impl Elimination {
    pub fn new(operator: usize) -> Self {
        Self {
            operator,
            denominator: None,
        }
    }

    #[must_use]
    pub fn with_denominator(mut self, denominator: Polynomial) -> Self {
        self.denominator = Some(denominator);
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TelescopingLimits {
    ore: OreLimits,
    order: u32,
    numerator_degree: u32,
    matrix_entries: usize,
    denominator_trials: usize,
}

impl Default for TelescopingLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TelescopingLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            ore: OreLimits::unbounded(),
            order: u32::MAX,
            numerator_degree: u32::MAX,
            matrix_entries: usize::MAX,
            denominator_trials: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_ore(mut self, ore: OreLimits) -> Self {
        self.ore = ore;
        self
    }

    #[must_use]
    pub const fn with_order(mut self, order: u32) -> Self {
        self.order = order;
        self
    }

    #[must_use]
    pub const fn with_numerator_degree(mut self, degree: u32) -> Self {
        self.numerator_degree = degree;
        self
    }

    #[must_use]
    pub const fn with_matrix_entries(mut self, entries: usize) -> Self {
        self.matrix_entries = entries;
        self
    }

    /// Number of automatically inferred denominator trials, excluding 1.
    #[must_use]
    pub const fn with_denominator_trials(mut self, count: usize) -> Self {
        self.denominator_trials = count;
        self
    }
}

/// A formal identity `P - sum Delta_j Q_j in I`. Applying it to a definite
/// integral or sum requires separate justification of domain and boundary terms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Telescoper {
    operator: OrePolynomial,
    delta_parts: Vec<(usize, OrePolynomial)>,
}

impl Telescoper {
    pub const fn operator(&self) -> &OrePolynomial {
        &self.operator
    }

    /// Each pair identifies the generator of `Delta_j` and its certificate `Q_j`.
    pub fn delta_parts(&self) -> &[(usize, OrePolynomial)] {
        &self.delta_parts
    }

    /// Rebuild the operator identity using ordinary Ore multiplication and
    /// exact left reduction, without using the ansatz or its linear system.
    pub fn verify(&self, ideal: &LeftGroebnerBasis, limits: OreLimits) -> Result<bool> {
        ideal.verify_telescoper(&self.operator, &self.delta_parts, limits)
    }
}

/// Find a formal telescoper, verified by ordinary Ore left reduction.
/// For one differential elimination over rational functions, reduce the
/// external orbit modulo total derivatives. For a rank-one shift pair,
/// reduce polynomial shells modulo differences. Explicit certificate spaces,
/// simultaneous eliminations and other actions use the coupled quotient ansatz.
/// `None` concerns only the space searched; it does not assert nonexistence.
pub fn creative_telescoping(
    ideal: &LeftGroebnerBasis,
    elimination: &[Elimination],
    limits: TelescopingLimits,
) -> Result<Option<Telescoper>> {
    let selected = elimination
        .iter()
        .map(|part| part.operator)
        .collect::<Vec<_>>();
    let (width, internal, external) = ideal.telescoping_setup(
        &selected,
        elimination
            .iter()
            .filter_map(|part| part.denominator.as_ref()),
    )?;
    let mut budget = Budget::new(limits.ore);
    let standard = ideal
        .standard_with_budget(&mut budget)?
        .ok_or(Error::InfiniteRank)?;
    if let [part] = elimination
        && !standard.is_empty()
        && ideal.over_rationals()
    {
        let search = ReductionSearch {
            ideal,
            standard: &standard,
            external: &external,
            internal: part.operator,
            limits,
        };
        let automatic = part.denominator.is_none()
            && limits.numerator_degree == u32::MAX
            && limits.denominator_trials == usize::MAX;
        match ideal.action(part.operator) {
            super::OreAction::Differential(_) if automatic => {
                return search.differential(&mut budget);
            }
            super::OreAction::Shift(_) if standard.len() == 1 => {
                if let Some(cert) = search.short_shift(part.denominator.as_ref(), &mut budget)? {
                    return Ok(Some(cert));
                }
                if automatic && external.len() <= 1 {
                    return search.discrete(&mut budget);
                }
            }
            _ => {}
        }
    }
    // Search nested finite ansatz spaces. An unbounded search must not
    // materialize every representable monomial before trying small certificates.
    let mut radius = 0u32;
    loop {
        let order = limits.order.min(radius);
        let degree = limits.numerator_degree.min(radius);
        let telescoper =
            bounded_powers(width, &external, order, limits.matrix_entries, &mut budget)?
                .into_iter()
                .map(|m| {
                    let term = OrePolynomial::monomial(m, RationalFunction::one());
                    let reduction = ideal.reduce(term.clone(), &mut budget)?;
                    Ok((term, reduction))
                })
                .collect::<Result<_>>()?;
        let search = Ansatze {
            ideal,
            selected: &selected,
            internal: &internal,
            standard: &standard,
            telescoper,
            limits: limits.with_numerator_degree(degree),
        };
        if let Some(certificate) = search.find(elimination, &mut budget)? {
            if !certificate.verify(ideal, limits.ore)? {
                return Err(Error::VerificationFailed);
            }
            return Ok(Some(certificate));
        }
        if order == limits.order && degree == limits.numerator_degree {
            return Ok(None);
        }
        radius += 1;
    }
}

struct ReductionSearch<'a> {
    ideal: &'a LeftGroebnerBasis,
    standard: &'a [Vec<u32>],
    external: &'a [usize],
    internal: usize,
    limits: TelescopingLimits,
}

impl ReductionSearch<'_> {
    fn verified(&self, operator: OrePolynomial, primitive: OrePolynomial) -> Result<Telescoper> {
        let cert = Telescoper {
            operator,
            delta_parts: vec![(self.internal, primitive)],
        };
        if !cert.verify(self.ideal, self.limits.ore)? {
            return Err(Error::VerificationFailed);
        }
        Ok(cert)
    }
}

impl From<FieldError<crate::math::RationalFunctionError>> for Error {
    fn from(error: FieldError<crate::math::RationalFunctionError>) -> Self {
        Self::Matrix(error.into())
    }
}

fn integer(n: impl Into<BigInt>) -> RationalFunction {
    RationalFunction::from_rational(num_rational::BigRational::from_integer(n.into()))
}

/// Limit sparse pivot storage including its triangular witness log, not
/// the potentially huge maximum degree of a nonzero coordinate.
struct Space<K> {
    basis: OnlineBasis<RationalFunction, RationalFunctionField, K>,
    remaining: usize,
}

impl<K: Ord + Clone> Space<K> {
    fn new(entries: usize) -> Self {
        Self {
            basis: OnlineBasis::new(RationalFunctionField, PivotDirection::Descending),
            remaining: entries,
        }
    }

    fn insert(
        &mut self,
        vector: BTreeMap<K, RationalFunction>,
    ) -> Result<Option<BTreeMap<usize, RationalFunction>>> {
        let index = self.basis.rank();
        let relation = self.basis.insert_with_coordinates(vector)?;
        if relation.is_none() {
            let size = self
                .basis
                .pivot_entry_count(index)
                .expect("new independent pivot");
            self.remaining = self
                .remaining
                .checked_sub(size)
                .ok_or(Error::ResourceLimit("matrix entries"))?;
        }
        Ok(relation)
    }

    fn coordinates(
        &self,
        row: BTreeMap<K, RationalFunction>,
    ) -> Result<BTreeMap<usize, RationalFunction>> {
        self.basis
            .coordinates(row)?
            .ok_or(Error::VerificationFailed)
    }

    fn project(
        &self,
        row: &mut BTreeMap<K, RationalFunction>,
    ) -> Result<BTreeMap<usize, RationalFunction>> {
        if self.basis.rank() == 0 {
            return Ok(BTreeMap::new());
        }
        let remainder = self.basis.remainder(row.clone())?;
        let mut difference = std::mem::replace(row, remainder);
        for (slot, c) in row {
            let d = difference.entry(slot.clone()).or_default();
            *d = d.sub(c)?;
        }
        self.coordinates(difference)
    }
}

struct Ansatze<'a> {
    ideal: &'a LeftGroebnerBasis,
    selected: &'a [usize],
    internal: &'a [&'a Symbol],
    standard: &'a [Vec<u32>],
    telescoper: Vec<(OrePolynomial, OrePolynomial)>,
    limits: TelescopingLimits,
}

impl Ansatze<'_> {
    fn find(&self, elimination: &[Elimination], budget: &mut Budget) -> Result<Option<Telescoper>> {
        let numerators = certificate_numerators(self.internal, self.limits, budget)?;
        let polynomial = Polynomial::one();
        if let Some(result) = self.try_denominator(elimination, &polynomial, &numerators, budget)? {
            return Ok(Some(result));
        }
        if elimination.iter().all(|part| part.denominator.is_some())
            || self.limits.denominator_trials == 0
        {
            return Ok(None);
        }
        for denominator in self.quotient_denominators(budget)? {
            if let Some(result) =
                self.try_denominator(elimination, &denominator, &numerators, budget)?
            {
                return Ok(Some(result));
            }
        }
        Ok(None)
    }

    fn try_denominator(
        &self,
        elimination: &[Elimination],
        inferred: &Polynomial,
        numerators: &[Polynomial],
        budget: &mut Budget,
    ) -> Result<Option<Telescoper>> {
        let columns = self
            .standard
            .len()
            .saturating_mul(numerators.len())
            .saturating_mul(elimination.len())
            .saturating_add(self.telescoper.len());
        // The existing nullspace solver can return a full square basis.
        if columns.saturating_mul(columns) > self.limits.matrix_entries {
            return Err(Error::ResourceLimit("matrix entries"));
        }
        let (telescoper, reductions) = self.telescoper.iter().cloned().unzip();
        let mut ansatz = Ansatz {
            telescoper,
            certificates: Vec::new(),
            reductions,
        };
        for (part, eliminate) in elimination.iter().enumerate() {
            let denominator = eliminate.denominator.as_ref().unwrap_or(inferred);
            let coefficients = numerators
                .iter()
                .map(|num| {
                    budget.step()?;
                    Ok(RationalFunction::new(num.clone(), denominator.clone())?)
                })
                .collect::<Result<Vec<_>>>()?;
            for exponent in self.standard {
                for coefficient in &coefficients {
                    let term = OrePolynomial::monomial(exponent.clone(), coefficient.clone());
                    let action = self
                        .ideal
                        .delta_normal_form(eliminate.operator, &term, budget)?;
                    ansatz
                        .reductions
                        .push(action.scale(RationalFunction::one().neg())?);
                    ansatz.certificates.push((part, term));
                }
            }
        }
        ansatz.solve(
            self.selected,
            self.internal,
            self.limits.matrix_entries,
            budget,
        )
    }

    fn quotient_denominators(&self, budget: &mut Budget) -> Result<Vec<Polynomial>> {
        let max = self.limits.denominator_trials;
        let mut denominators = Vec::new();
        for (_, reduced) in &self.telescoper {
            collect_denominators(reduced, self.internal, &mut denominators, max, budget)?;
        }
        for &operator in self.selected {
            for exponent in self.standard {
                if denominators.len() == max {
                    break;
                }
                let term = OrePolynomial::monomial(exponent.clone(), RationalFunction::one());
                let reduced = self.ideal.delta_normal_form(operator, &term, budget)?;
                collect_denominators(&reduced, self.internal, &mut denominators, max, budget)?;
            }
        }
        if (2..max).contains(&denominators.len()) {
            let mut product = Polynomial::one();
            for denominator in &denominators {
                budget.step()?;
                product = product.mul(denominator)?;
                budget.terms(product.term_count())?;
            }
            denominators.push(product);
        }
        Ok(denominators)
    }
}

fn collect_denominators(
    polynomial: &OrePolynomial,
    internal: &[&Symbol],
    denominators: &mut Vec<Polynomial>,
    max: usize,
    budget: &mut Budget,
) -> Result<()> {
    for coefficient in polynomial.terms().flat_map(|(_, c)| c.coordinates()) {
        if denominators.len() == max {
            break;
        }
        budget.step()?;
        let denominator = coefficient.denominator();
        if denominator
            .variables()
            .iter()
            .any(|v| internal.contains(&v))
            && !denominators.contains(denominator)
        {
            denominators.push(denominator.clone());
        }
    }
    Ok(())
}

struct Ansatz {
    telescoper: Vec<OrePolynomial>,
    certificates: Vec<(usize, OrePolynomial)>,
    reductions: Vec<OrePolynomial>,
}

impl Ansatz {
    fn solve(
        self,
        selected: &[usize],
        internal: &[&Symbol],
        max_entries: usize,
        budget: &mut Budget,
    ) -> Result<Option<Telescoper>> {
        let field = AlgebraicScalarField::common_extension(
            self.reductions
                .iter()
                .flat_map(|p| p.terms().map(|(_, c)| c)),
        )?;
        let degree = field.degree();
        let matrix = external_system(
            &self.reductions,
            field.extension(),
            internal,
            max_entries,
            budget,
        )?;
        let kernel = matrix.nullspace_basis()?;
        let Some(column) = (0..kernel.columns()).find(|&col| {
            (0..self.telescoper.len() * degree).any(|row| !kernel[(row, col)].is_zero())
        }) else {
            return Ok(None);
        };
        let scalar = |row: usize| {
            field.from_coordinates(
                (0..degree)
                    .map(|i| kernel[(row * degree + i, column)].clone())
                    .collect(),
            )
        };
        let mut operator = OrePolynomial::default();
        let mut delta_parts = selected
            .iter()
            .map(|&i| (i, OrePolynomial::default()))
            .collect::<Vec<_>>();
        let count = self.telescoper.len();
        for (row, monomial) in self.telescoper.into_iter().enumerate() {
            operator = operator.add(&monomial.scale(scalar(row)?)?)?;
        }
        for (row, (part, monomial)) in self.certificates.into_iter().enumerate() {
            let target = &mut delta_parts[part].1;
            *target = target.add(&monomial.scale(scalar(count + row)?)?)?;
        }
        Ok(Some(Telescoper {
            operator,
            delta_parts,
        }))
    }
}

fn certificate_numerators(
    variables: &[&Symbol],
    limits: TelescopingLimits,
    budget: &mut Budget,
) -> Result<Vec<Polynomial>> {
    let positions = (0..variables.len()).collect::<Vec<_>>();
    let powers = bounded_powers(
        variables.len(),
        &positions,
        limits.numerator_degree,
        limits.matrix_entries,
        budget,
    )?;
    Ok(powers
        .iter()
        .map(|powers| {
            Polynomial::from_expr(&Expr::mul(
                variables
                    .iter()
                    .copied()
                    .zip(powers.iter().copied())
                    .filter(|&(_, exponent)| exponent != 0)
                    .map(symbol_power),
            ))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

fn bounded_powers(
    width: usize,
    positions: &[usize],
    degree: u32,
    max_count: usize,
    budget: &mut Budget,
) -> Result<Vec<Vec<u32>>> {
    let mut states = vec![(vec![0u32; width], 0, 0)];
    let mut cursor = 0;
    while cursor < states.len() {
        if states.len() > max_count {
            return Err(Error::ResourceLimit("ansatz size"));
        }
        let (base, start, order) = states[cursor].clone();
        if order < degree {
            for (position, &index) in positions.iter().enumerate().skip(start) {
                budget.step()?;
                let mut next = base.clone();
                next[index] += 1;
                states.push((next, position, order + 1));
            }
        }
        cursor += 1;
    }
    Ok(states.into_iter().map(|(power, _, _)| power).collect())
}

fn external_system(
    columns: &[OrePolynomial],
    field: Option<&AlgebraicExtension>,
    internal: &[&Symbol],
    max_entries: usize,
    budget: &mut Budget,
) -> Result<RationalFunctionMatrix> {
    // Restrict scalars to Q(external variables): each unknown has d coordinates
    // and each nonzero coefficient acts by its d × d multiplication matrix.
    let degree = field.map_or(1, AlgebraicExtension::degree);
    let ncols = columns
        .len()
        .checked_mul(degree)
        .ok_or(Error::ExponentOverflow)?;
    if ncols
        .checked_mul(ncols)
        .is_none_or(|entries| entries > max_entries)
    {
        return Err(Error::ResourceLimit("matrix entries"));
    }
    type Equation = Vec<(usize, RationalFunction)>;
    let mut equations: BTreeMap<(&[u32], usize), Equation> = BTreeMap::new();
    for (col, reduced) in columns.iter().enumerate() {
        for (m, coefficient) in reduced.terms() {
            budget.step()?;
            if let Some(field) = field {
                for (j, column) in coefficient.multiplication_columns(field)?.enumerate() {
                    budget.step()?;
                    for (i, c) in column?.into_iter().enumerate() {
                        if !c.is_zero() {
                            equations
                                .entry((m, i))
                                .or_default()
                                .push((col * degree + j, c));
                        }
                    }
                }
            } else {
                equations
                    .entry((m, 0))
                    .or_default()
                    .push((col, coefficient.coordinates()[0].clone()));
            }
        }
    }
    let mut rows = Vec::new();
    for coeffs in equations.into_values() {
        let mut scalar_rows: BTreeMap<Vec<u32>, Vec<RationalFunction>> = BTreeMap::new();
        for (index, cleared) in clear_denominators(&coeffs, budget)? {
            for (power, coefficient) in split_polynomial(&cleared, internal, budget)? {
                let total_rows = rows.len().saturating_add(scalar_rows.len());
                let row = match scalar_rows.entry(power) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        if total_rows.saturating_add(1).saturating_mul(ncols) > max_entries {
                            return Err(Error::ResourceLimit("matrix entries"));
                        }
                        entry.insert(vec![RationalFunction::zero(); ncols])
                    }
                };
                row[index] = RationalFunction::from_polynomial(coefficient);
            }
        }
        rows.extend(scalar_rows.into_values());
    }
    let nrows = rows.len();
    Ok(RationalFunctionMatrix::new(
        nrows,
        ncols,
        rows.into_iter().flatten().collect(),
    )?)
}

fn clear_denominators(
    coefficients: &[(usize, RationalFunction)],
    budget: &mut Budget,
) -> Result<Vec<(usize, Polynomial)>> {
    let mut denominators: Vec<&Polynomial> = Vec::new();
    for (_, coefficient) in coefficients {
        if !denominators.contains(&coefficient.denominator()) {
            denominators.push(coefficient.denominator());
        }
    }
    let mut complementary = Vec::with_capacity(denominators.len());
    let mut prefix = Polynomial::one();
    for d in &denominators {
        budget.step()?;
        complementary.push(prefix.clone());
        prefix = prefix.mul(d)?;
        budget.terms(prefix.term_count())?;
    }
    let mut suffix = Polynomial::one();
    for (prefix, d) in complementary.iter_mut().zip(&denominators).rev() {
        budget.step()?;
        *prefix = prefix.mul(&suffix)?;
        suffix = suffix.mul(d)?;
        budget.terms(prefix.term_count().max(suffix.term_count()))?;
    }
    coefficients
        .iter()
        .map(|(i, coefficient)| {
            budget.step()?;
            let j = denominators
                .iter()
                .position(|&d| d == coefficient.denominator())
                .expect("denominator indexed above");
            let cleared = coefficient.numerator().mul(&complementary[j])?;
            budget.terms(cleared.term_count())?;
            Ok((*i, cleared))
        })
        .collect()
}

fn split_polynomial(
    polynomial: &Polynomial,
    internal: &[&Symbol],
    budget: &mut Budget,
) -> Result<Vec<(Vec<u32>, Polynomial)>> {
    let positions = polynomial
        .variables()
        .iter()
        .map(|s| internal.iter().position(|&t| s == t))
        .collect::<Vec<_>>();
    let mut terms: BTreeMap<Vec<u32>, Vec<Expr>> = BTreeMap::new();
    for (exponents, coefficient) in polynomial.terms() {
        budget.step()?;
        let mut powers = vec![0; internal.len()];
        let mut external = vec![Expr::from_normalized_rational(coefficient.clone())];
        for ((symbol, &power), &position) in
            polynomial.variables().iter().zip(exponents).zip(&positions)
        {
            if let Some(i) = position {
                powers[i] = power;
            } else if power != 0 {
                external.push(symbol_power((symbol, power)));
            }
        }
        terms.entry(powers).or_default().push(Expr::mul(external));
    }
    terms
        .into_iter()
        .map(|(m, terms)| Ok((m, Polynomial::from_expr(&Expr::add(terms))?)))
        .collect()
}

fn symbol_power((symbol, exponent): (&Symbol, u32)) -> Expr {
    Expr::pow(Expr::symbol(symbol.name()), BigInt::from(exponent))
        .expect("nonnegative symbol power")
}
