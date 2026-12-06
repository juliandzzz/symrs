//! Bounded rational-certificate creative telescoping in a finite-rank quotient.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;

use crate::math::RationalFunctionMatrix;
use crate::{Expr, Polynomial, RationalFunction, Symbol};

use super::{Budget, Error, LeftGroebnerBasis, OreLimits, OrePolynomial, Result};

/// An integrated/summed operator and the common denominator for its certificate
/// coefficients. A denominator can include both internal and external variables.
/// Without an explicit denominator, the search starts at 1 and can try
/// denominators appearing in the finite-rank quotient action.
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
        Self {
            ore: OreLimits::default(),
            order: 2,
            numerator_degree: 3,
            matrix_entries: 65_536,
            denominator_trials: 8,
        }
    }
}

impl TelescopingLimits {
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

/// Bounded Chyzak quotient ansatz over the external coefficient field. It can
/// propose denominators from quotient poles (a Koutschan-style ansatz); each
/// linear system and the final operator identity are checked exactly. `None`
/// means no telescoper in the searched spaces, not nonexistence.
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
    let telescoper = bounded_powers(
        width,
        &external,
        limits.order,
        limits.matrix_entries,
        &mut budget,
    )?
    .into_iter()
    .map(|m| {
        let term = OrePolynomial::monomial(m, RationalFunction::one());
        let reduction = ideal.reduce(term.clone(), &mut budget)?;
        Ok((term, reduction))
    })
    .collect::<Result<_>>()?;
    let search = Ansatze {
        ideal,
        selected,
        internal,
        standard,
        telescoper,
        limits,
    };
    let Some(certificate) = search.find(elimination, &mut budget)? else {
        return Ok(None);
    };
    if !certificate.verify(ideal, limits.ore)? {
        return Err(Error::VerificationFailed);
    }
    Ok(Some(certificate))
}

struct Ansatze<'a> {
    ideal: &'a LeftGroebnerBasis,
    selected: Vec<usize>,
    internal: Vec<&'a Symbol>,
    standard: Vec<Vec<u32>>,
    telescoper: Vec<(OrePolynomial, OrePolynomial)>,
    limits: TelescopingLimits,
}

impl Ansatze<'_> {
    fn find(&self, elimination: &[Elimination], budget: &mut Budget) -> Result<Option<Telescoper>> {
        let numerators = certificate_numerators(&self.internal, self.limits, budget)?;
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
            for exponent in &self.standard {
                for coefficient in &coefficients {
                    let term = OrePolynomial::monomial(exponent.clone(), coefficient.clone());
                    let action = self
                        .ideal
                        .delta_normal_form(eliminate.operator, &term, budget)?;
                    ansatz
                        .reductions
                        .push(action.scale(&RationalFunction::one().neg())?);
                    ansatz.certificates.push((part, term));
                }
            }
        }
        ansatz.solve(
            &self.selected,
            &self.internal,
            self.limits.matrix_entries,
            budget,
        )
    }

    fn quotient_denominators(&self, budget: &mut Budget) -> Result<Vec<Polynomial>> {
        let max = self.limits.denominator_trials;
        let mut denominators = Vec::new();
        for (_, reduced) in &self.telescoper {
            collect_denominators(reduced, &self.internal, &mut denominators, max, budget)?;
        }
        for &operator in &self.selected {
            for exponent in &self.standard {
                if denominators.len() == max {
                    break;
                }
                let term = OrePolynomial::monomial(exponent.clone(), RationalFunction::one());
                let reduced = self.ideal.delta_normal_form(operator, &term, budget)?;
                collect_denominators(&reduced, &self.internal, &mut denominators, max, budget)?;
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
    for (_, coefficient) in polynomial.terms() {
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
        let matrix = external_system(&self.reductions, internal, max_entries, budget)?;
        let kernel = matrix.nullspace_basis()?;
        let Some(column) = (0..kernel.columns())
            .find(|&col| (0..self.telescoper.len()).any(|row| !kernel[(row, col)].is_zero()))
        else {
            return Ok(None);
        };
        let mut operator = OrePolynomial::default();
        let mut delta_parts = selected
            .iter()
            .map(|&i| (i, OrePolynomial::default()))
            .collect::<Vec<_>>();
        let count = self.telescoper.len();
        for (row, monomial) in self.telescoper.into_iter().enumerate() {
            operator = operator.add(&monomial.scale(&kernel[(row, column)])?)?;
        }
        for (row, (part, monomial)) in self.certificates.into_iter().enumerate() {
            let target = &mut delta_parts[part].1;
            *target = target.add(&monomial.scale(&kernel[(count + row, column)])?)?;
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
    internal: &[&Symbol],
    max_entries: usize,
    budget: &mut Budget,
) -> Result<RationalFunctionMatrix> {
    let ncols = columns.len();
    let mut equations: BTreeMap<Vec<u32>, Vec<(usize, &RationalFunction)>> = BTreeMap::new();
    for (col, reduced) in columns.iter().enumerate() {
        for (m, coefficient) in reduced.terms() {
            budget.step()?;
            equations
                .entry(m.to_vec())
                .or_default()
                .push((col, coefficient));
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
    coefficients: &[(usize, &RationalFunction)],
    budget: &mut Budget,
) -> Result<Vec<(usize, Polynomial)>> {
    let mut denominators: Vec<&Polynomial> = Vec::new();
    for &(_, coefficient) in coefficients {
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
        .map(|&(i, coefficient)| {
            budget.step()?;
            let j = denominators
                .iter()
                .position(|&d| d == coefficient.denominator())
                .expect("denominator indexed above");
            let cleared = coefficient.numerator().mul(&complementary[j])?;
            budget.terms(cleared.term_count())?;
            Ok((i, cleared))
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
