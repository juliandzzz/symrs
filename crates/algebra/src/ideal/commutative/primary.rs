//! Exact GTZ primary decomposition over the rational numbers.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{
    error::CommutativeAlgebraError,
    operations::{
        RadicalLimits, eliminate_lex, intersect_lex, saturate_lex as saturate,
        zero_dimensional_radical_lex,
    },
    ring::{exponents, lex_symbols, polynomial, rename},
};
use crate::{
    Polynomial, Symbol,
    ideal::ideals::{LexIdeal, ModuleIdealLimits, PolynomialIdeal},
    multivariate_factorization::{
        MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
        MultivariateFactorizationResource, MultivariatePolynomialFactor,
        factor_multivariate_polynomial_with_limits, square_free_part,
    },
};

type Result<T> = std::result::Result<T, CommutativeAlgebraError>;

/// One primary ideal and its associated prime, both in the input ring.
#[derive(Clone, Debug)]
pub struct PrimaryComponent<I> {
    primary: I,
    associated_prime: I,
}

impl<I> PrimaryComponent<I> {
    /// Returns the primary ideal.
    #[must_use]
    pub fn primary(&self) -> &I {
        &self.primary
    }

    /// Returns the prime radical of the primary ideal.
    #[must_use]
    pub fn associated_prime(&self) -> &I {
        &self.associated_prime
    }
}

type PrimaryPair = PrimaryComponent<LexIdeal>;

/// Deterministic work bounds for exact primary decomposition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimaryDecompositionLimits {
    ideal: ModuleIdealLimits,
    factorization: MultivariateFactorizationLimits,
    max_localizations: usize,
    max_separator_attempts: usize,
    max_saturation_exponent: usize,
}

impl Default for PrimaryDecompositionLimits {
    fn default() -> Self {
        Self {
            ideal: ModuleIdealLimits::default(),
            factorization: MultivariateFactorizationLimits::default(),
            max_localizations: 32,
            max_separator_attempts: 32,
            max_saturation_exponent: 64,
        }
    }
}

impl PrimaryDecompositionLimits {
    /// Sets the limits for each Gröbner computation and ideal operation.
    #[must_use]
    pub fn with_ideal_limits(mut self, limits: ModuleIdealLimits) -> Self {
        self.ideal = limits;
        self
    }

    /// Sets the limits for each exact eliminant factorization.
    #[must_use]
    pub fn with_factorization_limits(mut self, limits: MultivariateFactorizationLimits) -> Self {
        self.factorization = limits;
        self
    }

    /// Sets the maximum number of GTZ localization stages.
    #[must_use]
    pub fn with_max_localizations(mut self, limit: usize) -> Self {
        self.max_localizations = limit;
        self
    }

    /// Sets the maximum number of separating linear forms tried per generic fiber.
    #[must_use]
    pub fn with_max_separator_attempts(mut self, limit: usize) -> Self {
        self.max_separator_attempts = limit;
        self
    }

    /// Sets the highest power searched for each GTZ saturation split.
    #[must_use]
    pub fn with_max_saturation_exponent(mut self, limit: usize) -> Self {
        self.max_saturation_exponent = limit;
        self
    }
}

impl PolynomialIdeal {
    /// Computes the radical by removing multiplicities from a principal generator,
    /// or by intersecting the associated primes of a nonprincipal ideal.
    /// Resource exhaustion returns an error rather than a partial radical.
    pub fn radical(&self) -> Result<Self> {
        self.radical_with_limits(PrimaryDecompositionLimits::default())
    }

    /// Computes the radical with explicit primary-decomposition and ideal limits.
    pub fn radical_with_limits(&self, limits: PrimaryDecompositionLimits) -> Result<Self> {
        radical_lex(self.lex(), limits).map(Self::from_lex)
    }

    /// Computes an irredundant primary decomposition, retaining embedded primes.
    pub fn primary_decomposition(&self) -> Result<Vec<PrimaryComponent<PolynomialIdeal>>> {
        self.primary_decomposition_with_limits(PrimaryDecompositionLimits::default())
    }

    /// Computes and verifies the primary decomposition with explicit limits.
    pub fn primary_decomposition_with_limits(
        &self,
        limits: PrimaryDecompositionLimits,
    ) -> Result<Vec<PrimaryComponent<PolynomialIdeal>>> {
        Ok(decompose_lex(self.lex(), limits)?
            .into_iter()
            .map(|pair| PrimaryComponent {
                primary: Self::from_lex(pair.primary),
                associated_prime: Self::from_lex(pair.associated_prime),
            })
            .collect())
    }
}

/// Decomposes a rational polynomial ideal into irredundant primary ideals.
///
/// Embedded associated primes are retained. The whole ring has no components;
/// the zero ideal of a polynomial ring is prime. Resource exhaustion is an
/// error, never a partial decomposition.
pub fn primary_decomposition(
    ideal: &PolynomialIdeal,
) -> Result<Vec<PrimaryComponent<PolynomialIdeal>>> {
    ideal.primary_decomposition()
}

/// Computes and verifies a primary decomposition within explicit work bounds.
pub fn primary_decomposition_with_limits(
    ideal: &PolynomialIdeal,
    limits: PrimaryDecompositionLimits,
) -> Result<Vec<PrimaryComponent<PolynomialIdeal>>> {
    ideal.primary_decomposition_with_limits(limits)
}

/// Decomposes a zero-dimensional rational polynomial ideal into primary ideals.
pub fn zero_dimensional_primary_decomposition(
    ideal: &PolynomialIdeal,
) -> Result<Vec<PrimaryComponent<PolynomialIdeal>>> {
    zero_dimensional_primary_decomposition_with_limits(ideal, PrimaryDecompositionLimits::default())
}

/// Computes a zero-dimensional decomposition with explicit work bounds.
///
/// The whole ring is accepted and has an empty decomposition. Other inputs
/// with positive Krull dimension return `NotZeroDimensional`.
pub fn zero_dimensional_primary_decomposition_with_limits(
    ideal: &PolynomialIdeal,
    limits: PrimaryDecompositionLimits,
) -> Result<Vec<PrimaryComponent<PolynomialIdeal>>> {
    if !ideal.is_unit_ideal() && !ideal.lex().is_zero_dimensional() {
        return Err(CommutativeAlgebraError::NotZeroDimensional);
    }
    ideal.primary_decomposition_with_limits(limits)
}

fn radical_lex(ideal: &LexIdeal, limits: PrimaryDecompositionLimits) -> Result<LexIdeal> {
    if let [generator] = ideal.generators().as_slice() {
        // Radical of (f) in characteristic zero is generated by f/gcd(f, ∂f/∂xᵢ).
        return Ok(ideal.derive([square_free_part(generator)?], limits.ideal)?);
    }
    let components = decompose_lex(ideal, limits)?;
    let unit = ideal.derive([Polynomial::one()], limits.ideal)?;
    components.into_iter().try_fold(unit, |radical, component| {
        intersect_lex(&radical, &component.associated_prime, limits.ideal)
    })
}

fn decompose_lex(ideal: &LexIdeal, limits: PrimaryDecompositionLimits) -> Result<Vec<PrimaryPair>> {
    if ideal.is_unit_ideal() {
        return Ok(Vec::new());
    }
    if ideal.is_zero() {
        return Ok(vec![PrimaryPair {
            primary: ideal.clone(),
            associated_prime: ideal.clone(),
        }]);
    }

    // Use safe internal names for elimination, independent of the caller’s spelling.
    let original: Vec<_> = ideal.coordinate_symbols().cloned().collect();
    let symbols = lex_symbols(original.len());
    let input = rename_ideal(ideal, &symbols, limits.ideal)?;
    let mut vertical = input.clone();
    let mut components = Vec::new();
    for _ in 0..limits.max_localizations {
        let localization = Localization::for_ideal(&vertical, limits.ideal)?;
        let basis = localization.basis(&vertical, None, limits.ideal)?;
        let h = localization.specializer(&basis, limits.ideal)?;
        let horizontal = saturate(&vertical, &h, limits.ideal)?;
        components.extend(localization.primary_components(&horizontal, limits)?);
        if horizontal.equals(&vertical)? {
            verify_and_minimize(&input, &mut components, limits.ideal)?;
            return components
                .into_iter()
                .map(|component| {
                    Ok(PrimaryPair {
                        primary: rename_ideal(&component.primary, &original, limits.ideal)?,
                        associated_prime: rename_ideal(
                            &component.associated_prime,
                            &original,
                            limits.ideal,
                        )?,
                    })
                })
                .collect();
        }
        vertical = vertical_split(&vertical, &horizontal, &h, limits)?;
    }
    Err(limit(
        "primary localization stages",
        limits.max_localizations,
    ))
}

fn vertical_split(
    ideal: &LexIdeal,
    horizontal: &LexIdeal,
    h: &Polynomial,
    limits: PrimaryDecompositionLimits,
) -> Result<LexIdeal> {
    let mut residues = horizontal.generators();
    let mut power = Polynomial::one();
    for _ in 0..limits.max_saturation_exponent {
        power = multiply(&power, h, limits.ideal)?;
        for residue in &mut residues {
            *residue = ideal.normal_form(&multiply(residue, h, limits.ideal)?)?;
        }
        // h^m (I:h^∞) ⊆ I certifies I = (I:h^∞) ∩ (I + (h^m)).
        if residues.iter().all(Polynomial::is_zero) {
            return append(ideal, [power], limits.ideal);
        }
    }
    Err(limit(
        "primary saturation exponent",
        limits.max_saturation_exponent,
    ))
}

fn verify_and_minimize(
    input: &LexIdeal,
    components: &mut Vec<PrimaryPair>,
    limits: ModuleIdealLimits,
) -> Result<()> {
    let mut distinct: Vec<PrimaryPair> = Vec::new();
    for component in components.drain(..) {
        if component.associated_prime.is_unit_ideal() || component.primary.is_unit_ideal() {
            return Err(CommutativeAlgebraError::Invariant(
                "improper primary component",
            ));
        }
        for generator in component.primary.generators() {
            if !component.associated_prime.contains(&generator)? {
                return Err(CommutativeAlgebraError::Invariant(
                    "primary ideal not contained in its radical",
                ));
            }
        }
        let mut merged = false;
        for other in &mut distinct {
            if other.associated_prime.equals(&component.associated_prime)? {
                other.primary = other
                    .primary
                    .intersection_with_limits(&component.primary, limits)?;
                merged = true;
                break;
            }
        }
        if !merged {
            distinct.push(component);
        }
    }
    let unit = input.derive([Polynomial::one()], limits)?;
    let mut prefixes = Vec::with_capacity(distinct.len() + 1);
    prefixes.push(unit.clone());
    for component in &distinct {
        let prefix = prefixes.last().expect("prefix starts with the whole ring");
        prefixes.push(prefix.intersection_with_limits(&component.primary, limits)?);
    }
    if !prefixes.pop().expect("full intersection").equals(input)? {
        return Err(CommutativeAlgebraError::Invariant(
            "primary intersection differs from input",
        ));
    }
    let mut suffix = unit;
    for (component, prefix) in distinct.into_iter().zip(prefixes).rev() {
        let without_component = prefix.intersection_with_limits(&suffix, limits)?;
        if !without_component.equals(input)? {
            suffix = suffix.intersection_with_limits(&component.primary, limits)?;
            components.push(component);
        }
    }
    components.reverse();
    Ok(())
}

/// The polynomial ring K[X] with K = Q(U), represented by block lex over Q.
struct Localization {
    dependent: Vec<Symbol>,
    parameters: Vec<Symbol>,
}

impl Localization {
    fn for_ideal(ideal: &LexIdeal, limits: ModuleIdealLimits) -> Result<Self> {
        let variables: Vec<_> = ideal.coordinate_symbols().cloned().collect();
        if ideal.is_zero_dimensional() {
            return Ok(Self {
                dependent: variables,
                parameters: Vec::new(),
            });
        }
        // An inclusion-maximal independent set suffices: for every remaining
        // variable, elimination supplies a positive-degree equation over Q(U).
        let mut parameters = Vec::new();
        for candidate in &variables {
            parameters.push(candidate.clone());
            let order = variables
                .iter()
                .filter(|x| !parameters.contains(x))
                .chain(&parameters)
                .cloned()
                .collect::<Vec<_>>();
            let basis = block_basis(ideal, &order, limits)?;
            if basis
                .iter()
                .any(|g| g.variables().iter().all(|x| parameters.contains(x)))
            {
                parameters.pop();
            }
        }
        let dependent = variables
            .iter()
            .filter(|x| !parameters.contains(x))
            .cloned()
            .collect();
        Ok(Self {
            dependent,
            parameters,
        })
    }

    fn basis(
        &self,
        ideal: &LexIdeal,
        last: Option<&Symbol>,
        limits: ModuleIdealLimits,
    ) -> Result<Vec<Polynomial>> {
        let order = self
            .dependent
            .iter()
            .filter(|x| Some(*x) != last)
            .chain(last)
            .chain(&self.parameters)
            .cloned()
            .collect::<Vec<_>>();
        block_basis(ideal, &order, limits)
    }

    fn specializer(&self, basis: &[Polynomial], limits: ModuleIdealLimits) -> Result<Polynomial> {
        // Inverting all K[X] leading coefficients turns this block basis into
        // a monic basis; its standard monomials then form a free module over Q[U,1/h].
        let mut h = Polynomial::one();
        let mut seen = Vec::new();
        for g in basis {
            let lead = leading_exponents(g, &self.dependent);
            let coefficient = polynomial(
                &self.parameters,
                g.terms()
                    .filter(|(powers, _)| exponents(g.variables(), powers, &self.dependent) == lead)
                    .map(|(powers, c)| {
                        (
                            exponents(g.variables(), powers, &self.parameters),
                            c.clone(),
                        )
                    }),
            )?;
            if !coefficient.variables().is_empty() && !seen.contains(&coefficient) {
                h = multiply(&h, &coefficient, limits)?;
                seen.push(coefficient);
            }
        }
        Ok(h)
    }

    fn primary_components(
        &self,
        ideal: &LexIdeal,
        limits: PrimaryDecompositionLimits,
    ) -> Result<Vec<PrimaryPair>> {
        let radical = self.reduced_contraction(ideal, limits)?;
        let shape = self.separating_shape(&radical, limits)?;
        if shape.factors.len() == 1 {
            return Ok(vec![PrimaryPair {
                primary: ideal.clone(),
                associated_prime: radical,
            }]);
        }
        let extended = if let Some(graph) = &shape.graph {
            extend_graph(ideal, &shape.variable, graph.clone(), limits.ideal)?
        } else {
            ideal.clone()
        };
        let mut components = Vec::new();
        for (index, _) in shape.factors.iter().enumerate() {
            let mut primary = extended.clone();
            let mut prime = shape.reduced.clone();
            // In the zero-dimensional fiber, inverting every other irreducible
            // factor leaves one local Artin algebra. Saturation commutes with
            // contraction from K[X] and removes no portion of that primary ideal.
            for (other, factor) in shape.factors.iter().enumerate() {
                if other != index {
                    primary = saturate(&primary, factor, limits.ideal)?;
                    prime = saturate(&prime, factor, limits.ideal)?;
                }
            }
            if shape.graph.is_some() {
                let eliminated = std::slice::from_ref(&shape.variable);
                primary = eliminate_lex(&primary, eliminated, limits.ideal)?;
                prime = eliminate_lex(&prime, eliminated, limits.ideal)?;
            }
            components.push(PrimaryPair {
                primary,
                associated_prime: prime,
            });
        }
        Ok(components)
    }

    fn reduced_contraction(
        &self,
        ideal: &LexIdeal,
        limits: PrimaryDecompositionLimits,
    ) -> Result<LexIdeal> {
        if self.parameters.is_empty() {
            let radical_limits =
                RadicalLimits::new(limits.ideal, limits.factorization.univariate.max_degree);
            return zero_dimensional_radical_lex(ideal, radical_limits);
        }
        let base = self.basis(ideal, None, limits.ideal)?;
        let mut equations = Vec::new();
        for variable in &self.dependent {
            let reordered;
            let relation = if let Some(found) = self.eliminant(&base, variable) {
                found
            } else {
                reordered = self.basis(ideal, Some(variable), limits.ideal)?;
                self.required_eliminant(&reordered, variable)?
            };
            if degree(relation, variable) == 1 {
                continue;
            }
            let factors = factor_over_fraction_field(relation, variable, limits.factorization)?;
            if factors.iter().any(|factor| factor.multiplicity() > 1) {
                let mut square_free = Polynomial::one();
                for factor in &factors {
                    square_free = multiply(&square_free, factor.polynomial(), limits.ideal)?;
                }
                equations.push(square_free);
            }
        }
        // Over K the coordinate square-free equations define a product of
        // separable fields; every quotient is reduced, with the original support.
        if equations.is_empty() {
            return Ok(ideal.clone());
        }
        let reduced = append(ideal, equations, limits.ideal)?;
        let basis = self.basis(&reduced, None, limits.ideal)?;
        saturate(
            &reduced,
            &self.specializer(&basis, limits.ideal)?,
            limits.ideal,
        )
    }

    fn separating_shape(
        &self,
        radical: &LexIdeal,
        limits: PrimaryDecompositionLimits,
    ) -> Result<Shape> {
        if let [variable] = self.dependent.as_slice() {
            let basis = self.basis(radical, None, limits.ideal)?;
            let factors = self.shape_factors(&basis, variable, limits.factorization)?;
            return Ok(Shape {
                variable: variable.clone(),
                graph: None,
                reduced: radical.clone(),
                factors,
            });
        }
        let variable = Symbol::new("symrs::primary::separator");
        let mut dependent = self.dependent.clone();
        dependent.push(variable.clone());
        for choice in 0..limits.max_separator_attempts {
            let graph = separator_equation(&dependent, choice)?;
            let reduced = extend_graph(radical, &variable, graph.clone(), limits.ideal)?;
            let basis = self.basis(&reduced, Some(&variable), limits.ideal)?;
            let leads = basis
                .iter()
                .map(|g| leading_exponents(g, &dependent))
                .collect::<Vec<_>>();
            // x_i leading terms certify that every x_i is a polynomial in t over K.
            if (0..self.dependent.len()).all(|i| {
                leads.iter().any(|lead| {
                    lead[i] == 1 && lead.iter().enumerate().all(|(j, &e)| j == i || e == 0)
                })
            }) {
                let factors = self.shape_factors(&basis, &variable, limits.factorization)?;
                return Ok(Shape {
                    variable,
                    graph: Some(graph),
                    reduced,
                    factors,
                });
            }
        }
        Err(limit(
            "primary separator attempts",
            limits.max_separator_attempts,
        ))
    }

    fn shape_factors(
        &self,
        basis: &[Polynomial],
        variable: &Symbol,
        limits: MultivariateFactorizationLimits,
    ) -> Result<Vec<Polynomial>> {
        let relation = self.required_eliminant(basis, variable)?;
        if degree(relation, variable) == 1 {
            return Ok(vec![relation.clone()]);
        }
        factor_over_fraction_field(relation, variable, limits)?
            .into_iter()
            .map(|factor| {
                if factor.multiplicity() != 1 {
                    return Err(CommutativeAlgebraError::Invariant(
                        "reduced generic fiber has a repeated shape factor",
                    ));
                }
                Ok(factor.polynomial().clone())
            })
            .collect()
    }

    fn eliminant<'a>(&self, basis: &'a [Polynomial], variable: &Symbol) -> Option<&'a Polynomial> {
        basis
            .iter()
            .filter(|g| {
                g.variables().contains(variable)
                    && g.variables()
                        .iter()
                        .all(|x| x == variable || self.parameters.contains(x))
            })
            .min_by_key(|g| degree(g, variable))
    }

    fn required_eliminant<'a>(
        &self,
        basis: &'a [Polynomial],
        variable: &Symbol,
    ) -> Result<&'a Polynomial> {
        self.eliminant(basis, variable)
            .ok_or(CommutativeAlgebraError::Invariant(
                "missing generic-fiber eliminant",
            ))
    }
}

struct Shape {
    variable: Symbol,
    graph: Option<Polynomial>,
    reduced: LexIdeal,
    factors: Vec<Polynomial>,
}

fn separator_equation(variables: &[Symbol], choice: usize) -> Result<Polynomial> {
    // For any two different geometric points their t(k) values agree at
    // only finitely many k, because their coordinate difference is nonzero.
    let mut coefficient = BigInt::one();
    let choice = BigInt::from(choice);
    let t = variables.len() - 1;
    polynomial(
        variables,
        (0..variables.len()).filter_map(|i| {
            let mut powers = vec![0; variables.len()];
            powers[i] = 1;
            if i == t {
                Some((powers, BigRational::from_integer((-1).into())))
            } else {
                let previous = coefficient.clone();
                coefficient *= &choice;
                (!previous.is_zero()).then(|| (powers, BigRational::from_integer(previous)))
            }
        }),
    )
}

fn extend_graph(
    ideal: &LexIdeal,
    variable: &Symbol,
    equation: Polynomial,
    limits: ModuleIdealLimits,
) -> Result<LexIdeal> {
    Ok(LexIdeal::new_with_limits(
        ideal.generators().into_iter().chain([equation]),
        ideal
            .coordinate_symbols()
            .cloned()
            .chain([variable.clone()]),
        limits,
    )?)
}

fn factor_over_fraction_field(
    relation: &Polynomial,
    variable: &Symbol,
    limits: MultivariateFactorizationLimits,
) -> Result<Vec<MultivariatePolynomialFactor>> {
    // Gauss’s lemma: irreducibles involving the dependent variable remain
    // irreducible over Q(U); precisely the parameter-only factors become units.
    let factors = match factor_multivariate_polynomial_with_limits(relation, limits)? {
        MultivariateFactorizationOutcome::Complete(result) => result
            .factors()
            .iter()
            .filter(|f| f.polynomial().variables().contains(variable))
            .cloned()
            .collect::<Vec<_>>(),
        MultivariateFactorizationOutcome::ResourceExhausted(bound) => {
            let resource = match bound.resource {
                MultivariateFactorizationResource::InputTerms => {
                    "primary factorization input terms"
                }
                MultivariateFactorizationResource::VariableSlots => {
                    "primary factorization variable slots"
                }
                MultivariateFactorizationResource::InputCoefficientBits => {
                    "primary factorization input coefficient bits"
                }
                MultivariateFactorizationResource::ImageDegree => {
                    "primary factorization image degree"
                }
                MultivariateFactorizationResource::RecombinationSubsets => {
                    "primary factorization recombination subsets"
                }
                MultivariateFactorizationResource::Univariate(_) => {
                    "primary factorization univariate image"
                }
            };
            return Err(limit(
                resource,
                usize::try_from(bound.limit).unwrap_or(usize::MAX),
            ));
        }
        MultivariateFactorizationOutcome::Zero => {
            return Err(CommutativeAlgebraError::Invariant("zero eliminant"));
        }
    };
    if factors.is_empty() {
        return Err(CommutativeAlgebraError::Invariant(
            "eliminant has no nonunit factors",
        ));
    }
    Ok(factors)
}

fn block_basis(
    ideal: &LexIdeal,
    ordered: &[Symbol],
    limits: ModuleIdealLimits,
) -> Result<Vec<Polynomial>> {
    if ordered.is_sorted() {
        return Ok(ideal.generators());
    }
    let internal = lex_symbols(ordered.len());
    let renamed = renamed_generators(ideal, ordered, &internal)?;
    let basis = LexIdeal::new_with_limits(renamed, internal.iter().cloned(), limits)?;
    renamed_generators(&basis, &internal, ordered)
}

fn rename_ideal(
    ideal: &LexIdeal,
    target: &[Symbol],
    limits: ModuleIdealLimits,
) -> Result<LexIdeal> {
    let source: Vec<_> = ideal.coordinate_symbols().cloned().collect();
    Ok(LexIdeal::new_with_limits(
        renamed_generators(ideal, &source, target)?,
        target.iter().cloned(),
        limits,
    )?)
}

fn renamed_generators(
    ideal: &LexIdeal,
    source: &[Symbol],
    target: &[Symbol],
) -> Result<Vec<Polynomial>> {
    ideal
        .generators()
        .iter()
        .map(|g| rename(g, source, target))
        .collect()
}

fn leading_exponents(g: &Polynomial, variables: &[Symbol]) -> Vec<u32> {
    g.terms()
        .map(|(powers, _)| exponents(g.variables(), powers, variables))
        .max()
        .expect("basis rows are nonzero")
}

fn degree(g: &Polynomial, variable: &Symbol) -> u32 {
    let index = g
        .variables()
        .binary_search(variable)
        .expect("eliminant contains the variable");
    g.terms()
        .map(|(powers, _)| powers[index])
        .max()
        .expect("eliminant is nonzero")
}

fn append(
    ideal: &LexIdeal,
    equations: impl IntoIterator<Item = Polynomial>,
    limits: ModuleIdealLimits,
) -> Result<LexIdeal> {
    Ok(ideal.derive(ideal.generators().into_iter().chain(equations), limits)?)
}

fn multiply(a: &Polynomial, b: &Polynomial, limits: ModuleIdealLimits) -> Result<Polynomial> {
    let bound = limits.groebner.max_terms_per_polynomial;
    if a.term_count().saturating_mul(b.term_count()) > bound {
        return Err(limit("primary polynomial product term pairs", bound));
    }
    let product = a.mul(b)?;
    let bound = limits.groebner.max_coefficient_bits;
    if product
        .terms()
        .any(|(_, c)| c.numer().bits().max(c.denom().bits()) > bound)
    {
        return Err(limit(
            "primary polynomial product coefficient bits",
            usize::try_from(bound).unwrap_or(usize::MAX),
        ));
    }
    Ok(product)
}

fn limit(resource: &'static str, limit: usize) -> CommutativeAlgebraError {
    CommutativeAlgebraError::Limit { resource, limit }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    #[test]
    fn principal_radical_uses_square_free_support_without_factoring_an_image() {
        let x = var("x");
        let y = var("y");
        let ring = [&x, &y];
        let mixed = Expr::add([pow(&Expr::add([x.clone(), y.clone()]), 2), Expr::integer(1)]);
        let limits = PrimaryDecompositionLimits::default().with_max_localizations(0);
        let input = ideal([pow(&mixed, 4)], &ring);
        assert!(
            input
                .radical_with_limits(limits)
                .unwrap()
                .equals(&ideal([mixed.clone()], &ring))
                .unwrap()
        );
        let input = ideal([mul(&pow(&x, 2), &pow(&mixed, 3))], &ring);
        assert!(
            input
                .radical_with_limits(limits)
                .unwrap()
                .equals(&ideal([mul(&x, &mixed)], &ring))
                .unwrap()
        );
    }

    #[test]
    fn preserves_embedded_prime() {
        let x = var("x");
        let y = var("y");
        let input = ideal([pow(&x, 2), mul(&x, &y)], &[&x, &y]);
        let components = primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        assert_component(
            &components,
            &ideal([x.clone()], &[&x, &y]),
            &ideal([x.clone()], &[&x, &y]),
        );
        assert_component(
            &components,
            &ideal([pow(&x, 2), y.clone()], &[&x, &y]),
            &ideal([x.clone(), y.clone()], &[&x, &y]),
        );
        assert_intersection(&input, &components);
    }

    #[test]
    fn separates_intersecting_lines_without_embedded_components() {
        let x = var("x");
        let y = var("y");
        let ring = [&x, &y];
        let input = ideal([mul(&x, &y)], &ring);
        let components = primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        for coordinate in ring {
            let prime = ideal([coordinate.clone()], &ring);
            assert_component(&components, &prime, &prime);
        }
        assert_intersection(&input, &components);
        assert!(matches!(
            zero_dimensional_primary_decomposition(&input),
            Err(CommutativeAlgebraError::NotZeroDimensional)
        ));
    }

    #[test]
    fn separates_mixed_number_fields_and_preserves_nilpotents() {
        let x = var("x");
        let y = var("y");
        let ring = [&x, &y];
        let quadratic_x = minus(pow(&x, 2), Expr::integer(2));
        let quadratic_y = minus(pow(&y, 2), Expr::integer(3));
        let linear = minus(y.clone(), Expr::integer(1));
        let input = ideal(
            [quadratic_x.clone(), mul(&pow(&quadratic_y, 2), &linear)],
            &ring,
        );
        let components = zero_dimensional_primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        let first = ideal([quadratic_x.clone(), linear], &ring);
        assert_component(&components, &first, &first);
        assert_component(
            &components,
            &ideal([quadratic_x.clone(), pow(&quadratic_y, 2)], &ring),
            &ideal([quadratic_x, quadratic_y], &ring),
        );
        assert_intersection(&input, &components);
    }

    #[test]
    fn retries_nonseparating_forms_even_when_coordinate_factors_are_irreducible() {
        let x = var("x");
        let y = var("y");
        let ring = [&x, &y];
        let quadratic_x = minus(pow(&x, 2), Expr::integer(2));
        let input = ideal(
            [quadratic_x.clone(), minus(pow(&y, 2), Expr::integer(2))],
            &ring,
        );
        assert!(matches!(
            zero_dimensional_primary_decomposition_with_limits(
                &input,
                PrimaryDecompositionLimits::default().with_max_separator_attempts(2),
            ),
            Err(CommutativeAlgebraError::Limit {
                resource: "primary separator attempts",
                limit: 2
            })
        ));
        let components = zero_dimensional_primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        for relation in [
            minus(y.clone(), x.clone()),
            Expr::add([y.clone(), x.clone()]),
        ] {
            let prime = ideal([quadratic_x.clone(), relation], &ring);
            assert_component(&components, &prime, &prime);
        }
        assert_intersection(&input, &components);
    }

    #[test]
    fn separates_function_fields_in_a_positive_dimensional_fiber() {
        let parameter = var("a");
        let x = var("x");
        let y = var("y");
        let ring = [&parameter, &x, &y];
        let quadratic_x = minus(pow(&x, 2), parameter.clone());
        let input = ideal(
            [quadratic_x.clone(), minus(pow(&y, 2), parameter.clone())],
            &ring,
        );
        let components = primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        for relation in [
            minus(y.clone(), x.clone()),
            Expr::add([y.clone(), x.clone()]),
        ] {
            let prime = ideal([quadratic_x.clone(), relation], &ring);
            assert_component(&components, &prime, &prime);
        }
        assert_intersection(&input, &components);
    }

    #[test]
    fn contracts_nonmonic_factors_without_spurious_vertical_support() {
        let parameter = var("a");
        let x = var("x");
        let ring = [&parameter, &x];
        let affine = minus(mul(&parameter, &x), Expr::integer(1));
        let linear = minus(x.clone(), parameter.clone());
        let input = ideal([mul(&pow(&affine, 2), &linear)], &ring);
        let components = primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        let line = ideal([linear], &ring);
        assert_component(&components, &line, &line);
        assert_component(
            &components,
            &ideal([pow(&affine, 2)], &ring),
            &ideal([affine], &ring),
        );
        assert_intersection(&input, &components);
    }

    #[test]
    fn certifies_saturation_exponent_before_splitting() {
        let parameter = var("a");
        let x = var("x");
        let y = var("y");
        let ring = [&parameter, &x, &y];
        let equation = minus(mul(&parameter, &x), y.clone());
        let input = ideal([equation.clone(), mul(&parameter, &y), pow(&y, 2)], &ring);
        assert!(matches!(
            primary_decomposition_with_limits(
                &input,
                PrimaryDecompositionLimits::default().with_max_saturation_exponent(1)
            ),
            Err(CommutativeAlgebraError::Limit {
                resource: "primary saturation exponent",
                limit: 1
            })
        ));
        let components = primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        let first = ideal([x.clone(), y.clone()], &ring);
        assert_component(&components, &first, &first);
        assert_component(
            &components,
            &ideal([pow(&parameter, 2), equation], &ring),
            &ideal([parameter.clone(), y.clone()], &ring),
        );
        assert_intersection(&input, &components);
    }

    #[test]
    fn handles_zero_and_unit_ideals_and_reports_work_exhaustion() {
        let x = var("x");
        let ring = [&x];
        let unit = ideal([Expr::integer(1)], &ring);
        assert!(primary_decomposition(&unit).unwrap().is_empty());
        assert!(
            zero_dimensional_primary_decomposition(&unit)
                .unwrap()
                .is_empty()
        );
        let zero = ideal([], &ring);
        let components = primary_decomposition(&zero).unwrap();
        assert_eq!(components.len(), 1);
        assert_component(&components, &zero, &zero);
        assert!(matches!(
            zero_dimensional_primary_decomposition(&zero),
            Err(CommutativeAlgebraError::NotZeroDimensional)
        ));
        let input = ideal([pow(&x, 3)], &ring);
        assert!(matches!(
            primary_decomposition_with_limits(
                &input,
                PrimaryDecompositionLimits::default().with_max_localizations(0)
            ),
            Err(CommutativeAlgebraError::Limit {
                resource: "primary localization stages",
                limit: 0
            })
        ));
        assert!(matches!(
            primary_decomposition_with_limits(
                &ideal([minus(pow(&x, 2), Expr::integer(2))], &ring),
                PrimaryDecompositionLimits::default().with_factorization_limits(
                    MultivariateFactorizationLimits {
                        max_input_terms: 0,
                        ..Default::default()
                    }
                )
            ),
            Err(CommutativeAlgebraError::Limit {
                resource: "primary factorization input terms",
                limit: 0
            })
        ));
    }

    #[test]
    fn removes_redundant_primary_ideals_from_vertical_splits() {
        let a = var("a");
        let x = var("x");
        let y = var("y");
        let ring = [&a, &x, &y];
        let input = ideal([mul(&a, &x), mul(&x, &y)], &ring);
        let components = primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        for prime in [
            ideal([x.clone()], &ring),
            ideal([a.clone(), y.clone()], &ring),
        ] {
            assert_component(&components, &prime, &prime);
        }
        assert_intersection(&input, &components);
    }

    #[test]
    fn preserves_caller_symbols_across_internal_charts() {
        let x = var("\0caller");
        let y = var("symrs::primary::separator");
        let ring = [&x, &y];
        let input = ideal([minus(pow(&x, 2), Expr::integer(1)), y.clone()], &ring);
        let components = zero_dimensional_primary_decomposition(&input).unwrap();
        assert_eq!(components.len(), 2);
        for root in [-1, 1] {
            let prime = ideal([minus(x.clone(), Expr::integer(root)), y.clone()], &ring);
            assert_component(&components, &prime, &prime);
        }
    }

    fn assert_component(
        components: &[PrimaryComponent<PolynomialIdeal>],
        ideal: &PolynomialIdeal,
        radical: &PolynomialIdeal,
    ) {
        assert!(
            components
                .iter()
                .any(|component| component.primary().equals(ideal).unwrap()
                    && component.associated_prime().equals(radical).unwrap())
        );
    }

    fn assert_intersection(
        input: &PolynomialIdeal,
        components: &[PrimaryComponent<PolynomialIdeal>],
    ) {
        let mut intersection = components[0].primary().clone();
        for component in &components[1..] {
            intersection = intersection.intersection(component.primary()).unwrap();
        }
        assert!(intersection.equals(input).unwrap());
    }

    fn ideal(generators: impl IntoIterator<Item = Expr>, coordinates: &[&Expr]) -> PolynomialIdeal {
        let generators = generators
            .into_iter()
            .map(|g| Polynomial::from_expr(&g).unwrap());
        let variables = coordinates
            .iter()
            .map(|expr| Polynomial::from_expr(expr).unwrap().variables()[0].clone());
        PolynomialIdeal::new(generators, variables).unwrap()
    }

    fn var(name: &str) -> Expr {
        Expr::symbol(name)
    }

    fn pow(x: &Expr, n: u32) -> Expr {
        Expr::pow(x.clone(), n).unwrap()
    }

    fn mul(x: &Expr, y: &Expr) -> Expr {
        Expr::mul([x.clone(), y.clone()])
    }

    fn minus(x: Expr, y: Expr) -> Expr {
        Expr::add([x, Expr::mul([Expr::integer(-1), y])])
    }
}
