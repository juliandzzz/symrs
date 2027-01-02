//! Exact GTZ primary decomposition over Q and Q(parameters).

mod fiber;
#[cfg(test)]
mod function_field_tests;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{
    error::CommutativeAlgebraError,
    localization::{lcm, multiply},
    operations::{RadicalLimits, intersect, principal_quotient, saturate},
    ring::{exponents, lex_symbols, polynomial, rename},
};
use crate::{
    MonomialOrder, Polynomial, Symbol,
    groebner::ParametricIdeal,
    ideal::ideals::{GradedIdeal, ModuleIdealLimits, PolynomialIdeal},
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

    /// Transfer the primary ideal and its associated prime without cloning.
    pub fn into_pair(self) -> (I, I) {
        (self.primary, self.associated_prime)
    }
}

type PrimaryPair = PrimaryComponent<GradedIdeal>;

/// Deterministic work bounds for exact primary decomposition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimaryDecompositionLimits {
    ideal: ModuleIdealLimits,
    factorization: MultivariateFactorizationLimits,
    max_localizations: usize,
    max_separator_attempts: usize,
    max_saturation_exponent: usize,
    max_components: usize,
}

impl Default for PrimaryDecompositionLimits {
    fn default() -> Self {
        Self {
            ideal: ModuleIdealLimits::default(),
            factorization: MultivariateFactorizationLimits::default(),
            max_localizations: 4_096,
            max_separator_attempts: 4_096,
            max_saturation_exponent: 65_536,
            max_components: 65_536,
        }
    }
}

impl PrimaryDecompositionLimits {
    /// Removes work budgets; representation and allocation limits still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            ideal: ModuleIdealLimits::unbounded(),
            factorization: MultivariateFactorizationLimits::unbounded(),
            max_localizations: usize::MAX,
            max_separator_attempts: usize::MAX,
            max_saturation_exponent: usize::MAX,
            max_components: usize::MAX,
        }
    }

    /// Sets the limits for each Gröbner computation and ideal operation.
    #[must_use]
    pub const fn with_ideal_limits(mut self, limits: ModuleIdealLimits) -> Self {
        self.ideal = limits;
        self
    }

    /// Sets the limits for each exact eliminant factorization.
    /// The univariate degree bound also limits each coordinate degree of a nonmonomial
    /// principal generator when computing its radical.
    #[must_use]
    pub const fn with_factorization_limits(
        mut self,
        limits: MultivariateFactorizationLimits,
    ) -> Self {
        self.factorization = limits;
        self
    }

    /// Sets the maximum number of GTZ localization stages.
    #[must_use]
    pub const fn with_max_localizations(mut self, limit: usize) -> Self {
        self.max_localizations = limit;
        self
    }

    /// Sets the maximum number of separating linear forms tried per generic fiber.
    #[must_use]
    pub const fn with_max_separator_attempts(mut self, limit: usize) -> Self {
        self.max_separator_attempts = limit;
        self
    }

    /// Sets the highest power searched for each GTZ saturation split.
    #[must_use]
    pub const fn with_max_saturation_exponent(mut self, limit: usize) -> Self {
        self.max_saturation_exponent = limit;
        self
    }

    /// Bound both pending and emitted primary components, before minimization.
    #[must_use]
    pub const fn with_max_components(mut self, limit: usize) -> Self {
        self.max_components = limit;
        self
    }

    fn check_components(&self, count: usize) -> Result<()> {
        if count > self.max_components {
            return Err(limit("primary components", self.max_components));
        }
        Ok(())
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
        radical(self.graded(), limits).map(Self::from_graded)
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
        Ok(decompose(self.graded(), &[], limits)?
            .into_iter()
            .map(|pair| PrimaryComponent {
                primary: Self::from_graded(pair.primary),
                associated_prime: Self::from_graded(pair.associated_prime),
            })
            .collect())
    }

    /// All associated primes, including embedded primes.
    pub fn associated_primes(&self) -> Result<Vec<Self>> {
        Ok(primes(self.primary_decomposition()?))
    }

    /// Inclusion-minimal associated primes.
    pub fn minimal_primes(&self) -> Result<Vec<Self>> {
        minimal(self.associated_primes()?, |a, b| {
            for g in a.generators() {
                if !b.contains(&g)? {
                    return Ok(false);
                }
            }
            Ok(true)
        })
    }
}

impl ParametricIdeal {
    fn decomposition_limits(&self) -> PrimaryDecompositionLimits {
        PrimaryDecompositionLimits::default().with_ideal_limits(self.module_limits())
    }

    /// Compute the radical over Q(parameters), without specializing the parameters.
    pub fn radical(&self) -> Result<Self> {
        self.radical_with_limits(self.decomposition_limits())
    }

    /// Use a square-free principal generator, Seidenberg, or GTZ as appropriate.
    pub fn radical_with_limits(&self, limits: PrimaryDecompositionLimits) -> Result<Self> {
        let lex = self.groebner_basis_with_limits(MonomialOrder::Lex, limits.ideal.groebner)?;
        if lex.is_unit_ideal() || lex.is_zero() {
            return Ok(lex);
        }
        let bound = limits.factorization.univariate.max_degree;
        if lex.basis_terms().take(2).count() == 1 {
            let g = &lex.primitive_generators()?[0];
            if g.term_count() > 1
                && g.terms().any(|(m, _)| {
                    m.iter()
                        .zip(g.variables())
                        .any(|(&e, v)| e as usize > bound && lex.variables().contains(v))
                })
            {
                return Err(limit("principal radical coordinate degree", bound));
            }
            // A primitive polynomial has no parameter-only factors. Its square-free
            // support in Q[t,x] therefore remains the square-free support in K[x].
            return lex.derive(vec![square_free_part(g)?], lex.variables());
        }
        if lex.is_zero_dimensional() {
            return lex
                .zero_dimensional_radical_with_limits(RadicalLimits::new(limits.ideal, bound));
        }
        let contracted = lex.contraction_with_limits(limits.ideal)?;
        let components = decompose(contracted.graded(), lex.parameters(), limits)?;
        let radical = intersect_primes(contracted.graded(), components, limits.ideal)?;
        lex.localize(&PolynomialIdeal::from_graded(radical))
    }

    /// Compute an irredundant primary decomposition over the declared field.
    pub fn primary_decomposition(&self) -> Result<Vec<PrimaryComponent<Self>>> {
        self.primary_decomposition_with_limits(self.decomposition_limits())
    }

    /// The zero-dimensional path stays over K. In higher dimensions build
    /// the contracted model and keep the original parameters inverted at every split.
    pub fn primary_decomposition_with_limits(
        &self,
        limits: PrimaryDecompositionLimits,
    ) -> Result<Vec<PrimaryComponent<Self>>> {
        let lex = self.groebner_basis_with_limits(MonomialOrder::Lex, limits.ideal.groebner)?;
        if lex.is_unit_ideal() {
            return Ok(Vec::new());
        }
        limits.check_components(1)?;
        if lex.is_zero() {
            return Ok(vec![PrimaryComponent {
                primary: lex.clone(),
                associated_prime: lex,
            }]);
        }
        if lex.is_zero_dimensional() {
            if limits.max_localizations == 0 {
                return Err(limit("primary localization stages", 0));
            }
            let components = fiber::decompose(&lex, limits)?;
            let mut intersection = components[0].primary.clone();
            for component in &components[1..] {
                intersection = intersection.intersection(&component.primary)?;
            }
            if !intersection.same_basis(&lex) {
                return Err(CommutativeAlgebraError::Invariant(
                    "primary intersection differs from input",
                ));
            }
            return Ok(components);
        }
        let contracted = lex.contraction_with_limits(limits.ideal)?;
        decompose(contracted.graded(), lex.parameters(), limits)?
            .into_iter()
            .map(|component| {
                Ok(PrimaryComponent {
                    primary: lex.localize(&PolynomialIdeal::from_graded(component.primary))?,
                    associated_prime: lex
                        .localize(&PolynomialIdeal::from_graded(component.associated_prime))?,
                })
            })
            .collect()
    }

    /// All associated primes, including embedded primes.
    pub fn associated_primes(&self) -> Result<Vec<Self>> {
        Ok(primes(self.primary_decomposition()?))
    }

    /// Inclusion-minimal associated primes.
    pub fn minimal_primes(&self) -> Result<Vec<Self>> {
        minimal(self.associated_primes()?, |a, b| {
            for g in a.generators()? {
                if !b.normal_form(&g)?.is_zero() {
                    return Ok(false);
                }
            }
            Ok(true)
        })
    }
}

fn primes<I>(components: Vec<PrimaryComponent<I>>) -> Vec<I> {
    components
        .into_iter()
        .map(|component| component.associated_prime)
        .collect()
}

fn minimal<I>(primes: Vec<I>, contained: impl Fn(&I, &I) -> Result<bool>) -> Result<Vec<I>> {
    let mut minimal = vec![true; primes.len()];
    for (i, candidate) in primes.iter().enumerate() {
        symrs_core::check_cancelled()?;
        for (j, other) in primes.iter().enumerate() {
            if i != j && contained(other, candidate)? {
                minimal[i] = false;
                break;
            }
        }
    }
    Ok(primes
        .into_iter()
        .zip(minimal)
        .filter_map(|(prime, keep)| keep.then_some(prime))
        .collect())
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
    if !ideal.is_unit_ideal() && !ideal.graded().is_zero_dimensional() {
        return Err(CommutativeAlgebraError::NotZeroDimensional);
    }
    ideal.primary_decomposition_with_limits(limits)
}

fn radical(ideal: &GradedIdeal, limits: PrimaryDecompositionLimits) -> Result<GradedIdeal> {
    symrs_core::check_cancelled()?;
    if let [generator] = ideal.generators().as_slice() {
        return principal_radical(ideal, generator, limits);
    }
    let components = decompose(ideal, &[], limits)?;
    intersect_primes(ideal, components, limits.ideal)
}

fn intersect_primes(
    ideal: &GradedIdeal,
    components: Vec<PrimaryPair>,
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal> {
    let unit = ideal.derive([Polynomial::one()], limits)?;
    components.into_iter().try_fold(unit, |radical, component| {
        intersect(&radical, &component.associated_prime, limits)
    })
}

fn principal_radical(
    ideal: &GradedIdeal,
    generator: &Polynomial,
    limits: PrimaryDecompositionLimits,
) -> Result<GradedIdeal> {
    // A monomial GCD never enters pseudo-division, even with very large exponents.
    if generator.term_count() == 1 {
        return Ok(ideal.derive([square_free_part(generator)?], limits.ideal)?);
    }
    let bound = limits.factorization.univariate.max_degree;
    if generator
        .terms()
        .any(|(powers, _)| powers.iter().any(|&power| power as usize > bound))
    {
        return Err(limit("principal radical coordinate degree", bound));
    }

    // In characteristic zero, (f) : (∂₁f, …, ∂ₙf) = (f / gcd(f, ∂₁f, …, ∂ₙf)).
    // Use bounded elimination rather than the unbudgeted exact GCD fallback.
    let mut radical = ideal.derive([Polynomial::one()], limits.ideal)?;
    for index in 0..generator.variables().len() {
        symrs_core::check_cancelled()?;
        let terms = generator.terms().filter_map(|(powers, coefficient)| {
            let degree = powers[index];
            let reduced = degree.checked_sub(1)?;
            let mut derivative = powers.to_vec();
            derivative[index] = reduced;
            Some((derivative, coefficient * BigInt::from(degree)))
        });
        let partial = polynomial(generator.variables(), terms)?;
        let quotient = principal_quotient(ideal, &partial, limits.ideal)?;
        radical = intersect(&radical, &quotient, limits.ideal)?;
        if radical.equals(ideal)? {
            break;
        }
    }
    Ok(radical)
}

fn decompose(
    ideal: &GradedIdeal,
    base: &[Symbol],
    limits: PrimaryDecompositionLimits,
) -> Result<Vec<PrimaryPair>> {
    symrs_core::check_cancelled()?;
    if ideal.is_unit_ideal() {
        return Ok(Vec::new());
    }
    limits.check_components(1)?;
    if ideal.is_zero() {
        return Ok(vec![PrimaryPair {
            primary: ideal.clone(),
            associated_prime: ideal.clone(),
        }]);
    }

    let mut vertical = ideal.clone();
    let mut components = Vec::new();
    for _ in 0..limits.max_localizations {
        symrs_core::check_cancelled()?;
        let localization = Localization::for_ideal(&vertical, base, limits.ideal)?;
        let h = localization.specializer(&vertical, limits.ideal)?;
        let horizontal = saturate(&vertical, &h, limits.ideal)?;
        components.extend(localization.primary_components(&horizontal, limits)?);
        limits.check_components(components.len())?;
        if horizontal.equals(&vertical)? {
            verify_and_minimize(ideal, &mut components, limits.ideal)?;
            return Ok(components);
        }
        vertical = vertical_split(&vertical, &horizontal, &h, limits)?;
        if !base.is_empty() {
            // Adding h^m can create components supported solely over special
            // parameter values. Remove them before choosing the next independent set.
            let ground = Localization::new(&vertical, base.to_vec());
            let denominator = ground.specializer(&vertical, limits.ideal)?;
            vertical = saturate(&vertical, &denominator, limits.ideal)?;
        }
    }
    Err(limit(
        "primary localization stages",
        limits.max_localizations,
    ))
}

fn vertical_split(
    ideal: &GradedIdeal,
    horizontal: &GradedIdeal,
    h: &Polynomial,
    limits: PrimaryDecompositionLimits,
) -> Result<GradedIdeal> {
    let mut residues = horizontal.generators();
    let mut power = Polynomial::one();
    for _ in 0..limits.max_saturation_exponent {
        symrs_core::check_cancelled()?;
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
    input: &GradedIdeal,
    components: &mut Vec<PrimaryPair>,
    limits: ModuleIdealLimits,
) -> Result<()> {
    let mut distinct: Vec<PrimaryPair> = Vec::new();
    for component in components.drain(..) {
        symrs_core::check_cancelled()?;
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
                other.primary = intersect(&other.primary, &component.primary, limits)?;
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
        symrs_core::check_cancelled()?;
        let prefix = prefixes.last().expect("prefix starts with the whole ring");
        prefixes.push(intersect(prefix, &component.primary, limits)?);
    }
    if !prefixes.pop().expect("full intersection").equals(input)? {
        return Err(CommutativeAlgebraError::Invariant(
            "primary intersection differs from input",
        ));
    }
    let mut suffix = unit;
    for (component, prefix) in distinct.into_iter().zip(prefixes).rev() {
        symrs_core::check_cancelled()?;
        let without_component = intersect(&prefix, &suffix, limits)?;
        if !without_component.equals(input)? {
            suffix = intersect(&suffix, &component.primary, limits)?;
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
    fn new(ideal: &GradedIdeal, parameters: Vec<Symbol>) -> Self {
        let dependent = ideal
            .coordinate_symbols()
            .filter(|x| !parameters.contains(x))
            .cloned()
            .collect();
        Self {
            dependent,
            parameters,
        }
    }

    fn for_ideal(ideal: &GradedIdeal, base: &[Symbol], limits: ModuleIdealLimits) -> Result<Self> {
        if ideal.is_zero_dimensional() {
            return Ok(Self::new(ideal, Vec::new()));
        }
        // The input is contracted over Q[base], so base is independent. A
        // maximal extension U supplies a finite fiber over Q(base, U).
        let mut parameters = base.to_vec();
        for candidate in ideal.coordinate_symbols().filter(|x| !base.contains(x)) {
            symrs_core::check_cancelled()?;
            parameters.push(candidate.clone());
            let order = ideal
                .coordinate_symbols()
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
        Ok(Self::new(ideal, parameters))
    }

    fn specializer(&self, ideal: &GradedIdeal, limits: ModuleIdealLimits) -> Result<Polynomial> {
        if self.parameters.is_empty() {
            return Ok(Polynomial::one());
        }
        let order = self
            .dependent
            .iter()
            .chain(&self.parameters)
            .cloned()
            .collect::<Vec<_>>();
        let basis = block_basis(ideal, &order, limits)?;
        // A block basis can have nonprimitive rows. Its leading coefficients
        // account for every inversion needed to turn it into a monic basis.
        let mut h = Polynomial::one();
        for g in &basis {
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
            h = lcm(h, &coefficient, limits)?;
        }
        Ok(h)
    }

    fn primary_components(
        &self,
        ideal: &GradedIdeal,
        limits: PrimaryDecompositionLimits,
    ) -> Result<Vec<PrimaryPair>> {
        let generic = ParametricIdeal::from_polynomials(
            ideal.generators(),
            &self.dependent,
            &self.parameters,
            limits.ideal.groebner,
        )?;
        if generic.is_unit_ideal() || generic.is_zero() || !generic.is_zero_dimensional() {
            return Err(CommutativeAlgebraError::Invariant(
                "expected proper finite generic fiber",
            ));
        }
        fiber::decompose(&generic, limits)?
            .into_iter()
            .map(|component| {
                let primary = component.primary.contraction_with_limits(limits.ideal)?;
                let prime = if component.primary.same_basis(&component.associated_prime) {
                    primary.clone()
                } else {
                    component
                        .associated_prime
                        .contraction_with_limits(limits.ideal)?
                };
                Ok(PrimaryPair {
                    primary: primary.graded().clone(),
                    associated_prime: prime.graded().clone(),
                })
            })
            .collect()
    }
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
                MultivariateFactorizationResource::EvaluationPoints => {
                    "primary factorization evaluation points"
                }
                MultivariateFactorizationResource::LiftWork => "primary factorization lift work",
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
    ideal: &GradedIdeal,
    ordered: &[Symbol],
    limits: ModuleIdealLimits,
) -> Result<Vec<Polynomial>> {
    if ordered.is_sorted() {
        let lex = ideal.ordered_basis(MonomialOrder::Lex, limits.groebner)?;
        return Ok(lex.cloned_polynomials_where(|_| true));
    }
    let internal = lex_symbols(ordered.len());
    let rows = ideal
        .presentation()
        .iter()
        .map(|g| rename(g, ordered, &internal))
        .collect::<Result<Vec<_>>>()?;
    let lex = crate::GroebnerBasis::compute_with_limits(rows, limits.groebner)?;
    lex.map_polynomials(|g| rename(g, &internal, ordered))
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
    ideal: &GradedIdeal,
    equations: impl IntoIterator<Item = Polynomial>,
    limits: ModuleIdealLimits,
) -> Result<GradedIdeal> {
    Ok(ideal.derive(ideal.generators().into_iter().chain(equations), limits)?)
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
    fn principal_radical_bounds_sparse_degree_before_division() {
        let x = var("x");
        let bound = 65_536;
        let mut limits = PrimaryDecompositionLimits::default();
        limits.factorization.univariate.max_degree = bound;
        let sparse = ideal(
            [Expr::add([
                pow(&x, bound as u32 + 1),
                x.clone(),
                Expr::integer(1),
            ])],
            &[&x],
        );
        assert!(matches!(
            sparse.radical_with_limits(limits),
            Err(CommutativeAlgebraError::Limit {
                resource: "principal radical coordinate degree",
                limit
            }) if limit == bound
        ));
        let monomial = ideal([pow(&x, 1 << 30)], &[&x]);
        let expected = ideal([x.clone()], &[&x]);
        assert!(
            monomial
                .radical_with_limits(limits)
                .unwrap()
                .equals(&expected)
                .unwrap()
        );
    }

    #[test]
    fn principal_radical_uses_all_partials_and_respects_degree_limits() {
        let x = var("x");
        let y = var("y");
        let ring = [&x, &y];
        let base = Expr::add([x.clone(), Expr::integer(1)]);
        let input = ideal([mul(&pow(&base, 2), &pow(&y, 3))], &ring);
        let mut factorization = MultivariateFactorizationLimits::default();
        factorization.univariate.max_degree = 2;
        let limits = PrimaryDecompositionLimits::default().with_factorization_limits(factorization);
        assert!(matches!(
            input.radical_with_limits(limits),
            Err(CommutativeAlgebraError::Limit {
                resource: "principal radical coordinate degree",
                limit: 2
            })
        ));
        factorization.univariate.max_degree = 3;
        let result = input
            .radical_with_limits(limits.with_factorization_limits(factorization))
            .unwrap();
        assert!(result.equals(&ideal([mul(&base, &y)], &ring)).unwrap());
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
