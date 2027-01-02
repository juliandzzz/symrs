//! Primitive-element representations of finite affine schemes over the rationals.

use num_rational::BigRational;
use num_traits::{One, ToPrimitive};
use symrs_core::Symbol;

use super::CurveError;
use crate::factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome,
    factor_univariate_polynomial_with_limits,
};
use crate::ideal::commutative::{
    CommutativeAlgebraError, HilbertLimits, RadicalLimits, zero_dimensional_radical_with_limits,
};
use crate::ideal::groebner::{GroebnerBasis, GroebnerBasisError, MonomialOrder};
use crate::ideal::ideals::{ModuleIdealError, ModuleIdealLimits, PolynomialIdeal};
use crate::polynomial::Polynomial;
use crate::rational::univariate::UniPolynomial;

/// Work bounds for computing the support of a finite affine ideal.
#[derive(Clone, Copy, Debug)]
pub struct ClosedPointLimits {
    max_input_degree: u64,
    max_degree: usize,
    max_separator_attempts: usize,
    ideal: ModuleIdealLimits,
    hilbert: HilbertLimits,
    factorization: FactorizationLimits,
}

impl Default for ClosedPointLimits {
    fn default() -> Self {
        Self {
            max_input_degree: 4_096,
            max_degree: 65_536,
            max_separator_attempts: 65_536,
            ideal: ModuleIdealLimits::default(),
            hilbert: HilbertLimits::default(),
            factorization: FactorizationLimits::default(),
        }
    }
}

impl ClosedPointLimits {
    /// Removes work budgets, subject to representation and allocation limits.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_input_degree: u64::MAX,
            max_degree: usize::MAX,
            max_separator_attempts: usize::MAX,
            ideal: ModuleIdealLimits::unbounded(),
            hilbert: HilbertLimits::unbounded(),
            factorization: FactorizationLimits::unbounded(),
        }
    }

    /// Configures the factorization of the separating eliminant.
    #[must_use]
    pub const fn with_factorization_limits(mut self, limits: FactorizationLimits) -> Self {
        self.factorization = limits;
        self
    }

    /// Configures ideal construction and radicalization.
    #[must_use]
    pub const fn with_ideal_limits(mut self, limits: ModuleIdealLimits) -> Self {
        self.ideal = limits;
        self
    }

    /// Configures the radical quotient dimension computation.
    #[must_use]
    pub const fn with_hilbert_limits(mut self, limits: HilbertLimits) -> Self {
        self.hilbert = limits;
        self
    }

    /// Bounds the total degree of the input generators.
    #[must_use]
    pub const fn with_max_input_degree(mut self, degree: u64) -> Self {
        self.max_input_degree = degree;
        self
    }

    /// Bounds both the radical quotient dimension and radicalization eliminants.
    #[must_use]
    pub const fn with_max_degree(mut self, degree: usize) -> Self {
        self.max_degree = degree;
        self
    }

    /// Bounds the number of linear forms tested for shape position.
    #[must_use]
    pub const fn with_max_separator_attempts(mut self, attempts: usize) -> Self {
        self.max_separator_attempts = attempts;
        self
    }
}

/// A closed point represented by a residue field and its coordinate residues.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedPoint<const N: usize = 2> {
    modulus: UniPolynomial,
    coordinates: [UniPolynomial; N],
}

impl<const N: usize> ClosedPoint<N> {
    /// The monic irreducible polynomial of the separating primitive element.
    pub fn modulus(&self) -> &UniPolynomial {
        &self.modulus
    }

    /// The residues in input coordinate order, reduced modulo the modulus.
    pub fn coordinates(&self) -> &[UniPolynomial; N] {
        &self.coordinates
    }

    /// The number of geometric points represented by this rational closed point.
    pub fn degree(&self) -> usize {
        self.modulus.coefficients().len() - 1
    }
}

/// Returns all closed points of a finite affine scheme, ignoring multiplicity.
///
/// A unit ideal gives an empty support; a positive-dimensional scheme is rejected.
pub fn closed_points<const N: usize>(
    generators: &[Polynomial],
    variables: &[Symbol; N],
    limits: ClosedPointLimits,
) -> Result<Vec<ClosedPoint<N>>, CurveError> {
    symrs_core::check_cancelled()?;
    for g in generators {
        if g.terms().any(|(powers, _)| {
            powers.iter().map(|&power| u64::from(power)).sum::<u64>() > limits.max_input_degree
        }) {
            return Err(CurveError::LimitExceeded("closed point input degree"));
        }
    }
    let ideal = PolynomialIdeal::new_with_limits(
        generators.iter().cloned(),
        variables.iter().cloned(),
        limits.ideal,
    )
    .map_err(ideal_error)?;
    if ideal.is_unit_ideal() {
        return Ok(Vec::new());
    }
    let radical = zero_dimensional_radical_with_limits(
        &ideal,
        RadicalLimits::new(limits.ideal, limits.max_degree),
    )
    .map_err(commutative_error)?;
    let degree = radical
        .hilbert_series_with_limits(limits.hilbert)
        .map_err(commutative_error)?
        .degree()
        .to_usize()
        .filter(|&degree| degree <= limits.max_degree)
        .ok_or(CurveError::LimitExceeded("closed point quotient dimension"))?;
    let last = variables
        .iter()
        .map(Symbol::name)
        .max()
        .ok_or(CurveError::InvalidInput("expected at least one coordinate"))?;
    let primitive = Symbol::new(format!("{last}_primitive"));
    let t = UniPolynomial::monomial(1, BigRational::one()).to_polynomial(&primitive);
    let generators = radical.generators();

    for k in 0..limits.max_separator_attempts {
        symrs_core::check_cancelled()?;
        // On the moment curve every pair of distinct points rules out only finitely many k.
        let mut relation = t.clone();
        let mut weight = BigRational::one();
        for variable in variables {
            relation -= UniPolynomial::monomial(1, weight.clone()).to_polynomial(variable);
            weight *= num_bigint::BigInt::from(k);
        }
        let shape = PolynomialIdeal::new_with_limits(
            generators.iter().cloned().chain([relation]),
            variables.iter().cloned().chain([primitive.clone()]),
            limits.ideal,
        )
        .map_err(ideal_error)?
        .groebner_basis(MonomialOrder::Lex)
        .map_err(ideal_error)?;
        let eliminant = shape
            .univariate_eliminant(&primitive)
            .ok_or(CurveError::Arithmetic("missing closed point eliminant"))?;
        // Equality of degrees certifies that Q[t] is the entire radical quotient.
        if UniPolynomial::sparse_degree(eliminant, &primitive)
            .map_err(|_| CurveError::Arithmetic("non-univariate closed point eliminant"))?
            == Some(degree)
        {
            return shape_points(
                &shape,
                eliminant,
                &primitive,
                variables,
                degree,
                limits.factorization,
            );
        }
    }
    Err(CurveError::LimitExceeded("closed point separator attempts"))
}

fn shape_points<const N: usize>(
    shape: &GroebnerBasis,
    eliminant: &Polynomial,
    primitive: &Symbol,
    variables: &[Symbol; N],
    degree: usize,
    limits: FactorizationLimits,
) -> Result<Vec<ClosedPoint<N>>, CurveError> {
    let coordinate = UniPolynomial::monomial(1, BigRational::one());
    let residue = |variable: &Symbol| {
        let remainder = shape
            .normal_form(&coordinate.to_polynomial(variable))
            .map_err(|error| ideal_error(error.into()))?;
        UniPolynomial::from_polynomial(&remainder, primitive, degree)
            .map_err(|_| CurveError::Arithmetic("invalid closed point coordinate remainder"))
    };
    let coordinates: [UniPolynomial; N] = variables
        .iter()
        .map(residue)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .expect("one residue per coordinate");
    let factors =
        match factor_univariate_polynomial_with_limits(eliminant, limits).map_err(|error| {
            match error {
                FactorizationError::Cancelled(e) => e.into(),
                _ => CurveError::Arithmetic("closed point eliminant factorization"),
            }
        })? {
            FactorizationOutcome::Complete(factors) => factors,
            FactorizationOutcome::ResourceExhausted(_) => {
                return Err(CurveError::LimitExceeded(
                    "closed point eliminant factorization",
                ));
            }
            _ => {
                return Err(CurveError::Arithmetic(
                    "invalid closed point eliminant factorization",
                ));
            }
        };
    factors
        .factors()
        .iter()
        .map(|factor| {
            let modulus = UniPolynomial::from_polynomial(factor.polynomial(), primitive, degree)
                .map_err(|_| CurveError::Arithmetic("invalid closed point residue field"))?;
            let coordinates = coordinates
                .each_ref()
                .map(|coordinate| coordinate.div_rem(&modulus).expect("irreducible modulus").1);
            Ok(ClosedPoint {
                modulus,
                coordinates,
            })
        })
        .collect()
}

pub(super) fn ideal_error(error: ModuleIdealError) -> CurveError {
    match error {
        ModuleIdealError::Cancelled(e)
        | ModuleIdealError::Groebner(GroebnerBasisError::Cancelled(e)) => e.into(),
        ModuleIdealError::DuplicateRingVariable(_) | ModuleIdealError::UndeclaredVariable(_) => {
            CurveError::InvalidInput("expected distinct declared closed point variables")
        }
        ModuleIdealError::ResourceLimit { .. }
        | ModuleIdealError::Groebner(GroebnerBasisError::ResourceLimit { .. }) => {
            CurveError::LimitExceeded("closed point ideal computation")
        }
        _ => CurveError::Arithmetic("closed point ideal computation"),
    }
}

pub(super) fn commutative_error(error: CommutativeAlgebraError) -> CurveError {
    match error {
        CommutativeAlgebraError::Cancelled(e)
        | CommutativeAlgebraError::Groebner(GroebnerBasisError::Cancelled(e)) => e.into(),
        CommutativeAlgebraError::NotZeroDimensional => {
            CurveError::InvalidInput("closed point scheme has positive dimension")
        }
        CommutativeAlgebraError::Limit { resource, .. } => CurveError::LimitExceeded(resource),
        CommutativeAlgebraError::Ideal(error) => ideal_error(error),
        CommutativeAlgebraError::Groebner(GroebnerBasisError::ResourceLimit { .. }) => {
            CurveError::LimitExceeded("closed point Gröbner computation")
        }
        _ => CurveError::Arithmetic("closed point commutative algebra computation"),
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::*;

    #[test]
    fn separates_nonprimitive_coordinates_in_input_order() {
        let variables = [Symbol::new("z"), Symbol::new("a")];
        let two = BigRational::from_integer(2.into());
        let three = BigRational::from_integer(3.into());
        let generators = [
            (&UniPolynomial::monomial(2, BigRational::one())
                - UniPolynomial::constant(two.clone()))
            .to_polynomial(&variables[0]),
            (&UniPolynomial::monomial(2, BigRational::one())
                - UniPolynomial::constant(three.clone()))
            .to_polynomial(&variables[1]),
        ];
        let limits = ClosedPointLimits::default();
        assert_eq!(
            closed_points(
                &generators,
                &variables,
                limits.with_max_separator_attempts(1)
            ),
            Err(CurveError::LimitExceeded("closed point separator attempts"))
        );
        let points = closed_points(&generators, &variables, limits).unwrap();
        assert_eq!(points.len(), 1);
        let point = &points[0];
        assert_eq!(point.degree(), 4);
        let [x, y] = point.coordinates();
        let residue = |p: UniPolynomial| p.div_rem(point.modulus()).unwrap().1;
        assert_eq!(residue(x * x), UniPolynomial::constant(two));
        assert_eq!(residue(y * y), UniPolynomial::constant(three));
        assert_eq!(x + y, UniPolynomial::monomial(1, BigRational::one()));
    }

    #[test]
    fn radicalizes_and_factors_a_scheme_with_multiple_residue_degrees() {
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let t = UniPolynomial::monomial(1, BigRational::one());
        let x = t.to_polynomial(&variables[0]);
        let y = t.to_polynomial(&variables[1]);
        let generators = [
            x.mul(&x).unwrap().mul(&(&x - Polynomial::one())).unwrap(),
            y.mul(&y).unwrap() - &x - &x,
        ];
        let points = closed_points(&generators, &variables, ClosedPointLimits::default()).unwrap();
        assert_eq!(
            points.iter().map(ClosedPoint::degree).collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(points[0].coordinates().iter().all(UniPolynomial::is_zero));
        let [x, y] = points[1].coordinates();
        assert_eq!(x, &UniPolynomial::one());
        assert_eq!(
            (y * y)
                .div_rem(points[1].modulus())
                .unwrap()
                .1
                .coefficient(0),
            BigRational::from_integer(2.into())
        );
    }

    #[test]
    fn distinguishes_empty_positive_dimensional_and_bounded_schemes() {
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let limits = ClosedPointLimits::default();
        let x = UniPolynomial::monomial(1, BigRational::one()).to_polynomial(&variables[0]);
        assert!(
            closed_points(&[Polynomial::one()], &variables, limits)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            closed_points(&[x], &variables, limits),
            Err(CurveError::InvalidInput(
                "closed point scheme has positive dimension"
            ))
        );
        let polynomial =
            UniPolynomial::from_coefficients([BigRational::zero(), BigRational::one()]);
        let generators = variables
            .each_ref()
            .map(|variable| polynomial.to_polynomial(variable));
        assert_eq!(
            closed_points(&generators, &variables, limits.with_max_input_degree(0)),
            Err(CurveError::LimitExceeded("closed point input degree"))
        );
    }
}
