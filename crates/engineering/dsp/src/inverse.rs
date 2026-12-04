use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError,
    FactorizationError, FactorizationOutcome, FactorizationResource, PolynomialConversionError,
    RationalFunction, UniPolynomial, factor_univariate_polynomial,
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::{RegionOfConvergence, magnitude};

pub(super) const MAX_DEGREE: usize = 64;
pub(super) const MAX_COEFFICIENT_BITS: u64 = 16_384;
const MAX_SAMPLES: usize = 4096;
const MAX_SAMPLE_BITS: u64 = 65_536;

#[derive(Debug, Error)]
pub enum RationalZError {
    #[error("rational Z-transform coefficients must be in Q, with no variables other than z")]
    NonRationalCoefficient,
    #[error("rational Z-transform degree {0} exceeds {MAX_DEGREE}")]
    DegreeLimit(usize),
    #[error("rational Z-transform coefficients exceed {MAX_COEFFICIENT_BITS} bits")]
    CoefficientLimit,
    #[error("numerator degree exceeds denominator degree; the transform is not causal")]
    NonCausal,
    #[error("requested {0} samples, exceeding {MAX_SAMPLES}")]
    SampleLimit(usize),
    #[error("exact sample {0} exceeds {MAX_SAMPLE_BITS} bits")]
    SampleCoefficientLimit(usize),
    #[error("the zero transfer function has no finite set of zeros")]
    IndeterminateZeros,
    #[error("factorization exhausted {resource} (limit {limit})")]
    FactorizationLimit {
        resource: FactorizationResource,
        limit: u64,
    },
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    AlgebraicRoot(#[from] ExtensionError),
}

/// A reduced rational unilateral transform over `Q(z)`, proper at infinity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CausalRational {
    variable: Symbol,
    numerator: UniPolynomial,
    denominator: UniPolynomial,
}

/// An exact rational or algebraic pole/zero and its multiplicity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Pole {
    location: Expr,
    multiplicity: usize,
}

/// Partial fractions at exact poles, interpreted as a causal sequence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InverseZTransform {
    direct: BigRational,
    fractions: Vec<PrincipalPart>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PrincipalPart {
    pole: Pole,
    residues: Vec<Expr>,
}

/// Computes the exact causal inverse of a reduced transfer over `Q(z)`.
/// The constant polynomial quotient supplies sample zero; the principal
/// parts provide the remaining terms, including repeated poles.
pub fn inverse_z_transform(
    transfer: &RationalFunction,
    variable: &Symbol,
) -> Result<InverseZTransform, RationalZError> {
    CausalRational::new(transfer, variable)?.into_inverse()
}

impl CausalRational {
    /// Checks the degree, coefficient and causality bounds of a reduced transfer.
    pub fn new(transfer: &RationalFunction, variable: &Symbol) -> Result<Self, RationalZError> {
        let numerator = dense(transfer.numerator(), variable)?;
        let denominator = dense(transfer.denominator(), variable)?;
        if numerator.degree() > denominator.degree() {
            return Err(RationalZError::NonCausal);
        }
        Ok(Self {
            variable: variable.clone(),
            numerator,
            denominator,
        })
    }

    /// The finite poles of the reduced transfer, with multiplicities.
    pub fn poles(&self) -> Result<Vec<Pole>, RationalZError> {
        polynomial_roots(&self.denominator, &self.variable)
    }

    /// The finite zeros of the reduced transfer, with multiplicities.
    pub fn zeros(&self) -> Result<Vec<Pole>, RationalZError> {
        polynomial_roots(&self.numerator, &self.variable)
    }

    /// Computes `count` exact impulse samples without factoring the denominator.
    pub fn impulse_series(&self, count: usize) -> Result<Vec<BigRational>, RationalZError> {
        if count > MAX_SAMPLES {
            return Err(RationalZError::SampleLimit(count));
        }
        // The reduced RationalFunction denominator is monic.
        let degree = degree(&self.denominator);
        let coefficients: Vec<_> = (0..degree)
            .rev()
            .map(|k| self.denominator.coefficient(k))
            .collect();
        let mut output: Vec<BigRational> = Vec::with_capacity(count);
        for n in 0..count {
            let mut sample = if n <= degree {
                self.numerator.coefficient(degree - n)
            } else {
                BigRational::zero()
            };
            for (lag, a) in coefficients.iter().enumerate().take(n) {
                if !a.is_zero() {
                    sample -= a * &output[n - lag - 1];
                }
            }
            if sample.numer().bits().max(sample.denom().bits()) > MAX_SAMPLE_BITS {
                return Err(RationalZError::SampleCoefficientLimit(n));
            }
            output.push(sample);
        }
        Ok(output)
    }

    fn into_inverse(self) -> Result<InverseZTransform, RationalZError> {
        let (direct, proper) = self
            .numerator
            .div_rem(&self.denominator)
            .expect("a rational transform has a nonzero denominator");
        let fractions = factor_roots(&self.denominator, &self.variable)?
            .into_iter()
            .map(|(field, multiplicity)| {
                principal_part(&proper, &self.denominator, &field, multiplicity)
            })
            .collect();
        Ok(InverseZTransform {
            direct: direct.coefficient(0),
            fractions,
        })
    }
}

impl Pole {
    pub fn location(&self) -> &Expr {
        &self.location
    }

    pub fn multiplicity(&self) -> usize {
        self.multiplicity
    }
}

impl InverseZTransform {
    /// The maximal causal ROC of the underlying reduced rational transform.
    pub fn roc(&self) -> RegionOfConvergence {
        if self.fractions.is_empty() {
            return RegionOfConvergence::EntirePlane;
        }
        let mut radii: Vec<_> = self
            .fractions
            .iter()
            .map(|part| magnitude(part.pole.location.clone()))
            .collect();
        radii.sort_unstable();
        radii.dedup();
        let radius = if radii.len() == 1 {
            radii.pop().expect("there is one radius")
        } else if let Some(rational) = radii
            .iter()
            .map(Expr::as_rational)
            .collect::<Option<Vec<_>>>()
        {
            Expr::from_normalized_rational(
                rational.into_iter().max().expect("nonempty radii").clone(),
            )
        } else {
            Expr::apply("max", radii)
        };
        RegionOfConvergence::Exterior(radius)
    }

    /// An exact Z-domain expression of the partial fraction decomposition.
    pub fn partial_fractions(&self, variable: &Symbol) -> Expr {
        let z = Expr::symbol(variable.name());
        let terms = self.fractions.iter().flat_map(|part| {
            let denominator = Expr::add([z.clone(), super::negate(part.pole.location.clone())]);
            part.residues
                .iter()
                .enumerate()
                .filter(|(_, c)| !super::is_zero(c))
                .map(move |(j, coefficient)| {
                    let pole_power = Expr::pow(denominator.clone(), -BigInt::from(j + 1)).expect(
                        "the indeterminate minus a constant pole is nonzero as an expression",
                    );
                    Expr::mul([coefficient.clone(), pole_power])
                })
        });
        Expr::add(std::iter::once(Expr::from_normalized_rational(self.direct.clone())).chain(terms))
    }

    /// The sample `n`; algebraic-root contributions may remain symbolic.
    pub fn sample(&self, n: usize) -> Result<Expr, RationalZError> {
        if n >= MAX_SAMPLES {
            return Err(RationalZError::SampleLimit(n.saturating_add(1)));
        }
        if n == 0 {
            return Ok(Expr::from_normalized_rational(self.direct.clone()));
        }
        Ok(Expr::add(self.fractions.iter().flat_map(|part| {
            part.residues
                .iter()
                .take(n)
                .enumerate()
                .map(move |(j, coefficient)| {
                    // (z-p)^(-j-1) has sample binomial(n-1,j) p^(n-j-1) for n > j.
                    let exponential = if n == j + 1 {
                        Expr::integer(1)
                    } else {
                        Expr::pow(part.pole.location.clone(), n - j - 1)
                            .expect("positive integer power")
                    };
                    Expr::mul([
                        coefficient.clone(),
                        Expr::integer(binomial(n - 1, j)),
                        exponential,
                    ])
                })
        })))
    }
}

fn dense(
    poly: &symrs_algebra::Polynomial,
    variable: &Symbol,
) -> Result<UniPolynomial, RationalZError> {
    let dense =
        UniPolynomial::from_polynomial(poly, variable, MAX_DEGREE).map_err(
            |error| match error {
                PolynomialConversionError::VariableMismatch(_) => {
                    RationalZError::NonRationalCoefficient
                }
                PolynomialConversionError::DegreeLimit { degree, .. } => {
                    RationalZError::DegreeLimit(degree)
                }
            },
        )?;
    if dense.coefficient_bits() > MAX_COEFFICIENT_BITS {
        return Err(RationalZError::CoefficientLimit);
    }
    Ok(dense)
}

fn polynomial_roots(poly: &UniPolynomial, variable: &Symbol) -> Result<Vec<Pole>, RationalZError> {
    Ok(factor_roots(poly, variable)?
        .into_iter()
        .map(|(field, multiplicity)| Pole {
            location: field.generator().to_expr(),
            multiplicity,
        })
        .collect())
}

fn factor_roots(
    poly: &UniPolynomial,
    variable: &Symbol,
) -> Result<Vec<(AlgebraicExtension, usize)>, RationalZError> {
    let factorization = match factor_univariate_polynomial(&poly.to_polynomial(variable))? {
        FactorizationOutcome::Complete(value) => value,
        FactorizationOutcome::Zero => return Err(RationalZError::IndeterminateZeros),
        FactorizationOutcome::ResourceExhausted(bound) => {
            return Err(RationalZError::FactorizationLimit {
                resource: bound.resource,
                limit: bound.limit,
            });
        }
        FactorizationOutcome::Unsupported(_) => unreachable!("polynomial is univariate"),
    };
    let mut roots = Vec::with_capacity(degree(poly));
    for factor in factorization.factors() {
        let poly = UniPolynomial::from_polynomial(factor.polynomial(), variable, MAX_DEGREE)
            .expect("a factor cannot raise the input degree or introduce a variable");
        let coefficients = || (0..=degree(&poly)).map(|k| poly.coefficient(k));
        let multiplicity = factor.multiplicity() as usize;
        let mut real_count = 0;
        for index in 0..degree(&poly) {
            match AlgebraicRoot::new(coefficients(), index) {
                Ok(root) => {
                    roots.push((AlgebraicExtension::from_root(&root), multiplicity));
                    real_count += 1;
                }
                Err(ExtensionError::RootIndexOutOfBounds { .. }) => break,
                Err(error) => return Err(error.into()),
            }
        }
        for index in 0..degree(&poly) - real_count {
            let root = ComplexAlgebraicRoot::new(coefficients(), index)?;
            roots.push((AlgebraicExtension::from_complex_root(&root), multiplicity));
        }
    }
    Ok(roots)
}

fn principal_part(
    numerator: &UniPolynomial,
    denominator: &UniPolynomial,
    field: &AlgebraicExtension,
    multiplicity: usize,
) -> PrincipalPart {
    let root = field.generator();
    let shifted_numerator = shift_at(numerator, &root, multiplicity);
    let shifted_denominator = shift_at(denominator, &root, 2 * multiplicity);
    let (zeros, regular) = shifted_denominator.split_at(multiplicity);
    assert!(
        zeros.iter().all(AlgExtElem::is_zero),
        "the certified root has the factored multiplicity"
    );
    let reciprocal = regular[0].inverse().expect("multiplicity is exact");
    let mut quotients: Vec<AlgExtElem> = Vec::with_capacity(multiplicity);
    for (order, numerator) in shifted_numerator.into_iter().enumerate() {
        let coefficient =
            regular
                .iter()
                .skip(1)
                .zip(quotients.iter().rev())
                .fold(numerator, |acc, (d, q)| {
                    let product = d.mul(q).expect("all Taylor coefficients are in one field");
                    acc.sub(&product)
                        .expect("all Taylor coefficients are in one field")
                });
        let quotient = coefficient
            .mul(&reciprocal)
            .expect("all Taylor coefficients are in one field");
        assert!(
            order != 0 || !quotient.is_zero(),
            "a reduced transfer does not cancel its poles"
        );
        quotients.push(quotient);
    }
    let residues = quotients
        .into_iter()
        .rev()
        .map(|term| term.to_expr())
        .collect();
    PrincipalPart {
        pole: Pole {
            location: root.to_expr(),
            multiplicity,
        },
        residues,
    }
}

fn shift_at(poly: &UniPolynomial, root: &AlgExtElem, count: usize) -> Vec<AlgExtElem> {
    let mut shifted = vec![root.field().zero(); count];
    for k in (0..=degree(poly)).rev() {
        for j in (1..count).rev() {
            let product = shifted[j]
                .mul(root)
                .expect("all Taylor coefficients are in one field");
            shifted[j] = product
                .add(&shifted[j - 1])
                .expect("all Taylor coefficients are in one field");
        }
        let product = shifted[0]
            .mul(root)
            .expect("all Taylor coefficients are in one field");
        shifted[0] = product
            .add(&root.field().from_rational(poly.coefficient(k)))
            .expect("all Taylor coefficients are in one field");
    }
    shifted
}

fn degree(poly: &UniPolynomial) -> usize {
    poly.degree().unwrap_or(0)
}

fn binomial(n: usize, k: usize) -> BigInt {
    (0..k).fold(BigInt::one(), |value, j| value * (n - j) / (j + 1))
}
