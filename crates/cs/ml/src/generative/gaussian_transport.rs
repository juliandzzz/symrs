//! Exact squared Bures–Wasserstein distance and affine Monge transport.
//!
//! Covariances must be nonempty exact rational symmetric positive definite
//! matrices. Diagonal pairs and order-two pairs use closed radical formulas;
//! other pairs use exact spectral interpolation within symbolic matrix and
//! factorization limits. A rational Monge witness can be certified directly.

use num_rational::BigRational;
use symrs::{
    AlgebraicRoot, Expr, FactorizationOutcome, FactorizationResource, Polynomial, Symbol,
    SymbolicExprMatrix, SymbolicMatrixError, UniPolynomial, factor_univariate_polynomial,
    radical_roots,
};
use thiserror::Error;

/// A Gaussian with a nonempty, exact rational symmetric positive definite covariance.
#[derive(Clone, Debug)]
pub struct Gaussian {
    mean: Vec<Expr>,
    covariance: SymbolicExprMatrix,
}

/// The optimal affine map `x ↦ Mx + b` and its squared transport cost.
#[derive(Clone, Debug)]
pub struct GaussianTransport {
    linear: SymbolicExprMatrix,
    offset: Vec<Expr>,
    squared_cost: Expr,
}

/// Rejected inputs or failures in exact matrix operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GaussianTransportError {
    #[error("covariance shape {rows}×{columns} does not match nonempty mean dimension {dimension}")]
    CovarianceShape {
        rows: usize,
        columns: usize,
        dimension: usize,
    },
    #[error("covariance must have unconditional rational entries")]
    NonRationalCovariance,
    #[error("Gaussian dimensions differ: {source_dimension} and {target_dimension}")]
    DimensionMismatch {
        source_dimension: usize,
        target_dimension: usize,
    },
    #[error("Gaussian spectral factorization exceeded the {resource} resource limit ({limit})")]
    SpectralFactorizationLimit {
        resource: FactorizationResource,
        limit: u64,
    },
    #[error("witness shape {rows}×{columns} does not match Gaussian dimension {dimension}")]
    WitnessShape {
        rows: usize,
        columns: usize,
        dimension: usize,
    },
    #[error("Monge witness must have unconditional rational entries")]
    NonRationalWitness,
    #[error("Monge witness does not push the source covariance to the target covariance")]
    InconsistentWitness,
    #[error("point dimension {actual} does not match transport dimension {expected}")]
    PointDimension { actual: usize, expected: usize },
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

impl Gaussian {
    /// Constructs a Gaussian with a validated exact rational covariance.
    ///
    /// Symbolic mean coordinates are assumed to be real on their expression
    /// domains. Reality of symbolic expressions is a caller hypothesis, not a
    /// check performed by this constructor.
    ///
    /// # Errors
    ///
    /// Rejects empty or incompatible shapes and covariances that carry domain
    /// conditions, have nonrational entries, or are not symmetric positive
    /// definite. Matrix resource-limit errors are propagated.
    pub fn new(
        mean: Vec<Expr>,
        covariance: SymbolicExprMatrix,
    ) -> Result<Self, GaussianTransportError> {
        let dimension = mean.len();
        let (rows, columns) = covariance.shape();
        if dimension == 0 || (rows, columns) != (dimension, dimension) {
            return Err(GaussianTransportError::CovarianceShape {
                rows,
                columns,
                dimension,
            });
        }
        if !is_unconditional_rational(&covariance) {
            return Err(GaussianTransportError::NonRationalCovariance);
        }
        covariance.cholesky_decomposition()?;
        Ok(Self { mean, covariance })
    }

    /// Returns exact optimal transport to `target` and its squared cost.
    ///
    /// The cost is `||target.mean − self.mean||²` plus the squared Bures
    /// distance between the covariances. Diagonal and order-two pairs use
    /// closed radical formulas. Higher-order nondiagonal pairs use the
    /// exact spectrum of the covariance product, with indexed real algebraic
    /// roots for irreducible characteristic factors of degree above two.
    ///
    /// An indexed `Root(poly(t), index)` uses `t` as a formal polynomial
    /// indeterminate. Generic [`Expr`] rewrites or substitutions can traverse
    /// that representation; the result is exact but not globally normalized.
    ///
    /// # Errors
    ///
    /// Rejects mismatched dimensions and propagates exact-work limits, including
    /// the symbolic matrix characteristic-polynomial dimension bound.
    /// [`Self::transport_to_with_witness`] does not use this spectral bound.
    pub fn transport_to(&self, target: &Self) -> Result<GaussianTransport, GaussianTransportError> {
        let dimension = self.common_dimension(target)?;
        let (linear, root_trace) =
            if is_diagonal(&self.covariance) && is_diagonal(&target.covariance) {
                diagonal_transport(&self.covariance, &target.covariance)?
            } else if dimension == 2 {
                transport_2x2(&self.covariance, &target.covariance)?
            } else {
                spectral_transport(&self.covariance, &target.covariance)?
            };
        self.finish_transport(target, linear, root_trace)
    }

    /// Certifies a rational symmetric positive definite candidate `M` for the
    /// Monge linear map in any dimension.
    ///
    /// Writing `A` and `B` for the source and target covariances, this checks
    /// `M A M = B` exactly. Thus `A^(1/2) M A^(1/2)` is the principal positive
    /// square root of `A^(1/2) B A^(1/2)`. Its trace is `tr(M A)`, which determines
    /// the squared cost. The API does not accept a symbolic SPD assertion or
    /// assume every rational covariance pair has a rational witness.
    ///
    /// # Errors
    ///
    /// Rejects mismatched dimensions, nonrational or conditional entries, a
    /// nonsymmetric or nonpositive witness, and a failed covariance identity.
    /// Matrix resource-limit errors are propagated.
    pub fn transport_to_with_witness(
        &self,
        target: &Self,
        linear: SymbolicExprMatrix,
    ) -> Result<GaussianTransport, GaussianTransportError> {
        let dimension = self.common_dimension(target)?;
        let (rows, columns) = linear.shape();
        if (rows, columns) != (dimension, dimension) {
            return Err(GaussianTransportError::WitnessShape {
                rows,
                columns,
                dimension,
            });
        }
        if !is_unconditional_rational(&linear) {
            return Err(GaussianTransportError::NonRationalWitness);
        }
        linear.cholesky_decomposition()?;
        let linear_source = linear.mul(&self.covariance)?;
        if linear_source.mul(&linear)? != target.covariance {
            return Err(GaussianTransportError::InconsistentWitness);
        }
        self.finish_transport(target, linear, linear_source.trace()?)
    }

    fn common_dimension(&self, target: &Self) -> Result<usize, GaussianTransportError> {
        let source_dimension = self.mean.len();
        let target_dimension = target.mean.len();
        if source_dimension != target_dimension {
            return Err(GaussianTransportError::DimensionMismatch {
                source_dimension,
                target_dimension,
            });
        }
        Ok(source_dimension)
    }

    fn finish_transport(
        &self,
        target: &Self,
        linear: SymbolicExprMatrix,
        root_trace: Expr,
    ) -> Result<GaussianTransport, GaussianTransportError> {
        let offset = target
            .mean
            .iter()
            .cloned()
            .zip(apply_linear(&linear, &self.mean)?)
            .map(|(target, mapped_source)| difference(target, mapped_source))
            .collect();
        let mean_cost = self.mean.iter().zip(&target.mean).map(|(source, target)| {
            Expr::pow(difference(source.clone(), target.clone()), 2).expect("square is defined")
        });
        let covariance_cost = [
            self.covariance.trace()?,
            target.covariance.trace()?,
            Expr::mul([Expr::integer(-2), root_trace]),
        ];
        let squared_cost = Expr::add(mean_cost.chain(covariance_cost));
        Ok(GaussianTransport {
            linear,
            offset,
            squared_cost,
        })
    }
}

impl GaussianTransport {
    /// Returns the symmetric positive definite linear part `M`.
    pub fn linear(&self) -> &SymbolicExprMatrix {
        &self.linear
    }

    /// Returns the affine offset `target.mean − M source.mean`.
    pub fn offset(&self) -> &[Expr] {
        &self.offset
    }

    /// Returns the squared 2-Wasserstein distance between the Gaussian laws.
    pub fn squared_cost(&self) -> &Expr {
        &self.squared_cost
    }

    /// Applies the affine map to an exact or symbolic point.
    ///
    /// Symbolic point coordinates are treated as real wherever they are defined.
    ///
    /// # Errors
    ///
    /// Rejects mismatched point dimensions and propagates matrix resource limits.
    pub fn apply(&self, point: &[Expr]) -> Result<Vec<Expr>, GaussianTransportError> {
        let expected = self.offset.len();
        if point.len() != expected {
            return Err(GaussianTransportError::PointDimension {
                actual: point.len(),
                expected,
            });
        }
        Ok(apply_linear(&self.linear, point)?
            .into_iter()
            .zip(&self.offset)
            .map(|(coordinate, offset)| Expr::add([coordinate, offset.clone()]))
            .collect())
    }
}

fn is_unconditional_rational(matrix: &SymbolicExprMatrix) -> bool {
    matrix.domain_conditions().is_empty()
        && matrix
            .iter_stored()
            .all(|(_, _, value)| value.as_rational().is_some())
}

fn is_diagonal(matrix: &SymbolicExprMatrix) -> bool {
    matrix.iter_stored().all(|(row, col, _)| row == col)
}

fn diagonal_transport(
    source: &SymbolicExprMatrix,
    target: &SymbolicExprMatrix,
) -> Result<(SymbolicExprMatrix, Expr), SymbolicMatrixError> {
    let dimension = source.rows();
    let mut entries = Vec::with_capacity(dimension);
    let mut roots = Vec::with_capacity(dimension);
    for i in 0..dimension {
        let a = source.entry(i, i)?;
        let b = target.entry(i, i)?;
        let ratio = Expr::mul([
            b.clone(),
            Expr::pow(a.clone(), -1).expect("positive diagonal"),
        ]);
        entries.push((i, i, sqrt(ratio)));
        roots.push(sqrt(Expr::mul([a, b])));
    }
    Ok((
        SymbolicExprMatrix::from_triplets(dimension, dimension, entries)?,
        Expr::add(roots),
    ))
}

fn transport_2x2(
    source: &SymbolicExprMatrix,
    target: &SymbolicExprMatrix,
) -> Result<(SymbolicExprMatrix, Expr), SymbolicMatrixError> {
    // For C = A^(1/2) B A^(1/2), Cayley–Hamilton gives
    // sqrt(C) = (C + sqrt(det C) I) / sqrt(tr C + 2 sqrt(det C)).
    // Congruence by A^(-1/2) yields M and the denominator equals tr(sqrt(C)).
    let determinant_root = sqrt(Expr::mul([source.determinant()?, target.determinant()?]));
    let radicand = Expr::add([
        source.mul(target)?.trace()?,
        Expr::mul([Expr::integer(2), determinant_root.clone()]),
    ]);
    let inverse_root =
        Expr::pow_rational(radicand.clone(), BigRational::new((-1).into(), 2.into()))
            .expect("positive trace radicand");
    let scaled_inverse = scale_matrix(&source.inverse()?, &determinant_root)?;
    let linear = scale_matrix(&target.add(&scaled_inverse)?, &inverse_root)?;
    Ok((linear, sqrt(radicand)))
}

fn spectral_transport(
    source: &SymbolicExprMatrix,
    target: &SymbolicExprMatrix,
) -> Result<(SymbolicExprMatrix, Expr), GaussianTransportError> {
    let dimension = source.rows();
    let product = source.mul(target)?;
    let spectrum = positive_spectrum(&product)?;
    let shifted = spectrum
        .iter()
        .map(|(value, _)| {
            let shift = Expr::mul([Expr::integer(-1), value.clone()]);
            product.add(&scalar_identity(dimension, &shift)?)
        })
        .collect::<Result<Vec<_>, _>>()?;

    // D = AB is similar to A^(1/2) B A^(1/2), so it is diagonalizable.
    // Interpolate sqrt(D) on the distinct eigenvalues, applying A^(-1)
    // to each projector on the left. Multiplicity contributes only to the trace.
    let source_inverse = source.inverse()?;
    let mut linear = SymbolicExprMatrix::zeros(dimension, dimension)?;
    let mut trace_terms = Vec::with_capacity(spectrum.len());
    for (i, (eigenvalue, multiplicity)) in spectrum.iter().enumerate() {
        let root = sqrt(eigenvalue.clone());
        let mut numerator = source_inverse.clone();
        let mut weight = vec![root.clone()];
        for (j, ((other, _), factor)) in spectrum.iter().zip(&shifted).enumerate() {
            if i != j {
                numerator = numerator.mul(factor)?;
                weight.push(
                    Expr::pow(difference(eigenvalue.clone(), other.clone()), -1)
                        .expect("distinct eigenvalues have nonzero difference"),
                );
            }
        }
        linear = linear.add(&scale_matrix(&numerator, &Expr::mul(weight))?)?;
        trace_terms.push(Expr::mul([Expr::integer(*multiplicity), root]));
    }
    Ok((linear, Expr::add(trace_terms)))
}

fn positive_spectrum(
    product: &SymbolicExprMatrix,
) -> Result<Vec<(Expr, u32)>, GaussianTransportError> {
    let variable = Symbol::new("lambda");
    let characteristic = Polynomial::from_expr(&product.characteristic_polynomial(&variable)?)
        .map_err(SymbolicMatrixError::from)?;
    let factors =
        match factor_univariate_polynomial(&characteristic).map_err(SymbolicMatrixError::from)? {
            FactorizationOutcome::Complete(factors) => factors,
            FactorizationOutcome::ResourceExhausted(bounds) => {
                return Err(GaussianTransportError::SpectralFactorizationLimit {
                    resource: bounds.resource,
                    limit: bounds.limit,
                });
            }
            FactorizationOutcome::Zero | FactorizationOutcome::Unsupported(_) => {
                unreachable!("the characteristic polynomial is monic and univariate");
            }
        };

    // Factorization gives distinct irreducible polynomials in characteristic
    // zero. The validated SPD similarity proves all of their roots real and
    // positive, so every index 0..degree selects a distinct positive root.
    let mut spectrum = Vec::new();
    for factor in factors.factors() {
        let polynomial =
            UniPolynomial::from_polynomial(factor.polynomial(), &variable, product.rows())
                .expect("a characteristic factor is univariate and bounded by the matrix order");
        let degree = polynomial
            .degree()
            .expect("an irreducible factor is nonconstant");
        let coefficients = || (0..=degree).map(|k| polynomial.coefficient(k));
        if degree <= 2 {
            let coefficients = coefficients()
                .map(Expr::from_normalized_rational)
                .collect::<Vec<_>>();
            let roots =
                radical_roots(&coefficients).expect("linear and quadratic rational roots exist");
            spectrum.extend(
                roots
                    .into_iter()
                    .map(|(root, _)| (root, factor.multiplicity())),
            );
        } else {
            for index in 0..degree {
                let root =
                    AlgebraicRoot::new(coefficients(), index).map_err(SymbolicMatrixError::from)?;
                spectrum.push((root.to_expr(), factor.multiplicity()));
            }
        }
    }
    Ok(spectrum)
}

fn sqrt(value: Expr) -> Expr {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
        .expect("positive transport radicand")
}

fn scale_matrix(
    matrix: &SymbolicExprMatrix,
    scale: &Expr,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    matrix.mul(&scalar_identity(matrix.rows(), scale)?)
}

fn scalar_identity(
    dimension: usize,
    scalar: &Expr,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    SymbolicExprMatrix::from_triplets(
        dimension,
        dimension,
        (0..dimension).map(|i| (i, i, scalar.clone())),
    )
}

fn apply_linear(
    linear: &SymbolicExprMatrix,
    point: &[Expr],
) -> Result<Vec<Expr>, SymbolicMatrixError> {
    let column = SymbolicExprMatrix::from_triplets(
        point.len(),
        1,
        point
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, coordinate)| (i, 0, coordinate)),
    )?;
    let product = linear.mul(&column)?;
    (0..product.rows())
        .map(|i| {
            Ok(product
                .entry(i, 0)?
                .with_conditions(product.domain_conditions().iter().cloned()))
        })
        .collect()
}

fn difference(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

#[cfg(test)]
mod tests {
    use super::{Gaussian, GaussianTransportError};
    use num_rational::BigRational;
    use symrs::{
        AlgebraicRoot, Expr, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixResource,
    };

    #[test]
    fn noncommuting_covariances_give_optimal_affine_pushforward_and_cost() {
        let a = matrix([[2, 1], [1, 1]]);
        let b = matrix([[5, 7], [7, 10]]);
        assert_ne!(a.mul(&b).unwrap(), b.mul(&a).unwrap());
        let source_mean = vector([1, -2]);
        let source = Gaussian::new(source_mean.clone(), a.clone()).unwrap();
        let target_mean = vector([3, 4]);
        let target = Gaussian::new(target_mean.clone(), b.clone()).unwrap();

        let transport = source.transport_to(&target).unwrap();

        assert_eq!(transport.linear(), &matrix([[1, 1], [1, 2]]));
        assert_eq!(transport.offset(), vector([4, 7]));
        assert_eq!(transport.apply(&source_mean).unwrap(), target_mean);
        assert_eq!(
            transport.apply(&vector([0, 0])).unwrap(),
            transport.offset()
        );
        let linear = transport.linear();
        assert_eq!(
            linear
                .mul(&a)
                .unwrap()
                .mul(&linear.transpose().unwrap())
                .unwrap(),
            b
        );
        let residual = matrix([[0, -1], [-1, -1]]);
        let integrated_displacement = residual
            .mul(&a)
            .unwrap()
            .mul(&residual.transpose().unwrap())
            .unwrap()
            .trace()
            .unwrap();
        assert_eq!(
            transport.squared_cost(),
            &Expr::add([Expr::integer(40), integrated_displacement])
        );
        assert_eq!(transport.squared_cost(), &Expr::integer(46));
        assert_eq!(
            target.transport_to(&source).unwrap().squared_cost(),
            transport.squared_cost()
        );
    }

    #[test]
    fn two_dimensional_transport_keeps_nested_radicals_exact() {
        let source = Gaussian::new(vector([0, 0]), matrix([[2, 1], [1, 2]])).unwrap();
        let target = Gaussian::new(vector([0, 0]), matrix([[2, 0], [0, 1]])).unwrap();
        let delta = Expr::pow_rational(Expr::integer(6), half(1)).unwrap();
        let radicand = Expr::add([
            Expr::integer(6),
            Expr::mul([Expr::integer(2), delta.clone()]),
        ]);
        let denominator = Expr::pow_rational(radicand.clone(), half(-1)).unwrap();
        let off_diagonal = Expr::mul([Expr::rational(-1, 3).unwrap(), delta, denominator]);
        let expected_cost = Expr::add([
            Expr::integer(7),
            Expr::mul([
                Expr::integer(-2),
                Expr::pow_rational(radicand, half(1)).unwrap(),
            ]),
        ]);

        let transport = source.transport_to(&target).unwrap();

        assert_eq!(transport.linear().entry(0, 1).unwrap(), off_diagonal);
        assert_eq!(transport.linear().entry(1, 0).unwrap(), off_diagonal);
        assert_eq!(transport.squared_cost(), &expected_cost);
    }

    #[test]
    fn diagonal_transport_handles_arbitrary_dimension_and_symbolic_means() {
        let a = matrix([[1, 0, 0], [0, 4, 0], [0, 0, 9]]);
        let b = matrix([[4, 0, 0], [0, 1, 0], [0, 0, 9]]);
        let x = Expr::symbol("x");
        let source = Gaussian::new(vec![x.clone(), Expr::integer(0), Expr::integer(0)], a).unwrap();
        let target = Gaussian::new(vector([0, 0, 0]), b).unwrap();

        let transport = source.transport_to(&target).unwrap();

        assert_eq!(transport.linear().entry(0, 0).unwrap(), Expr::integer(2));
        assert_eq!(
            transport.linear().entry(1, 1).unwrap(),
            Expr::rational(1, 2).unwrap()
        );
        assert_eq!(transport.linear().entry(2, 2).unwrap(), Expr::integer(1));
        assert_eq!(transport.linear().stored_entries(), 3);
        assert_eq!(
            transport.squared_cost(),
            &Expr::add([Expr::integer(2), Expr::pow(x, 2).unwrap()])
        );
        assert!(matches!(
            transport.apply(&vector([0, 0])),
            Err(GaussianTransportError::PointDimension {
                actual: 2,
                expected: 3
            })
        ));
    }

    #[test]
    fn diagonal_transport_supports_irrational_scale_and_preserves_input_domains() {
        let source = Gaussian::new(vector([0]), matrix([[1]])).unwrap();
        let target = Gaussian::new(vector([0]), matrix([[2]])).unwrap();
        let guarded_point = Expr::pow(Expr::symbol("p"), 0).unwrap();
        let root_two = Expr::pow_rational(Expr::integer(2), half(1)).unwrap();

        let transport = source.transport_to(&target).unwrap();

        assert_eq!(transport.linear().entry(0, 0).unwrap(), root_two);
        assert_eq!(
            transport.squared_cost(),
            &Expr::add([
                Expr::integer(3),
                Expr::mul([Expr::integer(-2), root_two.clone()])
            ])
        );
        assert_eq!(
            transport
                .apply(std::slice::from_ref(&guarded_point))
                .unwrap(),
            vec![root_two.with_conditions(guarded_point.domain_conditions().iter().cloned())]
        );
    }

    #[test]
    fn rational_root_witness_is_checked_for_positivity_and_pushforward_in_three_dimensions() {
        let a = matrix([[2, 1, 0], [1, 2, 1], [0, 1, 2]]);
        let b = matrix([[14, 13, 1], [13, 14, 2], [1, 2, 2]]);
        let source = Gaussian::new(vector([0, 0, 0]), a.clone()).unwrap();
        let target = Gaussian::new(vector([0, 0, 0]), b.clone()).unwrap();
        let linear = matrix([[2, 1, 0], [1, 2, 0], [0, 0, 1]]);
        let negative = matrix([[-2, -1, 0], [-1, -2, 0], [0, 0, -1]]);
        assert_eq!(negative.mul(&a).unwrap().mul(&negative).unwrap(), b);

        let transport = source
            .transport_to_with_witness(&target, linear.clone())
            .unwrap();

        assert_eq!(transport.linear(), &linear);
        assert_eq!(transport.squared_cost(), &Expr::integer(12));
        assert!(matches!(
            source.transport_to_with_witness(&target, negative),
            Err(GaussianTransportError::Matrix(
                SymbolicMatrixError::NotPositiveDefinite
            ))
        ));
        assert!(matches!(
            source.transport_to_with_witness(&target, SymbolicExprMatrix::identity(3).unwrap()),
            Err(GaussianTransportError::InconsistentWitness)
        ));
        assert!(matches!(
            source.transport_to_with_witness(&target, SymbolicExprMatrix::identity(2).unwrap()),
            Err(GaussianTransportError::WitnessShape { .. })
        ));
    }

    #[test]
    fn spectral_transport_handles_repeated_roots_for_noncommuting_covariances() {
        let a = matrix([[2, 1, 0], [1, 1, 0], [0, 0, 1]]);
        let b = matrix([[1, -1, 0], [-1, 6, 4], [0, 4, 5]]);
        assert_ne!(a.mul(&b).unwrap(), b.mul(&a).unwrap());
        let source = Gaussian::new(vector([0, 0, 0]), a.clone()).unwrap();
        let target = Gaussian::new(vector([0, 0, 0]), b.clone()).unwrap();

        let transport = source.transport_to(&target).unwrap();

        assert_eq!(
            transport.linear(),
            &matrix([[1, -1, 0], [-1, 3, 1], [0, 1, 2]])
        );
        assert_eq!(
            transport
                .linear()
                .mul(&a)
                .unwrap()
                .mul(transport.linear())
                .unwrap(),
            b
        );
        assert_eq!(transport.squared_cost(), &Expr::integer(6));
    }

    #[test]
    fn spectral_projectors_interpolate_three_distinct_rational_eigenvalues() {
        let a = matrix([[2, 1, 0], [1, 1, 0], [0, 0, 1]]);
        let b = matrix([[1, -1, 0], [-1, 10, 0], [0, 0, 4]]);
        let source = Gaussian::new(vector([0, 0, 0]), a.clone()).unwrap();
        let target = Gaussian::new(vector([0, 0, 0]), b.clone()).unwrap();

        let transport = source.transport_to(&target).unwrap();

        let expected_map = matrix([[1, -1, 0], [-1, 4, 0], [0, 0, 2]]);
        assert_eq!(transport.linear(), &expected_map);
        assert_eq!(
            transport
                .linear()
                .mul(&a)
                .unwrap()
                .mul(transport.linear())
                .unwrap(),
            b
        );
        assert_eq!(transport.squared_cost(), &Expr::integer(7));
    }

    #[test]
    fn quadratic_factor_of_three_dimensional_spectrum_uses_real_radicals() {
        let a = matrix([[2, 1, 0], [1, 1, 0], [0, 0, 1]]);
        let b = matrix([[1, 0, 0], [0, 1, 0], [0, 0, 4]]);
        let source = Gaussian::new(vector([0, 0, 0]), a).unwrap();
        let target = Gaussian::new(vector([0, 0, 0]), b).unwrap();
        let center = Expr::rational(3, 2).unwrap();
        let radius = Expr::pow_rational(Expr::rational(5, 4).unwrap(), half(1)).unwrap();
        let roots = [Expr::integer(1), Expr::integer(-1)].map(|sign| {
            let eigenvalue = Expr::add([center.clone(), Expr::mul([sign, radius.clone()])]);
            Expr::pow_rational(eigenvalue, half(1)).unwrap()
        });
        let expected = Expr::add([
            Expr::integer(10),
            Expr::mul([
                Expr::integer(-2),
                Expr::add([Expr::integer(2)].into_iter().chain(roots)),
            ]),
        ]);

        let transport = source.transport_to(&target).unwrap();

        assert_eq!(transport.squared_cost(), &expected);
    }

    #[test]
    fn irreducible_cubic_spectrum_uses_certified_real_root_expressions() {
        let a = matrix([[2, 1, 0], [1, 2, 1], [0, 1, 2]]);
        let b = matrix([[1, 0, 0], [0, 2, 0], [0, 0, 3]]);
        let source = Gaussian::new(vector([0, 0, 0]), a).unwrap();
        let target = Gaussian::new(vector([0, 0, 0]), b).unwrap();
        let coefficients = [-24, 36, -12, 1].map(|x| BigRational::from_integer(x.into()));
        let terms = (0..3).map(|index| {
            let root = AlgebraicRoot::new(coefficients.clone(), index)
                .unwrap()
                .to_expr();
            Expr::pow_rational(root, half(1)).unwrap()
        });
        let expected = Expr::add([
            Expr::integer(12),
            Expr::mul([Expr::integer(-2), Expr::add(terms)]),
        ]);

        let transport = source.transport_to(&target).unwrap();

        assert_eq!(transport.squared_cost(), &expected);
        assert_eq!(transport.linear().shape(), (3, 3));
    }

    #[test]
    fn rational_witness_remains_available_beyond_spectral_dimension_limit() {
        let dimension = symrs::SymbolicMatrixLimits::default().max_determinant_dimension + 1;
        let diagonal = (0..dimension).map(|i| (i, i, Expr::integer(2)));
        let covariance = SymbolicExprMatrix::from_triplets(
            dimension,
            dimension,
            diagonal.chain([(0, 1, Expr::integer(1)), (1, 0, Expr::integer(1))]),
        )
        .unwrap();
        let gaussian = Gaussian::new(vec![Expr::integer(0); dimension], covariance).unwrap();
        let identity = SymbolicExprMatrix::identity(dimension).unwrap();

        assert!(matches!(
            gaussian.transport_to(&gaussian),
            Err(GaussianTransportError::Matrix(
                SymbolicMatrixError::ResourceLimit {
                    resource: SymbolicMatrixResource::DeterminantDimension,
                    ..
                }
            ))
        ));
        let transport = gaussian
            .transport_to_with_witness(&gaussian, identity.clone())
            .unwrap();
        assert_eq!(transport.linear(), &identity);
        assert_eq!(transport.squared_cost(), &Expr::integer(0));
    }

    #[test]
    fn covariance_validation_rejects_bad_shapes_symmetry_and_definiteness() {
        assert!(matches!(
            Gaussian::new(vec![], SymbolicExprMatrix::zeros(0, 0).unwrap()),
            Err(GaussianTransportError::CovarianceShape { .. })
        ));
        assert!(matches!(
            Gaussian::new(vector([0, 0]), matrix([[1, 0]])),
            Err(GaussianTransportError::CovarianceShape { .. })
        ));
        assert!(matches!(
            Gaussian::new(vector([0, 0]), matrix([[1, 1], [0, 1]])),
            Err(GaussianTransportError::Matrix(
                SymbolicMatrixError::NotSymmetric
            ))
        ));
        for invalid in [matrix([[1, 1], [1, 1]]), matrix([[1, 2], [2, 1]])] {
            assert!(matches!(
                Gaussian::new(vector([0, 0]), invalid),
                Err(GaussianTransportError::Matrix(
                    SymbolicMatrixError::NotPositiveDefinite
                ))
            ));
        }
        let source = Gaussian::new(vector([0]), matrix([[1]])).unwrap();
        let target = Gaussian::new(vector([0, 0]), matrix([[1, 0], [0, 1]])).unwrap();
        assert!(matches!(
            source.transport_to(&target),
            Err(GaussianTransportError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn tiny_rational_schur_pivots_are_classified_exactly() {
        let epsilon = Expr::rational(1, 10u128.pow(30)).unwrap();
        let perturbed_covariance = |last: Expr| {
            SymbolicExprMatrix::from_rows(vec![
                vector([1, 1]),
                vec![Expr::integer(1), Expr::add([Expr::integer(1), last])],
            ])
            .unwrap()
        };
        let positive =
            Gaussian::new(vector([0, 0]), perturbed_covariance(epsilon.clone())).unwrap();
        let negative = Gaussian::new(
            vector([0, 0]),
            perturbed_covariance(Expr::mul([Expr::integer(-1), epsilon])),
        );

        let transport = positive.transport_to(&positive).unwrap();

        assert_eq!(
            transport.linear(),
            &SymbolicExprMatrix::identity(2).unwrap()
        );
        assert_eq!(transport.squared_cost(), &Expr::integer(0));
        assert!(matches!(
            negative,
            Err(GaussianTransportError::Matrix(
                SymbolicMatrixError::NotPositiveDefinite
            ))
        ));
    }

    #[test]
    fn rational_covariance_does_not_accept_symbolic_or_conditional_certificates() {
        let symbol = Expr::symbol("q");
        let conditional_zero = Expr::mul([Expr::integer(0), Expr::pow(symbol.clone(), 0).unwrap()]);
        let symbolic = SymbolicExprMatrix::from_rows(vec![vec![symbol]]).unwrap();
        let conditional = SymbolicExprMatrix::from_triplets(
            1,
            1,
            [(0, 0, Expr::integer(1)), (0, 0, conditional_zero)],
        )
        .unwrap();
        assert_eq!(conditional.entry(0, 0).unwrap(), Expr::integer(1));
        for invalid in [symbolic, conditional] {
            assert!(matches!(
                Gaussian::new(vector([0]), invalid.clone()),
                Err(GaussianTransportError::NonRationalCovariance)
            ));
            let source = Gaussian::new(vector([0]), matrix([[1]])).unwrap();
            assert!(matches!(
                source.transport_to_with_witness(&source, invalid),
                Err(GaussianTransportError::NonRationalWitness)
            ));
        }
    }

    fn matrix<const R: usize, const C: usize>(rows: [[i32; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(rows.into_iter().map(vector).collect()).unwrap()
    }

    fn vector<const N: usize>(values: [i32; N]) -> Vec<Expr> {
        values.into_iter().map(Expr::integer).collect()
    }

    fn half(numerator: i32) -> BigRational {
        BigRational::new(numerator.into(), 2.into())
    }
}
