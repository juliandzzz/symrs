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
    /// the symbolic matrix characteristic-polynomial dimension bound (currently
    /// six). [`Self::transport_to_with_witness`] does not use this spectral bound.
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
#[path = "tests_gaussian_transport.rs"]
mod tests;
