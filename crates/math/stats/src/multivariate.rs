//! Exact multivariate probability laws with symbolic parameter domains.

use symrs::math::linear::exact_field::FieldError;
use symrs::math::linear::exact_ldl::leading_principal_minors;
use symrs::math::linear::normal_forms::DenseMatrix;
use symrs::math::{
    PredicateDecision, RationalFunctionField, SymbolicMatrixError, digamma, is_exact_positive,
    log_gamma,
};
use symrs::{RationalFunction, SymbolicExprMatrix};
use symrs_core::{DomainCondition, Expr};

use super::ProbabilityError;
use super::expressions::{
    add, bounded_count, div, int, log, mul, neg, one, pi, positive, pow, rat, real, sub, zero,
};

/// A nondegenerate Gaussian law on real coordinate vectors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultivariateNormal {
    mean: Vec<Expr>,
    covariance: PositiveDefinite,
}

/// A Dirichlet law on the simplex, parameterized by positive concentrations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dirichlet {
    concentration: Vec<Expr>,
}

/// A real Wishart law with degrees of freedom `ν` and scale matrix `V`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Wishart {
    degrees_of_freedom: Expr,
    scale: PositiveDefinite,
}

/// Conjugate joint law `Σ ~ IW(ν, Ψ)`, `μ | Σ ~ N(μ₀, Σ/κ)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalInverseWishart {
    location: Vec<Expr>,
    kappa: Expr,
    degrees_of_freedom: Expr,
    scale: SymbolicExprMatrix,
}

impl MultivariateNormal {
    /// Constructs a law with the specified mean and covariance.
    ///
    /// # Errors
    /// Returns an error for an empty or incompatible shape, a known nonreal mean,
    /// or a covariance outside the real symmetric positive-definite rational-function
    /// fragment. Unresolved realness and positivity remain as domain conditions.
    pub fn new(mean: Vec<Expr>, covariance: SymbolicExprMatrix) -> Result<Self, ProbabilityError> {
        require_shape(&covariance, mean.len(), mean.len())?;
        Ok(Self {
            mean: mean.into_iter().map(real).collect::<Result<_, _>>()?,
            covariance: PositiveDefinite::new(covariance)?,
        })
    }

    /// The mean in coordinate order.
    pub fn mean(&self) -> &[Expr] {
        &self.mean
    }

    /// The covariance, including its matrix-wide domain restrictions.
    pub fn covariance(&self) -> &SymbolicExprMatrix {
        &self.covariance.matrix
    }

    /// Natural log density at a real vector `x`.
    ///
    /// # Errors
    /// Returns an error for the wrong dimension, known nonreal coordinates, or
    /// an unsupported exact matrix computation.
    pub fn log_pdf(&self, x: &[Expr]) -> Result<Expr, ProbabilityError> {
        let x = real_vector(x, self.mean.len())?;
        let delta = difference_column(&x, &self.mean)?;
        let quadratic = quadratic_form(&self.covariance().inverse()?, &delta)?;
        Ok(mul([
            rat(-1, 2),
            add([self.log_normalizer_twice(), quadratic]),
        ]))
    }

    /// Marginalizes to the given zero-based coordinates, in the requested order.
    ///
    /// # Errors
    /// Returns an error for empty, repeated, or out-of-range coordinates or an
    /// unsupported exact matrix computation.
    pub fn marginal(&self, indices: &[usize]) -> Result<Self, ProbabilityError> {
        index_mask(indices, self.mean.len())?;
        let covariance = submatrix(self.covariance(), indices, indices)?;
        let determinant = principal_determinant(&covariance, CovarianceDomain::Proven)?;
        Ok(Self {
            mean: selected(&self.mean, indices)
                .into_iter()
                .map(|mean| self.guard(mean))
                .collect(),
            covariance: PositiveDefinite {
                matrix: covariance,
                determinant,
            },
        })
    }

    /// Conditions on `X[observed] = values`; unobserved coordinates remain in their original order.
    ///
    /// # Errors
    /// Requires a nonempty proper subset of distinct, in-range coordinates, one
    /// real value per observed coordinate, and supported exact matrix operations.
    pub fn condition(&self, observed: &[usize], values: &[Expr]) -> Result<Self, ProbabilityError> {
        let mask = index_mask(observed, self.mean.len())?;
        if observed.len() == self.mean.len() {
            return Err(ProbabilityError::InvalidParameter(
                "conditioning must leave an unobserved coordinate",
            ));
        }
        let values = real_vector(values, observed.len())?;
        let remaining: Vec<_> = (0..mask.len()).filter(|&i| !mask[i]).collect();
        let observed_covariance = submatrix(self.covariance(), observed, observed)?;
        let cross = submatrix(self.covariance(), &remaining, observed)?;
        let gain = cross.mul(&observed_covariance.inverse()?)?;
        let shift = gain.mul(&difference_column(
            &values,
            &selected(&self.mean, observed),
        )?)?;
        let mean = column_values(&column(selected(&self.mean, &remaining))?.add(&shift)?)?;
        let marginal_covariance = submatrix(self.covariance(), &remaining, &remaining)?;
        let correction = gain.mul(&cross.transpose()?)?;
        let matrix = marginal_covariance.add(&scale_matrix(&correction, &int(-1))?)?;
        let observed_determinant =
            principal_determinant(&observed_covariance, CovarianceDomain::Proven)?;
        let determinant = div(self.covariance.determinant.clone(), observed_determinant);
        Ok(Self {
            mean,
            covariance: PositiveDefinite {
                matrix,
                determinant,
            },
        })
    }

    /// Pushes the law forward by `x ↦ linear x + offset`.
    ///
    /// # Errors
    /// The linear map must have compatible dimensions, rational-function entries,
    /// and full row rank (otherwise the result has no ordinary density). Returns an
    /// error for known nonreal offsets or an unsupported exact matrix computation.
    pub fn affine_pushforward(
        &self,
        linear: &SymbolicExprMatrix,
        offset: &[Expr],
    ) -> Result<Self, ProbabilityError> {
        let output_dimension = linear.rows();
        require_shape(linear, output_dimension, self.mean.len())?;
        if output_dimension > self.mean.len() {
            return Err(ProbabilityError::InvalidParameter(
                "affine map must have full row rank",
            ));
        }
        let offset = real_vector(offset, output_dimension)?;
        let linear = real_matrix(linear)?;
        let matrix = linear.mul(self.covariance())?.mul(&linear.transpose()?)?;
        let covariance = PositiveDefinite::new(matrix)?;
        let mean = column_values(
            &linear
                .mul(&column(self.mean.iter().cloned())?)?
                .add(&column(offset)?)?,
        )?;
        Ok(Self { mean, covariance })
    }

    /// Differential entropy in nats.
    pub fn entropy(&self) -> Expr {
        self.guard(mul([
            rat(1, 2),
            add([int(self.mean.len()), self.log_normalizer_twice()]),
        ]))
    }

    /// Directed divergence `D_KL(self || reference)` in nats.
    ///
    /// # Errors
    /// Returns an error for mismatched dimensions or an unsupported exact matrix computation.
    pub fn kl_divergence(&self, reference: &Self) -> Result<Expr, ProbabilityError> {
        if self.mean.len() != reference.mean.len() {
            return Err(ProbabilityError::InvalidParameter(
                "Gaussian dimensions must match",
            ));
        }
        let precision = reference.covariance().inverse()?;
        let trace = precision.mul(self.covariance())?.trace()?;
        let delta = difference_column(&reference.mean, &self.mean)?;
        let quadratic = quadratic_form(&precision, &delta)?;
        let log_ratio = log(div(
            reference.covariance.determinant.clone(),
            self.covariance.determinant.clone(),
        ));
        Ok(mul([
            rat(1, 2),
            add([trace, quadratic, neg(int(self.mean.len())), log_ratio]),
        ]))
    }

    fn log_normalizer_twice(&self) -> Expr {
        add([
            mul([int(self.mean.len()), log(mul([int(2), pi()]))]),
            log(self.covariance.determinant.clone()),
        ])
    }

    fn guard(&self, value: Expr) -> Expr {
        value.with_conditions(
            vector_conditions(&self.mean)
                .chain(self.covariance().domain_conditions())
                .cloned(),
        )
    }
}

impl Dirichlet {
    /// Constructs a Dirichlet law on a nonempty set of categories.
    ///
    /// # Errors
    /// Returns an error for no categories, a known nonpositive or nonreal
    /// concentration, or a category count over the exact computation limit.
    pub fn new(concentration: Vec<Expr>) -> Result<Self, ProbabilityError> {
        if concentration.is_empty() {
            return Err(ProbabilityError::InvalidParameter(
                "Dirichlet law needs a category",
            ));
        }
        bounded_count(concentration.len() as u64)?;
        let concentration = concentration
            .into_iter()
            .map(|value| positive(value, "Dirichlet concentration"))
            .collect::<Result<Vec<_>, _>>()?;
        let law = Self { concentration };
        // The individual guards imply positivity, unless the sum cancels exactly.
        positive(law.total(), "total Dirichlet concentration")?;
        Ok(law)
    }

    /// The concentration for each category, in input order.
    pub fn concentration(&self) -> &[Expr] {
        &self.concentration
    }

    /// Expected probabilities in category order.
    pub fn mean(&self) -> Vec<Expr> {
        self.proportions(self.total())
    }

    /// The variance of each category probability.
    pub fn variance(&self) -> Vec<Expr> {
        let total = self.total();
        let denominator = add([total.clone(), one()]);
        self.proportions(total)
            .into_iter()
            .map(|p| div(mul([p.clone(), sub(one(), p)]), denominator.clone()))
            .collect()
    }

    /// Covariance of the category probabilities.
    ///
    /// # Errors
    /// Returns an error if the matrix exceeds the exact matrix resource limits.
    pub fn covariance(&self) -> Result<SymbolicExprMatrix, ProbabilityError> {
        let total = self.total();
        let denominator = add([total.clone(), one()]);
        let proportions = self.proportions(total);
        let entries = proportions.iter().enumerate().flat_map(|(i, p)| {
            let denominator = &denominator;
            proportions.iter().enumerate().map(move |(j, q)| {
                let diagonal = if i == j { p.clone() } else { zero() };
                (
                    i,
                    j,
                    div(
                        sub(diagonal, mul([p.clone(), q.clone()])),
                        denominator.clone(),
                    ),
                )
            })
        });
        Ok(SymbolicExprMatrix::from_triplets(
            proportions.len(),
            proportions.len(),
            entries,
        )?)
    }

    /// Differential entropy in nats, with the density on the first `k - 1` simplex coordinates.
    ///
    /// # Errors
    /// Propagates an exact special-function error.
    pub fn entropy(&self) -> Result<Expr, ProbabilityError> {
        let total = self.total();
        let total_term = mul([
            sub(total.clone(), int(self.concentration.len())),
            digamma(&total)?,
        ]);
        let individual = self
            .concentration
            .iter()
            .map(|alpha| {
                Ok(sub(
                    log_gamma(alpha.clone()),
                    mul([sub(alpha.clone(), one()), digamma(alpha)?]),
                ))
            })
            .collect::<Result<Vec<_>, ProbabilityError>>()?;
        Ok(add(individual
            .into_iter()
            .chain([neg(log_gamma(total)), total_term])))
    }

    /// Returns the posterior after observing an unsigned count for each category.
    ///
    /// # Errors
    /// Returns an error if the number of counts does not match the number of categories.
    pub fn observe_counts(&self, counts: &[u64]) -> Result<Self, ProbabilityError> {
        if counts.len() != self.concentration.len() {
            return Err(ProbabilityError::InvalidParameter(
                "Dirichlet counts must match the categories",
            ));
        }
        Ok(Self {
            concentration: self
                .concentration
                .iter()
                .zip(counts)
                .map(|(alpha, count)| add([alpha.clone(), int(*count)]))
                .collect(),
        })
    }

    fn total(&self) -> Expr {
        add(self.concentration.iter().cloned())
    }

    fn proportions(&self, total: Expr) -> Vec<Expr> {
        self.concentration
            .iter()
            .map(|alpha| div(alpha.clone(), total.clone()))
            .collect()
    }
}

impl Wishart {
    /// Degrees of freedom and the positive-definite scale matrix.
    pub fn parameters(&self) -> (&Expr, &SymbolicExprMatrix) {
        (&self.degrees_of_freedom, &self.scale.matrix)
    }

    /// Constructs the law with `ν > d - 1` for a `d × d` positive-definite scale `V`.
    ///
    /// # Errors
    /// Returns an error for an invalid degree or scale or a scale outside the
    /// supported exact rational-function fragment.
    pub fn new(
        degrees_of_freedom: Expr,
        scale: SymbolicExprMatrix,
    ) -> Result<Self, ProbabilityError> {
        require_shape(&scale, scale.rows(), scale.rows())?;
        Ok(Self {
            degrees_of_freedom: valid_degrees(degrees_of_freedom, scale.rows())?,
            scale: PositiveDefinite::new(scale)?,
        })
    }

    /// Expected matrix `ν V`.
    ///
    /// # Errors
    /// Returns an error if the result exceeds the exact matrix resource limits.
    pub fn mean(&self) -> Result<SymbolicExprMatrix, ProbabilityError> {
        scale_matrix(&self.scale.matrix, &self.degrees_of_freedom)
    }

    /// Matrix of componentwise variances `Var(Xᵢⱼ) = ν(Vᵢᵢ Vⱼⱼ + Vᵢⱼ²)`.
    ///
    /// # Errors
    /// Returns an error if the result exceeds the exact matrix resource limits.
    pub fn variance(&self) -> Result<SymbolicExprMatrix, ProbabilityError> {
        let scale = &self.scale.matrix;
        let degrees = &self.degrees_of_freedom;
        let d = scale.rows();
        let diagonal = (0..d)
            .map(|i| scalar_entry(scale, i, i))
            .collect::<Vec<_>>();
        let entries = diagonal.iter().enumerate().flat_map(|(i, a)| {
            diagonal.iter().enumerate().map(move |(j, b)| {
                let sum = add([
                    mul([a.clone(), b.clone()]),
                    pow(scalar_entry(scale, i, j), 2),
                ]);
                (i, j, mul([degrees.clone(), sum]))
            })
        });
        matrix_with_conditions(d, d, entries, scale.domain_conditions().iter().cloned())
    }

    /// Log of the density denominator `2^(νd/2) |V|^(ν/2) Γ_d(ν/2)`.
    pub fn log_normalizer(&self) -> Expr {
        let d = self.scale.matrix.rows();
        let shape = mul([rat(1, 2), self.degrees_of_freedom.clone()]);
        let powers = [
            mul([shape.clone(), int(d), log(int(2))]),
            mul([shape.clone(), log(self.scale.determinant.clone())]),
            mul([rat(1, 4), int(d), int(d - 1), log(pi())]),
        ];
        add(powers
            .into_iter()
            .chain((0..d).map(|j| log_gamma(sub(shape.clone(), mul([rat(1, 2), int(j)]))))))
    }
}

impl NormalInverseWishart {
    /// Constructs a prior with `κ > 0`, `ν > d - 1`, and positive-definite `Ψ`.
    ///
    /// # Errors
    /// Returns an error for a known invalid parameter, incompatible dimensions,
    /// or a scale outside the supported exact rational-function fragment.
    pub fn new(
        location: Vec<Expr>,
        kappa: Expr,
        degrees_of_freedom: Expr,
        scale: SymbolicExprMatrix,
    ) -> Result<Self, ProbabilityError> {
        require_shape(&scale, location.len(), location.len())?;
        Ok(Self {
            kappa: positive(kappa, "normal-inverse-Wishart kappa")?,
            degrees_of_freedom: valid_degrees(degrees_of_freedom, location.len())?,
            location: location.into_iter().map(real).collect::<Result<_, _>>()?,
            scale: PositiveDefinite::new(scale)?.matrix,
        })
    }

    /// The prior location parameter `μ₀` (not a claim that the mean exists).
    pub fn location(&self) -> &[Expr] {
        &self.location
    }

    /// The relative precision parameter `κ`.
    pub fn kappa(&self) -> &Expr {
        &self.kappa
    }

    /// The inverse-Wishart degrees of freedom `ν`.
    pub fn degrees_of_freedom(&self) -> &Expr {
        &self.degrees_of_freedom
    }

    /// The inverse-Wishart scale matrix `Ψ`.
    pub fn scale(&self) -> &SymbolicExprMatrix {
        &self.scale
    }

    /// Updates with independent real observation vectors. An empty batch leaves the prior unchanged.
    ///
    /// # Errors
    /// Returns an error for incompatible dimensions, known nonreal coordinate
    /// values, or a batch exceeding the exact matrix resource limits.
    pub fn observe(&self, samples: &[Vec<Expr>]) -> Result<Self, ProbabilityError> {
        if samples.is_empty() {
            return Ok(self.clone());
        }
        let d = self.location.len();
        let n = int(samples.len());
        let samples = samples
            .iter()
            .map(|sample| real_vector(sample, d))
            .collect::<Result<Vec<_>, _>>()?;
        let average = (0..d)
            .map(|i| {
                div(
                    add(samples.iter().map(|sample| sample[i].clone())),
                    n.clone(),
                )
            })
            .collect::<Vec<_>>();
        let centered = SymbolicExprMatrix::from_rows(
            samples
                .into_iter()
                .map(|sample| {
                    sample
                        .into_iter()
                        .zip(&average)
                        .map(|(value, mean)| sub(value, mean.clone()))
                        .collect()
                })
                .collect(),
        )?;
        let scatter = centered.transpose()?.mul(&centered)?;
        let kappa = add([self.kappa.clone(), n.clone()]);
        let weight = div(mul([self.kappa.clone(), n.clone()]), kappa.clone());
        let delta = difference_column(&average, &self.location)?;
        let adjustment = scale_matrix(&delta.mul(&delta.transpose()?)?, &weight)?;
        let scale = self.scale.add(&scatter)?.add(&adjustment)?;
        let location = self
            .location
            .iter()
            .zip(average)
            .map(|(prior, mean)| {
                div(
                    add([
                        mul([self.kappa.clone(), prior.clone()]),
                        mul([n.clone(), mean]),
                    ]),
                    kappa.clone(),
                )
            })
            .collect();
        Ok(Self {
            location,
            kappa,
            degrees_of_freedom: add([self.degrees_of_freedom.clone(), n]),
            scale,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PositiveDefinite {
    matrix: SymbolicExprMatrix,
    determinant: Expr,
}

impl PositiveDefinite {
    fn new(matrix: SymbolicExprMatrix) -> Result<Self, ProbabilityError> {
        let matrix = real_matrix(&matrix)?;
        let determinant = principal_determinant(&matrix, CovarianceDomain::Validate)?;
        let matrix = matrix_with_conditions(
            matrix.rows(),
            matrix.columns(),
            matrix
                .iter_stored()
                .map(|(i, j, value)| (i, j, value.clone())),
            determinant.domain_conditions().iter().cloned(),
        )?;
        Ok(Self {
            matrix,
            determinant,
        })
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CovarianceDomain {
    Validate,
    Proven,
}

// Sylvester guards belong to the leading minors, not to ratios of LDL pivots.
fn principal_determinant(
    matrix: &SymbolicExprMatrix,
    domain: CovarianceDomain,
) -> Result<Expr, ProbabilityError> {
    let n = matrix.rows();
    let overflow = || SymbolicMatrixError::DimensionOverflow {
        rows: n,
        columns: n,
    };
    let mut entries =
        DenseMatrix::from_fn(n, n, |_, _| RationalFunction::zero()).map_err(|_| overflow())?;
    for (i, j, value) in matrix.iter_stored() {
        entries[(i, j)] =
            RationalFunction::from_expr_algebraic(value).map_err(SymbolicMatrixError::from)?;
    }
    let minors =
        leading_principal_minors(&RationalFunctionField, &entries).map_err(
            |error| match error {
                FieldError::Cancelled(e) => SymbolicMatrixError::Cancelled(e),
                FieldError::Arithmetic(e) => SymbolicMatrixError::from(e),
                FieldError::Shape(_) => overflow(),
                FieldError::NonUnit => SymbolicMatrixError::Singular,
            },
        )?;
    let name = "scale or covariance must be positive definite";
    let Some(minors) = minors else {
        if (0..n).any(|i| (0..i).any(|j| entries[(i, j)] != entries[(j, i)])) {
            return Err(SymbolicMatrixError::NotSymmetric.into());
        }
        return Err(ProbabilityError::InvalidParameter(name));
    };
    let mut conditions = matrix.domain_conditions().to_vec();
    if domain == CovarianceDomain::Validate {
        for minor in &minors {
            let value = minor
                .to_expr()
                .map_err(SymbolicMatrixError::from)?
                .without_conditions();
            match is_exact_positive(&value) {
                PredicateDecision::True => {}
                PredicateDecision::False => return Err(ProbabilityError::InvalidParameter(name)),
                PredicateDecision::Unknown => conditions.push(DomainCondition::predicate(
                    symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE,
                    [value],
                )),
            }
        }
    }
    Ok(minors
        .last()
        .expect("covariance matrices are nonempty")
        .to_expr()
        .map_err(SymbolicMatrixError::from)?
        .with_conditions(conditions))
}

fn require_shape(
    matrix: &SymbolicExprMatrix,
    rows: usize,
    columns: usize,
) -> Result<(), ProbabilityError> {
    if rows == 0 || columns == 0 || matrix.shape() != (rows, columns) {
        return Err(ProbabilityError::InvalidParameter(
            "matrix dimensions must be nonempty and match the law",
        ));
    }
    Ok(())
}

fn valid_degrees(value: Expr, dimension: usize) -> Result<Expr, ProbabilityError> {
    let gap = positive(
        sub(value.clone(), int(dimension - 1)),
        "degrees of freedom must exceed dimension minus one",
    )?;
    Ok(value.with_conditions(gap.domain_conditions().iter().cloned()))
}

fn real_vector(values: &[Expr], dimension: usize) -> Result<Vec<Expr>, ProbabilityError> {
    if values.len() != dimension {
        return Err(ProbabilityError::InvalidParameter(
            "coordinate vector has the wrong dimension",
        ));
    }
    values.iter().cloned().map(real).collect()
}

fn real_matrix(matrix: &SymbolicExprMatrix) -> Result<SymbolicExprMatrix, ProbabilityError> {
    let entries = matrix
        .iter_stored()
        .map(|(i, j, value)| Ok((i, j, real(value.clone())?)))
        .collect::<Result<Vec<_>, ProbabilityError>>()?;
    matrix_with_conditions(
        matrix.rows(),
        matrix.columns(),
        entries,
        matrix.domain_conditions().iter().cloned(),
    )
}

fn index_mask(indices: &[usize], dimension: usize) -> Result<Vec<bool>, ProbabilityError> {
    if indices.is_empty() {
        return Err(ProbabilityError::InvalidParameter(
            "coordinate selection must not be empty",
        ));
    }
    let mut mask = vec![false; dimension];
    for &index in indices {
        let used = mask
            .get_mut(index)
            .ok_or(ProbabilityError::InvalidParameter(
                "coordinate index is out of range",
            ))?;
        if std::mem::replace(used, true) {
            return Err(ProbabilityError::InvalidParameter(
                "coordinate index is repeated",
            ));
        }
    }
    Ok(mask)
}

fn selected(values: &[Expr], indices: &[usize]) -> Vec<Expr> {
    indices.iter().map(|&index| values[index].clone()).collect()
}

fn submatrix(
    matrix: &SymbolicExprMatrix,
    rows: &[usize],
    columns: &[usize],
) -> Result<SymbolicExprMatrix, ProbabilityError> {
    let entries = rows.iter().enumerate().flat_map(|(i, &row)| {
        columns.iter().enumerate().filter_map(move |(j, &column)| {
            matrix.get(row, column).map(|value| (i, j, value.clone()))
        })
    });
    matrix_with_conditions(
        rows.len(),
        columns.len(),
        entries,
        matrix.domain_conditions().iter().cloned(),
    )
}

fn scale_matrix(
    matrix: &SymbolicExprMatrix,
    factor: &Expr,
) -> Result<SymbolicExprMatrix, ProbabilityError> {
    let entries = matrix
        .iter_stored()
        .map(|(i, j, value)| (i, j, mul([value.clone(), factor.clone()])));
    let conditions = matrix
        .domain_conditions()
        .iter()
        .chain(factor.domain_conditions())
        .cloned();
    matrix_with_conditions(matrix.rows(), matrix.columns(), entries, conditions)
}

fn matrix_with_conditions(
    rows: usize,
    columns: usize,
    entries: impl IntoIterator<Item = (usize, usize, Expr)>,
    conditions: impl IntoIterator<Item = DomainCondition>,
) -> Result<SymbolicExprMatrix, ProbabilityError> {
    // Triplet construction retains matrix-wide conditions even on implicit zero entries.
    let carrier = (0, 0, zero().with_conditions(conditions));
    Ok(SymbolicExprMatrix::from_triplets(
        rows,
        columns,
        entries.into_iter().chain([carrier]),
    )?)
}

fn column(values: impl IntoIterator<Item = Expr>) -> Result<SymbolicExprMatrix, ProbabilityError> {
    Ok(SymbolicExprMatrix::from_rows(
        values.into_iter().map(|value| vec![value]).collect(),
    )?)
}

fn difference_column(
    left: &[Expr],
    right: &[Expr],
) -> Result<SymbolicExprMatrix, ProbabilityError> {
    column(
        left.iter()
            .zip(right)
            .map(|(l, r)| sub(l.clone(), r.clone())),
    )
}

fn column_values(column: &SymbolicExprMatrix) -> Result<Vec<Expr>, ProbabilityError> {
    (0..column.rows())
        .map(|row| {
            Ok(column
                .entry(row, 0)?
                .with_conditions(column.domain_conditions().iter().cloned()))
        })
        .collect()
}

fn scalar_entry(matrix: &SymbolicExprMatrix, row: usize, column: usize) -> Expr {
    matrix.get(row, column).cloned().unwrap_or_else(zero)
}

fn vector_conditions(values: &[Expr]) -> impl Iterator<Item = &DomainCondition> {
    values.iter().flat_map(Expr::domain_conditions)
}

fn quadratic_form(
    matrix: &SymbolicExprMatrix,
    vector: &SymbolicExprMatrix,
) -> Result<Expr, ProbabilityError> {
    Ok(vector.transpose()?.mul(matrix)?.mul(vector)?.trace()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::math::{REAL_ERF_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE};
    use symrs_core::ExactConstant;

    #[test]
    fn gaussian_conditions_three_dimensions_in_observation_order() {
        let law = MultivariateNormal::new(
            integers([1, 2, 3]),
            matrix([[5, 2, 1], [2, 3, 0], [1, 0, 2]]),
        )
        .unwrap();
        let conditional = law.condition(&[2, 1], &integers([7, 5])).unwrap();
        assert_eq!(conditional.mean(), integers([5]));
        assert_eq!(conditional.covariance().entry(0, 0).unwrap(), rat(19, 6));
        let marginal = law.marginal(&[2, 0]).unwrap();
        assert_eq!(marginal.mean(), integers([3, 1]));
        assert_eq!(marginal.covariance(), &matrix([[2, 1], [1, 5]]));
        let other_conditional = law.condition(&[2], &integers([7])).unwrap();
        assert_eq!(other_conditional.mean(), integers([3, 2]));
        assert_eq!(
            other_conditional.covariance().entry(0, 0).unwrap(),
            rat(9, 2)
        );
        assert_eq!(other_conditional.covariance().entry(1, 0).unwrap(), int(2));
    }

    #[test]
    fn gaussian_kl_distinguishes_direction_and_includes_exact_log_ratio() {
        let p = MultivariateNormal::new(
            integers([1, 2, 3]),
            matrix([[2, 1, 0], [1, 2, 0], [0, 0, 1]]),
        )
        .unwrap();
        let q = MultivariateNormal::new(
            integers([0, 0, 0]),
            SymbolicExprMatrix::identity(3).unwrap(),
        )
        .unwrap();
        assert_eq!(p.kl_divergence(&p).unwrap(), zero());
        assert_eq!(
            p.kl_divergence(&q).unwrap(),
            mul([rat(1, 2), add([int(16), log(rat(1, 3))])])
        );
        assert_eq!(
            q.kl_divergence(&p).unwrap(),
            mul([rat(1, 2), add([rat(31, 3), log(int(3))])])
        );
    }

    #[test]
    fn gaussian_log_pdf_entropy_and_affine_pushforward_use_exact_parameters() {
        let law = MultivariateNormal::new(integers([2, -1]), matrix([[2, 1], [1, 3]])).unwrap();
        let pushed = law
            .affine_pushforward(&matrix([[1, 2]]), &integers([3]))
            .unwrap();
        assert_eq!(pushed.mean(), integers([3]));
        assert_eq!(pushed.covariance(), &matrix([[18]]));
        let normalization = add([log(mul([int(2), pi()])), log(int(18))]);
        assert_eq!(
            pushed.log_pdf(&integers([9])).unwrap(),
            mul([rat(-1, 2), add([int(2), normalization.clone()])])
        );
        assert_eq!(
            pushed.entropy(),
            mul([rat(1, 2), add([one(), normalization])])
        );
        assert!(
            law.affine_pushforward(&matrix([[1, 2], [2, 4]]), &integers([0, 0]))
                .is_err()
        );
    }

    #[test]
    fn gaussian_retains_symbolic_positive_definiteness_and_observation_domains() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let source_guard = DomainCondition::NonZero(Expr::symbol("denominator"));
        let covariance = SymbolicExprMatrix::from_rows(vec![
            vec![a.clone(), b.clone()],
            vec![b, int(2).with_domain_condition(source_guard.clone())],
        ])
        .unwrap();
        let law = MultivariateNormal::new(integers([0, 0]), covariance).unwrap();
        let diagonal_guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [a]);
        let observation = Expr::symbol("v");
        let observation_guard =
            DomainCondition::predicate(REAL_ERF_DOMAIN_PREDICATE, [observation.clone()]);
        let marginal = law.marginal(&[0]).unwrap();
        let conditional = law.condition(&[1], &[observation]).unwrap();
        for expr in [law.entropy(), marginal.entropy(), conditional.entropy()] {
            assert!(expr.domain_conditions().contains(&diagonal_guard));
            assert!(expr.domain_conditions().contains(&source_guard));
        }
        assert!(
            conditional
                .entropy()
                .domain_conditions()
                .contains(&observation_guard)
        );
    }

    #[test]
    fn symbolic_covariance_guards_minors_without_pivot_denominators() {
        let a = Expr::symbol("a");
        let covariance = SymbolicExprMatrix::from_rows(vec![
            vec![a.clone(), one(), zero()],
            vec![one(), int(2), one()],
            vec![zero(), one(), int(2)],
        ])
        .unwrap();
        let law = MultivariateNormal::new(integers([0, 0, 0]), covariance).unwrap();
        let guards = law.covariance().domain_conditions();
        for minor in [a.clone(), &a * 2 - 1, &a * 3 - 2] {
            assert!(guards.contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [minor],
            )));
        }
        assert!(
            !guards
                .iter()
                .any(|g| matches!(g, DomainCondition::NonZero(_)))
        );
    }

    #[test]
    fn gaussian_rejects_bad_shapes_indices_and_covariances() {
        assert!(MultivariateNormal::new(vec![], SymbolicExprMatrix::zeros(0, 0).unwrap()).is_err());
        assert!(MultivariateNormal::new(integers([0]), matrix([[1, 0], [0, 1]])).is_err());
        assert!(MultivariateNormal::new(integers([0, 0]), matrix([[1, 0], [1, 1]])).is_err());
        assert!(MultivariateNormal::new(integers([0, 0]), matrix([[1, 2], [2, 1]])).is_err());
        assert!(MultivariateNormal::new(integers([0, 0]), matrix([[-1, 0], [0, -1]])).is_err());
        let law = MultivariateNormal::new(integers([0, 0]), matrix([[1, 0], [0, 1]])).unwrap();
        assert!(law.log_pdf(&integers([1])).is_err());
        assert!(
            law.log_pdf(&[zero(), Expr::exact_constant(ExactConstant::ImaginaryUnit)])
                .is_err()
        );
        assert!(law.marginal(&[]).is_err());
        assert!(law.marginal(&[0, 0]).is_err());
        assert!(law.marginal(&[2]).is_err());
        assert!(law.condition(&[0, 1], &integers([0, 0])).is_err());
        assert!(law.condition(&[0], &integers([0, 0])).is_err());
        let other = MultivariateNormal::new(integers([0]), matrix([[1]])).unwrap();
        assert!(law.kl_divergence(&other).is_err());
    }

    #[test]
    fn symbolic_gaussian_rejects_algebraically_singular_covariance_and_affine_map() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let sum = add([a.clone(), b.clone()]);
        let factored = mul([sum.clone(), sum.clone()]);
        let expanded = add([pow(a.clone(), 2), mul([int(2), a, b.clone()]), pow(b, 2)]);
        let singular = SymbolicExprMatrix::from_rows(vec![
            vec![factored.clone(), expanded.clone()],
            vec![factored.clone(), expanded],
        ])
        .unwrap();
        assert!(MultivariateNormal::new(integers([0, 0]), singular.clone()).is_err());
        let law = MultivariateNormal::new(integers([0, 0]), matrix([[1, 0], [0, 1]])).unwrap();
        assert!(
            law.affine_pushforward(&singular, &integers([0, 0]))
                .is_err()
        );
    }

    #[test]
    fn dirichlet_rejects_an_impossible_total_before_computing_moments() {
        let x = Expr::symbol("x");
        for offset in [0, -1] {
            let other = add([neg(x.clone()), int(offset)]);
            assert!(matches!(
                Dirichlet::new(vec![x.clone(), other]),
                Err(ProbabilityError::InvalidParameter(_))
            ));
        }
    }

    #[test]
    fn dirichlet_updates_counts_and_computes_exact_moments() {
        let prior = Dirichlet::new(integers([1, 2, 3])).unwrap();
        let posterior = prior.observe_counts(&[2, 0, 4]).unwrap();
        assert_eq!(posterior.concentration(), integers([3, 2, 7]));
        assert_eq!(posterior.mean(), vec![rat(1, 4), rat(1, 6), rat(7, 12)]);
        assert_eq!(
            posterior.variance(),
            vec![rat(3, 208), rat(5, 468), rat(35, 1872)]
        );
        let covariance = posterior.covariance().unwrap();
        assert_eq!(covariance.entry(0, 0).unwrap(), rat(3, 208));
        assert_eq!(covariance.entry(0, 1).unwrap(), rat(-1, 312));
        assert_eq!(covariance.entry(1, 0).unwrap(), rat(-1, 312));
        assert!(prior.observe_counts(&[3]).is_err());
        assert!(Dirichlet::new(vec![]).is_err());
        assert!(Dirichlet::new(integers([0, 2])).is_err());
        assert_eq!(
            Dirichlet::new(integers([1]))
                .unwrap()
                .entropy()
                .unwrap()
                .without_conditions(),
            zero()
        );
    }

    #[test]
    fn dirichlet_entropy_preserves_symbolic_prior_domains() {
        let alpha = Expr::symbol("alpha");
        let posterior = Dirichlet::new(vec![alpha.clone(), int(2)])
            .unwrap()
            .observe_counts(&[2, 2])
            .unwrap();
        let guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [alpha]);
        let entropy = posterior.entropy().unwrap();
        assert!(entropy.domain_conditions().contains(&guard));
        let fixed = Dirichlet::new(integers([1, 2])).unwrap();
        let expected = add([
            log_gamma(one()),
            log_gamma(int(2)),
            neg(log_gamma(int(3))),
            digamma(&int(3)).unwrap(),
            neg(digamma(&int(2)).unwrap()),
        ]);
        assert_eq!(fixed.entropy().unwrap(), expected);
    }

    #[test]
    fn wishart_mean_component_variance_and_normalizer() {
        let law = Wishart::new(int(4), matrix([[2, 1], [1, 3]])).unwrap();
        assert_eq!(law.mean().unwrap(), matrix([[8, 4], [4, 12]]));
        assert_eq!(law.variance().unwrap(), matrix([[32, 28], [28, 72]]));
        let normalizer = add([
            mul([int(4), log(int(2))]),
            mul([int(2), log(int(5))]),
            mul([rat(1, 2), log(pi())]),
            log_gamma(int(2)),
            log_gamma(rat(3, 2)),
        ]);
        assert_eq!(law.log_normalizer(), normalizer);
        assert!(Wishart::new(one(), matrix([[1, 0], [0, 1]])).is_err());
        assert!(Wishart::new(int(3), matrix([[1, 1], [1, 1]])).is_err());
        let v = Expr::symbol("v");
        let nu = Expr::symbol("nu");
        let symbolic = Wishart::new(
            nu.clone(),
            SymbolicExprMatrix::from_rows(vec![vec![v.clone(), zero()], vec![zero(), one()]])
                .unwrap(),
        )
        .unwrap();
        let dof_guard =
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [sub(nu, one())]);
        let scale_guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [v]);
        for value in [
            symbolic.mean().unwrap().domain_conditions().to_vec(),
            symbolic.variance().unwrap().domain_conditions().to_vec(),
            symbolic.log_normalizer().domain_conditions().to_vec(),
        ] {
            assert!(value.contains(&dof_guard));
            assert!(value.contains(&scale_guard));
        }
    }

    #[test]
    fn normal_inverse_wishart_updates_centered_scatter_and_mean_shift() {
        let prior =
            NormalInverseWishart::new(integers([0, 0]), int(2), int(3), matrix([[1, 0], [0, 1]]))
                .unwrap();
        let samples = [integers([1, 2]), integers([3, 0])];
        let posterior = prior.observe(&samples).unwrap();
        assert_eq!(posterior.location(), &[one(), rat(1, 2)]);
        assert_eq!(posterior.kappa(), &int(4));
        assert_eq!(posterior.degrees_of_freedom(), &int(5));
        assert_eq!(posterior.scale(), &matrix([[7, 0], [0, 4]]));
        assert_eq!(
            posterior,
            prior
                .observe(&samples[..1])
                .unwrap()
                .observe(&samples[1..])
                .unwrap()
        );
        assert_eq!(prior.observe(&[]).unwrap(), prior);
        assert!(prior.observe(&[integers([1])]).is_err());
        assert!(NormalInverseWishart::new(integers([0]), zero(), one(), matrix([[1]])).is_err());
        assert!(
            NormalInverseWishart::new(integers([0, 0]), one(), one(), matrix([[1, 0], [0, 1]]))
                .is_err()
        );
    }

    fn integers<const N: usize>(values: [i64; N]) -> Vec<Expr> {
        values.map(int).into()
    }

    fn matrix<const R: usize, const C: usize>(values: [[i64; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(values.into_iter().map(integers).collect()).unwrap()
    }
}
