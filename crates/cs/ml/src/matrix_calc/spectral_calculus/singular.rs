use symrs::math::{
    PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicMatrixError, exact_equal,
    exact_less_than, is_exact_positive,
};
use symrs::{DomainCondition, Expr, ExprError, SymbolicExprMatrix as Matrix};
use thiserror::Error;

/// Invalid compact SVD data or an undefined derivative of the scalar filter.
#[derive(Debug, Error)]
pub enum SpectralCalculusError {
    #[error("compact SVD factors, singular values, and direction have incompatible shapes")]
    ShapeMismatch,
    #[error("cannot certify {factor} has orthonormal columns")]
    NotOrthonormal { factor: &'static str },
    #[error(
        "singular value {index} must be strictly positive; omit zero modes from the compact SVD"
    )]
    NonPositiveSingularValue { index: usize },
    #[error("provide exactly one filter value and slope per positive singular value")]
    SampleCount,
    #[error("filter values and slopes must agree at repeated singular values {first} and {second}")]
    InconsistentRepeatedSample { first: usize, second: usize },
    #[error("the joint null-space block requires the scalar derivative at zero")]
    MissingZeroSlope,
    #[error("the clipping threshold must be provably strictly positive")]
    InvalidThreshold,
    #[error(
        "hard clipping has no Fréchet derivative at singular value {index}, which equals the threshold"
    )]
    ClipKink { index: usize },
    #[error("cannot compare singular value {index} with the clipping threshold exactly")]
    UndecidedThreshold { index: usize },
    #[error(transparent)]
    Scalar(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Applies the Fréchet derivative of the real singular spectral map with scalar filter `h`.
///
/// `u` and `v` are compact SVD frames: `X = U diag(singular_values) Vᵀ`, with one
/// column per strictly positive singular value and no columns for zero modes.
/// `values[i] = h(sᵢ)` and `slopes[i] = h'(sᵢ)` sample the same differentiable filter.
/// If the compact SVD leaves both a left and a right null space, supply `zero_slope`
/// for the derivative of the odd extension at zero (which requires `h(0) = 0`).
/// The ambient dimensions must be positive, and the frame columns must be
/// provably orthonormal. Scalar entries are interpreted as real.
///
/// The Daleckii–Krein formula on the symmetric dilation splits the active block into
/// symmetric and skew parts. The former uses the confluent divided difference at
/// repeated singular values. If equality cannot be decided, its quotient is guarded
/// to the distinct-value domain unless recognized as the common slope.
pub fn singular_spectral_frechet(
    u: &Matrix,
    singular_values: &[Expr],
    v: &Matrix,
    direction: &Matrix,
    values: &[Expr],
    slopes: &[Expr],
    zero_slope: Option<&Expr>,
) -> Result<Matrix, SpectralCalculusError> {
    CompactSvd::new(u, singular_values, v, direction)?.apply(direction, values, slopes, zero_slope)
}

/// Applies the derivative of hard singular-value clipping `h(s) = min(s, threshold)`.
///
/// The threshold must be positive and each singular value must be provably below
/// or above it. At a threshold crossing there is no Fréchet derivative.
pub fn hard_clip_frechet(
    u: &Matrix,
    singular_values: &[Expr],
    v: &Matrix,
    direction: &Matrix,
    threshold: &Expr,
) -> Result<Matrix, SpectralCalculusError> {
    let svd = CompactSvd::new(u, singular_values, v, direction)?.on_threshold_domain(threshold);
    if is_exact_positive(threshold) != PredicateDecision::True {
        return Err(SpectralCalculusError::InvalidThreshold);
    }
    let (values, slopes) = singular_values
        .iter()
        .enumerate()
        .map(|(index, sigma)| clip_sample(sigma, threshold, index))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip::<_, _, Vec<_>, Vec<_>>();
    svd.apply(direction, &values, &slopes, Some(&Expr::integer(1)))
}

struct CompactSvd<'a> {
    u: &'a Matrix,
    ut: Matrix,
    v: &'a Matrix,
    vt: Matrix,
    singular_values: &'a [Expr],
    conditions: Vec<DomainCondition>,
}

impl<'a> CompactSvd<'a> {
    fn new(
        u: &'a Matrix,
        singular_values: &'a [Expr],
        v: &'a Matrix,
        direction: &Matrix,
    ) -> Result<Self, SpectralCalculusError> {
        let rank = singular_values.len();
        let (rows, cols) = direction.shape();
        if rows == 0
            || cols == 0
            || u.shape() != (rows, rank)
            || v.shape() != (cols, rank)
            || rank > rows.min(cols)
        {
            return Err(SpectralCalculusError::ShapeMismatch);
        }
        let mut conditions = Vec::new();
        for (index, sigma) in singular_values.iter().enumerate() {
            conditions.extend_from_slice(sigma.domain_conditions());
            match is_exact_positive(sigma) {
                PredicateDecision::True => {}
                PredicateDecision::False => {
                    return Err(SpectralCalculusError::NonPositiveSingularValue { index });
                }
                PredicateDecision::Unknown => conditions.push(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [sigma.without_conditions()],
                )),
            }
        }
        Ok(Self {
            u,
            ut: frame_transpose(u, "U")?,
            v,
            vt: frame_transpose(v, "V")?,
            singular_values,
            conditions,
        })
    }

    fn on_threshold_domain(mut self, threshold: &Expr) -> Self {
        self.conditions
            .extend_from_slice(threshold.domain_conditions());
        self
    }

    fn apply(
        mut self,
        direction: &Matrix,
        values: &[Expr],
        slopes: &[Expr],
        zero_slope: Option<&Expr>,
    ) -> Result<Matrix, SpectralCalculusError> {
        let rank = self.singular_values.len();
        if values.len() != rank || slopes.len() != rank {
            return Err(SpectralCalculusError::SampleCount);
        }
        let mixed_zero = rank < self.u.rows().min(self.v.rows());
        let zero_slope = if mixed_zero {
            Some(zero_slope.ok_or(SpectralCalculusError::MissingZeroSlope)?)
        } else {
            None
        };
        self.conditions.extend(
            values
                .iter()
                .chain(slopes)
                .chain(zero_slope)
                .flat_map(|sample| sample.domain_conditions().iter().cloned()),
        );
        let central = self.ut.mul(direction)?.mul(self.v)?;
        self.conditions
            .extend_from_slice(central.domain_conditions());
        let central = central_derivative(
            &central,
            self.singular_values,
            values,
            slopes,
            &mut self.conditions,
        )?;
        let main = self.u.mul(&central)?.mul(&self.vt)?;
        let result = self.add_null_blocks(main, direction, values, zero_slope)?;
        with_conditions(result, self.conditions)
    }

    fn add_null_blocks(
        &self,
        main: Matrix,
        direction: &Matrix,
        values: &[Expr],
        zero_slope: Option<&Expr>,
    ) -> Result<Matrix, SpectralCalculusError> {
        let rank = self.singular_values.len();
        let (rows, cols) = direction.shape();
        if rank == rows && rank == cols {
            return Ok(main);
        }
        let mut result = main;
        let left_null = (rank < rows)
            .then(|| complement(self.u, &self.ut))
            .transpose()?;
        let right_null = (rank < cols)
            .then(|| complement(self.v, &self.vt))
            .transpose()?;
        let ratio = values
            .iter()
            .zip(self.singular_values)
            .enumerate()
            .map(|(i, (value, sigma))| Ok((i, i, divide(value.clone(), sigma.clone())?)))
            .collect::<Result<Vec<_>, ExprError>>()?;
        let ratio = Matrix::from_triplets(rank, rank, ratio)?;
        if let Some(left) = &left_null {
            let oriented_right = self.v.mul(&ratio)?.mul(&self.vt)?;
            result = result.add(&left.mul(direction)?.mul(&oriented_right)?)?;
        }
        if let Some(right) = &right_null {
            let oriented_left = self.u.mul(&ratio)?.mul(&self.ut)?;
            result = result.add(&oriented_left.mul(direction)?.mul(right)?)?;
        }
        if let (Some(left), Some(right), Some(slope)) = (left_null, right_null, zero_slope) {
            let joint = left
                .mul(direction)?
                .mul(&right)?
                .try_map_entries(|entry| Ok(Expr::mul([slope.clone(), entry.clone()])))?;
            result = result.add(&joint)?;
        }
        Ok(result)
    }
}

fn frame_transpose(frame: &Matrix, factor: &'static str) -> Result<Matrix, SpectralCalculusError> {
    let transposed = frame.transpose()?;
    let gram = transposed.mul(frame)?;
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    if (0..gram.rows()).all(|i| algebraically_equal(&gram[(i, i)], &one))
        && gram
            .iter_stored()
            .all(|(i, j, entry)| i == j || algebraically_equal(entry, &zero))
    {
        Ok(transposed)
    } else {
        Err(SpectralCalculusError::NotOrthonormal { factor })
    }
}

fn central_derivative(
    central: &Matrix,
    singular_values: &[Expr],
    values: &[Expr],
    slopes: &[Expr],
    conditions: &mut Vec<DomainCondition>,
) -> Result<Matrix, SpectralCalculusError> {
    let rank = singular_values.len();
    let zero = Expr::integer(0);
    let half = Expr::pow(Expr::integer(2), -1)?;
    let mut entries = Vec::with_capacity(central.stored_entries());
    for i in 0..rank {
        if let Some(h) = central.get(i, i) {
            entries.push((i, i, Expr::mul([slopes[i].clone(), h.clone()])));
        }
        for j in i + 1..rank {
            let symmetric = Expr::mul([
                half.clone(),
                ordinary_difference(singular_values, values, slopes, i, j)?,
            ]);
            conditions.extend_from_slice(symmetric.domain_conditions());
            let (hij, hji) = (&central[(i, j)], &central[(j, i)]);
            if hij == &zero && hji == &zero {
                continue;
            }
            let skew = Expr::mul([
                half.clone(),
                divide(
                    Expr::add([values[i].clone(), values[j].clone()]),
                    Expr::add([singular_values[i].clone(), singular_values[j].clone()]),
                )?,
            ]);
            let symmetric = Expr::mul([symmetric, Expr::add([hij.clone(), hji.clone()])]);
            let skew = Expr::mul([skew, difference(hij, hji)]);
            entries.push((i, j, Expr::add([symmetric.clone(), skew.clone()])));
            entries.push((j, i, difference(&symmetric, &skew)));
        }
    }
    Ok(Matrix::from_triplets(rank, rank, entries)?)
}

fn ordinary_difference(
    singular_values: &[Expr],
    values: &[Expr],
    slopes: &[Expr],
    i: usize,
    j: usize,
) -> Result<Expr, SpectralCalculusError> {
    if algebraically_equal(&singular_values[i], &singular_values[j]) {
        if !algebraically_equal(&values[i], &values[j])
            || !algebraically_equal(&slopes[i], &slopes[j])
        {
            return Err(SpectralCalculusError::InconsistentRepeatedSample {
                first: i,
                second: j,
            });
        }
        return Ok(slopes[i].clone());
    }
    let numerator = difference(&values[i], &values[j]);
    let denominator = difference(&singular_values[i], &singular_values[j]);
    if algebraically_equal(&slopes[i], &slopes[j])
        && numerator.without_conditions()
            == Expr::mul([
                slopes[i].without_conditions(),
                denominator.without_conditions(),
            ])
    {
        return Ok(slopes[i].clone());
    }
    Ok(divide(numerator, denominator)?)
}

fn clip_sample(
    sigma: &Expr,
    threshold: &Expr,
    index: usize,
) -> Result<(Expr, Expr), SpectralCalculusError> {
    if exact_less_than(sigma, threshold) == PredicateDecision::True {
        Ok((sigma.clone(), Expr::integer(1)))
    } else if exact_less_than(threshold, sigma) == PredicateDecision::True {
        Ok((threshold.clone(), Expr::integer(0)))
    } else if algebraically_equal(sigma, threshold) {
        Err(SpectralCalculusError::ClipKink { index })
    } else {
        Err(SpectralCalculusError::UndecidedThreshold { index })
    }
}

fn complement(frame: &Matrix, transposed: &Matrix) -> Result<Matrix, SymbolicMatrixError> {
    let projector = frame
        .mul(transposed)?
        .try_map_entries(|entry| Ok(negate(entry)))?;
    Matrix::identity(frame.rows())?.add(&projector)
}

fn algebraically_equal(left: &Expr, right: &Expr) -> bool {
    exact_equal(&left.without_conditions(), &right.without_conditions()) == PredicateDecision::True
}

fn difference(left: &Expr, right: &Expr) -> Expr {
    Expr::add([left.clone(), negate(right)])
}

fn negate(value: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value.clone()])
}

fn divide(numerator: Expr, denominator: Expr) -> Result<Expr, ExprError> {
    Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
}

fn with_conditions(
    matrix: Matrix,
    conditions: impl IntoIterator<Item = DomainCondition>,
) -> Result<Matrix, SpectralCalculusError> {
    let guarded_zero = Expr::integer(0).with_conditions(conditions);
    if guarded_zero.domain_conditions().is_empty() {
        return Ok(matrix);
    }
    let (rows, cols) = matrix.shape();
    Ok(matrix.add(&Matrix::from_triplets(rows, cols, [(0, 0, guarded_zero)])?)?)
}
