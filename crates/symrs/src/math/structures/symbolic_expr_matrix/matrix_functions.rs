use super::determinant::{check_determinant_dimension, conditions_contain_symbol};
use super::elimination::PivotDomain;
use super::field::{FieldWork, nonzero_condition};
use super::number_field::rational_jordan_entries;
use super::{SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, is_algebraic_zero};
use crate::{Expr, ExprView, RationalFunction, RationalFunctionError, Symbol, hypergeometric_pfq};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

impl SymbolicExprMatrix {
    /// Returns `(P, J)` with `A P = P J` and nonsingular `P` over the retained domain.
    ///
    /// Each Jordan block has ones on its superdiagonal. Rational matrices may
    /// have algebraic eigenvalues, rendered as exact radicals or indexed roots.
    /// Symbolic matrices require a split rational-function spectrum, except for
    /// order-two matrices with a distinct quadratic pair.
    pub fn jordan_form(&self) -> Result<(Self, Self), SymbolicMatrixError> {
        self.ensure_square()?;
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        if self.is_diagonal() {
            let mut identity = Self::identity_with_limits(self.rows, limits)?;
            identity.domain_conditions = self.domain_conditions.clone();
            return Ok((identity, self.clone()));
        }
        if let Some(entries) = self.rational_entries() {
            let (basis, jordan) = rational_jordan_entries(self.rows, &entries, limits)?;
            let to_matrix = |entries: Vec<_>| {
                Self::from_decomposition_entries(
                    self.rows,
                    self.columns,
                    entries,
                    &self.domain_conditions,
                    limits,
                )
            };
            return Ok((to_matrix(basis)?, to_matrix(jordan)?));
        }
        let roots = self.eigenvalues_with_limits(&self.spectral_variable(), limits)?;
        let spectrum = match Self::split_field_spectrum(&roots, limits) {
            Err(SymbolicMatrixError::JordanEigenvaluesOutsideField) if self.rows == 2 => {
                let pair = roots
                    .try_into()
                    .map_err(|_| SymbolicMatrixError::JordanEigenvaluesOutsideField)?;
                return self.quadratic_jordan_form(pair, limits);
            }
            result => result?,
        };
        let mut columns = Vec::new();
        let mut jordan_entries = Vec::new();
        for (root, multiplicity) in spectrum {
            let shifted = self.shift_by(&root, limits)?;
            for chain in shifted.jordan_chains(multiplicity, limits)? {
                let start = columns.len();
                for index in start..start + chain.len() {
                    jordan_entries.push((index, index, root.clone()));
                    if index != start {
                        jordan_entries.push((index - 1, index, Expr::integer(1)));
                    }
                }
                columns.extend(chain);
            }
        }
        let mut basis = Self::from_columns(self.rows, &columns, limits)?;
        let reduction = basis.reduce(None, PivotDomain::DeterminantGuard, limits)?;
        debug_assert_eq!(reduction.pivots.len(), self.rows);
        basis.domain_conditions = reduction.conditions.into_iter().collect();
        let jordan = Self::from_decomposition_entries(
            self.rows,
            self.columns,
            jordan_entries,
            &basis.domain_conditions,
            limits,
        )?;
        Ok((basis, jordan))
    }

    /// Returns `exp(t A)` with symbolic `t`, or `exp(A)` if `param` is `None`.
    /// The time symbol must not already occur in the matrix or its domain conditions.
    ///
    /// For nondiagonal matrices, the spectrum must be available from exact
    /// eigenvalue extraction; repeated roots are treated by confluent interpolation.
    /// For order two, the exponential divided difference extends through a
    /// parameter-dependent collision. Higher orders can retain nonzero guards.
    pub fn matrix_exp(&self, param: Option<&Symbol>) -> Result<Self, SymbolicMatrixError> {
        self.ensure_square()?;
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        if let Some(time) = param
            && (conditions_contain_symbol(&self.domain_conditions, time)
                || self
                    .iter_stored()
                    .any(|(_, _, entry)| entry.contains_symbol(time)))
        {
            return Err(SymbolicMatrixError::ExponentialParameterConflict(
                time.name().to_owned(),
            ));
        }
        let time = param.map_or_else(|| Expr::integer(1), |time| Expr::symbol(time.name()));
        if self.is_diagonal() {
            let entries = (0..self.rows).map(|row| {
                let value = self.entries[row]
                    .get(&row)
                    .map_or_else(|| Expr::integer(1), |entry| exponential_at(entry, &time));
                (row, row, value)
            });
            return Self::from_decomposition_entries(
                self.rows,
                self.columns,
                entries,
                &self.domain_conditions,
                limits,
            );
        }
        if self.rows == 2
            && let Some(result) = self.gaussian_order_two_exp(&time, limits)?
        {
            return Ok(result);
        }
        let roots: Vec<_> = self
            .eigenvalues_with_limits(&self.spectral_variable(), limits)?
            .into_iter()
            .flat_map(|(root, count)| std::iter::repeat_n(root, count))
            .collect();
        let coefficients = confluent_exp_coefficients(&roots, &time)?;
        let mut product = Self::identity_with_limits(self.rows, limits)?;
        let mut result = Self::zeros_with_limits(self.rows, self.columns, limits)?;
        result.domain_conditions = self.domain_conditions.clone();
        for (index, coefficient) in coefficients.into_iter().enumerate() {
            let entries = product.iter_stored().map(|(row, col, value)| {
                (row, col, Expr::mul([value.clone(), coefficient.clone()]))
            });
            let term = Self::from_decomposition_entries(
                self.rows,
                self.columns,
                entries,
                product
                    .domain_conditions
                    .iter()
                    .chain(coefficient.domain_conditions()),
                limits,
            )?;
            result = result.add_with_limits(&term, limits)?;
            if index + 1 < roots.len() {
                product =
                    product.mul_with_limits(&self.shift_by(&roots[index], limits)?, limits)?;
            }
        }
        Ok(result)
    }

    /// Computes the exact logarithm of a unipotent rational-function matrix.
    ///
    /// Uses the terminating series in `A - I`. Other matrices are rejected;
    /// no branch of the general matrix logarithm is inferred.
    pub fn matrix_log(&self) -> Result<Self, SymbolicMatrixError> {
        self.ensure_square()?;
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        check_determinant_dimension(self.rows, limits)?;
        let mut work = FieldWork::new(limits);
        let canonicalize = |matrix: &Self, work: &mut FieldWork| {
            matrix.try_map_entries(|entry| {
                Ok(work
                    .parse(entry)?
                    .to_expr()?
                    .with_conditions(entry.domain_conditions().iter().cloned()))
            })
        };
        let nilpotent = canonicalize(&self.shift_by(&Expr::integer(1), limits)?, &mut work)?;
        let mut power = nilpotent.clone();
        let mut result = Self::zeros_with_limits(self.rows, self.columns, limits)?;
        result.domain_conditions = nilpotent.domain_conditions.clone();
        for k in 1..self.rows {
            if power.stored_entries == 0 {
                break;
            }
            let sign = if k % 2 == 0 { -1 } else { 1 };
            let coefficient = Expr::from_normalized_rational(num_rational::BigRational::new(
                sign.into(),
                k.into(),
            ));
            let term = power
                .try_map_entries(|value| Ok(Expr::mul([coefficient.clone(), value.clone()])))?;
            result = result.add_with_limits(&term, limits)?;
            power = canonicalize(&power.mul_with_limits(&nilpotent, limits)?, &mut work)?;
        }
        if power.stored_entries != 0 {
            return Err(SymbolicMatrixError::MatrixLogNotUnipotent);
        }
        canonicalize(&result, &mut work)
    }

    fn quadratic_jordan_form(
        &self,
        [(left, _), (right, _)]: [(Expr, usize); 2],
        limits: SymbolicMatrixLimits,
    ) -> Result<(Self, Self), SymbolicMatrixError> {
        let mut work = FieldWork::new(limits);
        let diag = [work.parse(&self[(0, 0)])?, work.parse(&self[(1, 1)])?];
        let upper = work.parse(&self[(0, 1)])?;
        let lower = work.parse(&self[(1, 0)])?;
        let diagonal_difference = work.add(&diag[0], &diag[1].neg())?;
        let square = work.mul(&diagonal_difference, &diagonal_difference)?;
        let product = work.mul(&upper, &lower)?;
        let scaled_product = work.mul(
            &RationalFunction::from_rational(num_rational::BigRational::from_integer(4.into())),
            &product,
        )?;
        let discriminant = work.add(&square, &scaled_product)?;
        let use_lower =
            lower.as_rational().is_some_and(|_| !lower.is_zero()) || upper.as_rational().is_none();
        let (offdiag, offset) = if use_lower {
            (&lower, &diag[1])
        } else {
            (&upper, &diag[0])
        };
        let guard = nonzero_condition(discriminant.numerator(), limits)?;
        let chart = nonzero_condition(offdiag.numerator(), limits)?;
        let source = self
            .domain_conditions
            .iter()
            .chain(guard.iter())
            .chain(chart.iter());
        let offdiag = offdiag.to_expr()?;
        let offset = neg(&offset.to_expr()?);
        let diagonal = [left, right];
        // Subtracting the other eigenvalue projects, up to scale, onto this eigenspace.
        let basis = diagonal.iter().enumerate().flat_map(|(column, root)| {
            let delta = Expr::add([root.clone(), offset.clone()]);
            let [top, bottom] = if use_lower {
                [delta, offdiag.clone()]
            } else {
                [offdiag.clone(), delta]
            };
            [(0, column, top), (1, column, bottom)]
        });
        let basis = Self::from_decomposition_entries(2, 2, basis, source, limits)?;
        let jordan = Self::from_decomposition_entries(
            2,
            2,
            diagonal
                .into_iter()
                .enumerate()
                .map(|(i, root)| (i, i, root)),
            &basis.domain_conditions,
            limits,
        )?;
        Ok((basis, jordan))
    }

    fn is_diagonal(&self) -> bool {
        self.iter_stored().all(|(row, column, _)| row == column)
    }

    fn jordan_chains(
        &self,
        multiplicity: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Vec<SymbolicExprMatrix>>, SymbolicMatrixError> {
        let mut kernels = Vec::new();
        let mut power = self.clone();
        for length in 1..=multiplicity {
            let kernel = power.nullspace_with_limits(limits)?;
            let complete = kernel.len() == multiplicity;
            kernels.push(kernel);
            if complete || length == multiplicity {
                break;
            }
            power = power.mul_with_limits(self, limits)?;
        }
        let mut eigenvectors = Vec::new();
        let mut chains = Vec::new();
        let mut vectors = 0;
        // For length k, extend the already selected bottoms with independent
        // vectors in N^(k-1) ker(N^k); each new bottom contributes an entire chain.
        for (index, kernel) in kernels.into_iter().enumerate().rev() {
            for top in kernel {
                let mut chain = vec![top];
                for step in 0..index {
                    chain.push(self.mul_with_limits(&chain[step], limits)?);
                }
                eigenvectors.push(chain[index].clone());
                let candidates = Self::from_columns(self.rows, &eigenvectors, limits)?;
                let reduction = candidates.reduce(None, PivotDomain::Generic, limits)?;
                if reduction.pivots.len() < eigenvectors.len() {
                    eigenvectors.pop();
                    continue;
                }
                chain.reverse();
                chain[0].domain_conditions = reduction.conditions.into_iter().collect();
                vectors += chain.len();
                chains.push(chain);
                if vectors == multiplicity {
                    return Ok(chains);
                }
            }
        }
        unreachable!(
            "generalized kernels span the eigenspace with the given algebraic multiplicity"
        )
    }

    fn from_columns(
        rows: usize,
        columns: &[Self],
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
        let entries = columns.iter().enumerate().flat_map(|(column, vector)| {
            vector
                .iter_stored()
                .map(move |(row, _, value)| (row, column, value.clone()))
        });
        Self::from_decomposition_entries(
            rows,
            columns.len(),
            entries,
            columns.iter().flat_map(Self::domain_conditions),
            limits,
        )
    }

    fn gaussian_order_two_exp(
        &self,
        time: &Expr,
        limits: SymbolicMatrixLimits,
    ) -> Result<Option<Self>, SymbolicMatrixError> {
        let a = match GaussianRational::from_expr(&self[(0, 0)]) {
            Some(value) => value,
            None => return Ok(None),
        };
        let b = match GaussianRational::from_expr(&self[(0, 1)]) {
            Some(value) => value,
            None => return Ok(None),
        };
        let c = match GaussianRational::from_expr(&self[(1, 0)]) {
            Some(value) => value,
            None => return Ok(None),
        };
        let d = match GaussianRational::from_expr(&self[(1, 1)]) {
            Some(value) => value,
            None => return Ok(None),
        };
        if a.im.is_zero() && b.im.is_zero() && c.im.is_zero() && d.im.is_zero() {
            return Ok(None);
        }
        let half = GaussianRational::from_rational(BigRational::new(1.into(), 2.into()));
        let mu = a.add(&d).mul(&half);
        let b00 = a.sub(&d).mul(&half);
        let b11 = b00.neg();
        let delta = b00.mul(&b00).add(&b.mul(&c));
        let Some((c0, c1)) = gaussian_cayley_hamilton_coeffs(&delta, time)? else {
            return Ok(None);
        };
        let scale = exponential_at(&mu.to_expr(), time);
        let scale_is_one = mu.is_zero();
        let diag0 = Expr::add([c0.clone(), mul_gaussian_expr(&b00, &c1)]);
        let diag1 = Expr::add([c0, mul_gaussian_expr(&b11, &c1)]);
        let off01 = mul_gaussian_expr(&b, &c1);
        let off10 = mul_gaussian_expr(&c, &c1);
        let apply_scale = |expr: Expr| {
            if scale_is_one {
                expr
            } else {
                Expr::mul([scale.clone(), expr])
            }
        };
        let entries = [
            (0, 0, apply_scale(diag0)),
            (0, 1, apply_scale(off01)),
            (1, 0, apply_scale(off10)),
            (1, 1, apply_scale(diag1)),
        ];
        Self::from_decomposition_entries(2, 2, entries, &self.domain_conditions, limits).map(Some)
    }
}

fn confluent_exp_coefficients(
    roots: &[Expr],
    time: &Expr,
) -> Result<Vec<Expr>, SymbolicMatrixError> {
    let values: Vec<_> = roots
        .iter()
        .map(|root| exponential_at(root, time))
        .collect();
    if let ([left, right], [left_value, _]) = (roots, values.as_slice())
        && left != right
    {
        let slope = Expr::add([right.clone(), neg(left)]);
        if slope.free_symbols_iter().next().is_some() {
            // 1F1(1; 2; z) is the entire extension of (exp(z) - 1) / z.
            let z = Expr::mul([time.clone(), slope]);
            let entire = hypergeometric_pfq(&[Expr::integer(1)], &[Expr::integer(2)], z)?;
            return Ok(vec![
                left_value.clone(),
                Expr::mul([time.clone(), left_value.clone(), entire]),
            ]);
        }
    }
    let mut differences = values.clone();
    let mut coefficients = Vec::with_capacity(roots.len());
    let mut derivative_scale = Expr::integer(1);
    for order in 0..roots.len() {
        coefficients.push(differences[0].clone());
        let next = order + 1;
        derivative_scale = Expr::mul([
            derivative_scale,
            time.clone(),
            Expr::from_normalized_rational(num_rational::BigRational::new(1.into(), next.into())),
        ]);
        for start in 0..roots.len() - next {
            let (left, right) = (&roots[start], &roots[start + next]);
            differences[start] = if left == right {
                Expr::mul([values[start].clone(), derivative_scale.clone()])
            } else {
                let numerator =
                    Expr::add([differences[start + 1].clone(), neg(&differences[start])]);
                let denominator = Expr::add([right.clone(), neg(left)]);
                let inverse = Expr::pow(denominator, -1).map_err(RationalFunctionError::from)?;
                Expr::mul([numerator, inverse])
            };
        }
    }
    Ok(coefficients)
}

fn exponential_at(root: &Expr, time: &Expr) -> Expr {
    if is_algebraic_zero(root) {
        Expr::integer(1).with_conditions(root.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [Expr::mul([time.clone(), root.clone()])])
    }
}

fn neg(expression: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression.clone()])
}

#[derive(Clone)]
struct GaussianRational {
    re: BigRational,
    im: BigRational,
}

impl GaussianRational {
    fn from_rational(re: BigRational) -> Self {
        Self {
            re,
            im: BigRational::zero(),
        }
    }

    fn imaginary_unit() -> Self {
        Self {
            re: BigRational::zero(),
            im: BigRational::one(),
        }
    }

    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }

    fn neg(&self) -> Self {
        Self {
            re: -&self.re,
            im: -&self.im,
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            re: &self.re + &other.re,
            im: &self.im + &other.im,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        Self {
            re: &self.re - &other.re,
            im: &self.im - &other.im,
        }
    }

    fn mul(&self, other: &Self) -> Self {
        Self {
            re: &self.re * &other.re - &self.im * &other.im,
            im: &self.re * &other.im + &self.im * &other.re,
        }
    }

    fn inv(&self) -> Option<Self> {
        let norm_sq = &self.re * &self.re + &self.im * &self.im;
        if norm_sq.is_zero() {
            return None;
        }
        Some(Self {
            re: &self.re / &norm_sq,
            im: -&self.im / &norm_sq,
        })
    }

    fn pow_i32(&self, exp: i32) -> Option<Self> {
        let (mut base, mut power) = if exp < 0 {
            (self.inv()?, exp.unsigned_abs())
        } else {
            (self.clone(), exp as u32)
        };
        let mut acc = Self::from_rational(BigRational::one());
        while power > 0 {
            if power & 1 == 1 {
                acc = acc.mul(&base);
            }
            power >>= 1;
            if power > 0 {
                base = base.mul(&base);
            }
        }
        Some(acc)
    }

    fn from_expr(expr: &Expr) -> Option<Self> {
        match expr.view() {
            ExprView::Rational(value) => Some(Self::from_rational(value.clone())),
            ExprView::Function { function, args } if function.name() == "I" && args.is_empty() => {
                Some(Self::imaginary_unit())
            }
            ExprView::Add(terms) => {
                let mut acc = Self::from_rational(BigRational::zero());
                for term in terms {
                    acc = acc.add(&Self::from_expr(term)?);
                }
                Some(acc)
            }
            ExprView::Mul(factors) => {
                let mut acc = Self::from_rational(BigRational::one());
                for factor in factors {
                    acc = acc.mul(&Self::from_expr(factor)?);
                }
                Some(acc)
            }
            ExprView::Pow { base, exponent } => {
                let exp = exponent.to_i32()?;
                if exp.unsigned_abs() > 32 {
                    return None;
                }
                Self::from_expr(base)?.pow_i32(exp)
            }
            _ => None,
        }
    }

    fn to_expr(&self) -> Expr {
        let imag_unit = Expr::apply("I", []);
        let im_term = if self.im.is_zero() {
            None
        } else if self.im.is_one() {
            Some(imag_unit)
        } else {
            Some(Expr::mul([
                Expr::from_normalized_rational(self.im.clone()),
                imag_unit,
            ]))
        };
        match (self.re.is_zero(), im_term) {
            (true, None) => Expr::integer(0),
            (true, Some(im)) => im,
            (false, None) => Expr::from_normalized_rational(self.re.clone()),
            (false, Some(im)) => Expr::add([Expr::from_normalized_rational(self.re.clone()), im]),
        }
    }
}

fn mul_gaussian_expr(coeff: &GaussianRational, expr: &Expr) -> Expr {
    if coeff.is_zero() {
        Expr::integer(0)
    } else if coeff.re.is_one() && coeff.im.is_zero() {
        expr.clone()
    } else {
        Expr::mul([coeff.to_expr(), expr.clone()])
    }
}

fn exact_rational_sqrt(value: &BigRational) -> Option<BigRational> {
    if value.is_negative() {
        return None;
    }
    let num_root = value.numer().sqrt();
    let den_root = value.denom().sqrt();
    if &num_root * &num_root == *value.numer() && &den_root * &den_root == *value.denom() {
        Some(BigRational::new(num_root, den_root))
    } else {
        None
    }
}

fn positive_sqrt_expr(value: &BigRational) -> Result<(Expr, Expr), SymbolicMatrixError> {
    if let Some(root) = exact_rational_sqrt(value) {
        let inv = root.recip();
        Ok((
            Expr::from_normalized_rational(root),
            Expr::from_normalized_rational(inv),
        ))
    } else {
        let rad = Expr::pow_rational(
            Expr::from_normalized_rational(value.clone()),
            BigRational::new(1.into(), 2.into()),
        )
        .map_err(RationalFunctionError::from)?;
        let inv = Expr::pow_rational(
            Expr::from_normalized_rational(value.clone()),
            BigRational::new(BigInt::from(-1), BigInt::from(2)),
        )
        .map_err(RationalFunctionError::from)?;
        Ok((rad, inv))
    }
}

fn gaussian_cayley_hamilton_coeffs(
    delta: &GaussianRational,
    time: &Expr,
) -> Result<Option<(Expr, Expr)>, SymbolicMatrixError> {
    if delta.is_zero() {
        return Ok(Some((Expr::integer(1), time.clone())));
    }
    if delta.im.is_zero() && delta.re.is_negative() {
        let omega_sq = -&delta.re;
        let (omega, inv_omega) = positive_sqrt_expr(&omega_sq)?;
        let angle = if omega == Expr::integer(1) {
            time.clone()
        } else {
            Expr::mul([omega, time.clone()])
        };
        let c0 = Expr::apply("cos", [angle.clone()]);
        let sin_part = Expr::apply("sin", [angle]);
        let c1 = if inv_omega == Expr::integer(1) {
            sin_part
        } else {
            Expr::mul([inv_omega, sin_part])
        };
        return Ok(Some((c0, c1)));
    }
    let half_rat = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    if delta.im.is_zero() && delta.re.is_positive() {
        let (alpha, inv_alpha) = positive_sqrt_expr(&delta.re)?;
        let pos = exponential_at(&alpha, time);
        let neg_exp = exponential_at(&neg(&alpha), time);
        let c0 = Expr::mul([half_rat.clone(), Expr::add([pos.clone(), neg_exp.clone()])]);
        let c1 = Expr::mul([half_rat, inv_alpha, Expr::add([pos, neg(&neg_exp)])]);
        return Ok(Some((c0, c1)));
    }
    // Check if delta has an exact Gaussian-rational square root.
    let norm_sq = &delta.re * &delta.re + &delta.im * &delta.im;
    let Some(r) = exact_rational_sqrt(&norm_sq) else {
        return Ok(None);
    };
    let two = BigRational::from_integer(2.into());
    let Some(u) = exact_rational_sqrt(&((&r + &delta.re) / &two)) else {
        return Ok(None);
    };
    let Some(v_abs) = exact_rational_sqrt(&((&r - &delta.re) / &two)) else {
        return Ok(None);
    };
    let v = if delta.im.is_negative() {
        -v_abs
    } else {
        v_abs
    };
    let root = GaussianRational { re: u, im: v };
    let Some(inv_root) = root.inv() else {
        return Ok(None);
    };
    let root_expr = root.to_expr();
    let pos = exponential_at(&root_expr, time);
    let neg_exp = exponential_at(&root.neg().to_expr(), time);
    let c0 = Expr::mul([half_rat.clone(), Expr::add([pos.clone(), neg_exp.clone()])]);
    let c1 = Expr::mul([
        half_rat,
        inv_root.to_expr(),
        Expr::add([pos, neg(&neg_exp)]),
    ]);
    Ok(Some((c0, c1)))
}
