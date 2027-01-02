use super::conditions_contain_symbol;
use super::determinant::check_determinant_dimension;
use super::elimination::PivotDomain;
use super::field::FieldWork;
use super::number_field::rational_jordan_entries;
use super::{SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, is_algebraic_zero};
use crate::math::MAX_NUMERIC_RATIONAL_BITS;
use crate::math::primitives::complex_branch::gaussian_square_root;
use crate::math::{RationalFunctionError, hypergeometric_pfq};
use crate::{Expr, ExprView, RationalFunction, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::extension::ExtensionError;
use symrs_algebra::{GaussianRational, GaussianRationalError};
use symrs_core::expr::exact_rational_sqrt;

impl SymbolicExprMatrix {
    /// Returns `(P, J)` with `A P = P J` and nonsingular `P` over the retained domain.
    ///
    /// Each Jordan block has ones on its superdiagonal. Rational matrices may
    /// have algebraic eigenvalues, rendered as exact radicals or indexed roots.
    /// Symbolic matrices require a spectrum split over algebraic coefficients, except for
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
        if let Some(entries) = self.rational_entries()? {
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
            crate::check_cancelled()?;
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
        let (reduction, _) = basis.reduce(PivotDomain::DeterminantGuard, limits)?;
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
            crate::check_cancelled()?;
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
            crate::check_cancelled()?;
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
        let mut work = self.field_work(None, None, limits)?;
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
        let guard = work.nonzero_condition(discriminant.numerator())?;
        let chart = work.nonzero_condition(offdiag.numerator())?;
        let source = self
            .domain_conditions
            .iter()
            .chain(guard.iter())
            .chain(chart.iter());
        let offdiag = work.expressions().convert(offdiag)?;
        let offset = neg(&work.expressions().convert(offset)?);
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
            crate::check_cancelled()?;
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
                crate::check_cancelled()?;
                let mut chain = vec![top];
                for step in 0..index {
                    chain.push(self.mul_with_limits(&chain[step], limits)?);
                }
                eigenvectors.push(chain[index].clone());
                let candidates = Self::from_columns(self.rows, &eigenvectors, limits)?;
                let (reduction, _) = candidates.reduce(PivotDomain::Generic, limits)?;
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
        // A Gaussian power can reduce to a real scalar even when its source contains I.
        if self
            .iter_stored()
            .all(|(_, _, entry)| entry.as_rational().is_some())
        {
            return Ok(None);
        }
        let [a, b, c, d] = match self.gaussian_entries() {
            Ok(entries) => entries,
            Err(SymbolicMatrixError::AlgebraicExtension(ExtensionError::NotPolynomial)) => {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let half = GaussianRational::from_rational(BigRational::new(1.into(), 2.into()))?;
        let mu = (a.clone() + d.clone()) * half.clone();
        let b00 = (a - d) * half;
        let b11 = -b00.clone();
        let delta = &b00 * &b00 + &b * &c;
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

    fn gaussian_entries(&self) -> Result<[GaussianRational; 4], SymbolicMatrixError> {
        let entry = |row: usize, column: usize| -> Result<_, SymbolicMatrixError> {
            let expression = &self[(row, column)];
            if expression.subexprs().any(|node| {
                matches!(node.view(), ExprView::Pow { exponent, .. } if exponent.bits() > MAX_NUMERIC_RATIONAL_BITS)
            }) {
                return Err(ExtensionError::ResourceLimit.into());
            }
            Ok(GaussianRational::from_expr_with_bit_budget(
                expression,
                Some(MAX_NUMERIC_RATIONAL_BITS),
            )?)
        };
        Ok([entry(0, 0)?, entry(0, 1)?, entry(1, 0)?, entry(1, 1)?])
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
        crate::check_cancelled()?;
        coefficients.push(differences[0].clone());
        let next = order + 1;
        derivative_scale = Expr::mul([
            derivative_scale,
            time.clone(),
            Expr::from_normalized_rational(num_rational::BigRational::new(1.into(), next.into())),
        ]);
        for start in 0..roots.len() - next {
            crate::check_cancelled()?;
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

impl From<GaussianRationalError> for SymbolicMatrixError {
    fn from(error: GaussianRationalError) -> Self {
        match error {
            GaussianRationalError::Cancelled(error) => Self::Cancelled(error),
            GaussianRationalError::UnsupportedExpression => ExtensionError::NotPolynomial.into(),
            GaussianRationalError::BitBudgetExceeded { .. } => ExtensionError::ResourceLimit.into(),
            GaussianRationalError::DivisionByZero
            | GaussianRationalError::InvalidRationalComponent => {
                ExtensionError::DivisionByZero.into()
            }
        }
    }
}

fn mul_gaussian_expr(coeff: &GaussianRational, expr: &Expr) -> Expr {
    if coeff.is_zero() {
        Expr::integer(0)
    } else if coeff.as_rational().is_some_and(One::is_one) {
        expr.clone()
    } else {
        Expr::mul([coeff.to_expr(), expr.clone()])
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
    if delta.is_real() && delta.real_part().is_negative() {
        let omega_sq = -delta.real_part();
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
    if delta.is_real() && delta.real_part().is_positive() {
        let (alpha, inv_alpha) = positive_sqrt_expr(delta.real_part())?;
        let pos = exponential_at(&alpha, time);
        let neg_exp = exponential_at(&neg(&alpha), time);
        let c0 = Expr::mul([half_rat.clone(), Expr::add([pos.clone(), neg_exp.clone()])]);
        let c1 = Expr::mul([half_rat, inv_alpha, Expr::add([pos, neg(&neg_exp)])]);
        return Ok(Some((c0, c1)));
    }
    let Some(root) = gaussian_square_root(delta) else {
        return Ok(None);
    };
    let inv_root = GaussianRational::one().try_div(&root)?;
    let root_expr = root.to_expr();
    let pos = exponential_at(&root_expr, time);
    let neg_exp = exponential_at(&(-root).to_expr(), time);
    let c0 = Expr::mul([half_rat.clone(), Expr::add([pos.clone(), neg_exp.clone()])]);
    let c1 = Expr::mul([
        half_rat,
        inv_root.to_expr(),
        Expr::add([pos, neg(&neg_exp)]),
    ]);
    Ok(Some((c0, c1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_plus_i() -> Expr {
        Expr::add([Expr::integer(1), Expr::apply("I", [])])
    }

    #[test]
    fn gaussian_power_reuses_shared_bases_after_exact_cancellation() {
        let mut base = Expr::apply("I", []);
        for depth in 1..=40 {
            base = Expr::add([
                Expr::pow(base.clone(), 2).unwrap(),
                Expr::pow(base, 4).unwrap(),
            ]);
            if matches!(depth, 10 | 20 | 40) {
                assert!(GaussianRational::from_expr(&base).unwrap().is_zero());
            }
        }
    }

    #[test]
    fn gaussian_power_recognizes_large_signed_exponents() {
        let power = |n: i64| {
            GaussianRational::from_expr(&Expr::pow(one_plus_i(), n).unwrap())
                .unwrap()
                .to_expr()
        };
        assert_eq!(power(40), Expr::integer(1 << 20));
        let real_entry = Expr::pow(one_plus_i(), 40).unwrap();
        assert_eq!(
            nilpotent(real_entry).matrix_exp(None).unwrap()[(0, 1)],
            Expr::integer(1 << 20)
        );
        assert_eq!(power(-40), Expr::rational(1, 1 << 20).unwrap());
        let unit = Expr::pow(Expr::apply("I", []), BigInt::one() << 80_usize).unwrap();
        assert_eq!(
            GaussianRational::from_expr(&unit).unwrap().to_expr(),
            Expr::integer(1)
        );
    }

    fn nilpotent(entry: Expr) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(0), entry],
            vec![Expr::integer(0), Expr::integer(0)],
        ])
        .unwrap()
    }

    #[test]
    fn gaussian_powers_reduce_exactly_in_nilpotent_exponentials() {
        for exponent in [41_usize, 257, 4097] {
            let entry = Expr::pow(one_plus_i(), exponent).unwrap();
            let result = nilpotent(entry).matrix_exp(None).unwrap();
            let scale = Expr::integer(BigInt::one() << (exponent / 2));
            assert_eq!(
                result[(0, 1)],
                Expr::add([scale.clone(), Expr::mul([scale, Expr::apply("I", [])])])
            );
            assert_eq!(result[(0, 0)], Expr::integer(1));
            assert_eq!(result[(1, 1)], Expr::integer(1));
        }
    }

    #[test]
    fn gaussian_power_reports_excessive_coefficient_growth() {
        let boundary = 2 * MAX_NUMERIC_RATIONAL_BITS;
        for exponent in [
            BigInt::from(boundary),
            -BigInt::from(boundary),
            BigInt::one() << MAX_NUMERIC_RATIONAL_BITS,
        ] {
            let entry = Expr::pow(one_plus_i(), exponent).unwrap();
            assert!(matches!(
                nilpotent(entry).matrix_exp(None),
                Err(SymbolicMatrixError::AlgebraicExtension(
                    ExtensionError::ResourceLimit
                ))
            ));
        }
    }
}
