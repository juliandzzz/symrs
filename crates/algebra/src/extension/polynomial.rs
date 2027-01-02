use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;

use super::rational::{factor_rational, is_square_free};
use super::{AlgExtElem, AlgebraicExtension, ExtensionError};
use crate::factorization::FactorizationLimits;
use crate::linear::dense_modular::solve_rational;
use crate::linear::exact_field::FieldError;
use crate::linear::{CanonicalRing, DenseMatrix, fraction_free};
use crate::univariate::{UniPolynomial, gcd_witness_with};
use crate::{Expr, Symbol};

/// A dense univariate polynomial with exact coefficients in one number field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtPoly {
    field: AlgebraicExtension,
    coefficients: Vec<AlgExtElem>,
}

impl ExtPoly {
    /// Constructs a polynomial from ascending coefficients in the given field.
    pub fn new(
        field: &AlgebraicExtension,
        coefficients: Vec<AlgExtElem>,
    ) -> Result<Self, ExtensionError> {
        for coefficient in &coefficients {
            field.require_same(coefficient.field())?;
        }
        Ok(Self::normalized(field, coefficients))
    }

    /// Embeds a rational polynomial, with coefficients in ascending order.
    pub fn from_rationals(
        field: &AlgebraicExtension,
        coefficients: impl IntoIterator<Item = BigRational>,
    ) -> Self {
        Self::normalized(
            field,
            coefficients
                .into_iter()
                .map(|c| field.from_rational(c))
                .collect(),
        )
    }

    pub fn zero(field: &AlgebraicExtension) -> Self {
        Self::normalized(field, Vec::new())
    }

    pub fn one(field: &AlgebraicExtension) -> Self {
        Self::constant(field.one())
    }

    pub fn zero_like(&self) -> Self {
        Self::zero(&self.field)
    }

    pub fn one_like(&self) -> Self {
        Self::one(&self.field)
    }

    pub fn constant(value: AlgExtElem) -> Self {
        let field = value.field().clone();
        Self::normalized(&field, vec![value])
    }

    pub fn field(&self) -> &AlgebraicExtension {
        &self.field
    }

    /// Largest numerator or denominator bit length across power-basis coordinates.
    pub fn coefficient_bits(&self) -> u64 {
        self.coefficients
            .iter()
            .map(AlgExtElem::coefficient_bits)
            .max()
            .unwrap_or(0)
    }

    /// Degree, or `None` for the zero polynomial.
    pub fn degree(&self) -> Option<usize> {
        self.coefficients.len().checked_sub(1)
    }

    pub fn leading_coefficient(&self) -> Option<&AlgExtElem> {
        self.coefficients.last()
    }

    pub fn coefficient(&self, degree: usize) -> AlgExtElem {
        self.coefficients
            .get(degree)
            .cloned()
            .unwrap_or_else(|| self.field.zero())
    }

    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    pub fn is_one(&self) -> bool {
        self.degree() == Some(0) && self.coefficients[0].is_one()
    }

    pub fn add(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.combine(other, AlgExtElem::add)
    }

    pub fn sub(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.combine(other, AlgExtElem::sub)
    }

    pub fn mul(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero(&self.field));
        }
        let mut result =
            vec![self.field.zero(); self.coefficients.len() + other.coefficients.len() - 1];
        for (i, a) in self
            .coefficients
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
        {
            symrs_core::check_cancelled()?;
            for (j, b) in other
                .coefficients
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
            {
                result[i + j] = result[i + j].add(&a.mul(b)?)?;
            }
        }
        Ok(Self::normalized(&self.field, result))
    }

    pub fn scale(&self, scalar: &AlgExtElem) -> Result<Self, ExtensionError> {
        self.field.require_same(scalar.field())?;
        let result = self
            .coefficients
            .iter()
            .map(|c| c.mul(scalar))
            .collect::<Result<_, _>>()?;
        Ok(Self::normalized(&self.field, result))
    }

    pub fn pow(&self, mut exponent: u32) -> Result<Self, ExtensionError> {
        let mut result = Self::one(&self.field);
        let mut base = self.clone();
        while exponent != 0 {
            if exponent & 1 == 1 {
                result = result.mul(&base)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(result)
    }

    /// Long division with a degree-bounded remainder.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), ExtensionError> {
        self.field.require_same(&divisor.field)?;
        let leading = divisor
            .leading_coefficient()
            .ok_or(ExtensionError::DivisionByZero)?;
        if self.coefficients.len() < divisor.coefficients.len() {
            return Ok((Self::zero(&self.field), self.clone()));
        }
        let inv = leading.inverse()?;
        let mut remainder = self.coefficients.clone();
        let mut quotient =
            vec![self.field.zero(); self.coefficients.len() - divisor.coefficients.len() + 1];
        for offset in (0..quotient.len()).rev() {
            symrs_core::check_cancelled()?;
            let top = remainder.pop().expect("descending long division");
            if top.is_zero() {
                continue;
            }
            let coefficient = top.mul(&inv)?;
            for (r, d) in remainder[offset..].iter_mut().zip(&divisor.coefficients) {
                *r = r.sub(&coefficient.mul(d)?)?;
            }
            quotient[offset] = coefficient;
        }
        Ok((
            Self::normalized(&self.field, quotient),
            Self::normalized(&self.field, remainder),
        ))
    }

    pub fn exact_div(&self, divisor: &Self) -> Result<Self, ExtensionError> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        if remainder.is_zero() {
            Ok(quotient)
        } else {
            Err(ExtensionError::InexactDivision)
        }
    }

    /// The reduced inverse over this number field, or `None` for a non-unit
    /// or a modulus of nonpositive degree.
    ///
    /// # Errors
    /// Reports incompatible coefficient fields, cancellation, or failed field arithmetic.
    pub fn inverse_mod(&self, modulus: &Self) -> Result<Option<Self>, ExtensionError> {
        symrs_core::check_cancelled()?;
        self.field.require_same(modulus.field())?;
        if modulus.degree() <= Some(0) {
            return Ok(None);
        }
        let (gcd, witness) = gcd_witness_with(
            modulus.clone(),
            self.div_rem(modulus)?.1,
            (self.zero_like(), self.one_like()),
            Self::degree,
            |a, b| a.div_rem(b),
            |s, q, t| s.sub(&q.mul(t)?),
        )?;
        if gcd.degree() != Some(0) {
            return Ok(None);
        }
        Ok(Some(witness.scale(&gcd.coefficient(0).inverse()?)?))
    }

    /// The monic associate of a nonzero polynomial (and zero otherwise).
    pub fn monic(&self) -> Result<Self, ExtensionError> {
        match self.leading_coefficient() {
            Some(leading) if !leading.is_one() => self.scale(&leading.inverse()?),
            _ => Ok(self.clone()),
        }
    }

    /// The monic Euclidean GCD; gcd(0, 0) = 0.
    pub fn gcd(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(other.field())?;
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
            symrs_core::check_cancelled()?;
            if b.degree() == Some(0) {
                return Ok(Self::one(&self.field));
            }
            if b.degree() == Some(1) {
                // Test divisibility at the root; normalize the linear factor only once.
                let linear = b.monic()?;
                return if a.evaluate(&linear.coefficient(0).neg())?.is_zero() {
                    Ok(linear)
                } else {
                    Ok(Self::one(&self.field))
                };
            }
            let (_, remainder) = a.div_rem(&b)?;
            (a, b) = (b, remainder);
        }
        a.monic()
    }

    pub fn derivative(&self) -> Self {
        let coefficients = self
            .coefficients
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, c)| {
                c.mul(
                    &self
                        .field
                        .from_rational(BigRational::from_integer(i.into())),
                )
                .expect("coefficient field")
            })
            .collect();
        Self::normalized(&self.field, coefficients)
    }

    /// Change coefficient fields along an embedding, including for the zero polynomial.
    pub(super) fn transport(
        &self,
        source: &AlgebraicExtension,
        target: &AlgebraicExtension,
        image: impl Fn(&AlgExtElem) -> Result<AlgExtElem, ExtensionError>,
    ) -> Result<Self, ExtensionError> {
        source.require_same(&self.field)?;
        Self::new(
            target,
            self.coefficients
                .iter()
                .map(image)
                .collect::<Result<_, _>>()?,
        )
    }

    /// Substitutes x + amount for x.
    pub fn shift(&self, amount: &AlgExtElem) -> Result<Self, ExtensionError> {
        self.field.require_same(amount.field())?;
        if amount.is_zero() {
            return Ok(self.clone());
        }
        let x_plus = Self::normalized(&self.field, vec![amount.clone(), self.field.one()]);
        self.coefficients
            .iter()
            .rev()
            .try_fold(Self::zero(&self.field), |p, c| {
                p.mul(&x_plus)?.add(&Self::constant(c.clone()))
            })
    }

    /// Evaluates this polynomial in its coefficient field.
    pub fn evaluate(&self, point: &AlgExtElem) -> Result<AlgExtElem, ExtensionError> {
        self.field.require_same(point.field())?;
        self.coefficients
            .iter()
            .rev()
            .try_fold(self.field.zero(), |p, c| {
                symrs_core::check_cancelled()?;
                p.mul(point)?.add(c)
            })
    }

    /// Yun decomposition into monic square-free components and multiplicities.
    /// The input leading coefficient is not part of the result.
    pub fn square_free(&self) -> Result<Vec<(Self, u32)>, ExtensionError> {
        if self.is_zero() {
            return Err(ExtensionError::ZeroPolynomial);
        }
        let f = self.monic()?;
        let mut common = f.gcd(&f.derivative())?;
        let mut distinct = f.exact_div(&common)?;
        let mut factors = Vec::new();
        let mut multiplicity = 1u32;
        while !distinct.is_one() {
            symrs_core::check_cancelled()?;
            let overlap = distinct.gcd(&common)?;
            let factor = distinct.exact_div(&overlap)?;
            if !factor.is_one() {
                factors.push((factor, multiplicity));
            }
            common = common.exact_div(&overlap)?;
            distinct = overlap;
            multiplicity = multiplicity
                .checked_add(1)
                .ok_or(ExtensionError::ResourceLimit)?;
        }
        debug_assert!(common.is_one());
        Ok(factors)
    }

    /// Renders the polynomial without introducing a symbol for the field generator.
    pub fn to_expr(&self, variable: &Symbol) -> Expr {
        let x = Expr::symbol(variable.name());
        Expr::add(
            self.coefficients
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
                .map(|(degree, c)| {
                    if degree == 0 {
                        c.to_expr()
                    } else {
                        Expr::mul([
                            c.to_expr(),
                            Expr::pow(x.clone(), degree).expect("positive power"),
                        ])
                    }
                }),
        )
    }

    pub(super) fn embed(field: &AlgebraicExtension, value: &UniPolynomial) -> Self {
        Self::from_rationals(field, super::rational::coefficients(value))
    }

    fn combine(
        &self,
        other: &Self,
        operation: impl Fn(&AlgExtElem, &AlgExtElem) -> Result<AlgExtElem, ExtensionError>,
    ) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        let result = (0..self.coefficients.len().max(other.coefficients.len()))
            .map(|i| operation(&self.coefficient(i), &other.coefficient(i)))
            .collect::<Result<_, _>>()?;
        Ok(Self::normalized(&self.field, result))
    }

    fn normalized(field: &AlgebraicExtension, mut coefficients: Vec<AlgExtElem>) -> Self {
        while coefficients.last().is_some_and(AlgExtElem::is_zero) {
            coefficients.pop();
        }
        Self {
            field: field.clone(),
            coefficients,
        }
    }

    /// The norm in Q[x], equivalently Res_t(m(t), f(x,t)).
    pub fn norm(&self) -> Result<UniPolynomial, ExtensionError> {
        let Some(degree) = self.degree() else {
            return Ok(UniPolynomial::zero());
        };
        let field = self.field();
        let d = field.degree();
        symrs_core::check_cancelled()?;
        // Even the initial dense multiplication matrix must fit before Bareiss elimination.
        let bytes = d
            .saturating_mul(d)
            .saturating_mul(degree + 1)
            .saturating_mul(size_of::<BigRational>());
        if bytes > 256 << 20 {
            return Err(ExtensionError::ResourceLimit);
        }
        let mut column: Vec<_> = (0..d)
            .map(|row| {
                UniPolynomial::from_coefficients(
                    (0..=degree).map(|j| self.coefficient(j).coefficient(row)),
                )
            })
            .collect();
        let modulus: Vec<_> = field.minimal_polynomial().take(d).collect();
        let mut multiplication = DenseMatrix::from_fn(d, d, |_, _| UniPolynomial::zero())
            .map_err(|_| ExtensionError::ResourceLimit)?;
        for j in 0..d {
            symrs_core::check_cancelled()?;
            for (i, value) in column.iter().enumerate() {
                multiplication[(i, j)] = value.clone();
            }
            if j + 1 < d {
                // The next column represents t^(j+1) f, reduced by the monic modulus.
                column.rotate_right(1);
                let top = std::mem::take(&mut column[0]);
                for (entry, coefficient) in column.iter_mut().zip(&modulus) {
                    *entry -= top.scale(coefficient);
                }
            }
        }
        fraction_free::determinant(&CanonicalRing, &multiplication)
            .map_err(|error| match error {
                FieldError::Cancelled(e) => ExtensionError::Cancelled(e),
                FieldError::Shape(_) => ExtensionError::ResourceLimit,
                FieldError::NonUnit => ExtensionError::CertificationFailed,
                FieldError::Arithmetic(never) => match never {},
            })?
            .ok_or(ExtensionError::CertificationFailed)
    }

    // The only non-separable monic quadratic is (x − r)², with r = −b/2.
    pub(super) fn repeated_quadratic_root(&self) -> Result<Option<AlgExtElem>, ExtensionError> {
        let half = self
            .field
            .from_rational(BigRational::new(1.into(), 2.into()));
        let root = self.coefficients[1].neg().mul(&half)?;
        Ok((root.mul(&root)? == self.coefficients[0]).then_some(root))
    }

    // In K[β]/(β² + bβ + a), the powers of θ = α + cβ span iff θ separates
    // all conjugate pairs (the quadratic is square-free). In that basis the
    // relation for θᴰ is the full monic norm, and the same solve recovers α.
    pub(super) fn quadratic_power_basis(
        &self,
        scale: &BigRational,
    ) -> Result<Option<(UniPolynomial, UniPolynomial)>, ExtensionError> {
        let field = &self.field;
        let d = field.degree();
        let dimension = 2 * d;
        if dimension
            .saturating_mul(dimension)
            .saturating_mul(size_of::<BigRational>())
            > crate::MAX_DENSE_WORKSPACE_BYTES
        {
            return Err(ExtensionError::ResourceLimit);
        }
        let mut basis = DenseMatrix::from_fn(dimension, dimension, |_, _| BigRational::zero())
            .map_err(|_| ExtensionError::ResourceLimit)?;
        let alpha = field.generator();
        let c = field.from_rational(scale.clone());
        let ca = c.mul(&self.coefficients[0])?;
        let alpha_minus_cb = alpha.sub(&c.mul(&self.coefficients[1])?)?;
        let (mut u, mut v) = (field.one(), field.zero());
        for j in 0..dimension {
            symrs_core::check_cancelled()?;
            for i in 0..d {
                basis[(i, j)] = u.coefficient(i);
                basis[(i + d, j)] = v.coefficient(i);
            }
            // θ(u + vβ) = (αu − cav) + (cu + (α − cb)v)β.
            (u, v) = (
                alpha.mul(&u)?.sub(&ca.mul(&v)?)?,
                c.mul(&u)?.add(&alpha_minus_cb.mul(&v)?)?,
            );
        }
        let rhs = DenseMatrix::from_fn(dimension, 2, |i, j| match (j, i < d) {
            (0, true) => u.coefficient(i),
            (0, false) => v.coefficient(i - d),
            _ => alpha.coefficient(i),
        })
        .map_err(|_| ExtensionError::ResourceLimit)?;
        let Some(solution) = solve_rational(&basis, &rhs)? else {
            return Ok(None);
        };
        let norm = UniPolynomial::from_coefficients(
            (0..dimension)
                .map(|i| -&solution[(i, 0)])
                .chain([BigRational::one()]),
        );
        let image =
            UniPolynomial::from_coefficients((0..dimension).map(|i| solution[(i, 1)].clone()));
        Ok(Some((norm, image)))
    }

    // h selects one conjugacy class of θ. Its common linear factor with
    // c² f((x−α)/c) recovers the root over this copy of K.
    pub(super) fn quadratic_root_from_norm(
        &self,
        h: &UniPolynomial,
        scale: &BigRational,
    ) -> Result<AlgExtElem, ExtensionError> {
        let base = &self.field;
        let alpha = base.generator();
        let shifted = self.scale_roots(scale)?.shift(&alpha.neg())?;
        let common = shifted.gcd(&ExtPoly::embed(base, h))?;
        if common.degree() != Some(1) {
            return Err(ExtensionError::CertificationFailed);
        }
        let root = common
            .coefficient(0)
            .neg()
            .sub(&alpha)?
            .mul(&base.from_rational(scale.recip()))?;
        if !self.evaluate(&root)?.is_zero() {
            return Err(ExtensionError::CertificationFailed);
        }
        Ok(root)
    }

    /// Find a positive scale c for which α + cβ separates all conjugate pairs.
    pub(super) fn separating_norm(
        &self,
        max_scales: usize,
        limits: FactorizationLimits,
    ) -> Result<(BigRational, Self, UniPolynomial), ExtensionError> {
        let trials = self.separating_trials(limits)?;
        let monic = self.monic()?;
        let minus_alpha = self.field.generator().neg();
        for c in 1..=trials {
            symrs_core::check_cancelled()?;
            if c > max_scales {
                return Err(ExtensionError::ResourceLimit);
            }
            let scale = BigRational::from_integer(c.into());
            let scaled = monic.scale_roots(&scale)?;
            let norm = scaled.shift(&minus_alpha)?.norm()?;
            if norm.coefficient_bits() > limits.max_coefficient_bits {
                return Err(ExtensionError::ResourceLimit);
            }
            if is_square_free(&norm) {
                return Ok((scale, scaled, norm));
            }
            if c == 1 && !monic.gcd(&monic.derivative())?.is_one() {
                return Err(ExtensionError::ReducibleMinimalPolynomial);
            }
        }
        Err(ExtensionError::CertificationFailed)
    }

    /// Recover the base generator and relative root from a separating norm.
    pub(super) fn recover_pair(
        &self,
        field: &AlgebraicExtension,
        scale: &BigRational,
    ) -> Result<(AlgExtElem, AlgExtElem), ExtensionError> {
        let theta = field.generator();
        let argument = Self::new(field, vec![theta.clone(), field.one().neg()])?;
        // Before recovering α, the coefficients a_j(α) must be lifted as
        // polynomials a_j(u), not as constants in the target field.
        let relation = self
            .coefficients
            .iter()
            .rev()
            .try_fold(Self::zero(field), |p, c| {
                p.mul(&argument)?.add(&Self::embed(field, c.power_basis()))
            })?;
        let minimal = Self::embed(field, self.field.modulus());
        let common = minimal.gcd(&relation)?;
        if common.degree() != Some(1) {
            return Err(ExtensionError::CertificationFailed);
        }
        let alpha = common.coefficient(0).neg();
        if !minimal.evaluate(&alpha)?.is_zero() || !relation.evaluate(&alpha)?.is_zero() {
            return Err(ExtensionError::CertificationFailed);
        }
        let beta = theta
            .sub(&alpha)?
            .mul(&field.from_rational(scale.recip()))?;
        Ok((alpha, beta))
    }

    // c^n f(y/c) has roots cβ and retains the original leading coefficient.
    fn scale_roots(&self, scale: &BigRational) -> Result<Self, ExtensionError> {
        if scale.is_one() {
            return Ok(self.clone());
        }
        let mut coefficients = Vec::with_capacity(self.coefficients.len());
        let mut power = BigRational::one();
        for coefficient in self.coefficients.iter().rev() {
            symrs_core::check_cancelled()?;
            coefficients.push(coefficient.mul(&self.field.from_rational(power.clone()))?);
            power *= scale;
        }
        coefficients.reverse();
        Ok(Self::normalized(&self.field, coefficients))
    }

    /// For D conjugate pairs, at most D(D-1)/2 slopes can identify two
    /// distinct pairs. One further trial suffices for a square-free input.
    pub(super) fn separating_trials(
        &self,
        limits: FactorizationLimits,
    ) -> Result<usize, ExtensionError> {
        let degree = self
            .degree()
            .filter(|&degree| degree > 0)
            .ok_or(ExtensionError::InvalidMinimalPolynomial)?;
        let dimension = degree
            .checked_mul(self.field.degree())
            .ok_or(ExtensionError::ResourceLimit)?;
        if dimension > limits.max_degree || u32::try_from(dimension).is_err() {
            return Err(ExtensionError::ResourceLimit);
        }
        let pairs = (dimension as u64) * (dimension as u64 - 1) / 2;
        usize::try_from(pairs + 1).map_err(|_| ExtensionError::ResourceLimit)
    }

    fn factor_square_free(self, limits: FactorizationLimits) -> Result<Vec<Self>, ExtensionError> {
        let polynomial = self;
        let degree = polynomial
            .degree()
            .expect("nonconstant square-free component");
        if degree == 1 {
            return Ok(vec![polynomial]);
        }
        let field = polynomial.field();
        let alpha = field.generator();
        for s in 0..polynomial.separating_trials(limits)? {
            symrs_core::check_cancelled()?;
            let shift = alpha.mul(&field.from_rational(BigRational::from_integer(s.into())))?;
            let shifted = polynomial.shift(&shift.neg())?;
            let norm = shifted.norm()?;
            if !is_square_free(&norm) {
                continue;
            }
            let rational_factors = factor_rational(&norm, limits)?;
            if matches!(rational_factors.as_slice(), [(_, 1)]) {
                return Ok(vec![polynomial]);
            }
            let recover = |(h, _): &(crate::univariate::UniPolynomial, u32)| {
                let gcd = shifted.gcd(&ExtPoly::embed(field, h))?;
                if gcd.is_one() {
                    return Err(ExtensionError::CertificationFailed);
                }
                gcd.shift(&shift)
            };
            // Indexed collection preserves the rational factorizer's order.
            return if rational_factors.len() >= 4 && norm.degree() >= Some(16) {
                let active = symrs_core::ActiveCancellation::snapshot();
                rational_factors
                    .par_iter()
                    .map(|factor| active.enter(|| recover(factor)))
                    .collect()
            } else {
                rational_factors.iter().map(recover).collect()
            };
        }
        Err(ExtensionError::CertificationFailed)
    }
}

/// The leading coefficient times distinct monic irreducible factors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtFactorization {
    unit: AlgExtElem,
    factors: Vec<(ExtPoly, u32)>,
}

impl ExtFactorization {
    pub fn unit(&self) -> &AlgExtElem {
        &self.unit
    }

    /// Monic irreducible factors and positive multiplicities in deterministic order.
    pub fn factors(&self) -> &[(ExtPoly, u32)] {
        &self.factors
    }

    /// Multiplies the factors and unit in the exact coefficient field.
    pub fn reconstruct(&self) -> Result<ExtPoly, ExtensionError> {
        self.factors
            .iter()
            .try_fold(ExtPoly::constant(self.unit.clone()), |product, (f, e)| {
                product.mul(&f.pow(*e)?)
            })
    }
}

/// Trager factorization over a certified simple number field.
/// A nonzero result is returned only after exact reconstruction.
pub fn factor_over_extension(input: &ExtPoly) -> Result<ExtFactorization, ExtensionError> {
    factor_over_extension_with_limits(input, FactorizationLimits::unbounded())
}

/// Bounds input size and each rational norm factorization independently.
pub fn factor_over_extension_with_limits(
    input: &ExtPoly,
    limits: FactorizationLimits,
) -> Result<ExtFactorization, ExtensionError> {
    symrs_core::check_cancelled()?;
    if input.degree() > Some(limits.max_degree)
        || input.coefficient_bits() > limits.max_coefficient_bits
    {
        return Err(ExtensionError::ResourceLimit);
    }
    let unit = input
        .leading_coefficient()
        .ok_or(ExtensionError::ZeroPolynomial)?
        .clone();
    let mut factors = Vec::new();
    for (component, multiplicity) in input.square_free()? {
        factors.extend(
            component
                .factor_square_free(limits)?
                .into_iter()
                .map(|factor| (factor, multiplicity)),
        );
    }
    let result = ExtFactorization { unit, factors };
    if result.reconstruct()? != *input {
        return Err(ExtensionError::CertificationFailed);
    }
    Ok(result)
}
