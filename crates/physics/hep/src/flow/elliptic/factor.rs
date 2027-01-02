//! First-order factors over Q(s) and projective recognition of elliptic periods.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::diffeq::{KovacicCase, KovacicOutcome, solve_kovacic};
use symrs::math::multivariate_ore::{LeftDivision, OreLimits, OrePolynomial};
use symrs_algebra::linear::exact_field::CanonicalField;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::{
    FactorizationOutcome, RationalFunction, RationalFunctionError, UniPolynomial,
    factor_univariate_polynomial,
};
use symrs_core::{Symbol, check_cancelled};

use super::{
    EllipticError, FrobeniusCenter, FrobeniusLimits, PicardFuchsOperator, Result, integer, scalar,
};
use crate::flow::de_system::derivative_rational;

/// Each piece retains its left scalar, including that of the original operator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PicardFuchsFactor {
    /// Order one with rational logarithmic derivative, not necessarily rational solution.
    Rational(PicardFuchsOperator),
    /// Projectively equivalent to a Legendre or equal-mass sunrise period equation.
    Elliptic(PicardFuchsOperator),
    /// No splitting or period witness was found. This is not an irreducibility claim.
    Unresolved(PicardFuchsOperator),
}

impl PicardFuchsFactor {
    pub fn operator(&self) -> &PicardFuchsOperator {
        match self {
            Self::Rational(op) | Self::Elliptic(op) | Self::Unresolved(op) => op,
        }
    }

    /// Split over Q(s) in multiplication order (the rightmost factor acts first).
    /// Searches rational Riccati solutions at split regular singularities, then the
    /// formal adjoint for left factors. Order two also admits Kovacic witnesses at
    /// irregular or nonsplit singularities. Specialize other variables first.
    pub fn decompose(operator: &PicardFuchsOperator) -> Result<Vec<PicardFuchsFactor>> {
        check_cancelled()?;
        let mut current = operator.clone();
        let mut left = Vec::new();
        let mut right = Vec::new();
        loop {
            check_cancelled()?;
            let zeros = current
                .coefficients()
                .iter()
                .take_while(|a| a.is_zero())
                .count()
                .min(current.order() - 1);
            if zeros > 0 {
                let d =
                    PicardFuchsOperator::new(operator.variable().clone(), [scalar(0), scalar(1)])?;
                for _ in 0..zeros {
                    check_cancelled()?;
                    right.push(PicardFuchsFactor::Rational(d.clone()));
                }
                current = PicardFuchsOperator::new(
                    operator.variable().clone(),
                    current.coefficients()[zeros..].to_vec(),
                )?;
            }
            if current.order() == 1 {
                left.push(PicardFuchsFactor::Rational(current));
                break;
            }
            let coefficients = current.primitive_coefficients()?;
            let sites = current.singularities(&coefficients)?;
            if current.order() == 2
                && let Some(sites) = &sites
                && current.elliptic_period(sites)?
            {
                left.push(PicardFuchsFactor::Elliptic(current));
                break;
            }
            if let Some((quotient, factor)) =
                current.split_right(&coefficients, sites.as_deref())?
            {
                right.push(PicardFuchsFactor::Rational(factor));
                current = quotient;
                continue;
            }
            if current.order() > 2 {
                let adjoint = current.adjoint()?;
                let adj_coefficients = adjoint.primitive_coefficients()?;
                let adj_sites = adjoint.singularities(&adj_coefficients)?;
                if let Some((quotient, factor)) =
                    adjoint.split_right(&adj_coefficients, adj_sites.as_deref())?
                {
                    left.push(PicardFuchsFactor::Rational(factor.adjoint()?));
                    current = quotient.adjoint()?;
                    continue;
                }
            }
            left.push(PicardFuchsFactor::Unresolved(current));
            break;
        }
        left.extend(right.into_iter().rev());
        Ok(left)
    }
}

impl PicardFuchsOperator {
    fn singularities(&self, coefficients: &[UniPolynomial]) -> Result<Option<Vec<BigRational>>> {
        match linear_roots(&coefficients[self.order()], self.variable(), true) {
            Ok(sites) => Ok(Some(sites)),
            Err(EllipticError::UnresolvedSingularPoints) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn split_right(
        &self,
        coefficients: &[UniPolynomial],
        sites: Option<&[BigRational]>,
    ) -> Result<Option<(Self, Self)>> {
        let log_derivative = if self.coefficients()[0].is_zero() {
            Some(scalar(0))
        } else if let Some(root) = constant_exponential(coefficients, self.variable())? {
            Some(RationalFunction::from_rational(root))
        } else {
            match sites.map(|s| self.fuchsian_solution(s)).transpose() {
                Ok(None) | Err(EllipticError::IrregularPoint) if self.order() == 2 => {
                    self.kovacic_solution()?
                }
                Ok(None) | Err(EllipticError::IrregularPoint) => None,
                Ok(Some(value)) => value,
                Err(error) => return Err(error),
            }
        };
        let Some(log_derivative) = log_derivative else {
            return Ok(None);
        };
        let factor = Self::new(self.variable().clone(), [log_derivative.neg(), scalar(1)])?;
        let (ring, dividend) = self.to_ore()?;
        let (_, divisor) = factor.to_ore()?;
        let division = LeftDivision::compute(&ring, &dividend, &[divisor], OreLimits::unbounded())?;
        if !division.remainder().is_zero() {
            return Err(symrs::math::multivariate_ore::Error::VerificationFailed.into());
        }
        Ok(Some((
            self.decode(&division.quotients()[0], self.order() - 1)?,
            factor,
        )))
    }

    // The sign (-1)^order makes monic operators stay monic under reversal.
    fn adjoint(&self) -> Result<Self> {
        let (ring, _) = self.to_ore()?;
        let derivative = ring.generator(0)?.scale(scalar(-1))?;
        let mut op = OrePolynomial::default();
        for coefficient in self.coefficients().iter().rev() {
            check_cancelled()?;
            op = ring
                .multiply(&derivative, &op, OreLimits::unbounded())?
                .add(&ring.scalar(coefficient)?)?;
        }
        if self.order() % 2 == 1 {
            op = op.scale(scalar(-1))?;
        }
        self.decode(&op, self.order())
    }

    fn gauge(&self, h: &RationalFunction) -> Result<Self> {
        if h.is_zero() {
            return Ok(self.clone());
        }
        let (ring, _) = self.to_ore()?;
        let shifted = ring.generator(0)?.add(&ring.scalar(h)?)?;
        let mut op = OrePolynomial::default();
        for coefficient in self.coefficients().iter().rev() {
            check_cancelled()?;
            op = ring
                .multiply(&op, &shifted, OreLimits::unbounded())?
                .add(&ring.scalar(coefficient)?)?;
        }
        self.decode(&op, self.order())
    }

    fn decode(&self, op: &OrePolynomial, order: usize) -> Result<Self> {
        let mut coefficients = vec![scalar(0); order + 1];
        for (powers, value) in op.terms() {
            let index = usize::try_from(powers[0])
                .map_err(|_| EllipticError::LimitExceeded("Ore order"))?;
            coefficients[index] = value
                .as_rational_function()
                .ok_or(symrs::math::multivariate_ore::Error::InvalidRing)?
                .clone();
        }
        Self::new(self.variable().clone(), coefficients)
    }

    fn kovacic_solution(&self) -> Result<Option<RationalFunction>> {
        let c = self.coefficients();
        let a = c[1].div(&c[2])?;
        let b = c[0].div(&c[2])?;
        let KovacicOutcome::Liouvillian(solution) =
            solve_kovacic(&a.to_expr()?, &b.to_expr()?, self.variable())?
        else {
            return Ok(None);
        };
        if solution.case() != KovacicCase::RationalRiccati {
            return Ok(None);
        }
        let reduced = match RationalFunction::from_expr_algebraic(&solution.riccati_polynomial()[0])
        {
            Ok(value) => value,
            Err(RationalFunctionError::UnsupportedExpression(_)) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        Ok(Some(reduced.neg().sub(&a.div(&scalar(2))?)?))
    }

    fn fuchsian_solution(&self, sites: &[BigRational]) -> Result<Option<RationalFunction>> {
        let exponents = |center| {
            linear_roots(
                &self.indicial_polynomial(center, FrobeniusLimits::unbounded())?,
                self.variable(),
                false,
            )
        };
        let infinity = exponents(FrobeniusCenter::Infinity)?;
        if infinity.is_empty() {
            return Ok(None);
        }
        let mut residues = Vec::with_capacity(sites.len());
        for site in sites {
            check_cancelled()?;
            let mut roots = exponents(FrobeniusCenter::Finite(site.clone()))?;
            if roots.is_empty() {
                return Ok(None);
            }
            // Higher representatives of the same class are zeros of P.
            roots.sort();
            let mut minimal = Vec::new();
            for root in roots {
                if !minimal
                    .iter()
                    .any(|r: &BigRational| (&root - r).is_integer())
                {
                    minimal.push(root);
                }
            }
            residues.push(minimal);
        }
        let x = RationalFunction::variable(self.variable().clone());
        let mut indices = vec![0; sites.len()];
        loop {
            check_cancelled()?;
            let selected = || residues.iter().zip(&indices).map(|(values, &i)| &values[i]);
            let sum: BigRational = selected().sum();
            let degree = infinity
                .iter()
                .map(|r| -r - &sum)
                .filter(|n| n.is_integer() && !n.is_negative())
                .max();
            if let Some(degree) = degree {
                let degree = degree
                    .to_integer()
                    .to_usize()
                    .ok_or(EllipticError::LimitExceeded("polynomial degree"))?;
                let mut h = scalar(0);
                for (site, residue) in sites.iter().zip(selected()) {
                    if residue.is_zero() {
                        continue;
                    }
                    let denominator = x.sub(&RationalFunction::from_rational(site.clone()))?;
                    h = h.add(
                        &RationalFunction::from_rational(residue.clone()).div(&denominator)?,
                    )?;
                }
                // y = P exp(∫h), so L(D+h) P = 0 and y'/y = h + P'/P.
                if let Some(poly) = self.gauge(&h)?.polynomial_solution(degree)? {
                    let ratio = poly
                        .derivative()
                        .to_rational_function(&poly, self.variable())?;
                    return Ok(Some(h.add(&ratio)?));
                }
            }
            let Some(i) = (0..indices.len()).rfind(|&i| indices[i] + 1 < residues[i].len()) else {
                return Ok(None);
            };
            indices[i] += 1;
            indices[i + 1..].fill(0);
        }
    }

    fn polynomial_solution(&self, degree: usize) -> Result<Option<UniPolynomial>> {
        if self.coefficients()[0].is_zero() {
            return Ok(Some(UniPolynomial::one()));
        }
        if degree == 0 {
            return Ok(None);
        }
        let coefficients = self.primitive_coefficients()?;
        let leading = &coefficients[self.order()];
        let mut center = 0i64;
        while leading.evaluate(&integer(center)).is_zero() {
            check_cancelled()?;
            center = center
                .checked_add(1)
                .ok_or(EllipticError::LimitExceeded("ordinary center"))?;
        }
        // A tail vanishing through n + max deg(a_i) + order forces L(P)=0:
        // every coefficient of that polynomial depends only on the tested jet.
        let extra = coefficients
            .iter()
            .filter_map(UniPolynomial::degree)
            .max()
            .unwrap_or_default();
        let end = degree
            .checked_add(extra)
            .and_then(|n| n.checked_add(self.order()))
            .ok_or(EllipticError::LimitExceeded("polynomial jet"))?;
        let basis = self.frobenius(
            FrobeniusCenter::Finite(integer(center)),
            end,
            FrobeniusLimits::unbounded(),
        )?;
        let mut span = OnlineBasis::new(
            CanonicalField::<BigRational>::new(),
            PivotDirection::Ascending,
        );
        let coefficient = |branch: usize, n: usize| {
            n.checked_sub(branch)
                .map(|j| basis.solutions()[branch].coefficients()[j].clone())
                .unwrap_or_default()
        };
        for branch in 0..self.order() {
            check_cancelled()?;
            let tail = (degree + 1..=end)
                .map(|n| (n, coefficient(branch, n)))
                .filter(|(_, c)| !c.is_zero())
                .collect();
            if let Some(weights) = span.insert_with_coordinates(tail)? {
                let mut values = Vec::with_capacity(degree + 1);
                for n in 0..=degree {
                    check_cancelled()?;
                    let mut value = coefficient(branch, n);
                    for (&j, weight) in &weights {
                        value -= weight * coefficient(j, n);
                    }
                    values.push(value);
                }
                let polynomial = UniPolynomial::from_coefficients(values);
                return Ok(Some(if center == 0 {
                    polynomial
                } else {
                    polynomial.shift(-center)
                }));
            }
        }
        Ok(None)
    }

    // The reduced potential I = q − p′/2 − p²/4 is invariant under scalar
    // gauges. For a Möbius map m its pullback is just (m′)² I(m).
    fn elliptic_period(&self, sites: &[BigRational]) -> Result<bool> {
        let x = RationalFunction::variable(self.variable().clone());
        let at = |site: &BigRational| x.sub(&RationalFunction::from_rational(site.clone()));
        let potential = |a: RationalFunction, b: RationalFunction| -> Result<_> {
            let half = a.div(&scalar(2))?;
            Ok(b.sub(&derivative_rational(&half, self.variable())?)?
                .sub(&half.pow(2)?)?)
        };
        let c = self.coefficients();
        let invariant = potential(c[1].div(&c[2])?, c[0].div(&c[2])?)?;
        let poles =
            UniPolynomial::from_polynomial(invariant.denominator(), self.variable(), usize::MAX)?;
        let sites = sites
            .iter()
            .filter(|s| poles.evaluate(s).is_zero())
            .collect::<Vec<_>>();
        let m = match sites[..] {
            [a, b] => at(a)?.div(&RationalFunction::from_rational(b - a))?,
            [a, b, c] => {
                // The equal-mass sunrise has a fourth singularity at infinity.
                let origin = if (b - a) * integer(9) == c - a {
                    Some(a)
                } else if (c - b) * integer(9) == c - a {
                    Some(c)
                } else {
                    None
                };
                if let Some(origin) = origin {
                    let leading = at(a)?.mul(&at(b)?)?.mul(&at(c)?)?;
                    let first = derivative_rational(&leading, self.variable())?;
                    let constant = at(&(origin + (b - origin) * integer(3)))?;
                    if invariant == potential(first.div(&leading)?, constant.div(&leading)?)? {
                        return Ok(true);
                    }
                }
                at(a)?
                    .mul(&RationalFunction::from_rational((b - c) / (b - a)))?
                    .div(&at(c)?)?
            }
            _ => return Ok(false),
        };
        let derivative = derivative_rational(&m, self.variable())?;
        let product = m.mul(&scalar(1).sub(&m)?)?;
        let legendre = derivative
            .pow(2)?
            .mul(&scalar(1).sub(&product)?)?
            .div(&scalar(4).mul(&product.pow(2)?)?)?;
        Ok(invariant == legendre)
    }
}

fn constant_exponential(
    coefficients: &[UniPolynomial],
    variable: &Symbol,
) -> Result<Option<BigRational>> {
    let mut gcd = UniPolynomial::zero();
    let max = coefficients
        .iter()
        .filter_map(UniPolynomial::degree)
        .max()
        .unwrap_or_default();
    for i in 0..=max {
        check_cancelled()?;
        let column =
            UniPolynomial::from_coefficients(coefficients.iter().map(|c| c.coefficient(i)));
        gcd = gcd.gcd(&column);
        if gcd.degree() == Some(0) {
            return Ok(None);
        }
    }
    Ok(linear_roots(&gcd, variable, false)?.into_iter().next())
}

fn linear_roots(
    poly: &UniPolynomial,
    variable: &Symbol,
    require_split: bool,
) -> Result<Vec<BigRational>> {
    if poly.degree() == Some(0) {
        return Ok(Vec::new());
    }
    let FactorizationOutcome::Complete(factors) =
        factor_univariate_polynomial(&poly.to_polynomial(variable))?
    else {
        return Err(EllipticError::IndicialFactorization);
    };
    let mut roots = Vec::new();
    for factor in factors.factors() {
        check_cancelled()?;
        let p = UniPolynomial::from_polynomial(factor.polynomial(), variable, usize::MAX)?;
        if p.degree() == Some(1) {
            roots.push(-p.coefficient(0));
        } else if require_split {
            return Err(EllipticError::UnresolvedSingularPoints);
        }
    }
    roots.sort();
    Ok(roots)
}
