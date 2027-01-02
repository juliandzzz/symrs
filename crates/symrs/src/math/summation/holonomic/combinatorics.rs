//! Symbolic specifications and ordinary or exponential generating series.

pub use asymptotics::{CoefficientAsymptotic, rational_asymptotic, square_root_asymptotic};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::math::real_algebraic::RealAlgebraicError;
use crate::{Expr, Symbol};

use super::support::{HolonomicError, HolonomicLimits, integer};
use symrs_algebra::linear::{CanonicalField, CanonicalRing};
use symrs_algebra::series::{SeriesError, TruncatedPowerSeries};

/// A combinatorial specification. References bind to the outer recursive class.
#[derive(Clone, Debug)]
pub enum Class {
    Neutral,
    Atom,
    Union(Box<Self>, Box<Self>),
    Product(Box<Self>, Box<Self>),
    Sequence(Box<Self>),
    Set(Box<Self>),
    Cycle(Box<Self>),
    RecursiveClass { empty_count: usize, rule: Box<Self> },
    Reference,
}

/// Ordinary or exponential interpretation of a specification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeneratingKind {
    Ordinary,
    Exponential,
}

/// Exact symbolic generating function or an implicit equation `lhs = rhs`.
#[derive(Clone, Debug)]
pub struct GeneratingEquation {
    lhs: Option<Expr>,
    rhs: Expr,
}

impl GeneratingEquation {
    /// The bound symbol if the equation is recursive.
    pub fn lhs(&self) -> Option<&Expr> {
        self.lhs.as_ref()
    }

    pub fn rhs(&self) -> &Expr {
        &self.rhs
    }
}

/// Unsupported or ill-founded generating specifications and singularities.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CombinatoricsError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("set and cycle require the labelled exponential interpretation")]
    RequiresLabels,
    #[error("sequence, set, or cycle construction requires a class with no empty structure")]
    NonzeroEmptyClass,
    #[error("recursive reference is unbound or recursion is nested")]
    InvalidReference,
    #[error("recursive equation is not contractive at its specified constant term")]
    NonProductiveRecursion,
    #[error("class exceeds the recursion depth budget")]
    SpecificationLimit,
    #[error("no unique positive dominant singularity could be certified")]
    UncertifiedDominance,
    #[error("the function is not regular at the origin")]
    NonRegularOrigin,
    #[error("a nondegenerate square-root branch at the dominant singularity is required")]
    InvalidSquareRoot,
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Holonomic(#[from] HolonomicError),
}

impl From<SeriesError<std::convert::Infallible>> for CombinatoricsError {
    fn from(error: SeriesError<std::convert::Infallible>) -> Self {
        match error {
            SeriesError::Cancelled(reason) => Self::Cancelled(reason),
            other => Self::Holonomic(other.into()),
        }
    }
}

impl Class {
    /// Derives the symbolic OGF or EGF expression, with an explicit recursive binder.
    pub fn equation(
        &self,
        variable: &Symbol,
        kind: GeneratingKind,
        limits: HolonomicLimits,
    ) -> Result<GeneratingEquation, CombinatoricsError> {
        let compiled = CompiledClass::new(self, kind, limits)?;
        let x = Expr::symbol(variable.name());
        let lhs = compiled
            .constant
            .map(|_| Expr::symbol(if variable.name() == "Y" { "Y_0" } else { "Y" }));
        let rhs = expression(compiled.rule, &x, lhs.as_ref());
        Ok(GeneratingEquation { lhs, rhs })
    }

    /// Extracts ordinary Taylor coefficients, i.e. `a_n / n!` for an EGF.
    pub fn coefficients(
        &self,
        kind: GeneratingKind,
        count: usize,
        limits: HolonomicLimits,
    ) -> Result<Vec<BigRational>, CombinatoricsError> {
        let compiled = CompiledClass::new(self, kind, limits)?;
        limits.check_terms(count)?;
        limits.check_matrix(count, count)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        match compiled.constant {
            None => Ok(evaluate(compiled.rule, &[], count, limits)?.into_coefficients()),
            Some(constant) => {
                let mut approximation = vec![integer(constant)];
                for precision in 2..=count {
                    crate::check_cancelled()?;
                    approximation = evaluate(compiled.rule, &approximation, precision, limits)?
                        .into_coefficients();
                }
                Ok(approximation)
            }
        }
    }

    /// Extracts actual structure counts, restoring the factorial for labelled classes.
    pub fn counts(
        &self,
        kind: GeneratingKind,
        count: usize,
        limits: HolonomicLimits,
    ) -> Result<Vec<BigInt>, CombinatoricsError> {
        let mut factorial = BigInt::one();
        self.coefficients(kind, count, limits)?
            .into_iter()
            .enumerate()
            .map(|(i, a)| {
                if kind == GeneratingKind::Exponential && i != 0 {
                    factorial *= i;
                }
                let a = a * &factorial;
                limits.check_rational(&a)?;
                assert!(
                    a.is_integer() && !a.is_negative(),
                    "class constructions preserve nonnegative integer counts"
                );
                Ok(a.to_integer())
            })
            .collect()
    }
}

struct CompiledClass<'a> {
    rule: &'a Class,
    constant: Option<usize>,
}

impl<'a> CompiledClass<'a> {
    fn new(
        class: &'a Class,
        kind: GeneratingKind,
        limits: HolonomicLimits,
    ) -> Result<Self, CombinatoricsError> {
        let (rule, constant) = match class {
            Class::RecursiveClass { empty_count, rule } => (&**rule, Some(*empty_count)),
            _ => (class, None),
        };
        let jet = constant.map(|a| (integer(a), BigRational::one()));
        let (c, derivative) = constant_jet(rule, kind, jet.as_ref(), limits, 0)?;
        if constant.is_some_and(|a| c != integer(a) || !derivative.is_zero()) {
            return Err(CombinatoricsError::NonProductiveRecursion);
        }
        Ok(Self { rule, constant })
    }
}

fn constant_jet(
    class: &Class,
    kind: GeneratingKind,
    reference: Option<&(BigRational, BigRational)>,
    limits: HolonomicLimits,
    depth: usize,
) -> Result<(BigRational, BigRational), CombinatoricsError> {
    crate::check_cancelled()?;
    if depth > 128 {
        return Err(CombinatoricsError::SpecificationLimit);
    }
    let zero = BigRational::zero;
    let one = BigRational::one;
    let visit = |child| constant_jet(child, kind, reference, limits, depth + 1);
    let result = match class {
        Class::Neutral => (one(), zero()),
        Class::Atom => (zero(), zero()),
        Class::Reference => reference
            .cloned()
            .ok_or(CombinatoricsError::InvalidReference)?,
        Class::RecursiveClass { .. } => return Err(CombinatoricsError::InvalidReference),
        Class::Union(a, b) => {
            let (a, da) = visit(a)?;
            let (b, db) = visit(b)?;
            (a + b, da + db)
        }
        Class::Product(a, b) => {
            let (a, da) = visit(a)?;
            let (b, db) = visit(b)?;
            (&a * &b, da * b + a * db)
        }
        Class::Sequence(a) | Class::Set(a) | Class::Cycle(a) => {
            if !matches!(class, Class::Sequence(_)) && kind != GeneratingKind::Exponential {
                return Err(CombinatoricsError::RequiresLabels);
            }
            let (a, da) = visit(a)?;
            if !a.is_zero() {
                return Err(CombinatoricsError::NonzeroEmptyClass);
            }
            (
                if matches!(class, Class::Cycle(_)) {
                    zero()
                } else {
                    one()
                },
                da,
            )
        }
    };
    limits.check_rational(&result.0)?;
    limits.check_rational(&result.1)?;
    Ok(result)
}

fn expression(class: &Class, x: &Expr, reference: Option<&Expr>) -> Expr {
    let visit = |child| expression(child, x, reference);
    let one_minus = |child| {
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), visit(child)]),
        ])
    };
    match class {
        Class::Neutral => Expr::integer(1),
        Class::Atom => x.clone(),
        Class::Union(a, b) => Expr::add([visit(a), visit(b)]),
        Class::Product(a, b) => Expr::mul([visit(a), visit(b)]),
        Class::Sequence(a) => Expr::pow(one_minus(a), -1).expect("symbolic nonzero denominator"),
        Class::Set(a) => Expr::apply("Exp", [visit(a)]),
        Class::Cycle(a) => Expr::mul([Expr::integer(-1), Expr::apply("Log", [one_minus(a)])]),
        Class::Reference => reference.expect("validated reference").clone(),
        Class::RecursiveClass { .. } => unreachable!("binder removed by validation"),
    }
}

fn evaluate(
    class: &Class,
    reference: &[BigRational],
    count: usize,
    limits: HolonomicLimits,
) -> Result<TruncatedPowerSeries<BigRational>, CombinatoricsError> {
    let visit = |child| evaluate(child, reference, count, limits);
    let one_minus = |child| -> Result<_, CombinatoricsError> {
        let mut unit = vec![BigRational::zero(); count];
        unit[0] = BigRational::one();
        Ok(TruncatedPowerSeries::new(unit).sub(&visit(child)?, &CanonicalRing)?)
    };
    let result = match class {
        Class::Neutral | Class::Atom => {
            let mut out = vec![BigRational::zero(); count];
            let i = usize::from(matches!(class, Class::Atom));
            if i < count {
                out[i] = BigRational::one();
            }
            TruncatedPowerSeries::new(out)
        }
        Class::Reference => {
            let mut out = reference.to_vec();
            out.resize(count, BigRational::zero());
            TruncatedPowerSeries::new(out)
        }
        Class::Union(a, b) => visit(a)?.add(&visit(b)?, &CanonicalRing)?,
        Class::Product(a, b) => visit(a)?.mul(&visit(b)?, &CanonicalRing)?,
        Class::Sequence(a) => one_minus(a)?.inv(&CanonicalField::new())?,
        Class::Set(a) => visit(a)?.exp(&CanonicalField::new())?,
        Class::Cycle(a) => one_minus(a)?
            .log(&CanonicalField::new())?
            .scale(&-BigRational::one(), &CanonicalRing)?,
        Class::RecursiveClass { .. } => unreachable!("binder removed by validation"),
    };
    for term in result.coefficients() {
        limits.check_rational(term)?;
    }
    Ok(result)
}

/// Certified positive dominant singularities and coefficient transfer.
mod asymptotics {
    use std::cmp::Ordering;

    use num_rational::BigRational;
    use num_traits::{One, Signed, Zero};
    use symrs_algebra::linear::CanonicalRing;
    use symrs_algebra::series::product_coefficient;
    use symrs_algebra::{FactorizationOutcome, UniPolynomial, factor_univariate_polynomial};

    use crate::Symbol;
    use crate::math::rational_function::RationalFunction;
    use crate::math::real_algebraic::{RealAlgebraic, real_roots};

    use super::super::support::{HolonomicError, HolonomicLimits, integer};
    use super::CombinatoricsError;

    /// `a_n = c rho^(-n) n^beta (1+O(1/n))` with a certified dominant singularity.
    #[derive(Clone, Debug)]
    pub struct CoefficientAsymptotic {
        singularity: RealAlgebraic,
        exponent: BigRational,
        amplitude: RealAlgebraic,
        inverse_sqrt_pi: bool,
    }

    impl CoefficientAsymptotic {
        pub fn singularity(&self) -> &RealAlgebraic {
            &self.singularity
        }
        pub fn exponent(&self) -> &BigRational {
            &self.exponent
        }

        /// The algebraic factor of `c`, before any inverse square root of pi.
        pub fn algebraic_factor(&self) -> &RealAlgebraic {
            &self.amplitude
        }

        /// Whether `c` includes the universal factor `1/sqrt(pi)`.
        pub fn has_inverse_sqrt_pi(&self) -> bool {
            self.inverse_sqrt_pi
        }
    }

    /// Transfers a uniquely dominant positive pole of a rational generating function.
    /// Dominance is checked by real-root isolation or the aperiodic triangle criterion.
    pub fn rational_asymptotic(
        value: &RationalFunction,
        variable: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<CoefficientAsymptotic, CombinatoricsError> {
        let (numerator, denominator) = limits.univariate(value, variable)?;
        if denominator.coefficient(0).is_zero() {
            return Err(CombinatoricsError::NonRegularOrigin);
        }
        let rho = dominant_root(&denominator, variable)?;
        let mut derivative = denominator;
        let mut pole = 0;
        let leading = loop {
            crate::check_cancelled()?;
            let value = evaluate(&derivative, &rho)?;
            if !value.is_zero() {
                break value;
            }
            derivative = derivative.derivative();
            pole += 1;
        };
        let mut scaling = evaluate(&numerator, &rho)?.scale_rational(&integer(pole))?;
        let negative_rho = rho.negate()?;
        for _ in 0..pole {
            crate::check_cancelled()?;
            scaling = scaling.divide(&negative_rho)?;
        }
        let amplitude = scaling.divide(&leading)?;
        Ok(CoefficientAsymptotic {
            singularity: rho,
            exponent: integer(pole - 1),
            amplitude,
            inverse_sqrt_pi: false,
        })
    }

    /// Transfers the positive branch of `(A + B sqrt(C)) / D`, where `C(0)=1`.
    /// The origin may be removable; the dominant zero of `C` must be simple.
    pub fn square_root_asymptotic(
        a: &UniPolynomial,
        b: &UniPolynomial,
        c: &UniPolynomial,
        d: &UniPolynomial,
        variable: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<CoefficientAsymptotic, CombinatoricsError> {
        for p in [a, b, c, d] {
            limits.check_polynomial(p)?;
        }
        if c.coefficient(0) != BigRational::one() {
            return Err(CombinatoricsError::InvalidSquareRoot);
        }
        let valuation = (0..=d.degree().ok_or(CombinatoricsError::NonRegularOrigin)?)
            .find(|&i| !d.coefficient(i).is_zero())
            .expect("nonzero denominator");
        validate_origin(a, b, c, valuation, limits)?;
        let d_without_origin = UniPolynomial::from_coefficients(
            (valuation..=d.degree().expect("nonzero denominator")).map(|i| d.coefficient(i)),
        );
        let rho = dominant_root(c, variable)?;
        certify_zero_free(&d_without_origin, variable, &rho)?;
        let factor = evaluate(&b.neg(), &rho)?.divide(&evaluate(d, &rho)?)?;
        let radicand = evaluate(&c.derivative(), &rho)?.multiply(&rho)?.negate()?;
        if factor.is_zero()
            || radicand.compare(&RealAlgebraic::from_rational(BigRational::zero())?)?
                != Ordering::Greater
        {
            return Err(CombinatoricsError::InvalidSquareRoot);
        }
        let amplitude = factor
            .multiply(&positive_sqrt(&radicand, variable, limits)?)?
            .scale_rational(&BigRational::new(1.into(), 2.into()))?;
        Ok(CoefficientAsymptotic {
            singularity: rho,
            exponent: BigRational::new((-3).into(), 2.into()),
            amplitude,
            inverse_sqrt_pi: true,
        })
    }

    fn dominant_root(
        polynomial: &UniPolynomial,
        variable: &Symbol,
    ) -> Result<RealAlgebraic, CombinatoricsError> {
        let roots = real_roots(&polynomial.to_polynomial(variable))?;
        let zero = RealAlgebraic::from_rational(BigRational::zero())?;
        let mut least = None::<RealAlgebraic>;
        for root in &roots {
            crate::check_cancelled()?;
            if root.compare(&zero)? != Ordering::Greater {
                continue;
            }
            if least
                .as_ref()
                .map(|old| root.compare(old))
                .transpose()?
                .is_none_or(|c| c == Ordering::Less)
            {
                least = Some(root.clone());
            }
        }
        let root = least.ok_or(CombinatoricsError::UncertifiedDominance)?;
        let root = rationalize_quadratic(root, polynomial)?;
        if aperiodic_triangle(polynomial) {
            return Ok(root);
        }
        if let Some(rational_root) = positive_rational_root(polynomial, &root, variable)
            && certify_rational_dominance(polynomial, &rational_root)?
        {
            return Ok(RealAlgebraic::from_rational(rational_root)?);
        }
        if roots.len() != square_free_degree(polynomial) {
            return Err(CombinatoricsError::UncertifiedDominance);
        }
        let negative = root.negate()?;
        for other in roots {
            if other.compare(&zero)? == Ordering::Less
                && other.compare(&negative)? != Ordering::Less
            {
                return Err(CombinatoricsError::UncertifiedDominance);
            }
        }
        Ok(root)
    }

    /// Extracts the positive rational root represented by a linear factor.
    fn positive_rational_root(
        polynomial: &UniPolynomial,
        root: &RealAlgebraic,
        variable: &Symbol,
    ) -> Option<BigRational> {
        let outcome = factor_univariate_polynomial(&polynomial.to_polynomial(variable)).ok()?;
        let FactorizationOutcome::Complete(factorization) = outcome else {
            return None;
        };
        for factor in factorization.factors() {
            let dense =
                UniPolynomial::from_polynomial(factor.polynomial(), variable, polynomial.degree()?)
                    .ok()?;
            if dense.degree() != Some(1) {
                continue;
            }
            let candidate = -dense.coefficient(0) / dense.coefficient(1);
            if !candidate.is_positive() {
                continue;
            }
            let value = RealAlgebraic::from_rational(candidate.clone()).ok()?;
            if value.equals(root).ok()? {
                return Some(candidate);
            }
        }
        None
    }

    /// Certifies that a positive rational singularity is the unique root in its disk.
    fn certify_rational_dominance(
        polynomial: &UniPolynomial,
        rho: &BigRational,
    ) -> Result<bool, CombinatoricsError> {
        let degree = polynomial
            .degree()
            .ok_or(CombinatoricsError::UncertifiedDominance)?;
        let rho_value = RealAlgebraic::from_rational(rho.clone())?;
        let mut derivative = polynomial.clone();
        let mut multiplicity = 0usize;
        loop {
            crate::check_cancelled()?;
            if !evaluate(&derivative, &rho_value)?.is_zero() {
                break;
            }
            multiplicity += 1;
            let Some(derivative_degree) = derivative.degree() else {
                return Ok(false);
            };
            if derivative_degree == 0 {
                return Ok(false);
            }
            derivative = derivative.derivative();
        }
        let mut coefficients = (0..=degree)
            .map(|index| polynomial.coefficient(index).clone())
            .collect::<Vec<_>>();
        let mut power = BigRational::one();
        for coefficient in &mut coefficients {
            crate::check_cancelled()?;
            *coefficient *= &power;
            power *= rho;
        }
        for _ in 0..multiplicity {
            crate::check_cancelled()?;
            if !divide_by_unit_root(&mut coefficients) {
                return Ok(false);
            }
        }
        coefficients.reverse();
        all_roots_strictly_inside(&coefficients)
    }

    fn divide_by_unit_root(coefficients: &mut Vec<BigRational>) -> bool {
        let Some(degree) = coefficients.len().checked_sub(1) else {
            return false;
        };
        if degree == 0 {
            return false;
        }
        let mut quotient = vec![BigRational::zero(); degree];
        quotient[degree - 1] = coefficients[degree].clone();
        for index in (1..degree).rev() {
            quotient[index - 1] = &coefficients[index] + &quotient[index];
        }
        if !(&coefficients[0] + &quotient[0]).is_zero() {
            return false;
        }
        *coefficients = quotient;
        true
    }

    /// Schur-Cohn test for all roots strictly inside the closed unit disk.
    fn all_roots_strictly_inside(coefficients: &[BigRational]) -> Result<bool, CombinatoricsError> {
        let mut value = coefficients.to_vec();
        while value.len() > 1 && value.last().is_some_and(Zero::is_zero) {
            value.pop();
        }
        loop {
            crate::check_cancelled()?;
            let Some(degree) = value.len().checked_sub(1) else {
                return Ok(false);
            };
            if degree == 0 {
                return Ok(!value[0].is_zero());
            }
            if value[0].is_zero() {
                value.remove(0);
                continue;
            }
            if value[0].abs() >= value[degree].abs() {
                return Ok(false);
            }
            let (constant, leading) = (value[0].clone(), value[degree].clone());
            let mut next = Vec::with_capacity(degree);
            for index in 1..=degree {
                next.push(&leading * &value[index] - &constant * &value[degree - index]);
            }
            value = next;
        }
    }

    fn aperiodic_triangle(p: &UniPolynomial) -> bool {
        let mut divisor = 0;
        let constant = p.coefficient(0);
        for i in 1..=p.degree().unwrap_or(0) {
            let c = p.coefficient(i);
            if c.is_zero() {
                continue;
            }
            if c.is_positive() == constant.is_positive() {
                return false;
            }
            divisor = gcd(divisor, i);
        }
        divisor == 1
    }

    fn certify_zero_free(
        p: &UniPolynomial,
        variable: &Symbol,
        rho: &RealAlgebraic,
    ) -> Result<(), CombinatoricsError> {
        let degree = p.degree().expect("nonzero denominator");
        if degree == 0 {
            return Ok(());
        }
        let majorant = UniPolynomial::from_coefficients((0..=degree).map(|i| {
            let c = p.coefficient(i).abs();
            if i == 0 { c } else { -c }
        }));
        if evaluate(&majorant, rho)?.compare(&RealAlgebraic::from_rational(BigRational::zero())?)?
            == Ordering::Greater
        {
            return Ok(());
        }
        let roots = real_roots(&p.to_polynomial(variable))?;
        if roots.len() != square_free_degree(p) {
            return Err(CombinatoricsError::UncertifiedDominance);
        }
        let negative = rho.negate()?;
        for root in roots {
            if root.compare(&negative)? != Ordering::Less && root.compare(rho)? != Ordering::Greater
            {
                return Err(CombinatoricsError::UncertifiedDominance);
            }
        }
        Ok(())
    }

    fn square_free_degree(p: &UniPolynomial) -> usize {
        p.degree().expect("nonzero polynomial")
            - p.gcd(&p.derivative()).degree().expect("nonzero gcd")
    }

    fn validate_origin(
        a: &UniPolynomial,
        b: &UniPolynomial,
        c: &UniPolynomial,
        count: usize,
        limits: HolonomicLimits,
    ) -> Result<(), CombinatoricsError> {
        limits.check_terms(count)?;
        let mut radical = vec![BigRational::one()];
        for i in 0..count {
            crate::check_cancelled()?;
            if i > 0 {
                let middle = product_coefficient(&radical, &radical, i, &CanonicalRing)?;
                radical.push((c.coefficient(i) - middle) / integer(2));
                limits.check_rational(&radical[i])?;
            }
            let numerator = a.coefficient(i)
                + product_coefficient(b.coefficients(), &radical, i, &CanonicalRing)?;
            if !numerator.is_zero() {
                return Err(CombinatoricsError::NonRegularOrigin);
            }
        }
        Ok(())
    }

    fn evaluate(
        p: &UniPolynomial,
        point: &RealAlgebraic,
    ) -> Result<RealAlgebraic, CombinatoricsError> {
        let defining = point.defining_polynomial();
        let variable = defining
            .variables()
            .first()
            .expect("algebraic defining polynomial has positive degree");
        let defining = UniPolynomial::from_polynomial(defining, variable, usize::MAX)
            .map_err(HolonomicError::from)?;
        let (_, remainder) = p.div_rem(&defining).expect("nonzero defining polynomial");
        let constant = RealAlgebraic::from_rational(remainder.coefficient(0))?;
        match remainder.degree() {
            None | Some(0) => Ok(constant),
            Some(1) => Ok(point
                .scale_rational(&remainder.coefficient(1))?
                .add(&constant)?),
            Some(degree) => {
                let mut result = RealAlgebraic::from_rational(remainder.coefficient(degree))?;
                for i in (0..degree).rev() {
                    crate::check_cancelled()?;
                    result = result
                        .multiply(point)?
                        .add(&RealAlgebraic::from_rational(remainder.coefficient(i))?)?;
                }
                Ok(result)
            }
        }
    }

    fn rationalize_quadratic(
        root: RealAlgebraic,
        polynomial: &UniPolynomial,
    ) -> Result<RealAlgebraic, CombinatoricsError> {
        if polynomial.degree() != Some(2) {
            return Ok(root);
        }
        let a = polynomial.coefficient(2);
        let b = polynomial.coefficient(1);
        let c = polynomial.coefficient(0);
        let discriminant = &b * &b - integer(4) * &a * c;
        if discriminant.is_negative() {
            return Ok(root);
        }
        let n = discriminant.numer().sqrt();
        let d = discriminant.denom().sqrt();
        if &n * &n != *discriminant.numer() || &d * &d != *discriminant.denom() {
            return Ok(root);
        }
        let square_root = BigRational::new(n, d);
        let denominator = integer(2) * a;
        for sign in [square_root.clone(), -square_root] {
            let candidate = RealAlgebraic::from_rational((sign - &b) / &denominator)?;
            if candidate.equals(&root)? {
                return Ok(candidate);
            }
        }
        unreachable!("isolated root of a split quadratic equals one of its exact roots")
    }

    fn positive_sqrt(
        value: &RealAlgebraic,
        variable: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<RealAlgebraic, CombinatoricsError> {
        let polynomial = value.defining_polynomial();
        let original = polynomial
            .variables()
            .first()
            .ok_or(CombinatoricsError::InvalidSquareRoot)?;
        let p = UniPolynomial::from_polynomial(polynomial, original, limits.degree())
            .map_err(HolonomicError::from)?;
        let degree = 2 * p.degree().expect("nonconstant defining polynomial");
        limits.check_degree(degree)?;
        let squared = UniPolynomial::from_coefficients((0..=degree).map(|i| {
            if i % 2 == 0 {
                p.coefficient(i / 2)
            } else {
                BigRational::zero()
            }
        }));
        let zero = RealAlgebraic::from_rational(BigRational::zero())?;
        for root in real_roots(&squared.to_polynomial(variable))? {
            crate::check_cancelled()?;
            if root.compare(&zero)? == Ordering::Greater && root.multiply(&root)?.equals(value)? {
                return Ok(root);
            }
        }
        Err(CombinatoricsError::InvalidSquareRoot)
    }

    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::One;

    use crate::Polynomial;
    use crate::Symbol;
    use crate::math::rational_function::RationalFunction;
    use crate::math::real_algebraic::RealAlgebraic;
    use crate::math::univariate::UniPolynomial;

    use super::super::support::HolonomicLimits;
    use super::asymptotics::rational_asymptotic;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    #[test]
    fn rational_asymptotic_certifies_a_real_pole_with_farther_complex_poles() {
        let x = Symbol::new("x");
        let denominator = UniPolynomial::from_coefficients([
            BigRational::one(),
            -BigRational::one(),
            rational(1, 4),
            rational(-1, 4),
        ])
        .to_polynomial(&x);
        let value = RationalFunction::new(Polynomial::one(), denominator).unwrap();
        let asymptotic = rational_asymptotic(&value, &x, HolonomicLimits::default()).unwrap();
        assert_eq!(asymptotic.exponent(), &BigRational::from_integer(0.into()));
        assert!(
            asymptotic
                .algebraic_factor()
                .equals(&RealAlgebraic::from_rational(rational(4, 5)).unwrap())
                .unwrap()
        );
    }
}
