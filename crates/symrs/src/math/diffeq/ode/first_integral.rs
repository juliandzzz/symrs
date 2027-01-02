//! Regular local first integrals of scalar first-order equations.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_core::check_cancelled;

use super::{
    FirstOrderOde, OdeError, affine_coefficients, normal, verify_first_order_ode_solution,
};
use crate::math::cert::integrate_formal;
use crate::math::diffeq::kovacic::{KovacicCase, KovacicOutcome, solve_kovacic};
use crate::math::simplify::{BridgeOptions, together_expr};
use crate::{DomainCondition, Expr, ExprView, Symbol, differentiate, exp, substitute};

/// Reduction that produced a verified local first integral.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FirstIntegralMethod {
    Exact,
    IntegratingFactor,
    Separable,
    Linear,
    Bernoulli,
    Riccati,
    AbelFirstKind,
    AbelSecondKind,
}

/// A regular level family `F(x,y) = C`. Poles, excluded solutions of a change
/// of variables and the conditions for the local chart are recorded on `F`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FirstIntegral {
    expression: Expr,
    method: FirstIntegralMethod,
    verification_residual: Expr,
}

impl FirstIntegral {
    /// Left-hand side of `F(x,y) = C`, with the original and chart guards.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    pub fn method(&self) -> FirstIntegralMethod {
        self.method
    }

    /// The exact zero `N F_x - M F_y` for the supplied `N y′ + M = 0`.
    pub fn verification_residual(&self) -> &Expr {
        &self.verification_residual
    }
}

/// Find a first integral on a regular chart, not necessarily every exceptional solution.
///
/// Tries closed forms, separation, power substitutions, rational Riccati reduction,
/// reducible cubics, and integrating factors in a single variable. `None` means no
/// verified primitive was found, not that an elementary first integral cannot exist.
///
/// # Errors
/// Returns an error for coincident symbols, cancellation or failed symbolic operations.
pub fn solve_first_integral(ode: &FirstOrderOde) -> Result<Option<FirstIntegral>, OdeError> {
    use FirstIntegralMethod as Method;

    let Some((m, n)) = ode.regular_form()? else {
        return Ok(None);
    };
    let (x, y) = (&ode.independent, &ode.dependent);
    let curl = normal(differentiate(&m, y)? - differentiate(&n, x)?)?;
    if curl.is_zero()
        && let Some(f) = potential(&m, &n, x, y)?
    {
        return ode.certify(Method::Exact, f);
    }
    if let Some(f) = separate(&m, &n, x, y)? {
        return ode.certify(Method::Separable, f);
    }
    let rhs = normal((-&m).div(&n)?)?.without_conditions();
    if let Some(powers) = power_sum(&rhs, y)?
        && let Some((method, f)) = reduce_powers(&powers, x, y)?
    {
        return ode.certify(method, f);
    }
    if let Some(f) = abel_second(&m, &n, x, y)? {
        return ode.certify(Method::AbelSecondKind, f);
    }
    if !curl.is_zero()
        && let Some(f) = with_integrating_factor(&m, &n, &curl, x, y)?
    {
        return ode.certify(Method::IntegratingFactor, f);
    }
    Ok(None)
}

/// For `y′ = a y² + b y + c` check a proposed particular solution `r(x)`
/// before reducing to the linear equation for `1/(y-r)`. `None` includes an
/// incorrect particular solution or an unsupported quadrature.
///
/// # Errors
/// Returns an error for invalid symbols (including `y` in `r`), cancellation,
/// or failed symbolic operations.
pub fn solve_riccati_with_particular(
    ode: &FirstOrderOde,
    particular: &Expr,
) -> Result<Option<FirstIntegral>, OdeError> {
    let Some((m, n)) = ode.regular_form()? else {
        return Ok(None);
    };
    let rhs = normal((-m).div(&n)?)?.without_conditions();
    let Some(terms) = power_sum(&rhs, &ode.dependent)? else {
        return Ok(None);
    };
    let Some([_, b, a]) = polynomial(&terms) else {
        return Ok(None);
    };
    if a.is_zero() || !normal(verify_first_order_ode_solution(ode, particular)?)?.is_zero() {
        return Ok(None);
    }
    let Some(f) = riccati(&a, &b, particular, &ode.independent, &ode.dependent)? else {
        return Ok(None);
    };
    ode.certify(FirstIntegralMethod::Riccati, f)
}

impl FirstOrderOde {
    // Coefficient matching concerns values only. Certification uses the guarded originals.
    fn regular_form(&self) -> Result<Option<(Expr, Expr)>, OdeError> {
        check_cancelled()?;
        if self.independent == self.dependent {
            return Err(OdeError::InvalidSymbols);
        }
        let n = self.derivative_coefficient.without_conditions();
        if normal(n.clone())?.is_zero() {
            return Ok(None);
        }
        Ok(Some((self.remainder.without_conditions(), n)))
    }

    fn certify(
        &self,
        method: FirstIntegralMethod,
        f: Expr,
    ) -> Result<Option<FirstIntegral>, OdeError> {
        check_cancelled()?;
        let fx = differentiate(&f, &self.independent)?;
        let fy = differentiate(&f, &self.dependent)?;
        let n = &self.derivative_coefficient;
        if normal(fy.clone())?.is_zero() {
            return Ok(None);
        }
        let mut residual = normal(n * fx - &self.remainder * &fy)?;
        if !residual.is_zero() {
            let options = BridgeOptions {
                quadratic_radicals: true,
                ..BridgeOptions::default()
            };
            residual = together_expr(&residual, options)?;
            if !residual.is_zero() {
                return Ok(None);
            }
        }
        let mut expression = f.with_conditions(residual.domain_conditions().iter().cloned());
        for regular in [n, &fy] {
            if regular.as_rational().is_none() {
                expression =
                    expression.with_domain_condition(DomainCondition::NonZero(regular.clone()));
            }
        }
        Ok(Some(FirstIntegral {
            expression,
            method,
            verification_residual: residual,
        }))
    }
}

type Primitive = Result<Option<Expr>, OdeError>;

fn potential(m: &Expr, n: &Expr, x: &Symbol, y: &Symbol) -> Primitive {
    for (first, second, u, v) in [(n, m, y, x), (m, n, x, y)] {
        let Some(part) = primitive(first, u)? else {
            continue;
        };
        let correction = normal(second - differentiate(&part, v)?)?;
        if !correction.without_conditions().contains_symbol(u)
            && let Some(rest) = primitive(&correction, v)?
        {
            return Ok(Some(part + rest));
        }
    }
    Ok(None)
}

fn with_integrating_factor(m: &Expr, n: &Expr, curl: &Expr, x: &Symbol, y: &Symbol) -> Primitive {
    // Closedness of μM dx + μN dy gives (log μ)′ = curl/N or -curl/M.
    for (numerator, denominator, u, v) in [(curl.clone(), n, x, y), (-curl, m, y, x)] {
        if normal(denominator.clone())?.is_zero() {
            continue;
        }
        let rate = normal(numerator.div(denominator)?)?.without_conditions();
        if rate.contains_symbol(v) {
            continue;
        }
        if let Some(mu) = integrating_factor(&rate, u)?
            && let Some(f) = potential(&normal(m * &mu)?, &normal(n * &mu)?, x, y)?
        {
            return Ok(Some(f));
        }
    }
    Ok(None)
}

fn separate(m: &Expr, n: &Expr, x: &Symbol, y: &Symbol) -> Primitive {
    let Some((mx, my)) = split_product(m, x, y) else {
        return Ok(None);
    };
    let Some((nx, ny)) = split_product(n, x, y) else {
        return Ok(None);
    };
    if my.is_zero() {
        return Ok(None);
    }
    let Some(horizontal) = primitive(&normal(mx.div(&nx)?)?, x)? else {
        return Ok(None);
    };
    let Some(vertical) = primitive(&normal(ny.div(&my)?)?, y)? else {
        return Ok(None);
    };
    Ok(Some(horizontal + vertical))
}

fn split_product(value: &Expr, x: &Symbol, y: &Symbol) -> Option<(Expr, Expr)> {
    let mut horizontal = Expr::integer(1);
    let mut vertical = Expr::integer(1);
    for factor in factors(value) {
        if !factor.contains_symbol(y) {
            horizontal *= factor;
        } else if !factor.contains_symbol(x) {
            vertical *= factor;
        } else {
            return None;
        }
    }
    Some((horizontal, vertical))
}

type PowerSum = BTreeMap<BigRational, Expr>;

fn reduce_powers(
    terms: &PowerSum,
    x: &Symbol,
    y: &Symbol,
) -> Result<Option<(FirstIntegralMethod, Expr)>, OdeError> {
    use FirstIntegralMethod as Method;

    let mut other = terms.iter().filter(|(degree, _)| !degree.is_one());
    let linear = terms
        .get(&BigRational::one())
        .cloned()
        .unwrap_or_else(|| Expr::integer(0));
    let first = other.next();
    if other.next().is_none() {
        let coordinate = Expr::from(y);
        let Some((degree, forcing)) = first else {
            return Ok(linear_integral(coordinate, &linear, &Expr::integer(0), x)?
                .map(|f| (Method::Linear, f)));
        };
        if degree.is_zero() {
            return Ok(
                linear_integral(coordinate, &linear, forcing, x)?.map(|f| (Method::Linear, f))
            );
        }
        let f = bernoulli(coordinate, &linear, forcing, degree, x)?;
        return Ok(f.map(|f| (Method::Bernoulli, f)));
    }
    let Some([constant, linear, quadratic, cubic]) = polynomial(terms) else {
        return Ok(None);
    };
    if cubic.is_zero() {
        let Some(r) = rational_particular(&quadratic, &linear, &constant, x)? else {
            return Ok(None);
        };
        return Ok(riccati(&quadratic, &linear, &r, x, y)?.map(|f| (Method::Riccati, f)));
    }
    let f = abel_first(&constant, &linear, &quadratic, &cubic, x, y)?;
    Ok(f.map(|f| (Method::AbelFirstKind, f)))
}

fn bernoulli(z: Expr, p: &Expr, q: &Expr, degree: &BigRational, x: &Symbol) -> Primitive {
    // z′ = p z + q z^n becomes linear in z^(1-n), including fractional n.
    let exponent = BigRational::one() - degree;
    let scale = Expr::from_normalized_rational(exponent.clone());
    linear_integral(
        Expr::pow_rational(z, exponent)?,
        &(&scale * p),
        &(scale * q),
        x,
    )
}

fn linear_integral(z: Expr, p: &Expr, q: &Expr, x: &Symbol) -> Primitive {
    let Some(mu) = integrating_factor(&normal(-p)?, x)? else {
        return Ok(None);
    };
    let Some(part) = primitive(&normal(&mu * q)?, x)? else {
        return Ok(None);
    };
    Ok(Some(mu * z - part))
}

fn integrating_factor(rate: &Expr, x: &Symbol) -> Primitive {
    let Some(primitive) = primitive(rate, x)? else {
        return Ok(None);
    };
    if primitive.is_zero() {
        return Ok(Some(Expr::integer(1)));
    }
    // Integer multiples of log|u| give u^n up to a nonzero constant on each
    // connected chart. Keep this rational so the next quadrature stays rational.
    let mut mu = Expr::integer(1);
    let mut rest = Vec::new();
    for term in summands(&primitive) {
        check_cancelled()?;
        let (scale, log) = match factors(term) {
            [log] => (BigRational::one(), log),
            [c, log] if let Some(q) = c.as_rational() => (q.clone(), log),
            _ => {
                rest.push(term.clone());
                continue;
            }
        };
        if scale.is_integer()
            && let ExprView::Function {
                function,
                args: [u],
            } = log.view()
            && matches!(function.name(), "log_abs" | "log")
        {
            mu *= Expr::pow(u.clone(), scale.to_integer())?;
        } else {
            rest.push(term.clone());
        }
    }
    if !rest.is_empty() {
        mu *= exp(Expr::add(rest));
    }
    Ok(Some(mu.with_conditions(
        primitive.domain_conditions().iter().cloned(),
    )))
}

fn rational_particular(a: &Expr, b: &Expr, c: &Expr, x: &Symbol) -> Primitive {
    // y = -u′/(a u) gives u″ - (b + a′/a) u′ + ac u = 0. For a monic
    // linear Riccati polynomial w + d the logarithmic derivative is gauge - d.
    let drift = normal(-b - differentiate(a, x)?.div(a)?)?;
    let witness = solve_kovacic(&drift, &(a * c), x);
    check_cancelled()?;
    let Ok(KovacicOutcome::Liouvillian(solution)) = witness else {
        return Ok(None);
    };
    if solution.case() != KovacicCase::RationalRiccati {
        return Ok(None);
    }
    let coefficients = solution.riccati_polynomial();
    let r = normal((&coefficients[0] - solution.gauge_logarithmic_derivative()).div(a)?)?;
    let residual = normal(differentiate(&r, x)? - ((a * &r + b) * &r + c))?;
    Ok(residual.is_zero().then_some(r))
}

fn riccati(a: &Expr, b: &Expr, r: &Expr, x: &Symbol, y: &Symbol) -> Primitive {
    let inverse = (Expr::from(y) - r).pow_i64(-1)?;
    linear_integral(inverse, &(-2 * a * r - b), &-a, x)
}

fn abel_first(d: &Expr, a: &Expr, b: &Expr, c: &Expr, x: &Symbol, y: &Symbol) -> Primitive {
    // y′ = d + ay + by² + cy³. If d = 0, v = 1/y gives the second kind.
    if d.is_zero()
        && !b.is_zero()
        && let Some(f) = chiellini(Expr::from(y).pow_i64(-1)?, &-a, &-b, &-c, x, y)?
    {
        return Ok(Some(f));
    }

    // Depress the cubic: u = y + h, u′ = c u³ + A u + B. For B != 0 let
    // T = A - (log(B/c))′/3. Then v = T u/B satisfies
    // v′ = T (1 + v + I v³) when I = c B²/T³ is constant.
    let h = normal(b.div(&(3 * c))?)?;
    let u = Expr::from(y) + &h;
    let linear = normal(a - b * &h)?;
    let bias = normal(d + differentiate(&h, x)? - &h * (a - &h * (b - c * &h)))?;
    if bias.is_zero() {
        return bernoulli(u, &linear, c, &BigRational::from_integer(3.into()), x);
    }
    let log_derivative = differentiate(&bias, x)?.div(&bias)? - differentiate(c, x)?.div(c)?;
    let rate = normal(linear - Expr::rational(1, 3)? * log_derivative)?;
    if rate.is_zero() {
        return Ok(None);
    }
    let invariant = normal((c * bias.pow_i64(2)?).div(&rate.pow_i64(3)?)?)?;
    if invariant.without_conditions().contains_symbol(x) {
        return Ok(None);
    }
    let t = Expr::from(y);
    let inverse = (1 + &t + invariant * t.pow_i64(3)?).pow_i64(-1)?;
    separated_chart((&rate * u).div(&bias)?, &inverse, &rate, x, y)
}

fn abel_second(m: &Expr, n: &Expr, x: &Symbol, y: &Symbol) -> Primitive {
    let Some((scale, offset)) = affine_coefficients(n, y)? else {
        return Ok(None);
    };
    if scale.is_zero() {
        return Ok(None);
    }
    let Some(terms) = power_sum(m, y)? else {
        return Ok(None);
    };
    let Some([m0, m1, m2]) = polynomial(&terms) else {
        return Ok(None);
    };
    // Translate the pole, so u = y + h satisfies u′ = a u + b + c/u.
    let h = normal(offset.div(&scale)?)?;
    let u = Expr::from(y) + &h;
    let a = normal((-&m2).div(&scale)?)?;
    let b = normal(differentiate(&h, x)? + (2 * &m2 * &h - &m1).div(&scale)?)?;
    let c = normal(((&m1 - &m2 * &h) * &h - m0).div(&scale)?)?;
    if c.is_zero() {
        return linear_integral(u, &a, &b, x);
    }
    if b.is_zero() {
        return bernoulli(u, &a, &c, &-BigRational::one(), x);
    }
    chiellini(u, &a, &b, &c, x, y)
}

fn chiellini(u: Expr, a: &Expr, b: &Expr, c: &Expr, x: &Symbol, y: &Symbol) -> Primitive {
    // r = c/b, v = u/r: v′ = (b/r) (k v + 1 + 1/v), k = (ar-r′)/b.
    let r = normal(c.div(b)?)?;
    let k = normal((a * &r - differentiate(&r, x)?).div(b)?)?;
    if k.without_conditions().contains_symbol(x) {
        return Ok(None);
    }
    let t = Expr::from(y);
    let inverse = t.div(&(k * t.pow_i64(2)? + &t + 1))?;
    separated_chart(u.div(&r)?, &inverse, &normal(b.div(&r)?)?, x, y)
}

fn separated_chart(
    coordinate: Expr,
    inverse: &Expr,
    rate: &Expr,
    x: &Symbol,
    y: &Symbol,
) -> Primitive {
    let Some(horizontal) = primitive(rate, x)? else {
        return Ok(None);
    };
    let Some(vertical) = primitive(inverse, y)? else {
        return Ok(None);
    };
    let chart = HashMap::from([(Expr::from(y), coordinate)]);
    Ok(Some(substitute(&vertical, &chart)? - horizontal))
}

fn primitive(integrand: &Expr, var: &Symbol) -> Primitive {
    let result = integrate_formal(integrand, var);
    check_cancelled()?;
    Ok(result.ok().map(|proof| proof.into_expression()))
}

fn power_sum(value: &Expr, y: &Symbol) -> Result<Option<PowerSum>, OdeError> {
    let expanded = symrs_core::expand(value)?;
    let mut groups = BTreeMap::<BigRational, Vec<Expr>>::new();
    for term in summands(&expanded) {
        check_cancelled()?;
        let mut degree = BigRational::zero();
        let mut coefficient = Expr::integer(1);
        for factor in factors(term) {
            match factor.view() {
                ExprView::Symbol(symbol) if symbol == y => degree += BigRational::one(),
                ExprView::Pow { base, exponent } if base.as_symbol() == Some(y) => {
                    degree += BigRational::from_integer(exponent.clone());
                }
                ExprView::RationalPow { base, exponent } if base.as_symbol() == Some(y) => {
                    degree += exponent;
                }
                _ if factor.without_conditions().contains_symbol(y) => return Ok(None),
                _ => coefficient *= factor,
            }
        }
        groups.entry(degree).or_default().push(coefficient);
    }
    let mut powers = BTreeMap::new();
    for (degree, terms) in groups {
        let coefficient = normal(Expr::add(terms))?;
        if !coefficient.is_zero() {
            powers.insert(degree, coefficient);
        }
    }
    Ok(Some(powers))
}

fn polynomial<const N: usize>(powers: &PowerSum) -> Option<[Expr; N]> {
    let mut coefficients = std::array::from_fn(|_| Expr::integer(0));
    for (power, coefficient) in powers {
        if !power.is_integer() {
            return None;
        }
        *coefficients.get_mut(power.numer().to_usize()?)? = coefficient.clone();
    }
    Some(coefficients)
}

fn summands(value: &Expr) -> &[Expr] {
    match value.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(value),
    }
}

fn factors(value: &Expr) -> &[Expr] {
    match value.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParseMode, ParseOptions, RationalFunction, parse_expr_with};
    use FirstIntegralMethod as Method;

    fn e(text: &str) -> Expr {
        parse_expr_with(
            text,
            ParseOptions::new().with_mode(ParseMode::MathematicaRealRationalPowers),
        )
        .unwrap()
    }

    fn equation(n: &str, m: &str) -> FirstOrderOde {
        FirstOrderOde::new(Symbol::new("x"), Symbol::new("y"), e(n), e(m))
    }

    fn solve(n: &str, m: &str, method: Method) -> Expr {
        let ode = equation(n, m);
        let result = solve_first_integral(&ode)
            .unwrap()
            .unwrap_or_else(|| panic!("{n} y′ + ({m})"));
        assert_eq!(result.method(), method, "{n} y′ + ({m})");
        assert!(result.verification_residual().is_zero());
        let f = result.expression();
        let dx = differentiate(f, ode.independent_variable()).unwrap();
        let dy = differentiate(f, ode.dependent_variable()).unwrap();
        assert!(!dy.is_zero());
        let residual = e(n) * dx - e(m) * dy;
        let reduced = together_expr(
            &residual,
            BridgeOptions {
                quadratic_radicals: true,
                ..BridgeOptions::default()
            },
        )
        .unwrap();
        assert!(reduced.is_zero(), "{f}: {reduced}");
        f.clone()
    }

    #[test]
    fn closed_form_and_both_one_variable_multipliers() {
        let f = solve("x^3 + 2*y", "3*x^2*y - 6*x", Method::Exact);
        assert_eq!(f.without_conditions(), e("x^3*y + y^2 - 3*x^2"));
        solve("3*x + 3*y^2", "6*y + y^3/x", Method::IntegratingFactor);
        solve("6*x + x^3/y", "3*y + 3*x^2", Method::IntegratingFactor);
    }

    #[test]
    fn separates_products_and_preserves_equation_guards() {
        let f = solve("1", "-(1+x^2)*(1-y^2)", Method::Separable);
        assert!(
            f.domain_conditions()
                .contains(&DomainCondition::NonZero(e("y^2-1")))
        );
        let mut ode = equation("1", "y^2-1");
        let guard = DomainCondition::NonZero(e("x-3"));
        ode.remainder = ode.remainder.with_domain_condition(guard.clone());
        let f = solve_first_integral(&ode).unwrap().unwrap();
        assert!(f.expression().domain_conditions().contains(&guard));
    }

    #[test]
    fn linear_and_bernoulli_reductions() {
        let f = solve("x", "2*y-x^4", Method::Linear);
        let difference = f - e("x^2*y-x^6/6");
        assert!(
            RationalFunction::from_expr_algebraic(&difference)
                .unwrap()
                .is_zero()
        );
        solve("x", "-y+x*y^2", Method::Bernoulli);
        solve("1", "y-x*y^3", Method::Bernoulli);
        solve("x", "2*y-x*y^(1/2)", Method::Bernoulli);
    }

    #[test]
    fn riccati_particular_is_verified_before_reduction() {
        let ode = equation("x^2", "x^2*y^2 + 4*x*y + 2");
        assert!(
            solve_riccati_with_particular(&ode, &e("1/x"))
                .unwrap()
                .is_none()
        );
        let solution = solve_riccati_with_particular(&ode, &e("-1/x"))
            .unwrap()
            .unwrap();
        assert_eq!(solution.method(), Method::Riccati);
        let expected = e("1/(x^2*(y+1/x)) + 1/x");
        let difference = solution.expression() - expected;
        assert!(
            RationalFunction::from_expr_algebraic(&difference)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn kovacic_recovers_nonconstant_rational_particulars() {
        solve("x^2", "x^2*y^2 + 4*x*y + 2", Method::Riccati);
        solve("1", "-1-x*(y-x)^2", Method::Riccati);
    }

    #[test]
    fn chiellini_in_both_abel_charts() {
        solve("1", "-y^2*(1-2*x*y)", Method::AbelFirstKind);
        solve("x+y", "2*y", Method::AbelSecondKind);
    }

    #[test]
    fn depressed_cubic_and_nonzero_absolute_invariant() {
        solve("1", "1-y-x-x*(y+x)^3", Method::AbelFirstKind);
        solve("1", "-1-2*y/x+4*y^3/(27*x^3)", Method::AbelFirstKind);
    }

    #[test]
    fn no_vacuous_first_integrals_or_false_invariant_claims() {
        for ode in [equation("0", "0"), equation("1", "x+y^3")] {
            assert!(solve_first_integral(&ode).unwrap().is_none());
        }
        let ode = equation("1", "x+y");
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || solve_first_integral(&ode));
        assert!(matches!(result, Err(OdeError::Cancelled(_))));
    }
}
