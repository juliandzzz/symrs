use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::combine_fractional_powers;
use symrs::math::differentiate_with_symbolic_functions;
use symrs::math::ntheory::factor_int;
use symrs::math::simplify::field_bridge::ConversionLimits;
use symrs::math::simplify::{BridgeError, BridgeOptions, ExprFieldBridge, together_expr};
use symrs::rewrite::rewrite_bottom_up;
use symrs::{
    DomainCondition, Expr, ExprView, RationalFunction, RewriteRule, Symbol, differentiate,
    free_symbols, simplify_elementary, substitute,
};

use crate::GeometryError;

/// Per-component exact work budget for metric connection and curvature calculations.
#[derive(Clone, Copy, Debug)]
pub struct DiffgeomLimits {
    max_scalar_nodes: usize,
}

impl Default for DiffgeomLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl DiffgeomLimits {
    /// Use the exact scalar engine without a caller-imposed node budget.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_scalar_nodes: usize::MAX,
        }
    }

    /// Limit distinct DAG nodes per scalar, including domain guards.
    #[must_use]
    pub const fn with_max_scalar_nodes(mut self, max_scalar_nodes: usize) -> Self {
        self.max_scalar_nodes = max_scalar_nodes;
        self
    }

    pub(crate) fn partial(self, value: &Expr, coordinate: &Symbol) -> Result<Expr, GeometryError> {
        self.check_expression(value)?;
        let value = canonical_roots(value, self)?;
        self.normalize(differentiate_with_symbolic_functions(&value, coordinate)?)
    }

    pub(crate) fn normalize(self, value: Expr) -> Result<Expr, GeometryError> {
        self.check_expression(&value)?;
        if matches!(value.view(), ExprView::Rational(_) | ExprView::Symbol(_)) {
            return Ok(value);
        }
        let algebraic = value.without_conditions();
        let has_atoms = algebraic.subexprs().any(is_atom);
        let prepared = if has_atoms {
            prepare_scalar(&value, self)?
        } else {
            value
        };
        if !needs_rational_normalization(&prepared) {
            return Ok(prepared);
        }
        let reduced = if has_atoms {
            let reduced = cancel_with_atoms(&prepared, self)?;
            // Expansion can expose even powers of sine not present in the input.
            let aligned = reduce_angles(&reduced)?;
            if aligned != reduced {
                self.check_expression(&aligned)?;
                cancel_with_atoms(&aligned, self)?
            } else {
                reduced
            }
        } else {
            RationalFunction::cancel_expr_algebraic(&algebraic)?.without_conditions()
        };
        // Retain original holes, not an extra guard for each intermediate denominator.
        let reduced = reduced.with_conditions(prepared.domain_conditions().iter().cloned());
        self.check_expression(&reduced)?;
        Ok(reduced)
    }

    pub(crate) fn check_expression(self, value: &Expr) -> Result<(), GeometryError> {
        symrs::check_cancelled()?;
        if self.max_scalar_nodes != usize::MAX
            && value.subexprs().nth(self.max_scalar_nodes).is_some()
        {
            return Err(GeometryError::Limit {
                resource: "scalar expression nodes",
                limit: self.max_scalar_nodes,
            });
        }
        Ok(())
    }
}

pub(crate) fn partial(value: &Expr, coordinate: &Symbol) -> Result<Expr, GeometryError> {
    DiffgeomLimits::default().partial(value, coordinate)
}

pub(crate) fn partial_curve(value: &Expr, parameter: &Symbol) -> Result<Expr, GeometryError> {
    check_expression(value)?;
    let value = canonical_roots(value, DiffgeomLimits::default())?;
    normalize(differentiate(&value, parameter)?)
}

pub(crate) fn real_coordinate(value: &Expr) -> Result<Expr, GeometryError> {
    check_expression(value)?;
    let real = rewrite_bottom_up(value, &ElementaryAtoms { real_roots: true })?;
    canonical_roots(&real, DiffgeomLimits::default())
}

pub(crate) fn normalize(value: Expr) -> Result<Expr, GeometryError> {
    DiffgeomLimits::default().normalize(value)
}

pub(crate) fn scale(value: Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::mul([
        Expr::rational(numerator, denominator).expect("nonzero constant denominator"),
        value,
    ])
}

pub(crate) fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

pub(crate) fn is_zero(value: &Expr) -> bool {
    value.as_rational().is_some_and(Zero::is_zero)
}

pub(crate) fn check_expression(value: &Expr) -> Result<(), GeometryError> {
    DiffgeomLimits::default().check_expression(value)
}

fn prepare_scalar(value: &Expr, limits: DiffgeomLimits) -> Result<Expr, GeometryError> {
    let prepared = rewrite_bottom_up(value, &ElementaryAtoms { real_roots: false })?;
    let mut normalize_powers = false;
    let mut rational_radicals = false;
    for node in prepared.subexprs() {
        match node.view() {
            ExprView::Pow { base, .. } => {
                normalize_powers |= matches!(
                    base.view(),
                    ExprView::Pow { .. } | ExprView::RationalPow { .. }
                );
            }
            ExprView::RationalPow { base, .. } if base.as_rational().is_some() => {
                rational_radicals = true;
            }
            _ => {}
        }
    }
    // Products of sums can generate new even sine powers only after
    // expansion in the rational field. Use the same angle basis at both boundaries.
    let prepared = reduce_angles(&prepared)?;
    let prepared = if normalize_powers {
        combine_fractional_powers(&prepared, None)
    } else {
        prepared
    };
    let prepared = if rational_radicals {
        reduce_radicals(prepared, limits)?
    } else {
        prepared
    };
    limits.check_expression(&prepared)?;
    Ok(prepared)
}

// A product can merge the extracted prime powers into an improper fractional
// power. Split that integer part on the second pass before atomization.
fn reduce_radicals(mut value: Expr, limits: DiffgeomLimits) -> Result<Expr, GeometryError> {
    for _ in 0..2 {
        let mut replacements = HashMap::new();
        for node in value.subexprs() {
            symrs::check_cancelled()?;
            if let ExprView::RationalPow { base, exponent } = node.view()
                && let Some(base) = base.as_rational()
            {
                let reduced = split_radical(base, exponent)?;
                if reduced != *node {
                    replacements.try_reserve(1)?;
                    replacements.insert(node.clone(), reduced);
                }
            }
        }
        if replacements.is_empty() {
            break;
        }
        value = substitute(&value, &replacements)?;
        limits.check_expression(&value)?;
    }
    Ok(value)
}

// Use one atom per prime and fractional exponent. Euclidean division of
// signed valuations rationalizes denominators as well as extracting powers.
fn split_radical(value: &BigRational, exponent: &BigRational) -> Result<Expr, GeometryError> {
    if value.is_zero() {
        return Ok(Expr::integer(0));
    }
    let mut factors = Vec::new();
    if value.is_negative() && exponent.numer().bit(0) {
        // The real rational-power constructor has already checked odd root degree.
        factors.push(Expr::integer(-1));
    }
    for (part, sign) in [(value.numer(), 1_i64), (value.denom(), -1)] {
        symrs::check_cancelled()?;
        for (prime, count) in factor_int(part.magnitude()) {
            symrs::check_cancelled()?;
            factors.try_reserve(2)?;
            let order = BigRational::from_integer((sign * i64::from(count)).into());
            let power = exponent * order;
            let whole = power.floor();
            let fraction = power - &whole;
            let prime = Expr::integer(prime);
            if !whole.is_zero() {
                factors.push(Expr::pow(prime.clone(), whole.to_integer())?);
            }
            if !fraction.is_zero() {
                factors.push(Expr::pow_rational(prime, fraction)?);
            }
        }
    }
    Ok(Expr::mul(factors))
}

struct ElementaryAtoms {
    real_roots: bool,
}

impl RewriteRule for ElementaryAtoms {
    fn apply(&self, node: &Expr) -> Option<Expr> {
        if let ExprView::Pow { base, exponent } = node.view()
            && let ExprView::Mul(factors) = base.view()
            && exponent.is_negative()
            && factors
                .iter()
                .any(|factor| matches!(factor.view(), ExprView::RationalPow { .. }))
        {
            return factors
                .iter()
                .map(|factor| match factor.view() {
                    ExprView::RationalPow {
                        base,
                        exponent: power,
                    } => Expr::pow_rational(base.clone(), power * exponent),
                    _ => Expr::pow(factor.clone(), exponent.clone()),
                })
                .collect::<Result<Vec<_>, _>>()
                .ok()
                .map(Expr::mul);
        }
        let ExprView::Function {
            function,
            args: [arg],
        } = node.view()
        else {
            return None;
        };
        match function.name() {
            "sqrt" | "Sqrt"
                if self.real_roots || arg.as_rational().is_some_and(|v| !v.is_negative()) =>
            {
                Expr::pow_rational(arg.clone(), BigRational::new(1.into(), 2.into())).ok()
            }
            "sin" | "Sin" | "cos" | "Cos" | "tan" | "Tan" if free_symbols(arg).is_empty() => {
                simplify_elementary(node).ok()
            }
            "Sin" | "Cos" | "Tan" => Some(Expr::apply(
                function.name().to_ascii_lowercase(),
                [arg.clone()],
            )),
            _ => None,
        }
    }
}

fn half_power(value: &Expr) -> Option<(&Expr, &BigRational)> {
    match value.view() {
        ExprView::RationalPow { base, exponent }
            if exponent.denom() == &2.into() && !base.children().is_empty() =>
        {
            Some((base, exponent))
        }
        _ => None,
    }
}

// Lower each rational base once, even when the value contains several odd
// powers of the same generator. Keep the original guards, including holes
// removed by cancellation; no square root is split across a product.
fn canonical_roots(value: &Expr, limits: DiffgeomLimits) -> Result<Expr, GeometryError> {
    let bare = value.without_conditions();
    let mut bases = HashMap::new();
    let mut replacements = HashMap::new();
    for node in bare.subexprs() {
        symrs::check_cancelled()?;
        let Some((base, exponent)) = half_power(node) else {
            continue;
        };
        bases.try_reserve(1)?;
        let reduced = match bases.entry(base) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(canonical_radicand(base)?)
            }
        };
        if let Some(reduced) = reduced {
            replacements.try_reserve(1)?;
            replacements.insert(
                node.clone(),
                Expr::pow_rational(reduced.clone(), exponent.clone())?,
            );
        }
    }
    if replacements.is_empty() {
        return Ok(value.clone());
    }
    let rebuilt = substitute(&bare, &replacements)?
        .with_conditions(value.domain_conditions().iter().cloned());
    limits.check_expression(&rebuilt)?;
    Ok(rebuilt)
}

// Prefer a reduced fraction while its sparse support fits in the size of
// the input DAG. Beyond that point retain the exact factored generator,
// rather than expanding a product of sums just to name its square root.
fn canonical_radicand(base: &Expr) -> Result<Option<Expr>, GeometryError> {
    let mut support = 0usize;
    let mut product_width = 1usize;
    let mut needs_reduction = false;
    for node in base.subexprs() {
        symrs::check_cancelled()?;
        support += 1;
        match node.view() {
            ExprView::Function { .. } | ExprView::RationalPow { .. } => return Ok(None),
            ExprView::Add(_) if node != base => needs_reduction = true,
            ExprView::Pow { base: arg, .. } if arg.as_symbol().is_none() => needs_reduction = true,
            ExprView::Mul(factors) => {
                // Check a wide Cartesian product before the first field multiply.
                let width = factors
                    .iter()
                    .filter_map(|factor| match factor.view() {
                        ExprView::Add(terms) => Some(terms.len()),
                        _ => None,
                    })
                    .fold(1, usize::saturating_mul);
                product_width = product_width.max(width);
            }
            _ => {}
        }
    }
    if !needs_reduction {
        return Ok(None);
    }
    let reduced = if product_width > support {
        laurent_sum(base)?
    } else {
        reduce_fraction(base, support)?
    };
    Ok((reduced != *base).then_some(reduced))
}

fn reduce_fraction(base: &Expr, support: usize) -> Result<Expr, GeometryError> {
    let budget = ConversionLimits::unbounded().with_terms(support);
    let mut field = ExprFieldBridge::default().with_conversion_limits(budget);
    let fraction = match field.intern_expr(base) {
        Ok(value) => value,
        Err(BridgeError::Limit { limit, .. }) if limit == support => return laurent_sum(base),
        Err(error) => return Err(bridge_error(error)),
    };
    let denominator = fraction.denominator().to_expr();
    let factors = match denominator.view() {
        ExprView::Add(_) | ExprView::Rational(_) => {
            return Ok(fraction.to_expr()?.without_conditions());
        }
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(&denominator),
    };
    let mut quotient = vec![fraction.numerator().to_expr()];
    for factor in factors {
        quotient.push(Expr::pow(factor.clone(), -1)?);
    }
    laurent_sum(&Expr::mul(quotient))
}

// Put monomial coefficients inside sums to expose affine coordinates,
// also in the linear part of an otherwise compact generator.
fn laurent_sum(value: &Expr) -> Result<Expr, GeometryError> {
    let terms = match value.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(value),
    };
    let mut output = Vec::new();
    output.try_reserve(terms.len())?;
    for term in terms {
        symrs::check_cancelled()?;
        if let ExprView::Mul(factors) = term.view() {
            let (scale, residual): (Vec<_>, Vec<_>) =
                factors
                    .iter()
                    .cloned()
                    .partition(|factor| match factor.view() {
                        ExprView::Rational(_) | ExprView::Symbol(_) => true,
                        ExprView::Pow { base, .. } => base.as_symbol().is_some(),
                        _ => false,
                    });
            if let ExprView::Add(summands) = Expr::mul(residual).view() {
                let scale = Expr::mul(scale);
                output.try_reserve(summands.len())?;
                output.extend(summands.iter().map(|x| x * &scale));
                continue;
            }
        }
        output.push(term.clone());
    }
    Ok(Expr::add(output).without_conditions())
}

fn reduce_angles(value: &Expr) -> Result<Expr, GeometryError> {
    if !value
        .subexprs()
        .any(|node| matches!(node.view(), ExprView::Add(_)))
    {
        return Ok(value.clone());
    }
    let mut angles = BTreeSet::new();
    for node in value.subexprs() {
        if let ExprView::Function {
            function,
            args: [angle],
        } = node.view()
            && function.name() == "cos"
        {
            angles.insert(angle);
        }
    }
    if angles.is_empty() {
        return Ok(value.clone());
    }
    Ok(rewrite_bottom_up(value, &PythagoreanReduction { angles })?)
}

struct PythagoreanReduction<'a> {
    angles: BTreeSet<&'a Expr>,
}

impl RewriteRule for PythagoreanReduction<'_> {
    fn apply(&self, node: &Expr) -> Option<Expr> {
        let ExprView::Pow { base, exponent } = node.view() else {
            return None;
        };
        let ExprView::Function {
            function,
            args: [angle],
        } = base.view()
        else {
            return None;
        };
        let power = exponent.to_i64()?;
        if function.name() != "sin" || !self.angles.contains(angle) || power.abs_diff(0) < 2 {
            return None;
        }
        let cos = Expr::apply("cos", [angle.clone()]);
        let square = Expr::pow(cos, 2).expect("square is defined");
        let complement = Expr::add([Expr::integer(1), negate(square)]);
        let even = Expr::pow(complement, power / 2).expect("symbolic squared sine");
        if power % 2 == 0 {
            Some(even)
        } else {
            Some(Expr::mul([
                even,
                Expr::pow(base.clone(), power % 2).expect("symbolic sine"),
            ]))
        }
    }
}

fn is_atom(value: &Expr) -> bool {
    matches!(
        value.view(),
        ExprView::Function { .. } | ExprView::RationalPow { .. }
    )
}

// A guarded sum u = y + b can serve as an independent nonzero coordinate.
// Translate y to u - b in the whole scalar, not just under the radical:
// this keeps polynomial cancellation valid even when y also occurs alone.
fn quadratic_coordinates(value: &Expr) -> Result<(Expr, HashMap<Expr, Expr>), GeometryError> {
    let mut shifts = HashMap::new();
    let mut restore = HashMap::new();
    let mut used = BTreeSet::new();
    let mut coordinates = (0_usize..)
        .map(|i| Symbol::new(format!("diffgeom::unit{i}")))
        .filter(|s| !value.contains_symbol(s));
    let bare = value.without_conditions();
    for guard in value.domain_conditions() {
        let DomainCondition::NonZero(sum) = guard else {
            continue;
        };
        let ExprView::Add(terms) = sum.view() else {
            continue;
        };
        symrs::check_cancelled()?;
        let symbols = free_symbols(sum);
        if !used.is_disjoint(&symbols) || sum.subexprs().any(is_atom) {
            continue;
        }
        let Some(parameter) = terms.iter().find(|term| {
            term.as_symbol().is_some_and(|s| {
                terms
                    .iter()
                    .all(|other| other == *term || !other.contains_symbol(s))
            })
        }) else {
            continue;
        };
        if !bare
            .subexprs()
            .filter_map(half_power)
            .any(|(base, _)| base != sum && symbols.iter().all(|s| base.contains_symbol(s)))
        {
            continue;
        }
        let unit = Expr::symbol(coordinates.next().expect("finite input alphabet"));
        let remainder = terms
            .iter()
            .filter(|&t| t != parameter)
            .cloned()
            .map(negate);
        let translated = Expr::add(std::iter::once(unit.clone()).chain(remainder));
        shifts.try_reserve(1)?;
        restore.try_reserve(1)?;
        shifts.insert(parameter.clone(), translated);
        restore.insert(unit, sum.clone());
        used.extend(symbols);
    }
    Ok((substitute(value, &shifts)?, restore))
}

// Resolve a shared quadratic generator before protecting unrelated atoms.
// Otherwise distinct derivatives of a root become independent indeterminates.
fn cancel_with_atoms(value: &Expr, limits: DiffgeomLimits) -> Result<Expr, GeometryError> {
    let (shifted, restore) = quadratic_coordinates(value)?;
    let aligned = canonical_roots(&shifted, limits)?;
    let reduced = together_expr(
        &aligned,
        BridgeOptions {
            quadratic_radicals: true,
            preserve_conditions: false,
            ..Default::default()
        },
    )
    .map_err(bridge_error)?;
    let reduced = if restore.is_empty() {
        reduced
    } else {
        let original = substitute(&reduced, &restore)?.without_conditions();
        canonical_roots(&original, limits)?.without_conditions()
    };
    limits.check_expression(&reduced)?;
    reduce_radicals(reduced, limits)
}

pub(crate) fn bridge_error(error: BridgeError) -> GeometryError {
    match error {
        BridgeError::Expression(e) => e.into(),
        BridgeError::Rational(e) => e.into(),
        BridgeError::Cancelled(e) => e.into(),
        BridgeError::Limit { resource, limit } => GeometryError::Limit { resource, limit },
        BridgeError::OpaqueAtom(_) => unreachable!("metric atoms are allowed"),
    }
}

fn needs_rational_normalization(value: &Expr) -> bool {
    value.subexprs().any(|node| match node.view() {
        ExprView::Add(_) => true,
        ExprView::Pow { base, exponent } => {
            exponent.is_negative() || matches!(base.view(), ExprView::Mul(_))
        }
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_uses_the_same_root_for_factored_and_expanded_radicands() {
        let x = Symbol::new("x");
        for (factored, expanded) in [
            (
                "1+(a+b)*(c+d)*(x+1/x)",
                "1+a*c*x+a*d*x+b*c*x+b*d*x+a*c/x+a*d/x+b*c/x+b*d/x",
            ),
            ("(a+b)/(x-1)+x/(x-1)", "(a+b+x)/(x-1)"),
            ("((x+1)*(x+2)+x^2-1)/(x+1)", "2*x+1"),
        ] {
            for p in [-3, 1, 3] {
                let root = |s| {
                    Expr::pow_rational(
                        symrs::parse_expr_with(
                            s,
                            symrs::ParseOptions::new()
                                .with_mode(symrs::ParseMode::MathematicaRealRationalPowers),
                        )
                        .unwrap(),
                        BigRational::new(p.into(), 2.into()),
                    )
                    .unwrap()
                };
                let original = root(factored);
                let derivative = partial(&original, &x).unwrap();
                assert!(!derivative.is_zero());
                assert_eq!(
                    derivative.without_conditions(),
                    partial(&root(expanded), &x).unwrap().without_conditions(),
                    "exponent {p}/2, base {factored}"
                );
                for guard in original.domain_conditions() {
                    assert!(derivative.domain_conditions().contains(guard));
                }
            }
        }
    }

    #[test]
    fn guarded_coordinates_are_fresh_and_do_not_assume_a_sign() {
        let [a, b, x, u] = ["a", "b", "x", "diffgeom::unit0"].map(Expr::symbol);
        let sum = &a + &b;
        let root = Expr::pow_rational(1 + &sum * &x, BigRational::new(1.into(), 2.into())).unwrap();
        let value = ((&a + &u) * root).div(&sum).unwrap();
        let derivative = partial(&value, &Symbol::new("x")).unwrap();
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::NonZero(sum))
        );
        // (a + u)/(2 sqrt(1 + (a+b)x)) = 1 for either sign of a+b.
        for point in [[2, -6, -2, 4], [-3, 7, 2, 9]] {
            let bindings = [a.clone(), b.clone(), x.clone(), u.clone()]
                .into_iter()
                .zip(point.map(Expr::integer))
                .collect();
            assert_eq!(
                substitute(&derivative, &bindings)
                    .unwrap()
                    .without_conditions(),
                Expr::integer(1)
            );
        }
    }

    #[test]
    fn large_products_under_roots_keep_factored_support_and_guards() {
        let x = Symbol::new("x");
        for width in [24, 48] {
            let factors =
                (0..width).map(|i| Expr::symbol(format!("a{i}")) + Expr::symbol(format!("b{i}")));
            let product = Expr::mul(factors);
            let base = Expr::symbol(&x) + product.div(&Expr::symbol("r")).unwrap();
            let root =
                Expr::pow_rational(base.clone(), BigRational::new(1.into(), 2.into())).unwrap();
            let normalized = normalize(root.clone()).unwrap();
            assert_eq!(normalized.without_conditions(), root.without_conditions());
            let derivative = partial(&root, &x).unwrap();
            assert!(
                derivative
                    .without_conditions()
                    .subexprs()
                    .any(|node| matches!(node.view(),
                        ExprView::RationalPow { base: arg, .. } if arg == &base.without_conditions()
                    ))
            );
            for guard in root.domain_conditions() {
                assert!(normalized.domain_conditions().contains(guard));
                assert!(derivative.domain_conditions().contains(guard));
            }
        }
    }

    #[test]
    fn products_above_four_thousand_terms_reduce_exactly() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sample = HashMap::from([(x.clone(), Expr::integer(1)), (y.clone(), Expr::integer(1))]);
        for degree in [32, 64, 128] {
            // Independent variables: the reduced numerator has (degree + 1)^2 terms.
            let binomial = |variable: &Expr| {
                Expr::pow(Expr::add([variable.clone(), Expr::integer(1)]), degree).unwrap()
            };
            let value = normalize(Expr::mul([binomial(&x), binomial(&y)])).unwrap();
            assert_eq!(
                substitute(&value, &sample).unwrap(),
                Expr::pow(Expr::integer(4), degree).unwrap()
            );
        }
    }

    #[test]
    fn node_budgets_are_opt_in_and_count_guarded_dag_nodes_once() {
        const LIMITS: DiffgeomLimits = DiffgeomLimits::unbounded().with_max_scalar_nodes(65_536);
        let wide = Expr::apply("f", (0..32_769).map(Expr::integer));
        let guarded = Expr::integer(1).with_domain_condition(symrs::DomainCondition::NonZero(wide));
        assert!(guarded.node_count() > 32_768);
        assert_eq!(normalize(guarded.clone()).unwrap(), guarded);
        assert_eq!(LIMITS.normalize(guarded.clone()).unwrap(), guarded);
        let nodes = guarded.node_count();
        assert!(
            LIMITS
                .with_max_scalar_nodes(nodes)
                .normalize(guarded.clone())
                .is_ok()
        );
        assert!(matches!(
            LIMITS.with_max_scalar_nodes(nodes - 1).normalize(guarded),
            Err(GeometryError::Limit { limit, .. }) if limit == nodes - 1
        ));
        let mut deep = Expr::symbol("x");
        for _ in 0..160 {
            deep = Expr::apply("g", [deep.clone(), deep]);
        }
        let limit = LIMITS.with_max_scalar_nodes(deep.node_count());
        assert_eq!(limit.normalize(deep.clone()).unwrap(), deep);
    }

    #[test]
    fn large_exponents_preserve_denominator_holes() {
        let x = Expr::symbol("x");
        let denominator = Expr::add([Expr::pow(x, 257).unwrap(), Expr::integer(1)]);
        let inverse = Expr::pow(denominator, -1).unwrap();
        let result = normalize(inverse.clone()).unwrap();
        assert_eq!(result.without_conditions(), inverse.without_conditions());
        assert!(!result.domain_conditions().is_empty());
    }

    #[test]
    fn cancelled_scalar_work_stops_before_expansion() {
        let result = Expr::pow(Expr::add([Expr::symbol("x"), Expr::integer(1)]), 1024).unwrap();
        let token = symrs::CancellationToken::new();
        token.cancel();
        let cancelled = symrs::with_cancellation(&token, || normalize(result));
        assert!(matches!(cancelled, Err(GeometryError::Cancelled(_))));
    }
}
