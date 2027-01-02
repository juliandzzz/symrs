use num_traits::Zero;

use crate::DomainCondition;

use super::determining::{point_derivative, second_residual};
use super::*;

/// A local point chart `(x,y) ↔ (r,s)` intended to straighten a generator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CanonicalCoordinates {
    variables: [Symbol; 2],
    forward: [Expr; 2],
    inverse: [Expr; 2],
}

impl CanonicalCoordinates {
    /// Supplies `(r,s)`, `[r(x,y), s(x,y)]`, and `[x(r,s), y(r,s)]`.
    /// The reduction certifies externally supplied coordinates and inverse.
    pub fn new(variables: [Symbol; 2], forward: [Expr; 2], inverse: [Expr; 2]) -> Self {
        Self {
            variables,
            forward,
            inverse,
        }
    }

    /// Names `(r,s)` of the canonical coordinates.
    pub fn variables(&self) -> [&Symbol; 2] {
        self.variables.each_ref()
    }

    /// `[r(x,y), s(x,y)]` as expressions in the original coordinates.
    pub fn forward(&self) -> [&Expr; 2] {
        self.forward.each_ref()
    }

    /// `[x(r,s), y(r,s)]` for reconstruction on the chosen chart.
    pub fn inverse(&self) -> [&Expr; 2] {
        self.inverse.each_ref()
    }
}

/// The first-order equation `dv/dr = rhs(r,v)` and reconstruction `ds/dr = v`.
#[derive(Clone, Debug)]
pub struct LieReduction {
    coordinates: CanonicalCoordinates,
    velocity: Symbol,
    right_hand_side: Expr,
    domain_conditions: Vec<DomainCondition>,
}

impl LieReduction {
    /// The certified local point chart.
    pub fn coordinates(&self) -> &CanonicalCoordinates {
        &self.coordinates
    }

    /// Name of the new dependent variable `v = ds/dr`.
    pub fn velocity(&self) -> &Symbol {
        &self.velocity
    }

    /// The value of `dv/dr`; also apply [`Self::domain_conditions`] to the chart.
    pub fn right_hand_side(&self) -> &Expr {
        &self.right_hand_side
    }

    /// Local chart guards in `(r,s,v)` and any constant parameters. They can
    /// depend on `s` even when the equation for `v` does not.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }
}

/// Reduces `y″ = rhs(x,y,p)` by a verified point generator with `p = y′`.
///
/// Without a supplied chart, a nonzero constant translation is straightened
/// automatically. General generators require a supplied local inverse. The
/// result applies where the chart is smooth and invertible and `dr/dx ≠ 0`.
/// The method does not solve the reduced equation or its reconstruction.
///
/// # Errors
/// Returns an error for invalid symbols, missing chart data, unsupported
/// symbolic operations, or an identity that cannot be certified.
pub fn reduce_second_order_lie(
    rhs: &Expr,
    x: &Symbol,
    y: &Symbol,
    p: &Symbol,
    symmetry: &PointSymmetry,
    coordinates: Option<&CanonicalCoordinates>,
) -> Result<LieReduction, LieOdeError> {
    validate_symbols(&[x, y, p])?;
    let generator_symbols: BTreeSet<_> = [&symmetry.xi, &symmetry.eta]
        .into_iter()
        .flat_map(Expr::free_symbols_iter)
        .cloned()
        .collect();
    if generator_symbols.contains(p) {
        return Err(LieOdeError::JetDependentInfinitesimal);
    }
    let mut used = free_symbols(rhs);
    used.extend(generator_symbols);
    used.extend([x.clone(), y.clone(), p.clone()]);

    let residual = certify_equal(
        second_residual(symmetry, rhs, x, y, p)?,
        Expr::integer(0),
        "second prolongation",
    )?;
    let mut conditions = residual.domain_conditions().to_vec();
    let chart = if let Some(chart) = coordinates {
        conditions.extend(certify_chart(chart, [x, y, p], symmetry, &used)?);
        used.extend(
            chart
                .forward
                .iter()
                .chain(&chart.inverse)
                .flat_map(Expr::free_symbols_iter)
                .cloned(),
        );
        used.extend(chart.variables.iter().cloned());
        chart.clone()
    } else {
        translation_chart(x, y, symmetry, &mut used)?.ok_or(LieOdeError::CoordinatesRequired)?
    };
    let velocity = fresh_chart_coordinate(&mut used, "v");
    let reduced = reduce_in_chart(rhs, [x, y, p], &chart, &velocity, conditions)?;
    Ok(LieReduction {
        coordinates: chart,
        velocity,
        right_hand_side: reduced.without_conditions(),
        domain_conditions: reduced.domain_conditions().to_vec(),
    })
}

fn certify_chart(
    chart: &CanonicalCoordinates,
    [x, y, p]: [&Symbol; 3],
    generator: &PointSymmetry,
    used: &BTreeSet<Symbol>,
) -> Result<Vec<DomainCondition>, LieOdeError> {
    let [r, s] = chart.variables();
    let original = chart
        .forward
        .iter()
        .flat_map(Expr::free_symbols_iter)
        .cloned()
        .collect::<BTreeSet<_>>();
    let inverse = chart
        .inverse
        .iter()
        .flat_map(Expr::free_symbols_iter)
        .cloned()
        .collect::<BTreeSet<_>>();
    if r == s
        || used.contains(r)
        || used.contains(s)
        || [r, s, p].into_iter().any(|name| original.contains(name))
        || [x, y, p].into_iter().any(|name| inverse.contains(name))
    {
        return Err(LieOdeError::InvalidSymbols);
    }

    let v_r = certify_equal(
        point_derivative(generator, &chart.forward[0], x, y)?,
        Expr::integer(0),
        "V(r) = 0",
    )?;
    let v_s = certify_equal(
        point_derivative(generator, &chart.forward[1], x, y)?,
        Expr::integer(1),
        "V(s) = 1",
    )?;
    let mut conditions = v_r
        .domain_conditions()
        .iter()
        .chain(v_s.domain_conditions())
        .cloned()
        .collect::<Vec<_>>();
    for (inverse_coordinate, original_symbol) in chart.inverse.iter().zip([x, y]) {
        let restored = replace(inverse_coordinate, [r, s], chart.forward())?;
        // One inverse composition suffices on the nonzero-Jacobian patch.
        let restored = certify_equal(restored, sym(original_symbol), "inverse point chart")?;
        conditions.extend(restored.domain_conditions().iter().cloned());
    }
    Ok(conditions)
}

fn reduce_in_chart(
    rhs: &Expr,
    [x, y, p]: [&Symbol; 3],
    chart: &CanonicalCoordinates,
    velocity: &Symbol,
    conditions: Vec<DomainCondition>,
) -> Result<Expr, LieOdeError> {
    let [r, s] = chart.forward();
    let [r_x, r_y, s_x, s_y] = [
        differentiate(r, x)?,
        differentiate(r, y)?,
        differentiate(s, x)?,
        differentiate(s, y)?,
    ];
    let jacobian = normal_value(difference(
        Expr::mul([r_x.clone(), s_y.clone()]),
        Expr::mul([r_y.clone(), s_x.clone()]),
    ))?;
    let p_expr = sym(p);
    let dr = Expr::add([r_x.clone(), Expr::mul([p_expr.clone(), r_y.clone()])]);
    let ds = Expr::add([s_x.clone(), Expr::mul([p_expr.clone(), s_y.clone()])]);
    let total = |value: &Expr| {
        derivative(
            value,
            [(Expr::integer(1), x), (p_expr.clone(), y), (rhs.clone(), p)],
        )
    };
    // v = Ds/Dr, so dv/dr = (D(Ds) Dr - Ds D(Dr))/(Dr)^3.
    let numerator = difference(
        Expr::mul([total(&ds)?, dr.clone()]),
        Expr::mul([ds, total(&dr)?]),
    );
    let in_jet = quotient(numerator, Expr::pow(dr, 3)?)?
        .with_conditions(
            conditions
                .into_iter()
                .chain(rhs.domain_conditions().iter().cloned()),
        )
        .with_domain_condition(DomainCondition::NonZero(jacobian));
    let v = sym(velocity);
    let slope = quotient(
        difference(s_x, Expr::mul([v.clone(), r_x])),
        difference(Expr::mul([v, r_y]), s_y),
    )?;
    let in_chart = replace(&replace(&in_jet, [p], [&slope])?, [x, y], chart.inverse())?
        .with_conditions(
            chart
                .inverse
                .iter()
                .flat_map(|expr| expr.domain_conditions().iter().cloned()),
        );
    let reduced = normal_value(in_chart)?;
    if reduced
        .without_conditions()
        .contains_symbol(&chart.variables[1])
    {
        return Err(LieOdeError::VerificationFailed(
            "independence of the reduced RHS from s",
        ));
    }
    Ok(reduced)
}

fn fresh_chart_coordinate(used: &mut BTreeSet<Symbol>, stem: &str) -> Symbol {
    for index in 0.. {
        let symbol = Symbol::new(format!("__lie_{stem}{index}"));
        if used.insert(symbol.clone()) {
            return symbol;
        }
    }
    unreachable!("an expression contains finitely many symbols")
}

pub(super) fn translation_chart(
    x: &Symbol,
    y: &Symbol,
    generator: &PointSymmetry,
    used: &mut BTreeSet<Symbol>,
) -> Result<Option<CanonicalCoordinates>, ExprError> {
    let (Some(xi), Some(eta)) = (generator.xi.as_rational(), generator.eta.as_rational()) else {
        return Ok(None);
    };
    if xi.is_zero() && eta.is_zero() {
        return Ok(None);
    }
    let variables = [
        fresh_chart_coordinate(used, "r"),
        fresh_chart_coordinate(used, "s"),
    ];
    let [r, s] = variables.each_ref().map(sym);
    let [x, y] = [sym(x), sym(y)];
    let (forward, inverse) = if xi.is_zero() {
        (
            [x, quotient(y, generator.eta.clone())?],
            [r, Expr::mul([s, generator.eta.clone()])],
        )
    } else {
        let ratio = Expr::from_normalized_rational(eta / xi);
        (
            [
                difference(y, Expr::mul([ratio, x.clone()])),
                quotient(x, generator.xi.clone())?,
            ],
            [
                Expr::mul([generator.xi.clone(), s.clone()]),
                Expr::add([r, Expr::mul([generator.eta.clone(), s])]),
            ],
        )
    };
    Ok(Some(CanonicalCoordinates::new(variables, forward, inverse)))
}
