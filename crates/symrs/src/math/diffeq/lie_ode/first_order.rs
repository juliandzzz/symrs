use crate::math::cert::FormalPrimitive;
use crate::math::cert::{ObstructionWitness, integrate_formal};

use super::determining::first_residual;
use super::second_order::translation_chart;
use super::*;

/// An implicit first integral `H(x,y) = C` on a regular local chart.
#[derive(Clone, Debug)]
pub struct LieFirstIntegral {
    symmetry: PointSymmetry,
    quadrature: LieQuadrature,
    primitive: Result<Expr, ObstructionWitness>,
}

impl LieFirstIntegral {
    /// The point generator used to construct the first integral.
    pub fn symmetry(&self) -> &PointSymmetry {
        &self.symmetry
    }

    /// Explicit `H`, or the native integration obstruction. An obstruction
    /// leaves the independently certified quadrature available.
    pub fn primitive(&self) -> Result<&Expr, &ObstructionWitness> {
        self.primitive.as_ref()
    }

    /// An exact first integral by quadrature, whether or not a primitive was found.
    pub fn quadrature(&self) -> &LieQuadrature {
        &self.quadrature
    }
}

/// The path integral of a certified closed one-form `A dx + B dy`.
///
/// Choose any fixed base point and path to `(x,y)` in a simply connected
/// open subset on which the coefficients are smooth and their guards hold.
/// The integral is path-independent there; changing the base point changes
/// only the arbitrary constant. Curves on `eta - xi*omega = 0` are not covered.
#[derive(Clone, Debug)]
pub struct LieQuadrature {
    variables: [Symbol; 2],
    coefficients: [Expr; 2],
}

impl LieQuadrature {
    /// The `(x,y)` coordinates of the one-form.
    pub fn variables(&self) -> [&Symbol; 2] {
        self.variables.each_ref()
    }

    /// The guarded coefficients `[A,B] = [-omega*mu, mu]` in that order.
    pub fn coefficients(&self) -> [&Expr; 2] {
        self.coefficients.each_ref()
    }
}

/// Searches for a point symmetry and constructs a local first integral.
///
/// Uses the first transverse generator from the requested exact basis. The
/// quadrature is complete locally even when native symbolic integration
/// cannot express its primitive.
///
/// # Errors
/// Returns an error if search fails, the basis has no transverse generator,
/// or a required identity fails symbolic certification.
pub fn solve_first_order_lie(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    ansatz: &LieAnsatz,
) -> Result<LieFirstIntegral, LieOdeError> {
    for symmetry in first_order_point_symmetries(omega, x, y, ansatz)? {
        let characteristic = characteristic(omega, &symmetry)?;
        if !characteristic.is_zero() {
            return construct_first_integral(omega, x, y, symmetry, characteristic);
        }
    }
    Err(LieOdeError::NoTransverseSymmetry)
}

/// Constructs a first integral after verifying a supplied point generator.
///
/// # Errors
/// Returns an error for invalid symbols, tangency, or an identity the
/// differentiator and exact normalizers cannot certify.
pub fn first_integral_from_symmetry(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    symmetry: &PointSymmetry,
) -> Result<LieFirstIntegral, LieOdeError> {
    validate_symbols(&[x, y])?;
    let residual = certify_equal(
        first_residual(symmetry, omega, x, y)?,
        Expr::integer(0),
        "first prolongation",
    )?;
    let characteristic = characteristic(omega, symmetry)?
        .with_conditions(residual.domain_conditions().iter().cloned());
    if characteristic.is_zero() {
        return Err(LieOdeError::TangentSymmetry);
    }
    construct_first_integral(omega, x, y, symmetry.clone(), characteristic)
}

fn characteristic(omega: &Expr, symmetry: &PointSymmetry) -> Result<Expr, LieOdeError> {
    normal_value(difference(
        symmetry.eta.clone(),
        Expr::mul([symmetry.xi.clone(), omega.clone()]),
    ))
}

fn construct_first_integral(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    symmetry: PointSymmetry,
    characteristic: Expr,
) -> Result<LieFirstIntegral, LieOdeError> {
    let mu = normal_value(Expr::pow(characteristic, -1)?)?;
    let a = normal_value(Expr::mul([Expr::integer(-1), mu.clone(), omega.clone()]))?;
    let ax_y = differentiate(&a, y)?;
    let by_x = differentiate(&mu, x)?;
    let closedness = certify_equal(ax_y, by_x, "closedness of the integrating one-form")?;
    let a = a.with_conditions(closedness.domain_conditions().iter().cloned());
    let b = mu.with_conditions(closedness.domain_conditions().iter().cloned());
    finish_integral(x, y, symmetry, a, b)
}

pub(super) fn from_known_integral(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    h: Expr,
) -> Result<LieFirstIntegral, LieOdeError> {
    let a = normal_value(differentiate(&h, x)?)?;
    let b = normal_value(differentiate(&h, y)?)?;
    if b.is_zero() {
        return Err(LieOdeError::VerificationFailed(
            "nonconstant first integral",
        ));
    }
    let check = certify_equal(
        Expr::add([a.clone(), omega * &b]),
        Expr::integer(0),
        "first integral along the ODE",
    )?;
    let guard = |value: Expr| {
        value.with_conditions(
            check
                .domain_conditions()
                .iter()
                .chain(omega.domain_conditions())
                .cloned(),
        )
    };
    Ok(LieFirstIntegral {
        symmetry: PointSymmetry {
            xi: Expr::integer(0),
            eta: guard(Expr::pow(b.clone(), -1)?),
        },
        quadrature: LieQuadrature {
            variables: [x.clone(), y.clone()],
            coefficients: [guard(a), guard(b)],
        },
        primitive: Ok(guard(h)),
    })
}

/// For a Prelle–Singer multiplier closedness follows from the separately
/// checked polynomial identity `D(log R) + div D = 0`, with `mu = N R`.
pub(super) fn from_integrating_factor(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    mu: Expr,
) -> Result<LieFirstIntegral, LieOdeError> {
    let b = normal_value(mu.with_conditions(omega.domain_conditions().iter().cloned()))?;
    let a = normal_value(Expr::mul([Expr::integer(-1), b.clone(), omega.clone()]))?;
    let symmetry = PointSymmetry {
        xi: Expr::integer(0),
        eta: Expr::pow(b.clone(), -1)?,
    };
    finish_integral(x, y, symmetry, a, b)
}

fn finish_integral(
    x: &Symbol,
    y: &Symbol,
    symmetry: PointSymmetry,
    a: Expr,
    b: Expr,
) -> Result<LieFirstIntegral, LieOdeError> {
    let primitive = explicit_primitive(&a, &b, x, y, &symmetry)?;
    symrs_core::check_cancelled()?;
    let quadrature = LieQuadrature {
        variables: [x.clone(), y.clone()],
        coefficients: [a, b],
    };
    Ok(LieFirstIntegral {
        symmetry,
        quadrature,
        primitive,
    })
}

fn explicit_primitive(
    a: &Expr,
    b: &Expr,
    x: &Symbol,
    y: &Symbol,
    symmetry: &PointSymmetry,
) -> Result<Result<Expr, ObstructionWitness>, LieOdeError> {
    let mut used = [a, b]
        .into_iter()
        .flat_map(Expr::free_symbols_iter)
        .cloned()
        .collect::<BTreeSet<_>>();
    used.extend([x.clone(), y.clone()]);
    let candidate = if let Some(chart) = translation_chart(x, y, symmetry, &mut used)? {
        // In translation coordinates V=∂s, and dH(V)=1. Only the r component
        // of the closed form needs integration; the remaining term is s.
        let [r, _] = chart.variables();
        let [r_forward, s_forward] = chart.forward();
        let [inverse_x, inverse_y] = chart.inverse();
        let radial_component = if symmetry.xi.is_zero() { a } else { b };
        let integrand = normal_value(replace(radial_component, [x, y], [inverse_x, inverse_y])?)?;
        match local_primitive(&integrand, r) {
            Ok(value) => Expr::add([s_forward.clone(), replace(&value, [r], [r_forward])?]),
            Err(obstruction) => return Ok(Err(obstruction)),
        }
    } else {
        let vertical = match local_primitive(b, y) {
            Ok(value) => value,
            Err(obstruction) => return Ok(Err(obstruction)),
        };
        let partial = match differentiate(&vertical, x) {
            Ok(value) => value,
            Err(error) => return Ok(Err(error.into())),
        };
        let horizontal_integrand = normal_value(difference(a.clone(), partial))?;
        match local_primitive(&horizontal_integrand, x) {
            Ok(horizontal) => Expr::add([vertical, horizontal]),
            Err(obstruction) => return Ok(Err(obstruction)),
        }
    };

    // A one-variable certificate (e.g. RootSum) need not admit partial
    // derivatives after pullback. Keep the closed form on a replay miss.
    let mut verified = candidate;
    for (variable, component) in [(x, a), (y, b)] {
        match FormalPrimitive::certify(component, variable, verified) {
            Ok(certificate) => verified = certificate.into_expression(),
            Err(obstruction) => return Ok(Err(obstruction)),
        }
    }
    Ok(Ok(verified))
}

fn local_primitive(expr: &Expr, variable: &Symbol) -> Result<Expr, ObstructionWitness> {
    let expr = expr.without_conditions();
    if !expr.contains_symbol(variable) {
        return Ok(Expr::mul([expr, sym(variable)]));
    }
    integrate_formal(&expr, variable).map(|value| value.into_expression())
}
