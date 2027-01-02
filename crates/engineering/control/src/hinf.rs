//! Exact continuous-time H-infinity state feedback and strict bounded-real certificates.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::SymbolicMatrixError;
use symrs::real_geometry::{
    CadLimits,
    formula::{RealFormula, RelationOp},
};
use symrs::{Expr, RationalFunction, Symbol, SymbolicExprMatrix};
use thiserror::Error;

use super::ControlError;
use super::exact::{
    conjunction, domain_formula, field, field_relation, fresh_symbol, matrix_symbols, scaled_matrix,
};
use super::riccati::{
    StableFactor, characteristic_coefficients, hamiltonian, riccati_region, weight_region,
};

/// An exact Riccati matrix and the state feedback `u = -Kx`.
/// A family candidate is valid only on its certified attenuation region.
#[derive(Clone, Debug)]
pub struct HinfSolution {
    p: SymbolicExprMatrix,
    gain: SymbolicExprMatrix,
}

impl HinfSolution {
    /// The positive semidefinite stabilizing solution of the game Riccati equation.
    pub fn riccati_matrix(&self) -> &SymbolicExprMatrix {
        &self.p
    }

    /// The feedback matrix `K = B_control^T P`.
    pub fn feedback_gain(&self) -> &SymbolicExprMatrix {
        &self.gain
    }
}

/// A conditional one- or two-state H-infinity solution in exact radicals.
#[derive(Clone, Debug)]
pub struct HinfFamily {
    root: StableFactor,
    lifted: HinfSolution,
    certificate: RealFormula,
}

impl HinfFamily {
    /// Exact radical formulas. They guarantee strict attenuation only on
    /// the region returned by [`Self::attenuation_region`].
    ///
    /// # Errors
    /// Returns an error if exact symbolic substitution exceeds algebraic limits.
    pub fn candidate(&self) -> Result<HinfSolution, HinfError> {
        let (p, gain) = self
            .root
            .substitute_radical(&self.lifted.p, &self.lifted.gain)?;
        Ok(HinfSolution { p, gain })
    }

    /// Eliminates the algebraic variable selecting the stabilizing factor.
    /// The resulting real formula depends only on the original parameters.
    ///
    /// # Errors
    /// Returns an error if exact quantifier elimination exceeds `limits`.
    /// The lifted graph can exceed the default elimination dimension; callers
    /// can set an explicit budget via [`CadLimits::with_elimination_limits`].
    pub fn attenuation_region(&self, limits: CadLimits) -> Result<RealFormula, HinfError> {
        Ok(self.root.eliminate_from(&self.certificate, limits)?)
    }
}

/// An exact Hamiltonian for the normalized H-infinity game.
#[derive(Clone, Debug)]
pub struct HinfHamiltonian {
    matrix: SymbolicExprMatrix,
    coefficients: Vec<RationalFunction>,
}

impl HinfHamiltonian {
    /// The block matrix `[A, -G; -Q, -Aᵀ]` with `G` as in [`hinf_hamiltonian`].
    pub fn matrix(&self) -> &SymbolicExprMatrix {
        &self.matrix
    }

    /// Tests exactly for any imaginary-axis eigenvalue, including zero.
    /// Absence of such eigenvalues alone does not certify attenuation.
    pub fn has_imaginary_axis_eigenvalue(&self) -> bool {
        has_imaginary_axis_root(&self.coefficients)
    }
}

/// Errors from exact H-infinity or bounded-real certification.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HinfError {
    #[error("exact H-infinity and bounded-real Riccati solvers support one or two states, got {0}")]
    UnsupportedOrder(usize),
    #[error("{0} must have specialized exact rational entries")]
    NonRationalInput(&'static str),
    #[error("gamma must be positive and exact rational after specialization")]
    InvalidGamma,
    #[error("the input domain conditions on {0} do not hold")]
    OutsideInputDomain(&'static str),
    #[error("Q must be symmetric and positive semidefinite")]
    InvalidStateWeight,
    #[error("the Hamiltonian has an eigenvalue on the imaginary axis")]
    ImaginaryAxis,
    #[error("no positive semidefinite stabilizing Riccati graph satisfies the exact certificate")]
    NoStabilizingSolution,
    #[error(transparent)]
    Control(#[from] ControlError),
}

/// Constructs `[A, -G; -Q, -Aᵀ]` for the normalized state-feedback problem,
/// with `G = B_control B_controlᵀ - gamma⁻² B_disturbance B_disturbanceᵀ`.
/// An axis eigenvalue does not prevent construction; query it on the result.
/// For a fixed realization, use a control input matrix with zero columns.
///
/// # Errors
/// Requires one or two states, compatible shapes, a symmetric PSD `Q`,
/// specialized rational entries and positive rational `gamma`, and valid input
/// domains. Exact algebra may also reach its resource limits.
pub fn hinf_hamiltonian(
    a: &SymbolicExprMatrix,
    b_control: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    gamma: &Expr,
) -> Result<HinfHamiltonian, HinfError> {
    let (hamiltonian, _) = build_hamiltonian(a, b_control, b_disturbance, q, gamma)?;
    Ok(hamiltonian)
}

/// Designs state feedback for `x' = Ax + B_control u + B_disturbance w`.
/// The performance output satisfies `||z||² = xᵀQx + uᵀu` (e.g. `z = [Cx; u]`
/// with `Q = CᵀC`); there is no direct disturbance feedthrough. On success,
/// the feedback is internally stabilizing and `||T_w→z||∞ < gamma`.
///
/// Computes the exact stabilizing PSD branch of `AᵀP + PA + Q - PGP = 0`,
/// with `G = B_control B_controlᵀ - gamma⁻² B_disturbance B_disturbanceᵀ`.
/// Tests the Hamiltonian for imaginary-axis eigenvalues, then certifies the
/// zero residual, symmetric PSD branch and Hurwitz game matrix `A - GP`.
///
/// For the nominal closed-loop `F = A - B_control K`, the equation gives
/// `FᵀP + PF = -Q - KᵀK - gamma⁻² P B_disturbance B_disturbanceᵀ P`.
/// A nonstable mode of `F` would therefore have `B_disturbanceᵀ P x = 0`
/// and be a nonstable mode of the game matrix, which is impossible. The
/// strict bounded-real Riccati criterion now gives the claimed attenuation.
///
/// # Errors
/// Returns an error for anything outside the specialized rational one- or
/// two-state problem, malformed dimensions, invalid domains/weights/gamma,
/// an imaginary-axis eigenvalue or the absence of a certified stabilizing PSD
/// graph. Exact algebra may also reach its resource limits.
pub fn solve_hinf(
    a: &SymbolicExprMatrix,
    b_control: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    gamma: &Expr,
) -> Result<HinfSolution, HinfError> {
    let (h, g) = build_hamiltonian(a, b_control, b_disturbance, q, gamma)?;
    if h.has_imaginary_axis_eigenvalue() {
        return Err(HinfError::ImaginaryAxis);
    }
    let root = StableFactor::from_coefficients(&h.coefficients, Symbol::new("__hinf_u"))?;
    let family = lift_family(a, b_control, q, &g, h.matrix(), root, RealFormula::True)?;
    let certified = family
        .root
        .certify(&family.certificate)?
        .ok_or(HinfError::NoStabilizingSolution)?;
    Ok(HinfSolution {
        p: certified.materialize(&family.lifted.p)?,
        gain: certified.materialize(&family.lifted.gain)?,
    })
}

/// Certifies strict bounded-real attenuation of a fixed realization
/// `x' = Ax + B_disturbance w`, `z = Cx`, with `Q = CᵀC` and no direct
/// feedthrough. Also accepts any symmetric PSD `Q` (choosing any `C` with
/// this Gram matrix gives the same attenuation). Returns the exact PSD
/// Riccati matrix only when `A` is Hurwitz and `||T_w→z||∞ < gamma`.
///
/// # Errors
/// The same specialized input, stability, and exact-resource limits as
/// [`solve_hinf`] apply. Equality with `gamma` is not certified.
pub fn solve_bounded_real(
    a: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    gamma: &Expr,
) -> Result<SymbolicExprMatrix, HinfError> {
    let b_control = SymbolicExprMatrix::zeros(a.rows(), 0)?;
    Ok(solve_hinf(a, &b_control, b_disturbance, q, gamma)?.p)
}

/// Constructs a conditional H-infinity solution for one or two states,
/// with matrices and `gamma` rational in real parameters. As in [`solve_hinf`],
/// the controller is normalized and there is no direct disturbance feedthrough.
/// For a bounded-real analysis problem, use zero control input columns.
///
/// # Errors
/// Returns an error for unsupported order or scalars, incompatible shapes,
/// identically zero `gamma`, unsupported guards, an identically singular
/// invariant graph, or exhausted exact-algebra limits.
pub fn hinf_family(
    a: &SymbolicExprMatrix,
    b_control: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    gamma: &Expr,
) -> Result<HinfFamily, HinfError> {
    validate_shapes(a, b_control, b_disturbance, q)?;
    let gamma_value = field(gamma)?;
    if gamma_value.is_zero() {
        return Err(HinfError::InvalidGamma);
    }
    let inverse_square = Expr::pow(gamma.clone(), -2).map_err(ControlError::from)?;
    let scale = Expr::mul([Expr::integer(-1), inverse_square]);
    let g = game_weight(b_control, b_disturbance, &scale)?;
    let h = hamiltonian(a, q, &g)?;
    let symbols = [a, b_control, b_disturbance, q]
        .into_iter()
        .flat_map(matrix_symbols)
        .chain(gamma.free_symbols_iter().cloned())
        .collect();
    let variable = fresh_symbol("__hinf_u_", &symbols);
    let root = StableFactor::from_coefficients(&characteristic_coefficients(&h)?, variable)?;
    let source = conjunction([
        domain_formula(gamma.domain_conditions())?,
        field_relation(&gamma_value, RelationOp::Gt)?,
        weight_region(q, RelationOp::Ge)?,
    ]);
    lift_family(a, b_control, q, &g, &h, root, source)
}

fn lift_family(
    a: &SymbolicExprMatrix,
    b_control: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    g: &SymbolicExprMatrix,
    h: &SymbolicExprMatrix,
    root: StableFactor,
    source: RealFormula,
) -> Result<HinfFamily, HinfError> {
    let p = match root.invariant_graph(h) {
        Err(ControlError::Matrix(
            SymbolicMatrixError::Singular
            | SymbolicMatrixError::Underdetermined
            | SymbolicMatrixError::Inconsistent,
        )) => return Err(HinfError::NoStabilizingSolution),
        result => result?,
    };
    // The symmetric Riccati graph triangularizes H with diagonal blocks
    // A−GP and −(A−GP)ᵀ, so a certified graph also excludes axis modes.
    let certificate = conjunction([
        source,
        weight_region(&p, RelationOp::Ge)?,
        riccati_region(a, q, g, &p)?,
    ]);
    let gain = b_control.transpose()?.mul(&p)?;
    Ok(HinfFamily {
        root,
        lifted: HinfSolution { p, gain },
        certificate,
    })
}

fn build_hamiltonian(
    a: &SymbolicExprMatrix,
    b_control: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    gamma: &Expr,
) -> Result<(HinfHamiltonian, SymbolicExprMatrix), HinfError> {
    let gamma = validate_specialized_inputs(a, b_control, b_disturbance, q, gamma)?;
    let inverse_gamma = gamma.recip();
    let scale = Expr::from_normalized_rational(-(&inverse_gamma * &inverse_gamma));
    let g = game_weight(b_control, b_disturbance, &scale)?;
    let matrix = hamiltonian(a, q, &g)?;
    let coefficients = characteristic_coefficients(&matrix)?;
    Ok((
        HinfHamiltonian {
            matrix,
            coefficients,
        },
        g,
    ))
}

fn game_weight(
    b_control: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    disturbance_scale: &Expr,
) -> Result<SymbolicExprMatrix, HinfError> {
    let control = b_control.mul(&b_control.transpose()?)?;
    let disturbance = b_disturbance.mul(&b_disturbance.transpose()?)?;
    Ok(control.add(&scaled_matrix(&disturbance, disturbance_scale)?)?)
}

fn validate_specialized_inputs(
    a: &SymbolicExprMatrix,
    b_control: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    gamma: &Expr,
) -> Result<BigRational, HinfError> {
    validate_shapes(a, b_control, b_disturbance, q)?;
    for (name, matrix) in [
        ("A", a),
        ("B_control", b_control),
        ("B_disturbance", b_disturbance),
        ("Q", q),
    ] {
        if !matrix_symbols(matrix).is_empty() {
            return Err(HinfError::NonRationalInput(name));
        }
        for (_, _, entry) in matrix.iter_stored() {
            specialized(entry, HinfError::NonRationalInput(name))?;
        }
        if !holds(&domain_formula(matrix.domain_conditions())?)? {
            return Err(HinfError::OutsideInputDomain(name));
        }
    }
    if gamma.free_symbols_iter().next().is_some() {
        return Err(HinfError::InvalidGamma);
    }
    let value = specialized(gamma, HinfError::InvalidGamma)?;
    if !value.is_positive() {
        return Err(HinfError::InvalidGamma);
    }
    if !holds(&domain_formula(gamma.domain_conditions())?)? {
        return Err(HinfError::OutsideInputDomain("gamma"));
    }
    if !holds(&weight_region(q, RelationOp::Ge)?)? {
        return Err(HinfError::InvalidStateWeight);
    }
    Ok(value)
}

fn validate_shapes(
    a: &SymbolicExprMatrix,
    b_control: &SymbolicExprMatrix,
    b_disturbance: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
) -> Result<(), HinfError> {
    let order = a.rows();
    if a.columns() != order {
        return Err(ControlError::Shape("A").into());
    }
    if !(1..=2).contains(&order) {
        return Err(HinfError::UnsupportedOrder(order));
    }
    if b_control.rows() != order {
        return Err(ControlError::Shape("B_control").into());
    }
    if b_disturbance.rows() != order {
        return Err(ControlError::Shape("B_disturbance").into());
    }
    if q.shape() != a.shape() {
        return Err(ControlError::Shape("Q").into());
    }
    Ok(())
}

fn specialized(expression: &Expr, unsupported: HinfError) -> Result<BigRational, HinfError> {
    match field(expression) {
        Ok(value) => Ok(value
            .as_rational()
            .expect("free symbols rejected at input boundary")),
        Err(ControlError::UnsupportedScalar) => Err(unsupported),
        Err(error) => Err(error.into()),
    }
}

fn holds(formula: &RealFormula) -> Result<bool, ControlError> {
    Ok(formula.evaluate(&[], CadLimits::default())?)
}

fn has_imaginary_axis_root(coefficients: &[RationalFunction]) -> bool {
    let rational = |coefficient: &RationalFunction| {
        coefficient
            .as_rational()
            .expect("specialized Hamiltonian has rational coefficients")
    };
    // The characteristic is even; at s = iω, use y = ω² ≥ 0.
    match coefficients {
        [_, _, constant] => !rational(constant).is_negative(),
        [_, _, quadratic, _, constant] => {
            // y² − quadratic*y + constant has a nonnegative real root iff
            // it is nonpositive at zero or at its positive vertex.
            let c = rational(constant);
            let b = rational(quadratic);
            !c.is_positive()
                || (b.is_positive() && &b * &b >= c * BigRational::from_integer(4.into()))
        }
        _ => unreachable!("validated state order gives a degree-two or degree-four Hamiltonian"),
    }
}

impl From<SymbolicMatrixError> for HinfError {
    fn from(error: SymbolicMatrixError) -> Self {
        Self::Control(error.into())
    }
}
