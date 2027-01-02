//! Planar neural models, nullcline equations and local fast dynamics.

use symrs::math::DifferentiationError;
use symrs::{Expr, ExprError, Symbol, differentiate, exp};
use symrs_control::hopf::{HopfDerivatives, HopfError, HopfResult};
use thiserror::Error;

use super::{ratio, square};

/// An exact two-dimensional vector field and its ordered state variables.
#[derive(Clone, Debug)]
pub struct PlanarSystem {
    states: [Symbol; 2],
    field: [Expr; 2],
}

/// Which state evolves on the fast time scale with the other state frozen.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FastState {
    /// First state of the model.
    First,
    /// Second state of the model.
    Second,
}

/// A scalar fast layer: the zero set of the residual is the critical manifold.
#[derive(Clone, Debug)]
pub struct FastCriticalManifold {
    residual: Expr,
    normal_eigenvalue: Expr,
}

/// An exact planar model could not be constructed.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NeuralError {
    /// The ordered state coordinates must represent different variables.
    #[error("planar state variables must be distinct")]
    CoincidentStates,
    /// A model expression was undefined.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl PlanarSystem {
    /// Stores a vector field with its coordinate order. The right-hand sides
    /// may contain symbolic parameters in addition to the two state symbols.
    ///
    /// # Errors
    /// Returns [`NeuralError::CoincidentStates`] if the coordinates coincide.
    pub fn new(states: [Symbol; 2], field: [Expr; 2]) -> Result<Self, NeuralError> {
        if states[0] == states[1] {
            return Err(NeuralError::CoincidentStates);
        }
        Ok(Self { states, field })
    }

    /// Ordered state coordinates.
    #[must_use]
    pub fn states(&self) -> &[Symbol; 2] {
        &self.states
    }

    /// Ordered right-hand sides, whose separate zero sets are the two nullclines.
    #[must_use]
    pub fn nullcline_residuals(&self) -> &[Expr; 2] {
        &self.field
    }

    /// Freezes the other coordinate in the scalar fast layer. This operation
    /// assumes the caller chose the fast state and supplied the vector field
    /// on the fast time scale; it does not introduce a small parameter.
    ///
    /// # Errors
    /// Returns an exact differentiation error for unsupported fast fields.
    pub fn fast_critical_manifold(
        &self,
        fast: FastState,
    ) -> Result<FastCriticalManifold, DifferentiationError> {
        let axis = match fast {
            FastState::First => 0,
            FastState::Second => 1,
        };
        Ok(FastCriticalManifold {
            residual: self.field[axis].clone(),
            normal_eigenvalue: differentiate(&self.field[axis], &self.states[axis])?,
        })
    }

    /// Computes the first Lyapunov coefficient at a candidate Hopf point.
    /// `mode` is the right eigenvector for `+iω`, in `[real, imaginary]` pairs
    /// in state order; its scaling determines the amplitude normalization.
    /// The control backend checks the equilibrium and imaginary pair but does
    /// not certify transversality for a parameterized family.
    ///
    /// # Errors
    /// Propagates control errors, including failure to certify the supplied
    /// mode or specialize the point and derivatives to exact rationals.
    pub fn hopf_coefficient_at(
        &self,
        equilibrium: &[Expr; 2],
        omega: &Expr,
        mode: &[[Expr; 2]; 2],
    ) -> Result<HopfResult, HopfError> {
        HopfDerivatives::new(&self.states, &self.field, equilibrium)?
            .first_lyapunov_coefficient(omega, mode)
    }
}

impl FastCriticalManifold {
    /// The scalar fast vector field, with the slow state held fixed.
    #[must_use]
    pub fn residual(&self) -> &Expr {
        &self.residual
    }

    /// The transverse eigenvalue along the zero set of the residual. Its
    /// negative and positive loci are attracting and repelling, respectively;
    /// a zero eigenvalue alone does not establish a fold.
    #[must_use]
    pub fn normal_eigenvalue(&self) -> &Expr {
        &self.normal_eigenvalue
    }
}

/// FitzHugh–Nagumo in the normalization
/// `v′ = v - v³/3 - w + drive`, `w′ = recovery_rate (v + offset - damping w)`.
///
/// # Errors
/// The two state symbols must differ.
pub fn fitzhugh_nagumo(
    states: [Symbol; 2],
    drive: &Expr,
    offset: &Expr,
    damping: &Expr,
    recovery_rate: &Expr,
) -> Result<PlanarSystem, NeuralError> {
    let [v, w] = state_values(&states);
    let cubic = Expr::rational(1, 3).expect("fixed nonzero denominator") * square(&v) * &v;
    let recovery = recovery_rate * (&v + offset - damping * &w);
    PlanarSystem::new(states, [v - cubic - w + drive, recovery])
}

/// A current term `conductance * gate * (voltage - reversal)`.
#[derive(Clone, Debug)]
pub struct Conductance {
    /// Maximal conductance.
    pub conductance: Expr,
    /// Reversal potential.
    pub reversal: Expr,
}

/// Input and passive terms common to planar conductance-based models.
#[derive(Clone, Debug)]
pub struct Membrane {
    /// Applied current.
    pub drive: Expr,
    /// Membrane capacitance.
    pub capacitance: Expr,
    /// Ungated leak channel.
    pub leak: Conductance,
}

/// Parameters of the two-variable Morris–Lecar normalization.
#[derive(Clone, Debug)]
pub struct MorrisLecar {
    /// Membrane and leak terms.
    pub membrane: Membrane,
    /// Fast inward channel.
    pub inward: Conductance,
    /// Delayed outward channel.
    pub outward: Conductance,
    /// Inward activation midpoint `V1`.
    pub inward_midpoint: Expr,
    /// Inward activation width `V2`.
    pub inward_width: Expr,
    /// Outward activation midpoint `V3`.
    pub outward_midpoint: Expr,
    /// Outward activation width `V4`.
    pub outward_width: Expr,
    /// Recovery prefactor `φ`.
    pub recovery_rate: Expr,
}

impl MorrisLecar {
    /// Constructs the `(V,w)` Morris–Lecar field with logistic-in-tanh gates
    /// and rate `φ cosh((V-V3)/(2 V4))`.
    ///
    /// # Errors
    /// Returns an error for duplicate states or a zero capacitance or gate width.
    pub fn system(&self, states: [Symbol; 2]) -> Result<PlanarSystem, NeuralError> {
        let [v, w] = state_values(&states);
        let m_arg = ratio(&v - &self.inward_midpoint, self.inward_width.clone())?;
        let w_arg = ratio(&v - &self.outward_midpoint, self.outward_width.clone())?;
        let inward = self.inward.current(&v, gate(&m_arg));
        let outward = self.outward.current(&v, w.clone());
        let rate = &self.recovery_rate * Expr::apply("cosh", [half() * &w_arg]);
        let recovery = rate * (gate(&w_arg) - w);
        PlanarSystem::new(
            states,
            [self.membrane.voltage_rate(&v, inward, outward)?, recovery],
        )
    }
}

/// One population in a two-population Wilson–Cowan model.
#[derive(Clone, Debug)]
pub struct WilsonCowanPopulation {
    /// Positive relaxation time `τ`.
    pub time_constant: Expr,
    /// Refractory factor `r` in the available fraction `1-r x`.
    pub refractory: Expr,
    /// Excitatory coupling `c_E`.
    pub excitatory_gain: Expr,
    /// Inhibitory coupling magnitude `c_I`.
    pub inhibitory_gain: Expr,
    /// External drive `P`.
    pub drive: Expr,
    /// Logistic slope `a`.
    pub slope: Expr,
    /// Logistic midpoint `θ`.
    pub threshold: Expr,
}

/// Wilson–Cowan with ordered states `(E,I)` and unshifted logistic response
/// `S(u) = 1/(1+exp(-a(u-θ)))`. Each equation has the form
/// `τ x′ = -x + (1-r x) S(c_E E-c_I I+P)`.
///
/// # Errors
/// Returns an error for duplicate states or a zero relaxation time.
pub fn wilson_cowan(
    states: [Symbol; 2],
    excitatory: &WilsonCowanPopulation,
    inhibitory: &WilsonCowanPopulation,
) -> Result<PlanarSystem, NeuralError> {
    let [e, i] = state_values(&states);
    PlanarSystem::new(
        states,
        [excitatory.rate(&e, &i, &e)?, inhibitory.rate(&e, &i, &i)?],
    )
}

/// Reduced Hodgkin–Huxley model with instantaneous inward activation and
/// affine inward inactivation `h = inactivation_offset - inactivation_slope n`.
#[derive(Clone, Debug)]
pub struct ReducedHodgkinHuxley {
    /// Membrane and leak terms.
    pub membrane: Membrane,
    /// Inward channel with gate `m_inf(V)^3 h`.
    pub inward: Conductance,
    /// Outward channel with gate `n^4`.
    pub outward: Conductance,
    /// The supplied steady activation function `m_inf(V)`.
    pub inward_activation: Expr,
    /// Constant term in `h`.
    pub inactivation_offset: Expr,
    /// Coefficient of `-n` in `h`.
    pub inactivation_slope: Expr,
    /// The supplied `n` opening rate `α_n(V)`.
    pub outward_opening: Expr,
    /// The supplied `n` closing rate `β_n(V)`.
    pub outward_closing: Expr,
}

impl ReducedHodgkinHuxley {
    /// Constructs the `(V,n)` field, with `n′ = α_n(V)(1-n) - β_n(V)n`.
    /// The supplied activation and rate expressions use the first state symbol
    /// as voltage; no specific kinetic functions or parameterization are assumed.
    ///
    /// # Errors
    /// Returns an error for duplicate states or zero capacitance.
    pub fn system(&self, states: [Symbol; 2]) -> Result<PlanarSystem, NeuralError> {
        let [v, n] = state_values(&states);
        let h = &self.inactivation_offset - &self.inactivation_slope * &n;
        let m_cubed = square(&self.inward_activation) * &self.inward_activation;
        let inward = self.inward.current(&v, m_cubed * h);
        let outward = self.outward.current(&v, square(&square(&n)));
        let n_rate = &self.outward_opening * (Expr::integer(1) - &n) - &self.outward_closing * &n;
        PlanarSystem::new(
            states,
            [self.membrane.voltage_rate(&v, inward, outward)?, n_rate],
        )
    }
}

fn state_values(states: &[Symbol; 2]) -> [Expr; 2] {
    states.each_ref().map(|symbol| Expr::symbol(symbol.name()))
}

fn half() -> Expr {
    Expr::rational(1, 2).expect("fixed nonzero denominator")
}

fn gate(argument: &Expr) -> Expr {
    half() * (Expr::integer(1) + Expr::apply("tanh", [argument.clone()]))
}

impl Conductance {
    fn current(&self, voltage: &Expr, gate: Expr) -> Expr {
        &self.conductance * gate * (voltage - &self.reversal)
    }
}

impl Membrane {
    fn voltage_rate(&self, voltage: &Expr, inward: Expr, outward: Expr) -> Result<Expr, ExprError> {
        let leak = self.leak.current(voltage, Expr::integer(1));
        ratio(
            &self.drive - leak - inward - outward,
            self.capacitance.clone(),
        )
    }
}

impl WilsonCowanPopulation {
    fn rate(&self, e: &Expr, i: &Expr, own: &Expr) -> Result<Expr, ExprError> {
        let input =
            &self.excitatory_gain * e - &self.inhibitory_gain * i + &self.drive - &self.threshold;
        let available = Expr::integer(1) - &self.refractory * own;
        let recruited = ratio(available, Expr::integer(1) + exp(-(&self.slope * input)))?;
        ratio(recruited - own, self.time_constant.clone())
    }
}
