//! Diffusion model validation, quadratic covariance, and convention conversion.

use std::collections::BTreeSet;

use symrs::{
    DomainCondition, Expr, ExprView, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, Symbol,
    SymbolicExprMatrix, SymbolicMatrixError,
};

use super::calculus::{SdeError, check_expression, checked_simplify, partial};
use super::moments::{MomentError, MomentSystem};
use super::operators::{SdePde, SpatialOperator};

const MAX_DIMENSION: usize = 16;

/// Stochastic integration convention of the supplied drift.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdeConvention {
    Ito,
    Stratonovich,
}

/// A diffusion with mutually independent standard Brownian drivers (one per column).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SdeSystem {
    states: Vec<Symbol>,
    time: Symbol,
    convention: SdeConvention,
    drift: Vec<Expr>,
    diffusion: SymbolicExprMatrix,
}

impl SdeSystem {
    /// Constructs a diffusion. State order determines both the drift and diffusion-row order.
    /// A zero-column diffusion represents deterministic dynamics.
    pub fn new(
        states: Vec<Symbol>,
        time: Symbol,
        convention: SdeConvention,
        drift: Vec<Expr>,
        diffusion: SymbolicExprMatrix,
    ) -> Result<Self, SdeError> {
        let n = states.len();
        let (rows, drivers) = diffusion.shape();
        if n > MAX_DIMENSION || drivers > MAX_DIMENSION {
            return Err(SdeError::Limit {
                resource: "dimension",
                limit: MAX_DIMENSION,
            });
        }
        if n == 0 || states.contains(&time) || states.iter().collect::<BTreeSet<_>>().len() != n {
            return Err(SdeError::InvalidCoordinates);
        }
        if drift.len() != n || rows != n {
            return Err(SdeError::Shape {
                states: n,
                drift: drift.len(),
                rows,
            });
        }
        for expression in drift
            .iter()
            .chain(diffusion.iter_stored().map(|(_, _, v)| v))
        {
            check_expression(expression)?;
        }
        Ok(Self {
            states,
            time,
            convention,
            drift,
            diffusion,
        })
    }

    /// Constructs a scalar diffusion driven by one standard Brownian motion.
    pub fn scalar(
        state: Symbol,
        time: Symbol,
        convention: SdeConvention,
        drift: Expr,
        diffusion: Expr,
    ) -> Result<Self, SdeError> {
        Self::new(
            vec![state],
            time,
            convention,
            vec![drift],
            SymbolicExprMatrix::from_rows(vec![vec![diffusion]])?,
        )
    }

    /// State coordinates in the order of drift and diffusion rows.
    pub fn states(&self) -> &[Symbol] {
        &self.states
    }

    /// Independent time coordinate.
    pub fn time(&self) -> &Symbol {
        &self.time
    }

    /// Stochastic integration convention of the stored drift and diffusion.
    pub fn convention(&self) -> SdeConvention {
        self.convention
    }

    /// Brownian coefficients in state-row and independent-driver column order.
    pub fn diffusion(&self) -> &SymbolicExprMatrix {
        &self.diffusion
    }

    /// Coefficients of `dt` in the current convention, in state order.
    pub fn drift(&self) -> &[Expr] {
        &self.drift
    }

    /// Converts the drift, leaving all Brownian coefficients unchanged.
    pub fn in_convention(&self, convention: SdeConvention) -> Result<Self, SdeError> {
        if self.convention == convention {
            return Ok(self.clone());
        }
        let factor = Expr::rational(
            if convention == SdeConvention::Ito {
                1
            } else {
                -1
            },
            2,
        )
        .expect("nonzero constant denominator");
        let mut terms: Vec<_> = self
            .drift
            .iter()
            .cloned()
            .map(|drift| vec![drift])
            .collect();
        for (i, k, sigma_ik) in self.diffusion.iter_stored() {
            for (j, state) in self.states.iter().enumerate() {
                if let Some(sigma_jk) = self.diffusion.get(j, k) {
                    terms[i].push(Expr::mul([
                        factor.clone(),
                        sigma_jk.clone(),
                        partial(sigma_ik, state)?,
                    ]));
                }
            }
        }
        let drift = terms
            .into_iter()
            .map(|terms| {
                checked_simplify(
                    Expr::add(terms)
                        .with_conditions(self.diffusion.domain_conditions().iter().cloned()),
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            convention,
            drift,
            ..self.clone()
        })
    }

    /// The instantaneous quadratic covariance `σ σᵀ`.
    pub fn covariance(&self) -> Result<SymbolicExprMatrix, SdeError> {
        let diffusion = self.diffusion.try_map_entries(|entry| {
            let guards = entry.subexprs().filter_map(|node| match node.view() {
                ExprView::Function {
                    function,
                    args: [argument],
                } if matches!(function.name(), "sqrt" | "Sqrt") => {
                    Some(DomainCondition::predicate(
                        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                        [argument.clone()],
                    ))
                }
                _ => None,
            });
            Ok(entry.with_conditions(guards))
        })?;
        Ok(diffusion.mul(&diffusion.transpose()?)?)
    }

    /// Derives the bounded Dynkin ODEs for all raw moments up to a total order.
    pub fn moment_odes(&self, order: u32) -> Result<MomentSystem, MomentError> {
        let ito = self.in_convention(SdeConvention::Ito)?;
        MomentSystem::from_ito(
            &ito.states,
            &ito.time,
            &ito.drift,
            &ito.covariance()?,
            order,
        )
    }

    /// Applies Itô's lemma to `f(X,t)` with independent Brownian drivers.
    pub fn ito_lemma(&self, observable: &Expr) -> Result<ItoDifferential, SdeError> {
        let operator = self.spatial_generator()?;
        let gradient = operator.gradient(observable)?;
        let drift = operator.material_derivative(observable, &gradient)?;
        let brownian = self.push_forward_noise(&gradient)?;
        Ok(ItoDifferential { drift, brownian })
    }

    /// Applies the infinitesimal spatial generator, without a time derivative.
    pub fn infinitesimal_generator(&self, observable: &Expr) -> Result<Expr, SdeError> {
        self.spatial_generator()?.apply(observable)
    }

    /// Evaluates the Itô local Laplace (Hamilton–Jacobi / MSRJD) symbol
    /// `a_Ito · p + (1/2) pᵀ (σ σᵀ) p` for a response-momentum vector `p`.
    pub fn local_laplace_symbol(&self, response: &[Expr]) -> Result<Expr, SdeError> {
        let n = self.states.len();
        if response.len() != n {
            return Err(SdeError::ResponseShape {
                expected: n,
                got: response.len(),
            });
        }
        for p in response {
            check_expression(p)?;
        }
        let ito = self.in_convention(SdeConvention::Ito)?;
        let mut terms = Vec::with_capacity(n + ito.diffusion.columns());
        for (drift_i, p_i) in ito.drift.iter().zip(response) {
            terms.push(Expr::mul([drift_i.clone(), p_i.clone()]));
        }
        let half = Expr::rational(1, 2).expect("nonzero constant denominator");
        for driver in 0..ito.diffusion.columns() {
            let mut proj = Vec::new();
            for (row, p_i) in response.iter().enumerate() {
                if let Some(sigma_ik) = ito.diffusion.get(row, driver) {
                    proj.push(Expr::mul([sigma_ik.clone(), p_i.clone()]));
                }
            }
            if !proj.is_empty() {
                let lin = Expr::add(proj);
                terms.push(Expr::mul([half.clone(), lin.clone(), lin]));
            }
        }
        checked_simplify(
            Expr::add(terms).with_conditions(ito.diffusion.domain_conditions().iter().cloned()),
        )
    }

    /// Derives the Kolmogorov backward equation `∂ₜu + Lu = 0` for terminal data.
    pub fn backward_equation(&self) -> Result<SdePde, SdeError> {
        self.feynman_kac(&Expr::integer(0))
    }

    /// Derives the Kolmogorov forward equation `∂ₜp = L* p`.
    pub fn fokker_planck(&self) -> Result<SdePde, SdeError> {
        Ok(SdePde::forward(self.spatial_generator()?))
    }

    /// Derives `∂ₜu + Lu − c u = 0` for a terminal payoff discounted at rate `c(X,t)`.
    pub fn feynman_kac(&self, discount_rate: &Expr) -> Result<SdePde, SdeError> {
        SdePde::backward(self.spatial_generator()?, discount_rate)
    }

    pub(crate) fn dimensions(&self) -> (usize, usize) {
        self.diffusion.shape()
    }

    pub(crate) fn scalar_coordinates(&self) -> Option<[Symbol; 2]> {
        let [state] = self.states.as_slice() else {
            return None;
        };
        (self.diffusion.columns() == 1).then(|| [state.clone(), self.time.clone()])
    }

    pub(crate) fn coordinates(&self) -> impl Iterator<Item = &Symbol> {
        self.states.iter().chain([&self.time])
    }

    pub(crate) fn depends_on_coordinates(&self, expr: &Expr) -> bool {
        expr.free_symbols_iter()
            .any(|symbol| self.coordinates().any(|coordinate| coordinate == symbol))
    }

    pub(crate) fn coefficient_symbols(&self) -> BTreeSet<Symbol> {
        let guards =
            Expr::integer(0).with_conditions(self.diffusion.domain_conditions().iter().cloned());
        self.coordinates()
            .chain(self.drift.iter().flat_map(Expr::free_symbols_iter))
            .chain(
                self.diffusion
                    .iter_stored()
                    .flat_map(|(_, _, v)| v.free_symbols_iter()),
            )
            .chain(guards.free_symbols_iter())
            .cloned()
            .collect()
    }

    pub(crate) fn ito_linearization(
        &self,
    ) -> Result<
        (
            SymbolicExprMatrix,
            SymbolicExprMatrix,
            Vec<SymbolicExprMatrix>,
        ),
        SdeError,
    > {
        let ito = self.in_convention(SdeConvention::Ito)?;
        let drift = ito.state_jacobian(ito.drift.iter().cloned())?;
        let diffusion = (0..ito.diffusion.columns())
            .map(|column| ito.state_jacobian(ito.diffusion_column(column)))
            .collect::<Result<_, _>>()?;
        Ok((ito.diffusion, drift, diffusion))
    }

    pub(crate) fn solve_noise_lift(
        &self,
        tangent: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
        let transpose = self.diffusion.transpose()?;
        let inverse = self.diffusion.mul(&transpose)?.inverse()?;
        transpose.mul(&inverse.mul(tangent)?)
    }

    pub(crate) fn discrete_displacement(&self, dt: &Expr, noise: &[Expr]) -> Vec<Expr> {
        self.drift
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let deterministic = Expr::mul([a.clone(), dt.clone()]);
                let random = noise.iter().enumerate().filter_map(|(j, dw)| {
                    self.diffusion
                        .get(i, j)
                        .map(|b| Expr::mul([b.clone(), dw.clone()]))
                });
                Expr::add(std::iter::once(deterministic).chain(random))
                    .with_conditions(self.diffusion.domain_conditions().iter().cloned())
            })
            .collect()
    }

    pub(crate) fn driver_actions(
        &self,
        driver: usize,
        column: usize,
    ) -> Result<Vec<Expr>, SdeError> {
        self.directional(driver, self.diffusion_column(column))
    }

    pub(crate) fn weak_taylor_terms(
        &self,
    ) -> Result<impl Iterator<Item = (Expr, Expr, Expr)>, SdeError> {
        let diffusion = self.diffusion_column(0);
        let generator = self.spatial_generator()?;
        let first = self.directional(0, diffusion.clone())?;
        let mixed = self
            .directional(0, self.drift.iter().cloned())?
            .into_iter()
            .zip(diffusion)
            .map(|(la, b)| {
                let gradient = generator.gradient(&b)?;
                Ok(Expr::add([
                    la,
                    generator.material_derivative(&b, &gradient)?,
                ]))
            })
            .collect::<Result<Vec<_>, SdeError>>()?;
        let last = self
            .drift
            .iter()
            .map(|a| {
                let gradient = generator.gradient(a)?;
                generator.material_derivative(a, &gradient)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(first
            .into_iter()
            .zip(mixed)
            .zip(last)
            .map(|((a, b), c)| (a, b, c)))
    }

    fn state_jacobian(
        &self,
        coefficients: impl IntoIterator<Item = Expr>,
    ) -> Result<SymbolicExprMatrix, SdeError> {
        let rows = coefficients
            .into_iter()
            .map(|value| {
                self.states
                    .iter()
                    .map(|state| partial(&value, state))
                    .collect::<Result<_, _>>()
            })
            .collect::<Result<_, _>>()?;
        Ok(SymbolicExprMatrix::from_rows(rows)?)
    }

    fn diffusion_column(&self, column: usize) -> impl Iterator<Item = Expr> + Clone + '_ {
        (0..self.states.len()).map(move |row| {
            self.diffusion
                .get(row, column)
                .cloned()
                .unwrap_or_else(|| Expr::integer(0))
                .with_conditions(self.diffusion.domain_conditions().iter().cloned())
        })
    }

    fn directional(
        &self,
        driver: usize,
        coefficients: impl IntoIterator<Item = Expr>,
    ) -> Result<Vec<Expr>, SdeError> {
        coefficients
            .into_iter()
            .map(|value| {
                self.states
                    .iter()
                    .zip(self.diffusion_column(driver))
                    .map(|(state, coefficient)| {
                        Ok(Expr::mul([partial(&value, state)?, coefficient]))
                    })
                    .sum()
            })
            .collect()
    }

    fn spatial_generator(&self) -> Result<SpatialOperator, SdeError> {
        let ito = self.in_convention(SdeConvention::Ito)?;
        let covariance = ito.covariance()?;
        Ok(SpatialOperator::new(
            ito.states, ito.time, ito.drift, covariance,
        ))
    }

    fn push_forward_noise(&self, gradient: &[Expr]) -> Result<Vec<Expr>, SdeError> {
        let mut terms = vec![Vec::new(); self.diffusion.columns()];
        for (i, k, value) in self.diffusion.iter_stored() {
            terms[k].push(Expr::mul([gradient[i].clone(), value.clone()]));
        }
        terms
            .into_iter()
            .map(|terms| {
                checked_simplify(
                    Expr::add(terms)
                        .with_conditions(self.diffusion.domain_conditions().iter().cloned()),
                )
            })
            .collect()
    }
}

/// The coefficients of the differential of a scalar observable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ItoDifferential {
    drift: Expr,
    brownian: Vec<Expr>,
}

impl ItoDifferential {
    /// Coefficient of `dt`, including both the time derivative and the Itô correction.
    pub fn drift(&self) -> &Expr {
        &self.drift
    }

    /// Brownian coefficients in the original driver order.
    pub fn brownian_coefficients(&self) -> &[Expr] {
        &self.brownian
    }
}

/// Applies Itô's lemma to `f(X,t)` with independent Brownian drivers.
pub fn ito_lemma(system: &SdeSystem, observable: &Expr) -> Result<ItoDifferential, SdeError> {
    system.ito_lemma(observable)
}

/// Applies the infinitesimal spatial generator, without a time derivative.
pub fn infinitesimal_generator(system: &SdeSystem, observable: &Expr) -> Result<Expr, SdeError> {
    system.infinitesimal_generator(observable)
}

/// Derives the Kolmogorov backward equation `∂ₜu + Lu = 0` for terminal data.
pub fn backward_equation(system: &SdeSystem) -> Result<SdePde, SdeError> {
    system.backward_equation()
}

/// Derives the Kolmogorov forward equation `∂ₜp = L* p`.
pub fn fokker_planck(system: &SdeSystem) -> Result<SdePde, SdeError> {
    system.fokker_planck()
}

/// Derives `∂ₜu + Lu − c u = 0` for a terminal payoff discounted at rate `c(X,t)`.
pub fn feynman_kac(system: &SdeSystem, discount_rate: &Expr) -> Result<SdePde, SdeError> {
    system.feynman_kac(discount_rate)
}
