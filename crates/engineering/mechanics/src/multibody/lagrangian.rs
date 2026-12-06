//! Generalized-coordinate Euler–Lagrange and Hamiltonian mechanics.
use crate::dae::affine::solve_regular_affine;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::{
    Expr, ExprView, Polynomial, PolynomialUtilityOutcome, Symbol, SymbolicExprMatrix,
    SymbolicMatrixLimits, UniPolynomial, differentiate, polynomial_in_variable,
};

use super::scalar::{
    MechanicsError, MechanicsLimits, check_len, distinct, half, independent, neg, prove_zero,
    replace_symbols, sqrt, square, sub, total_derivative, value,
};

/// The three independent jet symbols for one generalized coordinate.
#[derive(Clone, Debug)]
pub struct GeneralizedCoord {
    q: Symbol,
    q_dot: Symbol,
    q_ddot: Symbol,
}

/// Exact symbolic dynamics for a Lagrangian `L(q, q̇, t)`.
#[derive(Clone, Debug)]
pub struct LagrangianSystem {
    lagrangian: Expr,
    coords: Vec<GeneralizedCoord>,
    time: Symbol,
    limits: MechanicsLimits,
}

/// Certified representation `M(q) q̈ + C(q, q̇) q̇ + g(q)`, using Christoffel symbols.
#[derive(Clone, Debug)]
pub struct ManipulatorEquations {
    speeds: Vec<Symbol>,
    mass: SymbolicExprMatrix,
    coriolis: SymbolicExprMatrix,
    gravity: SymbolicExprMatrix,
}

/// A Legendre-transformed Hamiltonian on the selected momentum inversion branch.
#[derive(Clone, Debug)]
pub struct HamiltonianSystem {
    energy: Expr,
    positions: Vec<Symbol>,
    momenta: Vec<Symbol>,
    limits: MechanicsLimits,
}

impl GeneralizedCoord {
    pub fn new(q: Symbol, q_dot: Symbol, q_ddot: Symbol) -> Self {
        Self { q, q_dot, q_ddot }
    }

    pub(super) fn position_and_velocity(&self) -> (Expr, Expr) {
        (value(&self.q), value(&self.q_dot))
    }

    pub(super) fn symbols(&self) -> [&Symbol; 3] {
        [&self.q, &self.q_dot, &self.q_ddot]
    }
}

impl LagrangianSystem {
    /// Constructs the system using the default symbolic mechanics limits.
    pub fn from_lagrangian(
        lagrangian: Expr,
        coords: Vec<GeneralizedCoord>,
        time: Symbol,
    ) -> Result<Self, MechanicsError> {
        Self::new(lagrangian, coords, time, MechanicsLimits::default())
    }

    pub fn new(
        lagrangian: Expr,
        coords: Vec<GeneralizedCoord>,
        time: Symbol,
        limits: MechanicsLimits,
    ) -> Result<Self, MechanicsError> {
        limits.check_dimension(coords.len())?;
        if coords.is_empty() {
            check_len("generalized coordinates", 1, 0)?;
        }
        limits.check([&lagrangian])?;
        distinct(
            coords
                .iter()
                .flat_map(GeneralizedCoord::symbols)
                .chain([&time]),
        )?;
        independent(
            &lagrangian,
            &coords.iter().map(|coord| coord.q_ddot.clone()).collect(),
        )?;
        Ok(Self {
            lagrangian,
            coords,
            time,
            limits,
        })
    }

    /// The exact Lagrangian in the declared generalized coordinate symbols.
    pub fn lagrangian(&self) -> &Expr {
        &self.lagrangian
    }

    /// Returns required generalized forces, ordered as the coordinate declarations.
    pub fn generalized_efforts(&self) -> Result<Vec<Expr>, MechanicsError> {
        let flow = self.time_flow();
        self.generalized_momenta()?
            .iter()
            .zip(&self.coords)
            .map(|(momentum, coord)| {
                let rate = total_derivative(
                    momentum,
                    &self.time,
                    flow.iter().map(|(symbol, rate)| (*symbol, rate)),
                    self.limits,
                )?;
                let force = sub(rate, differentiate(&self.lagrangian, &coord.q)?);
                self.limits.check([&force])?;
                Ok(force)
            })
            .collect()
    }

    /// The equations are `residual_i = 0`, with applied generalized forces subtracted.
    pub fn euler_lagrange(&self, applied: &[Expr]) -> Result<Vec<Expr>, MechanicsError> {
        check_len(
            "applied generalized forces",
            self.coords.len(),
            applied.len(),
        )?;
        self.limits.check(applied)?;
        let residuals: Vec<_> = self
            .generalized_efforts()?
            .into_iter()
            .zip(applied)
            .map(|(effort, force)| sub(effort, force.clone()))
            .collect();
        self.limits.check(&residuals)?;
        Ok(residuals)
    }

    /// Extracts the Christoffel form, rejecting models with extra velocity/time-dependent forces.
    /// Both mass symmetry and skew symmetry of `Ṁ − 2C` are certified before returning.
    pub fn manipulator_equations(&self) -> Result<ManipulatorEquations, MechanicsError> {
        let mass = self.mass_hessian(&self.generalized_momenta()?)?;
        let gravity = self.gravity()?;
        let forbidden = self
            .coords
            .iter()
            .map(|c| c.q_dot.clone())
            .chain([self.time.clone()])
            .collect();
        for expr in mass.iter().flatten().chain(&gravity) {
            independent(expr, &forbidden)?;
        }
        let derivatives = self.mass_derivatives(&mass)?;
        let coriolis = self.christoffel(&derivatives)?;
        self.certify_manipulator(&mass, &coriolis, &gravity, &derivatives)?;
        Ok(ManipulatorEquations {
            speeds: self
                .coords
                .iter()
                .map(|coord| coord.q_dot.clone())
                .collect(),
            mass: SymbolicExprMatrix::from_rows(mass)?,
            coriolis: SymbolicExprMatrix::from_rows(coriolis)?,
            gravity: SymbolicExprMatrix::from_rows(
                gravity.into_iter().map(|entry| vec![entry]).collect(),
            )?,
        })
    }

    /// Computes the Hamiltonian by exact Legendre transform with default matrix limits.
    pub fn to_hamiltonian(&self, momenta: &[Symbol]) -> Result<HamiltonianSystem, MechanicsError> {
        self.legendre_transform(momenta, SymbolicMatrixLimits::default())
    }

    /// Solves `p = ∂L/∂q̇` exactly for quadratic-affine velocities and scalar relativistic kinetics.
    /// The relativistic form is `-m sqrt(B - C(q̇ - d)^2)` with positive rational `m, B, C`
    /// and rational `d`; the critical velocity is on the interior of its real domain.
    pub fn legendre_transform(
        &self,
        momenta: &[Symbol],
        matrix_limits: SymbolicMatrixLimits,
    ) -> Result<HamiltonianSystem, MechanicsError> {
        self.check_momenta(momenta)?;
        if let [momentum] = momenta
            && let Some(energy) = self.scalar_relativistic_energy(momentum)?
        {
            return self.hamiltonian_from_energy(momenta, energy);
        }
        let derivatives = self.generalized_momenta()?;
        let mass = self.mass_hessian(&derivatives)?;
        let speeds = self
            .coords
            .iter()
            .map(|coord| coord.q_dot.clone())
            .collect();
        if mass
            .iter()
            .flatten()
            .any(|entry| independent(entry, &speeds).is_err())
        {
            return Err(MechanicsError::NonQuadraticVelocity);
        }
        let rhs = derivatives
            .iter()
            .zip(momenta)
            .map(|(derivative, momentum)| Ok(sub(value(momentum), self.at_rest(derivative)?)))
            .collect::<Result<Vec<_>, MechanicsError>>()?;
        let solution = solve_regular_affine::<MechanicsError>(mass, rhs, matrix_limits)?;
        let velocities = (0..solution.rows())
            .map(|i| solution.entry(i, 0))
            .collect::<Result<Vec<_>, _>>()?;
        self.hamiltonian(momenta, &velocities)
    }

    /// Certifies a caller-selected exact inverse momentum branch before transforming.
    pub fn legendre_transform_with_inverse(
        &self,
        momenta: &[Symbol],
        velocities: &[Expr],
    ) -> Result<HamiltonianSystem, MechanicsError> {
        self.check_momenta(momenta)?;
        self.check_inverse(velocities)?;
        for (derivative, momentum) in self.generalized_momenta()?.iter().zip(momenta) {
            let inverse_value = replace_symbols(derivative, self.velocity_bindings(velocities))?;
            if !prove_zero(&sub(inverse_value, value(momentum)), self.limits)? {
                return Err(MechanicsError::Unverified("inverse momentum branch"));
            }
        }
        self.hamiltonian(momenta, velocities)
    }

    fn scalar_relativistic_energy(
        &self,
        momentum: &Symbol,
    ) -> Result<Option<Expr>, MechanicsError> {
        let [coord] = self.coords.as_slice() else {
            return Ok(None);
        };
        let ExprView::Mul([prefactor, radical]) = self.lagrangian.view() else {
            return Ok(None);
        };
        let Some(prefactor) = prefactor.as_rational().filter(|value| value.is_negative()) else {
            return Ok(None);
        };
        let base = match radical.view() {
            ExprView::RationalPow { base, exponent }
                if *exponent == BigRational::new(1.into(), 2.into()) =>
            {
                base
            }
            ExprView::Function {
                function,
                args: [base],
            } if matches!(function.name(), "sqrt" | "Sqrt") => base,
            _ => return Ok(None),
        };
        if !matches!(
            polynomial_in_variable(base, &coord.q_dot),
            PolynomialUtilityOutcome::Value(Some(2))
        ) || base
            .free_symbols_iter()
            .any(|symbol| symbol != &coord.q_dot)
        {
            return Ok(None);
        }
        let Ok(quadratic) = Polynomial::from_expr(base) else {
            return Ok(None);
        };
        let natural_domain = sqrt(base.clone())?;
        if self
            .lagrangian
            .domain_conditions()
            .iter()
            .any(|condition| !natural_domain.domain_conditions().contains(condition))
        {
            return Ok(None);
        }
        let quadratic = UniPolynomial::from_polynomial(&quadratic, &coord.q_dot, 2)
            .expect("a rational quadratic with one speed variable");
        let curvature = -quadratic.coefficient(2);
        if !curvature.is_positive() {
            return Ok(None);
        }
        let center = quadratic.coefficient(1) / (&curvature + &curvature);
        let bound_squared = quadratic.coefficient(0) / &curvature + &center * &center;
        if !bound_squared.is_positive() {
            return Ok(None);
        }

        // The inverse is q̇ = d + sqrt(B/C) p/sqrt(p² + m²C), strictly inside
        // the source square-root domain for every finite real p. Substitution
        // in p q̇ - L gives d p + sqrt((B/C)(p² + m²C)).
        let p = value(momentum);
        let rest_squared = &bound_squared * prefactor * prefactor * curvature;
        let energy_radicand = Expr::add([
            Expr::from_normalized_rational(rest_squared),
            Expr::mul([Expr::from_normalized_rational(bound_squared), square(&p)]),
        ]);
        Ok(Some(Expr::add([
            Expr::mul([Expr::from_normalized_rational(center), p]),
            sqrt(energy_radicand)?,
        ])))
    }

    fn generalized_momenta(&self) -> Result<Vec<Expr>, MechanicsError> {
        let momenta = self
            .coords
            .iter()
            .map(|c| differentiate(&self.lagrangian, &c.q_dot))
            .collect::<Result<Vec<_>, _>>()?;
        self.limits.check(&momenta)?;
        Ok(momenta)
    }

    fn mass_hessian(&self, momenta: &[Expr]) -> Result<Vec<Vec<Expr>>, MechanicsError> {
        momenta
            .iter()
            .map(|momentum| {
                let row = self
                    .coords
                    .iter()
                    .map(|c| differentiate(momentum, &c.q_dot))
                    .collect::<Result<Vec<_>, _>>()?;
                self.limits.check(&row)?;
                Ok(row)
            })
            .collect()
    }

    fn gravity(&self) -> Result<Vec<Expr>, MechanicsError> {
        self.coords
            .iter()
            .map(|coord| {
                Ok(neg(
                    self.at_rest(&differentiate(&self.lagrangian, &coord.q)?)?
                ))
            })
            .collect()
    }

    fn mass_derivatives(&self, mass: &[Vec<Expr>]) -> Result<Vec<Vec<Vec<Expr>>>, MechanicsError> {
        self.coords
            .iter()
            .map(|coord| {
                mass.iter()
                    .map(|row| {
                        let partials = row
                            .iter()
                            .map(|entry| differentiate(entry, &coord.q))
                            .collect::<Result<Vec<_>, _>>()?;
                        self.limits.check(&partials)?;
                        Ok(partials)
                    })
                    .collect()
            })
            .collect()
    }

    fn christoffel(&self, derivative: &[Vec<Vec<Expr>>]) -> Result<Vec<Vec<Expr>>, MechanicsError> {
        let n = self.coords.len();
        (0..n)
            .map(|i| {
                let row: Vec<_> = (0..n)
                    .map(|j| {
                        half(Expr::add(self.coords.iter().enumerate().map(
                            |(k, coord)| {
                                let partial = Expr::add([
                                    derivative[k][i][j].clone(),
                                    derivative[j][i][k].clone(),
                                    neg(derivative[i][j][k].clone()),
                                ]);
                                Expr::mul([partial, value(&coord.q_dot)])
                            },
                        )))
                    })
                    .collect();
                self.limits.check(&row)?;
                Ok(row)
            })
            .collect()
    }

    fn certify_manipulator(
        &self,
        mass: &[Vec<Expr>],
        coriolis: &[Vec<Expr>],
        gravity: &[Expr],
        derivative: &[Vec<Vec<Expr>>],
    ) -> Result<(), MechanicsError> {
        let efforts = self.generalized_efforts()?;
        for i in 0..self.coords.len() {
            for j in i..self.coords.len() {
                if !prove_zero(&sub(mass[i][j].clone(), mass[j][i].clone()), self.limits)? {
                    return Err(MechanicsError::Unverified("mass symmetry"));
                }
                let symmetric_rate = Expr::add(self.coords.iter().enumerate().map(|(k, coord)| {
                    Expr::mul([
                        Expr::add([derivative[k][i][j].clone(), derivative[k][j][i].clone()]),
                        value(&coord.q_dot),
                    ])
                }));
                let symmetric_coriolis = Expr::mul([
                    Expr::integer(2),
                    Expr::add([coriolis[i][j].clone(), coriolis[j][i].clone()]),
                ]);
                if !prove_zero(&sub(symmetric_rate, symmetric_coriolis), self.limits)? {
                    return Err(MechanicsError::Unverified("skew symmetry of Ṁ − 2C"));
                }
            }
            let inertia = self
                .coords
                .iter()
                .enumerate()
                .map(|(j, coord)| Expr::mul([mass[i][j].clone(), value(&coord.q_ddot)]));
            let bias = self
                .coords
                .iter()
                .enumerate()
                .map(|(j, coord)| Expr::mul([coriolis[i][j].clone(), value(&coord.q_dot)]));
            let reconstructed = Expr::add(inertia.chain(bias).chain([gravity[i].clone()]));
            if !prove_zero(&sub(efforts[i].clone(), reconstructed), self.limits)? {
                return Err(MechanicsError::Unverified("autonomous manipulator form"));
            }
        }
        Ok(())
    }

    fn check_momenta(&self, momenta: &[Symbol]) -> Result<(), MechanicsError> {
        check_len("canonical momenta", self.coords.len(), momenta.len())?;
        distinct(
            self.coords
                .iter()
                .flat_map(|coord| [&coord.q, &coord.q_dot, &coord.q_ddot])
                .chain([&self.time])
                .chain(momenta),
        )?;
        independent(&self.lagrangian, &momenta.iter().cloned().collect())
    }

    fn check_inverse(&self, velocities: &[Expr]) -> Result<(), MechanicsError> {
        check_len(
            "inverse momentum branch",
            self.coords.len(),
            velocities.len(),
        )?;
        self.limits.check(velocities)?;
        let forbidden = self
            .coords
            .iter()
            .flat_map(|coord| [coord.q_dot.clone(), coord.q_ddot.clone()])
            .collect();
        for velocity in velocities {
            independent(velocity, &forbidden)?;
        }
        Ok(())
    }

    fn hamiltonian(
        &self,
        momenta: &[Symbol],
        velocities: &[Expr],
    ) -> Result<HamiltonianSystem, MechanicsError> {
        self.check_inverse(velocities)?;
        let pairing = Expr::add(
            momenta
                .iter()
                .zip(velocities)
                .map(|(p, v)| Expr::mul([value(p), v.clone()])),
        );
        let energy = sub(
            pairing,
            replace_symbols(&self.lagrangian, self.velocity_bindings(velocities))?,
        );
        self.hamiltonian_from_energy(momenta, energy)
    }

    fn hamiltonian_from_energy(
        &self,
        momenta: &[Symbol],
        energy: Expr,
    ) -> Result<HamiltonianSystem, MechanicsError> {
        self.limits.check([&energy])?;
        Ok(HamiltonianSystem {
            energy,
            positions: self.coords.iter().map(|coord| coord.q.clone()).collect(),
            momenta: momenta.to_vec(),
            limits: self.limits,
        })
    }

    fn velocity_bindings<'a>(
        &'a self,
        velocities: &'a [Expr],
    ) -> impl Iterator<Item = (Symbol, Expr)> + 'a {
        self.coords
            .iter()
            .zip(velocities)
            .map(|(coord, velocity)| (coord.q_dot.clone(), velocity.clone()))
    }

    fn at_rest(&self, expr: &Expr) -> Result<Expr, MechanicsError> {
        replace_symbols(
            expr,
            self.coords
                .iter()
                .map(|coord| (coord.q_dot.clone(), Expr::integer(0))),
        )
    }

    fn time_flow(&self) -> Vec<(&Symbol, Expr)> {
        self.coords
            .iter()
            .flat_map(|coord| {
                [
                    (&coord.q, value(&coord.q_dot)),
                    (&coord.q_dot, value(&coord.q_ddot)),
                ]
            })
            .collect()
    }
}

impl ManipulatorEquations {
    pub fn mass_matrix(&self) -> &SymbolicExprMatrix {
        &self.mass
    }
    pub fn coriolis_matrix(&self) -> &SymbolicExprMatrix {
        &self.coriolis
    }
    pub fn gravity_vector(&self) -> &SymbolicExprMatrix {
        &self.gravity
    }

    pub fn efforts(
        &self,
        velocities: &[Expr],
        accelerations: &[Expr],
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, MechanicsError> {
        check_len(
            "manipulator velocities",
            self.mass.columns(),
            velocities.len(),
        )?;
        check_len(
            "manipulator accelerations",
            self.mass.columns(),
            accelerations.len(),
        )?;
        let column = |values: &[Expr]| {
            SymbolicExprMatrix::from_rows_with_limits(
                values.iter().map(|value| vec![value.clone()]).collect(),
                limits,
            )
        };
        let inertia = self.mass.mul_with_limits(&column(accelerations)?, limits)?;
        let mut coriolis = Vec::new();
        for i in 0..self.coriolis.rows() {
            let mut row = Vec::new();
            for j in 0..self.coriolis.columns() {
                row.push(replace_symbols(
                    &self.coriolis.entry(i, j)?,
                    self.speeds.iter().cloned().zip(velocities.iter().cloned()),
                )?);
            }
            coriolis.push(row);
        }
        let coriolis = SymbolicExprMatrix::from_rows_with_limits(coriolis, limits)?;
        let velocity = coriolis.mul_with_limits(&column(velocities)?, limits)?;
        Ok(inertia
            .add_with_limits(&velocity, limits)?
            .add_with_limits(&self.gravity, limits)?)
    }
}

impl HamiltonianSystem {
    pub fn hamiltonian(&self) -> &Expr {
        &self.energy
    }

    /// Returns one column with `q̇ = ∂H/∂p` followed by `ṗ = −∂H/∂q`.
    pub fn equations(&self) -> Result<SymbolicExprMatrix, MechanicsError> {
        let rates = self
            .momenta
            .iter()
            .map(|p| differentiate(&self.energy, p))
            .chain(
                self.positions
                    .iter()
                    .map(|q| differentiate(&self.energy, q).map(neg)),
            )
            .collect::<Result<Vec<_>, _>>()?;
        self.limits.check(&rates)?;
        Ok(SymbolicExprMatrix::from_rows(
            rates.into_iter().map(|rate| vec![rate]).collect(),
        )?)
    }
}
