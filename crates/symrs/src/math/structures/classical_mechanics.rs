//! Exact one-dimensional conservative classical mechanics for rational quadratic potentials.
//!
//! The supported systems have a positive rational constant mass and a
//! time-independent potential `V(q) = c0 + c1*q + c2*q^2`, with rational
//! coefficients. The module derives Newton and Euler–Lagrange residuals,
//! canonical momentum, energy, equilibria, and stable small-oscillation
//! frequencies. Inputs outside this class are rejected explicitly.

#![allow(clippy::mutable_key_type)] // Expr hashing ignores its derived interior cache.

use std::cmp::Ordering;
use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::math::{
    DifferentiationError, RealAlgebraic, RealAlgebraicError, differentiate, real_roots,
};
use crate::polynomial::{Polynomial, PolynomialError};
use crate::traversal::substitute;
use crate::{Expr, ExprError, Symbol};

/// Input classes that are not represented by [`ClassicalSystem1D`].
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ClassicalMechanicsUnsupported {
    /// The potential is not an unguarded exact polynomial over the rationals.
    #[error("the potential must be an unguarded exact rational polynomial")]
    PotentialOutsideRationalPolynomial,
    /// The potential does not use the coordinate supplied to the system.
    #[error("the potential must depend only on the supplied coordinate")]
    PotentialCoordinateMismatch,
    /// The potential contains more than the supplied coordinate.
    #[error("the potential must depend on at most one coordinate")]
    MultipleCoordinates,
    /// The potential has degree greater than two in its coordinate.
    #[error("the potential degree must be at most two")]
    PotentialDegreeAboveTwo,
}

/// Errors produced while constructing or verifying a classical system.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ClassicalMechanicsError {
    /// A Newtonian point mass must have strictly positive mass.
    #[error("mass must be a strictly positive rational")]
    NonPositiveMass,
    /// The requested system lies outside the supported mechanics class.
    #[error("unsupported classical-mechanics input: {0}")]
    Unsupported(#[from] ClassicalMechanicsUnsupported),
    /// A symbolic derivative could not be constructed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// A derived expression did not lie in the polynomial fragment.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// Exact real-root isolation or algebraic comparison failed.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    /// An exact expression constructor or substitution failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Coordinate, velocity, and acceleration symbols must be distinct.
    #[error("coordinate, velocity, and acceleration symbols must be distinct")]
    InvalidKinematicSymbols,
    /// A derived residual failed an exact identity check.
    #[error("classical-mechanics invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// The exact stationary-point set of a supported potential.
#[derive(Clone, Debug)]
pub enum Equilibria {
    /// Every real coordinate is an equilibrium (constant potential).
    AllReal,
    /// The force is a nonzero constant, so no equilibrium exists.
    None,
    /// The finite set of exact real equilibrium coordinates.
    Finite(Vec<RealAlgebraic>),
}

/// An exact positive small-oscillation angular frequency and its square.
#[derive(Clone, Debug)]
pub struct SmallOscillationFrequency {
    squared_angular_frequency: BigRational,
    angular_frequency: RealAlgebraic,
}

impl SmallOscillationFrequency {
    /// Returns the exact squared angular frequency `omega^2`.
    pub fn squared_angular_frequency(&self) -> &BigRational {
        &self.squared_angular_frequency
    }

    /// Returns the positive exact real-algebraic angular frequency `omega`.
    pub fn angular_frequency(&self) -> &RealAlgebraic {
        &self.angular_frequency
    }
}

/// A one-dimensional Newtonian system with constant positive rational mass.
///
/// Construction accepts only an exact rational polynomial potential of degree
/// at most two in the supplied coordinate. This gives a linear force, exact
/// polynomial residuals, at most one finite equilibrium, and a rational
/// squared small-oscillation frequency.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClassicalSystem1D {
    mass: BigRational,
    coordinate: Symbol,
    potential: Expr,
    potential_coefficients: [BigRational; 3],
}

impl ClassicalSystem1D {
    /// Creates a constant-mass system with a rational quadratic potential.
    ///
    /// The potential is canonicalized after conversion to the exact polynomial
    /// representation. Expressions with domain guards, non-rational
    /// coefficients, another coordinate, or degree above two are rejected.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::NonPositiveMass`] for `mass <= 0`, or
    /// [`ClassicalMechanicsError::Unsupported`] for a potential outside the
    /// documented class.
    pub fn new(
        mass: BigRational,
        coordinate: Symbol,
        potential: Expr,
    ) -> Result<Self, ClassicalMechanicsError> {
        if !mass.is_positive() {
            return Err(ClassicalMechanicsError::NonPositiveMass);
        }

        let polynomial = Polynomial::from_expr(&potential)
            .map_err(|_| ClassicalMechanicsUnsupported::PotentialOutsideRationalPolynomial)?;
        let variables = polynomial.variables();
        if variables.len() > 1 {
            return Err(ClassicalMechanicsUnsupported::MultipleCoordinates.into());
        }
        if let Some(variable) = variables.first()
            && variable != &coordinate
        {
            return Err(ClassicalMechanicsUnsupported::PotentialCoordinateMismatch.into());
        }

        let coordinate_index = variables
            .iter()
            .position(|variable| variable == &coordinate);
        let mut potential_coefficients = [
            BigRational::zero(),
            BigRational::zero(),
            BigRational::zero(),
        ];
        for (exponents, coefficient) in polynomial.terms() {
            let degree = coordinate_index.map_or(0, |index| exponents[index]);
            if degree > 2 {
                return Err(ClassicalMechanicsUnsupported::PotentialDegreeAboveTwo.into());
            }
            potential_coefficients[degree as usize] += coefficient;
        }

        Ok(Self {
            mass,
            coordinate,
            potential: polynomial.to_expr(),
            potential_coefficients,
        })
    }

    /// Returns the system's strictly positive rational mass.
    pub fn mass(&self) -> &BigRational {
        &self.mass
    }

    /// Returns the coordinate symbol used by this system.
    pub fn coordinate(&self) -> &Symbol {
        &self.coordinate
    }

    /// Returns the canonicalized potential `V(q)`.
    pub fn potential(&self) -> &Expr {
        &self.potential
    }

    /// Returns the exact force `F(q) = -dV/dq`.
    pub fn force(&self) -> Result<Expr, ClassicalMechanicsError> {
        Ok(negate(differentiate(&self.potential, &self.coordinate)?))
    }

    /// Returns the kinetic energy `T = m*v^2/2` for a velocity symbol.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::InvalidKinematicSymbols`] if the
    /// velocity reuses the coordinate symbol.
    pub fn kinetic_energy(&self, velocity: &Symbol) -> Result<Expr, ClassicalMechanicsError> {
        self.ensure_distinct(velocity)?;
        let half_mass = &self.mass / BigInt::from(2);
        let velocity_squared = Expr::pow(Expr::symbol(velocity.name()), BigInt::from(2))?;
        Ok(Expr::mul([rational_expr(half_mass)?, velocity_squared]))
    }

    /// Returns the canonical momentum `p = dL/dv = m*v`.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::InvalidKinematicSymbols`] if the
    /// velocity reuses the coordinate symbol.
    pub fn canonical_momentum(&self, velocity: &Symbol) -> Result<Expr, ClassicalMechanicsError> {
        let lagrangian = self.lagrangian(velocity)?;
        Ok(differentiate(&lagrangian, velocity)?)
    }

    /// Returns the autonomous Lagrangian `L = T - V`.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::InvalidKinematicSymbols`] if the
    /// velocity reuses the coordinate symbol.
    pub fn lagrangian(&self, velocity: &Symbol) -> Result<Expr, ClassicalMechanicsError> {
        let kinetic = self.kinetic_energy(velocity)?;
        Ok(Expr::add([kinetic, negate(self.potential.clone())]))
    }

    /// Returns the mechanical energy `E = T + V`.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::InvalidKinematicSymbols`] if the
    /// velocity reuses the coordinate symbol.
    pub fn energy(&self, velocity: &Symbol) -> Result<Expr, ClassicalMechanicsError> {
        Ok(Expr::add([
            self.kinetic_energy(velocity)?,
            self.potential.clone(),
        ]))
    }

    /// Returns the exact real equilibrium set obtained from the force polynomial.
    pub fn equilibria(&self) -> Result<Equilibria, ClassicalMechanicsError> {
        let force = self.force()?;
        let polynomial = Polynomial::from_expr(&force)?;
        if polynomial.is_zero() {
            return Ok(Equilibria::AllReal);
        }
        let roots = real_roots(&polynomial)?;
        if roots.is_empty() {
            Ok(Equilibria::None)
        } else {
            Ok(Equilibria::Finite(roots))
        }
    }

    /// Returns the exact positive angular frequency at a stable equilibrium.
    ///
    /// For `c2 > 0`, the unique equilibrium is a strict minimum and
    /// `omega^2 = 2*c2/m`. Flat and inverted quadratic potentials have no
    /// stable small-oscillation frequency and return `None`.
    pub fn small_oscillation_frequency(
        &self,
    ) -> Result<Option<SmallOscillationFrequency>, ClassicalMechanicsError> {
        let quadratic_coefficient = &self.potential_coefficients[2];
        if !quadratic_coefficient.is_positive() {
            return Ok(None);
        }

        let squared_angular_frequency =
            (BigRational::from_integer(BigInt::from(2)) * quadratic_coefficient) / &self.mass;
        let frequency_symbol = Symbol::new("__classical_omega");
        let frequency_squared = Expr::pow(Expr::symbol(frequency_symbol.name()), BigInt::from(2))?;
        let root_polynomial = Polynomial::from_expr(&Expr::add([
            frequency_squared,
            negate(rational_expr(squared_angular_frequency.clone())?),
        ]))?;
        let zero = RealAlgebraic::from_rational(BigRational::zero())?;
        let positive_frequency = real_roots(&root_polynomial)?
            .into_iter()
            .find_map(|root| match root.compare(&zero) {
                Ok(Ordering::Greater) => Some(Ok(root)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            })
            .transpose()?
            .ok_or(ClassicalMechanicsError::InvariantViolation(
                "positive square root was not isolated",
            ))?;

        Ok(Some(SmallOscillationFrequency {
            squared_angular_frequency,
            angular_frequency: positive_frequency,
        }))
    }

    /// Returns Newton's residual `m*a - F(q)`.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::InvalidKinematicSymbols`] if the
    /// acceleration reuses the coordinate symbol.
    pub fn newton_residual(&self, acceleration: &Symbol) -> Result<Expr, ClassicalMechanicsError> {
        self.ensure_distinct(acceleration)?;
        let inertia = Expr::mul([
            rational_expr(self.mass.clone())?,
            Expr::symbol(acceleration.name()),
        ]);
        Ok(Expr::add([inertia, negate(self.force()?)]))
    }

    /// Returns the exact Euler–Lagrange residual for independent `q`, `v`, and `a` symbols.
    ///
    /// The time derivative uses the chain rule
    /// `d/dt = v*d/dq + a*d/dv` on `dL/dv`.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::InvalidKinematicSymbols`] unless the
    /// coordinate, velocity, and acceleration symbols are pairwise distinct.
    pub fn euler_lagrange_residual(
        &self,
        velocity: &Symbol,
        acceleration: &Symbol,
    ) -> Result<Expr, ClassicalMechanicsError> {
        self.ensure_kinematic_symbols(velocity, acceleration)?;
        let lagrangian = self.lagrangian(velocity)?;
        let momentum = differentiate(&lagrangian, velocity)?;
        let momentum_q = differentiate(&momentum, &self.coordinate)?;
        let momentum_v = differentiate(&momentum, velocity)?;
        let lagrangian_q = differentiate(&lagrangian, &self.coordinate)?;
        let total_momentum_rate = Expr::add([
            Expr::mul([momentum_q, Expr::symbol(velocity.name())]),
            Expr::mul([momentum_v, Expr::symbol(acceleration.name())]),
        ]);
        Ok(Expr::add([total_momentum_rate, negate(lagrangian_q)]))
    }

    /// Returns the chain-rule time derivative of mechanical energy.
    ///
    /// # Errors
    /// Returns [`ClassicalMechanicsError::InvalidKinematicSymbols`] unless the
    /// coordinate, velocity, and acceleration symbols are pairwise distinct.
    pub fn energy_rate_residual(
        &self,
        velocity: &Symbol,
        acceleration: &Symbol,
    ) -> Result<Expr, ClassicalMechanicsError> {
        self.ensure_kinematic_symbols(velocity, acceleration)?;
        let energy = self.energy(velocity)?;
        let energy_q = differentiate(&energy, &self.coordinate)?;
        let energy_v = differentiate(&energy, velocity)?;
        Ok(Expr::add([
            Expr::mul([energy_q, Expr::symbol(velocity.name())]),
            Expr::mul([energy_v, Expr::symbol(acceleration.name())]),
        ]))
    }

    /// Verifies that Newton and Euler–Lagrange residuals agree and vanish on-shell.
    ///
    /// On-shell means substituting `a = F(q)/m`. Both the residual comparison
    /// and each substituted residual are checked as exact rational polynomial
    /// identities; a failed check is returned as an invariant error.
    pub fn verify_equations_of_motion(
        &self,
        velocity: &Symbol,
        acceleration: &Symbol,
    ) -> Result<(), ClassicalMechanicsError> {
        self.ensure_kinematic_symbols(velocity, acceleration)?;
        let newton = self.newton_residual(acceleration)?;
        let euler_lagrange = self.euler_lagrange_residual(velocity, acceleration)?;
        if !is_zero_polynomial(&Expr::add([euler_lagrange.clone(), negate(newton.clone())]))? {
            return Err(ClassicalMechanicsError::InvariantViolation(
                "Newton and Euler-Lagrange residuals differ",
            ));
        }

        let acceleration_solution = Expr::mul([
            self.force()?,
            rational_expr(BigRational::one() / &self.mass)?,
        ]);
        let replacements =
            HashMap::from([(Expr::symbol(acceleration.name()), acceleration_solution)]);
        for residual in [newton, euler_lagrange] {
            let on_shell = substitute(&residual, &replacements)?;
            if !is_zero_polynomial(&on_shell)? {
                return Err(ClassicalMechanicsError::InvariantViolation(
                    "equation-of-motion residual did not vanish on-shell",
                ));
            }
        }
        Ok(())
    }

    /// Verifies conservation of `E = T + V` under the Newton equation.
    ///
    /// The exact energy-rate residual is substituted with `a = F(q)/m` and
    /// checked to be the zero rational polynomial.
    pub fn verify_energy_conservation(
        &self,
        velocity: &Symbol,
        acceleration: &Symbol,
    ) -> Result<(), ClassicalMechanicsError> {
        self.ensure_kinematic_symbols(velocity, acceleration)?;
        let energy_rate = self.energy_rate_residual(velocity, acceleration)?;
        let acceleration_solution = Expr::mul([
            self.force()?,
            rational_expr(BigRational::one() / &self.mass)?,
        ]);
        let replacements =
            HashMap::from([(Expr::symbol(acceleration.name()), acceleration_solution)]);
        let on_shell = substitute(&energy_rate, &replacements)?;
        if !is_zero_polynomial(&on_shell)? {
            return Err(ClassicalMechanicsError::InvariantViolation(
                "energy rate did not vanish on-shell",
            ));
        }
        Ok(())
    }

    fn ensure_distinct(&self, symbol: &Symbol) -> Result<(), ClassicalMechanicsError> {
        if symbol == &self.coordinate {
            Err(ClassicalMechanicsError::InvalidKinematicSymbols)
        } else {
            Ok(())
        }
    }

    fn ensure_kinematic_symbols(
        &self,
        velocity: &Symbol,
        acceleration: &Symbol,
    ) -> Result<(), ClassicalMechanicsError> {
        if velocity == &self.coordinate
            || acceleration == &self.coordinate
            || velocity == acceleration
        {
            Err(ClassicalMechanicsError::InvalidKinematicSymbols)
        } else {
            Ok(())
        }
    }
}

fn rational_expr(value: BigRational) -> Result<Expr, ExprError> {
    Expr::from_rational(value)
}

fn negate(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn is_zero_polynomial(expression: &Expr) -> Result<bool, PolynomialError> {
    Ok(Polynomial::from_expr(expression)?.is_zero())
}

#[cfg(test)]
mod tests {
    use num_traits::One;

    use super::*;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn oscillator() -> ClassicalSystem1D {
        let q = Expr::symbol("q");
        let q_squared = Expr::pow(q.clone(), BigInt::from(2)).expect("positive power");
        let potential = Expr::add([
            q_squared,
            Expr::mul([Expr::integer(-4), q]),
            Expr::integer(3),
        ]);
        ClassicalSystem1D::new(
            BigRational::from_integer(BigInt::from(2)),
            Symbol::new("q"),
            potential,
        )
        .expect("quadratic potential is supported")
    }

    #[test]
    fn derives_exact_force_momentum_energy_and_equation_residuals() {
        let system = oscillator();
        let q = Expr::symbol("q");
        let v_symbol = Symbol::new("v");
        let v = Expr::symbol("v");
        let a_symbol = Symbol::new("a");
        let a = Expr::symbol("a");

        let expected_force =
            Expr::add([Expr::mul([Expr::integer(-2), q.clone()]), Expr::integer(4)]);
        assert!(
            is_zero_polynomial(&Expr::add([
                system.force().expect("force derivative"),
                negate(expected_force),
            ]))
            .expect("force is a rational polynomial")
        );
        assert_eq!(
            system
                .canonical_momentum(&v_symbol)
                .expect("canonical momentum"),
            Expr::mul([Expr::integer(2), v.clone()])
        );
        assert_eq!(
            system.energy(&v_symbol).expect("energy"),
            Expr::add([
                Expr::pow(v.clone(), BigInt::from(2)).expect("positive power"),
                Expr::pow(q, BigInt::from(2)).expect("positive power"),
                Expr::mul([Expr::integer(-4), Expr::symbol("q")]),
                Expr::integer(3),
            ])
        );

        let newton = system.newton_residual(&a_symbol).expect("Newton residual");
        let euler_lagrange = system
            .euler_lagrange_residual(&v_symbol, &a_symbol)
            .expect("Euler-Lagrange residual");
        assert!(
            is_zero_polynomial(&Expr::add(
                [euler_lagrange.clone(), negate(newton.clone()),]
            ))
            .expect("polynomial identity")
        );
        let expected_newton = Expr::add([
            Expr::mul([Expr::integer(2), a]),
            Expr::mul([Expr::integer(2), Expr::symbol("q")]),
            Expr::integer(-4),
        ]);
        assert!(
            is_zero_polynomial(&Expr::add([newton, negate(expected_newton)]))
                .expect("Newton residual is a rational polynomial")
        );
        system
            .verify_equations_of_motion(&v_symbol, &a_symbol)
            .expect("both equations vanish on-shell");
        system
            .verify_energy_conservation(&v_symbol, &a_symbol)
            .expect("energy derivative vanishes on-shell");
    }

    #[test]
    fn isolates_equilibria_and_stable_angular_frequency_exactly() {
        let system = oscillator();
        let Equilibria::Finite(roots) = system.equilibria().expect("equilibria") else {
            panic!("a strictly convex quadratic has one equilibrium")
        };
        let expected_equilibrium =
            RealAlgebraic::from_rational(BigRational::from_integer(BigInt::from(2)))
                .expect("rational algebraic number");
        assert_eq!(roots.len(), 1);
        assert!(
            roots[0]
                .equals(&expected_equilibrium)
                .expect("exact root comparison")
        );

        let frequency = system
            .small_oscillation_frequency()
            .expect("frequency analysis")
            .expect("stable equilibrium");
        assert_eq!(frequency.squared_angular_frequency(), &BigRational::one());
        let expected_frequency = RealAlgebraic::from_rational(BigRational::one())
            .expect("unit rational algebraic number");
        assert!(
            frequency
                .angular_frequency()
                .equals(&expected_frequency)
                .expect("exact square-root comparison")
        );
    }

    #[test]
    fn distinguishes_flat_and_constant_force_equilibria() {
        let q = Expr::symbol("q");
        let constant_potential =
            ClassicalSystem1D::new(BigRational::one(), Symbol::new("q"), Expr::integer(5))
                .expect("constant potential");
        assert!(matches!(
            constant_potential.equilibria().expect("flat equilibria"),
            Equilibria::AllReal
        ));
        assert!(
            constant_potential
                .small_oscillation_frequency()
                .expect("flat stability")
                .is_none()
        );

        let linear_potential = ClassicalSystem1D::new(BigRational::one(), Symbol::new("q"), q)
            .expect("linear potential");
        assert!(matches!(
            linear_potential
                .equilibria()
                .expect("constant-force equilibria"),
            Equilibria::None
        ));
    }

    #[test]
    fn rejects_inputs_outside_the_documented_class() {
        let q = Expr::symbol("q");
        let cubic = Expr::pow(q.clone(), BigInt::from(3)).expect("positive power");
        assert_eq!(
            ClassicalSystem1D::new(BigRational::one(), Symbol::new("q"), cubic,),
            Err(ClassicalMechanicsError::Unsupported(
                ClassicalMechanicsUnsupported::PotentialDegreeAboveTwo,
            ))
        );
        assert!(matches!(
            ClassicalSystem1D::new(
                BigRational::one(),
                Symbol::new("q"),
                Expr::add([q.clone(), Expr::symbol("x")]),
            ),
            Err(ClassicalMechanicsError::Unsupported(
                ClassicalMechanicsUnsupported::MultipleCoordinates
            ))
        ));
        assert!(matches!(
            ClassicalSystem1D::new(
                BigRational::one(),
                Symbol::new("q"),
                Expr::apply("sin", [q]),
            ),
            Err(ClassicalMechanicsError::Unsupported(
                ClassicalMechanicsUnsupported::PotentialOutsideRationalPolynomial
            ))
        ));
        let guarded_inverse =
            Expr::pow(Expr::symbol("q"), BigInt::from(-1)).expect("symbolic inverse");
        assert!(matches!(
            ClassicalSystem1D::new(BigRational::one(), Symbol::new("q"), guarded_inverse,),
            Err(ClassicalMechanicsError::Unsupported(
                ClassicalMechanicsUnsupported::PotentialOutsideRationalPolynomial
            ))
        ));
        assert_eq!(
            ClassicalSystem1D::new(BigRational::zero(), Symbol::new("q"), Expr::integer(0),),
            Err(ClassicalMechanicsError::NonPositiveMass)
        );
        assert_eq!(
            ClassicalSystem1D::new(
                BigRational::from_integer(BigInt::from(-1)),
                Symbol::new("q"),
                Expr::integer(0),
            ),
            Err(ClassicalMechanicsError::NonPositiveMass)
        );
    }

    #[test]
    fn rejects_reused_kinematic_symbols() {
        let system = oscillator();
        let q = Symbol::new("q");
        assert_eq!(
            system.kinetic_energy(&q),
            Err(ClassicalMechanicsError::InvalidKinematicSymbols)
        );
        assert_eq!(
            system.euler_lagrange_residual(&Symbol::new("v"), &Symbol::new("v")),
            Err(ClassicalMechanicsError::InvalidKinematicSymbols)
        );
    }

    #[test]
    fn verifies_rational_quadratic_frequency_squared_against_formula() {
        let q = Expr::symbol("q");
        let potential = Expr::add([
            Expr::mul([
                Expr::rational(3, 2).expect("rational"),
                Expr::pow(q.clone(), BigInt::from(2)).expect("positive power"),
            ]),
            Expr::mul([Expr::rational(-7, 3).expect("rational"), q]),
        ]);
        let system = ClassicalSystem1D::new(rational(5, 2), Symbol::new("q"), potential)
            .expect("rational quadratic system");
        let frequency = system
            .small_oscillation_frequency()
            .expect("frequency analysis")
            .expect("positive curvature");
        assert_eq!(frequency.squared_angular_frequency(), &rational(6, 5));
        let frequency_squared = frequency
            .angular_frequency()
            .multiply(frequency.angular_frequency())
            .expect("algebraic square");
        let expected_squared_frequency =
            RealAlgebraic::from_rational(rational(6, 5)).expect("rational square");
        assert!(
            frequency_squared
                .equals(&expected_squared_frequency)
                .expect("exact irrational frequency square")
        );
        system
            .verify_equations_of_motion(&Symbol::new("v"), &Symbol::new("a"))
            .expect("rational Euler-Lagrange equation");
        system
            .verify_energy_conservation(&Symbol::new("v"), &Symbol::new("a"))
            .expect("rational energy conservation");
    }
}
