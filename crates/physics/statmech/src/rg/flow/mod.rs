//! Exact polynomial renormalization-group flows and their perturbative fixed points.
//!
//! The convention is `β_i = μ ∂g_i/∂μ`. At a fixed point a stability eigenvalue
//! with positive real part is infrared-attractive; a negative real part is relevant.
//! A zero real part requires analysis beyond the linearization.

mod phi4;
mod profiles;
mod series;

pub use phi4::{
    CriticalExponents, CubicBranch, cubic_crossover_threshold, cubic_exponents, cubic_fixed_point,
    cubic_stability_exponents, wilson_fisher, wilson_fisher_exponents, wilson_fisher_omega,
};
pub use profiles::{Phi4Profile, cubic_beta, cubic_profile, on_beta, on_profile};
pub use series::EpsilonExpansion;

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use symrs::math::solving::real_geometry::formula::RealFormula;
use symrs::math::{
    DifferentiationError, RealPolynomialSolutionSet, RealPolynomialSolveError,
    RealPolynomialSolverLimits, differentiate,
};
use symrs_algebra::commutative::{CommutativeAlgebraError, PrimaryDecompositionLimits};
use symrs_algebra::{
    ModuleIdealError, ModuleIdealLimits, Polynomial, PolynomialError, PolynomialIdeal,
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

/// An autonomous polynomial beta vector with one component per ordered coupling.
/// Symbols other than the couplings are fixed parameters, not running variables.
#[derive(Clone, Debug)]
pub struct RgFlow {
    couplings: Vec<Symbol>,
    beta: Vec<Polynomial>,
}

/// Coordinates of a regular perturbative branch `g* = ε a + ε² b + O(ε³)`.
#[derive(Clone, Debug)]
pub struct PerturbativeFixedPoint {
    coordinates: Vec<EpsilonExpansion>,
    leading_determinant: RationalFunction,
}

/// Errors in the construction, evaluation, or solution of an RG flow.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RgError {
    #[error("an RG flow must have at least one coupling")]
    EmptyFlow,
    #[error("duplicate RG coupling {}", .0.name())]
    DuplicateCoupling(Symbol),
    #[error("expected {expected} RG components or coordinates, got {actual}")]
    WrongArity { expected: usize, actual: usize },
    #[error("cannot use running coupling {} as a fixed parameter", .0.name())]
    CouplingAsParameter(Symbol),
    #[error("coordinate {} depends on running coupling or expansion symbol {}", .coordinate.name(), .symbol.name())]
    CoordinateDependency { coordinate: Symbol, symbol: Symbol },
    #[error("beta component {} has a term of total degree below two in the couplings and ε", .0.name())]
    LowPerturbativeDegree(Symbol),
    #[error("leading coefficient vector does not solve the rescaled beta equations")]
    InvalidLeadingPoint,
    #[error("the leading rescaled beta Jacobian is singular; this branch is not regular")]
    SingularLeadingPoint,
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    RealSolve(#[from] RealPolynomialSolveError),
    #[error(transparent)]
    Ideal(#[from] ModuleIdealError),
    #[error(transparent)]
    Radical(#[from] CommutativeAlgebraError),
}

impl RgFlow {
    /// Converts the beta expressions to ordinary, unrestricted rational polynomials.
    /// The coupling list fixes the order of beta components, coordinates and Jacobian axes.
    pub fn new(couplings: Vec<Symbol>, beta: &[Expr]) -> Result<Self, RgError> {
        if couplings.is_empty() {
            return Err(RgError::EmptyFlow);
        }
        check_arity(couplings.len(), beta.len())?;
        let mut distinct = BTreeSet::new();
        for coupling in &couplings {
            if !distinct.insert(coupling) {
                return Err(RgError::DuplicateCoupling(coupling.clone()));
            }
        }
        let beta = beta
            .iter()
            .map(Polynomial::from_expr)
            .collect::<Result<_, _>>()?;
        Ok(Self { couplings, beta })
    }

    pub fn couplings(&self) -> &[Symbol] {
        &self.couplings
    }

    pub fn beta_functions(&self) -> &[Polynomial] {
        &self.beta
    }

    /// Evaluates β by simultaneous substitution in the exact rational-function field.
    pub fn beta_at(
        &self,
        coordinates: &[RationalFunction],
    ) -> Result<Vec<RationalFunction>, RgError> {
        let point = self.coordinate_map(coordinates, None)?;
        evaluate_polynomials(&self.beta, &point)
    }

    /// Computes the full symbolic stability matrix `∂β_i/∂g_j`.
    pub fn stability_matrix(&self) -> Result<RationalFunctionMatrix, RgError> {
        self.matrix(
            self.jacobian(&self.beta)?
                .into_iter()
                .map(RationalFunction::from_polynomial)
                .collect(),
        )
    }

    /// Evaluates the stability matrix at the supplied coupling coordinates.
    /// Does not assume the coordinates are a fixed point; use [`Self::beta_at`] to check.
    pub fn stability_matrix_at(
        &self,
        coordinates: &[RationalFunction],
    ) -> Result<RationalFunctionMatrix, RgError> {
        let point = self.coordinate_map(coordinates, None)?;
        self.matrix(evaluate_polynomials(&self.jacobian(&self.beta)?, &point)?)
    }

    /// Finds all real fixed points of the exact specified beta polynomials after
    /// substituting rational parameter values. This solves the supplied polynomials
    /// as written, not their perturbative branches.
    ///
    /// The real polynomial solver requires a zero-dimensional triangular system
    /// in its supported class. Unassigned parameters, unsupported systems, and
    /// resource exhaustion are errors rather than incomplete root lists.
    pub fn fixed_points(
        &self,
        parameters: &HashMap<Symbol, BigRational>,
        limits: RealPolynomialSolverLimits,
    ) -> Result<RealPolynomialSolutionSet, RgError> {
        let beta = self.parameter_specialization(parameters)?;
        Ok(RealPolynomialSolutionSet::solve_with_limits(
            &beta,
            &self.couplings,
            limits,
        )?)
    }

    /// Exact real fixed locus after specialization of all non-running parameters.
    /// Returns the common zero set of the canonical radical generators, which
    /// may leave some coupling coordinates free or have components of mixed dimensions.
    /// This does not project out or assign values to any coupling.
    ///
    /// # Errors
    /// Unassigned parameters and bounded ideal/radical failures are errors.
    pub fn fixed_locus(
        &self,
        parameters: &HashMap<Symbol, BigRational>,
        limits: ModuleIdealLimits,
    ) -> Result<RealFormula, RgError> {
        let beta = self.parameter_specialization(parameters)?;
        let ideal = PolynomialIdeal::new_with_limits(beta, self.couplings.iter().cloned(), limits)?;
        let radical = ideal
            .radical_with_limits(PrimaryDecompositionLimits::default().with_ideal_limits(limits))?;
        Ok(RealFormula::and_all(
            radical.generators().into_iter().map(RealFormula::eq_zero),
        ))
    }

    /// Lifts a supplied leading coefficient vector through second order in ε.
    ///
    /// Set `g = ε x`. Every β monomial must have total degree at least two in
    /// `(g, ε)`. Write `β(ε x, ε)/ε² = B₀(x) + ε B₁(x) + O(ε²)`; then
    /// `B₀(a) = 0` and `D B₀(a) b = -B₁(a)` imply `β(g*, ε) = O(ε⁴)`.
    /// Higher-weight terms cannot affect the result. Leading coefficients are
    /// rational functions of the fixed parameters only. The result is valid
    /// where those coefficients are defined and the leading Jacobian is nonsingular.
    pub fn perturbative_fixed_point(
        &self,
        epsilon: &Symbol,
        leading: &[RationalFunction],
    ) -> Result<PerturbativeFixedPoint, RgError> {
        if self.couplings.contains(epsilon) {
            return Err(RgError::CouplingAsParameter(epsilon.clone()));
        }
        let point = self.coordinate_map(leading, Some(epsilon))?;
        let (quadratic, cubic) = self.rescaled_beta(epsilon)?;
        if evaluate_polynomials(&quadratic, &point)?
            .iter()
            .any(|value| !value.is_zero())
        {
            return Err(RgError::InvalidLeadingPoint);
        }
        let jacobian = self.matrix(evaluate_polynomials(&self.jacobian(&quadratic)?, &point)?)?;
        let leading_determinant = jacobian.determinant()?;
        if leading_determinant.is_zero() {
            return Err(RgError::SingularLeadingPoint);
        }
        let forcing = evaluate_polynomials(&cubic, &point)?
            .iter()
            .map(RationalFunction::neg)
            .collect();
        let correction =
            jacobian.solve(&RationalFunctionMatrix::new(leading.len(), 1, forcing)?)?;
        let coordinates = leading
            .iter()
            .zip(correction.entries())
            .map(|(a, b)| EpsilonExpansion::new([RationalFunction::zero(), a.clone(), b.clone()]))
            .collect();
        Ok(PerturbativeFixedPoint {
            coordinates,
            leading_determinant,
        })
    }

    fn parameter_specialization(
        &self,
        parameters: &HashMap<Symbol, BigRational>,
    ) -> Result<Vec<Polynomial>, RgError> {
        for coupling in &self.couplings {
            if parameters.contains_key(coupling) {
                return Err(RgError::CouplingAsParameter(coupling.clone()));
            }
        }
        let parameters = parameters
            .iter()
            .map(|(symbol, value)| {
                (
                    symbol.clone(),
                    RationalFunction::from_rational(value.clone()),
                )
            })
            .collect();
        evaluate_polynomials(&self.beta, &parameters)?
            .iter()
            .map(|value| Ok(value.to_polynomial()?))
            .collect()
    }

    fn rescaled_beta(
        &self,
        epsilon: &Symbol,
    ) -> Result<(Vec<Polynomial>, Vec<Polynomial>), RgError> {
        let mut quadratic = Vec::with_capacity(self.beta.len());
        let mut cubic = Vec::with_capacity(self.beta.len());
        for (coupling, beta) in self.couplings.iter().zip(&self.beta) {
            let (second, third) = rescale_component(coupling, beta, &self.couplings, epsilon)?;
            quadratic.push(second);
            cubic.push(third);
        }
        Ok((quadratic, cubic))
    }

    fn coordinate_map(
        &self,
        coordinates: &[RationalFunction],
        epsilon: Option<&Symbol>,
    ) -> Result<HashMap<Symbol, RationalFunction>, RgError> {
        check_arity(self.couplings.len(), coordinates.len())?;
        for (coordinate, value) in self.couplings.iter().zip(coordinates) {
            if let Some(symbol) = self.couplings.iter().chain(epsilon).find(|symbol| {
                value.numerator().variables().contains(symbol)
                    || value.denominator().variables().contains(symbol)
            }) {
                return Err(RgError::CoordinateDependency {
                    coordinate: coordinate.clone(),
                    symbol: symbol.clone(),
                });
            }
        }
        Ok(self
            .couplings
            .iter()
            .cloned()
            .zip(coordinates.iter().cloned())
            .collect())
    }

    fn jacobian(&self, polynomials: &[Polynomial]) -> Result<Vec<Polynomial>, RgError> {
        let mut entries = Vec::new();
        for component in polynomials {
            let expression = component.to_expr();
            for coupling in &self.couplings {
                entries.push(Polynomial::from_expr(&differentiate(
                    &expression,
                    coupling,
                )?)?);
            }
        }
        Ok(entries)
    }

    fn matrix(&self, entries: Vec<RationalFunction>) -> Result<RationalFunctionMatrix, RgError> {
        let size = self.couplings.len();
        Ok(RationalFunctionMatrix::new(size, size, entries)?)
    }
}

impl PerturbativeFixedPoint {
    /// Coordinate expansions in the flow's coupling order.
    pub fn coordinates(&self) -> &[EpsilonExpansion] {
        &self.coordinates
    }

    /// The determinant of `D B₀(a)`. Specializations making it zero are outside
    /// the regular-branch guarantee, even if a reduced coefficient has no pole there.
    pub fn leading_determinant(&self) -> &RationalFunction {
        &self.leading_determinant
    }
}

fn check_arity(expected: usize, actual: usize) -> Result<(), RgError> {
    if expected != actual {
        return Err(RgError::WrongArity { expected, actual });
    }
    Ok(())
}

fn evaluate_polynomials(
    polynomials: &[Polynomial],
    point: &HashMap<Symbol, RationalFunction>,
) -> Result<Vec<RationalFunction>, RgError> {
    polynomials
        .iter()
        .map(
            |component| Ok(RationalFunction::from_polynomial(component.clone()).substitute(point)?),
        )
        .collect()
}

fn rescale_component(
    coupling: &Symbol,
    beta: &Polynomial,
    couplings: &[Symbol],
    epsilon: &Symbol,
) -> Result<(Polynomial, Polynomial), RgError> {
    let symbols = beta.variables();
    let running = symbols
        .iter()
        .map(|symbol| symbol == epsilon || couplings.contains(symbol))
        .collect::<Vec<_>>();
    let mut second = Vec::new();
    let mut third = Vec::new();
    for (powers, coefficient) in beta.terms() {
        let weight = powers
            .iter()
            .zip(&running)
            .filter_map(|(&power, &weighted)| weighted.then_some(power))
            .fold(0_u32, u32::saturating_add);
        let component = match weight {
            0 | 1 => return Err(RgError::LowPerturbativeDegree(coupling.clone())),
            2 => &mut second,
            3 => &mut third,
            _ => continue,
        };
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        for (symbol, &power) in symbols.iter().zip(powers) {
            if symbol != epsilon && power > 0 {
                factors.push(Expr::pow(Expr::symbol(symbol.name()), power)?);
            }
        }
        component.push(Expr::mul(factors));
    }
    Ok((
        Polynomial::from_expr(&Expr::add(second))?,
        Polynomial::from_expr(&Expr::add(third))?,
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use num_rational::BigRational;
    use symrs_algebra::RationalFunction;
    use symrs_core::{Expr, Symbol};

    use super::*;

    #[test]
    fn coupled_flow_lifts_and_satisfies_both_beta_equations_through_cubic_order() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let eps = Expr::symbol("eps");
        let flow = RgFlow::new(
            vec![Symbol::new("x"), Symbol::new("y")],
            &[
                Expr::mul([
                    x.clone(),
                    Expr::add([
                        Expr::mul([Expr::integer(-1), eps.clone()]),
                        Expr::mul([Expr::integer(2), x.clone()]),
                        y.clone(),
                        Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), 2).unwrap()]),
                        Expr::mul([Expr::integer(7), Expr::pow(x.clone(), 3).unwrap()]),
                    ]),
                ]),
                Expr::mul([
                    y.clone(),
                    Expr::add([
                        Expr::mul([Expr::integer(-1), eps]),
                        Expr::mul([Expr::integer(3), y.clone()]),
                        Expr::mul([Expr::integer(-1), x]),
                        Expr::mul([Expr::integer(-2), Expr::pow(y, 2).unwrap()]),
                    ]),
                ]),
            ],
        )
        .unwrap();
        let epsilon = Symbol::new("eps");
        let point = flow
            .perturbative_fixed_point(&epsilon, &[q(2, 7), q(3, 7)])
            .unwrap();
        assert_eq!(
            point.coordinates()[0].coefficients(),
            &[q(0, 1), q(2, 7), q(-6, 343)]
        );
        assert_eq!(
            point.coordinates()[1].coefficients(),
            &[q(0, 1), q(3, 7), q(40, 343)]
        );
        assert_eq!(point.leading_determinant(), &q(6, 7));

        let coordinates = point
            .coordinates()
            .iter()
            .map(|coordinate| {
                RationalFunction::from_expr_algebraic(&coordinate.to_expr(&epsilon).unwrap())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        for beta in flow.beta_at(&coordinates).unwrap() {
            let polynomial = beta.to_polynomial().unwrap();
            assert_eq!(polynomial.variables(), std::slice::from_ref(&epsilon));
            assert!(polynomial.terms().all(|(powers, _)| powers[0] >= 4));
        }
    }

    #[test]
    fn exact_fixed_points_and_symbolic_jacobian_keep_declared_coupling_order() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let n = Symbol::new("n");
        let flow = RgFlow::new(
            vec![y.clone(), x.clone()],
            &[
                Expr::add([
                    Expr::symbol("x"),
                    Expr::mul([Expr::integer(-1), Expr::symbol("y")]),
                ]),
                Expr::add([
                    Expr::pow(Expr::symbol("x"), 2).unwrap(),
                    Expr::mul([Expr::integer(-1), Expr::symbol("n")]),
                ]),
            ],
        )
        .unwrap();
        let at = flow.stability_matrix_at(&[q(4, 1), q(3, 1)]).unwrap();
        assert_eq!(at.entries(), &[q(-1, 1), q(1, 1), q(0, 1), q(6, 1)]);
        assert_eq!(
            flow.stability_matrix().unwrap().get(1, 1),
            Some(&q(2, 1).mul(&RationalFunction::variable(x)).unwrap())
        );
        let parameters = HashMap::from([(n, ratio(2, 1))]);
        let roots = flow.fixed_points(&parameters, Default::default()).unwrap();
        assert_eq!(roots.variables(), flow.couplings());
        assert_eq!(roots.solutions().len(), 2);
        let two = symrs::math::RealAlgebraic::from_rational(ratio(2, 1)).unwrap();
        for root in roots.solutions() {
            assert!(root[0].equals(&root[1]).unwrap());
            assert!(root[0].multiply(&root[0]).unwrap().equals(&two).unwrap());
        }
    }

    #[test]
    fn rotated_fixed_points_isolate_all_four_logistic_branches() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = 2 * &x + &y;
        let b = &x - &y;
        let p = &a * (&a - 2);
        let q = &b * (&b - 3);
        let flow = RgFlow::new(
            vec![Symbol::new("x"), Symbol::new("y")],
            &[&p + &q, p - 2 * q],
        )
        .unwrap();
        let mut points = Vec::new();
        for a in [0, 2] {
            for b in [0, 3] {
                points.push([ratio(a + b, 3), ratio(a - 2 * b, 3)]);
            }
        }
        assert_rotated_fixed_points(&flow, points);
    }

    #[test]
    fn rotated_fixed_points_in_three_couplings_keep_declared_order() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let a = &x + &y + &z;
        let b = &x - 2 * &y + &z;
        let c = 2 * &x + &y - &z;
        let p = (&a + 1) * (a - 2);
        let q = &b * (&b - 7);
        let r = (&c + 2) * (c - 4);
        let flow = RgFlow::new(
            vec![Symbol::new("z"), Symbol::new("x"), Symbol::new("y")],
            &[&p + 2 * &q + &r, 3 * &p - &q + 2 * &r, p - 2 * q + 3 * r],
        )
        .unwrap();
        let mut points = Vec::new();
        for a in [-1, 2] {
            for b in [0, 7] {
                for c in [-2, 4] {
                    points.push([
                        ratio(5 * a + b - 3 * c, 9),
                        ratio(a + 2 * b + 3 * c, 9),
                        ratio(a - b, 3),
                    ]);
                }
            }
        }
        assert_rotated_fixed_points(&flow, points);
    }

    fn assert_rotated_fixed_points<const N: usize>(
        flow: &RgFlow,
        mut points: Vec<[BigRational; N]>,
    ) {
        // Each system has a separating projection of degree equal to its point count.
        let limits = RealPolynomialSolverLimits::default();
        let limits = limits.with_algebraic(limits.algebraic.with_max_degree(points.len()));
        let roots = flow.fixed_points(&HashMap::new(), limits).unwrap();
        assert_eq!(roots.variables(), flow.couplings());
        assert_eq!(roots.solutions().len(), points.len());
        for row in roots.solutions() {
            assert_eq!(row.len(), N);
            let mut matching = points.iter().enumerate().filter(|(_, point)| {
                row.iter()
                    .zip(point.iter())
                    .all(|(root, value)| root.isolating_interval().contains(value))
            });
            let (index, _) = matching.next().expect("missing fixed point");
            assert!(matching.next().is_none(), "ambiguous fixed point");
            let point = points.swap_remove(index);
            for (root, value) in row.iter().zip(&point) {
                root.verify_certificate().unwrap();
                assert!(
                    root.compare_rational_with_limits(value, limits.algebraic)
                        .unwrap()
                        .is_eq()
                );
            }
            let values = flow
                .beta_at(&point.map(RationalFunction::from_rational))
                .unwrap();
            assert!(values.iter().all(RationalFunction::is_zero));
        }
    }

    #[test]
    fn bkt_fixed_locus_is_the_entire_zero_fugacity_line() -> Result<(), RgError> {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let couplings = vec![
            x.as_symbol().unwrap().clone(),
            y.as_symbol().unwrap().clone(),
        ];
        let flow = RgFlow::new(couplings, &[-y.pow_i64(2)?, -(&x * &y)])?;
        let locus = flow.fixed_locus(&HashMap::new(), ModuleIdealLimits::default())?;
        assert_eq!(locus, RealFormula::eq_zero(Polynomial::from_expr(&y)?));
        assert!(matches!(
            flow.fixed_points(&HashMap::new(), RealPolynomialSolverLimits::default()),
            Err(RgError::RealSolve(
                RealPolynomialSolveError::NonZeroDimensional
            ))
        ));
        Ok(())
    }

    #[test]
    fn perturbative_solver_rejects_bad_seeds_and_resonance() {
        let x = Expr::symbol("x");
        let eps = Symbol::new("eps");
        let flow =
            RgFlow::new(vec![Symbol::new("x")], &[Expr::pow(x.clone(), 2).unwrap()]).unwrap();
        assert!(matches!(
            flow.perturbative_fixed_point(&eps, &[q(1, 1)]),
            Err(RgError::InvalidLeadingPoint)
        ));
        assert!(matches!(
            flow.perturbative_fixed_point(&eps, &[q(0, 1)]),
            Err(RgError::SingularLeadingPoint)
        ));
        assert!(matches!(
            flow.perturbative_fixed_point(&eps, &[RationalFunction::variable(eps.clone())]),
            Err(RgError::CoordinateDependency { .. })
        ));
        let linear = RgFlow::new(vec![Symbol::new("x")], &[x]).unwrap();
        assert!(matches!(
            linear.perturbative_fixed_point(&eps, &[q(0, 1)]),
            Err(RgError::LowPerturbativeDegree(_))
        ));
    }

    #[test]
    fn wilson_fisher_coefficients_and_scaling_are_identities_in_n() -> Result<(), RgError> {
        let ex = wilson_fisher_exponents()?;
        let n = RationalFunction::variable(Symbol::new("n"));
        let a = n.add(&q(2, 1))?;
        let b = n.add(&q(8, 1))?;
        let eta2 = a.div(&q(2, 1).mul(&b.pow(2)?)?)?;
        let inverse2 = a
            .mul(&q(13, 1).mul(&n)?.add(&q(44, 1))?)?
            .div(&q(2, 1).mul(&b.pow(3)?)?)?
            .neg();
        let nu2 = a
            .mul(&n.pow(2)?.add(&q(23, 1).mul(&n)?)?.add(&q(60, 1))?)?
            .div(&q(8, 1).mul(&b.pow(3)?)?)?;
        assert_eq!(ex.eta.coefficients(), &[q(0, 1), q(0, 1), eta2]);
        assert_eq!(
            ex.nu_inverse.coefficients(),
            &[q(2, 1), a.div(&b)?.neg(), inverse2]
        );
        assert_eq!(
            ex.nu.coefficients(),
            &[q(1, 2), a.div(&q(4, 1).mul(&b)?)?, nu2]
        );
        let one = EpsilonExpansion::constant(q(1, 1));
        let two = EpsilonExpansion::constant(q(2, 1));
        let d = EpsilonExpansion::constant(q(4, 1)).sub(&EpsilonExpansion::indeterminate())?;
        assert_eq!(ex.alpha.add(&two.mul(&ex.beta)?)?.add(&ex.gamma)?, two);
        assert_eq!(ex.beta.mul(&ex.delta.sub(&one)?)?, ex.gamma);
        assert_eq!(ex.nu.mul(&two.sub(&ex.eta)?)?, ex.gamma);
        assert_eq!(ex.alpha.add(&d.mul(&ex.nu)?)?, two);
        Ok(())
    }

    #[test]
    fn ising_wilson_fisher_recovers_two_loop_exponents_and_scaling() {
        let point = wilson_fisher().unwrap();
        assert_at_n(&point.coordinates()[0], 1, [(0, 1), (1, 3), (17, 81)]);
        let exponents = wilson_fisher_exponents().unwrap();
        assert_at_n(&exponents.nu_inverse, 1, [(2, 1), (-1, 3), (-19, 162)]);
        assert_at_n(&exponents.nu, 1, [(1, 2), (1, 12), (7, 162)]);
        assert_at_n(&exponents.eta, 1, [(0, 1), (0, 1), (1, 54)]);
        assert_at_n(&exponents.alpha, 1, [(0, 1), (1, 6), (-29, 324)]);
        assert_at_n(&exponents.beta, 1, [(1, 2), (-1, 6), (1, 162)]);
        assert_at_n(&exponents.gamma, 1, [(1, 1), (1, 6), (25, 324)]);
        assert_at_n(&exponents.delta, 1, [(3, 1), (1, 1), (25, 54)]);
        assert_at_n(
            &wilson_fisher_omega().unwrap(),
            1,
            [(0, 1), (1, 1), (-17, 27)],
        );
    }

    #[test]
    fn cubic_beta_reduces_to_single_ising_beta_at_one_component() {
        let u = RationalFunction::variable(Symbol::new("left"));
        let v = RationalFunction::variable(Symbol::new("right"));
        let parts = cubic_beta()
            .unwrap()
            .beta_at(&[u.clone(), v.clone()])
            .unwrap();
        let isotropic = on_beta().unwrap().beta_at(&[u.add(&v).unwrap()]).unwrap();
        let n_is_one = HashMap::from([(Symbol::new("n"), q(1, 1))]);
        assert_eq!(
            parts[0]
                .add(&parts[1])
                .unwrap()
                .substitute(&n_is_one)
                .unwrap(),
            isotropic[0].substitute(&n_is_one).unwrap()
        );
    }

    #[test]
    fn mixed_three_component_exponents_match_adzhemyan_et_al() {
        let point = cubic_fixed_point(CubicBranch::Mixed).unwrap();
        assert_at_n(&point.coordinates()[0], 3, [(0, 1), (1, 3), (98, 729)]);
        let exponents = cubic_exponents(CubicBranch::Mixed).unwrap();
        // arXiv:1901.02754, Eqs. (26)–(28).
        assert_at_n(&exponents.eta, 3, [(0, 1), (0, 1), (5, 243)]);
        assert_at_n(&exponents.nu_inverse, 3, [(2, 1), (-4, 9), (-383, 2187)]);
        assert_at_n(&exponents.gamma, 3, [(1, 1), (2, 9), (277, 2187)]);
    }

    #[test]
    fn mixed_and_decoupled_branches_are_dual_at_two_components() {
        let n_two = HashMap::from([(Symbol::new("n"), ratio(2, 1))]);
        let decoupled = cubic_exponents(CubicBranch::DecoupledIsing).unwrap();
        let mixed = cubic_exponents(CubicBranch::Mixed).unwrap();
        for (a, b) in [(&mixed.eta, &decoupled.eta), (&mixed.nu, &decoupled.nu)] {
            for (a, b) in a.coefficients().iter().zip(b.coefficients()) {
                assert_eq!(a.evaluate(&n_two).unwrap(), b.evaluate(&n_two).unwrap());
            }
        }
        let [radial, other] = cubic_stability_exponents(CubicBranch::Mixed).unwrap();
        let [u, v] = cubic_stability_exponents(CubicBranch::DecoupledIsing).unwrap();
        for (a, b) in [(&radial, &v), (&other, &u)] {
            for (a, b) in a.coefficients().iter().zip(b.coefficients()) {
                assert_eq!(a.evaluate(&n_two).unwrap(), b.evaluate(&n_two).unwrap());
            }
        }
    }

    #[test]
    fn isotropic_anisotropy_is_marginal_on_the_perturbed_threshold() {
        let [radial, anisotropy] = cubic_stability_exponents(CubicBranch::Isotropic).unwrap();
        assert_eq!(radial, wilson_fisher_omega().unwrap());
        assert_at_n(&anisotropy, 4, [(0, 1), (0, 1), (-1, 6)]);
        let [_, mixed_anisotropy] = cubic_stability_exponents(CubicBranch::Mixed).unwrap();
        for (n, isotropic, mixed) in [
            (3, ratio(1, 11), ratio(-1, 9)),
            (5, ratio(-1, 13), ratio(1, 15)),
        ] {
            let point = HashMap::from([(Symbol::new("n"), ratio(n, 1))]);
            assert_eq!(
                anisotropy.coefficients()[1].evaluate(&point).unwrap(),
                isotropic
            );
            assert_eq!(
                mixed_anisotropy.coefficients()[1].evaluate(&point).unwrap(),
                mixed
            );
        }
        let threshold = cubic_crossover_threshold().unwrap();
        assert_eq!(
            threshold,
            Expr::add([
                Expr::integer(4),
                Expr::mul([Expr::integer(-2), Expr::symbol("epsilon")])
            ])
        );
    }

    #[test]
    fn raw_three_loop_profile_retains_exact_zeta_and_scalar_coefficients() {
        let one = Expr::integer(1);
        let zero = Expr::integer(0);
        let profile = on_profile(&one, &one, &zero);
        let zeta_three = Expr::apply("zeta", [Expr::integer(3)]);
        let expected = Expr::add([
            Expr::from_normalized_rational(ratio(371, 24)),
            Expr::mul([Expr::integer(12), zeta_three]),
        ]);
        assert_eq!(profile.beta[0], expected);
        assert_eq!(profile.gamma_phi.as_rational(), Some(&ratio(1, 48)));
        assert_eq!(
            profile.gamma_mass_squared.as_rational(),
            Some(&ratio(11, 3))
        );
    }

    #[test]
    fn raw_three_loop_profile_respects_n_two_coupling_symmetry() {
        let u = Expr::symbol("u");
        let v = Expr::symbol("v");
        let eps = Expr::symbol("epsilon");
        let two = Expr::integer(2);
        let scale = Expr::from_normalized_rational(ratio(3, 2));
        let negate = Expr::integer(-1);
        let raw = cubic_profile(&two, &u, &v, &eps);
        let mix = cubic_profile(
            &two,
            &Expr::add([u.clone(), Expr::mul([scale.clone(), v.clone()])]),
            &Expr::mul([negate.clone(), v]),
            &eps,
        );
        let transformed_beta_u =
            Expr::add([raw.beta[0].clone(), Expr::mul([scale, raw.beta[1].clone()])]);
        let transformed_beta_v = Expr::mul([negate, raw.beta[1].clone()]);
        for (a, b) in [
            (mix.beta[0].clone(), transformed_beta_u),
            (mix.beta[1].clone(), transformed_beta_v),
            (mix.gamma_phi, raw.gamma_phi),
            (mix.gamma_mass_squared, raw.gamma_mass_squared),
        ] {
            let difference = Expr::add([a, Expr::mul([Expr::integer(-1), b])]);
            // Treat zeta(3) as an independent algebraic indeterminate, not a numerical approximation.
            #[allow(clippy::mutable_key_type)]
            let replacements = HashMap::from([(
                Expr::apply("zeta", [Expr::integer(3)]),
                Expr::symbol("zeta3"),
            )]);
            let polynomial = symrs_core::substitute(&difference, &replacements).unwrap();
            assert!(
                symrs_algebra::Polynomial::from_expr(&polynomial)
                    .unwrap()
                    .is_zero()
            );
        }
    }

    fn assert_at_n(expansion: &EpsilonExpansion, n: i64, expected: [(i64, i64); 3]) {
        let point = HashMap::from([(Symbol::new("n"), ratio(n, 1))]);
        for (coefficient, (num, den)) in expansion.coefficients().iter().zip(expected) {
            assert_eq!(coefficient.evaluate(&point).unwrap(), ratio(num, den));
        }
    }

    fn q(numerator: i64, denominator: i64) -> RationalFunction {
        RationalFunction::from_rational(ratio(numerator, denominator))
    }

    fn ratio(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
