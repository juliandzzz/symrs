//! Shared exact operations on the graph's two Schwinger forms.

use symrs_algebra::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, Monomial, MonomialOrder, Polynomial,
    PolynomialError,
};
use symrs_core::{Expr, Symbol};

use crate::SymanzikPolynomials;

impl SymanzikPolynomials {
    pub(super) fn lee_pomeransky(&self) -> Polynomial {
        self.u().add(self.f())
    }

    pub(super) fn landau_ring(&self, parameters: &[&Symbol]) -> Option<(u64, LandauRing<'_>)> {
        let f = self.f();
        if f.is_zero() {
            return None;
        }
        let (u_powers, _) = self.u().terms().next()?;
        let loop_order = u_powers.iter().copied().map(u64::from).sum();
        let kinematics: Vec<_> = f
            .variables()
            .iter()
            .filter(|x| !parameters.contains(x))
            .cloned()
            .collect();
        if kinematics.is_empty() {
            return None;
        }
        Some((
            loop_order,
            LandauRing::new(self.u(), f, parameters.len(), kinematics),
        ))
    }
}

/// Common lex ring for all torus charts. Inverse first, active coordinates
/// next and kinematics last: one lex basis already gives the elimination ideal.
pub(super) struct LandauRing<'a> {
    u: &'a Polynomial,
    f: &'a Polynomial,
    inverse: Symbol,
    coordinates: Vec<Symbol>,
    kinematics: Vec<Symbol>,
    original: Vec<Symbol>,
}

impl<'a> LandauRing<'a> {
    fn new(u: &'a Polynomial, f: &'a Polynomial, arity: usize, kinematics: Vec<Symbol>) -> Self {
        let mut names = (0..).map(|i: usize| Symbol::new(format!("symrs::landau::{i:016x}")));
        Self {
            u,
            f,
            inverse: names.next().expect("infinite name supply"),
            coordinates: names.by_ref().take(arity).collect(),
            kinematics: names.take(kinematics.len()).collect(),
            original: kinematics,
        }
    }

    /// On a parameter torus, a monomial is a unit if its coefficient is a
    /// nonzero rational, not a polynomial in the kinematics.
    pub fn is_torus_unit(&self, polynomial: &Polynomial) -> bool {
        polynomial.term_count() == 1
            && polynomial.terms().all(|(powers, _)| {
                polynomial
                    .variables()
                    .iter()
                    .zip(powers)
                    .all(|(v, e)| v < &self.kinematics[0] || *e == 0)
            })
    }

    pub fn inverse_relation(&self, nonzero: Expr) -> Result<Polynomial, PolynomialError> {
        Polynomial::from_expr(&Expr::add([
            Expr::mul([Expr::symbol(self.inverse.name()), nonzero]),
            Expr::integer(-1),
        ]))
    }

    /// A positive-dimensional boundary can be much cheaper in graded order.
    /// If every basis row with a kinematic leading monomial is itself kinematic,
    /// division of any kinematic input stays in the subring. Otherwise use lex.
    pub fn contract(
        &self,
        generators: Vec<Polynomial>,
        limits: GroebnerLimits,
        prefer_graded: bool,
    ) -> Result<Vec<Polynomial>, GroebnerBasisError> {
        let generators = if prefer_graded {
            let basis =
                GroebnerBasis::compute_with_order(generators, MonomialOrder::Grevlex, limits)?;
            let variables: Vec<_> = std::iter::once(&self.inverse)
                .chain(&self.coordinates)
                .chain(&self.kinematics)
                .cloned()
                .collect();
            let initial = basis
                .leading_monomials(&variables)
                .expect("chart contains all variables");
            let kinematic_heads = initial
                .iter()
                .filter(|powers| powers[..=self.coordinates.len()].iter().all(|e| *e == 0))
                .count();
            let equations = self.eliminants(&basis);
            if equations.len() == kinematic_heads {
                return Ok(equations);
            }
            basis.cloned_polynomials_where(|_| true)
        } else {
            generators
        };
        let basis = GroebnerBasis::compute_with_limits(generators, limits)?;
        Ok(self.eliminants(&basis))
    }

    /// Restore the pure kinematic rows to the original ring.
    fn eliminants(&self, basis: &GroebnerBasis) -> Vec<Polynomial> {
        let mut equations = basis
            .cloned_polynomials_where(|p| p.variables().iter().all(|v| v >= &self.kinematics[0]));
        for equation in &mut equations {
            for variable in &mut equation.variables {
                let position = self
                    .kinematics
                    .binary_search(variable)
                    .expect("eliminated chart coordinates");
                *variable = self.original[position].clone();
            }
        }
        equations
    }

    /// Sort by incidences before fixing a projective chart. Ties need not have
    /// a unique order: cache hits always compare both polynomials exactly.
    pub fn chart(&self, active: &[&Symbol]) -> Option<(Polynomial, Polynomial)> {
        let n = active.len();
        let coordinates = &self.coordinates[..n];
        let u = self.restrict(self.u, active, coordinates.to_vec());
        if u.is_zero() {
            return None;
        }
        let f = self.restrict(self.f, active, [coordinates, &self.kinematics].concat());
        // A system independent of kinematics has either empty or dense projection.
        let depends = |powers: &[u32]| powers[n..].iter().any(|&p| p > 0);
        if !f.terms().any(|(powers, _)| depends(powers)) {
            return None;
        }
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by_cached_key(|&i| {
            let weight = |p: &Polynomial, symbolic: bool| {
                p.terms()
                    .filter(|(powers, _)| !symbolic || depends(powers))
                    .map(|(powers, _)| u64::from(powers[i]))
                    .sum::<u64>()
            };
            (weight(&f, true), weight(&u, false), weight(&f, false))
        });
        Some((chart_at_one(u, &order), chart_at_one(f, &order)))
    }

    fn restrict(
        &self,
        polynomial: &Polynomial,
        active: &[&Symbol],
        variables: Vec<Symbol>,
    ) -> Polynomial {
        let slots: Vec<_> = polynomial
            .variables()
            .iter()
            .map(|symbol| {
                active.iter().position(|v| *v == symbol).or_else(|| {
                    self.original
                        .binary_search(symbol)
                        .ok()
                        .map(|i| active.len() + i)
                })
            })
            .collect();
        let terms = polynomial
            .terms()
            .filter_map(|(powers, coefficient)| {
                let mut projected = vec![0; variables.len()];
                for (&power, slot) in powers.iter().zip(&slots) {
                    if power != 0 {
                        projected[(*slot)?] = power;
                    }
                }
                Some((Monomial(projected.into_boxed_slice()), coefficient.clone()))
            })
            .collect();
        Polynomial { variables, terms }
    }
}

// Drop the first coordinate in `order`. Its exponent is fixed by homogeneity,
// so distinct monomials remain distinct after taking the chart.
fn chart_at_one(mut p: Polynomial, order: &[usize]) -> Polynomial {
    p.variables.remove(order.len() - 1);
    p.terms = p
        .terms
        .into_iter()
        .map(|(powers, coefficient)| {
            let free = order[1..].iter().map(|&i| powers.0[i]);
            let kinetics = powers.0[order.len()..].iter().copied();
            (Monomial(free.chain(kinetics).collect()), coefficient)
        })
        .collect();
    p
}
