//! Exact finite Weyl products in one canonical phase plane.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs::math::calculus::{DifferentiationError, differentiate};
use symrs_core::{
    DomainCondition, ExactConstant, Expr, ExprError, ExprView, IntoSymbol, RewriteRule, Symbol,
    expand, rewrite_bottom_up,
};
use thiserror::Error;

const MAX_MIXED_PRODUCT_ORDER: u32 = 16;
const MAX_MIXED_DERIVATIVE_NODES: usize = 4_096;

/// An ordered pair of distinct canonical coordinates `(x, p)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhasePlane([Symbol; 2]);

/// A differential operator in non-divergence form: each coefficient multiplies
/// the derivative on its right, without being differentiated itself.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhaseSpaceOperator {
    plane: PhasePlane,
    terms: BTreeMap<[u32; 2], Expr>,
    conditions: Vec<DomainCondition>,
}

/// An invalid phase plane, polynomial, or symbolic operation.
#[derive(Debug, Error)]
pub enum MoyalError {
    #[error("position and momentum must be distinct symbols")]
    RepeatedCoordinate,
    #[error("expression is not polynomial in the canonical coordinates: {0}")]
    NotPolynomial(Expr),
    #[error("polynomial degree exceeds the supported exponent range")]
    DegreeOverflow,
    #[error("mixed Weyl product exceeds derivative order {MAX_MIXED_PRODUCT_ORDER}")]
    MixedOrderLimit,
    #[error("mixed Weyl derivative exceeds {MAX_MIXED_DERIVATIVE_NODES} expression nodes")]
    MixedDerivativeLimit,
    #[error("hbar must be independent of position and momentum")]
    VariableHbar,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

impl PhasePlane {
    /// Constructs a phase plane from its coordinate symbols.
    pub fn new(x: impl IntoSymbol, p: impl IntoSymbol) -> Result<Self, MoyalError> {
        let [x, p] = [x.into_symbol(), p.into_symbol()];
        if x == p {
            return Err(MoyalError::RepeatedCoordinate);
        }
        Ok(Self([x, p]))
    }

    /// Returns the canonical coordinate expressions in `(x, p)` order.
    pub fn coordinates(&self) -> [Expr; 2] {
        self.0.each_ref().map(|symbol| Expr::symbol(symbol.name()))
    }

    /// Evaluates `f ⋆ g` exactly, including complex terms. Only `x` and `p`
    /// are differentiated. At least one operand must be polynomial in those
    /// coordinates. A mixed product supports up to 16 derivative orders and
    /// 4096 expression nodes per distinct mixed derivative.
    pub fn star(&self, f: &Expr, g: &Expr, hbar: &Expr) -> Result<Expr, MoyalError> {
        self.product(f, g, hbar, Product::Star)
    }

    /// Evaluates `f ⋆ g − g ⋆ f` exactly using only odd derivative orders.
    pub fn commutator(&self, f: &Expr, g: &Expr, hbar: &Expr) -> Result<Expr, MoyalError> {
        let bracket = self.bracket(f, g, hbar)?;
        Ok(expand_complex(&Expr::mul([
            imaginary_unit(),
            hbar.clone(),
            bracket,
        ]))?)
    }

    /// Evaluates the Moyal bracket, including its polynomial continuation at
    /// `hbar = 0`, which is the ordinary Poisson bracket.
    pub fn bracket(&self, f: &Expr, g: &Expr, hbar: &Expr) -> Result<Expr, MoyalError> {
        self.product(f, g, hbar, Product::Bracket)
    }

    /// Constructs the exact Wigner evolution operator `W ↦ {{H, W}}` from the
    /// polynomial Weyl symbol of `H`. The state `W` need not be polynomial.
    pub fn hamiltonian_flow(
        &self,
        hamiltonian: &Expr,
        hbar: &Expr,
    ) -> Result<PhaseSpaceOperator, MoyalError> {
        self.require_constant_hbar(hbar)?;
        let polynomial = Polynomial::from_expr(hamiltonian, &self.0)?;
        let mut operator = PhaseSpaceOperator::zero(self);
        operator.add_conditions(hamiltonian.domain_conditions());
        operator.add_conditions(hbar.domain_conditions());
        for n in (1..=polynomial.degree).step_by(2) {
            let prefactor = Product::Bracket.prefactor(n, hbar)?;
            for (left, right, weight) in contractions(n) {
                let derivative = polynomial.partial(left, &self.0)?;
                operator.add_term(
                    right,
                    expand(&Expr::mul([prefactor.clone(), weight, derivative]))?,
                );
            }
        }
        Ok(operator)
    }

    pub(super) fn depends_on_coordinates(&self, expression: &Expr) -> bool {
        depends_on_plane(expression, &self.0)
    }

    fn product(
        &self,
        f: &Expr,
        g: &Expr,
        hbar: &Expr,
        product: Product,
    ) -> Result<Expr, MoyalError> {
        self.require_constant_hbar(hbar)?;
        let left = Polynomial::from_expr(f, &self.0);
        let right = Polynomial::from_expr(g, &self.0);
        let (polynomial, other, reversed) = match (left, right) {
            (Ok(left), Ok(right)) => (left, Ok(right), false),
            (Ok(left), Err(MoyalError::NotPolynomial(_))) => (left, Err(g), false),
            (Err(MoyalError::NotPolynomial(_)), Ok(right)) => (right, Err(f), true),
            (Err(error), _) | (_, Err(error)) => return Err(error),
        };
        let max_order = match &other {
            Ok(other) => polynomial.degree.min(other.degree),
            Err(_) if polynomial.degree > MAX_MIXED_PRODUCT_ORDER => {
                return Err(MoyalError::MixedOrderLimit);
            }
            Err(_) => polynomial.degree,
        };
        let (start, step) = match product {
            Product::Star => (0, 1),
            Product::Bracket => (1, 2),
        };
        let mut operator = PhaseSpaceOperator::zero(self);
        for n in (start..=max_order).step_by(step) {
            let prefactor = product.prefactor(n, hbar)?;
            for (left_order, right_order, weight) in contractions(n) {
                let (known_order, other_order) = if reversed {
                    (right_order, left_order)
                } else {
                    (left_order, right_order)
                };
                let derivative = polynomial.partial(known_order, &self.0)?;
                operator.add_term(
                    other_order,
                    Expr::mul([prefactor.clone(), weight, derivative]),
                );
            }
        }
        let contracted = match other {
            Ok(other) => operator.apply_with(|orders| Ok(other.partial(orders, &self.0)?))?,
            Err(other) => operator.apply_symbolic(other, Some(MAX_MIXED_DERIVATIVE_NODES))?,
        };
        let result = expand_complex(&contracted)?;
        Ok(result.with_conditions(
            [f, g, hbar]
                .into_iter()
                .flat_map(|expr| expr.domain_conditions().iter().cloned()),
        ))
    }

    fn require_constant_hbar(&self, hbar: &Expr) -> Result<(), MoyalError> {
        if self.depends_on_coordinates(hbar) {
            Err(MoyalError::VariableHbar)
        } else {
            Ok(())
        }
    }
}

impl PhaseSpaceOperator {
    /// Canonical coordinate expressions for the operator’s ordered derivatives.
    #[must_use]
    pub fn coordinates(&self) -> [Expr; 2] {
        self.plane.coordinates()
    }

    /// Returns the domain conditions shared by the differential operator.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }

    /// Iterates over coefficients with their `(x, p)` derivative orders.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = ([u32; 2], &Expr)> {
        self.terms
            .iter()
            .map(|(&orders, coefficient)| (orders, coefficient))
    }

    /// Returns the maximal total derivative order, or zero for the zero operator.
    pub fn order(&self) -> u32 {
        self.terms.keys().map(|[dx, dp]| dx + dp).max().unwrap_or(0)
    }

    /// Discards derivative terms above the specified total order.
    pub fn truncated(&self, order: u32) -> Self {
        let mut operator = self.clone();
        operator.terms.retain(|[dx, dp], _| dx + dp <= order);
        operator
    }

    /// Applies this operator to an expression supported by the CAS differentiator.
    pub fn apply(&self, state: &Expr) -> Result<Expr, MoyalError> {
        self.apply_symbolic(state, None)
    }

    fn apply_symbolic(&self, state: &Expr, node_limit: Option<usize>) -> Result<Expr, MoyalError> {
        let check_size = |value: &Expr| {
            if node_limit.is_some_and(|limit| value.node_count() > limit) {
                return Err(MoyalError::MixedDerivativeLimit);
            }
            Ok(())
        };
        check_size(state)?;
        let mut partials = BTreeMap::from([([0, 0], state.clone())]);
        let applied = self.apply_with(|[dx, dp]| {
            let mut derivative = state.clone();
            for orders in (1..=dx).map(|x| [x, 0]).chain((1..=dp).map(|p| [dx, p])) {
                derivative = match partials.entry(orders) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.get().clone(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let axis = usize::from(orders[1] > 0);
                        let value = differentiate(&derivative, &self.plane.0[axis])?;
                        check_size(&value)?;
                        entry.insert(value).clone()
                    }
                };
            }
            Ok(derivative)
        })?;
        Ok(applied.with_conditions(state.domain_conditions().iter().cloned()))
    }

    fn apply_with(
        &self,
        mut partial: impl FnMut([u32; 2]) -> Result<Expr, MoyalError>,
    ) -> Result<Expr, MoyalError> {
        let terms = self
            .terms()
            .map(|(orders, coefficient)| Ok(coefficient * partial(orders)?))
            .collect::<Result<Vec<_>, MoyalError>>()?;
        Ok(Expr::add(terms).with_conditions(self.conditions.iter().cloned()))
    }

    pub(super) fn zero(plane: &PhasePlane) -> Self {
        Self {
            plane: plane.clone(),
            terms: BTreeMap::new(),
            conditions: Vec::new(),
        }
    }

    pub(super) fn add_term(&mut self, order: [u32; 2], coefficient: Expr) {
        self.add_conditions(coefficient.domain_conditions());
        let coefficient = coefficient.without_conditions();
        let sum = match self.terms.remove(&order) {
            Some(previous) => Expr::add([previous, coefficient]),
            None => coefficient,
        };
        if !sum.is_zero() {
            self.terms.insert(order, sum);
        }
    }

    fn add_conditions(&mut self, conditions: &[DomainCondition]) {
        self.conditions.extend_from_slice(conditions);
        self.conditions.sort_unstable();
        self.conditions.dedup();
    }
}

#[derive(Clone, Copy)]
enum Product {
    Star,
    Bracket,
}

impl Product {
    fn prefactor(self, n: u32, hbar: &Expr) -> Result<Expr, ExprError> {
        let (exponent, phase) = match self {
            Self::Star => (n, n % 4),
            Self::Bracket => (n - 1, (n - 1) % 4),
        };
        let phase = unit_phase(phase as u8);
        match exponent {
            0 => Ok(phase),
            _ => Ok(Expr::mul([
                phase,
                Expr::rational(1, BigInt::from(2).pow(exponent))?,
                Expr::pow(hbar.clone(), exponent)?,
            ])),
        }
    }
}

fn contractions(n: u32) -> impl Iterator<Item = ([u32; 2], [u32; 2], Expr)> {
    let factorial = (1..=n).map(BigInt::from).product::<BigInt>();
    let mut binomial = BigInt::from(1);
    (0..=n).map(move |k| {
        let numerator = if k % 2 == 0 {
            binomial.clone()
        } else {
            -&binomial
        };
        binomial = (&binomial * (n - k)) / (u64::from(k) + 1);
        let weight = Expr::from_normalized_rational(BigRational::new(numerator, factorial.clone()));
        ([n - k, k], [k, n - k], weight)
    })
}

fn expand_complex(expression: &Expr) -> Result<Expr, ExprError> {
    rewrite_bottom_up(&expand(expression)?, &ImaginaryPowers)
}

struct ImaginaryPowers;

impl RewriteRule for ImaginaryPowers {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Pow { base, exponent } = expression.view() else {
            return None;
        };
        if *base != imaginary_unit() {
            return None;
        }
        let phase: BigInt = (exponent % 4_u8 + 4_u8) % 4_u8;
        Some(unit_phase(phase.to_u8()?))
    }
}

fn unit_phase(phase: u8) -> Expr {
    match phase {
        0 => Expr::integer(1),
        1 => imaginary_unit(),
        2 => Expr::integer(-1),
        _ => Expr::mul([Expr::integer(-1), imaginary_unit()]),
    }
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

struct Polynomial {
    terms: Vec<Monomial>,
    degree: u32,
}

struct Monomial {
    powers: [u32; 2],
    coefficient: Expr,
}

impl Polynomial {
    fn from_expr(expression: &Expr, plane: &[Symbol; 2]) -> Result<Self, MoyalError> {
        let expanded = expand(expression)?;
        let terms = match expanded.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(&expanded),
        };
        let mut degree = 0;
        let mut monomials = Vec::with_capacity(terms.len());
        for term in terms {
            let monomial = Monomial::from_expr(term, plane)?;
            degree = degree.max(checked_sum(monomial.powers[0], monomial.powers[1])?);
            monomials.push(monomial);
        }
        Ok(Self {
            terms: monomials,
            degree,
        })
    }

    fn partial(&self, orders: [u32; 2], plane: &[Symbol; 2]) -> Result<Expr, ExprError> {
        let mut terms = Vec::new();
        for term in &self.terms {
            let Some(x) = term.powers[0].checked_sub(orders[0]) else {
                continue;
            };
            let Some(p) = term.powers[1].checked_sub(orders[1]) else {
                continue;
            };
            let falling_factorial = (x..term.powers[0])
                .chain(p..term.powers[1])
                .map(|k| BigInt::from(k) + 1)
                .product::<BigInt>();
            let mut factors = vec![Expr::integer(falling_factorial), term.coefficient.clone()];
            for (symbol, power) in plane.iter().zip([x, p]) {
                if power > 0 {
                    factors.push(Expr::pow(Expr::symbol(symbol.name()), power)?);
                }
            }
            terms.push(Expr::mul(factors));
        }
        Ok(Expr::add(terms))
    }
}

impl Monomial {
    fn from_expr(expression: &Expr, plane: &[Symbol; 2]) -> Result<Self, MoyalError> {
        let factors = match expression.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(expression),
        };
        let mut powers = [0; 2];
        let mut coefficient = Vec::new();
        for factor in factors {
            let symbol = match factor.view() {
                ExprView::Pow { base, .. } => base.as_symbol(),
                _ => factor.as_symbol(),
            };
            if let Some(axis) = plane
                .iter()
                .position(|coordinate| symbol == Some(coordinate))
            {
                let power = match factor.view() {
                    ExprView::Pow { exponent, .. } if exponent.is_negative() => {
                        return Err(MoyalError::NotPolynomial(factor.clone()));
                    }
                    ExprView::Pow { exponent, .. } => {
                        exponent.to_u32().ok_or(MoyalError::DegreeOverflow)?
                    }
                    _ => 1,
                };
                powers[axis] = checked_sum(powers[axis], power)?;
            } else if depends_on_plane(factor, plane) {
                return Err(MoyalError::NotPolynomial(factor.clone()));
            } else {
                coefficient.push(factor.clone());
            }
        }
        Ok(Self {
            powers,
            coefficient: Expr::mul(coefficient)
                .with_conditions(expression.domain_conditions().iter().cloned()),
        })
    }
}

fn depends_on_plane(expression: &Expr, plane: &[Symbol; 2]) -> bool {
    expression
        .as_symbol()
        .is_some_and(|symbol| plane.contains(symbol))
        || expression
            .children()
            .iter()
            .any(|child| depends_on_plane(child, plane))
}

fn checked_sum(a: u32, b: u32) -> Result<u32, MoyalError> {
    a.checked_add(b).ok_or(MoyalError::DegreeOverflow)
}

#[cfg(test)]
mod tests {
    use symrs_core::{int, rat, sym};

    use super::*;

    #[test]
    fn elementary_weyl_algebra_is_exact() -> Result<(), MoyalError> {
        let plane = PhasePlane::new("x", "p")?;
        let [x, p] = plane.coordinates();
        let hbar = sym("hbar");
        let ihbar = Expr::mul([imaginary_unit(), hbar.clone()]);
        assert_eq!(plane.commutator(&x, &p, &hbar)?, ihbar);
        assert_eq!(
            plane.commutator(&p, &x, &hbar)?,
            Expr::mul([int(-1), ihbar.clone()])
        );
        assert_eq!(plane.bracket(&x, &p, &int(0))?, int(1));

        let x2 = Expr::pow(x.clone(), 2)?;
        let p2 = Expr::pow(p.clone(), 2)?;
        let second_order = Expr::mul([rat(-1, 2)?, Expr::pow(hbar.clone(), 2)?]);
        let first_order = Expr::mul([int(2), ihbar, x, p]);
        assert_eq!(
            plane.star(&x2, &p2, &hbar)?,
            Expr::add([
                Expr::mul([x2.clone(), p2.clone()]),
                first_order,
                second_order
            ])
        );
        Ok(())
    }

    #[test]
    fn star_product_is_associative_with_symbolic_coefficients() -> Result<(), MoyalError> {
        let plane = PhasePlane::new("x", "p")?;
        let [x, p] = plane.coordinates();
        let a = Expr::apply("GivenCoefficient", [sym("t")]);
        let b = Expr::pow(Expr::add([x.clone(), p.clone()]), 2)?;
        let c = Expr::mul([a, x.clone(), p]);
        let hbar = sym("hbar");
        let left = plane.star(&plane.star(&x, &b, &hbar)?, &c, &hbar)?;
        let right = plane.star(&x, &plane.star(&b, &c, &hbar)?, &hbar)?;
        assert_eq!(left, right);
        Ok(())
    }

    #[test]
    fn liouville_has_no_harmonic_but_nonzero_quartic_correction() -> Result<(), MoyalError> {
        let plane = PhasePlane::new("x", "p")?;
        let [x, p] = plane.coordinates();
        let hbar = sym("hbar");
        let h2 = Expr::mul([
            rat(1, 2)?,
            Expr::add([Expr::pow(x.clone(), 2)?, Expr::pow(p.clone(), 2)?]),
        ]);
        let harmonic = plane.hamiltonian_flow(&h2, &hbar)?;
        assert_eq!(
            harmonic
                .terms()
                .map(|(order, expr)| (order, expr.clone()))
                .collect::<BTreeMap<_, _>>(),
            BTreeMap::from([
                ([0, 1], x.clone()),
                ([1, 0], Expr::mul([int(-1), p.clone()])),
            ])
        );
        let quartic = plane.hamiltonian_flow(&Expr::pow(x.clone(), 4)?, &hbar)?;
        let w = Expr::mul([x.clone(), Expr::pow(p.clone(), 3)?]);
        let expected = Expr::add([
            Expr::mul([int(12), Expr::pow(x.clone(), 4)?, Expr::pow(p, 2)?]),
            Expr::mul([int(-6), Expr::pow(hbar, 2)?, Expr::pow(x, 2)?]),
        ]);
        assert_eq!(expand(&quartic.apply(&w)?)?, expected);
        Ok(())
    }

    #[test]
    fn mixed_weyl_product_terminates_and_keeps_operand_order() -> Result<(), MoyalError> {
        let plane = PhasePlane::new("x", "p")?;
        let [x, p] = plane.coordinates();
        let i = imaginary_unit();
        let wave = Expr::apply("exp", [i.clone() * x.clone()]);
        let shifted = |offset| expand(&(wave.clone() * (p.clone() + offset)));
        assert_eq!(plane.star(&wave, &p, &int(1))?, shifted(rat(-1, 2)?)?);
        assert_eq!(plane.star(&p, &wave, &int(1))?, shifted(rat(1, 2)?)?);
        assert_eq!(plane.commutator(&wave, &p, &int(1))?, -&wave);
        assert_eq!(plane.bracket(&wave, &p, &int(0))?, i * &wave);
        assert_eq!(
            plane.star(&wave, &Expr::pow(p.clone(), 2)?, &int(1))?,
            expand(&(wave.clone() * Expr::pow(&p + rat(-1, 2)?, 2)?))?
        );
        let opaque = Expr::apply("unknown", [x]);
        assert_eq!(plane.star(&opaque, &int(3), &int(1))?, 3 * &opaque);
        assert!(matches!(
            plane.star(&wave, &Expr::pow(p, MAX_MIXED_PRODUCT_ORDER + 1)?, &int(1)),
            Err(MoyalError::MixedOrderLimit)
        ));
        Ok(())
    }

    #[test]
    fn enforces_polynomial_truncation_and_constant_hbar() -> Result<(), MoyalError> {
        assert!(matches!(
            PhasePlane::new("q", "q"),
            Err(MoyalError::RepeatedCoordinate)
        ));
        let plane = PhasePlane::new("q", "p")?;
        let [q, p] = plane.coordinates();
        assert!(matches!(
            plane.star(
                &Expr::apply("Sin", [q.clone()]),
                &Expr::apply("exp", [p.clone()]),
                &int(1)
            ),
            Err(MoyalError::NotPolynomial(_))
        ));
        assert!(matches!(
            plane.star(&q, &p, &q),
            Err(MoyalError::VariableHbar)
        ));
        Ok(())
    }

    #[test]
    fn vanishing_flow_preserves_the_hamiltonian_domain() -> Result<(), MoyalError> {
        let plane = PhasePlane::new("x", "p")?;
        let parameter = sym("parameter");
        let inverse = Expr::pow(parameter.clone(), -1)?;
        let generator = plane.hamiltonian_flow(&inverse, &int(1))?;
        assert_eq!(generator.terms().len(), 0);
        assert_eq!(
            generator.domain_conditions(),
            &[DomainCondition::NonZero(parameter)]
        );
        let applied = generator.apply(&plane.coordinates()[0])?;
        assert_eq!(applied.without_conditions(), int(0));
        assert_eq!(applied.domain_conditions(), generator.domain_conditions());
        Ok(())
    }
}
