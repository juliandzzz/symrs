//! Bounded formal scalar symbol calculus on a real cotangent chart.

use crate::math::simplify::complex_simplification::complex_conjugate;
use crate::math::solving::real_geometry::{CadLimits, GeometryError};
use crate::{
    AssumptionError, Assumptions, DifferentiationError, ExactConstant, Expr, ExprError, Predicate,
    Symbol, differentiate,
};
pub use classical::ClassicalSymbol;
use num_bigint::BigInt;
use num_rational::BigRational;
use std::collections::BTreeSet;
use std::ops::RangeInclusive;
use thiserror::Error;

mod classical;

/// Quantization with the phase convention `D_x = -i ∂_x`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Quantization {
    KohnNirenberg,
    Weyl,
}

/// Independent real position and frequency coordinates, paired by index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhaseSpace {
    pairs: Vec<(Symbol, Symbol)>,
}

impl PhaseSpace {
    /// Constructs a nonempty chart; all variables across all pairs must be distinct.
    pub fn new(pairs: Vec<(Symbol, Symbol)>) -> Result<Self, PseudodiffError> {
        if pairs.is_empty() || pairs.len() > 32 {
            return Err(PseudodiffError::InvalidChart);
        }
        let variables: BTreeSet<_> = pairs.iter().flat_map(|(x, xi)| [x, xi]).collect();
        if variables.len() != 2 * pairs.len() {
            return Err(PseudodiffError::InvalidChart);
        }
        Ok(Self { pairs })
    }

    pub fn pairs(&self) -> &[(Symbol, Symbol)] {
        &self.pairs
    }

    /// Composes two symbols, retaining all bidifferential terms through total order `order`.
    /// The Weyl product uses `(-i/2)(∂ξ⊗∂x − ∂x⊗∂ξ)`.
    pub fn compose(
        &self,
        left: &Expr,
        right: &Expr,
        quantization: Quantization,
        order: usize,
        limits: PseudodiffLimits,
    ) -> Result<Expr, PseudodiffError> {
        self.composition_terms(
            left,
            right,
            quantization,
            0..=order,
            &mut Work::new(order, limits)?,
        )
    }

    /// Returns the formal adjoint with respect to Lebesgue measure. Weyl adjoints
    /// are conjugates; Kohn–Nirenberg adjoints include the mixed derivative terms
    /// through `order`. Symbols outside the chart are not presumed real.
    pub fn formal_adjoint(
        &self,
        symbol: &Expr,
        quantization: Quantization,
        order: usize,
        limits: PseudodiffLimits,
    ) -> Result<Expr, PseudodiffError> {
        let mut work = Work::new(order, limits)?;
        let assumptions = real_assumptions(self.pairs().iter().flat_map(|(x, xi)| [x, xi]))?;
        let degree = if quantization == Quantization::Weyl {
            0
        } else {
            order
        };
        Expansion::new(self.pairs(), quantization, 0..=degree, &mut work)
            .evaluate(Operands::Adjoint(symbol.clone(), &assumptions))
    }

    fn composition_terms(
        &self,
        left: &Expr,
        right: &Expr,
        quantization: Quantization,
        orders: RangeInclusive<usize>,
        work: &mut Work,
    ) -> Result<Expr, PseudodiffError> {
        Expansion::new(self.pairs(), quantization, orders, work)
            .evaluate(Operands::Product(left.clone(), right.clone()))
    }
}

/// Work limits for bounded symbol operations.
#[derive(Clone, Copy, Debug, Default)]
pub struct PseudodiffLimits {
    max_order: Option<usize>,
    max_terms: Option<usize>,
    ellipticity: CadLimits,
}

impl PseudodiffLimits {
    /// Sets the maximum total differentiation order (default 8, hard ceiling 64).
    #[must_use]
    pub const fn with_max_order(mut self, maximum: usize) -> Self {
        self.max_order = Some(maximum);
        self
    }

    /// Sets the cumulative jet and grading work limit (default 65,536).
    #[must_use]
    pub const fn with_max_terms(mut self, maximum: usize) -> Self {
        self.max_terms = Some(maximum);
        self
    }

    #[must_use]
    pub const fn with_ellipticity_limits(mut self, limits: CadLimits) -> Self {
        self.ellipticity = limits;
        self
    }
}

#[derive(Debug, Error)]
pub enum PseudodiffError {
    #[error("a phase chart requires 1–32 disjoint position/frequency pairs")]
    InvalidChart,
    #[error("symbol expansion order {order} exceeds limit {limit}")]
    OrderLimit { order: usize, limit: usize },
    #[error("symbol expansion work limit exceeded")]
    WorkLimit,
    #[error("expression is not a finite sum of supported integer-homogeneous fiber terms: {0}")]
    UnsupportedGrading(Expr),
    #[error("homogeneous order is too large to represent")]
    DegreeOverflow,
    #[error(
        "ellipticity certification requires rational real and imaginary parts and nonzero guards"
    )]
    UnsupportedEllipticity,
    #[error("the principal symbol is not elliptic on the requested domain")]
    NotElliptic,
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Assumptions(#[from] AssumptionError),
    #[error(transparent)]
    RealGeometry(#[from] GeometryError),
}

struct Work {
    remaining: usize,
}

impl Work {
    fn new(order: usize, limits: PseudodiffLimits) -> Result<Self, PseudodiffError> {
        let limit = limits.max_order.unwrap_or(8).min(64);
        if order > limit {
            return Err(PseudodiffError::OrderLimit { order, limit });
        }
        Ok(Self {
            remaining: limits.max_terms.unwrap_or(65_536),
        })
    }

    fn charge(&mut self) -> Result<(), PseudodiffError> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(PseudodiffError::WorkLimit)?;
        Ok(())
    }
}

fn real_assumptions<'a>(
    symbols: impl IntoIterator<Item = &'a Symbol>,
) -> Result<Assumptions, PseudodiffError> {
    let mut assumptions = Assumptions::new();
    for symbol in symbols {
        let variable = Expr::symbol(symbol.name());
        let real_part = Expr::apply("Re", [variable.clone()]);
        assumptions.assume(Predicate::equal(variable, real_part), true)?;
    }
    Ok(assumptions)
}

enum Operands<'a> {
    Product(Expr, Expr),
    Adjoint(Expr, &'a Assumptions),
}

impl<'a> Operands<'a> {
    fn coefficient(&self) -> Expr {
        match self {
            Self::Product(left, right) => Expr::mul([left.clone(), right.clone()]),
            Self::Adjoint(value, assumptions) => complex_conjugate(value, Some(assumptions)),
        }
    }

    fn partial(
        &self,
        left_var: &Symbol,
        right_var: &Symbol,
    ) -> Result<Option<Self>, PseudodiffError> {
        match self {
            Self::Product(left, right)
                if left.contains_symbol(left_var) && right.contains_symbol(right_var) =>
            {
                let left = differentiate(left, left_var)?;
                if left.is_zero() {
                    return Ok(None);
                }
                let right = differentiate(right, right_var)?;
                Ok((!right.is_zero()).then_some(Self::Product(left, right)))
            }
            Self::Adjoint(value, assumptions)
                if value.contains_symbol(left_var) && value.contains_symbol(right_var) =>
            {
                let value = differentiate(&differentiate(value, left_var)?, right_var)?;
                Ok((!value.is_zero()).then_some(Self::Adjoint(value, assumptions)))
            }
            _ => Ok(None),
        }
    }
}

struct Expansion<'a> {
    pairs: &'a [(Symbol, Symbol)],
    quantization: Quantization,
    orders: RangeInclusive<usize>,
    work: &'a mut Work,
    terms: Vec<Expr>,
}

#[derive(Clone, Copy)]
struct Index {
    axis: usize,
    multiplicity: usize,
    degree: usize,
}

impl<'a> Expansion<'a> {
    fn new(
        pairs: &'a [(Symbol, Symbol)],
        quantization: Quantization,
        orders: RangeInclusive<usize>,
        work: &'a mut Work,
    ) -> Self {
        Self {
            pairs,
            quantization,
            orders,
            work,
            terms: Vec::new(),
        }
    }

    fn evaluate(mut self, operands: Operands<'_>) -> Result<Expr, PseudodiffError> {
        self.work.charge()?;
        self.visit(
            &operands,
            Index {
                axis: 0,
                multiplicity: 0,
                degree: 0,
            },
            BigRational::from_integer(1.into()),
        )?;
        let result = Expr::add(self.terms);
        Ok(match operands {
            Operands::Product(left, right) => result.with_conditions(
                left.domain_conditions()
                    .iter()
                    .chain(right.domain_conditions())
                    .cloned(),
            ),
            Operands::Adjoint(value, _) => {
                result.with_conditions(value.domain_conditions().iter().cloned())
            }
        })
    }

    fn visit(
        &mut self,
        operands: &Operands<'_>,
        index: Index,
        weight: BigRational,
    ) -> Result<(), PseudodiffError> {
        if self.orders.contains(&index.degree) {
            self.terms.push(weighted(
                operands.coefficient(),
                index.degree,
                weight.clone(),
            ));
        }
        if index.degree == *self.orders.end() {
            return Ok(());
        }
        let dimension = self.pairs.len();
        let weyl = self.quantization == Quantization::Weyl;
        let directions = if weyl { 2 * dimension } else { dimension };
        for axis in index.axis..directions {
            self.work.charge()?;
            let (x, xi) = &self.pairs[axis % dimension];
            let is_reversed = axis >= dimension;
            let (left, right) = if is_reversed { (x, xi) } else { (xi, x) };
            if let Some(next) = operands.partial(left, right)? {
                let multiplicity = if axis == index.axis {
                    index.multiplicity + 1
                } else {
                    1
                };
                let divisor = multiplicity * if weyl { 2 } else { 1 };
                let weight = if is_reversed {
                    -&weight
                } else {
                    weight.clone()
                } / BigInt::from(divisor);
                self.visit(
                    &next,
                    Index {
                        axis,
                        multiplicity,
                        degree: index.degree + 1,
                    },
                    weight,
                )?;
            }
        }
        Ok(())
    }
}

fn weighted(value: Expr, degree: usize, weight: BigRational) -> Expr {
    let weight = if matches!(degree % 4, 1 | 2) {
        -weight
    } else {
        weight
    };
    let scalar = Expr::from_normalized_rational(weight);
    if degree.is_multiple_of(2) {
        Expr::mul([scalar, value])
    } else {
        Expr::mul([
            scalar,
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
            value,
        ])
    }
}

#[cfg(test)]
mod tests {
    use symrs_algebra::RationalFunction;

    use crate::math::simplify::complex_simplification::{complex_im, complex_re};
    use crate::math::solving::real_geometry::formula::RealFormula;
    use crate::{ExactConstant, Expr, Symbol};

    use super::*;

    fn chart() -> PhaseSpace {
        PhaseSpace::new(vec![
            (Symbol::new("x"), Symbol::new("xi")),
            (Symbol::new("y"), Symbol::new("eta")),
        ])
        .unwrap()
    }

    fn i() -> Expr {
        Expr::exact_constant(ExactConstant::ImaginaryUnit)
    }

    #[test]
    fn kn_multi_index_coefficients_and_canonical_commutator() {
        let q = chart();
        let limits = PseudodiffLimits::default();
        let [x, y, xi, eta] = ["x", "y", "xi", "eta"].map(Expr::symbol);
        let kn = |a: &Expr, b: &Expr, order| {
            q.compose(a, b, Quantization::KohnNirenberg, order, limits)
                .unwrap()
        };
        let a = Expr::mul([xi.clone(), eta.clone()]);
        let b = Expr::mul([x.clone(), y.clone()]);
        assert_eq!(
            kn(&a, &b, 2),
            Expr::add([
                Expr::mul([a, b]),
                Expr::mul([Expr::integer(-1), i(), x.clone(), xi.clone()]),
                Expr::mul([Expr::integer(-1), i(), y, eta]),
                Expr::integer(-1),
            ])
        );
        let commutator = Expr::add([
            kn(&x, &xi, 1),
            Expr::mul([Expr::integer(-1), kn(&xi, &x, 1)]),
        ]);
        assert_eq!(crate::expand(&commutator).unwrap(), i());
        let xi2 = Expr::pow(xi.clone(), 2).unwrap();
        let x2 = Expr::pow(x.clone(), 2).unwrap();
        assert_eq!(
            kn(&xi2, &x2, 2),
            Expr::add([
                Expr::mul([xi2, x2]),
                Expr::mul([Expr::integer(-4), i(), x, xi]),
                Expr::integer(-2),
            ])
        );
    }

    #[test]
    fn moyal_mixed_directions_and_adjoint() {
        let q = chart();
        let limits = PseudodiffLimits::default();
        let [x, xi] = ["x", "xi"].map(Expr::symbol);
        let dilation = Expr::mul([x.clone(), xi.clone()]);
        let weyl_product = q
            .compose(&dilation, &dilation, Quantization::Weyl, 2, limits)
            .unwrap();
        assert_eq!(
            weyl_product,
            Expr::add([
                Expr::mul([dilation.clone(), dilation.clone()]),
                Expr::rational(1, 4).unwrap()
            ])
        );
        let weyl_symbol = q.compose(&x, &xi, Quantization::Weyl, 1, limits).unwrap();
        assert_eq!(
            weyl_symbol,
            Expr::add([
                dilation.clone(),
                Expr::mul([Expr::rational(1, 2).unwrap(), i()])
            ])
        );
        assert_eq!(
            q.formal_adjoint(&dilation, Quantization::KohnNirenberg, 2, limits)
                .unwrap(),
            Expr::add([dilation.clone(), Expr::mul([Expr::integer(-1), i()])])
        );
        let imaginary_dilation = Expr::mul([i(), dilation]);
        assert_eq!(
            q.formal_adjoint(&imaginary_dilation, Quantization::Weyl, 2, limits)
                .unwrap(),
            Expr::mul([Expr::integer(-1), imaginary_dilation])
        );
    }

    #[test]
    fn laplacian_with_potential_has_a_left_inverse_through_order_three() {
        let q = chart();
        let limits = PseudodiffLimits::default();
        let [x, xi, eta] = ["x", "xi", "eta"].map(Expr::symbol);
        let laplacian = Expr::add([
            Expr::pow(xi.clone(), 2).unwrap(),
            Expr::pow(eta, 2).unwrap(),
        ]);
        let potential = Expr::pow(x.clone(), 2).unwrap();
        let value = Expr::add([laplacian.clone(), potential.clone()]);
        let a = ClassicalSymbol::new(&q, &value, limits).unwrap();
        assert_eq!(a.principal_symbol(), Some((2, &laplacian)));
        assert_eq!(a.homogeneous_term(0), Some(&potential));
        let inverse_laplacian = Expr::pow(laplacian.clone(), -1).unwrap();
        for quantization in [Quantization::KohnNirenberg, Quantization::Weyl] {
            let b = a
                .left_parametrix(quantization, 3, &RealFormula::True, limits)
                .unwrap();
            assert_eq!(b.principal_symbol(), Some((-2, &inverse_laplacian)));
            assert_eq!(b.homogeneous_term(-3), None);
            assert_eq!(
                b.homogeneous_term(-4),
                Some(&Expr::mul([
                    Expr::integer(-1),
                    Expr::pow(laplacian.clone(), -2).unwrap(),
                    potential.clone()
                ]))
            );
            match quantization {
                Quantization::KohnNirenberg => assert_eq!(
                    b.homogeneous_term(-5),
                    Some(&Expr::mul([
                        Expr::integer(-4),
                        i(),
                        x.clone(),
                        xi.clone(),
                        Expr::pow(laplacian.clone(), -3).unwrap()
                    ]))
                ),
                Quantization::Weyl => assert_eq!(b.homogeneous_term(-5), None),
            }
            let residual = Expr::add([
                q.compose(&b.as_expr(), &value, quantization, 3, limits)
                    .unwrap(),
                Expr::integer(-1),
            ]);
            let residual = ClassicalSymbol::new(&q, &residual, limits).unwrap();
            let assumptions =
                real_assumptions(q.pairs().iter().flat_map(|(x, xi)| [x, xi])).unwrap();
            for degree in -3..=0 {
                if let Some(term) = residual.homogeneous_term(degree) {
                    for part in [
                        complex_re(term, Some(&assumptions)),
                        complex_im(term, Some(&assumptions)),
                    ] {
                        assert!(
                            RationalFunction::from_expr_algebraic(&part)
                                .unwrap()
                                .is_zero(),
                            "residual degree {degree}: {part}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ellipticity_respects_real_domains_and_symbol_guards() {
        let q = chart();
        let limits = PseudodiffLimits::default();
        let [x, xi, eta] = ["x", "xi", "eta"].map(Expr::symbol);
        let a = Expr::mul([
            x.clone(),
            Expr::add([
                Expr::pow(xi.clone(), 2).unwrap(),
                Expr::pow(eta.clone(), 2).unwrap(),
            ]),
        ]);
        let a = ClassicalSymbol::new(&q, &a, limits).unwrap();
        assert!(!a.is_elliptic_on(&RealFormula::True, limits).unwrap());
        let positive_x = RealFormula::expr_gt(&x, &Expr::integer(0)).unwrap();
        assert!(a.is_elliptic_on(&positive_x, limits).unwrap());
        let symbol_with_hole = Expr::add([
            Expr::pow(xi.clone(), -1).unwrap(),
            Expr::pow(eta.clone(), 2).unwrap(),
            Expr::pow(xi.clone(), 2).unwrap(),
        ]);
        let a = ClassicalSymbol::new(&q, &symbol_with_hole, limits).unwrap();
        assert!(!a.is_elliptic_on(&RealFormula::True, limits).unwrap());
        let c = ClassicalSymbol::new(&q, &Expr::add([xi, Expr::mul([i(), eta])]), limits).unwrap();
        assert!(c.is_elliptic_on(&RealFormula::True, limits).unwrap());
    }

    #[test]
    fn grading_cancels_expanded_leaders_and_rejects_out_of_fragment_terms() {
        let q = chart();
        let limits = PseudodiffLimits::default();
        let [x, xi] = ["x", "xi"].map(Expr::symbol);
        let one = Expr::integer(1);
        let leading = Expr::mul([Expr::add([x.clone(), one.clone()]), xi.clone()]);
        let value = Expr::add([
            leading,
            Expr::mul([Expr::integer(-1), x.clone(), xi.clone()]),
            Expr::mul([Expr::integer(-1), xi.clone()]),
            x.clone(),
        ]);
        let a = ClassicalSymbol::new(&q, &value, limits).unwrap();
        assert_eq!(a.principal_symbol(), Some((0, &x)));
        let inverse = Expr::pow(Expr::add([one, xi.clone()]), -1).unwrap();
        assert!(matches!(
            ClassicalSymbol::new(&q, &inverse, limits),
            Err(PseudodiffError::UnsupportedGrading(_))
        ));
        let z = Symbol::new("duplicate");
        assert!(matches!(
            PhaseSpace::new(vec![(z.clone(), z)]),
            Err(PseudodiffError::InvalidChart)
        ));
        assert!(matches!(
            q.compose(&xi, &x, Quantization::Weyl, 2, limits.with_max_order(1)),
            Err(PseudodiffError::OrderLimit { .. })
        ));
        assert!(matches!(
            q.compose(&xi, &x, Quantization::Weyl, 1, limits.with_max_terms(1)),
            Err(PseudodiffError::WorkLimit)
        ));
    }
}
