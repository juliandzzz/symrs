use std::ops::RangeInclusive;

use num_bigint::BigInt;
use num_rational::BigRational;

use crate::math::simplify::complex_simplification::complex_conjugate;
use crate::{Assumptions, ExactConstant, Expr, Symbol, differentiate};

use super::{PhaseSpace, PseudodiffError, PseudodiffLimits, Quantization, Work, real_assumptions};

impl PhaseSpace {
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

    pub(super) fn composition_terms(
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
