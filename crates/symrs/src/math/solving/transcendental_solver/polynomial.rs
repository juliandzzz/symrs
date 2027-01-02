use std::collections::HashMap;

use num_traits::ToPrimitive;
use symrs_core::{Expr, ExprView, Symbol};

use super::depends_on;
use super::exact::{is_zero, negate};

const MAX_DEGREE: usize = 4;

pub(super) struct Affine {
    pub(super) slope: Expr,
    pub(super) offset: Expr,
}

impl Affine {
    pub(super) fn parse(value: &Expr, var: &Symbol) -> Option<Self> {
        Self::from_polynomial(Polynomial::in_variable(value, var)?)
    }

    pub(super) fn from_polynomial(polynomial: Polynomial) -> Option<Self> {
        let [offset, slope, quadratic, cubic, quartic] = polynomial.0;
        [quadratic, cubic, quartic]
            .iter()
            .all(is_zero)
            .then_some(Self { slope, offset })
    }

    pub(super) fn preimage(&self, value: Expr) -> Expr {
        super::exact::divide(
            super::exact::subtract(value, self.offset.clone()),
            &self.slope,
        )
    }
}

#[derive(Clone)]
pub(super) struct Polynomial([Expr; MAX_DEGREE + 1]);

impl Polynomial {
    pub(super) fn in_variable(value: &Expr, var: &Symbol) -> Option<Self> {
        Self::parse(value, var, &|node| {
            (node.as_symbol() == Some(var)).then(|| Self::monomial(1, Expr::integer(1)))
        })
    }

    pub(super) fn parse(
        value: &Expr,
        var: &Symbol,
        atom: &impl Fn(&Expr) -> Option<Self>,
    ) -> Option<Self> {
        Self::parse_node(value, var, atom, &mut HashMap::new())
    }

    fn parse_node(
        value: &Expr,
        var: &Symbol,
        atom: &impl Fn(&Expr) -> Option<Self>,
        memo: &mut HashMap<usize, Self>,
    ) -> Option<Self> {
        let shared = value.shared_node_id();
        if let Some(id) = shared
            && let Some(parsed) = memo.get(&id)
        {
            return Some(parsed.clone());
        }
        let parsed = if let Some(poly) = atom(value) {
            poly
        } else if !depends_on(value, var) {
            Self::monomial(0, value.clone())
        } else {
            let mut child = |node: &Expr| Self::parse_node(node, var, atom, memo);
            match value.view() {
                ExprView::Add(terms) => terms
                    .iter()
                    .try_fold(Self::zero(), |sum, term| Some(sum.add(child(term)?)))?,
                ExprView::Mul(factors) => factors
                    .iter()
                    .try_fold(Self::monomial(0, Expr::integer(1)), |product, factor| {
                        product.multiply(&child(factor)?)
                    })?,
                ExprView::Pow { base, exponent } => {
                    let exponent = exponent.to_usize().filter(|n| *n <= MAX_DEGREE)?;
                    let base = child(base)?;
                    (0..exponent).try_fold(Self::monomial(0, Expr::integer(1)), |power, _| {
                        power.multiply(&base)
                    })?
                }
                _ => return None,
            }
        };
        if let Some(id) = shared {
            memo.insert(id, parsed.clone());
        }
        Some(parsed)
    }

    pub(super) fn monomial(degree: usize, coefficient: Expr) -> Self {
        let mut polynomial = Self::zero();
        polynomial.0[degree] = coefficient;
        polynomial
    }

    pub(super) fn multiply(&self, other: &Self) -> Option<Self> {
        let mut coefficients = std::array::from_fn::<_, { MAX_DEGREE + 1 }, _>(|_| Vec::new());
        for (i, a) in self.0.iter().enumerate().filter(|(_, c)| !is_zero(c)) {
            for (j, b) in other.0.iter().enumerate().filter(|(_, c)| !is_zero(c)) {
                coefficients
                    .get_mut(i + j)?
                    .push(Expr::mul([a.clone(), b.clone()]));
            }
        }
        Some(Self(coefficients.map(Expr::add)))
    }

    pub(super) fn scaled(self, coefficient: Expr) -> Self {
        Self(self.0.map(|value| Expr::mul([value, coefficient.clone()])))
    }

    pub(super) fn subtract(self, other: Self) -> Self {
        self.add(other.scaled(Expr::integer(-1)))
    }

    pub(super) fn subtract_constant(mut self, constant: Expr) -> Self {
        self.0[0] = Expr::add([self.0[0].clone(), negate(constant)]);
        self
    }

    pub(super) fn coefficients(&self) -> &[Expr] {
        match self.0.iter().rposition(|c| !is_zero(c)) {
            Some(last) => &self.0[..=last],
            None => &[],
        }
    }

    fn zero() -> Self {
        Self(std::array::from_fn(|_| Expr::integer(0)))
    }

    fn add(self, other: Self) -> Self {
        let mut pairs = self.0.into_iter().zip(other.0);
        Self(std::array::from_fn(|_| {
            let (left, right) = pairs.next().expect("equal coefficient arrays");
            Expr::add([left, right])
        }))
    }
}
