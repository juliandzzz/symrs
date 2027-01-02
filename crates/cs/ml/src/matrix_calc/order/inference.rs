use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::Expr;

use super::{MonotoneDirection, OperatorFunction, OrderCertificate, OrderRule};
use crate::matrix_calc::{MatrixExpr, MatrixExprView as View, Shape};

type Proof = Option<OrderCertificate>;
type Query = (Option<usize>, usize, bool);

pub(super) struct Search<'a> {
    assumptions: &'a [(MatrixExpr, MatrixExpr)],
    // Keep temporary Schur complements and power bases alive: IDs are Arc addresses.
    cache: HashMap<Query, (Option<MatrixExpr>, MatrixExpr, Proof)>,
    cancelled: Option<symrs::Cancelled>,
}

impl<'a> Search<'a> {
    pub(super) fn run<T>(
        assumptions: &'a [(MatrixExpr, MatrixExpr)],
        prove: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Result<Option<T>, symrs::Cancelled> {
        let mut search = Self {
            assumptions,
            cache: HashMap::new(),
            cancelled: None,
        };
        let proof = prove(&mut search);
        match search.cancelled {
            Some(error) => Err(error),
            None => Ok(proof),
        }
    }

    pub(super) fn positive(&mut self, value: &MatrixExpr, strict: bool) -> Proof {
        self.prove(None, value, strict)
    }

    pub(super) fn difference(
        &mut self,
        lower: &MatrixExpr,
        upper: &MatrixExpr,
        strict: bool,
    ) -> Proof {
        self.prove(Some(lower), upper, strict)
    }

    fn prove(&mut self, lower: Option<&MatrixExpr>, upper: &MatrixExpr, strict: bool) -> Proof {
        if self.cancelled.is_some() {
            return None;
        }
        if let Err(error) = symrs::check_cancelled() {
            self.cancelled = Some(error);
            return None;
        }
        if !square(upper) || lower.is_some_and(|x| x.shape() != upper.shape()) {
            return None;
        }
        let key = (lower.map(MatrixExpr::id), upper.id(), strict);
        if let Some((_, _, proof)) = self.cache.get(&key) {
            return proof.clone();
        }
        let proof = match lower {
            Some(lower) => self.difference_inner(lower, upper, strict),
            None => self.positive_inner(upper, strict),
        };
        self.cache
            .insert(key, (lower.cloned(), upper.clone(), proof.clone()));
        proof
    }

    fn positive_inner(&mut self, value: &MatrixExpr, strict: bool) -> Proof {
        if !strict
            && self
                .assumptions
                .iter()
                .any(|(a, b)| a.shape() == b.shape() && zero(a) && same(b, value))
        {
            return leaf(OrderRule::Assumption);
        }
        match value.view() {
            View::Identity => leaf(OrderRule::ExactConstant),
            View::Fill(coefficient) => {
                let c = coefficient.as_rational()?;
                if strict {
                    (value.shape() == &Shape::scalar() && c.is_positive())
                        .then(|| OrderCertificate::new(OrderRule::ExactConstant, []))
                } else {
                    (!c.is_negative()).then(|| OrderCertificate::new(OrderRule::ExactConstant, []))
                }
            }
            View::AttributedVariable(_, attrs) if attrs.is_spd() => {
                leaf(OrderRule::DeclaredPositiveDefinite)
            }
            View::AttributedVariable(_, attrs) if !strict && attrs.is_psd() => {
                if attrs.is_projector() {
                    leaf(OrderRule::OrthogonalProjector)
                } else {
                    leaf(OrderRule::DeclaredPositiveSemidefinite)
                }
            }
            View::Add(a, b) => self.sum(a, b, strict),
            View::Matmul(a, b) => self.product(value, a, b, strict),
            View::Scale(coefficient, inner) => {
                let c = coefficient.as_rational()?;
                if c.is_positive() {
                    Some(OrderCertificate::new(
                        OrderRule::PositiveScale,
                        [self.positive(inner, strict)?],
                    ))
                } else if c.is_zero() && !strict {
                    leaf(OrderRule::ExactConstant)
                } else {
                    None
                }
            }
            View::Hadamard(a, b) => self.both(OrderRule::SchurProduct, a, b, strict),
            View::Kronecker(a, b) => self.both(OrderRule::TensorProduct, a, b, strict),
            View::Transpose(a) => Some(OrderCertificate::new(
                OrderRule::Transpose,
                [self.positive(a, strict)?],
            )),
            View::Restricted { value, .. } => Some(OrderCertificate::new(
                OrderRule::DomainRestriction,
                [self.positive(value, strict)?],
            )),
            View::MatrixPower(..) | View::Inverse(_) => self.positive_power(value, strict),
            View::Block(rows) => self.block(rows, strict),
            _ => None,
        }
    }

    fn difference_inner(&mut self, lower: &MatrixExpr, upper: &MatrixExpr, strict: bool) -> Proof {
        if !strict {
            if same(lower, upper) {
                return leaf(OrderRule::Reflexivity);
            }
            if self
                .assumptions
                .iter()
                .any(|(a, b)| same(a, lower) && same(b, upper))
            {
                return leaf(OrderRule::Assumption);
            }
        }
        if zero(lower) {
            return self.positive(upper, strict);
        }
        if let View::Add(a, b) = upper.view() {
            if let Some(proof) = self
                .remaining_sum(lower, a, b, strict)
                .or_else(|| self.remaining_sum(lower, b, a, strict))
            {
                return Some(proof);
            }
            if let View::Add(c, d) = lower.view()
                && let Some(proof) = self
                    .order_sum((c, a), (d, b), strict)
                    .or_else(|| self.order_sum((c, b), (d, a), strict))
            {
                return Some(proof);
            }
        }
        for (lower_mid, left_transform) in congruences(lower) {
            for (upper_mid, right_transform) in congruences(upper) {
                if same(left_transform, right_transform)
                    && let Some(proof) =
                        self.congruence_order(lower_mid, upper_mid, left_transform, strict)
                {
                    return Some(proof);
                }
            }
        }
        if !strict {
            return self.power_order(lower, upper);
        }
        None
    }

    fn sum(&mut self, a: &MatrixExpr, b: &MatrixExpr, strict: bool) -> Proof {
        if let Some(proof) = negated(b)
            .and_then(|value| self.difference(value, a, strict))
            .or_else(|| negated(a).and_then(|value| self.difference(value, b, strict)))
        {
            return Some(proof);
        }
        let a_psd = self.positive(a, false)?;
        let b_psd = self.positive(b, false)?;
        let (left, right) = if !strict {
            (a_psd, b_psd)
        } else if let Some(a_pd) = self.positive(a, true) {
            (a_pd, b_psd)
        } else {
            (a_psd, self.positive(b, true)?)
        };
        Some(OrderCertificate::new(OrderRule::Sum, [left, right]))
    }

    fn remaining_sum(
        &mut self,
        lower: &MatrixExpr,
        a: &MatrixExpr,
        b: &MatrixExpr,
        strict: bool,
    ) -> Proof {
        if same(lower, a) {
            return Some(OrderCertificate::new(
                OrderRule::Sum,
                [self.positive(b, strict)?],
            ));
        }
        let b_psd = self.positive(b, false)?;
        let order = self.difference(lower, a, false)?;
        if !strict {
            return Some(OrderCertificate::new(OrderRule::Sum, [order, b_psd]));
        }
        if let Some(b_pd) = self.positive(b, true) {
            return Some(OrderCertificate::new(OrderRule::Sum, [order, b_pd]));
        }
        Some(OrderCertificate::new(
            OrderRule::Sum,
            [self.difference(lower, a, true)?, b_psd],
        ))
    }

    fn order_sum(
        &mut self,
        (a, b): (&MatrixExpr, &MatrixExpr),
        (c, d): (&MatrixExpr, &MatrixExpr),
        strict: bool,
    ) -> Proof {
        let first = self.difference(a, b, false)?;
        let second = self.difference(c, d, false)?;
        let (left, right) = if !strict {
            (first, second)
        } else if let Some(first_strict) = self.difference(a, b, true) {
            (first_strict, second)
        } else {
            (first, self.difference(c, d, true)?)
        };
        Some(OrderCertificate::new(OrderRule::Sum, [left, right]))
    }

    fn product(
        &mut self,
        value: &MatrixExpr,
        a: &MatrixExpr,
        b: &MatrixExpr,
        strict: bool,
    ) -> Proof {
        if transpose_matches(a, b) {
            if !strict {
                return leaf(OrderRule::Gram);
            }
            if let Some(rank) = self.injective(b) {
                return Some(OrderCertificate::new(OrderRule::Gram, [rank]));
            }
        }
        congruences(value).find_map(|(middle, transform)| {
            let positive = self.positive(middle, strict)?;
            if strict {
                Some(OrderCertificate::new(
                    OrderRule::Congruence,
                    [positive, self.injective(transform)?],
                ))
            } else {
                Some(OrderCertificate::new(OrderRule::Congruence, [positive]))
            }
        })
    }

    fn congruence_order(
        &mut self,
        a: &MatrixExpr,
        b: &MatrixExpr,
        transform: &MatrixExpr,
        strict: bool,
    ) -> Proof {
        let order = self.difference(a, b, strict)?;
        if strict {
            Some(OrderCertificate::new(
                OrderRule::Congruence,
                [order, self.injective(transform)?],
            ))
        } else {
            Some(OrderCertificate::new(OrderRule::Congruence, [order]))
        }
    }

    fn injective(&mut self, value: &MatrixExpr) -> Proof {
        match value.view() {
            View::AttributedVariable(_, attrs) if attrs.is_orthonormal() => {
                leaf(OrderRule::OrthonormalColumns)
            }
            View::Transpose(a) if square(a) => self.injective(a),
            View::Inverse(_) => leaf(OrderRule::InverseOnDomain),
            _ => self.positive(value, true),
        }
    }

    fn both(&mut self, rule: OrderRule, a: &MatrixExpr, b: &MatrixExpr, strict: bool) -> Proof {
        Some(OrderCertificate::new(
            rule,
            [self.positive(a, strict)?, self.positive(b, strict)?],
        ))
    }

    fn positive_power(&mut self, value: &MatrixExpr, strict: bool) -> Proof {
        let (base, exponent) = power(value)?;
        if exponent.is_zero() {
            return leaf(OrderRule::ExactConstant);
        }
        if !strict
            && exponent.is_integer()
            && (exponent.numer() % 2_u8).is_zero()
            && base.is_symmetric()
        {
            return leaf(OrderRule::PositivePower);
        }
        let domain = self.positive(base, strict || exponent.is_negative())?;
        Some(OrderCertificate::new(OrderRule::PositivePower, [domain]))
    }

    fn power_order(&mut self, lower: &MatrixExpr, upper: &MatrixExpr) -> Proof {
        let lower_power = power(lower);
        let upper_power = power(upper);
        if is_identity(upper)
            && let Some((lower_base, p)) = lower_power.as_ref()
            && !p.is_zero()
        {
            let identity = MatrixExpr::identity(lower.shape().rows.clone());
            if let Some(proof) = self.same_power_order(lower_base, &identity, p.clone()) {
                return Some(proof);
            }
        }
        if is_identity(lower)
            && let Some((upper_base, q)) = upper_power.as_ref()
            && !q.is_zero()
        {
            let identity = MatrixExpr::identity(upper.shape().rows.clone());
            if let Some(proof) = self.same_power_order(&identity, upper_base, q.clone()) {
                return Some(proof);
            }
        }
        let (lower_base, p) = lower_power?;
        let (upper_base, q) = upper_power?;
        if p == q {
            return self.same_power_order(lower_base, upper_base, p);
        }
        if let Some(proof) = self.compose_power(upper_base, &q, &p, |s, rebased| {
            s.same_power_order(lower_base, rebased, p.clone())
        }) {
            return Some(proof);
        }
        self.compose_power(lower_base, &p, &q, |s, rebased| {
            s.same_power_order(rebased, upper_base, q.clone())
        })
    }

    fn compose_power(
        &mut self,
        base: &MatrixExpr,
        exponent: &BigRational,
        outer: &BigRational,
        prove: impl FnOnce(&mut Self, &MatrixExpr) -> Proof,
    ) -> Proof {
        if outer.is_zero() {
            return None;
        }
        let ratio = exponent / outer;
        if !ratio.is_integer() || ratio <= BigRational::one() {
            return None;
        }
        let domain = self.positive(base, true)?;
        let rebased = base
            .matrix_power(Expr::integer(ratio.numer().clone()))
            .ok()?;
        Some(OrderCertificate::new(
            OrderRule::PowerComposition,
            [domain, prove(self, &rebased)?],
        ))
    }

    fn same_power_order(
        &mut self,
        lower: &MatrixExpr,
        upper: &MatrixExpr,
        exponent: BigRational,
    ) -> Proof {
        let (direction, strict_domain) = OperatorFunction::Power(exponent).monotonicity()?;
        let (a, b, rule) = match direction {
            MonotoneDirection::Increasing => (lower, upper, OrderRule::OperatorMonotone),
            MonotoneDirection::Decreasing => (upper, lower, OrderRule::OperatorAntitone),
        };
        let domain = self.positive(a, strict_domain)?;
        let order = self.difference(a, b, false)?;
        Some(OrderCertificate::new(rule, [domain, order]))
    }

    fn block(&mut self, rows: &[Vec<MatrixExpr>], strict: bool) -> Proof {
        if rows.iter().enumerate().all(|(i, row)| {
            row.len() == rows.len()
                && row
                    .iter()
                    .enumerate()
                    .all(|(j, value)| i == j || zero(value))
        }) {
            let diagonal = rows
                .iter()
                .enumerate()
                .map(|(i, row)| self.positive(&row[i], strict))
                .collect::<Option<Vec<_>>>()?;
            return Some(OrderCertificate::new(OrderRule::BlockDiagonal, diagonal));
        }
        let [top, bottom] = rows else { return None };
        let ([a, b], [c, d]) = (top.as_slice(), bottom.as_slice()) else {
            return None;
        };
        if !transpose_matches(c, b) || !square(a) || !square(d) {
            return None;
        }
        self.schur(a, b, d, strict)
            .or_else(|| self.schur(d, c, a, strict))
    }

    fn schur(
        &mut self,
        pivot: &MatrixExpr,
        cross: &MatrixExpr,
        other: &MatrixExpr,
        strict: bool,
    ) -> Proof {
        let pivot_pd = self.positive(pivot, true)?;
        let quadratic = cross
            .transpose()
            .matmul(&pivot.inverse().ok()?)
            .ok()?
            .matmul(cross)
            .ok()?;
        let complement = self.difference(&quadratic, other, strict)?;
        Some(OrderCertificate::new(
            OrderRule::SchurComplement,
            [pivot_pd, complement],
        ))
    }
}

fn leaf(rule: OrderRule) -> Proof {
    Some(OrderCertificate::new(rule, []))
}

fn square(value: &MatrixExpr) -> bool {
    value.shape().rows == value.shape().cols
}

fn zero(value: &MatrixExpr) -> bool {
    matches!(value.view(), View::Fill(coefficient) if coefficient.as_rational().is_some_and(Zero::is_zero))
}

fn negated(value: &MatrixExpr) -> Option<&MatrixExpr> {
    match value.view() {
        View::Scale(coefficient, inner)
            if coefficient
                .as_rational()
                .is_some_and(|c| *c == -BigRational::one()) =>
        {
            Some(inner)
        }
        _ => None,
    }
}

fn power(value: &MatrixExpr) -> Option<(&MatrixExpr, BigRational)> {
    match value.view() {
        View::Inverse(base) => Some((base, -BigRational::one())),
        View::MatrixPower(base, exponent) => Some((base, exponent.as_rational()?.clone())),
        _ => None,
    }
}

fn is_identity(value: &MatrixExpr) -> bool {
    match value.view() {
        View::Identity => true,
        View::Inverse(base) | View::Transpose(base) => is_identity(base),
        View::MatrixPower(base, exponent) => exponent.as_rational().is_some() && is_identity(base),
        View::Scale(coefficient, base) => {
            coefficient.as_rational().is_some_and(One::is_one) && is_identity(base)
        }
        _ => false,
    }
}

fn same(a: &MatrixExpr, b: &MatrixExpr) -> bool {
    if a.same_expression(b) {
        return true;
    }
    if a.shape() == b.shape() && is_identity(a) && is_identity(b) {
        return true;
    }
    triples(a).any(|(x, y, z)| {
        triples(b)
            .any(|(p, q, r)| x.same_expression(p) && y.same_expression(q) && z.same_expression(r))
    })
}

fn transpose_matches(a: &MatrixExpr, b: &MatrixExpr) -> bool {
    same(a, &b.transpose()) || same(&a.transpose(), b) || (a.is_symmetric() && same(a, b))
}

fn congruences(value: &MatrixExpr) -> impl Iterator<Item = (&MatrixExpr, &MatrixExpr)> {
    triples(value).filter_map(|(left, middle, right)| {
        transpose_matches(left, right).then_some((middle, right))
    })
}

fn triples(value: &MatrixExpr) -> impl Iterator<Item = (&MatrixExpr, &MatrixExpr, &MatrixExpr)> {
    let View::Matmul(left, right) = value.view() else {
        return [None, None].into_iter().flatten();
    };
    let a = match left.view() {
        View::Matmul(x, y) => Some((x, y, right)),
        _ => None,
    };
    let b = match right.view() {
        View::Matmul(y, z) => Some((left, y, z)),
        _ => None,
    };
    [a, b].into_iter().flatten()
}
