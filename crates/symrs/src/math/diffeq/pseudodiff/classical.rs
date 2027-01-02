use std::collections::{BTreeMap, BTreeSet};
use std::iter;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::{Polynomial, RationalFunction};

use crate::math::simplify::complex_simplification::{complex_im, complex_re};
use crate::math::solving::real_geometry::formula::{RealFormula, RelationOp};
use crate::{Assumptions, DomainCondition, Expr, ExprView};

use super::{
    PhaseSpace, PseudodiffError, PseudodiffLimits, Quantization, WorkGuard, real_assumptions,
};

type GradedTerms = BTreeMap<i64, Expr>;

/// A finite formal sum of symbol components graded by integer frequency degree.
#[derive(Clone, Debug)]
pub struct ClassicalSymbol {
    phase: PhaseSpace,
    terms: GradedTerms,
    guards: Vec<DomainCondition>,
}

impl ClassicalSymbol {
    /// Grades a finite expression in the fiber variables. Coefficients independent
    /// of frequency may be arbitrary expressions. Frequency-dependent negative or
    /// fractional powers require a homogeneous base and integral resulting degree.
    pub fn new(
        phase: &PhaseSpace,
        value: &Expr,
        limits: PseudodiffLimits,
    ) -> Result<Self, PseudodiffError> {
        let mut work = limits.start(0)?;
        let terms = Grading {
            phase,
            work: &mut work,
        }
        .decompose(&value.without_conditions())?;
        Ok(Self {
            phase: phase.clone(),
            terms,
            guards: value.domain_conditions().to_vec(),
        })
    }

    /// Returns the largest represented degree and its homogeneous coefficient.
    pub fn principal_symbol(&self) -> Option<(i64, &Expr)> {
        self.terms
            .last_key_value()
            .map(|(degree, value)| (*degree, value))
    }

    /// Returns the component of a specified frequency degree, if present.
    pub fn homogeneous_term(&self, degree: i64) -> Option<&Expr> {
        self.terms.get(&degree)
    }

    pub fn as_expr(&self) -> Expr {
        Expr::add(self.terms.values().cloned()).with_conditions(self.guards.iter().cloned())
    }

    /// Decides whether the principal part is defined and nonzero on `domain`
    /// away from the zero section. The principal part and nonzero guards must
    /// admit exact rational real and imaginary parts; all parameters are real.
    /// This certifies pointwise ellipticity, not global uniform symbol estimates.
    pub fn is_elliptic_on(
        &self,
        domain: &RealFormula,
        limits: PseudodiffLimits,
    ) -> Result<bool, PseudodiffError> {
        let Some((_, principal)) = self.principal_symbol() else {
            return Ok(false);
        };
        let operands: Vec<_> = iter::once(Ok(principal))
            .chain(self.guards.iter().map(|guard| match guard {
                DomainCondition::NonZero(value) => Ok(value),
                DomainCondition::Predicate { .. } => Err(PseudodiffError::UnsupportedEllipticity),
            }))
            .collect::<Result<_, _>>()?;
        let symbols: BTreeSet<_> = operands
            .iter()
            .flat_map(|value| value.free_symbols_iter())
            .collect();
        let assumptions = real_assumptions(symbols)?;
        let bad = operands
            .into_iter()
            .map(|value| rational_nonzero(value, &assumptions).map(std::ops::Not::not))
            .collect::<Result<Vec<_>, _>>()?;
        let punctured = RealFormula::or_all(self.phase.pairs().iter().map(|(_, xi)| {
            RealFormula::atom(
                RationalFunction::variable(xi.clone()).numerator().clone(),
                RelationOp::Ne,
            )
        }));
        let counterexample =
            RealFormula::and_all([domain.clone(), punctured, RealFormula::or_all(bad)]);
        let sentence = counterexample
            .free_variables()
            .into_iter()
            .fold(counterexample, |body, variable| {
                RealFormula::exists(variable, body)
            });
        Ok(sentence.decide_with_limits(limits.ellipticity)?.is_false())
    }

    /// Constructs a left formal inverse through relative order `order`, so that
    /// `b # a − 1` has degree at most `-order-1`. The ellipticity certificate is
    /// local to `domain` away from the zero section; no convergence is claimed.
    pub fn left_parametrix(
        &self,
        quantization: Quantization,
        order: usize,
        domain: &RealFormula,
        limits: PseudodiffLimits,
    ) -> Result<Self, PseudodiffError> {
        let mut work = limits.start(order)?;
        let (degree, principal) = self
            .principal_symbol()
            .ok_or(PseudodiffError::NotElliptic)?;
        if !self.is_elliptic_on(domain, limits)? {
            return Err(PseudodiffError::NotElliptic);
        }
        let leading_degree = degree
            .checked_neg()
            .ok_or(PseudodiffError::DegreeOverflow)?;
        let leading = Expr::pow(principal.clone(), -1)?;
        let mut inverse = vec![leading.clone()];
        for j in 1..=order {
            symrs_core::check_cancelled()?;
            let residual = self.inverse_residual(quantization, degree, j, &inverse, &mut work)?;
            inverse.push(Expr::mul([Expr::integer(-1), leading.clone(), residual]));
        }
        let terms = inverse
            .into_iter()
            .enumerate()
            .filter(|(_, term)| !term.is_zero())
            .map(|(j, value)| {
                Ok((
                    leading_degree
                        .checked_sub(i64::try_from(j).map_err(|_| PseudodiffError::DegreeOverflow)?)
                        .ok_or(PseudodiffError::DegreeOverflow)?,
                    value,
                ))
            })
            .collect::<Result<_, PseudodiffError>>()?;
        Ok(Self {
            phase: self.phase.clone(),
            terms,
            guards: self.guards.clone(),
        })
    }

    fn inverse_residual(
        &self,
        quantization: Quantization,
        leading_degree: i64,
        target: usize,
        inverse: &[Expr],
        work: &mut WorkGuard,
    ) -> Result<Expr, PseudodiffError> {
        let mut contributions = Vec::new();
        for (inverse_offset, left) in inverse
            .iter()
            .enumerate()
            .filter(|(_, value)| !value.is_zero())
        {
            for (&degree, right) in self.terms.iter().rev() {
                let gap = leading_degree.abs_diff(degree);
                let available = target - inverse_offset;
                if gap > available as u64 {
                    break;
                }
                let derivatives = available - gap as usize;
                contributions.push(self.phase.composition_terms(
                    left,
                    right,
                    quantization,
                    derivatives..=derivatives,
                    work,
                )?);
            }
        }
        Ok(Expr::add(contributions))
    }
}

fn rational_nonzero(
    value: &Expr,
    assumptions: &Assumptions,
) -> Result<RealFormula, PseudodiffError> {
    let field = |expr: &Expr| {
        RationalFunction::from_expr_algebraic(expr)
            .map_err(|_| PseudodiffError::UnsupportedEllipticity)
    };
    let nonzero = |p: &Polynomial| RealFormula::atom(p.clone(), RelationOp::Ne);
    let real = field(&complex_re(value, Some(assumptions)))?;
    let imag = field(&complex_im(value, Some(assumptions)))?;
    Ok(RealFormula::and_all([
        nonzero(real.denominator()),
        nonzero(imag.denominator()),
        RealFormula::or_all([nonzero(real.numerator()), nonzero(imag.numerator())]),
    ]))
}

struct Grading<'a> {
    phase: &'a PhaseSpace,
    work: &'a mut WorkGuard,
}

impl Grading<'_> {
    fn decompose(&mut self, value: &Expr) -> Result<GradedTerms, PseudodiffError> {
        let mut pending = vec![(value, false)];
        let mut results = Vec::new();
        while let Some((node, expanded)) = pending.pop() {
            if expanded {
                let terms = self.combine(node, &mut results)?;
                results.push(terms);
                continue;
            }
            self.work.tick()?;
            if node.is_zero() {
                results.push(BTreeMap::new());
            } else if !self
                .phase
                .pairs()
                .iter()
                .any(|(_, xi)| node.contains_symbol(xi))
            {
                results.push(BTreeMap::from([(0, node.clone())]));
            } else {
                match node.view() {
                    ExprView::Symbol(_) => results.push(BTreeMap::from([(1, node.clone())])),
                    ExprView::Add(args) | ExprView::Mul(args) => {
                        pending.push((node, true));
                        pending.extend(args.iter().rev().map(|arg| (arg, false)));
                    }
                    ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                        pending.push((node, true));
                        pending.push((base, false));
                    }
                    _ => return Err(PseudodiffError::UnsupportedGrading(node.clone())),
                }
            }
        }
        Ok(results.pop().expect("root grading"))
    }

    fn combine(
        &mut self,
        value: &Expr,
        results: &mut Vec<GradedTerms>,
    ) -> Result<GradedTerms, PseudodiffError> {
        match value.view() {
            ExprView::Add(terms) => {
                let mut graded = BTreeMap::<i64, Vec<Expr>>::new();
                for term in results.drain(results.len() - terms.len()..) {
                    for (degree, coefficient) in term {
                        graded.entry(degree).or_default().push(coefficient);
                    }
                }
                Ok(collect_summands(graded))
            }
            ExprView::Mul(factors) => {
                let mut graded = BTreeMap::from([(0, Expr::integer(1))]);
                for next in results.drain(results.len() - factors.len()..) {
                    graded = self.multiply(&graded, &next)?;
                }
                Ok(graded)
            }
            ExprView::Pow { exponent, .. } => {
                let grading = results.pop().expect("base grading");
                if let Some((degree, base)) = only_term(&grading) {
                    let degree = (BigInt::from(degree) * exponent)
                        .to_i64()
                        .ok_or(PseudodiffError::DegreeOverflow)?;
                    return Ok(BTreeMap::from([(
                        degree,
                        Expr::pow(base.clone(), exponent.clone())?,
                    )]));
                }
                let power = exponent
                    .to_u32()
                    .ok_or_else(|| PseudodiffError::UnsupportedGrading(value.clone()))?;
                self.graded_power(grading, power)
            }
            ExprView::RationalPow { exponent, .. } => {
                let grading = results.pop().expect("base grading");
                let (degree, base) = only_term(&grading)
                    .ok_or_else(|| PseudodiffError::UnsupportedGrading(value.clone()))?;
                let degree = exponent * BigRational::from_integer(degree.into());
                if !degree.is_integer() {
                    return Err(PseudodiffError::UnsupportedGrading(value.clone()));
                }
                let degree = degree.to_i64().ok_or(PseudodiffError::DegreeOverflow)?;
                Ok(BTreeMap::from([(
                    degree,
                    Expr::pow_rational(base.clone(), exponent.clone())?,
                )]))
            }
            _ => Err(PseudodiffError::UnsupportedGrading(value.clone())),
        }
    }

    fn graded_power(
        &mut self,
        mut base: GradedTerms,
        mut exponent: u32,
    ) -> Result<GradedTerms, PseudodiffError> {
        let mut result = BTreeMap::from([(0, Expr::integer(1))]);
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = self.multiply(&result, &base)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.multiply(&base, &base)?;
            }
        }
        Ok(result)
    }

    fn multiply(
        &mut self,
        left: &GradedTerms,
        right: &GradedTerms,
    ) -> Result<GradedTerms, PseudodiffError> {
        let mut graded = BTreeMap::<i64, Vec<Expr>>::new();
        for (a, left) in left {
            for (b, right) in right {
                let degree = a.checked_add(*b).ok_or(PseudodiffError::DegreeOverflow)?;
                for a in summands(left) {
                    for b in summands(right) {
                        self.work.tick()?;
                        graded
                            .entry(degree)
                            .or_default()
                            .push(Expr::mul([a.clone(), b.clone()]));
                    }
                }
            }
        }
        Ok(collect_summands(graded))
    }
}

fn summands(value: &Expr) -> &[Expr] {
    if let ExprView::Add(terms) = value.view() {
        terms
    } else {
        std::slice::from_ref(value)
    }
}

fn collect_summands(pending: BTreeMap<i64, Vec<Expr>>) -> GradedTerms {
    pending
        .into_iter()
        .filter_map(|(degree, terms)| {
            let sum = Expr::add(terms);
            (!sum.is_zero()).then_some((degree, sum))
        })
        .collect()
}

fn only_term(grading: &GradedTerms) -> Option<(i64, &Expr)> {
    let mut terms = grading.iter();
    let (degree, value) = terms.next()?;
    terms.next().is_none().then_some((*degree, value))
}
