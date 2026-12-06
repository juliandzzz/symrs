use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::rational::coefficients;
use super::{AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError};
use crate::univariate::UniPolynomial;
use crate::{Expr, ExprView, Polynomial};

#[derive(Clone, Debug)]
pub(super) struct Embedding(Arc<EmbeddingNode>);

#[derive(Debug)]
enum EmbeddingNode {
    Root(UniPolynomial, usize),
    ComplexRoot(UniPolynomial, usize),
    Sum(Embedding, Embedding, BigRational),
}

impl Embedding {
    pub(super) fn infer(modulus: &UniPolynomial, label: &Expr) -> Option<Self> {
        if let ExprView::Function { function, args } = label.view()
            && matches!(function.name(), "Root" | "ComplexRoot")
            && let [polynomial, index] = args
        {
            let polynomial = Polynomial::from_expr(polynomial).ok()?;
            let [variable] = polynomial.variables() else {
                return None;
            };
            let p =
                UniPolynomial::from_polynomial(&polynomial, variable, modulus.degree()?).ok()?;
            if p.scale(&p.leading_coefficient()?.recip()) != *modulus {
                return None;
            }
            let index = index.as_rational()?;
            if !index.is_integer() {
                return None;
            }
            let index = index.to_usize()?;
            if function.name() == "Root" {
                return Some(Self::real(modulus.clone(), index));
            }
            return Some(Self::complex(modulus.clone(), index));
        }
        radical_index(modulus, label).map(|index| Self::real(modulus.clone(), index))
    }

    pub(super) fn real(modulus: UniPolynomial, index: usize) -> Self {
        Self(Arc::new(EmbeddingNode::Root(modulus, index)))
    }

    pub(super) fn complex(modulus: UniPolynomial, index: usize) -> Self {
        Self(Arc::new(EmbeddingNode::ComplexRoot(modulus, index)))
    }

    pub(super) fn sum(&self, other: &Self, scale: BigRational) -> Self {
        Self(Arc::new(EmbeddingNode::Sum(
            self.clone(),
            other.clone(),
            scale,
        )))
    }

    pub(super) fn select(
        &self,
        factors: Vec<UniPolynomial>,
    ) -> Result<UniPolynomial, ExtensionError> {
        let mut refiner = self.refiner()?;
        let mut candidates = factors;
        let mut digits = 1u32;
        loop {
            let interval = refiner.refine(digits)?;
            candidates.retain(|p| interval.evaluate(p).contains_zero());
            match candidates.len() {
                0 => return Err(ExtensionError::AmbiguousEmbedding),
                1 => return Ok(candidates.pop().expect("one candidate")),
                _ => digits = digits.checked_mul(2).ok_or(ExtensionError::ResourceLimit)?,
            }
        }
    }

    fn refiner(&self) -> Result<Refiner, ExtensionError> {
        match self.0.as_ref() {
            EmbeddingNode::Root(p, index) => {
                AlgebraicRoot::new(coefficients(p), *index).map(Refiner::Real)
            }
            EmbeddingNode::ComplexRoot(p, index) => {
                ComplexAlgebraicRoot::new(coefficients(p), *index).map(Refiner::Complex)
            }
            EmbeddingNode::Sum(left, right, scale) => Ok(Refiner::Sum(
                Box::new(left.refiner()?),
                Box::new(right.refiner()?),
                scale.clone(),
            )),
        }
    }
}

fn radical_index(modulus: &UniPolynomial, label: &Expr) -> Option<usize> {
    let (scale, base) = if let ExprView::Mul(factors) = label.view()
        && let [a, b] = factors
    {
        match (a.as_rational(), b.as_rational()) {
            (Some(scale), _) => (scale.clone(), b),
            (_, Some(scale)) => (scale.clone(), a),
            _ => return None,
        }
    } else {
        (BigRational::one(), label)
    };
    let (radicand, degree) = match base.view() {
        ExprView::RationalPow { base, exponent } if exponent.numer().is_one() => {
            (base.as_rational()?, exponent.denom().to_i32()?)
        }
        ExprView::Function { function, args } if function.name().eq_ignore_ascii_case("sqrt") => {
            let [arg] = args else { return None };
            (arg.as_rational()?, 2)
        }
        _ => return None,
    };
    if degree < 2
        || modulus.degree() != Some(degree as usize)
        || modulus.coefficient(0) != -(radicand * scale.pow(degree))
        || (1..degree as usize).any(|i| !modulus.coefficient(i).is_zero())
        || (degree % 2 == 0 && !radicand.is_positive())
    {
        return None;
    }
    Some(usize::from(degree % 2 == 0 && scale.is_positive()))
}

enum Refiner {
    Real(AlgebraicRoot),
    Complex(ComplexAlgebraicRoot),
    Sum(Box<Self>, Box<Self>, BigRational),
}

impl Refiner {
    fn refine(&mut self, digits: u32) -> Result<ComplexInterval, ExtensionError> {
        Ok(match self {
            Self::Real(root) => {
                let (lo, hi) = root.refine(digits);
                ComplexInterval(
                    Interval(lo.clone(), hi.clone()),
                    Interval::point(BigRational::zero()),
                )
            }
            Self::Complex(root) => {
                let ((x0, x1), (y0, y1)) = root.refine(digits)?;
                ComplexInterval(
                    Interval(x0.clone(), x1.clone()),
                    Interval(y0.clone(), y1.clone()),
                )
            }
            Self::Sum(left, right, scale) => {
                let ComplexInterval(x, y) = left.refine(digits)?;
                let ComplexInterval(u, v) = right.refine(digits)?;
                let scale = Interval::point(scale.clone());
                ComplexInterval(x.add(&u.mul(&scale)), y.add(&v.mul(&scale)))
            }
        })
    }
}

struct ComplexInterval(Interval, Interval);

impl ComplexInterval {
    fn contains_zero(&self) -> bool {
        self.0.contains_zero() && self.1.contains_zero()
    }

    fn evaluate(&self, polynomial: &UniPolynomial) -> Self {
        let zero = Interval::point(BigRational::zero());
        (0..=polynomial.degree().expect("nonzero candidate polynomial"))
            .rev()
            .fold(Self(zero.clone(), zero), |Self(re, im), i| {
                let re_next = re
                    .mul(&self.0)
                    .sub(&im.mul(&self.1))
                    .add(&Interval::point(polynomial.coefficient(i)));
                let im_next = re.mul(&self.1).add(&im.mul(&self.0));
                Self(re_next, im_next)
            })
    }
}

#[derive(Clone)]
struct Interval(BigRational, BigRational);

impl Interval {
    fn point(value: BigRational) -> Self {
        Self(value.clone(), value)
    }

    fn contains_zero(&self) -> bool {
        !self.0.is_positive() && !self.1.is_negative()
    }

    fn add(&self, other: &Self) -> Self {
        Self(&self.0 + &other.0, &self.1 + &other.1)
    }

    fn sub(&self, other: &Self) -> Self {
        Self(&self.0 - &other.1, &self.1 - &other.0)
    }

    fn mul(&self, other: &Self) -> Self {
        let mut products = [
            &self.0 * &other.0,
            &self.0 * &other.1,
            &self.1 * &other.0,
            &self.1 * &other.1,
        ];
        products.sort_unstable();
        let [lo, _, _, hi] = products;
        Self(lo, hi)
    }
}
