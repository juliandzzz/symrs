//! Exact polynomial differential forms on standard affine simplices.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::{Expr, Symbol, traversal::substitute_symbols};

use super::FeecError;

/// Polynomial coefficients of increasing differential wedges on the reference simplex.
/// Mask bit i denotes `dx_(i+1)`, and `λ₀=1−Σx_i`, `λ_i=x_i` for i>0.
#[derive(Clone, Debug)]
pub struct ReferenceForm {
    dimension: usize,
    degree: usize,
    coefficients: BTreeMap<u8, Polynomial>,
}

impl ReferenceForm {
    pub fn from_coefficients(
        dimension: usize,
        degree: usize,
        coefficients: impl IntoIterator<Item = (u8, Expr)>,
    ) -> Result<Self, FeecError> {
        if dimension > 3 || degree > dimension {
            return Err(FeecError::Parameters);
        }
        let variables: Vec<_> = (0..dimension).map(coordinate).collect();
        let mut form = Self::zero(dimension, degree);
        for (mask, expression) in coefficients {
            let polynomial = Polynomial::from_expr(&expression)?;
            if mask >= 1 << dimension
                || mask.count_ones() as usize != degree
                || polynomial
                    .variables()
                    .iter()
                    .any(|v| !variables.contains(v))
            {
                return Err(FeecError::Parameters);
            }
            form.add_term(mask, polynomial);
        }
        Ok(form)
    }

    pub const fn shape(&self) -> (usize, usize) {
        (self.dimension, self.degree)
    }

    pub fn coefficient(&self, wedge_mask: u8) -> Expr {
        self.coefficients
            .get(&wedge_mask)
            .map_or_else(|| Expr::integer(0), Polynomial::to_expr)
    }

    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    pub fn equivalent(&self, other: &Self) -> bool {
        self.shape() == other.shape()
            && self.coefficients.len() == other.coefficients.len()
            && self.coefficients.iter().all(|(m, p)| {
                other
                    .coefficients
                    .get(m)
                    .is_some_and(|q| p.to_expr() == q.to_expr())
            })
    }

    /// Exterior differentiation gives gradients, curls and divergences in the usual
    /// Euclidean identifications of polynomial 0-, 1-, (n−1)- and n-forms.
    pub fn exterior_derivative(&self) -> Result<Self, FeecError> {
        let mut result = Self::zero(self.dimension, self.degree + 1);
        for (&mask, polynomial) in &self.coefficients {
            for j in (0..self.dimension).filter(|&j| mask & (1 << j) == 0) {
                if let Ok(index) = polynomial.variables().binary_search(&coordinate(j)) {
                    let sign = i64::from(wedge_sign(1 << j, mask));
                    let terms = polynomial
                        .terms()
                        .filter(|(powers, _)| powers[index] > 0)
                        .map(|(powers, coefficient)| {
                            let mut derivative = Box::<[u32]>::from(powers);
                            derivative[index] -= 1;
                            let scale = BigInt::from(i64::from(powers[index]) * sign);
                            (Monomial(derivative), coefficient * scale)
                        })
                        .collect();
                    result.add_term(
                        mask | 1 << j,
                        Polynomial {
                            variables: polynomial.variables().to_vec(),
                            terms,
                        },
                    );
                }
            }
        }
        Ok(result)
    }

    pub fn wedge(&self, right: &Self) -> Result<Self, FeecError> {
        if self.dimension != right.dimension {
            return Err(FeecError::Parameters);
        }
        let mut result = Self::zero(self.dimension, self.degree + right.degree);
        for (&a, ca) in &self.coefficients {
            for (&b, cb) in &right.coefficients {
                if a & b != 0 {
                    continue;
                }
                let coefficient = ca.mul(cb)?;
                result.add_term(
                    a | b,
                    if wedge_sign(a, b) == 1 {
                        coefficient
                    } else {
                        Polynomial::from_expr(&-coefficient.to_expr())?
                    },
                );
            }
        }
        Ok(result)
    }

    /// Pulls back along the affine map from an ordered standard face to this simplex.
    pub fn trace(&self, vertices: &[usize]) -> Result<Self, FeecError> {
        validate_vertices(self.dimension, vertices)?;
        let dimension = vertices.len() - 1;
        let mut trace = Self::zero(dimension, self.degree);
        if self.degree > dimension {
            return Ok(trace);
        }
        let coordinates: Vec<_> = (1..=self.dimension)
            .map(|i| {
                vertices
                    .iter()
                    .position(|&v| v == i)
                    .map_or_else(|| Expr::integer(0), |j| barycentric(dimension, j))
            })
            .collect();
        let differentials = coordinates
            .iter()
            .map(|expression| {
                Self::from_coefficients(dimension, 0, [(0, expression.clone())])?
                    .exterior_derivative()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let replacements: HashMap<_, _> = (0..self.dimension)
            .map(coordinate)
            .zip(coordinates)
            .collect();
        for (&mask, polynomial) in &self.coefficients {
            let pushed = substitute_symbols(&polynomial.to_expr(), &replacements, |_, _| {
                unreachable!("polynomial coefficients contain no function applications")
            })?;
            let mut term = Self::from_coefficients(dimension, 0, [(0, pushed)])?;
            for (j, differential) in differentials.iter().enumerate() {
                if mask & (1 << j) != 0 {
                    term = term.wedge(differential)?;
                }
            }
            trace.add_scaled(&term, &BigRational::one())?;
        }
        Ok(trace)
    }

    /// Integrates a top-degree form on the unit simplex using Dirichlet moments.
    pub fn integrate(&self) -> Result<BigRational, FeecError> {
        if self.degree != self.dimension {
            return Err(FeecError::Parameters);
        }
        let Some(polynomial) = self.coefficients.get(&((1 << self.dimension) - 1)) else {
            return Ok(BigRational::zero());
        };
        Ok(polynomial
            .terms()
            .map(|(powers, coefficient)| {
                let numerator: BigInt = powers.iter().map(|&e| factorial(e as usize)).product();
                let denominator =
                    factorial(self.dimension + powers.iter().map(|&e| e as usize).sum::<usize>());
                coefficient * BigRational::new(numerator, denominator)
            })
            .sum())
    }

    pub(super) const fn zero(dimension: usize, degree: usize) -> Self {
        Self {
            dimension,
            degree,
            coefficients: BTreeMap::new(),
        }
    }

    pub(super) fn add_scaled(
        &mut self,
        form: &Self,
        factor: &BigRational,
    ) -> Result<(), FeecError> {
        assert_eq!(self.shape(), form.shape());
        if !factor.is_zero() {
            let factor = Expr::from_normalized_rational(factor.clone());
            for (&mask, polynomial) in &form.coefficients {
                self.add_term(
                    mask,
                    Polynomial::from_expr(&(factor.clone() * polynomial.to_expr()))?,
                );
            }
        }
        Ok(())
    }

    fn add_term(&mut self, mask: u8, coefficient: Polynomial) {
        if !coefficient.is_zero() {
            let sum = self
                .coefficients
                .remove(&mask)
                .map_or_else(|| coefficient.clone(), |p| p.add(&coefficient));
            if !sum.is_zero() {
                self.coefficients.insert(mask, sum);
            }
        }
    }
}

/// The barycentric monomial `λ_(i₀) dλ_(i₁) ∧ … ∧ dλ_(i_k)`.
pub fn barycentric_term(dimension: usize, vertices: &[usize]) -> Result<ReferenceForm, FeecError> {
    validate_vertices(dimension, vertices)?;
    let mut form =
        ReferenceForm::from_coefficients(dimension, 0, [(0, barycentric(dimension, vertices[0]))])?;
    for &vertex in &vertices[1..] {
        let scalar =
            ReferenceForm::from_coefficients(dimension, 0, [(0, barycentric(dimension, vertex))])?;
        form = form.wedge(&scalar.exterior_derivative()?)?;
    }
    Ok(form)
}

/// Whitney form normalized to integrate to one on the designated oriented simplex.
pub fn whitney_form(dimension: usize, vertices: &[usize]) -> Result<ReferenceForm, FeecError> {
    validate_vertices(dimension, vertices)?;
    let degree = vertices.len() - 1;
    let norm = BigRational::from_integer(factorial(degree));
    let mut sum = ReferenceForm::zero(dimension, degree);
    for i in 0..vertices.len() {
        let mut order = vertices.to_vec();
        order[..=i].rotate_right(1);
        let scale = if i.is_multiple_of(2) {
            norm.clone()
        } else {
            -&norm
        };
        sum.add_scaled(&barycentric_term(dimension, &order)?, &scale)?;
    }
    Ok(sum)
}

pub(super) fn coordinate(index: usize) -> Symbol {
    Symbol::new(format!("x{}", index + 1))
}

fn validate_vertices(dimension: usize, vertices: &[usize]) -> Result<(), FeecError> {
    if dimension > 3
        || vertices.is_empty()
        || vertices
            .iter()
            .enumerate()
            .any(|(i, v)| *v > dimension || vertices[..i].contains(v))
    {
        Err(FeecError::Parameters)
    } else {
        Ok(())
    }
}

fn barycentric(dimension: usize, vertex: usize) -> Expr {
    if vertex == 0 {
        Expr::integer(1)
            - (0..dimension)
                .map(|i| Expr::symbol(coordinate(i).name()))
                .sum::<Expr>()
    } else {
        Expr::symbol(coordinate(vertex - 1).name())
    }
}

fn wedge_sign(left: u8, right: u8) -> i8 {
    let inversions: u32 = (0..3)
        .filter(|&j| left & (1 << j) != 0)
        .map(|j| (right & ((1 << j) - 1)).count_ones())
        .sum();
    if inversions.is_multiple_of(2) { 1 } else { -1 }
}

fn factorial(n: usize) -> BigInt {
    (1..=n).map(BigInt::from).product()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitney_periods_orientation_and_exact_exterior_differential() {
        for n in 1..=3 {
            let face = (0..n).collect::<Vec<_>>();
            let w = whitney_form(n, &face).unwrap();
            assert_eq!(
                w.trace(&face).unwrap().integrate().unwrap(),
                BigRational::one()
            );
            let whole = (0..=n).collect::<Vec<_>>();
            let dw = w.exterior_derivative().unwrap();
            assert!(dw.exterior_derivative().unwrap().is_zero());
            assert_eq!(
                dw.trace(&whole).unwrap().integrate().unwrap(),
                BigRational::from_integer((if n.is_multiple_of(2) { 1 } else { -1 }).into())
            );
        }
    }
}
