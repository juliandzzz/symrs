//! Algebraic substitution through a finite quotient of the coefficient field.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunctionMatrix, UniPolynomial};

use crate::Symbol;
use crate::math::rational_function::RationalFunction as Rat;

use super::closure::{
    compose_series, convolution, differential_annihilator, differential_system,
    differentiate_field, quotient_series,
};
use super::series::HolonomicFunction;
use super::support::{HolonomicError, HolonomicLimits, integer, order};

impl HolonomicFunction {
    /// Substitutes the branch of `z^m + sum_i coefficients[i](x) z^i = 0`
    /// with `z(0) = self.center()` and nonzero derivative with respect to z at the origin.
    /// Coefficients must be regular at zero. Quotient operations are over `Q(x)`;
    /// the implicit derivative and substituted denominators must be units in that quotient.
    pub fn compose_implicit(
        &self,
        coefficients: &[Rat],
        variable: &Symbol,
    ) -> Result<Self, HolonomicError> {
        let limits = self.limits();
        let extension = Extension::new(coefficients, variable, limits)?;
        let derivative_at_zero = extension.validate_branch(self.center())?;
        if order(self.annihilator())? == 0 {
            return Self::new(self.annihilator().clone(), Vec::new(), limits);
        }
        let system = extension.lift_system(
            &differential_system(self.annihilator(), variable)?,
            self.center(),
        )?;
        let mut start = vec![Rat::zero(); system.len()];
        start[0] = Rat::one();
        let operator = differential_annihilator(&system, start, variable, limits)?;
        Self::from_taylor(operator, BigRational::zero(), limits, |count| {
            if count == 0 {
                return Ok(Vec::new());
            }
            let mut inner = extension.branch_series(self.center(), &derivative_at_zero, count)?;
            inner[0].set_zero();
            Ok(compose_series(self.coefficients(count)?, &inner))
        })
    }
}

struct Extension<'a> {
    modulus: &'a [Rat],
    variable: &'a Symbol,
    limits: HolonomicLimits,
    analytic_modulus: Vec<(UniPolynomial, UniPolynomial)>,
}

impl<'a> Extension<'a> {
    fn new(
        modulus: &'a [Rat],
        variable: &'a Symbol,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        if modulus.is_empty() {
            return Err(HolonomicError::InvalidAlgebraicBranch);
        }
        limits.check_degree(modulus.len())?;
        limits.check_matrix(modulus.len(), modulus.len())?;
        let analytic_modulus = modulus
            .iter()
            .map(|p| {
                let pair = limits.univariate(p, variable)?;
                if pair.1.coefficient(0).is_zero() {
                    return Err(HolonomicError::InvalidAlgebraicBranch);
                }
                Ok(pair)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            modulus,
            variable,
            limits,
            analytic_modulus,
        })
    }

    fn validate_branch(&self, value: &BigRational) -> Result<BigRational, HolonomicError> {
        let coefficients = self
            .analytic_modulus
            .iter()
            .map(|(p, q)| p.coefficient(0) / q.coefficient(0))
            .chain(std::iter::once(BigRational::one()));
        let fiber = UniPolynomial::from_coefficients(coefficients);
        let derivative = fiber.derivative().evaluate(value);
        if !fiber.evaluate(value).is_zero() || derivative.is_zero() {
            return Err(HolonomicError::InvalidAlgebraicBranch);
        }
        Ok(derivative)
    }

    fn lift_system(
        &self,
        system: &[Vec<Rat>],
        center: &BigRational,
    ) -> Result<Vec<Vec<Rat>>, HolonomicError> {
        let depth = self.modulus.len();
        let dim = system.len() * depth;
        self.limits.check_matrix(dim, dim + 1)?;
        let z = if depth == 1 {
            vec![self.modulus[0].neg()]
        } else {
            self.basis(1)
        };
        let mut displacement = z;
        displacement[0] = displacement[0].sub(&Rat::from_rational(center.clone()))?;
        let z_derivative = self.implicit_derivative()?;
        let mut rows = Vec::with_capacity(dim);
        for (i, row) in system.iter().enumerate() {
            let specialized = row
                .iter()
                .map(|value| self.substitute(value, &displacement))
                .collect::<Result<Vec<_>, _>>()?;
            for j in 0..depth {
                let power_times_derivative = self.product(&self.basis(j), &z_derivative)?;
                let mut out = specialized
                    .iter()
                    .map(|value| self.product(&power_times_derivative, value))
                    .collect::<Result<Vec<_>, _>>()?;
                if j != 0 {
                    let gradient = self.product(&self.basis(j - 1), &z_derivative)?;
                    let scale = Rat::from_rational(integer(j));
                    for (entry, addend) in out[i].iter_mut().zip(gradient) {
                        *entry = entry.add(&addend.mul(&scale)?)?;
                    }
                }
                rows.push(out.into_iter().flatten().collect());
            }
        }
        Ok(rows)
    }

    fn branch_series(
        &self,
        constant: &BigRational,
        derivative: &BigRational,
        count: usize,
    ) -> Result<Vec<BigRational>, HolonomicError> {
        self.limits.check_matrix(count, count)?;
        let polynomials: Vec<_> = self
            .analytic_modulus
            .iter()
            .map(|(p, q)| quotient_series(p, q, count))
            .collect();
        let mut root = vec![constant.clone()];
        for n in 1..count {
            let mut residual = vec![BigRational::one()];
            for p in polynomials.iter().rev() {
                residual = convolution(&residual, &root, n + 1);
                for (value, coefficient) in residual.iter_mut().zip(p) {
                    *value += coefficient;
                }
            }
            let value = -&residual[n] / derivative;
            self.limits.check_rational(&value)?;
            root.push(value);
        }
        Ok(root)
    }

    fn implicit_derivative(&self) -> Result<Vec<Rat>, HolonomicError> {
        let dx = self
            .modulus
            .iter()
            .map(|p| differentiate_field(p, self.variable, self.limits).map(|p| p.neg()))
            .collect::<Result<Vec<_>, _>>()?;
        let dz = self
            .modulus
            .iter()
            .skip(1)
            .chain(std::iter::once(&Rat::one()))
            .enumerate()
            .map(|(i, p)| Ok(p.mul(&Rat::from_rational(integer(i + 1)))?))
            .collect::<Result<Vec<_>, HolonomicError>>()?;
        self.divide(&dx, &dz)
    }

    fn substitute(&self, value: &Rat, displacement: &[Rat]) -> Result<Vec<Rat>, HolonomicError> {
        let (p, q) = self.limits.univariate(value, self.variable)?;
        let evaluate = |p: &UniPolynomial| {
            let mut value = vec![Rat::zero(); self.modulus.len()];
            for i in (0..=p.degree().unwrap_or(0)).rev() {
                value = self.product(&value, displacement)?;
                value[0] = value[0].add(&Rat::from_rational(p.coefficient(i)))?;
            }
            Ok::<_, HolonomicError>(value)
        };
        self.divide(&evaluate(&p)?, &evaluate(&q)?)
    }

    fn divide(&self, numerator: &[Rat], denominator: &[Rat]) -> Result<Vec<Rat>, HolonomicError> {
        let n = self.modulus.len();
        let columns = (0..n)
            .map(|j| self.product(denominator, &self.basis(j)))
            .collect::<Result<Vec<_>, _>>()?;
        let matrix = RationalFunctionMatrix::from_rows(columns)?.transpose()?;
        let rhs = RationalFunctionMatrix::new(n, 1, numerator.to_vec())?;
        let solution = matrix.solve(&rhs)?;
        for value in solution.entries() {
            self.limits.univariate(value, self.variable)?;
        }
        Ok(solution.entries().to_vec())
    }

    fn product(&self, a: &[Rat], b: &[Rat]) -> Result<Vec<Rat>, HolonomicError> {
        let n = self.modulus.len();
        let mut result = vec![Rat::zero(); 2 * n - 1];
        for (i, a) in a.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
            for (j, b) in b.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                result[i + j] = result[i + j].add(&a.mul(b)?)?;
            }
        }
        for degree in (n..result.len()).rev() {
            let coefficient = result.pop().expect("nonempty product");
            if !coefficient.is_zero() {
                for (j, p) in self.modulus.iter().enumerate() {
                    let degree = degree - n + j;
                    result[degree] = result[degree].sub(&p.mul(&coefficient)?)?;
                }
            }
        }
        for value in &result {
            self.limits.univariate(value, self.variable)?;
        }
        Ok(result)
    }

    fn basis(&self, j: usize) -> Vec<Rat> {
        let mut value = vec![Rat::zero(); self.modulus.len()];
        value[j] = Rat::one();
        value
    }
}
