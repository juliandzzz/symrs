use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::Polynomial;
use symrs_core::Symbol;

use super::fiber_polynomial::FiberPolynomial as Poly;
use super::{GeometryResult, Matrix, PositiveGeometryError, RF};

#[derive(Clone, Debug)]
pub(super) struct Fiber {
    numerator: Poly,
    divisor: Poly,
    transverse: FiberForm,
    rank: usize,
}

impl Fiber {
    pub(super) fn analyze(
        fiber: &Symbol,
        base: &Symbol,
        factors: &[(Polynomial, BigRational)],
    ) -> GeometryResult<Self> {
        let mut blocks = Vec::new();
        let mut transverse = FiberForm::zero();
        for (factor, weight) in factors {
            let polynomial = Poly::from_polynomial(factor, fiber, base)?;
            if polynomial.is_zero() {
                return Err(PositiveGeometryError::CoupledCoordinates);
            }
            if weight.is_zero() {
                continue;
            }
            let weighted = polynomial
                .base_derivative(base)?
                .scale(&RF::from(weight.clone()))?;
            transverse = transverse.add(&FiberForm::new(weighted, polynomial.clone())?)?;
            accumulate_multiplicities(polynomial, weight, &mut blocks)?;
        }
        let mut numerator = Poly::default();
        let mut divisor = Poly::one();
        let mut infinity = BigRational::zero();
        for (block, weight) in blocks.into_iter().filter(|(_, w)| !w.is_zero()) {
            if weight.is_integer() {
                return Err(PositiveGeometryError::FiberResonance);
            }
            infinity -= &weight
                * BigRational::from_integer(block.degree().expect("nonconstant block").into());
            numerator = numerator
                .mul(&block)?
                .add(&divisor.mul(&block.derivative()?.scale(&RF::from(weight))?)?)?;
            divisor = divisor.mul(&block)?;
        }
        let degree = divisor.degree().expect("monic fiber divisor");
        if degree != 0 && infinity.is_integer() {
            return Err(PositiveGeometryError::FiberResonance);
        }
        Ok(Self {
            numerator,
            divisor,
            transverse,
            rank: degree.saturating_sub(1),
        })
    }

    pub(super) fn pairing(&self) -> GeometryResult<Matrix> {
        if self.rank == 0 {
            return Ok(Matrix::zeros(0, 0)?);
        }
        // For e_a=x^a/D the infinity residue vanishes and the finite residues
        // are x^(a+b)/(D' N). Their sum is the top coefficient of x^(a+b)/N mod D.
        let inverse = self.numerator.inverse_mod(&self.divisor)?;
        let x = Poly::monomial(1, RF::one());
        let mut power = inverse;
        let moments = (0..2 * self.rank - 1)
            .map(|_| {
                let moment = power.coefficient(self.rank);
                power = power.mul(&x)?.rem(&self.divisor)?;
                Ok(moment)
            })
            .collect::<GeometryResult<Vec<_>>>()?;
        Ok(Matrix::from_rows(
            (0..self.rank)
                .map(|a| moments[a..a + self.rank].to_vec())
                .collect(),
        )?)
    }

    pub(super) fn connection(&self, base: &Symbol, dual: bool) -> GeometryResult<Matrix> {
        let mut rows = Vec::with_capacity(self.rank);
        for a in 0..self.rank {
            let power = Poly::monomial(a, RF::one());
            let basis = FiberForm {
                num: power.clone(),
                den: self.divisor.clone(),
            };
            let derivative = FiberForm::new(
                power
                    .mul(&self.divisor.base_derivative(base)?)?
                    .scale(&RF::one().neg())?,
                self.divisor.mul(&self.divisor)?,
            )?;
            let weighted = self.transverse.mul(&basis, dual)?;
            rows.push(self.reduce(derivative.add(&weighted)?, dual)?);
        }
        Ok(Matrix::from_rows(rows)?)
    }

    pub(super) fn project(
        &self,
        coefficient: &RF,
        fiber: &Symbol,
        base: &Symbol,
        dual: bool,
    ) -> GeometryResult<Matrix> {
        let numerator = Poly::from_polynomial(coefficient.numerator(), fiber, base)?;
        let denominator = Poly::from_polynomial(coefficient.denominator(), fiber, base)?;
        Ok(Matrix::new(
            1,
            self.rank,
            self.reduce(
                FiberForm {
                    num: numerator,
                    den: denominator,
                },
                dual,
            )?,
        )?)
    }

    /// Twisted Hermite reduction computes the same projection as pairing with
    /// the opposite basis and multiplying by its inverse intersection matrix.
    fn reduce(&self, form: FiberForm, dual: bool) -> GeometryResult<Vec<RF>> {
        let degree = self.divisor.degree().expect("monic fiber divisor");
        let weight = if dual {
            self.numerator.scale(&RF::one().neg())?
        } else {
            self.numerator.clone()
        };
        let (mut value, mut order) = numerator_over_divisor_power(form, &self.divisor)?;
        if degree == 0 {
            return Ok(Vec::new());
        }
        let derivative = self.divisor.derivative()?;
        while order > 1 {
            let k = RF::from(BigRational::from_integer((order - 1).into()));
            let local = weight.sub(&derivative.scale(&k)?)?;
            let primitive = value
                .rem(&self.divisor)?
                .mul(&local.inverse_mod(&self.divisor)?)?
                .rem(&self.divisor)?;
            let exact = self
                .divisor
                .mul(&primitive.derivative()?)?
                .add(&local.mul(&primitive)?)?;
            value = value.sub(&exact)?.exact_div(&self.divisor)?;
            order -= 1;
        }
        while let Some(n) = value.degree().filter(|&n| n >= degree - 1) {
            let xk = Poly::monomial(n + 1 - degree, RF::one());
            let exact = self
                .divisor
                .mul(&xk.derivative()?)?
                .add(&weight.mul(&xk)?)?;
            let scale = value.coefficient(n).div(&exact.coefficient(n))?;
            value = value.sub(&exact.scale(&scale)?)?;
        }
        Ok(value.into_coefficients(self.rank))
    }
}

fn accumulate_multiplicities(
    mut factor: Poly,
    weight: &BigRational,
    blocks: &mut Vec<(Poly, BigRational)>,
) -> GeometryResult<()> {
    while factor.degree().is_some_and(|degree| degree > 0) {
        let repeated = factor.gcd(&factor.derivative()?)?;
        let support = factor.exact_div(&repeated)?;
        let mut remaining = support.gcd(&support)?;
        let old = std::mem::take(blocks);
        for (block, residue) in old {
            let common = block.gcd(&remaining)?;
            if common.degree() == Some(0) {
                blocks.push((block, residue));
            } else {
                let rest = block.exact_div(&common)?;
                remaining = remaining.exact_div(&common)?;
                if rest.degree() != Some(0) {
                    blocks.push((rest, residue.clone()));
                }
                blocks.push((common, residue + weight));
            }
        }
        if remaining.degree() != Some(0) {
            blocks.push((remaining, weight.clone()));
        }
        factor = repeated;
    }
    Ok(())
}

fn numerator_over_divisor_power(form: FiberForm, divisor: &Poly) -> GeometryResult<(Poly, usize)> {
    let mut remaining = form.den.clone();
    let mut power = divisor.clone();
    let mut order = 1;
    loop {
        let common = remaining.gcd(divisor)?;
        remaining = remaining.exact_div(&common)?;
        if remaining.degree() == Some(0) {
            return Ok((form.num.mul(&power.exact_div(&form.den)?)?, order));
        }
        if common.degree() == Some(0) {
            return Err(PositiveGeometryError::UnsupportedFiberPole);
        }
        power = power.mul(divisor)?;
        order += 1;
    }
}

#[derive(Clone, Debug)]
struct FiberForm {
    num: Poly,
    den: Poly,
}

impl FiberForm {
    fn zero() -> Self {
        Self {
            num: Poly::default(),
            den: Poly::one(),
        }
    }

    fn new(num: Poly, den: Poly) -> GeometryResult<Self> {
        let common = num.gcd(&den)?;
        Ok(Self {
            num: num.exact_div(&common)?,
            den: den.exact_div(&common)?,
        })
    }

    fn add(&self, rhs: &Self) -> GeometryResult<Self> {
        Self::new(
            self.num.mul(&rhs.den)?.add(&rhs.num.mul(&self.den)?)?,
            self.den.mul(&rhs.den)?,
        )
    }

    fn mul(&self, rhs: &Self, negate: bool) -> GeometryResult<Self> {
        let num = self.num.mul(&rhs.num)?;
        let num = if negate {
            num.scale(&RF::one().neg())?
        } else {
            num
        };
        Self::new(num, self.den.mul(&rhs.den)?)
    }
}
