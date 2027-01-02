use num_rational::BigRational;
use symrs_algebra::Polynomial;
use symrs_core::Symbol;

use super::{GeometryResult, Matrix, Poly, PositiveGeometryError, RF};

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
        factors: &[(Polynomial, RF)],
    ) -> GeometryResult<Self> {
        let mut blocks = Vec::new();
        let mut transverse = FiberForm::zero(fiber);
        for (factor, weight) in factors {
            if weight.is_zero() {
                continue;
            }
            let polynomial = Poly::from_polynomial(factor, fiber)?;
            let weighted = base_derivative(&polynomial, base)?.scale_by(weight)?;
            accumulate_multiplicities(&polynomial, weight, &mut blocks)?;
            transverse = transverse.add(&FiberForm::new(weighted, polynomial)?)?;
        }
        let mut numerator = Poly::zero(fiber.clone());
        let mut divisor = Poly::one(fiber.clone());
        let mut infinity = RF::zero();
        for (block, weight) in blocks.into_iter().filter(|(_, w)| !w.is_zero()) {
            if weight.as_rational().is_some_and(|a| a.is_integer()) {
                return Err(PositiveGeometryError::FiberResonance);
            }
            let degree = block.degree().expect("nonconstant block");
            infinity =
                infinity.sub(&weight.mul(&RF::from(BigRational::from_integer(degree.into())))?)?;
            numerator = numerator
                .mul(&block)?
                .add(&divisor.mul(&block.derivative()?.scale_by(&weight)?)?)?;
            divisor = divisor.mul(&block)?;
        }
        let degree = divisor.degree().expect("monic fiber divisor");
        if degree != 0 && infinity.as_rational().is_some_and(|a| a.is_integer()) {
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
        let mut power = self
            .numerator
            .inverse_mod(&self.divisor)?
            .ok_or(PositiveGeometryError::FiberResonance)?;
        let x = Poly::indeterminate(self.divisor.variable().clone());
        let moments = (0..2 * self.rank - 1)
            .map(|_| {
                let moment = power.coefficient(self.rank);
                power = power.mul(&x)?.div_rem(&self.divisor)?.1;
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
        let transverse_derivative = base_derivative(&self.divisor, base)?.neg();
        let squared = self.divisor.mul(&self.divisor)?;
        for a in 0..self.rank {
            let power = fiber_power(self.divisor.variable(), a)?;
            let basis = FiberForm {
                num: power.clone(),
                den: self.divisor.clone(),
            };
            let derivative = FiberForm::new(power.mul(&transverse_derivative)?, squared.clone())?;
            let weighted = self.transverse.mul(&basis, dual)?;
            rows.push(self.reduce(derivative.add(&weighted)?, dual)?);
        }
        Ok(Matrix::from_rows(rows)?)
    }

    pub(super) fn project(&self, coefficient: &RF, dual: bool) -> GeometryResult<Matrix> {
        let fiber = self.divisor.variable();
        let numerator = Poly::from_polynomial(coefficient.numerator(), fiber)?;
        let denominator = Poly::from_polynomial(coefficient.denominator(), fiber)?;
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
            self.numerator.neg()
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
            let local = weight.sub(&derivative.scale_by(&k)?)?;
            let inverse = local
                .inverse_mod(&self.divisor)?
                .ok_or(PositiveGeometryError::FiberResonance)?;
            let primitive = value
                .div_rem(&self.divisor)?
                .1
                .mul(&inverse)?
                .div_rem(&self.divisor)?
                .1;
            let exact = self
                .divisor
                .mul(&primitive.derivative()?)?
                .add(&local.mul(&primitive)?)?;
            value = value.sub(&exact)?.exact_quotient(&self.divisor)?;
            order -= 1;
        }
        while let Some(n) = value.degree().filter(|&n| n >= degree - 1) {
            let xk = fiber_power(self.divisor.variable(), n + 1 - degree)?;
            let exact = self
                .divisor
                .mul(&xk.derivative()?)?
                .add(&weight.mul(&xk)?)?;
            let scale = value.coefficient(n).div(&exact.coefficient(n))?;
            value = value.sub(&exact.scale_by(&scale)?)?;
        }
        let mut coordinates = value.into_coefficients();
        coordinates.resize_with(self.rank, RF::zero);
        Ok(coordinates)
    }
}

fn fiber_power(fiber: &Symbol, power: usize) -> GeometryResult<Poly> {
    let mut coefficients = vec![RF::zero(); power];
    coefficients.push(RF::one());
    Ok(Poly::from_coefficients(fiber.clone(), coefficients)?)
}

fn base_derivative(poly: &Poly, base: &Symbol) -> GeometryResult<Poly> {
    let coefficients = poly
        .coefficients()
        .iter()
        .map(|c| c.partial_derivative(base))
        .collect::<Result<_, _>>()?;
    Ok(Poly::from_coefficients(
        poly.variable().clone(),
        coefficients,
    )?)
}

fn accumulate_multiplicities(
    factor: &Poly,
    weight: &RF,
    blocks: &mut Vec<(Poly, RF)>,
) -> GeometryResult<()> {
    for component in factor.square_free_factorization()?.factors {
        let mut remaining = component.factor;
        let weight = weight.mul(&RF::from(BigRational::from_integer(
            component.multiplicity.into(),
        )))?;
        let old = std::mem::take(blocks);
        for (block, residue) in old {
            let common = block.gcd(&remaining)?;
            if common.degree() == Some(0) {
                blocks.push((block, residue));
            } else {
                let rest = block.exact_quotient(&common)?;
                remaining = remaining.exact_quotient(&common)?;
                if rest.degree() != Some(0) {
                    blocks.push((rest, residue.clone()));
                }
                blocks.push((common, residue.add(&weight)?));
            }
        }
        if remaining.degree() != Some(0) {
            blocks.push((remaining, weight));
        }
    }
    Ok(())
}

fn numerator_over_divisor_power(form: FiberForm, divisor: &Poly) -> GeometryResult<(Poly, usize)> {
    let mut remaining = form.den.clone();
    let mut power = divisor.clone();
    let mut order = 1;
    loop {
        let common = remaining.gcd(divisor)?;
        remaining = remaining.exact_quotient(&common)?;
        if remaining.degree() == Some(0) {
            return Ok((form.num.mul(&power.exact_quotient(&form.den)?)?, order));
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
    fn zero(fiber: &Symbol) -> Self {
        Self {
            num: Poly::zero(fiber.clone()),
            den: Poly::one(fiber.clone()),
        }
    }

    fn new(num: Poly, den: Poly) -> GeometryResult<Self> {
        let common = num.gcd(&den)?;
        Ok(Self {
            num: num.exact_quotient(&common)?,
            den: den.exact_quotient(&common)?,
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
        let num = if negate { num.neg() } else { num };
        Self::new(num, self.den.mul(&rhs.den)?)
    }
}
