use num_rational::BigRational;
use num_traits::Signed;
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError, factor_over_extension,
};

use super::number_field::{adjoin_root, embed, split};
use super::rational::Rat;
use super::{KovacicError, ratio};

pub(super) struct Singularities {
    field: AlgebraicExtension,
    r: Rat,
    poles: Vec<Pole>,
    infinity: Infinity,
}

pub(super) struct Pole {
    at: AlgExtElem,
    order: usize,
    leading: Vec<AlgExtElem>,
}

pub(super) enum Infinity {
    Regular(AlgExtElem),
    Irregular {
        order: i64,
        leading: Vec<AlgExtElem>,
    },
}

impl Singularities {
    pub(super) fn new(field: &AlgebraicExtension, r: Rat) -> Result<Self, KovacicError> {
        let d = r.denominator();
        let square_free = d.exact_div(&d.gcd(&d.derivative())?)?;
        let (field, roots) = split(field.clone(), square_free)?;
        let lifted = lift(&r, &field.generator())?;
        Self::at_roots(field, lifted, roots)
    }

    pub(super) fn field(&self) -> &AlgebraicExtension {
        &self.field
    }

    pub(super) fn potential(&self) -> &Rat {
        &self.r
    }

    pub(super) fn poles(&self) -> &[Pole] {
        &self.poles
    }

    pub(super) fn infinity(&self) -> &Infinity {
        &self.infinity
    }

    /// Adjoins exactly the constants needed to resolve local Case 1 branches.
    pub(super) fn with_square_roots(
        &self,
        mut values: Vec<AlgExtElem>,
    ) -> Result<(Self, Vec<AlgExtElem>), KovacicError> {
        let mut image = self.field.generator();
        let mut roots = Vec::with_capacity(values.len());
        for index in 0..values.len() {
            let value = &values[index];
            let field = value.field();
            if let Some(q) = rational_sqrt(value) {
                roots.push(field.from_rational(q));
                continue;
            }
            let quadratic = ExtPoly::new(field, vec![value.neg(), field.zero(), field.one()])?;
            let factorization = factor_over_extension(&quadratic)?;
            let factor = &factorization.factors()[0].0;
            if factor.degree() == Some(1) {
                roots.push(factor.coefficient(0).neg());
                continue;
            }
            let (new_image, root) = adjoin_root(field, factor)?;
            for value in roots.iter_mut().chain(values[index + 1..].iter_mut()) {
                *value = embed(value, &new_image)?;
            }
            image = embed(&image, &new_image)?;
            roots.push(root);
        }
        let positions = self
            .poles
            .iter()
            .map(|pole| embed(&pole.at, &image))
            .collect::<Result<_, _>>()?;
        Ok((
            Self::at_roots(image.field().clone(), lift(&self.r, &image)?, positions)?,
            roots,
        ))
    }

    fn at_roots(
        field: AlgebraicExtension,
        r: Rat,
        roots: Vec<AlgExtElem>,
    ) -> Result<Self, KovacicError> {
        let poles = roots
            .into_iter()
            .map(|at| Pole::from_potential(&r, at))
            .collect::<Result<_, _>>()?;
        let infinity = Infinity::from_potential(&field, &r)?;
        Ok(Self {
            field,
            r,
            poles,
            infinity,
        })
    }
}

impl Pole {
    pub(super) fn order(&self) -> usize {
        self.order
    }

    pub(super) fn leading(&self) -> &[AlgExtElem] {
        &self.leading
    }

    /// Builds the principal part from coefficients ordered from the largest pole to the residue.
    pub(super) fn principal_part(&self, coefficients: &[AlgExtElem]) -> Result<Rat, KovacicError> {
        let field = self.at.field();
        let numerator = ExtPoly::new(field, coefficients.to_vec())?.shift(&self.at.neg())?;
        let linear = ExtPoly::new(field, vec![self.at.neg(), field.one()])?;
        let order = u32::try_from(coefficients.len()).map_err(|_| KovacicError::DegreeOverflow)?;
        Ok(Rat::new(numerator, linear.pow(order)?)?)
    }

    fn from_potential(r: &Rat, at: AlgExtElem) -> Result<Self, ExtensionError> {
        let numerator = r.numerator().shift(&at)?;
        let denominator = r.denominator().shift(&at)?;
        let order = (0..=denominator.degree().expect("nonzero denominator"))
            .find(|&j| !denominator.coefficient(j).is_zero())
            .expect("nonzero denominator");
        let count = (order / 2).max(1);
        let leading = quotient_series(
            count,
            |i| numerator.coefficient(i),
            |i| denominator.coefficient(i + order),
        )?;
        Ok(Self { at, order, leading })
    }
}

impl Infinity {
    fn from_potential(field: &AlgebraicExtension, r: &Rat) -> Result<Self, KovacicError> {
        let Some(n) = r.numerator().degree() else {
            return Ok(Self::Regular(field.zero()));
        };
        let d = r.denominator().degree().expect("nonzero denominator");
        let degree = |k| i64::try_from(k).map_err(|_| KovacicError::DegreeOverflow);
        let order = degree(d)? - degree(n)?;
        if order >= 2 {
            let c = if order == 2 {
                r.numerator()
                    .coefficient(n)
                    .div(&r.denominator().coefficient(d))?
            } else {
                field.zero()
            };
            return Ok(Self::Regular(c));
        }
        let reversed = |poly: &ExtPoly, high: usize, i: usize| {
            high.checked_sub(i)
                .map_or_else(|| field.zero(), |j| poly.coefficient(j))
        };
        let count = if order <= 0 && order % 2 == 0 {
            usize::try_from(-order / 2 + 2).map_err(|_| KovacicError::DegreeOverflow)?
        } else {
            1
        };
        let leading = quotient_series(
            count,
            |i| reversed(r.numerator(), n, i),
            |i| reversed(r.denominator(), d, i),
        )?;
        Ok(Self::Irregular { order, leading })
    }
}

pub(super) fn discriminant(coefficient: &AlgExtElem) -> Result<AlgExtElem, ExtensionError> {
    let field = coefficient.field();
    coefficient
        .mul(&field.from_rational(ratio(4, 1)))?
        .add(&field.one())
}

pub(super) fn rational_sqrt(value: &AlgExtElem) -> Option<BigRational> {
    let value = value.as_rational()?;
    if value.is_negative() {
        return None;
    }
    let n = value.numer().sqrt();
    let d = value.denom().sqrt();
    (&n * &n == *value.numer() && &d * &d == *value.denom()).then(|| BigRational::new(n, d))
}

fn lift(r: &Rat, image: &AlgExtElem) -> Result<Rat, KovacicError> {
    let polynomial = |f: &ExtPoly| {
        let coefficients = f
            .degree()
            .into_iter()
            .flat_map(|d| 0..=d)
            .map(|j| embed(&f.coefficient(j), image))
            .collect::<Result<_, _>>()?;
        Ok::<_, KovacicError>(ExtPoly::new(image.field(), coefficients)?)
    };
    Ok(Rat::new(
        polynomial(r.numerator())?,
        polynomial(r.denominator())?,
    )?)
}

fn quotient_series(
    count: usize,
    numerator: impl Fn(usize) -> AlgExtElem,
    denominator: impl Fn(usize) -> AlgExtElem,
) -> Result<Vec<AlgExtElem>, ExtensionError> {
    let inverse = denominator(0).inverse()?;
    let mut coefficients: Vec<AlgExtElem> = Vec::with_capacity(count);
    for j in 0..count {
        let remainder = (1..=j).try_fold(numerator(j), |a, k| {
            a.sub(&denominator(k).mul(&coefficients[j - k])?)
        })?;
        coefficients.push(remainder.mul(&inverse)?);
    }
    Ok(coefficients)
}
