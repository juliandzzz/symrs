use std::collections::BTreeMap;

use num_rational::BigRational;

use crate::curves::CurveError;
use crate::rational::univariate::UniPolynomial;

/// A closed point, labeled by its projection fiber and monic residue polynomial.
///
/// On regular finite fibers the residue generator is the original y coordinate.
/// At a node it is the branch slope `dy/du` in the projection coordinate `u`.
/// At infinity it is y divided by the projection (by its `(g+1)`st power for a
/// hyperelliptic model). Obtain places from a [`super::RiemannRochCurve`].
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Place {
    center: PlaceCenter,
    residue: Vec<BigRational>,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum PlaceCenter {
    Infinity,
    Affine(BigRational),
    Node { u: BigRational, y: BigRational },
}

impl Place {
    pub(super) fn new(fiber: Option<BigRational>, residue: &UniPolynomial) -> Self {
        Self {
            center: fiber.map_or(PlaceCenter::Infinity, PlaceCenter::Affine),
            residue: residue.coefficients().to_vec(),
        }
    }

    pub(super) fn at_node(fiber: BigRational, y: BigRational, tangent: &UniPolynomial) -> Self {
        Self {
            center: PlaceCenter::Node { u: fiber, y },
            residue: tangent.coefficients().to_vec(),
        }
    }

    /// The original y coordinate of a node, if this place is a branch over one.
    pub fn node_y(&self) -> Option<&BigRational> {
        if let PlaceCenter::Node { y, .. } = &self.center {
            Some(y)
        } else {
            None
        }
    }

    /// The finite projection value, or `None` at infinity.
    pub fn projection_value(&self) -> Option<&BigRational> {
        match &self.center {
            PlaceCenter::Infinity => None,
            PlaceCenter::Affine(u) | PlaceCenter::Node { u, .. } => Some(u),
        }
    }

    /// The monic minimal polynomial of the residue generator over Q.
    pub fn residue_polynomial(&self) -> UniPolynomial {
        UniPolynomial::from_coefficients(self.residue.iter().cloned())
    }

    /// The residue field degree over Q.
    pub fn degree(&self) -> usize {
        self.residue.len() - 1
    }

    pub(super) fn with_chart<'a, T, R>(
        &'a self,
        affine: &'a T,
        infinity: &'a T,
        select: impl FnOnce(&'a T, &'a PlaceCenter, UniPolynomial) -> R,
    ) -> R {
        let chart = match self.center {
            PlaceCenter::Infinity => infinity,
            PlaceCenter::Affine(_) | PlaceCenter::Node { .. } => affine,
        };
        select(chart, &self.center, self.residue_polynomial())
    }
}

/// A finite integer linear combination of closed places.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Divisor {
    coefficients: BTreeMap<Place, i64>,
}

impl Divisor {
    /// Combines duplicate places and drops zero coefficients.
    pub fn from_terms(terms: impl IntoIterator<Item = (Place, i64)>) -> Result<Self, CurveError> {
        let mut divisor = Self::default();
        for (place, coefficient) in terms {
            divisor.accumulate(place, coefficient, i64::checked_add)?;
        }
        Ok(divisor)
    }

    /// Returns the nonzero terms in canonical place order.
    pub fn terms(&self) -> impl Iterator<Item = (&Place, i64)> {
        self.coefficients
            .iter()
            .map(|(place, coefficient)| (place, *coefficient))
    }

    /// Returns the coefficient of a place, or zero when absent.
    pub fn coefficient(&self, place: &Place) -> i64 {
        self.coefficients.get(place).copied().unwrap_or(0)
    }

    /// Computes the sum of coefficients weighted by their residue field degrees.
    pub fn degree(&self) -> num_bigint::BigInt {
        self.terms()
            .map(|(place, n)| num_bigint::BigInt::from(place.degree()) * n)
            .sum()
    }

    /// Adds two divisors, reporting coefficient overflow.
    pub fn checked_add(&self, other: &Self) -> Result<Self, CurveError> {
        self.combine(other, i64::checked_add)
    }

    /// Subtracts two divisors, reporting coefficient overflow.
    pub fn checked_sub(&self, other: &Self) -> Result<Self, CurveError> {
        self.combine(other, i64::checked_sub)
    }

    fn combine(&self, other: &Self, op: fn(i64, i64) -> Option<i64>) -> Result<Self, CurveError> {
        let mut result = self.clone();
        for (place, coefficient) in other.terms() {
            result.accumulate(place.clone(), coefficient, op)?;
        }
        Ok(result)
    }

    fn accumulate(
        &mut self,
        place: Place,
        coefficient: i64,
        op: fn(i64, i64) -> Option<i64>,
    ) -> Result<(), CurveError> {
        let total = op(self.coefficient(&place), coefficient)
            .ok_or(CurveError::LimitExceeded("divisor coefficient"))?;
        if total == 0 {
            self.coefficients.remove(&place);
        } else {
            self.coefficients.insert(place, total);
        }
        Ok(())
    }
}
