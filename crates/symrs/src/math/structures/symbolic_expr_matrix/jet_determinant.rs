//! Division-free determinants over truncated Taylor series at zero.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::integer_lcm;
use symrs_algebra::linear::{CanonicalRing, RingContext};
use symrs_algebra::series::{SeriesError, TruncatedPowerSeries as Jet};

use super::determinant::check_determinant_dimension;
use super::field::FieldWork;
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    berkowitz, check_storage, extend_conditions, resource_limit,
};
use crate::math::{SymbolicSeries, SymbolicSeriesError, symbolic_taylor_series};
use crate::{Expr, RationalFunction, Symbol, UniPolynomial};

type TaylorRow = BTreeMap<usize, SymbolicSeries>;

impl SymbolicExprMatrix {
    /// Returns `det(self) mod variable^order` as a polynomial in `variable`.
    /// The order is exclusive: use `k + 1` to retain degree `k`. Order zero
    /// gives zero. Source guards and local expansion conditions are retained.
    ///
    /// # Errors
    /// Requires a square matrix, regular Taylor entries at zero, and coefficients
    /// in the exact rational-function field with supported algebraic constants.
    pub fn determinant_jet(
        &self,
        variable: &Symbol,
        order: usize,
    ) -> Result<Expr, SymbolicMatrixError> {
        self.determinant_jet_with_limits(variable, order, SymbolicMatrixLimits::default())
    }

    /// As [`Self::determinant_jet`], subject to the given matrix limits.
    ///
    /// # Errors
    /// Also fails when matrix work, storage or expression bounds are exceeded.
    pub fn determinant_jet_with_limits(
        &self,
        variable: &Symbol,
        order: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        self.ensure_square()?;
        check_determinant_dimension(self.rows, limits)?;
        if order == 0 || self.stored_entries == 0 {
            let value = if self.rows == 0 && order != 0 {
                RationalFunction::one()
            } else {
                RationalFunction::zero()
            };
            return self.determinant_expression(&value, &FieldWork::new(limits), limits);
        }
        check_storage::<BigRational>(1, order)?;
        let mut guards = BTreeSet::new();
        let mut rows = vec![TaylorRow::new(); self.rows];
        let origin = Expr::integer(0);
        for (i, j, entry) in self.iter_stored() {
            let series =
                symbolic_taylor_series(entry, variable, &origin, order - 1).map_err(|error| {
                    match error {
                        SymbolicSeriesError::Cancelled(reason) => {
                            SymbolicMatrixError::Cancelled(reason)
                        }
                        other => other.into(),
                    }
                })?;
            extend_conditions(&mut guards, series.domain_conditions(), limits)?;
            if !series.terms().is_empty() {
                rows[i].insert(j, series);
            }
        }
        let mut coefficients = rows
            .iter()
            .flat_map(TaylorRow::values)
            .flat_map(|series| series.terms().iter().map(|(_, c)| c));
        let reserved = Expr::from(variable);
        let mut work = FieldWork::from_exprs(coefficients.clone().chain([&reserved]), limits)?;
        let slots = self.stored_entries.max(self.rows);
        let value = if coefficients.all(|c| c.as_rational().is_some()) {
            check_storage::<BigInt>(slots, order)?;
            rational_jet(
                &rows,
                variable,
                order,
                &mut work,
                limits.max_polynomial_terms,
            )?
        } else {
            check_storage::<RationalFunction>(slots, order)?;
            symbolic_jet(
                &rows,
                variable,
                order,
                &mut work,
                limits.max_polynomial_terms,
            )?
        };
        work.check_terms(&value)?;
        let result = work.expressions().convert(&value)?.with_conditions(guards);
        self.guarded_determinant(result, limits)
    }
}

// Clear one denominator per row before the Krylov products. In particular
// no pivot, not even a constant coefficient, needs to be invertible.
fn rational_jet(
    rows: &[TaylorRow],
    variable: &Symbol,
    order: usize,
    work: &mut FieldWork,
    max_terms: usize,
) -> Result<RationalFunction, SymbolicMatrixError> {
    let ring = JetRing {
        order,
        coefficients: CanonicalRing,
        max_terms,
        support: |n: &BigInt| usize::from(!n.is_zero()),
        scalar_error: |never| match never {},
    };
    let mut denominator = BigInt::one();
    let mut entries = Vec::with_capacity(rows.len());
    for row in rows {
        let mut scale = BigInt::one();
        for (_, c) in row.values().flat_map(SymbolicSeries::terms) {
            let q = c.as_rational().expect("rational Taylor coefficients");
            if !q.is_integer() {
                work.charge(1)?;
                scale = integer_lcm(&scale, q.denom());
            }
        }
        entries.push(ring.lower_row(row, work, |c, _| {
            let q = c.as_rational().expect("rational Taylor coefficients");
            Ok(q.numer() * (&scale / q.denom()))
        })?);
        denominator *= scale;
    }
    let value = berkowitz::determinant(&entries, &ring, work)?;
    let polynomial = UniPolynomial::from_coefficients(
        value
            .into_coefficients()
            .into_iter()
            .map(|n| BigRational::new(n, denominator.clone())),
    );
    Ok(RationalFunction::from_polynomial(
        polynomial.to_polynomial(variable),
    ))
}

fn symbolic_jet(
    rows: &[TaylorRow],
    variable: &Symbol,
    order: usize,
    work: &mut FieldWork,
    max_terms: usize,
) -> Result<RationalFunction, SymbolicMatrixError> {
    let ring = JetRing {
        order,
        coefficients: work.fork(),
        max_terms,
        support: |f: &RationalFunction| f.numerator().term_count(),
        scalar_error: std::convert::identity,
    };
    let mut entries = Vec::with_capacity(rows.len());
    for row in rows {
        entries.push(ring.lower_row(row, work, |c, w| w.parse(c))?);
    }
    let value = berkowitz::determinant(&entries, &ring, work)?;
    let t = RationalFunction::variable(variable.clone());
    let mut result = RationalFunction::zero();
    for coefficient in value.into_coefficients().into_iter().rev() {
        let shifted = work.mul(&result, &t)?;
        result = work.add(&shifted, &coefficient)?;
    }
    Ok(result)
}

struct JetRing<C, R: RingContext<C>> {
    order: usize,
    coefficients: R,
    max_terms: usize,
    support: fn(&C) -> usize,
    scalar_error: fn(R::Error) -> SymbolicMatrixError,
}

impl<C: Clone, R: RingContext<C>> JetRing<C, R> {
    fn lower_row(
        &self,
        row: &TaylorRow,
        work: &mut FieldWork,
        lower: impl Fn(&Expr, &mut FieldWork) -> Result<C, SymbolicMatrixError>,
    ) -> Result<BTreeMap<usize, Jet<C>>, SymbolicMatrixError> {
        let mut values = BTreeMap::new();
        for (&j, series) in row {
            work.check_term_bound(series.terms().len())?;
            let mut jet = vec![self.coefficients.zero(); self.order];
            for (degree, c) in series.terms() {
                work.charge(1)?;
                jet[degree.to_usize().expect("retained Taylor degree")] = lower(c, work)?;
            }
            values.insert(j, self.checked(Ok(Jet::new(jet)))?);
        }
        Ok(values)
    }

    fn checked(
        &self,
        value: Result<Jet<C>, SeriesError<R::Error>>,
    ) -> Result<Jet<C>, SymbolicMatrixError> {
        let value = value.map_err(|e| jet_error(e, self.scalar_error))?;
        if self.max_terms != usize::MAX
            && value
                .coefficients()
                .iter()
                .map(self.support)
                .fold(0, usize::saturating_add)
                > self.max_terms
        {
            return Err(resource_limit(
                SymbolicMatrixResource::PolynomialTerms,
                self.max_terms,
            ));
        }
        Ok(value)
    }
}

impl<C: Clone, R: RingContext<C>> RingContext<Jet<C>> for JetRing<C, R> {
    type Error = SymbolicMatrixError;

    fn zero(&self) -> Jet<C> {
        Jet::new(vec![self.coefficients.zero(); self.order])
    }

    fn one(&self) -> Jet<C> {
        let mut unit = vec![self.coefficients.zero(); self.order];
        unit[0] = self.coefficients.one();
        Jet::new(unit)
    }

    fn try_is_zero(&self, x: &Jet<C>) -> Result<bool, Self::Error> {
        Ok(x.valuation(&self.coefficients)
            .map_err(|e| jet_error(e, self.scalar_error))?
            == self.order)
    }

    fn add(&self, x: &Jet<C>, y: &Jet<C>) -> Result<Jet<C>, Self::Error> {
        self.checked(x.add(y, &self.coefficients))
    }

    fn sub(&self, x: &Jet<C>, y: &Jet<C>) -> Result<Jet<C>, Self::Error> {
        self.checked(x.sub(y, &self.coefficients))
    }

    fn mul(&self, x: &Jet<C>, y: &Jet<C>) -> Result<Jet<C>, Self::Error> {
        self.checked(x.mul_karatsuba(y, &self.coefficients))
    }
}

fn jet_error<E>(
    error: SeriesError<E>,
    scalar: impl FnOnce(E) -> SymbolicMatrixError,
) -> SymbolicMatrixError {
    match error {
        SeriesError::Scalar(e) => scalar(e),
        SeriesError::Cancelled(reason) => reason.into(),
        SeriesError::Overflow => SymbolicSeriesError::Overflow.into(),
        SeriesError::NonUnit | SeriesError::InvalidConstant | SeriesError::LogarithmicTerm => {
            unreachable!("division-free jet ring")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DomainCondition, Polynomial};

    #[test]
    fn determinant_jet_of_cy6_euler_wronskian() {
        use symrs_algebra::linear::CanonicalRing;
        use symrs_algebra::series::{convolve, frobenius::EulerEquation};

        // Eight-line torus period: coefficient k multiplies x^k * d^k/dx^k.
        let operator = [
            [0, -8, 9_312, -850_944, 10_616_832],
            [1, -3_076, 694_464, -30_806_016, 244_187_136],
            [63, -39_870, 4_617_072, -136_757_760, 812_187_648],
            [301, -98_460, 7_715_232, -173_636_608, 833_421_312],
            [350, -77_700, 4_652_100, -85_137_920, 345_047_040],
            [140, -23_856, 1_166_268, -18_089_984, 63_700_992],
            [21, -2_940, 122_304, -1_653_120, 5_160_960],
            [1, -120, 4_368, -52_480, 147_456],
        ];
        let q = |v: i32| BigRational::from_integer(v.into());
        let polynomials: Vec<Vec<_>> = operator
            .iter()
            .enumerate()
            .map(|(k, p)| std::iter::repeat_n(q(0), k).chain(p.map(q)).collect())
            .collect();
        let x = Symbol::new("x");
        let z = UniPolynomial::from_coefficients([q(0), q(1)]);
        let basis = EulerEquation::from_polynomials(&polynomials, &q(0), false, None, 24)
            .unwrap()
            .basis(&x)
            .unwrap();
        assert_eq!(basis.len(), 7);
        assert_eq!(&basis[0].coefficients()[..4], &[1, 8, 120, 2528].map(q));
        let mut row: Vec<_> = basis
            .iter()
            .map(|f| UniPolynomial::from_coefficients(f.coefficients().iter().cloned()))
            .collect();
        let mut rows = Vec::new();
        for _ in 0..7 {
            rows.push(row.iter().map(|p| p.to_polynomial(&x).to_expr()).collect());
            // The divided logarithmic powers give a unit shift to the right.
            row = row
                .iter()
                .zip(std::iter::once(UniPolynomial::zero()).chain(row.iter().cloned()))
                .map(|(p, prev)| &z * p.derivative() + prev)
                .collect();
        }
        let m = SymbolicExprMatrix::from_rows(rows).unwrap();
        let discriminant = operator[7].map(q);
        for order in [7, 13, 25] {
            let det = m.determinant_jet(&x, order).unwrap();
            let w = UniPolynomial::from_polynomial(
                &Polynomial::from_expr(&det).unwrap(),
                &x,
                order - 1,
            )
            .unwrap();
            // Abel's identity: W(0) = 1 and W² D⁷ = 1 modulo x^order.
            assert_eq!(w.coefficient(0), q(1));
            let mut proof =
                convolve(w.coefficients(), w.coefficients(), order, &CanonicalRing).unwrap();
            for _ in 0..7 {
                proof = convolve(&proof, &discriminant, order, &CanonicalRing).unwrap();
            }
            assert_eq!(
                UniPolynomial::from_coefficients(proof),
                UniPolynomial::one()
            );
        }
    }

    #[test]
    fn determinant_jet_respects_valuations_and_the_exclusive_order() {
        let t = Symbol::new("t");
        let x = Expr::from(&t);
        let one = Expr::integer(1);
        let x2 = Expr::pow(x.clone(), 2).unwrap();
        let singular_constant = SymbolicExprMatrix::from_rows(vec![
            vec![x.clone(), one.clone()],
            vec![x2.clone(), &x + &x2],
        ])
        .unwrap();
        assert_eq!(
            singular_constant.determinant_jet(&t, 3).unwrap(),
            Expr::integer(0)
        );
        assert_eq!(
            singular_constant.determinant_jet(&t, 4).unwrap(),
            Expr::pow(x.clone(), 3).unwrap()
        );
        let swapped = SymbolicExprMatrix::from_rows(vec![
            vec![x2.clone(), &x + &x2],
            vec![x.clone(), one.clone()],
        ])
        .unwrap();
        assert_eq!(
            swapped.determinant_jet(&t, 4).unwrap(),
            -Expr::pow(x.clone(), 3).unwrap()
        );
        let large =
            SymbolicExprMatrix::from_rows(vec![vec![Expr::pow(&one + &x, 1_000_000).unwrap()]])
                .unwrap();
        assert_eq!(
            large.determinant_jet(&t, 3).unwrap(),
            one + Expr::integer(1_000_000) * x + Expr::integer(499_999_500_000_i64) * x2
        );
        let empty = SymbolicExprMatrix::zeros(0, 0).unwrap();
        assert_eq!(empty.determinant_jet(&t, 0).unwrap(), Expr::integer(0));
        assert_eq!(empty.determinant_jet(&t, 1).unwrap(), Expr::integer(1));
    }

    #[test]
    fn determinant_jet_retains_source_and_local_guards_without_pivot_guards() {
        let t = Symbol::new("t");
        let x = Expr::from(&t);
        let a = Expr::symbol("a");
        let root =
            Expr::pow_rational(Expr::integer(3), BigRational::new(1.into(), 2.into())).unwrap();
        let denominator = &a - &x;
        let inv = Expr::pow(denominator.clone(), -1).unwrap();
        let m = SymbolicExprMatrix::from_rows(vec![
            vec![root.clone(), inv.clone()],
            vec![denominator.clone(), root],
        ])
        .unwrap();
        let value = m.determinant_jet(&t, 5).unwrap();
        assert_eq!(value.without_conditions(), Expr::integer(2));
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::NonZero(a.clone()))
        );
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::NonZero(denominator))
        );
        assert_eq!(
            m.determinant_jet(&t, 0).unwrap().domain_conditions(),
            m.domain_conditions()
        );
        let regular = SymbolicExprMatrix::from_rows(vec![vec![
            Expr::pow(Expr::integer(2) - &x, -1).unwrap(),
        ]])
        .unwrap();
        let expected = crate::parse_expr("1/2 + 1/4*t + 1/8*t^2").unwrap();
        assert_eq!(
            regular.determinant_jet(&t, 3).unwrap().without_conditions(),
            expected
        );
        let pole = SymbolicExprMatrix::from_rows(vec![vec![Expr::pow(x, -1).unwrap()]]).unwrap();
        assert!(matches!(
            pole.determinant_jet(&t, 3),
            Err(SymbolicMatrixError::Jet(
                crate::math::SymbolicSeriesError::Pole
            ))
        ));
    }

    #[test]
    fn determinant_jet_rejects_bad_shapes_and_honors_work_limits() {
        let t = Symbol::new("t");
        let x = Expr::from(&t);
        let one = Expr::integer(1);
        let square = SymbolicExprMatrix::from_rows(vec![
            vec![&one + &x, x.clone()],
            vec![one.clone(), &one - &x],
        ])
        .unwrap();
        let limits = SymbolicMatrixLimits::unbounded();
        for (limits, resource) in [
            (
                limits.with_max_determinant_dimension(1),
                SymbolicMatrixResource::DeterminantDimension,
            ),
            (
                limits.with_max_scalar_operations(0),
                SymbolicMatrixResource::ScalarOperations,
            ),
            (
                limits.with_max_polynomial_operations(0),
                SymbolicMatrixResource::PolynomialOperations,
            ),
            (
                limits.with_max_polynomial_terms(2),
                SymbolicMatrixResource::PolynomialTerms,
            ),
        ] {
            assert!(matches!(square.determinant_jet_with_limits(&t, 3, limits),
                Err(SymbolicMatrixError::ResourceLimit { resource: actual, .. }) if actual == resource));
        }
        let p = &one + &x;
        let singular =
            SymbolicExprMatrix::from_rows(vec![vec![p.clone(), p.clone()], vec![p.clone(), p]])
                .unwrap();
        assert!(matches!(
            singular.determinant_jet_with_limits(&t, 3, limits.with_max_polynomial_terms(2)),
            Err(SymbolicMatrixError::ResourceLimit {
                resource: SymbolicMatrixResource::PolynomialTerms,
                ..
            })
        ));
        let rectangular = SymbolicExprMatrix::zeros(1, 2).unwrap();
        assert!(matches!(
            rectangular.determinant_jet(&t, 0),
            Err(SymbolicMatrixError::NotSquare { .. })
        ));
        assert!(matches!(
            square.determinant_jet(&t, usize::MAX),
            Err(SymbolicMatrixError::DimensionOverflow { .. })
        ));
        let cancelled =
            crate::with_timeout(std::time::Duration::ZERO, || square.determinant_jet(&t, 3));
        assert!(matches!(cancelled, Err(SymbolicMatrixError::Cancelled(_))));
    }
}
