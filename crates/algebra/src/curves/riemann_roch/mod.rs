//! Exact Riemann–Roch spaces on plane curve normalizations and hyperelliptic curves.
//!
//! Plane models may have ordinary nodes at rational affine points but must be
//! smooth at infinity. Square-free hyperelliptic models use a separate infinity chart.
//! Finite support is restricted to closed places over rational projection values.
//! Every place on each relevant fiber, and every place at infinity, is included.

mod coordinates;
mod jet;
mod model;
mod nodal;
mod nullspace;
mod place;

pub use model::{RiemannRochCurve, RiemannRochLimits};
pub use place::{Divisor, Place};

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use crate::curves::CurveError;
    use crate::rational::univariate::UniPolynomial;
    use crate::{Polynomial, RationalFunction, Symbol};

    use super::{Divisor, Place, RiemannRochCurve, RiemannRochLimits};

    #[test]
    fn rational_line_has_exact_monomial_and_finite_pole_bases() {
        let curve = plane(&[([0, 1], 1)]);
        let infinity = curve.infinity_places().next().unwrap();
        let origin = curve.place_at(&q(1), &q(0)).unwrap();
        assert_eq!(curve.genus(), 0);
        let polynomials = divisor([(infinity, 3)]);
        assert_eq!(curve.riemann_roch(&polynomials).unwrap(), powers_x(3));
        let finite = divisor([(&origin, 2), (infinity, -1)]);
        let squared = [([2, 0], 1), ([1, 0], -2), ([0, 0], 1)];
        assert_eq!(
            curve.riemann_roch(&finite).unwrap(),
            vec![
                ratio(&[([0, 0], 1)], &squared),
                ratio(&[([1, 0], 1)], &squared)
            ]
        );
        for d in [
            polynomials,
            finite,
            divisor([(infinity, -5)]),
            Divisor::default(),
        ] {
            assert_identity(&curve, &d);
        }
        assert!(curve.holomorphic_differentials().unwrap().is_empty());
    }

    #[test]
    fn large_divisors_obey_matrix_storage_limits_even_without_work_budgets() {
        let [x, y] = axes();
        let line = polynomial(&[([0, 1], 1)]);
        let curve = RiemannRochCurve::plane(&line, &x, &y, RiemannRochLimits::unbounded()).unwrap();
        let origin = curve.place_at(&q(0), &q(0)).unwrap();
        assert!(matches!(
            curve.riemann_roch(&divisor([(&origin, i64::MIN)])),
            Err(CurveError::LimitExceeded(_))
        ));
        let bounded = plane(&[([0, 1], 1)]);
        let infinity = bounded.infinity_places().next().unwrap();
        assert_eq!(
            bounded.riemann_roch(&divisor([(infinity, 33)])).unwrap(),
            powers_x(33)
        );
    }

    #[test]
    fn smooth_elliptic_cubic_enforces_the_gap_and_collateral_places() {
        let curve = plane(&[([0, 2], 1), ([3, 0], -1), ([1, 0], 1)]);
        let infinity = curve.infinity_places().next().unwrap();
        let p = curve.place_at(&q(0), &q(0)).unwrap();
        assert_eq!(curve.genus(), 1);
        assert_eq!(
            curve.riemann_roch(&divisor([(infinity, 1)])).unwrap(),
            powers_x(0)
        );
        assert_eq!(
            curve.riemann_roch(&divisor([(infinity, 2)])).unwrap(),
            powers_x(1)
        );
        assert_eq!(
            curve.riemann_roch(&divisor([(infinity, 3)])).unwrap(),
            vec![
                poly(&[([0, 0], 1)]),
                poly(&[([1, 0], 1)]),
                poly(&[([0, 1], 1)])
            ]
        );
        assert_eq!(
            curve.holomorphic_differentials().unwrap(),
            vec![ratio(
                &[([0, 0], 1)],
                &[([0, 1], 2), ([2, 0], 3), ([0, 0], -1)]
            )]
        );
        assert_eq!(curve.canonical_divisor().unwrap(), Divisor::default());
        let fiber = curve.finite_places(&q(0)).unwrap();
        assert_eq!(fiber.iter().map(Place::degree).sum::<usize>(), 3);
        let quadratic = fiber.iter().find(|place| place.degree() == 2).unwrap();
        let d = divisor([(quadratic, 1)]);
        assert_eq!(d.degree(), BigInt::from(2));
        assert_eq!(curve.riemann_roch(&d).unwrap().len(), 2);
        assert_identity(&curve, &d);
        let nonprincipal = divisor([(&p, 1), (infinity, -1)]);
        assert!(curve.riemann_roch(&nonprincipal).unwrap().is_empty());
        assert_identity(&curve, &nonprincipal);
    }

    #[test]
    fn odd_hyperelliptic_curve_has_exact_weighted_basis_and_adjoints() {
        let curve = hyperelliptic(&[1, -1, 0, 0, 0, 1]);
        let infinity = curve.infinity_places().next().unwrap();
        let positive = curve.place_at(&q(0), &q(1)).unwrap();
        let negative = curve.place_at(&q(0), &q(-1)).unwrap();
        let d = divisor([(infinity, 5)]);
        let mut basis = powers_x(2);
        basis.push(poly(&[([0, 1], 1)]));
        assert_eq!(curve.riemann_roch(&d).unwrap(), basis);
        let dy = [([0, 1], 2)];
        assert_eq!(
            curve.holomorphic_differentials().unwrap(),
            vec![ratio(&[([0, 0], 1)], &dy), ratio(&[([1, 0], 1)], &dy)]
        );
        assert_eq!(curve.canonical_divisor().unwrap(), divisor([(infinity, 2)]));
        for d in [
            d,
            divisor([(&positive, 3)]),
            divisor([(&positive, 2), (&negative, 2)]),
            Divisor::default(),
        ] {
            assert_identity(&curve, &d);
        }
    }

    #[test]
    fn even_hyperelliptic_infinity_handles_split_and_nonsplit_residue_fields() {
        let split = hyperelliptic(&[1, -1, 0, 0, 0, 0, 1]);
        let places: Vec<_> = split.infinity_places().collect();
        assert_eq!(places.len(), 2);
        assert_eq!(
            split.riemann_roch(&divisor([(places[0], 1)])).unwrap(),
            powers_x(0)
        );
        assert_identity(&split, &divisor([(places[0], 3), (places[1], 1)]));
        let nonsplit = hyperelliptic(&[1, -1, 0, 0, 0, 0, 2]);
        let place = nonsplit.infinity_places().next().unwrap();
        assert_eq!(place.degree(), 2);
        assert_eq!(nonsplit.infinity_places().len(), 1);
        let d = divisor([(place, 2)]);
        assert_eq!(nonsplit.riemann_roch(&d).unwrap(), powers_x(2));
        assert_identity(&nonsplit, &d);
    }

    #[test]
    fn klein_quartic_has_adjoint_basis_and_a_flex_gap() {
        let curve = plane(&[([3, 1], 1), ([0, 3], 1), ([1, 0], 1)]);
        let places: Vec<_> = curve.infinity_places().collect();
        assert_eq!(places.len(), 2);
        let k = curve.canonical_divisor().unwrap();
        let flex = places.into_iter().find(|p| k.coefficient(p) == 3).unwrap();
        let simple = divisor([(flex, 3)]);
        assert_eq!(
            curve.riemann_roch(&simple).unwrap(),
            vec![poly(&[([0, 0], 1)]), poly(&[([0, 1], 1)])]
        );
        assert_eq!(curve.riemann_roch(&divisor([(flex, 4)])).unwrap().len(), 2);
        assert_eq!(
            curve.riemann_roch(&k).unwrap(),
            vec![
                poly(&[([0, 0], 1)]),
                poly(&[([1, 0], 1)]),
                poly(&[([0, 1], 1)])
            ]
        );
        let adjoint_denominator = [([3, 0], 1), ([0, 2], 3), ([2, 1], -3), ([0, 0], -1)];
        assert_eq!(
            curve.holomorphic_differentials().unwrap(),
            [[0, 0], [1, 0], [0, 1]].map(|powers| ratio(&[(powers, 1)], &adjoint_denominator))
        );
        assert_identity(&curve, &k);
        assert_identity(&curve, &simple);
        assert_identity(&curve, &divisor([(flex, 4)]));
    }

    #[test]
    fn nodal_normalization_has_distinct_branches_and_exact_genus_zero_basis() {
        let curve = plane(&[([0, 2], 1), ([3, 0], -1), ([2, 0], -1)]);
        assert_eq!(curve.genus(), 0);
        let places = curve.finite_places(&q(0)).unwrap();
        let branches: Vec<_> = places
            .iter()
            .filter(|place| place.node_y().is_some())
            .collect();
        assert_eq!(branches.len(), 2);
        assert_ne!(branches[0], branches[1]);
        assert_eq!(curve.holomorphic_differentials().unwrap(), []);
        let constants = curve.riemann_roch(&Divisor::default()).unwrap();
        assert_eq!(constants.len(), 1);
        assert!(constants[0].as_rational().is_some_and(|c| c != q(0)));
        let infinity = curve.infinity_places().next().unwrap();
        let d = divisor([(infinity, 1)]);
        let basis = curve.riemann_roch(&d).unwrap();
        assert_eq!(basis.len(), 2);
        let t = UniPolynomial::monomial(1, q(1));
        let x = &t * &t - UniPolynomial::one();
        let y = &x * &t;
        let pulled_back: Vec<_> = basis
            .iter()
            .map(|f| {
                let numerator = pull_back(f.numerator(), &x, &y);
                let denominator = pull_back(f.denominator(), &x, &y);
                numerator.exact_quotient(&denominator).unwrap()
            })
            .collect();
        assert!(
            pulled_back
                .iter()
                .all(|p| p.degree().is_none_or(|d| d <= 1))
        );
        assert_ne!(
            &pulled_back[0].coefficient(0) * &pulled_back[1].coefficient(1),
            &pulled_back[0].coefficient(1) * &pulled_back[1].coefficient(0)
        );
        let d = divisor([(branches[0], 1)]);
        assert_eq!(curve.riemann_roch(&d).unwrap().len(), 2);
        assert_identity(&curve, &d);
        assert_identity(&curve, &divisor([(branches[0], 1), (branches[1], -1)]));
        let nonsplit = plane(&[([0, 2], 1), ([3, 0], -1), ([2, 0], -2)]);
        let places = nonsplit.finite_places(&q(0)).unwrap();
        let node = places
            .iter()
            .find(|place| place.node_y().is_some())
            .unwrap();
        assert_eq!(node.degree(), 2);
        assert_identity(&nonsplit, &divisor([(node, 1)]));
    }

    #[test]
    fn one_node_quartic_uses_the_adjoint_condition_in_positive_genus() {
        let curve = plane(&[([0, 2], 1), ([2, 0], -1), ([4, 0], 1), ([0, 4], 1)]);
        assert_eq!(curve.genus(), 2);
        let denominator = [([0, 1], 2), ([0, 3], 4)];
        assert_eq!(
            curve.holomorphic_differentials().unwrap(),
            vec![
                ratio(&[([1, 0], 1)], &denominator),
                ratio(&[([0, 1], 1)], &denominator),
            ]
        );
        let canonical = curve.canonical_divisor().unwrap();
        assert_eq!(canonical.terms().filter(|(_, n)| *n == -1).count(), 2);
        assert_identity(&curve, &canonical);
        assert_identity(&curve, &Divisor::default());
    }

    #[test]
    fn rejects_nonordinary_singularities_reducible_curves_and_unrelated_places() {
        let [x, y] = axes();
        for terms in [
            &[([0, 2], 1), ([3, 0], -1)][..],
            &[([0, 2], 1), ([5, 0], -1), ([0, 0], 1)][..],
        ] {
            assert!(matches!(
                RiemannRochCurve::plane(&polynomial(terms), &x, &y, RiemannRochLimits::default()),
                Err(CurveError::Unsupported(_))
            ));
        }
        assert!(matches!(
            RiemannRochCurve::plane(
                &polynomial(&[([1, 1], 1)]),
                &x,
                &y,
                RiemannRochLimits::default()
            ),
            Err(CurveError::InvalidInput(_))
        ));
        let first = plane(&[([0, 1], 1)]);
        let second = plane(&[([0, 1], 1), ([0, 0], -1)]);
        let unrelated = second.place_at(&q(0), &q(1)).unwrap();
        assert!(matches!(
            first.riemann_roch(&divisor([(&unrelated, -1)])),
            Err(CurveError::InvalidInput(_))
        ));
        let place = first.place_at(&q(0), &q(0)).unwrap();
        let limits = RiemannRochLimits::default().with_max_jet_order(0);
        let limited = RiemannRochCurve::plane(&polynomial(&[([0, 1], 1)]), &x, &y, limits).unwrap();
        assert!(matches!(
            limited.riemann_roch(&divisor([(&place, -1)])),
            Err(CurveError::LimitExceeded(_))
        ));
        assert_eq!(divisor([(&place, 1), (&place, -1)]), Divisor::default());
        assert!(
            divisor([(&place, i64::MAX)])
                .checked_add(&divisor([(&place, 1)]))
                .is_err()
        );
    }

    #[test]
    fn valuation_distinguishes_local_zeros_poles_and_the_identically_zero_function() {
        let line = plane(&[([0, 1], 1)]);
        let origin = line.place_at(&q(1), &q(0)).unwrap();
        let infinity = line.infinity_places().next().unwrap();
        let f = ratio(&[([0, 0], 1)], &[([2, 0], 1), ([1, 0], -2), ([0, 0], 1)]);
        assert_eq!(line.valuation(&f, &origin).unwrap(), Some(-2));
        assert_eq!(line.valuation(&f, infinity).unwrap(), Some(2));
        let zero = poly(&[([0, 1], 1)]);
        assert_eq!(line.valuation(&zero, infinity).unwrap(), None);
        let undefined = ratio(&[([0, 0], 1)], &[([0, 1], 1)]);
        assert!(matches!(
            line.valuation(&undefined, &origin),
            Err(CurveError::InvalidInput(_))
        ));

        let split = hyperelliptic(&[1, -1, 0, 0, 0, 0, 1]);
        let f = poly(&[([0, 1], 1), ([3, 0], -1)]);
        let mut orders: Vec<_> = split
            .infinity_places()
            .map(|p| split.valuation(&f, p).unwrap())
            .collect();
        orders.sort_unstable();
        assert_eq!(orders, [Some(-3), Some(2)]);

        let node = plane(&[([0, 2], 1), ([3, 0], -1), ([2, 0], -1)]);
        let f = ratio(&[([0, 1], 1), ([1, 0], -1)], &[([1, 0], 1)]);
        let mut orders: Vec<_> = node
            .finite_places(&q(0))
            .unwrap()
            .iter()
            .filter(|p| p.node_y().is_some())
            .map(|p| node.valuation(&f, p).unwrap())
            .collect();
        orders.sort_unstable();
        assert_eq!(orders, [Some(0), Some(1)]);
    }

    fn assert_identity(curve: &RiemannRochCurve, d: &Divisor) {
        let k = curve.canonical_divisor().unwrap();
        assert_eq!(k.degree(), 2 * BigInt::from(curve.genus()) - 2);
        let complementary = k.checked_sub(d).unwrap();
        let a = BigInt::from(curve.riemann_roch(d).unwrap().len());
        let b = BigInt::from(curve.riemann_roch(&complementary).unwrap().len());
        assert_eq!(a - b, d.degree() + 1 - BigInt::from(curve.genus()));
    }

    fn axes() -> [Symbol; 2] {
        [Symbol::new("x"), Symbol::new("y")]
    }

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn polynomial(terms: &[([usize; 2], i64)]) -> Polynomial {
        let [x, y] = axes();
        super::coordinates::Coordinates::new(terms.iter().map(|&(powers, n)| (powers, q(n))))
            .to_polynomial(&x, &y)
    }

    fn poly(terms: &[([usize; 2], i64)]) -> RationalFunction {
        RationalFunction::from_polynomial(polynomial(terms))
    }

    fn ratio(
        numerator: &[([usize; 2], i64)],
        denominator: &[([usize; 2], i64)],
    ) -> RationalFunction {
        RationalFunction::new(polynomial(numerator), polynomial(denominator)).unwrap()
    }

    fn plane(terms: &[([usize; 2], i64)]) -> RiemannRochCurve {
        let [x, y] = axes();
        RiemannRochCurve::plane(&polynomial(terms), &x, &y, RiemannRochLimits::default()).unwrap()
    }

    fn hyperelliptic(coefficients: &[i64]) -> RiemannRochCurve {
        let [x, y] = axes();
        let f = UniPolynomial::from_coefficients(coefficients.iter().copied().map(q));
        RiemannRochCurve::hyperelliptic(&f, &x, &y, RiemannRochLimits::default()).unwrap()
    }

    fn divisor<const N: usize>(terms: [(&Place, i64); N]) -> Divisor {
        Divisor::from_terms(terms.map(|(place, n)| (place.clone(), n))).unwrap()
    }

    fn powers_x(max: usize) -> Vec<RationalFunction> {
        (0..=max).map(|i| poly(&[([i, 0], 1)])).collect()
    }

    fn pull_back(polynomial: &Polynomial, x: &UniPolynomial, y: &UniPolynomial) -> UniPolynomial {
        polynomial
            .terms()
            .map(|(powers, coefficient)| {
                polynomial
                    .variables()
                    .iter()
                    .zip(powers)
                    .flat_map(|(variable, &power)| {
                        let base = if variable.name() == "x" { x } else { y };
                        std::iter::repeat_n(base, power as usize)
                    })
                    .fold(
                        UniPolynomial::constant(coefficient.clone()),
                        |acc, factor| acc * factor,
                    )
            })
            .sum()
    }
}
