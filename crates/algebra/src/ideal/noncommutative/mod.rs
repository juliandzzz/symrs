//! Free associative algebras and two-sided Gröbner bases over the rationals.

mod completion;
mod polynomial;

pub use completion::{
    GroebnerStatus, NcGroebnerBasis, NcGroebnerError, NcGroebnerLimits, NcGroebnerResource,
};
pub use polynomial::{NcMonomialOrder, NcPolynomial, NcWord};

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use super::*;
    use crate::Symbol;

    fn word(letters: &str) -> NcWord {
        NcWord::new(
            letters
                .chars()
                .map(|letter| Symbol::new(letter.to_string())),
        )
    }

    fn p(terms: &[(&str, i64)]) -> NcPolynomial {
        terms
            .iter()
            .map(|&(w, c)| (word(w), BigRational::from_integer(c.into())))
            .collect()
    }

    #[test]
    fn canonical_rational_arithmetic_preserves_word_order() {
        let half = BigRational::new(1.into(), 2.into());
        let a = NcPolynomial::monomial(word("x"), half.clone());
        let b = p(&[("y", 2)]);
        assert_eq!(&a * &b, p(&[("xy", 1)]));
        assert_eq!(&b * &a, p(&[("yx", 1)]));
        assert_eq!(
            p(&[("ab", 4), ("ab", -4), ("x", 0), ("", 2)]).scale(&half),
            NcPolynomial::one()
        );
        let terms = p(&[("xyz", 1), ("zxy", 1), ("z", 1)]);
        assert_eq!(
            terms.terms().map(|(w, _)| w.clone()).collect::<Vec<_>>(),
            [word("z"), word("xyz"), word("zxy")]
        );
        assert_eq!(
            terms
                .leading_term(NcMonomialOrder::DegreeRightLex)
                .unwrap()
                .0,
            &word("xyz")
        );
    }

    #[test]
    fn weyl_two_sided_reduction_has_the_pbw_normal_form() {
        let relation = p(&[("xy", 1), ("yx", -1), ("", -1)]);
        let basis =
            NcGroebnerBasis::compute([relation.clone()], NcMonomialOrder::DegreeLex).unwrap();
        assert_eq!(basis.status(), GroebnerStatus::Complete);
        assert_eq!(basis.polynomials().len(), 1);
        assert_eq!(
            basis.normal_form(&p(&[("yyxx", 1)])).unwrap(),
            p(&[("xxyy", 1), ("xy", -4), ("", 2)])
        );
        let multiple = &p(&[("x", 1)]) * &relation * p(&[("y", 1)]);
        assert!(basis.contains(&multiple).unwrap());
        assert!(!basis.contains(&NcPolynomial::one()).unwrap());
        let right = NcGroebnerBasis::compute([relation], NcMonomialOrder::DegreeRightLex).unwrap();
        assert_eq!(
            right
                .normal_form(&(p(&[("xx", 1)]) * p(&[("yy", 1)])))
                .unwrap(),
            p(&[("yyxx", 1), ("yx", 4), ("", 2)])
        );
    }

    #[test]
    fn sl2_commutator_and_cubic_ambiguity() {
        let basis = NcGroebnerBasis::compute(
            [
                p(&[("ef", 1), ("fe", -1), ("h", -1)]),
                p(&[("he", 1), ("eh", -1), ("e", -2)]),
                p(&[("hf", 1), ("fh", -1), ("f", 2)]),
            ],
            NcMonomialOrder::DegreeLex,
        )
        .unwrap();
        assert_eq!(basis.polynomials().len(), 3);
        assert_eq!(
            basis.normal_form(&p(&[("hfe", 1)])).unwrap(),
            p(&[("efh", 1), ("hh", -1)])
        );
        assert!(
            basis
                .contains(&p(&[("eef", 1), ("fee", -1), ("eh", -2), ("e", -2)]))
                .unwrap()
        );
    }

    #[test]
    fn clifford_and_nilpotent_relations_resolve_self_overlaps() {
        let basis = NcGroebnerBasis::compute(
            [
                p(&[("xx", 1), ("", -1)]),
                p(&[("yy", 1), ("", -1)]),
                p(&[("yx", 1), ("xy", 1)]),
            ],
            NcMonomialOrder::DegreeLex,
        )
        .unwrap();
        assert_eq!(
            basis.normal_form(&p(&[("xyxy", 1)])).unwrap(),
            p(&[("", -1)])
        );
        let nilpotent =
            NcGroebnerBasis::compute([p(&[("zz", 1)])], NcMonomialOrder::DegreeLex).unwrap();
        assert!(nilpotent.contains(&p(&[("azzzb", 1)])).unwrap());
        assert!(!nilpotent.contains(&p(&[("zaz", 1)])).unwrap());
    }

    #[test]
    fn completion_adjoins_new_overlap_and_proper_inclusion_rules() {
        let overlap = NcGroebnerBasis::compute(
            [p(&[("ab", 1), ("a", -1)]), p(&[("bc", 1), ("b", -1)])],
            NcMonomialOrder::DegreeLex,
        )
        .unwrap();
        assert!(overlap.polynomials().len() > 2);
        assert!(overlap.contains(&p(&[("ac", 1), ("a", -1)])).unwrap());
        let inclusion = NcGroebnerBasis::compute(
            [p(&[("abc", 1), ("d", -1)]), p(&[("b", 1)])],
            NcMonomialOrder::DegreeLex,
        )
        .unwrap();
        assert_eq!(inclusion.polynomials().len(), 3);
        assert!(inclusion.contains(&p(&[("ade", 1)])).unwrap());
    }

    #[test]
    fn right_lex_scans_consume_reduction_and_completion_steps() {
        let input = p(&[("az", 1), ("bz", 1), ("cz", 1), ("dz", 1), ("ez", 1)]);
        let right = NcMonomialOrder::DegreeRightLex;
        let limits = NcGroebnerLimits::new(2, 8, 24);
        let zero = NcGroebnerBasis::compute_with_limits([], right, limits).unwrap();
        let exhausted = NcGroebnerError::ResourceLimit {
            resource: NcGroebnerResource::Steps,
            limit: 24,
        };
        assert_eq!(zero.normal_form(&input).unwrap_err(), exhausted);
        assert_eq!(
            NcGroebnerBasis::compute_with_limits([input.clone()], right, limits).unwrap_err(),
            exhausted
        );
        let left =
            NcGroebnerBasis::compute_with_limits([], NcMonomialOrder::DegreeLex, limits).unwrap();
        assert_eq!(left.normal_form(&input).unwrap(), input);
        let zero = NcGroebnerBasis::compute([], right).unwrap();
        assert_eq!(zero.normal_form(&input).unwrap(), input);
    }

    #[test]
    fn completion_accepts_long_words_and_observes_cancellation() {
        let order = NcMonomialOrder::DegreeLex;
        let input = p(&[(&"x".repeat(65), 1)]);
        for limits in [NcGroebnerLimits::default(), NcGroebnerLimits::unbounded()] {
            let basis =
                NcGroebnerBasis::compute_with_limits([input.clone()], order, limits).unwrap();
            assert!(basis.contains(&input).unwrap());
        }
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            NcGroebnerBasis::compute([input], order)
        });
        assert_eq!(
            result.unwrap_err(),
            NcGroebnerError::Cancelled(symrs_core::Cancelled::timeout())
        );
    }

    #[test]
    fn finite_limits_never_label_partial_completion_complete() {
        let nilpotent = p(&[("xx", 1)]);
        let order = NcMonomialOrder::DegreeLex;
        for (limits, resource) in [
            (
                NcGroebnerLimits::new(2, 8, 1_000),
                NcGroebnerResource::Degree,
            ),
            (
                NcGroebnerLimits::new(4, 0, 1_000),
                NcGroebnerResource::BasisSize,
            ),
            (NcGroebnerLimits::new(4, 8, 0), NcGroebnerResource::Steps),
            (
                NcGroebnerLimits::new(4, 8, 1_000).with_arithmetic_limits(0, 64),
                NcGroebnerResource::Terms,
            ),
            (
                NcGroebnerLimits::new(4, 8, 1_000).with_arithmetic_limits(8, 0),
                NcGroebnerResource::CoefficientBits,
            ),
        ] {
            assert!(
                matches!(NcGroebnerBasis::compute_with_limits([nilpotent.clone()], order, limits), Err(NcGroebnerError::ResourceLimit { resource: kind, .. }) if resource == kind)
            );
        }
        let zero = NcGroebnerBasis::compute([], order).unwrap();
        assert_eq!(zero.normal_form(&nilpotent).unwrap(), nilpotent);
        let unit = NcGroebnerBasis::compute([nilpotent, p(&[("x", 1), ("", -1)])], order).unwrap();
        assert!(unit.contains(&p(&[("xy", 1)])).unwrap());
    }

    #[test]
    fn nc_polynomial_stdlib_traits_work() {
        let x = p(&[("x", 1)]);
        let y = p(&[("y", 1)]);
        let xy = &x * &y;
        let yx = &y * &x;
        let commutator = &xy - &yx;
        assert_eq!(commutator, p(&[("xy", 1), ("yx", -1)]));
        assert_eq!(-&commutator, &yx - &xy);

        let mut acc = x.clone();
        acc += &y;
        acc -= &x;
        assert_eq!(acc, y);

        let total: NcPolynomial = [&x, &y].into_iter().sum();
        assert_eq!(total, &x + &y);
        let prod: NcPolynomial = [&x, &y].into_iter().product();
        assert_eq!(prod, xy);

        let rebuilt: NcPolynomial = commutator.clone().into_iter().collect();
        assert_eq!(rebuilt, commutator);
        let mut extended = NcPolynomial::zero();
        extended.extend(
            (&commutator)
                .into_iter()
                .map(|(w, c)| (w.clone(), c.clone())),
        );
        assert_eq!(extended, commutator);
    }
}
