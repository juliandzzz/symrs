use super::lattice::{LaplaceTerm, TwoLoopGraph, laplace_reduction};
use super::*;

#[test]
fn full_lattice_c111_laplacian_is_six_e3() {
    assert_eq!(
        laplace_reduction(TwoLoopGraph::C111).collect::<Vec<_>>(),
        [(LaplaceTerm::Eisenstein(3), 6)],
    );
}

#[test]
fn full_lattice_c211_laplacian_has_graph_and_eisenstein_terms() {
    assert_eq!(
        laplace_reduction(TwoLoopGraph::C211).collect::<Vec<_>>(),
        [
            (LaplaceTerm::Graph(TwoLoopGraph::C211), 2),
            (LaplaceTerm::Eisenstein(4), 9),
            (LaplaceTerm::EisensteinProduct(2, 2), -1),
        ],
    );
}

#[test]
fn eisenstein_weights_two_three_and_four_have_exact_cusp_coefficients() -> Result<(), GraphError> {
    let cases: [(u32, &[FixtureTerm]); 3] = [
        (2, &[(-1, &[3], 1, 1), (2, &[], 1, 45)]),
        (3, &[(-2, &[5], 3, 4), (3, &[], 2, 945)]),
        (4, &[(-3, &[7], 5, 8), (4, &[], 1, 4_725)]),
    ];
    for (weight, terms) in cases {
        let eisenstein = eisenstein_laurent(weight)?;
        assert_terms(&eisenstein, terms);
        assert_eq!(
            eisenstein.laplacian(),
            eisenstein.scale(&rational(i64::from(weight * (weight - 1)), 1)),
        );
    }
    Ok(())
}

#[test]
fn eisenstein_requires_a_convergent_weight_and_extends_beyond_weight_four() -> Result<(), GraphError>
{
    assert_eq!(
        eisenstein_laurent(0),
        Err(GraphError::InvalidEisensteinWeight(0))
    );
    assert_eq!(
        eisenstein_laurent(1),
        Err(GraphError::InvalidEisensteinWeight(1))
    );
    assert_terms(
        &eisenstein_laurent(5)?,
        &[(-4, &[9], 35, 64), (5, &[], 2, 93_555)],
    );
    Ok(())
}

#[test]
fn c111_contains_a_constant_term_and_laplacian_removes_it() -> Result<(), GraphError> {
    let c111 = c111_laurent();
    assert_terms(
        &c111,
        &[(-2, &[5], 3, 4), (0, &[3], 1, 1), (3, &[], 2, 945)],
    );
    assert_eq!(
        c111.laplacian(),
        eisenstein_laurent(3)?.scale(&rational(6, 1))
    );
    Ok(())
}

#[test]
fn c211_has_the_published_cusp_coefficients_including_the_homogeneous_term() {
    assert_terms(
        &c211_laurent(),
        &[
            (-3, &[7], 9, 16),
            (-2, &[3, 3], -1, 4),
            (-1, &[5], 5, 12),
            (1, &[3], 1, 45),
            (4, &[], 2, 14_175),
        ],
    );
}

#[test]
fn c211_shifted_laplacian_equals_nine_e4_minus_e2_squared() -> Result<(), GraphError> {
    let c211 = c211_laurent();
    let lhs = c211.laplacian().subtract(&c211.scale(&rational(2, 1)));
    let e2 = eisenstein_laurent(2)?;
    let rhs = eisenstein_laurent(4)?
        .scale(&rational(9, 1))
        .subtract(&e2.multiply(&e2)?);
    assert_eq!(lhs, rhs);
    assert_terms(
        &lhs,
        &[
            (-3, &[7], 45, 8),
            (-2, &[3, 3], -1, 1),
            (1, &[3], -2, 45),
            (4, &[], 4, 2_835),
        ],
    );
    Ok(())
}

#[test]
fn algebra_collects_commuting_factors_and_erases_exact_cancellations() -> Result<(), GraphError> {
    let left = CuspLaurent::monomial(-3, &[7, 3], rational(2, 3))?;
    let same_left = CuspLaurent::monomial(-3, &[3, 7], rational(2, 3))?;
    let right = CuspLaurent::monomial(4, &[3], rational(3, 5))?;
    assert_eq!(left, same_left);
    assert_eq!(left.subtract(&same_left), CuspLaurent::default());
    assert_eq!(right.scale(&BigRational::zero()), CuspLaurent::default());
    let mixed = left.multiply(&right)?;
    assert_eq!(mixed, right.multiply(&left)?);
    assert_terms(&mixed.add(&mixed), &[(1, &[3, 3, 7], 4, 5)]);
    assert_eq!(mixed.laplacian(), CuspLaurent::default());
    let difference_product = left.add(&right).multiply(&left.subtract(&right))?;
    assert_terms(
        &difference_product,
        &[(-6, &[3, 3, 7, 7], 4, 9), (8, &[3, 3], -9, 25)],
    );
    Ok(())
}

#[test]
fn invalid_zeta_generators_and_unrepresentable_products_return_errors() -> Result<(), GraphError> {
    for index in [0, 1, 2, 4] {
        assert_eq!(
            CuspLaurent::monomial(0, &[index], BigRational::one()),
            Err(GraphError::InvalidZetaIndex(index)),
        );
    }
    let high = CuspLaurent::monomial(i64::MAX, &[], BigRational::one())?;
    let y = CuspLaurent::monomial(1, &[], BigRational::one())?;
    assert_eq!(
        high.multiply(&y),
        Err(GraphError::PowerOverflow {
            left: i64::MAX,
            right: 1
        })
    );
    let low = CuspLaurent::monomial(i64::MIN, &[], BigRational::one())?;
    let laplacian = low.laplacian();
    let half_range = BigInt::one() << 63u32;
    let expected = BigRational::from_integer(&half_range * (&half_range + 1));
    assert_eq!(
        laplacian.terms().collect::<Vec<_>>(),
        vec![(i64::MIN, &[][..], &expected)]
    );
    Ok(())
}

type FixtureTerm = (i64, &'static [u64], i64, i64);

fn assert_terms(cusp: &CuspLaurent, expected: &[FixtureTerm]) {
    let actual: Vec<_> = cusp
        .terms()
        .map(|(power, factors, coefficient)| (power, factors, coefficient.clone()))
        .collect();
    let expected: Vec<_> = expected
        .iter()
        .map(|&(power, factors, num, den)| (power, factors, rational(num, den)))
        .collect();
    assert_eq!(actual, expected);
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
