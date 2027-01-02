//! Regression for the seven-site projection of the two-magnon L=8 Bethe plane.

use std::collections::HashMap;
use std::time::Duration;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{Polynomial, Symbol, polynomial::Monomial, resultant};

// Rows are coefficients of z^j, in ascending powers of t, scaled by the common denominator.
const PROJECTION: [[i128; 7]; 21] = [
    [
        -175032880904078439360105,
        61466696002339165052970,
        48817090285773087867485,
        -18401757180809122572660,
        997886976585633224805,
        107118557696358731250,
        -5951030983131040625,
    ],
    [
        -441674802444668393519724,
        243936283208297670503136,
        101198888755912142820768,
        -44555804120578307648208,
        2575827621775947170684,
        227431210987782360000,
        -12635067277099020000,
    ],
    [
        -468152272604390723961873,
        399101470191937394755890,
        87537915717501730566257,
        -48781878106911398533524,
        2994435245655982179877,
        214144252650660206250,
        -11896902925036678125,
    ],
    [
        -262489940610827627477100,
        369378179134655381101632,
        39100005760456542809584,
        -32125479252671815259952,
        2081762457414735454996,
        119072162728249830000,
        -6615120151569435000,
    ],
    [
        -70711483344168748588149,
        222403163056848350766666,
        7367986529962942695405,
        -14284946971509563777172,
        970920656203253950181,
        43898318284508606250,
        -2438795460250478125,
    ],
    [
        5757343694791744137732,
        94148952621490156818144,
        -1598742946356979277888,
        -4560779285809912121712,
        323063371068190293476,
        11400313883193810000,
        -633350771288545000,
    ],
    [
        13655965772483006441487,
        29388139371030411819330,
        -1567560062097734288887,
        -1084255219322360927556,
        79563280993495137713,
        2158264123340321250,
        -119903562407795625,
    ],
    [
        6462897454236152540604,
        6973789465546520312112,
        -562745734592916492760,
        -196209632970178830864,
        14833634587195402572,
        303433632063900000,
        -16857424003550000,
    ],
    [
        1906869131122880367285,
        1282980686960424044838,
        -130589955838504507829,
        -27363850684647001548,
        2120792195809681379,
        31905738915513750,
        -1772541050861875,
    ],
    [
        406555308294884748708,
        185170060758379120560,
        -21905827301062501176,
        -2955267882635028528,
        233765956317419044,
        2501273447100000,
        -138959635950000,
    ],
    [
        66050624937226746585,
        21086046398121044334,
        -2769214219721002705,
        -246646284959463228,
        19833302669661519,
        144110882058750,
        -8006160114375,
    ],
    [
        8378098145041255308,
        1894860991291520544,
        -268326564253983616,
        -15756785194089936,
        1283448019090828,
        5923482750000,
        -329082375000,
    ],
    [
        838787174263964361,
        133646034271800558,
        -20000457230867057,
        -755988555186012,
        62177358921751,
        164337468750,
        -9129859375,
    ],
    [
        66442641999447420,
        7309665504070080,
        -1139121435989680,
        -26352307674000,
        2182244389500,
        2756250000,
        -153125000,
    ],
    [
        4145334702540741,
        303600215941974,
        -48710005240029,
        -629757125100,
        52374291675,
        21093750,
        -1171875,
    ],
    [
        201313185607044,
        9249387607152,
        -1513897431192,
        -9222390000,
        768532500,
        0,
        0,
    ],
    [
        7451910812304,
        194805554040,
        -32280482340,
        -62370000,
        5197500,
        0,
        0,
    ],
    [203051656008, 2532857040, -422142840, 0, 0, 0, 0],
    [3837490020, 15309000, -2551500, 0, 0, 0, 0],
    [44906400, 0, 0, 0, 0, 0, 0],
    [244944, 0, 0, 0, 0, 0, 0],
];

#[test]
fn bethe_sextic_projection_discriminant() {
    let t = Symbol::new("t");
    let z = Symbol::new("z");
    let denominator = BigInt::from(244_944);
    let polynomial = |differentiate: bool| {
        let mut f = Polynomial {
            variables: vec![t.clone(), z.clone()],
            terms: Default::default(),
        };
        for (j, row) in PROJECTION
            .iter()
            .enumerate()
            .skip(usize::from(differentiate))
        {
            for (i, &entry) in row.iter().enumerate().filter(|(_, c)| **c != 0) {
                let powers = [i as u32, j as u32 - u32::from(differentiate)];
                let numerator = if differentiate {
                    entry * j as i128
                } else {
                    entry
                };
                f.terms.insert(
                    Monomial(Box::new(powers)),
                    BigRational::new(numerator.into(), denominator.clone()),
                );
            }
        }
        f
    };
    let (f, derivative) = (polynomial(false), polynomial(true));
    let result = resultant(&f, &derivative, &z).unwrap();
    assert_eq!(result.variables(), std::slice::from_ref(&t));
    assert_eq!(result.terms.last_key_value().unwrap().0.0[0], 186);
    // Independent integer Sylvester determinants after specializing t and clearing denominators.
    for (x, expected) in [
        (0, 86_039_179),
        (1, 370_025_213),
        (2, 852_440_255),
        (3, 0),
        (7, 601_343_012),
    ] {
        let value = result
            .evaluate(&HashMap::from([(t.clone(), BigInt::from(x))]))
            .unwrap();
        let scaled = value * denominator.pow(39);
        assert!(scaled.is_integer());
        let specialized = symrs_algebra::rational::univariate_prs::IntUniPoly::from_coefficients(
            PROJECTION.iter().map(|row| {
                row.iter()
                    .rev()
                    .fold(BigInt::from(0), |acc, &c| acc * x + c)
            }),
        );
        let exact = symrs_algebra::rational::univariate_prs::resultant(
            &specialized,
            &specialized.derivative(),
        )
        .unwrap();
        assert_eq!(scaled.to_integer(), exact);
        assert_eq!(scaled.to_integer() % 1_000_000_007, BigInt::from(expected));
    }
}

#[test]
fn dense_bivariate_discriminants_scale_and_specialize_exactly() {
    let t = Symbol::new("t");
    let z = Symbol::new("z");
    for n in [15_u32, 21, 30] {
        // f(0,z) = z^n + 1 and lc_z(f) = 1.
        let mut f = Polynomial {
            variables: vec![t.clone(), z.clone()],
            terms: Default::default(),
        };
        for j in [0, n] {
            f.terms.insert(
                Monomial(Box::new([0, j])),
                BigRational::from_integer(1.into()),
            );
        }
        for i in 1..=n {
            for j in 0..n {
                let value = 1 + (13 * i + 7 * j + i * j) % 17;
                f.terms.insert(
                    Monomial(Box::new([i, j])),
                    BigRational::from_integer(value.into()),
                );
            }
        }
        let disc = symrs_algebra::discriminant(&f, &z).unwrap();
        let sign = if n % 4 < 2 { 1 } else { -1 };
        assert_eq!(
            disc.terms[&Monomial(Box::new([0]))],
            BigRational::from_integer(BigInt::from(n).pow(n) * sign)
        );
        assert!(disc.terms.len() > (n * n) as usize);
        let timeout =
            symrs_core::with_timeout(Duration::ZERO, || symrs_algebra::discriminant(&f, &z));
        assert_eq!(
            timeout,
            Err(symrs_algebra::EliminationError::Cancelled(
                symrs_core::Cancelled::timeout()
            ))
        );
    }
}
