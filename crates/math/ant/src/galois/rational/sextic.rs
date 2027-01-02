//! Exact transitive actions on six roots via orbits on pairs and perfect matchings.

use num_bigint::BigInt;
use num_integer::binomial;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;

use super::resolvent::{
    factor_resolvent, from_moments, pair_sums, root_powers, transitive_sign_choices,
};
use super::{
    GaloisGroup, defining_discriminant, discriminant_is_square, integral_model, is_rational_square,
};
use crate::{AntError, Result};

pub(super) fn classify(monic: &UniPolynomial) -> Result<GaloisGroup> {
    use GaloisGroup::*;

    if !matches!(factor_resolvent(monic, None)?.as_slice(), [(_, 1)]) {
        return Err(AntError::InvalidInput(
            "Galois polynomial is reducible over Q",
        ));
    }
    if let Some(squares) = centered_sextic_cubic(monic) {
        // Opposite pairs all have the same sum. Their flip parity acts on
        // the square root of the product of the three squared roots.
        return classify_pairs(
            &squares,
            -squares.coefficient(0),
            transitive_sign_choices(&squares)?,
        );
    }

    // A three-element orbit of pairs is a perfect matching by transitivity.
    // Otherwise the group preserves two triples (6 internal and 9 cross
    // pairs), or is doubly transitive (one orbit on all 15 pairs).
    let pairs = separated_factors(monic, pair_sums)?;
    let delta = defining_discriminant(monic)?;
    let even = is_rational_square(&delta);
    match degrees(&pairs).as_slice() {
        [3, 3, 3, 6] | [3, 6, 6] => classify_pairs(&pairs[0], delta, false),
        [3, 12] => classify_pairs(&pairs[0], delta, true),
        [6, 9] if even => Ok(G36Even),
        [6, 9] => classify_odd_triples(monic),
        [15] => {
            // PSL(2,5) and PGL(2,5) preserve a pentad (five disjoint
            // perfect matchings partitioning all edges); A6 and S6 do not.
            let matchings = separated_factors(monic, matching_sums)?;
            match degrees(&matchings).as_slice() {
                [5, 10] => Ok(if even { A5Sextic } else { S5Sextic }),
                [15] => Ok(if even { A6 } else { S6 }),
                _ => Err(AntError::Arithmetic(
                    "unexpected primitive sextic matching orbits",
                )),
            }
        }
        _ => Err(AntError::Arithmetic("unexpected sextic pair orbits")),
    }
}

// In C2 wr S3 the four choices of one root per pair modulo total inversion
// have image C3 or S3 (a fixed choice) or A4 or S4 (transitive). In the
// latter case all 12 nonmatching pairs form a single orbit. The only possible
// extra kernel is total inversion, detected by the sign on the six roots.
fn classify_pairs(
    cubic: &UniPolynomial,
    sign: BigRational,
    transitive: bool,
) -> Result<GaloisGroup> {
    use GaloisGroup::*;

    let delta = defining_discriminant(cubic)?;
    let cyclic = is_rational_square(&delta);
    let same_sign = is_rational_square(&(&sign * delta));
    if !transitive {
        // The image fixes one choice and acts on the other three as C3 or
        // S3. Transitivity on six roots rules out trivial flip parity.
        return Ok(if cyclic {
            C6
        } else if same_sign {
            S3Regular
        } else {
            D6
        });
    }

    // A transitive subgroup of S4 containing a 3-cycle is A4 or S4.
    // The quotient on the three pairs distinguishes them.
    Ok(if is_rational_square(&sign) {
        if cyclic { A4Sextic } else { S4SexticEven }
    } else if same_sign {
        S4SexticOdd
    } else if cyclic {
        C2WreathC3
    } else {
        C2WreathS3
    })
}

fn classify_odd_triples(monic: &UniPolynomial) -> Result<GaloisGroup> {
    use GaloisGroup::*;

    // Six matchings identify the triples by a bijection. The full wreath
    // product is transitive on them. Otherwise the two parities of bijections
    // give cubic orbits: one cyclic for C3 wr C2, neither cyclic for G36Odd.
    let matchings = separated_factors(monic, matching_sums)?;
    match degrees(&matchings).as_slice() {
        [6, 9] => Ok(S3WreathC2),
        [3, 3, 9] => Ok(
            if discriminant_is_square(&matchings[0])? || discriminant_is_square(&matchings[1])? {
                C3WreathC2
            } else {
                G36Odd
            },
        ),
        _ => Err(AntError::Arithmetic(
            "unexpected imprimitive sextic matching orbits",
        )),
    }
}

fn degrees(factors: &[UniPolynomial]) -> Vec<usize> {
    factors.iter().map(|f| f.coefficients().len() - 1).collect()
}

fn separated_factors(
    monic: &UniPolynomial,
    build: fn(&[BigInt]) -> Result<Vec<BigInt>>,
) -> Result<Vec<UniPolynomial>> {
    let mut model = integral_model(monic);
    let mut shift = 0;
    loop {
        symrs_core::check_cancelled()?;
        let resolvent = UniPolynomial::from_coefficients(
            build(&model)?.into_iter().map(BigRational::from_integer),
        );
        let factors = factor_resolvent(&resolvent, None)?;
        if factors.iter().all(|(_, multiplicity)| *multiplicity == 1) {
            return Ok(factors.into_iter().map(|(f, _)| f).collect());
        }

        // Replace r by 1/(r-t). As functions of t the poles identify a
        // pair; for a matching the residue at each pole identifies its mate.
        // Every collision thus excludes at most four t (clear six linear
        // denominators); the irreducible sextic itself has no rational root.
        model = integral_model(&monic.shift(shift));
        model.reverse();
        shift += 1;
    }
}

// Power sums of r1*r2 + r3*r4 + r5*r6 over the 15 perfect matchings.
fn matching_sums(integral: &[BigInt]) -> Result<Vec<BigInt>> {
    let powers = root_powers(integral, 30);
    let product = &integral[0] * integral[6].pow(5);
    let mut moments = Vec::with_capacity(15);
    for k in 1..=15 {
        symrs_core::check_cancelled()?;
        let mut sum = BigInt::zero();
        let mut common = BigInt::one();
        for c in 0..=k / 3 {
            for b in c..=(k - c) / 2 {
                let a = k - b - c;
                // Sort the three exponents a >= b >= c and factor out
                // (r1 ... r6)^c. The last two labels then have exponent 0.
                let permutations = if a == c {
                    1
                } else if a == b || b == c {
                    3
                } else {
                    6
                };
                let weight = permutations * binomial(k, c) * binomial(k - c, b);
                let mut exponents = [a - c, a - c, b - c, b - c];
                sum += distinct_moment(&powers, &mut exponents) * &common * weight;
            }
            common *= &product;
        }
        // Order the three pairs and orient the first two: 3! * 2² copies.
        moments.push(sum / 24);
    }
    from_moments(&moments)
}

// Sum products of root powers over distinct labels. Multiplying by the
// unrestricted first sum also assigns its label to each later position once.
fn distinct_moment(powers: &[BigInt], exponents: &mut [usize]) -> BigInt {
    let Some((&mut first, rest)) = exponents.split_first_mut() else {
        return BigInt::one();
    };
    let mut sum = &powers[first] * distinct_moment(powers, rest);
    for i in 0..rest.len() {
        rest[i] += first;
        sum -= distinct_moment(powers, rest);
        rest[i] -= first;
    }
    sum
}

// Translating by the mean root kills the fifth-degree term. Check the
// two remaining odd Taylor coefficients without rounding a rational shift.
fn centered_sextic_cubic(monic: &UniPolynomial) -> Option<UniPolynomial> {
    let center = -monic.coefficient(5) / BigInt::from(6);
    let first = monic.derivative();
    if !first.evaluate(&center).is_zero() {
        return None;
    }
    let second = first.derivative();
    let third = second.derivative();
    if !third.evaluate(&center).is_zero() {
        return None;
    }
    Some(UniPolynomial::from_coefficients([
        monic.evaluate(&center),
        second.evaluate(&center) / BigInt::from(2),
        third.derivative().evaluate(&center) / BigInt::from(24),
        BigRational::one(),
    ]))
}
