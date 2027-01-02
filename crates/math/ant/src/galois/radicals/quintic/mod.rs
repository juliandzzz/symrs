//! Lagrange resolvents for an affine quintic. Two square roots choose a
//! multiplier, and one shared fifth root chooses the translation.

use super::{BigInt, BigRational, Expr, RadicalFormula, negate, power, rational, times};
use crate::galois::splitting::quintic::AffineRoots;
use crate::{AntError, Result};

type Cyclic = [BigInt; 5];

pub(super) fn roots(
    formula: &mut RadicalFormula,
    coefficients: [&BigRational; 5],
) -> Result<Vec<Expr>> {
    let lifted = AffineRoots::certify(coefficients)?.ok_or(AntError::Unsupported(
        "quintic does not admit an affine root labeling",
    ))?;
    let resolvent = separating_resolvent(&lifted)?;
    let orientation = Orientation::new(formula, &lifted);
    let unity = formula.unity(5);
    // X_k = Σ x_i ζ^(ik). Under a translation, X_k and R^k acquire the
    // same phase. Consequently R^5 and X_k R^(5-k) are translation invariant.
    let mut powers = Vec::with_capacity(5);
    powers.push(resolvent);
    for i in 1..5 {
        powers.push(convolve(&powers[i - 1], &powers[0], &lifted.modulus));
    }
    let r = formula.root(5, orientation.evaluate(&powers[4], &unity));
    let mut modes = Vec::with_capacity(4);
    for k in 1..5 {
        if k == 1 && powers[0] == lifted.x {
            modes.push(r.clone());
            continue;
        }
        let mut mode = [const { BigInt::ZERO }; 5];
        for (i, value) in lifted.x.iter().enumerate() {
            mode[i * k % 5] = value.clone();
        }
        let invariant = convolve(&mode, &powers[4 - k], &lifted.modulus);
        modes.push(Expr::mul([
            orientation.evaluate(&invariant, &unity),
            power(&r, k as i64 - 5),
        ]));
    }
    let trace = rational(-coefficients[4]);
    let scale = rational(BigRational::new(1.into(), lifted.scale.clone()));
    Ok((0..5)
        .map(|j| {
            let terms = modes.iter().enumerate().map(|(i, mode)| {
                Expr::mul([mode.clone(), power(&unity, ((5 - j) * (i + 1) % 5) as i64)])
            });
            times(
                1,
                5,
                Expr::add([trace.clone(), Expr::mul([scale.clone(), Expr::add(terms)])]),
            )
        })
        .collect())
}

/// Represent a translation-invariant polynomial in ζ via its four conjugate
/// coefficients. D and E keep the two quadratic choices consistent.
struct Orientation<'a> {
    lifted: &'a AffineRoots,
    d: BigInt,
    e: BigInt,
    inverse_sign: Expr,
    inverse_side: Expr,
    inverse_diagonal: Expr,
}

impl<'a> Orientation<'a> {
    fn new(formula: &mut RadicalFormula, lifted: &'a AffineRoots) -> Self {
        let [d, e] = lifted.differences();
        let sign = &d * &e;
        let disc = lifted.integer(&sign * &sign);
        let inverse_sign = power(&formula.root(2, Expr::integer(disc)), -1);
        let sum = lifted.integer(&d * &d + &e * &e);
        let difference = lifted.integer(sign * (&d * &d - &e * &e));
        let side = formula.root(
            2,
            times(
                1,
                2,
                Expr::add([
                    Expr::integer(sum),
                    Expr::mul([Expr::integer(difference), inverse_sign.clone()]),
                ]),
            ),
        );
        let inverse_side = power(&side, -1);
        let inverse_diagonal = Expr::mul([side, inverse_sign.clone()]);
        Self {
            lifted,
            d,
            e,
            inverse_sign,
            inverse_side,
            inverse_diagonal,
        }
    }

    fn evaluate(&self, polynomial: &Cyclic, z: &Expr) -> Expr {
        // Eliminate the constant with 1+ζ+...+ζ^4=0. Doubling indices cycles
        // (a,b,c,d) and sends (D,E) to (E,-D); all four weighted sums are fixed.
        let [a, b, c, d] = [1, 2, 4, 3].map(|i| &polynomial[i] - &polynomial[0]);
        let integer = |n| Expr::integer(self.lifted.integer(n));
        let signed =
            |n: BigInt| Expr::mul([integer(n * &self.d * &self.e), self.inverse_sign.clone()]);
        let even = integer(-(&a + &b + &c + &d));
        let alternating = signed(&a - &b + &c - &d);
        let side = (&a - &c) * &self.d;
        let diagonal = (&b - &d) * &self.e;
        let odd = integer(&side + &diagonal);
        let twist = signed(side - diagonal);
        let z2 = power(z, 2);
        let z3 = power(z, 3);
        let z4 = power(z, 4);
        times(
            1,
            4,
            Expr::add([
                even,
                Expr::mul([
                    alternating,
                    Expr::add([
                        z.clone(),
                        z4.clone(),
                        negate(z2.clone()),
                        negate(z3.clone()),
                    ]),
                ]),
                Expr::mul([
                    Expr::add([odd.clone(), twist.clone()]),
                    self.inverse_side.clone(),
                    Expr::add([z.clone(), negate(z4)]),
                ]),
                Expr::mul([
                    Expr::add([odd, negate(twist)]),
                    self.inverse_diagonal.clone(),
                    Expr::add([z2, negate(z3)]),
                ]),
            ]),
        )
    }
}

fn separating_resolvent(lifted: &AffineRoots) -> Result<Cyclic> {
    // A Fourier mode can vanish (e.g. a translated binomial). For each ζ
    // the transform of x + t x² + t² x³ + t³ x⁴ is a nonzero cubic or lower
    // by Vandermonde invertibility, so at most 12 values of t are forbidden.
    for t in 0..=12u32 {
        let y = lifted
            .x
            .each_ref()
            .map(|x| (0..3).fold(x.clone(), |value, _| (x + x * value * t) % &lifted.modulus));
        let mut norm = y.clone();
        for k in 2..5 {
            let conjugate = std::array::from_fn(|i| y[i * k % 5].clone());
            norm = convolve(&norm, &conjugate, &lifted.modulus);
        }
        if norm[0] != norm[1] {
            return Ok(y);
        }
    }
    Err(AntError::Arithmetic("no separating quintic resolvent"))
}

/// Multiply modulo z^5 - 1, retaining all five coefficients for the affine action.
fn convolve(a: &Cyclic, b: &Cyclic, modulus: &BigInt) -> Cyclic {
    std::array::from_fn(|i| (0..5).map(|j| &a[j] * &b[(i + 5 - j) % 5]).sum::<BigInt>() % modulus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::galois::radicals::{RadicalDefinition, radical_roots};
    use num_integer::Integer;
    use num_traits::ToPrimitive;
    use std::collections::BTreeMap;
    use symrs_algebra::{UniPolynomial, finite_field::PrimeField};
    use symrs_core::{ExprView, Symbol};

    #[test]
    fn every_radical_choice_recovers_the_five_distinct_roots() {
        // All radicals split at these primes. Exact reduction tests every
        // branch, including relabelings when the discriminant is a square.
        for (coefficients, prime, expected) in [
            ([1, 3, -3, -4, 1, 1], 131, [39, 56, 78, 98, 121]),
            ([1, 0, -1, 2, -2, 1], 191, [5, 12, 13, 36, 127]),
            ([5, 5, 50, 10, 25, 1], 61, [8, 19, 24, 49, 58]),
            ([5, 10, 200, 80, 400, 32], 61, [4, 12, 29, 40, 55]),
            ([-3, 5, -10, 10, -5, 1], 151, [23, 26, 50, 91, 117]),
        ] {
            let f = UniPolynomial::from_coefficients(
                coefficients.map(|n| BigRational::from_integer(n.into())),
            );
            let formula = radical_roots(&f).unwrap();
            let field = PrimeField::new(prime).unwrap();
            let mut branches = vec![BTreeMap::new()];
            for definition in formula.definitions() {
                let mut next = Vec::new();
                for values in branches {
                    let (symbol, degree, target, first) = match definition {
                        RadicalDefinition::Root {
                            symbol,
                            degree,
                            radicand,
                        } => (symbol, degree, eval(field, radicand, &values), 0),
                        RadicalDefinition::PrimitiveUnity { symbol, order } => {
                            (symbol, order, 1, 2)
                        }
                    };
                    for n in first..prime {
                        if field.pow(n, u64::from(*degree)) == target {
                            let mut assigned = values.clone();
                            assigned.insert(symbol.clone(), n);
                            next.push(assigned);
                        }
                    }
                }
                branches = next;
            }
            assert_eq!(branches.len(), 80, "{coefficients:?}");
            for values in branches {
                let mut roots: Vec<_> = formula
                    .roots()
                    .iter()
                    .map(|root| eval(field, root, &values))
                    .collect();
                roots.sort_unstable();
                assert_eq!(roots, expected, "{coefficients:?}: {values:?}");
            }
        }
    }

    #[test]
    fn does_not_claim_affine_formulas_for_a5_or_s5() {
        // The last polynomial is Eisenstein at 2 but splits modulo 13,
        // so modular splitting alone would incorrectly accept it.
        for coefficients in [
            [16, 20, 0, 0, 0, 1],
            [-1, -1, 0, 0, 0, 1],
            [10, 14, -4, -6, -2, 1],
        ] {
            let f = UniPolynomial::from_coefficients(
                coefficients.map(|n| BigRational::from_integer(n.into())),
            );
            assert!(matches!(radical_roots(&f), Err(AntError::Unsupported(_))));
        }
    }

    fn eval(field: PrimeField, expr: &Expr, values: &BTreeMap<Symbol, u64>) -> u64 {
        let value = |e| eval(field, e, values);
        match expr.view() {
            ExprView::Rational(r) => {
                let reduce = |n: &BigInt| {
                    n.mod_floor(&field.characteristic().into())
                        .to_u64()
                        .unwrap()
                };
                field.divide(reduce(r.numer()), reduce(r.denom())).unwrap()
            }
            ExprView::Symbol(s) => values[s],
            ExprView::Add(terms) => terms.iter().map(value).fold(0, |a, b| field.add(a, b)),
            ExprView::Mul(terms) => terms.iter().map(value).fold(1, |a, b| field.multiply(a, b)),
            ExprView::Pow { base, exponent } => {
                let n = exponent.to_i64().unwrap();
                let x = value(base);
                field.pow(
                    if n < 0 { field.inverse(x).unwrap() } else { x },
                    n.unsigned_abs(),
                )
            }
            _ => panic!("expected a rational expression"),
        }
    }
}
