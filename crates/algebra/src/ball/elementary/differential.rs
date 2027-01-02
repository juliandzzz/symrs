//! Compare working-grid enclosures with the independent term-at-a-time recurrences.

use std::time::Instant;

use super::*;

#[test]
fn dense_argument_differential() {
    for p in [256, 1024, 2048, 4096, 8192] {
        let scale = Scale::new(p + GUARD_BITS);
        let units = (BigInt::from(10) << p) / 23_u32;
        let x = BigRational::new(units.clone(), BigInt::one() << p);
        let mantissa = &x + BigRational::one();
        let t = units << GUARD_BITS;
        compare(
            p,
            "exp",
            || [sequential_exp(&scale, &x)],
            || [exp_point(&scale, &x).unwrap()],
        );
        compare(
            p,
            "sin_cos",
            || {
                [
                    sequential_trig(&scale, &t, true),
                    sequential_trig(&scale, &t, false),
                ]
            },
            || {
                let (s, c) = burst::sin_cos(&scale, t.clone()).unwrap();
                [s, c]
            },
        );
        compare(
            p,
            "ln",
            || {
                let (n, d) = (mantissa.numer(), mantissa.denom());
                let z = BigRational::new(n - d, n + d);
                [odd_series(&scale, &z, Signs::Positive).mul_integer(&BigInt::from(2))]
            },
            || [ln_point(&scale, &mantissa, &OnceCell::new()).unwrap()],
        );
        compare(
            p,
            "atan",
            || [odd_series(&scale, &x, Signs::Alternating)],
            || [atan_point(&scale, &x, &OnceCell::new()).unwrap()],
        );
        compare(
            p,
            "pi",
            || [sequential_pi(&scale)],
            || [pi_fixed(&scale).unwrap()],
        );
    }
}

#[test]
fn square_root_differential() {
    for bits in [64, 256, 1024, 2048, 4096] {
        let p = BinaryPrecision::new(bits).unwrap();
        let unit = BigInt::one() << bits;
        let fine = BigInt::one() << (2 * bits + 3);
        let values = [
            BigRational::new((&unit * 10u32) / 23u32, unit.clone()),
            BigRational::new(1.into(), 3.into()),
            BigRational::new(9.into(), 16.into()),
            BigRational::new(&fine + 1u32, fine.clone()),
            BigRational::new(&fine - 1u32, fine.clone()),
            BigRational::new(1.into(), fine),
            BigRational::zero(),
        ];
        let inputs = values.map(|x| RealBall::from_rational(&x, p));
        let start = Instant::now();
        let old = inputs.each_ref().map(|x| {
            let endpoint = |a: BigRational, up: bool| {
                let scaled = a.numer() << (2 * bits);
                let mut root = (&scaled / a.denom()).sqrt();
                if up && &root * &root * a.denom() < scaled {
                    root += 1;
                }
                BigRational::new(root, unit.clone())
            };
            RealBall::from_bounds(endpoint(x.lower(), false), endpoint(x.upper(), true), p).unwrap()
        });
        let reference = start.elapsed();
        let start = Instant::now();
        let new = inputs.each_ref().map(|x| x.sqrt().unwrap());
        eprintln!(
            "sqrt bits={bits} endpoint_ns={} grid_ns={}",
            reference.as_nanos(),
            start.elapsed().as_nanos()
        );
        assert_eq!(new, old);
    }
}

fn compare<const N: usize>(
    p: u32,
    name: &str,
    old: impl FnOnce() -> [Dyadic; N],
    new: impl FnOnce() -> [Dyadic; N],
) {
    let start = Instant::now();
    let baseline = old();
    let sequential = start.elapsed();
    let start = Instant::now();
    let actual = new();
    let burst = start.elapsed();
    eprintln!(
        "{name} bits={p} sequential_ns={} burst_ns={}",
        sequential.as_nanos(),
        burst.as_nanos()
    );
    for (a, b) in baseline.into_iter().zip(actual) {
        assert!(a.lo <= b.hi && b.lo <= a.hi, "disjoint {name} at {p} bits");
        assert!(
            b.hi - b.lo <= BigInt::one() << GUARD_BITS,
            "imprecise {name} at {p} bits"
        );
    }
}

// For the dyadic x in [1/4, 1/2), the original reduction used no halving.
fn sequential_exp(scale: &Scale, x: &BigRational) -> Dyadic {
    let y = scale.enclose_rational(x);
    sum_series(scale, scale.one(), Signs::Positive, |n, term| {
        scale.mul_nonnegative(term, &y).div_u32_nonnegative(n)
    })
}

fn sequential_trig(scale: &Scale, t: &BigInt, sine: bool) -> Dyadic {
    let x = Dyadic::point(t.clone());
    let step = scale.mul_nonnegative(&x, &x);
    let first = if sine { x } else { scale.one() };
    sum_series(scale, first, Signs::Alternating, |n, term| {
        let degree = 2 * n + u32::from(sine);
        scale
            .mul_nonnegative(term, &step)
            .div_u32_nonnegative(degree * (degree - 1))
    })
}

fn sequential_pi(scale: &Scale) -> Dyadic {
    // Machin's identity: π = 16 atan(1/5) - 4 atan(1/239).
    reciprocal_odd_series(scale, 5, Signs::Alternating)
        .mul_integer(&BigInt::from(16))
        .sub(reciprocal_odd_series(scale, 239, Signs::Alternating).mul_integer(&BigInt::from(4)))
}

fn odd_series(scale: &Scale, z: &BigRational, signs: Signs) -> Dyadic {
    let power = scale.enclose_rational(z);
    let step = scale.mul_nonnegative(&power, &power);
    sum_odd_series(scale, power, signs, |power| {
        scale.mul_nonnegative(power, &step)
    })
}

fn reciprocal_odd_series(scale: &Scale, denominator: u32, signs: Signs) -> Dyadic {
    let power = scale.one().div_u32_nonnegative(denominator);
    sum_odd_series(scale, power, signs, |power| {
        power.div_u32_nonnegative(denominator * denominator)
    })
}

fn sum_odd_series(
    scale: &Scale,
    mut power: Dyadic,
    signs: Signs,
    next_power: impl Fn(&Dyadic) -> Dyadic,
) -> Dyadic {
    sum_series(scale, power.clone(), signs, |n, _| {
        power = next_power(&power);
        power.div_u32_nonnegative(2 * n + 1)
    })
}

#[derive(Clone, Copy)]
enum Signs {
    Positive,
    Alternating,
}

fn sum_series(
    scale: &Scale,
    mut term: Dyadic,
    signs: Signs,
    mut next: impl FnMut(u32, &Dyadic) -> Dyadic,
) -> Dyadic {
    let mut sum = term.clone();
    for n in 1..=scale.bits + 2 {
        term = next(n, &term);
        let subtract = matches!(signs, Signs::Alternating) && n % 2 == 1;
        if term.hi <= BigInt::one() {
            // Alternating remainders lie between zero and the first omitted signed term.
            // For a positive series each exact term is at most half its predecessor.
            match signs {
                Signs::Alternating if subtract => sum.lo -= term.hi,
                Signs::Alternating => sum.hi += term.hi,
                Signs::Positive => sum.hi += term.hi << 1_u32,
            }
            return sum;
        }
        sum = if subtract {
            sum.sub(term.clone())
        } else {
            sum.add(term.clone())
        };
    }
    unreachable!("each reduced series halves its rounded term (or power) up to one unit")
}
