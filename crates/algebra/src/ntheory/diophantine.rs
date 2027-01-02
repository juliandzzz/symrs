use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// The integer solution set of a consistent linear equation in two variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinearDiophantineSolution {
    /// The zero equation, satisfied by every integer pair.
    AllPairs,
    /// Solutions are `origin + t * direction` for all integer `t`.
    Family {
        origin: (BigInt, BigInt),
        direction: (BigInt, BigInt),
    },
}

/// The fundamental positive solution of `x² − d y² = 1` for nonsquare `d`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PellSolution {
    d: u64,
    fundamental: (BigInt, BigInt),
}

impl PellSolution {
    /// The least solution with `x, y > 0`, in `(x, y)` order.
    pub fn fundamental(&self) -> (&BigInt, &BigInt) {
        (&self.fundamental.0, &self.fundamental.1)
    }

    /// All solutions with `x, y > 0`, in increasing order, by powers of the fundamental unit.
    pub fn solutions(&self) -> impl Iterator<Item = (BigInt, BigInt)> + '_ {
        let (x1, y1) = self.fundamental();
        let dy1 = y1 * self.d;
        std::iter::successors(Some(self.fundamental.clone()), move |(x, y)| {
            Some((x * x1 + y * &dy1, x * y1 + y * x1))
        })
    }
}

/// The finite simple continued fraction of a rational, with positive terms after the first.
/// The last term exceeds one unless the fraction consists of a single integer.
pub fn continued_fraction_rational(value: &BigRational) -> Vec<BigInt> {
    let mut numerator = value.numer().clone();
    let mut denominator = value.denom().clone();
    assert!(!denominator.is_zero(), "invalid rational denominator");
    if denominator.is_negative() {
        numerator = -numerator;
        denominator = -denominator;
    }
    let mut terms = Vec::new();
    while !denominator.is_zero() {
        let mut quotient = &numerator / &denominator;
        let mut remainder = numerator % &denominator;
        if remainder.is_negative() {
            quotient -= 1;
            remainder += &denominator;
        }
        terms.push(quotient);
        (numerator, denominator) = (denominator, remainder);
    }
    terms
}

/// Returns `[a₀; (a₁, …, aₖ)]` for `√d` as `(a₀, period)`.
/// Perfect squares have an empty period.
pub fn continued_fraction_sqrt(d: u64) -> (u64, Vec<u64>) {
    let a0 = d.isqrt();
    let mut period = Vec::new();
    if a0 * a0 == d {
        return (a0, period);
    }
    let (mut offset, mut denominator, mut a) = (0, 1, a0);
    loop {
        offset = denominator * a - offset;
        denominator = (d - offset * offset) / denominator;
        a = (a0 + offset) / denominator;
        period.push(a);
        if a == 2 * a0 {
            return (a0, period);
        }
    }
}

/// The successive convergents of simple continued fraction terms.
///
/// # Panics
///
/// Panics if any term after the first is nonpositive.
pub fn convergents(terms: &[BigInt]) -> Vec<BigRational> {
    let mut recurrence = ConvergentRecurrence::default();
    terms
        .iter()
        .enumerate()
        .map(|(i, a)| {
            assert!(
                i == 0 || a.is_positive(),
                "invalid simple continued fraction"
            );
            let (p, q) = recurrence.push(a);
            BigRational::new_raw(p.clone(), q.clone())
        })
        .collect()
}

/// Solves `a x + b y = c` over the integers.
/// Returns `None` exactly when no integer pair satisfies the equation.
pub fn diophantine_linear(a: &BigInt, b: &BigInt, c: &BigInt) -> Option<LinearDiophantineSolution> {
    if a.is_zero() && b.is_zero() {
        return c.is_zero().then_some(LinearDiophantineSolution::AllPairs);
    }
    let (gcd, x, y) = bezout(a, b);
    (c % &gcd).is_zero().then(|| {
        let scale = c / &gcd;
        LinearDiophantineSolution::Family {
            origin: (x * &scale, y * scale),
            direction: (b / &gcd, -a / &gcd),
        }
    })
}

/// Solves `x² − d y² = 1` for the fundamental positive solution and its family.
/// Returns `None` for square `d`, including zero.
pub fn diophantine_pell(d: u64) -> Option<PellSolution> {
    let (a0, period) = continued_fraction_sqrt(d);
    if period.is_empty() {
        return None;
    }
    let count = if period.len().is_multiple_of(2) {
        period.len()
    } else {
        2 * period.len()
    };
    let mut recurrence = ConvergentRecurrence::default();
    for a in std::iter::once(a0)
        .chain(period.into_iter().cycle())
        .take(count)
    {
        recurrence.push(&BigInt::from(a));
    }
    Some(PellSolution {
        d,
        fundamental: (recurrence.numerator.1, recurrence.denominator.1),
    })
}

struct ConvergentRecurrence {
    numerator: (BigInt, BigInt),
    denominator: (BigInt, BigInt),
}

impl Default for ConvergentRecurrence {
    fn default() -> Self {
        Self {
            numerator: (BigInt::zero(), BigInt::one()),
            denominator: (BigInt::one(), BigInt::zero()),
        }
    }
}

impl ConvergentRecurrence {
    fn push(&mut self, a: &BigInt) -> (&BigInt, &BigInt) {
        for (previous, current) in [&mut self.numerator, &mut self.denominator] {
            let next = &*current * a + &*previous;
            *previous = std::mem::replace(current, next);
        }
        (&self.numerator.1, &self.denominator.1)
    }
}

fn bezout(a: &BigInt, b: &BigInt) -> (BigInt, BigInt, BigInt) {
    let (mut a0, mut b0) = (a.abs(), b.abs());
    let (mut x0, mut x1) = (BigInt::one(), BigInt::zero());
    let (mut y0, mut y1) = (BigInt::zero(), BigInt::one());
    while !b0.is_zero() {
        let quotient = &a0 / &b0;
        (a0, b0) = (b0.clone(), a0 - &quotient * b0);
        (x0, x1) = (x1.clone(), x0 - &quotient * x1);
        (y0, y1) = (y1.clone(), y0 - quotient * y1);
    }
    (a0, x0 * a.signum(), y0 * b.signum())
}
