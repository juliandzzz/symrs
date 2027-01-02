//! Denest rational powers of sums lying in one pure radical field, up to a
//! common radical factor. All powers below are real, not complex principal powers.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError, factor_over_extension,
};
use symrs_algebra::ntheory::{mod_inverse, try_factor_int};
use symrs_core::{Expr, ExprView, check_cancelled};

use super::half;

type Powers = BTreeMap<BigInt, BigRational>;

/// Write the radicand as λ s(α), where αⁿ is a positive integer and λ is a
/// product of rational powers of primes. Seek β ∈ Q(α) with βᵐ = t s for a
/// positive rational t; then the required root is β times (λ/t)^(1/m).
pub(super) fn denest(expr: &Expr) -> Option<Expr> {
    let (radicand, exponent) = power(expr)?;
    let m = exponent.denom().to_u32()?;
    let ExprView::Add(terms) = radicand.view() else {
        return None;
    };
    if !exponent.numer().is_one() || m < 2 {
        return None;
    }
    if m == 2
        && !terms.iter().any(|term| {
            term.subexprs()
                .any(|e| power(e).is_some_and(|(_, p)| p.denom() > &BigInt::from(2)))
        })
    {
        return None;
    }

    let (mut offset, sum) = factor_common_radical(terms)?;
    let (generator, degree) = cyclic_generator(&sum)?;
    let (content, value) = primitive_element(sum, &generator, degree)?;
    let (scale, beta) = scaled_root(&value, &generator, m)?;
    add_factors(&mut offset, &(content / scale), &BigRational::one())?;
    for power in offset.values_mut() {
        *power /= BigInt::from(m);
    }
    let mut result = Vec::new();
    for k in 0..degree {
        check_cancelled().ok()?;
        let coefficient = beta.coefficient(k);
        if !coefficient.is_zero() {
            result.push(emit(coefficient, offset.clone())?);
        }
        add_powers(&mut offset, &generator, &BigInt::one());
    }
    let candidate = Expr::add(result.iter().cloned());
    if m.is_multiple_of(2) && super::is_negative(&candidate)? {
        Some(Expr::add(
            result
                .into_iter()
                .map(|term| Expr::mul([Expr::integer(-1), term])),
        ))
    } else {
        Some(candidate)
    }
}

fn power(expr: &Expr) -> Option<(&Expr, BigRational)> {
    match expr.view() {
        ExprView::RationalPow { base, exponent } => Some((base, exponent.clone())),
        ExprView::Function {
            function,
            args: [base],
        } if matches!(function.name(), "sqrt" | "Sqrt") => Some((base, half())),
        ExprView::Function {
            function,
            args: [base, exponent],
        } if function.name() == "real_power" => Some((base, exponent.as_rational()?.clone())),
        _ => None,
    }
}

fn factor_common_radical(terms: &[Expr]) -> Option<(Powers, BTreeMap<Powers, BigRational>)> {
    let mut offset = None;
    let mut sum = BTreeMap::new();
    for term in terms {
        check_cancelled().ok()?;
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        let mut coefficient = BigRational::one();
        let mut powers = Powers::new();
        for factor in factors {
            if let Some(q) = factor.as_rational() {
                coefficient *= q;
                continue;
            }
            let (base, exponent) = power(factor)?;
            let base = base.as_rational()?;
            if base.is_negative() && matches!(factor.view(), ExprView::RationalPow { .. }) {
                if exponent.numer().is_odd() {
                    coefficient = -coefficient;
                }
                add_factors(&mut powers, &base.abs(), &exponent)?;
            } else {
                add_factors(&mut powers, base, &exponent)?;
            }
        }
        let common = offset.get_or_insert_with(|| powers.clone());
        add_powers(&mut powers, common, &-BigInt::one());
        coefficient *= extract_rational(&mut powers)?;
        *sum.entry(powers).or_insert_with(BigRational::zero) += coefficient;
    }
    Some((offset?, sum))
}

/// Work modulo integral prime exponents. For each primary component pick
/// a summand of full order there. Their product generates the whole group
/// if cyclic; the power-basis conversion below rejects noncyclic support.
fn cyclic_generator(sum: &BTreeMap<Powers, BigRational>) -> Option<(Powers, usize)> {
    let n = sum
        .keys()
        .flat_map(|powers| powers.values())
        .fold(BigInt::one(), |n, power| n.lcm(power.denom()));
    let degree = n.to_usize()?;
    if degree < 2 {
        return None;
    }
    let mut generator = Powers::new();
    for (p, k) in try_factor_int(n.magnitude()).ok()? {
        let order = BigInt::from(p.pow(k));
        let component = sum
            .keys()
            .find(|powers| powers.values().any(|v| v.denom().is_multiple_of(&order)))?;
        add_powers(&mut generator, component, &(&n / order));
    }
    extract_rational(&mut generator)?;
    Some((generator, degree))
}

fn primitive_element(
    mut sum: BTreeMap<Powers, BigRational>,
    generator: &Powers,
    degree: usize,
) -> Option<(BigRational, AlgExtElem)> {
    let mut coefficients = Vec::new();
    coefficients.try_reserve_exact(degree).ok()?;
    let mut powers = Powers::new();
    let mut scalar = BigRational::one();
    let mut gcd = BigInt::zero();
    let mut lcm = BigInt::one();
    for _ in 0..degree {
        check_cancelled().ok()?;
        let q = sum.remove(&powers).unwrap_or_default() / &scalar;
        gcd = gcd.gcd(q.numer());
        lcm = lcm.lcm(q.denom());
        coefficients.push(q);
        add_powers(&mut powers, generator, &BigInt::one());
        scalar *= extract_rational(&mut powers)?;
    }
    if !sum.is_empty() || !powers.is_empty() || gcd.is_zero() {
        return None;
    }
    let content = BigRational::new(gcd, lcm);
    let mut modulus = Vec::new();
    modulus.try_reserve_exact(degree.checked_add(1)?).ok()?;
    modulus.push(-scalar);
    modulus.resize(degree, BigRational::zero());
    modulus.push(BigRational::one());
    let field =
        AlgebraicExtension::new(modulus, emit(BigRational::one(), generator.clone())?).ok()?;
    let value = field.from_coefficients(coefficients.into_iter().map(|q| q / &content));
    Some((content, value))
}

/// Outside primes dividing nαⁿ the power basis is unramified and maximal
/// locally. A primitive integral element is a unit at some place over each
/// such prime, so vₚ(t) = 0 mod m there. At the remaining primes use
/// n vₚ(t) + vₚ(N(s)) = 0 mod m; only gcd(m,n) choices survive per prime.
fn scaled_root(s: &AlgExtElem, generator: &Powers, m: u32) -> Option<(BigInt, AlgExtElem)> {
    let n = BigInt::from(s.field().degree());
    let norm = ExtPoly::constant(s.clone()).norm().ok()?.coefficient(0);
    if norm.is_zero() || (m.is_multiple_of(2) && norm.is_negative()) {
        return None;
    }
    let mut residual = norm.abs().to_integer();
    let mut primes: BTreeSet<_> = generator.keys().cloned().collect();
    primes.extend(
        try_factor_int(n.magnitude())
            .ok()?
            .into_keys()
            .map(BigInt::from),
    );
    let gcd = n.gcd(&BigInt::from(m));
    let stride = BigInt::from(m) / &gcd;
    let inverse = mod_inverse(&(&n / &gcd), &stride)?;
    let mut scale = BigInt::one();
    let mut options = Vec::new();
    let mut pivoted = false;
    for p in primes {
        let mut valuation = BigInt::zero();
        while residual.is_multiple_of(&p) {
            check_cancelled().ok()?;
            residual /= &p;
            valuation += 1;
        }
        if !valuation.is_multiple_of(&gcd) {
            return None;
        }
        let e = (-valuation / &gcd * &inverse).mod_floor(&stride);
        scale *= p.pow(e.to_u32()?);
        // Multiplying β by α^(n/g) shifts the scale by (αⁿ)^(m/g).
        // Fix one free digit wherever that shift generates every residue.
        if !pivoted
            && generator
                .get(&p)
                .is_some_and(|v| (v.numer() * (&n / v.denom())).gcd(&gcd).is_one())
        {
            pivoted = true;
        } else if !gcd.is_one() {
            options.push((p.pow(stride.to_u32()?), 0u32));
        }
    }
    if residual.nth_root(m).pow(m) != residual {
        return None;
    }

    let count = gcd.to_u32()?;
    loop {
        check_cancelled().ok()?;
        let value = s
            .mul(
                &s.field()
                    .from_rational(BigRational::from_integer(scale.clone())),
            )
            .ok()?;
        if let Some(beta) = field_root(&value, m).ok()? {
            return Some((scale, beta));
        }
        let mut digits = options.iter_mut();
        loop {
            let (step, index) = digits.next()?;
            if *index < count - 1 {
                scale *= &*step;
                *index += 1;
                break;
            }
            scale /= step.pow(*index);
            *index = 0;
        }
    }
}

fn field_root(value: &AlgExtElem, m: u32) -> Result<Option<AlgExtElem>, ExtensionError> {
    let field = value.field();
    let degree = usize::try_from(m).map_err(|_| ExtensionError::ResourceLimit)?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(degree.checked_add(1).ok_or(ExtensionError::ResourceLimit)?)
        .map_err(|_| ExtensionError::ResourceLimit)?;
    coefficients.push(value.neg());
    coefficients.resize(degree, field.zero());
    coefficients.push(field.one());
    let polynomial = ExtPoly::new(field, coefficients)?;
    let factors = factor_over_extension(&polynomial)?;
    for (factor, _) in factors.factors() {
        if factor.degree() == Some(1) {
            let root = factor.coefficient(0).neg();
            if root.pow(i64::from(m))? != *value {
                return Err(ExtensionError::CertificationFailed);
            }
            return Ok(Some(root));
        }
    }
    Ok(None)
}

fn add_factors(powers: &mut Powers, base: &BigRational, exponent: &BigRational) -> Option<()> {
    if !base.is_positive() {
        return None;
    }
    for (part, sign) in [(base.numer(), 1i32), (base.denom(), -1i32)] {
        for (prime, count) in try_factor_int(part.magnitude()).ok()? {
            *powers.entry(prime.into()).or_default() += exponent * (BigInt::from(count) * sign);
        }
    }
    Some(())
}

fn add_powers(target: &mut Powers, source: &Powers, multiplier: &BigInt) {
    for (base, exponent) in source {
        *target.entry(base.clone()).or_default() += exponent * multiplier;
    }
}

fn extract_rational(powers: &mut Powers) -> Option<BigRational> {
    let mut coefficient = BigRational::one();
    for (prime, exponent) in powers.iter_mut() {
        let integral = exponent.numer().div_floor(exponent.denom());
        let factor = prime.pow(integral.magnitude().to_u32()?);
        if integral.is_negative() {
            coefficient /= factor;
        } else {
            coefficient *= factor;
        }
        *exponent -= integral;
    }
    powers.retain(|_, exponent| !exponent.is_zero());
    Some(coefficient)
}

fn emit(mut coefficient: BigRational, mut powers: Powers) -> Option<Expr> {
    coefficient *= extract_rational(&mut powers)?;
    let degree = powers
        .values()
        .fold(BigInt::one(), |n, power| n.lcm(power.denom()));
    let mut radicand = BigInt::one();
    for (prime, power) in powers {
        let e = power.numer() * (&degree / power.denom());
        radicand *= prime.pow(e.to_u32()?);
    }
    let root =
        Expr::pow_rational(Expr::integer(radicand), BigRational::new(1.into(), degree)).ok()?;
    Some(Expr::mul([
        Expr::from_normalized_rational(coefficient),
        root,
    ]))
}

#[cfg(test)]
mod tests {
    use super::super::sqrtdenest;
    use super::*;
    use symrs_algebra::{ball::enclose_expr, high_precision::BinaryPrecision};

    fn root(base: Expr, n: u32) -> Expr {
        Expr::pow_rational(base, BigRational::new(1.into(), n.into())).unwrap()
    }

    fn verify(source: Expr, expected: Expr) {
        let result = sqrtdenest(&source);
        assert_eq!(result.without_conditions(), expected);
        assert!(
            result.domain_conditions().is_empty(),
            "unexpected guards: {result}"
        );
        let (radicand, exponent) = power(&source).unwrap();
        let raised = Expr::pow(result.without_conditions(), exponent.denom().clone()).unwrap();
        let residual = Expr::add([crate::expand(&raised).unwrap(), -radicand.clone()]);
        let reduced =
            crate::math::combine_fractional_powers(&crate::expand(&residual).unwrap(), None);
        assert!(
            reduced.without_conditions().is_zero(),
            "{residual} reduced to {reduced}"
        );
        let precision = BinaryPrecision::new(192).unwrap();
        let actual = enclose_expr(&result.without_conditions(), precision).unwrap();
        let original = enclose_expr(&source.without_conditions(), precision).unwrap();
        assert!(actual.overlaps(&original));
        assert!(actual.radius() < &(BigRational::new(1.into(), BigInt::one() << 160)));
    }

    #[test]
    fn ramanujan_radicals_use_different_rational_scales() {
        for (index, left, right, terms) in [(3, 2, 1, [3i32, -6, 12]), (2, 5, 4, [2, 20, -25])] {
            let radicand = Expr::add([
                root(Expr::integer(left), 3),
                Expr::mul([Expr::integer(-1), root(Expr::integer(right), 3)]),
            ]);
            let expected = Expr::add(terms.map(|q| {
                Expr::mul([
                    Expr::rational(q.signum(), 3).unwrap(),
                    root(Expr::integer(q.abs()), 3),
                ])
            }));
            verify(root(radicand, index), expected);
        }
    }

    #[test]
    fn higher_powers_over_a_quadratic_field_preserve_the_real_branch() {
        let sqrt_two = root(Expr::integer(2), 2);
        let mut a = BigInt::one();
        let mut b = BigInt::zero();
        for m in 1..=7 {
            (a, b) = (&a - &b * 2, &b - &a);
            if m < 3 {
                continue;
            }
            let radicand = Expr::add([
                Expr::integer(a.clone()),
                Expr::mul([Expr::integer(b.clone()), sqrt_two.clone()]),
            ]);
            let sign = if m % 2 == 0 { -1 } else { 1 };
            let expected = Expr::add([
                Expr::integer(sign),
                Expr::mul([Expr::integer(-sign), sqrt_two.clone()]),
            ]);
            verify(root(radicand, m), expected);
        }
    }

    #[test]
    fn square_roots_over_higher_and_mixed_power_bases() {
        for n in [4, 5, 6, 7] {
            let alpha = root(Expr::integer(2), n);
            let radicand = Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-2), alpha.clone()]),
                root(Expr::integer(4), n),
            ]);
            verify(root(radicand, 2), Expr::add([Expr::integer(-1), alpha]));
        }
    }

    #[test]
    fn rejects_nonpowers_and_noncyclic_support() {
        let alpha = root(Expr::integer(2), 3);
        let beta = root(Expr::integer(3), 3);
        assert!(denest(&root(Expr::add([Expr::integer(1), alpha.clone()]), 3)).is_none());
        assert!(denest(&root(Expr::add([Expr::integer(1), alpha, beta]), 2)).is_none());
    }
}
