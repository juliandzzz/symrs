//! Dense prime-field polynomial arithmetic. Inputs are canonical Zp64 residues.

use super::Zp64;

/// Failures in dense prime-field polynomial arithmetic.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum KernelError {
    #[error("invalid field kernel operation: {0}")]
    Invariant(&'static str),
    #[error("field factorization exhausted {max_trials} split trials")]
    SplitLimit { max_trials: usize },
    #[error("unable to allocate finite-field polynomial workspace")]
    Allocation,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

pub type KernelResult<T> = Result<T, KernelError>;

pub(crate) type FieldPolynomial = Vec<u64>;

pub(crate) fn from_integers(field: Zp64, polynomial: &[num_bigint::BigInt]) -> FieldPolynomial {
    let mut result = polynomial
        .iter()
        .map(|value| field.reduce_bigint(value))
        .collect();
    trim(&mut result);
    result
}

pub(crate) fn trim(polynomial: &mut FieldPolynomial) {
    while polynomial.last() == Some(&0) {
        polynomial.pop();
    }
}

/// Deterministic coefficient stream shared by the polynomial splitters.
pub(crate) fn splitmix64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *seed;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

pub(crate) fn subtract(field: Zp64, left: &[u64], right: &[u64]) -> FieldPolynomial {
    let mut result = vec![0; left.len().max(right.len())];
    result[..left.len()].copy_from_slice(left);
    field.vec_sub_mod(&mut result[..right.len()], right);
    trim(&mut result);
    result
}

pub(crate) fn derivative(field: Zp64, polynomial: &[u64]) -> FieldPolynomial {
    let mut result = polynomial
        .iter()
        .enumerate()
        .skip(1)
        .map(|(power, &coefficient)| field.mul(field.normalize(power as u64), coefficient))
        .collect();
    trim(&mut result);
    result
}

pub(crate) fn divide_remainder(
    field: Zp64,
    mut dividend: FieldPolynomial,
    divisor: &[u64],
) -> KernelResult<(FieldPolynomial, FieldPolynomial)> {
    if divisor.is_empty() {
        return Err(KernelError::Invariant("division by the zero polynomial"));
    }
    let mut quotient = zeroes(dividend.len().saturating_sub(divisor.len() - 1))?;
    reduce(field, &mut dividend, divisor, |i, coefficient| {
        quotient[i] = coefficient
    })?;
    trim(&mut quotient);
    Ok((quotient, dividend))
}

pub(crate) fn remainder(
    field: Zp64,
    mut dividend: FieldPolynomial,
    divisor: &[u64],
) -> Result<FieldPolynomial, symrs_core::Cancelled> {
    reduce(field, &mut dividend, divisor, |_, _| {})?;
    Ok(dividend)
}

fn reduce(
    field: Zp64,
    dividend: &mut FieldPolynomial,
    divisor: &[u64],
    mut record: impl FnMut(usize, u64),
) -> Result<(), symrs_core::Cancelled> {
    let (&leading, lower) = divisor.split_last().expect("nonempty field divisor");
    let inverse = inverse_nonzero(field, leading);
    trim(dividend);
    while dividend.len() >= divisor.len() {
        symrs_core::check_cancelled()?;
        let offset = dividend.len() - divisor.len();
        let scale = field.mul(dividend.pop().expect("nonempty dividend"), inverse);
        record(offset, scale);
        field.vec_fma_mod(&mut dividend[offset..], lower, field.neg(scale));
        trim(dividend);
    }
    Ok(())
}

fn inverse_nonzero(field: Zp64, value: u64) -> u64 {
    if value == 1 {
        1
    } else {
        field.inv(value).expect("nonzero field divisor")
    }
}

pub(crate) fn gcd(
    field: Zp64,
    left: &[u64],
    right: &[u64],
) -> Result<FieldPolynomial, symrs_core::Cancelled> {
    gcd_owned(field, left.to_vec(), right.to_vec())
}

pub(crate) fn gcd_owned(
    field: Zp64,
    mut a: FieldPolynomial,
    mut b: FieldPolynomial,
) -> Result<FieldPolynomial, symrs_core::Cancelled> {
    trim(&mut a);
    trim(&mut b);
    while !b.is_empty() {
        if b.len() == 1 {
            b[0] = 1;
            return Ok(b);
        }
        reduce(field, &mut a, &b, |_, _| {})?;
        std::mem::swap(&mut a, &mut b);
    }
    if let Some(&leading) = a.last() {
        let inverse = inverse_nonzero(field, leading);
        field.vec_mul_scalar_mod(&mut a, inverse);
    }
    Ok(a)
}

pub(crate) fn inverse_mod(
    field: Zp64,
    polynomial: &[u64],
    modulus: &[u64],
) -> KernelResult<Option<FieldPolynomial>> {
    let mut a = modulus.to_vec();
    let mut b = remainder(field, polynomial.to_vec(), modulus)?;
    let (mut previous, mut current) = (Vec::new(), vec![1]);
    while b.len() > 1 {
        symrs_core::check_cancelled()?;
        let (quotient, next) = divide_remainder(field, a, &b)?;
        (a, b) = (b, next);
        let product = multiply(field, &quotient, &current)?;
        let next = subtract(field, &previous, &product);
        (previous, current) = (current, next);
    }
    let Some(&constant) = b.first() else {
        return Ok(None);
    };
    let inverse = inverse_nonzero(field, constant);
    field.vec_mul_scalar_mod(&mut current, inverse);
    Ok(Some(remainder(field, current, modulus)?))
}

pub(super) fn zeroes<T: Default + Clone>(len: usize) -> KernelResult<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| KernelError::Allocation)?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

pub(crate) fn multiply(field: Zp64, left: &[u64], right: &[u64]) -> KernelResult<FieldPolynomial> {
    if left.is_empty() || right.is_empty() {
        return Ok(Vec::new());
    }
    let mut product = zeroes(left.len() + right.len() - 1)?;
    accumulate(field, &mut product, left, right)?;
    trim(&mut product);
    Ok(product)
}

pub(super) fn accumulate(
    field: Zp64,
    product: &mut [u64],
    left: &[u64],
    right: &[u64],
) -> KernelResult<()> {
    let p = field.characteristic();
    let lazy = field.products_fit_word(left.len().min(right.len()));
    if !lazy && p <= u64::from(u32::MAX) {
        let wide = word_product(left, right, product.len())?;
        for (x, y) in product.iter_mut().zip(wide) {
            *x = field.add(*x, (y % u128::from(p)) as u64);
        }
        return Ok(());
    }
    for (offset, &a) in left.iter().enumerate().filter(|&(_, a)| *a != 0) {
        symrs_core::check_cancelled()?;
        let width = right.len().min(product.len() - offset);
        let row = &mut product[offset..offset + width];
        if lazy {
            field.vec_accumulate_word(row, &right[..width], a);
        } else {
            field.vec_fma_mod(row, &right[..width], a);
        }
    }
    if lazy {
        for x in product {
            *x = field.normalize(*x);
        }
    }
    Ok(())
}

pub(crate) fn multiply_mod(
    field: Zp64,
    left: &[u64],
    right: &[u64],
    modulus: &[u64],
) -> KernelResult<FieldPolynomial> {
    let p = field.characteristic();
    if p <= u64::from(u32::MAX) && modulus.last() == Some(&1) {
        let len = (left.len() + right.len()).saturating_sub(1);
        return word_remainder(word_product(left, right, len)?, modulus, p);
    }
    Ok(remainder(field, multiply(field, left, right)?, modulus)?)
}

/// Digits are little-endian; leading zero words are ignored.
pub(crate) fn pow_mod(
    field: Zp64,
    base: &[u64],
    modulus: &[u64],
    mut exponent: impl DoubleEndedIterator<Item = u64>,
) -> KernelResult<FieldPolynomial> {
    symrs_core::check_cancelled()?;
    let Some(high) = exponent.rfind(|&word| word != 0) else {
        return Ok(vec![1]);
    };
    let base = remainder(field, base.to_vec(), modulus)?;
    let mut result = base.clone();
    let bits = std::iter::once((high, high.ilog2()))
        .chain(exponent.rev().map(|word| (word, u64::BITS)))
        .flat_map(|(word, width)| (0..width).rev().map(move |bit| word >> bit & 1 != 0));
    for multiply in bits {
        symrs_core::check_cancelled()?;
        result = square_mod(field, &result, modulus)?;
        if multiply {
            result = multiply_mod(field, &result, &base, modulus)?;
        }
    }
    Ok(result)
}

fn word_product(left: &[u64], right: &[u64], len: usize) -> KernelResult<Vec<u128>> {
    if left.is_empty() || right.is_empty() {
        return Ok(Vec::new());
    }
    // Each product fits u64; a coefficient sums at most one term per input coefficient.
    let mut product = zeroes::<u128>(len)?;
    for (offset, &a) in left.iter().enumerate().filter(|&(_, a)| *a != 0) {
        symrs_core::check_cancelled()?;
        for (slot, &b) in product[offset..].iter_mut().zip(right) {
            *slot += u128::from(a * b);
        }
    }
    Ok(product)
}

fn word_square(base: &[u64]) -> KernelResult<Vec<u128>> {
    let Some((_, tail)) = base.split_first() else {
        return Ok(Vec::new());
    };
    let mut square = zeroes::<u128>(base.len() + tail.len())?;
    for (index, &a) in base.iter().enumerate().filter(|&(_, a)| *a != 0) {
        symrs_core::check_cancelled()?;
        let diagonal = 2 * index;
        square[diagonal] += u128::from(a * a);
        for (slot, &b) in square[diagonal + 1..].iter_mut().zip(&base[index + 1..]) {
            *slot += u128::from(a * b) << 1;
        }
    }
    Ok(square)
}

fn word_remainder(
    mut dividend: Vec<u128>,
    modulus: &[u64],
    p: u64,
) -> KernelResult<FieldPolynomial> {
    let lower = &modulus[..modulus.len() - 1];
    while dividend.len() >= modulus.len() {
        symrs_core::check_cancelled()?;
        // The divisor is monic. Finalize only its leading cancellation; each
        // lower coefficient accumulates at most one word product per cancelled term.
        let leading = (dividend.pop().unwrap() % u128::from(p)) as u64;
        if leading != 0 {
            let scale = p - leading;
            let offset = dividend.len() - lower.len();
            for (slot, &coefficient) in dividend[offset..].iter_mut().zip(lower) {
                *slot += u128::from(scale * coefficient);
            }
        }
    }
    word_coefficients(dividend, p)
}

pub(crate) fn word_coefficients(accumulated: Vec<u128>, p: u64) -> KernelResult<FieldPolynomial> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(accumulated.len())
        .map_err(|_| KernelError::Allocation)?;
    result.extend(
        accumulated
            .into_iter()
            .map(|value| (value % u128::from(p)) as u64),
    );
    trim(&mut result);
    Ok(result)
}

pub(crate) fn square_mod(
    field: Zp64,
    base: &[u64],
    modulus: &[u64],
) -> KernelResult<FieldPolynomial> {
    let p = field.characteristic();
    if p != 2 && p <= u64::from(u32::MAX) && modulus.last() == Some(&1) {
        return word_remainder(word_square(base)?, modulus, p);
    }
    let Some((_, tail)) = base.split_first() else {
        return Ok(Vec::new());
    };
    let mut square = zeroes(base.len() + tail.len())?;
    if p == 2 {
        for (slot, &coefficient) in square.iter_mut().step_by(2).zip(base) {
            *slot = coefficient;
        }
    } else {
        for (index, &a) in base.iter().enumerate().filter(|&(_, a)| *a != 0) {
            symrs_core::check_cancelled()?;
            let diagonal = 2 * index;
            square[diagonal] = field.add(square[diagonal], field.mul(a, a));
            let doubled = field.add(a, a);
            field.vec_fma_mod(
                &mut square[diagonal + 1..index + base.len()],
                &base[index + 1..],
                doubled,
            );
        }
    }
    Ok(remainder(field, square, modulus)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_leaves_match_cauchy_and_recover_exact_quotients() {
        for p in [
            2,
            65_537,
            998_244_353,
            (449 << 53) + 1,
            18_446_744_073_709_551_557,
        ] {
            let f = Zp64::new(p).unwrap();
            let mut seed = p;
            let mut dense = |n| {
                let mut row: Vec<_> = (0..n).map(|_| splitmix64(&mut seed) % p).collect();
                row.push(p - 1);
                row
            };
            let (left, right) = (dense(257), dense(185));
            let mut expected = vec![0; left.len() + right.len() - 1];
            for (i, &x) in left.iter().enumerate() {
                for (j, &y) in right.iter().enumerate() {
                    expected[i + j] = f.add(expected[i + j], f.mul(x, y));
                }
            }
            assert_eq!(multiply(f, &left, &right).unwrap(), expected);
            assert_eq!(
                divide_remainder(f, expected, &right).unwrap(),
                (left.clone(), Vec::new())
            );
            assert_eq!(
                square_mod(f, &left, &right).unwrap(),
                multiply_mod(f, &left, &left, &right).unwrap()
            );
        }
    }

    #[test]
    fn inverse_modulo_coprime_polynomial_is_exact() {
        let field = Zp64::new(5).unwrap();
        let polynomial = vec![1, 1];
        let modulus = vec![2, 0, 1];
        let inverse = inverse_mod(field, &polynomial, &modulus)
            .unwrap()
            .expect("coprime polynomials");
        assert_eq!(
            multiply_mod(field, &polynomial, &inverse, &modulus),
            Ok(vec![1])
        );
    }
}
