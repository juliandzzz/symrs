use num_traits::ToPrimitive;

pub(crate) type FieldPolynomial = Vec<u64>;

pub(crate) fn from_integer_coefficients(
    coefficients: &[num_bigint::BigInt],
    prime: u64,
) -> FieldPolynomial {
    let modulus = num_bigint::BigInt::from(prime);
    let mut result = coefficients
        .iter()
        .map(|coefficient| {
            let remainder = coefficient % &modulus;
            if remainder < num_bigint::BigInt::from(0) {
                (remainder + &modulus).to_u64().unwrap_or(0)
            } else {
                remainder.to_u64().unwrap_or(0)
            }
        })
        .collect::<Vec<_>>();
    trim(&mut result);
    result
}

pub(crate) fn trim(polynomial: &mut FieldPolynomial) {
    while polynomial
        .last()
        .is_some_and(|coefficient| *coefficient == 0)
    {
        polynomial.pop();
    }
}

fn degree(polynomial: &[u64]) -> Option<usize> {
    polynomial.len().checked_sub(1)
}

fn add_field(left: u64, right: u64, prime: u64) -> u64 {
    let sum = left + right;
    if sum >= prime { sum - prime } else { sum }
}

fn sub_field(left: u64, right: u64, prime: u64) -> u64 {
    if left >= right {
        left - right
    } else {
        prime - (right - left)
    }
}

fn mul_field(left: u64, right: u64, prime: u64) -> u64 {
    ((u128::from(left) * u128::from(right)) % u128::from(prime)) as u64
}

fn pow_field(mut base: u64, mut exponent: u64, prime: u64) -> u64 {
    let mut result = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = mul_field(result, base, prime);
        }
        base = mul_field(base, base, prime);
        exponent >>= 1;
    }
    result
}

pub(crate) fn subtract(left: &[u64], right: &[u64], prime: u64) -> FieldPolynomial {
    let mut result = vec![0; left.len().max(right.len())];
    for (index, coefficient) in result.iter_mut().enumerate() {
        *coefficient = sub_field(
            left.get(index).copied().unwrap_or(0),
            right.get(index).copied().unwrap_or(0),
            prime,
        );
    }
    trim(&mut result);
    result
}

pub(crate) fn multiply(left: &[u64], right: &[u64], prime: u64) -> FieldPolynomial {
    if left.is_empty() || right.is_empty() {
        return Vec::new();
    }
    let mut result = vec![0; left.len() + right.len() - 1];
    for (left_degree, left_coefficient) in left.iter().copied().enumerate() {
        for (right_degree, right_coefficient) in right.iter().copied().enumerate() {
            let product = mul_field(left_coefficient, right_coefficient, prime);
            let index = left_degree + right_degree;
            result[index] = add_field(result[index], product, prime);
        }
    }
    trim(&mut result);
    result
}

pub(crate) fn divide_remainder(
    dividend: &[u64],
    divisor: &[u64],
    prime: u64,
) -> Option<(FieldPolynomial, FieldPolynomial)> {
    if divisor.is_empty() {
        return None;
    }
    let mut remainder = dividend.to_vec();
    trim(&mut remainder);
    let divisor_degree = degree(divisor)?;
    let divisor_inverse = pow_field(*divisor.last()?, prime - 2, prime);
    let quotient_len = remainder
        .len()
        .saturating_sub(divisor.len())
        .saturating_add(1);
    let mut quotient = vec![0; quotient_len];
    while remainder.len() >= divisor.len() && !remainder.is_empty() {
        let shift = remainder.len() - divisor.len();
        let leading = mul_field(*remainder.last()?, divisor_inverse, prime);
        quotient[shift] = leading;
        for (index, coefficient) in divisor.iter().copied().enumerate() {
            let product = mul_field(leading, coefficient, prime);
            remainder[index + shift] = sub_field(remainder[index + shift], product, prime);
        }
        trim(&mut remainder);
    }
    trim(&mut quotient);
    debug_assert!(remainder.is_empty() || degree(&remainder).unwrap_or(0) < divisor_degree);
    Some((quotient, remainder))
}

pub(crate) fn remainder(dividend: &[u64], divisor: &[u64], prime: u64) -> Option<FieldPolynomial> {
    divide_remainder(dividend, divisor, prime).map(|(_, remainder)| remainder)
}

pub(crate) fn multiply_mod(
    left: &[u64],
    right: &[u64],
    modulus: &[u64],
    prime: u64,
) -> Option<FieldPolynomial> {
    remainder(&multiply(left, right, prime), modulus, prime)
}

fn pow_mod(
    base: &[u64],
    mut exponent: u64,
    modulus: &[u64],
    prime: u64,
) -> Option<FieldPolynomial> {
    let mut result = vec![1];
    let mut power = remainder(base, modulus, prime)?;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = multiply_mod(&result, &power, modulus, prime)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            power = multiply_mod(&power, &power, modulus, prime)?;
        }
    }
    Some(result)
}

pub(crate) fn derivative(polynomial: &[u64], prime: u64) -> FieldPolynomial {
    if polynomial.len() <= 1 {
        return Vec::new();
    }
    let mut result = Vec::with_capacity(polynomial.len() - 1);
    for (power, coefficient) in polynomial.iter().copied().enumerate().skip(1) {
        result.push(mul_field(coefficient, (power as u64) % prime, prime));
    }
    trim(&mut result);
    result
}

fn monic(polynomial: &[u64], prime: u64) -> Option<FieldPolynomial> {
    let leading = *polynomial.last()?;
    let inverse = pow_field(leading, prime - 2, prime);
    Some(
        polynomial
            .iter()
            .copied()
            .map(|coefficient| mul_field(coefficient, inverse, prime))
            .collect(),
    )
}

pub(crate) fn gcd(left: &[u64], right: &[u64], prime: u64) -> Option<FieldPolynomial> {
    let mut a = left.to_vec();
    let mut b = right.to_vec();
    trim(&mut a);
    trim(&mut b);
    while !b.is_empty() {
        let (_, remainder) = divide_remainder(&a, &b, prime)?;
        a = b;
        b = remainder;
    }
    if a.is_empty() {
        Some(a)
    } else {
        monic(&a, prime)
    }
}

pub(crate) fn inverse_mod(
    polynomial: &[u64],
    modulus: &[u64],
    prime: u64,
) -> Option<FieldPolynomial> {
    let mut old_remainder = modulus.to_vec();
    let mut remainder_poly = remainder(polynomial, modulus, prime)?;
    let mut old_coefficient = Vec::new();
    let mut coefficient = vec![1];
    while !remainder_poly.is_empty() {
        let (quotient, next_remainder) = divide_remainder(&old_remainder, &remainder_poly, prime)?;
        old_remainder = remainder_poly;
        remainder_poly = next_remainder;
        let next_coefficient = subtract(
            &old_coefficient,
            &multiply(&quotient, &coefficient, prime),
            prime,
        );
        old_coefficient = coefficient;
        coefficient = next_coefficient;
    }
    if old_remainder.len() != 1 {
        return None;
    }
    let inverse_constant = pow_field(old_remainder[0], prime - 2, prime);
    let inverse = old_coefficient
        .iter()
        .copied()
        .map(|value| mul_field(value, inverse_constant, prime))
        .collect::<Vec<_>>();
    remainder(&inverse, modulus, prime)
}

pub(crate) fn is_squarefree(polynomial: &[u64], prime: u64) -> Option<bool> {
    let derivative = derivative(polynomial, prime);
    if derivative.is_empty() {
        return Some(false);
    }
    Some(gcd(polynomial, &derivative, prime)?.len() == 1)
}

fn berlekamp_kernel(polynomial: &[u64], prime: u64) -> Option<Vec<FieldPolynomial>> {
    let degree = polynomial.len().checked_sub(1)?;
    let mut x = vec![0, 1];
    x = remainder(&x, polynomial, prime)?;
    let x_frobenius = pow_mod(&x, prime, polynomial, prime)?;
    let mut power = vec![1];
    let mut matrix = vec![vec![0; degree]; degree];
    for column in 0..degree {
        for (row, value) in power.iter().copied().enumerate().take(degree) {
            matrix[row][column] = value;
        }
        matrix[column][column] = sub_field(matrix[column][column], 1, prime);
        power = multiply_mod(&power, &x_frobenius, polynomial, prime)?;
    }

    let mut pivot_columns = Vec::new();
    let mut pivot_row = 0;
    for column in 0..degree {
        let Some(found_row) = (pivot_row..degree).find(|row| matrix[*row][column] != 0) else {
            continue;
        };
        matrix.swap(pivot_row, found_row);
        let inverse = pow_field(matrix[pivot_row][column], prime - 2, prime);
        for entry in &mut matrix[pivot_row] {
            *entry = mul_field(*entry, inverse, prime);
        }
        let normalized_row = matrix[pivot_row].clone();
        for (row, matrix_row) in matrix.iter_mut().enumerate() {
            if row == pivot_row {
                continue;
            }
            let scale = matrix_row[column];
            if scale == 0 {
                continue;
            }
            for (entry, pivot_entry) in matrix_row.iter_mut().zip(&normalized_row) {
                *entry = sub_field(*entry, mul_field(scale, *pivot_entry, prime), prime);
            }
        }
        pivot_columns.push(column);
        pivot_row += 1;
    }
    let free_columns = (0..degree)
        .filter(|column| !pivot_columns.contains(column))
        .collect::<Vec<_>>();
    let mut basis = Vec::with_capacity(free_columns.len());
    for free_column in free_columns {
        let mut vector = vec![0; degree];
        vector[free_column] = 1;
        for (row, pivot_column) in pivot_columns.iter().copied().enumerate() {
            vector[pivot_column] = sub_field(0, matrix[row][free_column], prime);
        }
        trim(&mut vector);
        basis.push(vector);
    }
    Some(basis)
}

pub(crate) fn factor_squarefree(
    polynomial: &[u64],
    prime: u64,
) -> Result<Option<Vec<FieldPolynomial>>, &'static str> {
    let Some(degree) = polynomial.len().checked_sub(1) else {
        return Err("zero polynomial supplied to finite-field factorization");
    };
    if polynomial.last() != Some(&1) {
        return Err("finite-field factorization requires a monic polynomial");
    }
    if !is_squarefree(polynomial, prime).ok_or("finite-field gcd failed")? {
        return Ok(None);
    }
    let basis =
        berlekamp_kernel(polynomial, prime).ok_or("Berlekamp kernel construction failed")?;
    let mut factors = vec![polynomial.to_vec()];
    for basis_polynomial in &basis {
        for value in 0..prime {
            let mut next_factors = Vec::with_capacity(factors.len() + 1);
            for factor in factors {
                if factor.len() <= 2 {
                    next_factors.push(factor);
                    continue;
                }
                let mut shifted = basis_polynomial.clone();
                if shifted.is_empty() {
                    shifted.push(0);
                }
                shifted[0] = sub_field(shifted.first().copied().unwrap_or(0), value, prime);
                trim(&mut shifted);
                let common = gcd(&factor, &shifted, prime)
                    .ok_or("finite-field gcd failed while splitting")?;
                if common.len() <= 1 || common.len() >= factor.len() {
                    next_factors.push(factor);
                    continue;
                }
                let (quotient, remainder) = divide_remainder(&factor, &common, prime)
                    .ok_or("finite-field division failed while splitting")?;
                if !remainder.is_empty() {
                    return Err("Berlekamp split did not divide its component");
                }
                let common = monic(&common, prime).ok_or("zero Berlekamp factor")?;
                let quotient = monic(&quotient, prime).ok_or("zero Berlekamp cofactor")?;
                next_factors.push(common);
                next_factors.push(quotient);
            }
            factors = next_factors;
        }
    }
    factors.sort_by(|left, right| left.len().cmp(&right.len()).then_with(|| left.cmp(right)));
    if factors.len() != basis.len() {
        return Err("Berlekamp factor count does not match kernel dimension");
    }
    let product = factors
        .iter()
        .fold(vec![1], |product, factor| multiply(&product, factor, prime));
    if product != polynomial {
        return Err("finite-field factors failed exact product verification");
    }
    debug_assert!(factors.iter().all(|factor| factor.len() > 1));
    debug_assert_eq!(
        factors.iter().map(|factor| factor.len() - 1).sum::<usize>(),
        degree
    );
    Ok(Some(factors))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn berlekamp_factors_squarefree_polynomial_over_small_field() {
        // (x^2 + 1)(x^2 + x + 2) over F_3.
        let polynomial = vec![2, 1, 0, 1, 1];
        let factors = factor_squarefree(&polynomial, 3)
            .expect("finite-field operations")
            .expect("squarefree input");
        assert_eq!(factors, vec![vec![1, 0, 1], vec![2, 1, 1]]);
        assert_eq!(
            factors
                .iter()
                .fold(vec![1], |product, factor| multiply(&product, factor, 3)),
            polynomial
        );
    }

    #[test]
    fn inseparable_and_repeated_images_are_rejected_as_unlucky() {
        assert_eq!(is_squarefree(&[1, 0, 1], 2), Some(false));
        assert_eq!(factor_squarefree(&[1, 0, 1], 2), Ok(None));
    }

    #[test]
    fn inverse_modulo_coprime_polynomial_is_exact() {
        let prime = 5;
        let polynomial = vec![1, 1];
        let modulus = vec![2, 0, 1];
        let inverse = inverse_mod(&polynomial, &modulus, prime).expect("coprime polynomials");
        assert_eq!(
            multiply_mod(&polynomial, &inverse, &modulus, prime),
            Some(vec![1])
        );
    }
}
