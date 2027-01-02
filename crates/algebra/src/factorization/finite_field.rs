//! Prime-field factorization combines polynomial arithmetic with residue PLUQ.
//! Neither the arithmetic nor the matrix backend depends on the splitter.

use crate::linear::{dense_modular, exact_field::FieldError, normal_forms::DenseMatrix};
use crate::modular::ff_kernel::{
    FieldPolynomial, KernelError, KernelResult, derivative, divide_remainder, gcd, multiply,
    multiply_mod, pow_mod, remainder, splitmix64, subtract, trim,
};
use crate::{FiniteFieldError, FiniteFieldPolynomial, MAX_SQUAREFREE_FACTOR_DEGREE, Zp64};

/// Distinct roots in `field`, sorted by canonical residue.
/// `coefficients[i]` is the coefficient of `x^i`, reduced modulo the characteristic.
///
/// # Errors
/// Returns [`FiniteFieldError::ZeroPolynomial`] if all coefficients vanish.
/// Propagates cancellation and failures of the polynomial arithmetic kernel.
pub fn prime_field_roots(field: Zp64, coefficients: &[u64]) -> Result<Vec<u64>, FiniteFieldError> {
    symrs_core::check_cancelled()?;
    let mut polynomial = Vec::new();
    polynomial
        .try_reserve_exact(coefficients.len())
        .map_err(|_| FiniteFieldError::AllocationFailed)?;
    polynomial.extend(coefficients.iter().map(|&c| field.normalize(c)));
    trim(&mut polynomial);
    let leading = *polynomial.last().ok_or(FiniteFieldError::ZeroPolynomial)?;
    if leading != 1 {
        field.vec_mul_scalar_mod(
            &mut polynomial,
            field.inv(leading).expect("nonzero leading coefficient"),
        );
    }
    match polynomial.as_slice() {
        [_] => return Ok(Vec::new()),
        [c, _] => return Ok(vec![field.neg(*c)]),
        _ => {}
    }

    // x^p - x contains each linear factor once, even for inseparable inputs.
    let p = field.characteristic();
    let x = [0, 1];
    let frobenius = pow_mod(field, &x, &polynomial, std::iter::once(p))?;
    let linear =
        crate::modular::half_gcd::gcd(field, &polynomial, &subtract(field, &frobenius, &x))?;
    match linear.as_slice() {
        [_] => return Ok(Vec::new()),
        [c, _] => return Ok(vec![field.neg(*c)]),
        _ if p == 2 => return Ok(vec![0, 1]),
        _ => {}
    }

    let mut roots = Vec::with_capacity(linear.len() - 1);
    let mut pending = vec![linear];
    let mut seed = 0;
    while let Some(block) = pending.pop() {
        symrs_core::check_cancelled()?;
        if block.len() == 2 {
            roots.push(field.neg(block[0]));
            continue;
        }
        // Distinct translates of the nonzero squares differ in a prime field.
        // SplitMix permutes the words, so some shift separates any pair.
        let mut factors = vec![block];
        while factors.len() == 1 {
            let shift = field.normalize(splitmix64(&mut seed));
            let character = pow_mod(
                field,
                &[shift, 1],
                &factors[0],
                std::iter::once((p - 1) / 2),
            )?;
            split_components(&mut factors, &subtract(field, &character, &[1]), field)?;
        }
        pending.extend(factors);
    }
    roots.sort_unstable();
    Ok(roots)
}

/// A nonzero univariate factorization: a unit times powers of distinct monic irreducibles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteFieldFactorization {
    unit: u64,
    factors: Vec<(FiniteFieldPolynomial, usize)>,
}

impl FiniteFieldFactorization {
    /// The nonzero leading coefficient of the input.
    pub fn unit(&self) -> u64 {
        self.unit
    }

    /// Monic irreducible factors and positive multiplicities.
    pub fn factors(&self) -> &[(FiniteFieldPolynomial, usize)] {
        &self.factors
    }
}

impl FiniteFieldPolynomial {
    /// Factors a nonzero polynomial over its prime field, including multiplicities.
    ///
    /// # Errors
    /// Returns `ZeroPolynomial` for zero and the same resource errors as
    /// [`Self::factor_squarefree_monic`] for nonconstant inputs.
    pub fn factor(&self) -> Result<FiniteFieldFactorization, FiniteFieldError> {
        symrs_core::check_cancelled()?;
        let unit = self
            .leading_coefficient()
            .ok_or(FiniteFieldError::ZeroPolynomial)?;
        let mut factors = Vec::new();
        if self.coefficients().len() > 1 {
            let monic = self.clone().into_monic()?;
            monic.factor_monic(1, &mut factors)?;
            factors.sort_unstable_by(|(a, _), (b, _)| {
                a.coefficients()
                    .len()
                    .cmp(&b.coefficients().len())
                    .then_with(|| a.coefficients().cmp(b.coefficients()))
            });
        }
        Ok(FiniteFieldFactorization { unit, factors })
    }

    /// Factors a monic square-free polynomial by Berlekamp splitting through p = 31
    /// and bounded Cantor–Zassenhaus splitting for larger characteristics.
    ///
    /// A non-square-free polynomial returns Ok(None), allowing callers to run
    /// square-free decomposition separately. A constant one returns Some with
    /// an empty factor list. Factors are monic, irreducible, and sorted by degree
    /// then ascending coefficient vector.
    ///
    /// # Errors
    ///
    /// Returns ZeroPolynomial for zero, NotMonic for nonmonic input,
    /// FactorizationDegreeLimit above MAX_SQUAREFREE_FACTOR_DEGREE, or
    /// FactorizationSplitLimit when the split budget is exhausted.
    /// InvariantViolation reports a failed exact-kernel invariant.
    pub fn factor_squarefree_monic(&self) -> Result<Option<Vec<Self>>, FiniteFieldError> {
        symrs_core::check_cancelled()?;
        if self.is_zero() {
            return Err(FiniteFieldError::ZeroPolynomial);
        }
        if self.leading_coefficient() != Some(1) {
            return Err(FiniteFieldError::NotMonic);
        }
        let degree = self.degree().unwrap_or(0);
        if degree == 0 {
            return Ok(Some(Vec::new()));
        }
        Self::check_factorization_degree(degree)?;
        let Some(factors) = factor_squarefree(self.coefficients(), self.field().residues())? else {
            return Ok(None);
        };
        let factors = factors
            .into_iter()
            .map(|factor| Self::from_canonical(self.field(), factor))
            .collect();
        Ok(Some(factors))
    }

    fn factor_monic(
        &self,
        multiplicity_scale: usize,
        factors: &mut Vec<(Self, usize)>,
    ) -> Result<(), FiniteFieldError> {
        let mut repeated = self.gcd(&self.derivative())?;
        let mut square_free = self.factorization_quotient(&repeated)?;
        let mut multiplicity = 1;
        while square_free.coefficients().len() > 1 {
            symrs_core::check_cancelled()?;
            let overlap = square_free.gcd(&repeated)?;
            let component = square_free.factorization_quotient(&overlap)?;
            let atoms = component.factor_squarefree_monic()?.ok_or(
                FiniteFieldError::InvariantViolation(
                    "square-free component contains a repeated factor",
                ),
            )?;
            factors.extend(
                atoms
                    .into_iter()
                    .map(|factor| (factor, multiplicity * multiplicity_scale)),
            );
            repeated = repeated.factorization_quotient(&overlap)?;
            square_free = overlap;
            multiplicity += 1;
        }
        if repeated.coefficients().len() > 1 {
            // The residual has zero derivative, hence is a p-th power over F_p.
            let characteristic = self.field().characteristic() as usize;
            debug_assert!(repeated.derivative().is_zero());
            let root = Self::from_canonical(
                self.field(),
                repeated
                    .coefficients()
                    .iter()
                    .copied()
                    .step_by(characteristic)
                    .collect(),
            );
            root.factor_monic(multiplicity_scale * characteristic, factors)?;
        }
        Ok(())
    }

    fn factorization_quotient(&self, divisor: &Self) -> Result<Self, FiniteFieldError> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        if !remainder.is_zero() {
            return Err(FiniteFieldError::InvariantViolation(
                "factorization quotient is not exact",
            ));
        }
        Ok(quotient)
    }

    pub(crate) fn check_factorization_degree(degree: usize) -> Result<(), FiniteFieldError> {
        if degree > MAX_SQUAREFREE_FACTOR_DEGREE {
            return Err(FiniteFieldError::FactorizationDegreeLimit {
                max_degree: MAX_SQUAREFREE_FACTOR_DEGREE,
            });
        }
        Ok(())
    }
}

fn is_squarefree(polynomial: &[u64], field: Zp64) -> KernelResult<bool> {
    let derivative = derivative(field, polynomial);
    if derivative.is_empty() {
        return Ok(false);
    }
    Ok(gcd(field, polynomial, &derivative)?.len() == 1)
}

fn berlekamp_kernel(polynomial: &[u64], field: Zp64) -> KernelResult<Vec<FieldPolynomial>> {
    let degree = polynomial.len() - 1;
    let x = remainder(field, vec![0, 1], polynomial)?;
    let x_frobenius = pow_mod(
        field,
        &x,
        polynomial,
        std::iter::once(field.characteristic()),
    )?;
    let mut power = vec![1];

    let size = degree.checked_mul(degree).ok_or(KernelError::Allocation)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(size)
        .map_err(|_| KernelError::Allocation)?;
    entries.resize(size, 0);
    let mut matrix =
        DenseMatrix::new(degree, degree, entries).map_err(|_| KernelError::Allocation)?;
    for column in 0..degree {
        symrs_core::check_cancelled()?;
        for (row, value) in power.iter().copied().enumerate().take(degree) {
            matrix[(row, column)] = value;
        }
        matrix[(column, column)] = field.sub(matrix[(column, column)], 1);
        power = multiply_mod(field, &power, &x_frobenius, polynomial)?;
    }

    let mut basis =
        dense_modular::nullspace_mod_p_residues(&matrix, field).map_err(|error| match error {
            FieldError::Cancelled(e) => KernelError::Cancelled(e),
            FieldError::Shape(_) => KernelError::Allocation,
            FieldError::NonUnit => KernelError::Invariant("noninvertible prime-field pivot"),
            FieldError::Arithmetic(never) => match never {},
        })?;
    for vector in &mut basis {
        symrs_core::check_cancelled()?;
        trim(vector);
    }
    Ok(basis)
}

pub(crate) fn factor_squarefree(
    polynomial: &[u64],
    field: Zp64,
) -> KernelResult<Option<Vec<FieldPolynomial>>> {
    use KernelError::Invariant;
    const MAX_CANTOR_ZASSENHAUS_TRIALS: usize = 4_096;
    symrs_core::check_cancelled()?;

    let Some(degree) = polynomial.len().checked_sub(1) else {
        return Err(Invariant(
            "zero polynomial supplied to finite-field factorization",
        ));
    };
    if polynomial.last() != Some(&1) {
        return Err(Invariant(
            "finite-field factorization requires a monic polynomial",
        ));
    }
    if !is_squarefree(polynomial, field)? {
        return Ok(None);
    }
    let basis = berlekamp_kernel(polynomial, field)?;
    let mut factors = vec![polynomial.to_vec()];
    let prime = field.characteristic();
    if prime <= 31 {
        for vector in basis.iter().filter(|v| v.len() > 1) {
            for value in 0..prime {
                symrs_core::check_cancelled()?;
                if factors.len() == basis.len() {
                    break;
                }
                split_components(&mut factors, &subtract(field, vector, &[value]), field)?;
            }
        }
    } else if basis.len() > 1 {
        cantor_zassenhaus(
            polynomial,
            field,
            &basis,
            &mut factors,
            MAX_CANTOR_ZASSENHAUS_TRIALS,
        )?;
    }
    if factors.len() != basis.len() {
        return Err(Invariant(
            "factor count does not match the Frobenius kernel dimension",
        ));
    }
    factors.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    let product = factors
        .iter()
        .try_fold(vec![1], |product, factor| multiply(field, &product, factor))?;
    if product != polynomial {
        return Err(Invariant(
            "finite-field factors failed exact product verification",
        ));
    }
    debug_assert!(factors.iter().all(|factor| factor.len() > 1));
    debug_assert_eq!(
        factors.iter().map(|factor| factor.len() - 1).sum::<usize>(),
        degree
    );
    Ok(Some(factors))
}

fn cantor_zassenhaus(
    polynomial: &[u64],
    field: Zp64,
    basis: &[FieldPolynomial],
    factors: &mut Vec<FieldPolynomial>,
    max_trials: usize,
) -> KernelResult<()> {
    // A Frobenius-fixed sample is a scalar in F_p on each irreducible component.
    // Thus (p - 1)/2 separates quadratic characters even for mixed degrees.
    let mut seed = 0;
    let prime = field.characteristic();
    let mut sample = vec![0; polynomial.len() - 1];
    for _ in 0..max_trials {
        symrs_core::check_cancelled()?;
        sample.fill(0);
        for vector in basis {
            let weight = splitmix64(&mut seed) % prime;
            for (slot, &coefficient) in sample.iter_mut().zip(vector) {
                *slot = field.add(*slot, field.mul(weight, coefficient));
            }
        }
        let character = pow_mod(field, &sample, polynomial, std::iter::once((prime - 1) / 2))?;
        split_components(factors, &subtract(field, &character, &[1]), field)?;
        if factors.len() == basis.len() {
            return Ok(());
        }
    }
    Err(KernelError::SplitLimit { max_trials })
}

fn split_components(
    factors: &mut Vec<FieldPolynomial>,
    separator: &[u64],
    field: Zp64,
) -> KernelResult<()> {
    use KernelError::Invariant;

    for index in 0..factors.len() {
        symrs_core::check_cancelled()?;
        let factor = &factors[index];
        if factor.len() <= 2 {
            continue;
        }
        let common = gcd(field, factor, separator)?;
        if common.len() <= 1 || common.len() == factor.len() {
            continue;
        }
        let (quotient, remainder) = divide_remainder(field, factor.clone(), &common)?;
        if !remainder.is_empty() {
            return Err(Invariant("finite-field split did not divide its component"));
        }
        factors[index] = quotient;
        factors.push(common);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomial_roots_discard_nonlinear_factors_and_multiplicities_at_full_width() {
        let p = 18_446_744_073_709_551_557;
        let field = Zp64::new(p).unwrap();
        // 2 is a nonsquare since p = 5 mod 8.
        let mut polynomial = vec![p - 2, 0, 1];
        let expected = (0..96).map(|i| (p - 1) / 96 * i).collect::<Vec<_>>();
        for &root in expected.iter().chain(&expected[..8]) {
            polynomial = multiply(field, &polynomial, &[field.neg(root), 1]).unwrap();
        }
        field.vec_mul_scalar_mod(&mut polynomial, p - 4);
        polynomial.push(p);
        assert_eq!(prime_field_roots(field, &polynomial).unwrap(), expected);
    }

    #[test]
    fn polynomial_roots_handle_frobenius_powers_constants_and_cancellation() {
        let f = Zp64::new(2).unwrap();
        assert_eq!(prime_field_roots(f, &[0, 0, 1, 0, 1]).unwrap(), [0, 1]);
        assert_eq!(prime_field_roots(f, &[1, 0, 1]).unwrap(), [1]);
        assert!(prime_field_roots(f, &[1, 1, 1]).unwrap().is_empty());
        assert!(prime_field_roots(f, &[1]).unwrap().is_empty());
        assert_eq!(
            prime_field_roots(f, &[2, 4]),
            Err(FiniteFieldError::ZeroPolynomial)
        );
        assert!(matches!(
            symrs_core::with_timeout(std::time::Duration::ZERO, || prime_field_roots(f, &[1, 1])),
            Err(FiniteFieldError::Cancelled(_))
        ));
    }

    #[test]
    fn full_width_coefficients_add_and_factor_without_wraparound() {
        let p = 18_446_744_073_709_551_557;
        let field = Zp64::new(p).unwrap();
        for a in [0, 1, p / 2, p - 2, p - 1] {
            for b in [0, 1, p / 2, p - 2, p - 1] {
                let reference = (u128::from(a) + u128::from(b)) % u128::from(p);
                assert_eq!(u128::from(field.add(a, b)), reference);
            }
        }
        let product = multiply(field, &[p - 2, 1], &[p - 1, 1]).unwrap();
        assert_eq!(product, [2, p - 3, 1]);
        assert_eq!(
            factor_squarefree(&product, field).unwrap(),
            Some(vec![vec![p - 2, 1], vec![p - 1, 1]])
        );
    }

    #[test]
    fn bounded_splits_never_return_partial_factorizations() {
        // A single binary split cannot separate all three roots of x^3 - x.
        let polynomial = [0, 100, 0, 1];
        let basis = berlekamp_kernel(&polynomial, Zp64::new(101).unwrap()).unwrap();
        let mut factors = vec![polynomial.to_vec()];
        assert_eq!(
            cantor_zassenhaus(
                &polynomial,
                Zp64::new(101).unwrap(),
                &basis,
                &mut factors,
                1
            ),
            Err(KernelError::SplitLimit { max_trials: 1 }),
        );
    }

    #[test]
    fn berlekamp_factors_squarefree_polynomial_over_small_field() {
        // (x^2 + 1)(x^2 + x + 2) over F_3.
        let polynomial = vec![2, 1, 0, 1, 1];
        let factors = factor_squarefree(&polynomial, Zp64::new(3).unwrap())
            .expect("finite-field operations")
            .expect("squarefree input");
        assert_eq!(factors, vec![vec![1, 0, 1], vec![2, 1, 1]]);
        assert_eq!(
            factors.iter().fold(vec![1], |product, factor| multiply(
                Zp64::new(3).unwrap(),
                &product,
                factor
            )
            .unwrap()),
            polynomial
        );
    }

    #[test]
    fn inseparable_and_repeated_images_are_rejected_as_unlucky() {
        assert_eq!(is_squarefree(&[1, 0, 1], Zp64::new(2).unwrap()), Ok(false));
        assert_eq!(
            factor_squarefree(&[1, 0, 1], Zp64::new(2).unwrap()),
            Ok(None)
        );
    }
}
