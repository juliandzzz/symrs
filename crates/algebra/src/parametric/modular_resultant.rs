//! Collins evaluation/interpolation over prime fields with deterministic integer recovery.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use rayon::prelude::*;
use symrs_core::{ActiveCancellation, check_cancelled};

use super::{EliminationError, Monomial, Polynomial, PolynomialError};
use crate::Symbol;
use crate::modular::{
    CrtPrimeStep, Zp64, ff_kernel::trim, large_prime_fields, number_theory::integer_lcm,
};
use crate::polynomial::union_variables;

type Coefficients = BTreeMap<u32, Polynomial>;
type Result<T> = std::result::Result<T, EliminationError>;

/// A sparse coefficient ring can have a much smaller Sylvester determinant
/// than its dense parameter box. Select the representation before allocating.
pub(super) fn resultant(left: &Coefficients, right: &Coefficients) -> Result<Option<Polynomial>> {
    let variables = union_variables(
        &left.first_key_value().unwrap().1.variables,
        &right.first_key_value().unwrap().1.variables,
    );
    let f = IntegralInput::new(left, &variables)?;
    let g = IntegralInput::new(right, &variables)?;
    let Some(grid) = Grid::new(&f, &g) else {
        return Ok(None);
    };
    let values = grid.lift(&f, &g, large_prime_fields(usize::MAX))?;
    let denominator = f.denominator.pow(g.degree) * g.denominator.pow(f.degree);
    grid.reconstruct(variables, values, denominator).map(Some)
}

struct IntegralInput {
    terms: Vec<Term>,
    degree: u32,
    degrees: Vec<usize>,
    denominator: BigInt,
    norm_bits: u64,
}

struct Term {
    power: usize,
    parameters: Box<[usize]>,
    coefficient: BigInt,
}

impl IntegralInput {
    fn new(coefficients: &Coefficients, variables: &[Symbol]) -> Result<Self> {
        let (&degree, leading) = coefficients.last_key_value().unwrap();
        let positions: Vec<_> = leading
            .variables
            .iter()
            .map(|v| variables.binary_search(v).unwrap())
            .collect();
        let mut denominator = BigInt::one();
        for scalar in coefficients.values().flat_map(|p| p.terms.values()) {
            check_cancelled()?;
            if !scalar.denom().is_one() && scalar.denom() != &denominator {
                denominator = integer_lcm(&denominator, scalar.denom());
            }
        }
        let mut terms = Vec::new();
        let mut norm = BigInt::zero();
        let mut degrees = vec![0; variables.len()];
        for (&power, polynomial) in coefficients {
            for (monomial, scalar) in &polynomial.terms {
                check_cancelled()?;
                let coefficient = scalar.numer() * (&denominator / scalar.denom());
                norm += coefficient.abs();
                let mut parameters = vec![0; variables.len()].into_boxed_slice();
                for (&index, &exponent) in positions.iter().zip(&monomial.0) {
                    parameters[index] = exponent as usize;
                    degrees[index] = degrees[index].max(exponent as usize);
                }
                terms.push(Term {
                    power: power as usize,
                    parameters,
                    coefficient,
                });
            }
        }
        Ok(Self {
            terms,
            degree,
            degrees,
            denominator,
            norm_bits: norm.bits(),
        })
    }

    fn specialize(
        &self,
        image: &[u64],
        powers: &[Vec<u64>],
        field: Zp64,
        output: &mut Vec<u64>,
    ) -> Result<()> {
        output.clear();
        output.resize(self.degree as usize + 1, 0);
        for (i, (term, &coefficient)) in self.terms.iter().zip(image).enumerate() {
            if i.is_multiple_of(4096) {
                check_cancelled()?;
            }
            let value = powers
                .iter()
                .zip(&term.parameters)
                .fold(
                    coefficient,
                    |v, (axis, &e)| {
                        if e == 0 { v } else { field.mul(v, axis[e]) }
                    },
                );
            output[term.power] = field.add(output[term.power], value);
        }
        Ok(())
    }
}

struct Grid {
    axes: Vec<Axis>,
    size: usize,
}

struct Axis {
    stride: usize,
    length: usize,
    degree: usize,
}

impl Axis {
    fn coordinate(&self, index: usize) -> usize {
        index / self.stride % self.length
    }

    // Divided differences at consecutive integers, then Newton-to-monomial
    // conversion. Each pass transforms all lines of the tensor along this axis.
    fn interpolate(&self, values: &mut [u64], field: Zp64) -> Result<()> {
        let step = self.stride;
        for line in values.chunks_exact_mut(self.length * step) {
            for k in 1..self.length {
                check_cancelled()?;
                let inverse = field
                    .inv(k as u64)
                    .expect("grid shorter than characteristic");
                for i in (k * step..line.len()).rev() {
                    line[i] = field.mul(field.sub(line[i], line[i - step]), inverse);
                }
            }
            for k in (1..self.length - 1).rev() {
                check_cancelled()?;
                for i in k * step..line.len() - step {
                    line[i] = field.sub(line[i], field.mul(k as u64, line[i + step]));
                }
            }
        }
        Ok(())
    }
}

impl Grid {
    fn new(f: &IntegralInput, g: &IntegralInput) -> Option<Self> {
        let mut axes = Vec::new();
        let mut size = 1_usize;
        for (&df, &dg) in f.degrees.iter().zip(&g.degrees) {
            // Each determinant term selects deg(g) coefficients of f and deg(f) of g.
            let bound = df
                .checked_mul(g.degree as usize)?
                .checked_add(dg.checked_mul(f.degree as usize)?)?;
            let length = usize::try_from(u32::try_from(bound).ok()?)
                .ok()?
                .checked_add(1)?;
            axes.push(Axis {
                stride: size,
                length,
                degree: df.max(dg),
            });
            size = size.checked_mul(length)?;
        }
        let dimension = (f.degree as usize).checked_add(g.degree as usize)?;
        let sparse_work = dimension
            .saturating_pow(2)
            .saturating_mul(f.terms.len())
            .saturating_mul(g.terms.len());
        if size > sparse_work || size > crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<BigInt>() {
            return None;
        }
        Some(Self { axes, size })
    }

    fn reconstruct(
        &self,
        variables: Vec<Symbol>,
        values: Vec<BigInt>,
        denominator: BigInt,
    ) -> Result<Polynomial> {
        let mut terms = BTreeMap::new();
        for (index, value) in values.into_iter().enumerate() {
            check_cancelled()?;
            if !value.is_zero() {
                let powers = self
                    .axes
                    .iter()
                    .map(|axis| axis.coordinate(index) as u32)
                    .collect();
                terms.insert(
                    Monomial(powers),
                    BigRational::new(value, denominator.clone()),
                );
            }
        }
        Ok(Polynomial { variables, terms })
    }

    fn lift(
        &self,
        f: &IntegralInput,
        g: &IntegralInput,
        mut primes: impl Iterator<Item = Zp64>,
    ) -> Result<Vec<BigInt>> {
        // The determinant expansion is a subset of the products counted by
        // ||f||_1^deg(g) ||g||_1^deg(f). Once M > twice that bound, centered
        // CRT is unique, even for zero resultants and unlucky output degrees.
        let bound_bits = f
            .norm_bits
            .saturating_mul(u64::from(g.degree))
            .saturating_add(g.norm_bits.saturating_mul(u64::from(f.degree)));
        let width = self.worker_count(f, g, bound_bits)?;
        let mut residues = vec![BigInt::zero(); self.size];
        let mut modulus = BigInt::one();
        while modulus.bits() <= bound_bits + 1 {
            check_cancelled()?;
            let remaining = (bound_bits + 2 - modulus.bits()).div_ceil(62);
            let batch: Vec<_> = primes
                .by_ref()
                .take(width.min(remaining as usize))
                .collect();
            if batch.is_empty() {
                return Err(EliminationError::Invariant(
                    "exhausted resultant CRT primes",
                ));
            }
            let images = if batch.len() == 1 {
                vec![self.image(f, g, batch[0])?]
            } else {
                let active = ActiveCancellation::snapshot();
                batch
                    .par_iter()
                    .map(|&field| active.enter(|| self.image(f, g, field)))
                    .collect::<Result<Vec<_>>>()?
            };
            for (field, image) in batch.into_iter().zip(images) {
                let Some(values) = image else { continue };
                let step = CrtPrimeStep::new(&modulus, field).expect("distinct primes");
                for (value, input) in residues.iter_mut().zip(values) {
                    check_cancelled()?;
                    if input != 0 || !value.is_zero() {
                        *value = step.merge(value, input);
                    }
                }
                modulus = step.combined_modulus();
            }
        }
        let half = &modulus >> 1;
        for value in &mut residues {
            if *value > half {
                *value -= &modulus;
            }
        }
        Ok(residues)
    }

    fn worker_count(&self, f: &IntegralInput, g: &IntegralInput, bound_bits: u64) -> Result<usize> {
        let bytes = usize::try_from(bound_bits.div_ceil(8)).unwrap_or(usize::MAX);
        let crt_bytes = self
            .size
            .saturating_mul(bytes.saturating_add(size_of::<BigInt>()));
        let workspace = self
            .size
            .saturating_mul(2)
            .saturating_add(f.degree as usize)
            .saturating_add(g.degree as usize)
            .saturating_add(f.terms.len())
            .saturating_add(g.terms.len())
            .saturating_add(2)
            .saturating_mul(size_of::<u64>());
        let available = crate::MAX_DENSE_WORKSPACE_BYTES.saturating_sub(crt_bytes) / workspace;
        if available == 0 {
            return Err(
                PolynomialError::ResourceLimit("modular resultant workspace".into()).into(),
            );
        }
        Ok(if bound_bits <= 61 {
            1
        } else {
            available.min(rayon::current_num_threads())
        })
    }

    fn image(&self, f: &IntegralInput, g: &IntegralInput, field: Zp64) -> Result<Option<Vec<u64>>> {
        if self
            .axes
            .iter()
            .any(|axis| axis.length as u64 > field.characteristic())
        {
            return Ok(None);
        }
        let reduce = |input: &IntegralInput| -> Result<_> {
            let mut leading = false;
            let mut coefficients = Vec::with_capacity(input.terms.len());
            for term in &input.terms {
                check_cancelled()?;
                let value = field.reduce_bigint(&term.coefficient);
                leading |= term.power == input.degree as usize && value != 0;
                coefficients.push(value);
            }
            Ok(leading.then_some(coefficients))
        };
        let Some(left) = reduce(f)? else {
            return Ok(None);
        };
        let Some(right) = reduce(g)? else {
            return Ok(None);
        };
        let mut powers: Vec<_> = self
            .axes
            .iter()
            .map(|axis| vec![1; axis.degree + 1])
            .collect();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let mut values = Vec::with_capacity(self.size);
        for index in 0..self.size {
            check_cancelled()?;
            for (axis, table) in self.axes.iter().zip(&mut powers) {
                if index.is_multiple_of(axis.stride) {
                    let point = axis.coordinate(index) as u64;
                    for i in 1..table.len() {
                        table[i] = field.mul(table[i - 1], point);
                    }
                }
            }
            f.specialize(&left, &powers, field, &mut a)?;
            g.specialize(&right, &powers, field, &mut b)?;
            values.push(specialized_resultant(field, &mut a, &mut b)?);
        }
        for axis in &self.axes {
            axis.interpolate(&mut values, field)?;
        }
        Ok(Some(values))
    }
}

// Keep the generic degrees: at a degree drop, the missing leading terms
// contribute roots at infinity. Dropping both leading terms gives a common root.
fn specialized_resultant(field: Zp64, a: &mut Vec<u64>, b: &mut Vec<u64>) -> Result<u64> {
    let (m, n) = (a.len() - 1, b.len() - 1);
    trim(a);
    trim(b);
    if a.is_empty() || b.is_empty() || (a.len() <= m && b.len() <= n) {
        return Ok(0);
    }
    let mut result = if a.len() <= m {
        field.pow(
            if n % 2 == 1 { field.neg(b[n]) } else { b[n] },
            (m + 1 - a.len()) as u64,
        )
    } else if b.len() <= n {
        field.pow(a[m], (n + 1 - b.len()) as u64)
    } else {
        1
    };
    while b.len() > 1 {
        check_cancelled()?;
        let (m, n) = (a.len() - 1, b.len() - 1);
        if m % 2 == 1 && n % 2 == 1 {
            result = field.neg(result);
        }
        if m >= n {
            let leading = b[n];
            let inverse = field.inv(leading).expect("nonzero leading coefficient");
            for offset in (0..=m - n).rev() {
                if offset.is_multiple_of(1024) {
                    check_cancelled()?;
                }
                let quotient = field.mul(a[offset + n], inverse);
                if quotient != 0 {
                    for (value, &coefficient) in a[offset..offset + n].iter_mut().zip(&b[..n]) {
                        *value = field.sub(*value, field.mul(quotient, coefficient));
                    }
                }
            }
            a.truncate(n);
            trim(a);
            if a.is_empty() {
                return Ok(0);
            }
            result = field.mul(result, field.pow(leading, (m + 1 - a.len()) as u64));
        }
        std::mem::swap(a, b);
    }
    Ok(field.mul(result, field.pow(b[0], (a.len() - 1) as u64)))
}

#[cfg(test)]
mod tests {
    use super::super::{
        EliminationLimits, bareiss_determinant, compact_support, split_variable, sylvester_matrix,
    };
    use super::*;
    use crate::{Expr, PrimePool};

    #[test]
    fn sparse_input_avoids_expanding_a_large_parameter_box() {
        let z = Symbol::new("z");
        let a = Expr::pow(Expr::symbol("a"), 500_000).unwrap();
        let z2 = Expr::pow(Expr::symbol("z"), 2).unwrap();
        let f = Polynomial::from_expr(&Expr::add([
            Expr::mul([a.clone(), z2.clone()]),
            Expr::integer(1),
        ]))
        .unwrap();
        let g = Polynomial::from_expr(&Expr::add([z2, Expr::integer(-1)])).unwrap();
        let left = split_variable(&f, &z).unwrap();
        let right = split_variable(&g, &z).unwrap();
        assert_eq!(resultant(&left, &right).unwrap(), None);
        let expected = Expr::pow(Expr::add([a, Expr::integer(1)]), 2).unwrap();
        assert_eq!(
            super::super::resultant(&f, &g, &z).unwrap(),
            Polynomial::from_expr(&expected).unwrap()
        );
    }

    #[test]
    fn tensor_crt_agrees_with_bareiss_when_specialization_loses_degree() {
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let variable = Symbol::new("z");
        let polynomial = |e| Polynomial::from_expr(&e).unwrap();
        let f = polynomial(Expr::add([
            Expr::mul([
                Expr::integer(11),
                x.clone(),
                Expr::pow(z.clone(), 3).unwrap(),
            ]),
            Expr::mul([y.clone(), Expr::pow(z.clone(), 2).unwrap()]),
            Expr::rational(-2, 3).unwrap(),
        ]));
        let g = polynomial(Expr::add([
            Expr::mul([y.clone(), Expr::pow(z.clone(), 3).unwrap()]),
            Expr::mul([x.clone(), z.clone()]),
            Expr::integer(5),
        ]));
        // The leading terms vanish separately and jointly on the sampling grid.
        for (f, g) in [(&f, &g), (&g, &f), (&f, &f)] {
            let left = split_variable(f, &variable).unwrap();
            let right = split_variable(g, &variable).unwrap();
            let matrix = sylvester_matrix(&left, 3, &right, 3).unwrap();
            let expected = bareiss_determinant(&matrix, &EliminationLimits::default()).unwrap();
            let modular = resultant(&left, &right).unwrap().unwrap();
            assert_eq!(compact_support(modular), compact_support(expected));
        }
        let vars = [Symbol::new("x"), Symbol::new("y")];
        let left = IntegralInput::new(&split_variable(&f, &variable).unwrap(), &vars).unwrap();
        let right = IntegralInput::new(&split_variable(&g, &variable).unwrap(), &vars).unwrap();
        let grid = Grid::new(&left, &right).unwrap();
        let pool = PrimePool::new(&[2, 11, 13, 17, 19, 23, 29, 31, 37, 41]).unwrap();
        assert_eq!(
            grid.lift(&left, &right, pool.fields()).unwrap(),
            grid.lift(&left, &right, large_prime_fields(1)).unwrap()
        );
    }
}
