//! Wang specialization, leading coefficient assignment and exact recombination.

use num_bigint::BigInt;
use num_traits::{Signed, Zero};

use super::{
    Chart, Failure, LiftBudget, MultivariateFactorizationLimits,
    MultivariateFactorizationResource as Resource, RecombinationBudget, advance, fill_first,
    image_factors, image_product, is_unit, known_quotient, lift, recombine, square_free,
};
use crate::factorization::{
    FactorizationResource, PolynomialFactorization, factor_kronecker_image_with_limits,
    factor_univariate_polynomial_with_limits, factor_univariate_polynomial_with_primes,
};
use crate::modular::PrimePool;
use crate::polynomial::{CompactPoly, PackedMonomial, SmallInt};
use crate::{Polynomial, PolynomialError};

pub(super) fn factor_primitive(
    input: &CompactPoly,
    one: &CompactPoly,
    limits: MultivariateFactorizationLimits,
    primes: Option<&PrimePool>,
) -> Result<Vec<(CompactPoly, u32)>, Failure> {
    let mut engine = Engine {
        limits,
        primes,
        budget: RecombinationBudget {
            tried: 0,
            limit: limits.max_recombination_subsets,
        },
        work: LiftBudget::new(limits.max_lift_work),
        nodes: 0,
    };
    engine.decompose(input, one)
}

struct Engine<'a> {
    limits: MultivariateFactorizationLimits,
    primes: Option<&'a PrimePool>,
    budget: RecombinationBudget,
    work: LiftBudget,
    nodes: usize,
}

impl Engine<'_> {
    fn decompose(
        &mut self,
        input: &CompactPoly,
        one: &CompactPoly,
    ) -> Result<Vec<(CompactPoly, u32)>, Failure> {
        let components = square_free(input, one, |a, b| self.gcd(a, b))?;
        let mut factors = Vec::new();
        for (component, multiplicity) in components {
            for factor in self.split(component, one)? {
                factors.push((factor, multiplicity));
            }
        }
        Ok(factors)
    }

    fn split(
        &mut self,
        input: CompactPoly,
        one: &CompactPoly,
    ) -> Result<Vec<CompactPoly>, Failure> {
        symrs_core::check_cancelled()?;
        let limit = self.limits.univariate.max_factorization_nodes;
        if self.nodes >= limit {
            return Err(Failure::limit(
                Resource::Univariate(FactorizationResource::FactorizationNodes),
                limit,
            ));
        }
        self.nodes += 1;
        let expanded = input.to_polynomial();
        let mut chart = Chart::new(&expanded);
        if self.primes.is_none() {
            chart = chart.minimize_three_variable_degree(&expanded);
        }
        // A single active variable needs no substitution. On tiny charts,
        // one small image avoids setting up a specialization and a lift.
        let limit = self.limits.max_image_degree;
        // A chart too large for the requested image budget can still use Wang.
        if chart.order.len() == 1 || chart.check_degree(&expanded, limit.min(32)).is_ok() {
            let image = chart.encode(&expanded, limit)?;
            let factored = self.factor_image(&image, true)?;
            return recombine(
                input,
                &chart,
                expanded.variables(),
                factored,
                &mut self.budget,
            );
        }
        split_primitive(self, input, one, &chart.degrees)
    }

    fn gcd(&self, a: &CompactPoly, b: &CompactPoly) -> Result<CompactPoly, PolynomialError> {
        match self.primes {
            Some(primes) => a.gcd_zp64_with_primes(b, primes),
            None => a.gcd_zp64(b),
        }
    }

    fn factor_image(
        &self,
        image: &Polynomial,
        kronecker: bool,
    ) -> Result<PolynomialFactorization, Failure> {
        let limits = self.limits.image_limits();
        let outcome = match self.primes {
            Some(primes) => factor_univariate_polynomial_with_primes(image, limits, primes),
            None if kronecker => factor_kronecker_image_with_limits(image, limits),
            None => factor_univariate_polynomial_with_limits(image, limits),
        };
        image_factors(outcome?)
    }
}

fn split_primitive(
    engine: &mut Engine<'_>,
    input: CompactPoly,
    one: &CompactPoly,
    degrees: &[u32],
) -> Result<Vec<CompactPoly>, Failure> {
    let main = main_variable(&input, degrees)?;
    let degree = degrees[main];
    let (content, primitive) = separate_content(engine, input, main, degree, one)?;
    let mut factors = if is_unit(&content, one) {
        Vec::new()
    } else {
        // Content divides a square-free component and has one fewer variable.
        engine.split(content, one)?
    };
    if degree == 1 {
        factors.push(primitive);
        return Ok(factors);
    }
    let leading = primitive.coefficient_in(main, degree);
    let image = specialize(engine, &primitive, main, degree, &leading, one)?;
    if image.atoms.len() == 1 {
        // Every nonunit divisor of a primitive input has positive main
        // degree, preserved by a full-degree specialization.
        factors.push(primitive);
    } else {
        factors.extend(image.recombine(engine, &primitive, main, &leading)?);
    }
    Ok(factors)
}

fn main_variable(input: &CompactPoly, degrees: &[u32]) -> Result<usize, Failure> {
    (0..degrees.len())
        .filter(|&i| degrees[i] != 0)
        .min_by_key(|&i| {
            let leading = input.coefficient_in(i, degrees[i]);
            let height = leading
                .terms()
                .map(|(m, _)| m.total_degree())
                .max()
                .unwrap_or(0);
            (degrees[i], height, leading.term_count(), i)
        })
        .ok_or_else(|| Failure::invariant("constant square-free component"))
}

fn separate_content(
    engine: &Engine<'_>,
    input: CompactPoly,
    main: usize,
    degree: u32,
    one: &CompactPoly,
) -> Result<(CompactPoly, CompactPoly), Failure> {
    let mut content = input.coefficient_in(main, degree).primitive_part();
    for power in (0..degree).rev() {
        symrs_core::check_cancelled()?;
        if is_unit(&content, one) {
            return Ok((content, input));
        }
        let coefficient = input.coefficient_in(main, power);
        if !coefficient.is_zero() {
            content = engine.gcd(&content, &coefficient)?;
        }
    }
    let primitive = known_quotient(&input, &content)?;
    Ok((content, primitive))
}

struct Image {
    point: Vec<i64>,
    atoms: Vec<CompactPoly>,
    // The primitive part of each assigned LC. None means binary LC scaling.
    assigned: Option<Vec<CompactPoly>>,
}

fn specialize(
    engine: &mut Engine<'_>,
    input: &CompactPoly,
    main: usize,
    degree: u32,
    leading: &CompactPoly,
    one: &CompactPoly,
) -> Result<Image, Failure> {
    let mut fallback: Option<Image> = None;
    let mut leading_factors = None;
    let mut exhausted = None;
    let limit = engine.limits.max_evaluation_points;
    for attempt in 0..limit {
        symrs_core::check_cancelled()?;
        let point = evaluation_point(input.variables().len(), main, attempt);
        let value = evaluate(input, main, &point)?;
        if value
            .terms()
            .next()
            .is_none_or(|(m, _)| m.exponent(0) != degree)
        {
            continue;
        }
        let result = match engine.factor_image(&value.to_polynomial(), false) {
            Ok(result) => result,
            Err(Failure::Exhausted(bound)) => {
                exhausted = Some(bound);
                continue;
            }
            Err(other) => return Err(other),
        };
        if result.factors().iter().any(|f| f.multiplicity() != 1) {
            continue;
        }
        let atoms = result
            .factors()
            .iter()
            .map(|f| CompactPoly::from_polynomial(f.polynomial()).0)
            .collect();
        let mut image = Image {
            point,
            atoms,
            assigned: None,
        };
        if image.atoms.len() == 1 {
            return Ok(image);
        }
        let factors = if let Some(ref factors) = leading_factors {
            factors
        } else {
            let primitive = leading.primitive_part();
            leading_factors.insert(if is_unit(&primitive, one) {
                Vec::new()
            } else {
                engine.decompose(&primitive, one)?
            })
        };
        let exclude = leading.content().mul(&value.content());
        image.assigned = image.assign_leading(main, one, factors, &exclude)?;
        if image.assigned.is_some() {
            return Ok(image);
        }
        if fallback
            .as_ref()
            .is_none_or(|best| image.atoms.len() < best.atoms.len())
        {
            fallback = Some(image);
        }
    }
    fallback.ok_or_else(|| {
        exhausted.map_or_else(
            || Failure::limit(Resource::EvaluationPoints, limit),
            Failure::Exhausted,
        )
    })
}

fn evaluation_point(arity: usize, main: usize, attempt: usize) -> Vec<i64> {
    // Start at the origin, then vary coordinates independently to escape
    // diagonals in the discriminant locus. Deterministic across platforms.
    let mut state = (attempt as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let radius = (attempt as u64).min(i64::MAX as u64);
    (0..arity)
        .map(|i| {
            if i == main || attempt == 0 {
                return 0;
            }
            if attempt == 1 {
                return 1;
            }
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sample = if radius <= i32::MAX as u64 {
                state >> 32
            } else {
                state
            };
            (sample % (2 * radius + 1)).wrapping_sub(radius) as i64
        })
        .collect()
}

fn evaluate(input: &CompactPoly, main: usize, point: &[i64]) -> Result<CompactPoly, Failure> {
    let mut values = std::collections::BTreeMap::<u32, BigInt>::new();
    for (m, c) in input.terms() {
        let mut value = c.to_bigint();
        symrs_core::check_cancelled()?;
        for (i, power) in m.exponents().enumerate() {
            if i != main && power != 0 {
                if point[i] == 0 {
                    value = BigInt::zero();
                    break;
                }
                value *= BigInt::from(point[i]).pow(power);
            }
        }
        *values.entry(m.exponent(main)).or_default() += value;
    }
    let terms = values
        .into_iter()
        .rev()
        .filter(|(_, c)| !c.is_zero())
        .map(|(k, c)| (PackedMonomial::new(&[k]), SmallInt::from(c)))
        .collect();
    CompactPoly::from_sorted_terms(vec![input.variables()[main].clone()], terms)
        .ok_or_else(|| Failure::invariant("invalid specialization"))
}

impl Image {
    fn assign_leading(
        &self,
        main: usize,
        one: &CompactPoly,
        factors: &[(CompactPoly, u32)],
        exclude: &SmallInt,
    ) -> Result<Option<Vec<CompactPoly>>, Failure> {
        let mut assigned = vec![one.clone(); self.atoms.len()];
        let mut values = Vec::with_capacity(factors.len());
        for (factor, _) in factors {
            let value = evaluate(factor, main, &self.point)?;
            let Some(c) = value.leading_coefficient() else {
                return Ok(None);
            };
            values.push(SmallInt::from(c.to_bigint().abs()));
        }
        for (j, (factor, exponent)) in factors.iter().enumerate() {
            // Keep the entire private p-primary part of Delta_j(a), without
            // factoring integers. No other Delta, scalar or image content
            // can contribute any of these primes to a true divisor.
            let mut private = values[j].clone();
            for other in std::iter::once(exclude).chain(
                values
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| (i != j).then_some(v)),
            ) {
                loop {
                    let common = private.gcd(other);
                    if common.is_one() {
                        break;
                    }
                    private = private
                        .div_exact(&common)
                        .ok_or_else(|| Failure::invariant("nondividing integer gcd"))?;
                }
            }
            if private.is_one() {
                return Ok(None);
            }
            let mut left = *exponent;
            for (atom, lc) in self.atoms.iter().zip(&mut assigned) {
                let Some(mut value) = atom.leading_coefficient().cloned() else {
                    return Ok(None);
                };
                while let Some(quotient) = value.div_exact(&private) {
                    if left == 0 {
                        return Ok(None);
                    }
                    *lc = lc.mul(factor)?;
                    left -= 1;
                    value = quotient;
                }
                if !value.gcd(&private).is_one() {
                    return Ok(None);
                }
            }
            if left != 0 {
                return Ok(None);
            }
        }
        Ok(Some(assigned))
    }

    fn recombine(
        &self,
        engine: &mut Engine<'_>,
        input: &CompactPoly,
        main: usize,
        leading: &CompactPoly,
    ) -> Result<Vec<CompactPoly>, Failure> {
        let mut available = vec![1; self.atoms.len()];
        let mut factors = Vec::new();
        let mut remaining = input.clone();
        loop {
            let count = available.iter().sum::<u32>();
            let mut found = None;
            // Subsets in increasing size certify irreducibility of the first
            // exact divisor. A proper split has a side of size <= count/2.
            'subsets: for size in 1..=count / 2 {
                let mut selected = vec![0; available.len()];
                fill_first(&mut selected, &available, size);
                loop {
                    if size * 2 == count
                        && selected
                            .iter()
                            .zip(&available)
                            .find(|&(_, &a)| a != 0)
                            .is_some_and(|(&s, _)| s == 0)
                    {
                        break;
                    }
                    engine.budget.charge()?;
                    if let Some(candidate) =
                        self.candidate(engine, input, main, leading, &selected)?
                        && let Some(quotient) = remaining.div_exact(&candidate)?
                    {
                        found = Some((candidate, quotient, selected));
                        break 'subsets;
                    }
                    if !advance(&mut selected, &available) {
                        break;
                    }
                }
            }
            let Some((factor, quotient, selected)) = found else {
                factors.push(remaining);
                return Ok(factors);
            };
            factors.push(factor);
            remaining = quotient;
            for (a, s) in available.iter_mut().zip(selected) {
                *a -= s;
            }
        }
    }

    fn candidate(
        &self,
        engine: &mut Engine<'_>,
        input: &CompactPoly,
        main: usize,
        leading: &CompactPoly,
        selected: &[u32],
    ) -> Result<Option<CompactPoly>, Failure> {
        let complement: Vec<_> = selected.iter().map(|s| 1 - s).collect();
        let left = image_product(&self.atoms, selected)?;
        let right = image_product(&self.atoms, &complement)?;
        let (a, b) = if let Some(assigned) = &self.assigned {
            // Giving the entire integer content of lc(F) to the trial
            // divisor makes its lift integral even if F(a) gained content.
            let b = image_product(assigned, &complement)?.into_owned();
            (known_quotient(leading, &b)?, b)
        } else {
            // Two blocks: lift A*F with both leading coefficients A. The
            // true left lift is G*lc(F/G), primitive part G in the main axis.
            (leading.clone(), leading.clone())
        };
        let problem = lift::Problem {
            input,
            main,
            point: &self.point,
            images: [&left, &right],
            leading: [&a, &b],
            scaled: self.assigned.is_none(),
        };
        let Some(lifted) =
            problem.reconstruct(engine.limits.univariate, engine.primes, &mut engine.work)?
        else {
            return Ok(None);
        };
        let candidate = if self.assigned.is_some() {
            lifted.primitive_part()
        } else {
            let degree = lifted
                .terms()
                .map(|(m, _)| m.exponent(main))
                .max()
                .unwrap_or(0);
            if degree == 0 {
                return Ok(None);
            }
            let one = lifted.pow(0)?;
            separate_content(engine, lifted.primitive_part(), main, degree, &one)?.1
        };
        let check = evaluate(&candidate, main, &self.point)?.primitive_part();
        Ok((check == *left || check.neg() == *left).then_some(candidate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Symbol};

    fn compact(expr: Expr) -> CompactPoly {
        CompactPoly::from_polynomial(&Polynomial::from_expr(&expr).unwrap()).0
    }

    #[test]
    fn private_parts_allocate_repeated_leading_factors_despite_shared_primes() {
        let variables = ["x", "y", "z"].map(Symbol::new);
        let linear = |name, constant| {
            compact(Expr::add([Expr::symbol(name), Expr::integer(constant)]))
                .in_ring(&variables)
                .into_owned()
        };
        let d = linear("y", 6);
        let e = linear("z", 10);
        let one = d.pow(0).unwrap();
        // Shared 2 is irrelevant: the private parts 3 and 5 determine
        // the exponents in lc(u_1) = 6 and lc(u_2) = 60 independently.
        let image = Image {
            point: vec![0; 3],
            atoms: [6, 60]
                .map(|n| {
                    compact(Expr::add([
                        Expr::mul([Expr::integer(n), Expr::symbol("x")]),
                        Expr::integer(1),
                    ]))
                })
                .to_vec(),
            assigned: None,
        };
        let factors = [(d.clone(), 2), (e.clone(), 1)];
        let assigned = image
            .assign_leading(0, &one, &factors, &SmallInt::from(1))
            .unwrap()
            .unwrap();
        assert_eq!(assigned, [d.clone(), d.mul(&e).unwrap()]);
        // Image content divisible by 3 invalidates the first witness.
        assert!(matches!(
            image.assign_leading(0, &one, &factors, &SmallInt::from(3)),
            Ok(None)
        ));
    }
}
