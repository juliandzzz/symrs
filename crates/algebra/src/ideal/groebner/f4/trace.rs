//! Replay uses the learned pair batches, symbolic columns, and target pivot positions.

use std::num::NonZeroU32;

use num_rational::BigRational;

use super::macaulay::{Echelon, Elimination, Pivot, SymbolicPreprocessing};
use super::sampling::Sampler;
use super::{
    Budget, Error, Field, Pair, Pairs, RationalField, RationalInput, Recipe, Row, minimal_indices,
    pair_rows, reduced, select,
};
use crate::groebner::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats,
    MonomialOrder, check_polynomial_bounds, collect_inputs, lifting::prime_batch, resource_error,
};
use crate::modular::large_prime_fields;
use crate::{PackedMonomial, Polynomial, PrimePool, Zp64};

impl GroebnerBasis {
    /// Compute reduced F4 bases over the fields of `primes`, in pool order.
    ///
    /// Each polynomial encodes canonical integer residues in `[0,p)`; interpret
    /// it over its paired field, not over the rationals. A prime dividing an
    /// input denominator has no image and is omitted. Vanishing leading terms
    /// and other changes of trace trigger independent computation, not omission.
    ///
    /// `seed` selects a reproducible stream. For independent uniform samples,
    /// `s` bounds the probability of needing a deterministic rank repair by
    /// `2/p^s` over the learning run. A fixed seed is not a randomness guarantee:
    /// exact row-space certificates are required regardless of `seed` and `s`.
    pub fn modular_images(
        generators: impl IntoIterator<Item = Polynomial>,
        order: MonomialOrder,
        limits: GroebnerLimits,
        primes: &PrimePool,
        seed: u64,
        s: NonZeroU32,
    ) -> Result<Vec<(Zp64, Vec<Polynomial>)>, GroebnerBasisError> {
        let (inputs, variables) = collect_inputs(generators, &limits)?;
        for input in &inputs {
            check_polynomial_bounds(input, &limits, &mut GroebnerStats::default())?;
        }
        let input = super::align_inputs(&inputs, &variables, order);
        let mut fields = primes.fields();
        let mut images = Vec::new();
        let mut append = |field, rows: Vec<Row<u64>>| {
            let polynomials = rows
                .into_iter()
                .map(|row| {
                    let terms = row
                        .terms
                        .into_iter()
                        .map(|(m, c)| (m, BigRational::from_integer(c.into())))
                        .collect();
                    Row::new(terms, row.sugar).into_polynomial(&variables)
                })
                .collect();
            images.push((field, polynomials));
        };
        let trace = loop {
            let Some(first) = fields.next() else {
                return Ok(images);
            };
            let Some(rows) = specialize(first, &input, limits)? else {
                continue;
            };
            let (trace, basis) =
                PrimeTrace::learn(first, rows, order, limits, Sampler::new(seed, s))
                    .map_err(invariant)?;
            append(first, basis);
            break trace;
        };
        loop {
            let batch = prime_batch(&mut fields, rayon::current_num_threads(), |field| {
                let Some(rows) = specialize(field, &input, limits)? else {
                    return Ok(None);
                };
                match trace.apply(field, rows, limits) {
                    Ok(image) => Ok(Some(image)),
                    Err(Error::Algebra(error)) => Err(error),
                    Err(Error::TraceMismatch) => {
                        let rows = specialize(field, &input, limits)?.expect("defined image");
                        let (_, image) =
                            Trace::learn(field, rows, order, limits).map_err(invariant)?;
                        Ok(Some(image))
                    }
                }
            });
            if batch.is_empty() {
                break;
            }
            for (field, result) in batch {
                if let Some(rows) = result? {
                    append(field, rows);
                }
            }
        }
        Ok(images)
    }
}

fn specialize(
    field: Zp64,
    inputs: &RationalInput,
    limits: GroebnerLimits,
) -> Result<Option<Vec<Row<u64>>>, GroebnerBasisError> {
    match import_rows(field, inputs, &mut Budget::new(limits), false) {
        Ok(rows) => Ok(Some(rows)),
        Err(Error::TraceMismatch) => Ok(None),
        Err(Error::Algebra(error)) => Err(error),
    }
}

fn invariant(error: Error) -> GroebnerBasisError {
    match error {
        Error::Algebra(error) => error,
        Error::TraceMismatch => {
            GroebnerBasisError::InvariantViolation("fresh F4 learning changed support")
        }
    }
}

// The compiled coefficient reads are valid by induction from the input
// supports: every batch checks the entire ordered support of each new row.
struct PrimeTrace {
    support: Vec<Vec<PackedMonomial>>,
    trace: Trace,
}

impl PrimeTrace {
    fn learn(
        field: Zp64,
        basis: Vec<Row<u64>>,
        order: MonomialOrder,
        limits: GroebnerLimits,
        mut sampler: Sampler,
    ) -> Result<(Self, Vec<Row<u64>>), Error> {
        let support = basis
            .iter()
            .map(|r| r.terms.iter().map(|t| t.0.clone()).collect())
            .collect();
        let (trace, rows) = Trace::learn_using(field, basis, order, limits, Some(&mut sampler))?;
        Ok((Self { support, trace }, rows))
    }

    fn apply(
        &self,
        field: Zp64,
        basis: Vec<Row<u64>>,
        limits: GroebnerLimits,
    ) -> Result<Vec<Row<u64>>, Error> {
        if basis.len() != self.support.len()
            || basis
                .iter()
                .zip(&self.support)
                .any(|(r, s)| !r.terms.iter().map(|t| &t.0).eq(s))
        {
            return Err(Error::TraceMismatch);
        }
        self.trace
            .replay_using(field, basis, limits, |batch, rows, budget| {
                batch
                    .symbolic
                    .apply(field, rows, &batch.recipes, &batch.pivots, budget)
            })
    }
}

pub(super) fn lift(
    inputs: RationalInput,
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Vec<Row<BigRational>>, GroebnerBasisError> {
    let fields = large_prime_fields(prime_budget(&inputs, limits.max_coefficient_bits));
    lift_with_fields(&inputs, order, limits, fields)
}

fn prime_budget(inputs: &RationalInput, coefficient_bits: u64) -> usize {
    // Each distinct field has p > 2^62. A b-bit nonzero numerator or denominator
    // can therefore erase a term or invalidate an image at most (b-1)/62 times.
    // Sum over the input, since different rows may rule out disjoint primes.
    const PRIME_BITS: u128 = 62;
    let excluded = inputs
        .iter()
        .flatten()
        .flat_map(|(_, c)| [c.numer(), c.denom()])
        .map(|part| u128::from(part.bits().saturating_sub(1)) / PRIME_BITS)
        .sum::<u128>();
    // Reserve additional attempts for unlucky pivots even after import succeeds.
    let retries = (2 * u128::from(coefficient_bits) + 1).div_ceil(PRIME_BITS);
    usize::try_from(excluded + retries).unwrap_or(usize::MAX)
}

fn lift_with_fields(
    inputs: &RationalInput,
    order: MonomialOrder,
    limits: GroebnerLimits,
    fields: impl Iterator<Item = Zp64>,
) -> Result<Vec<Row<BigRational>>, GroebnerBasisError> {
    let mut attempts = 0;
    for field in fields {
        symrs_core::check_cancelled()?;
        attempts += 1;
        match certify(field, inputs, order, limits) {
            Ok(exact) => return Ok(exact),
            Err(Error::TraceMismatch) => continue,
            Err(Error::Algebra(error)) => return Err(error),
        }
    }
    Err(resource_error(GroebnerResource::PrimeAttempts, attempts))
}

fn certify(
    field: Zp64,
    inputs: &RationalInput,
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Vec<Row<BigRational>>, Error> {
    let image = import(field, inputs, &mut Budget::new(limits))?;
    let (trace, _) = Trace::learn(field, image, order, limits)?;
    let exact = import(RationalField, inputs, &mut Budget::new(limits))?;
    // Replay forms rational combinations of the inputs and checks every pair,
    // including modular zero rows. Matching pivots supply the same standard
    // representations over Q, so Buchberger’s criterion certifies the answer.
    trace.replay(RationalField, exact, order, limits)
}

pub(super) struct Trace {
    input_heads: Vec<PackedMonomial>,
    minimal: Vec<usize>,
    batches: Vec<Batch>,
    interreduction: Vec<SymbolicPreprocessing>,
    staircase: Vec<PackedMonomial>,
}

struct Batch {
    pairs: Vec<Pair>,
    symbolic: SymbolicPreprocessing,
    pivots: Vec<Pivot>,
    recipes: Vec<Recipe>,
}

type Learned<C> = (Trace, Vec<Row<C>>);

impl Trace {
    pub(super) fn learn<F: Field>(
        field: F,
        basis: Vec<Row<F::Coefficient>>,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<Learned<F::Coefficient>, Error>
    where
        SymbolicPreprocessing: Elimination<F>,
    {
        Self::learn_using(field, basis, order, limits, None)
    }

    fn learn_using<F: Field>(
        field: F,
        mut basis: Vec<Row<F::Coefficient>>,
        order: MonomialOrder,
        limits: GroebnerLimits,
        mut sampler: Option<&mut Sampler>,
    ) -> Result<Learned<F::Coefficient>, Error>
    where
        SymbolicPreprocessing: Elimination<F>,
    {
        let input_heads = heads(&basis);
        let mut budget = Budget::new(limits);
        for row in &basis {
            budget.add_basis_terms(row.terms.len())?;
        }
        let mut pairs = Pairs::default();
        let mut batches = Vec::new();
        if !has_unit(&basis) {
            for i in 1..basis.len() {
                pairs.install(&basis, i, &mut budget)?;
            }
            while let Some((sugar, batch)) = pairs.next_batch() {
                symrs_core::check_cancelled()?;
                let mut recipes = Vec::new();
                let targets = pair_rows(
                    field,
                    &basis,
                    &batch,
                    order,
                    &budget,
                    sampler.as_ref().map(|_| &mut recipes),
                )?;
                let symbolic = SymbolicPreprocessing::learn(
                    order,
                    &targets,
                    &basis,
                    None,
                    sugar,
                    &mut budget,
                )?;
                let Echelon { rows, pivots } = symbolic.echelon_using(
                    field,
                    &basis,
                    targets,
                    &mut budget,
                    sampler.as_deref_mut(),
                )?;
                let old_len = basis.len();
                extend(&mut basis, rows, &mut budget)?;
                batches.push(Batch {
                    pairs: batch,
                    symbolic,
                    pivots,
                    recipes,
                });
                if has_unit(&basis[old_len..]) {
                    break;
                }
                for i in old_len..basis.len() {
                    pairs.install(&basis, i, &mut budget)?;
                }
            }
        }
        let indices = minimal_indices(&basis, order)?;
        let minimal = select(basis, &indices);
        let interreduction = minimal
            .iter()
            .enumerate()
            .map(|(i, row)| {
                SymbolicPreprocessing::learn(
                    order,
                    std::slice::from_ref(&row.terms),
                    &minimal,
                    Some(i),
                    row.sugar,
                    &mut budget,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let image = reduced(field, &minimal, &interreduction, &mut budget)?;
        let staircase = heads(&image);
        Ok((
            Self {
                input_heads,
                minimal: indices,
                batches,
                interreduction,
                staircase,
            },
            image,
        ))
    }

    fn replay<F: Field>(
        &self,
        field: F,
        basis: Vec<Row<F::Coefficient>>,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<Vec<Row<F::Coefficient>>, Error>
    where
        SymbolicPreprocessing: Elimination<F>,
    {
        if !basis.iter().map(Row::leading).eq(&self.input_heads) {
            return Err(Error::TraceMismatch);
        }
        self.replay_using(field, basis, limits, |batch, basis, budget| {
            let targets = pair_rows(field, basis, &batch.pairs, order, budget, None)?;
            let Echelon { rows, pivots } = batch.symbolic.echelon(field, basis, targets, budget)?;
            if pivots != batch.pivots {
                return Err(Error::TraceMismatch);
            }
            Ok(rows)
        })
    }

    fn replay_using<F: Field>(
        &self,
        field: F,
        mut basis: Vec<Row<F::Coefficient>>,
        limits: GroebnerLimits,
        mut solve: impl FnMut(
            &Batch,
            &[Row<F::Coefficient>],
            &mut Budget,
        ) -> Result<Vec<Row<F::Coefficient>>, Error>,
    ) -> Result<Vec<Row<F::Coefficient>>, Error>
    where
        SymbolicPreprocessing: Elimination<F>,
    {
        let mut budget = Budget::new(limits);
        for row in &basis {
            budget.add_basis_terms(row.terms.len())?;
        }
        for batch in &self.batches {
            symrs_core::check_cancelled()?;
            let rows = solve(batch, &basis, &mut budget)?;
            extend(&mut basis, rows, &mut budget)?;
        }
        let image = reduced(
            field,
            &select(basis, &self.minimal),
            &self.interreduction,
            &mut budget,
        )?;
        if heads(&image) != self.staircase {
            return Err(Error::TraceMismatch);
        }
        Ok(image)
    }
}

fn import<F: Field>(
    field: F,
    input: &RationalInput,
    budget: &mut Budget,
) -> Result<Vec<Row<F::Coefficient>>, Error> {
    import_rows(field, input, budget, true)
}

fn import_rows<F: Field>(
    field: F,
    input: &RationalInput,
    budget: &mut Budget,
    preserve_heads: bool,
) -> Result<Vec<Row<F::Coefficient>>, Error> {
    let mut basis = Vec::with_capacity(input.len());
    for row in input {
        symrs_core::check_cancelled()?;
        budget.terms(row.len())?;
        let mut image = Vec::with_capacity(row.len());
        for (i, (m, c)) in row.iter().enumerate() {
            let c = field.image(c).ok_or(Error::TraceMismatch)?;
            if !field.is_zero(&c) {
                field.check(&c, budget)?;
                image.push((m.clone(), c));
            } else if preserve_heads && i == 0 {
                return Err(Error::TraceMismatch);
            }
        }
        if image.is_empty() {
            continue;
        }
        field.normalize(&mut image, budget)?;
        // Use the input sugar even if a tail vanishes modulo this prime.
        let sugar = row
            .iter()
            .map(|(m, _)| m.total_degree())
            .max()
            .expect("nonzero input");
        basis.push(Row::new(image, sugar));
    }
    Ok(basis)
}

fn heads<C>(basis: &[Row<C>]) -> Vec<PackedMonomial> {
    basis.iter().map(|row| row.leading().clone()).collect()
}

fn has_unit<C>(basis: &[Row<C>]) -> bool {
    basis.iter().any(|row| row.leading().total_degree() == 0)
}

fn extend<C>(basis: &mut Vec<Row<C>>, rows: Vec<Row<C>>, budget: &mut Budget) -> Result<(), Error> {
    for row in rows {
        budget.add_basis_terms(row.terms.len())?;
        basis.push(row);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groebner::fixtures;
    use num_bigint::BigInt;
    use symrs_core::Expr;

    fn linear(y: i64, constant: i64) -> Polynomial {
        Polynomial::from_expr(&Expr::add([
            Expr::symbol("x"),
            Expr::mul([Expr::integer(y), Expr::symbol("y")]),
            Expr::integer(constant),
        ]))
        .unwrap()
    }

    #[test]
    fn replay_tests_skipped_dependencies_even_when_all_supports_match() {
        // With x+y+1 as common parent the two targets are y+1 and 2y+7.
        // Their supports and the first pivot survive, but the second row is
        // dependent only in characteristic 5. No structural check detects it.
        let system = vec![linear(1, 1), linear(2, 2), linear(3, 8)];
        let limits = GroebnerLimits::default();
        let order = MonomialOrder::Grevlex;
        let (system, vars) = collect_inputs(system, &limits).unwrap();
        let input = super::super::align_inputs(&system, &vars, order);
        let pool = PrimePool::new(&[5, 11, 13]).unwrap();
        let mut fields = pool.fields();
        let p = fields.next().unwrap();
        let image = |p| specialize(p, &input, limits).unwrap().unwrap();
        let (learned, _) =
            PrimeTrace::learn(p, image(p), order, limits, Sampler::new(0, NonZeroU32::MIN))
                .unwrap();
        for p in fields {
            assert!(matches!(
                learned.apply(p, image(p), limits),
                Err(Error::TraceMismatch)
            ));
        }
        let results =
            GroebnerBasis::modular_images(system, order, limits, &pool, 0, NonZeroU32::MIN)
                .unwrap();
        assert!(results.iter().map(|t| t.0).eq(pool.fields()));
        assert_eq!(results[0].1.len(), 2);
        for (_, basis) in &results[1..] {
            assert_eq!(basis, &[Polynomial::one()]);
        }
    }

    #[test]
    fn modular_images_honor_denominators_disappearing_heads_and_zero_generators() {
        let system = vec![
            Polynomial::from_expr(&Expr::add([
                Expr::mul([Expr::integer(5), Expr::symbol("x")]),
                Expr::rational(7, 3).unwrap(),
            ]))
            .unwrap(),
            Polynomial::zero(),
        ];
        let limits = GroebnerLimits::default();
        let pool = PrimePool::new(&[3, 5, 7, 11]).unwrap();
        let run = |limits| {
            GroebnerBasis::modular_images(
                system.clone(),
                MonomialOrder::Lex,
                limits,
                &pool,
                123,
                NonZeroU32::MIN,
            )
        };
        let images = run(limits).unwrap();
        assert_eq!(
            images
                .iter()
                .map(|i| i.0.characteristic())
                .collect::<Vec<_>>(),
            [5, 7, 11]
        );
        assert_eq!(images[0].1, [Polynomial::one()]);
        assert_eq!(images[1].1, [linear(0, 0)]);
        assert_eq!(images[2].1, [linear(0, 10)]);
        assert!(matches!(
            run(limits.with_max_generators(1)),
            Err(GroebnerBasisError::ResourceLimit {
                resource: GroebnerResource::Generators,
                ..
            })
        ));
        assert!(matches!(
            symrs_core::with_timeout(std::time::Duration::ZERO, || run(limits)),
            Err(GroebnerBasisError::Cancelled(_))
        ));
    }

    #[test]
    fn modular_images_recover_cancelled_pair_terms_and_are_seed_independent() {
        let system = vec![linear(1, 0), linear(6, 0)];
        let pool = PrimePool::new(&[5, 7, 11, 13]).unwrap();
        let run = |seed, s| {
            GroebnerBasis::modular_images(
                system.clone(),
                MonomialOrder::Lex,
                GroebnerLimits::default(),
                &pool,
                seed,
                s,
            )
            .unwrap()
        };
        let images = run(0, NonZeroU32::MIN);
        assert_eq!(images, run(u64::MAX, NonZeroU32::new(3).unwrap()));
        assert_eq!(images[0].1, [linear(1, 0)]);
        for (_, basis) in &images[1..] {
            assert_eq!(
                basis,
                &[
                    Polynomial::from_expr(&Expr::symbol("y")).unwrap(),
                    linear(0, 0)
                ]
            );
        }
    }

    fn eco(n: usize) -> Vec<Polynomial> {
        let x = |i| Expr::symbol(format!("x{i}"));
        let normalization = Expr::add(std::iter::once(Expr::integer(1)).chain((1..n).map(x)));
        (1..n)
            .map(|i| {
                let products = (1..n - i).map(|j| Expr::mul([x(j), x(i + j)]));
                let correlation = Expr::add(std::iter::once(x(i)).chain(products));
                Expr::add([
                    Expr::mul([correlation, x(n)]),
                    Expr::integer(-i64::try_from(i).unwrap()),
                ])
            })
            .chain([normalization])
            .map(|e| Polynomial::from_expr(&e).unwrap())
            .collect()
    }

    fn compare_modular(name: &str, system: Vec<Polynomial>) {
        use std::time::Instant;
        let limits = GroebnerLimits::default();
        let order = MonomialOrder::Grevlex;
        let (system, variables) = collect_inputs(system, &limits).unwrap();
        let input = super::super::align_inputs(&system, &variables, order);
        let mut fields = large_prime_fields(2);
        let first = fields.next().unwrap();
        let next = fields.next().unwrap();
        let image = |p| specialize(p, &input, limits).unwrap().unwrap();
        let start = Instant::now();
        let (reference, expected) = Trace::learn(first, image(first), order, limits).unwrap();
        let deterministic = start.elapsed();
        let start = Instant::now();
        let (learned, basis) = PrimeTrace::learn(
            first,
            image(first),
            order,
            limits,
            Sampler::new(0xface, NonZeroU32::MIN),
        )
        .unwrap();
        let sampled = start.elapsed();
        assert_eq!(basis, expected, "{name} learning");
        let targets: usize = learned.trace.batches.iter().map(|b| b.recipes.len()).sum();
        let live: usize = learned.trace.batches.iter().map(|b| b.pivots.len()).sum();
        assert!(live > 0 && live < targets);
        let start = Instant::now();
        let (_, expected) = Trace::learn(next, image(next), order, limits).unwrap();
        let fresh = start.elapsed();
        let start = Instant::now();
        let full = reference.replay(next, image(next), order, limits).unwrap();
        let replay = start.elapsed();
        let start = Instant::now();
        let actual = learned.apply(next, image(next), limits).unwrap();
        let pruned = start.elapsed();
        assert_eq!(full, expected, "{name} full replay");
        assert_eq!(actual, expected, "{name} pruned replay");
        eprintln!(
            "{name} | basis={} | live={live}/{targets} | deterministic={deterministic:?} sampled={sampled:?} fresh={fresh:?} full={replay:?} pruned={pruned:?}",
            actual.len()
        );
    }

    #[test]
    fn modular_pool_matches_rational_specialization_across_worker_counts() {
        let system = fixtures::cyclic(5);
        let exact = GroebnerBasis::compute_grevlex(system.clone()).unwrap();
        let pool = PrimePool::new(&crate::large_primes(5).collect::<Vec<_>>()).unwrap();
        for workers in [1, 4] {
            let threads = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let images = threads
                .install(|| {
                    GroebnerBasis::modular_images(
                        system.clone(),
                        MonomialOrder::Grevlex,
                        GroebnerLimits::default(),
                        &pool,
                        71,
                        NonZeroU32::new(2).unwrap(),
                    )
                })
                .unwrap();
            assert!(images.iter().map(|t| t.0).eq(pool.fields()));
            for (p, basis) in images {
                assert_eq!(basis.len(), exact.len());
                for (actual, expected) in basis.iter().zip(&exact.polynomials) {
                    assert_eq!(actual.variables(), expected.variables());
                    let reduced = expected.terms().map(|(m, c)| {
                        (
                            m,
                            BigRational::from_integer(p.reduce_rational(c).unwrap().into()),
                        )
                    });
                    assert!(actual.terms().map(|(m, c)| (m, c.clone())).eq(reduced));
                }
            }
        }
    }

    #[test]
    fn certified_replay_matches_independent_modular_f4() {
        compare_modular("Cyclic-5", fixtures::cyclic(5));
        compare_modular("Katsura-6", fixtures::katsura(6));
        compare_modular("Eco-7", eco(7));
    }

    #[test]
    #[ignore = "manual release timings with --ignored --nocapture"]
    fn measure_certified_f4() {
        // Warm the thread pool and allocation paths before reporting three runs.
        compare_modular("warmup", fixtures::cyclic(5));
        for _ in 0..3 {
            for n in 5..=7 {
                compare_modular(&format!("Katsura-{n}"), fixtures::katsura(n));
            }
            for n in 6..=7 {
                compare_modular(&format!("Eco-{n}"), eco(n));
            }
            for n in 5..=7 {
                compare_modular(&format!("Cyclic-{n}"), fixtures::cyclic(n));
            }
        }
    }

    #[test]
    #[ignore = "optional large modular comparison; run with --release --ignored --nocapture"]
    fn measure_cyclic_eight() {
        compare_modular("Cyclic-8", fixtures::cyclic(8));
    }

    #[test]
    fn lift_skips_a_run_of_unlucky_primes() {
        let x = PackedMonomial::new(&[1]);
        for count in [8, 24, 63, 64, 70, 260] {
            let coefficient: BigInt = crate::large_primes(count).map(BigInt::from).product();
            let limits = GroebnerLimits {
                max_coefficient_bits: coefficient.bits(),
                ..GroebnerLimits::default()
            };
            assert!(limits.max_coefficient_bits <= GroebnerLimits::default().max_coefficient_bits);
            let input = vec![vec![(x.clone(), BigRational::from_integer(coefficient))]];
            let rows = lift(input, MonomialOrder::Grevlex, limits).unwrap();
            assert_eq!(
                rows[0].terms,
                vec![(x.clone(), BigRational::from_integer(1.into()))]
            );
        }
    }

    #[test]
    fn disjoint_input_obstructions_do_not_consume_the_pivot_retry_budget() {
        let limits = GroebnerLimits::default();
        let mut primes = crate::large_primes(600).map(BigInt::from);
        let mut input = Vec::new();
        for axis in 0..3 {
            let mut powers = [0; 3];
            powers[axis] = 1;
            let product: BigInt = primes.by_ref().take(200).product();
            assert!(product.bits() <= limits.max_coefficient_bits);
            let coefficient = if axis == 1 {
                BigRational::new(1.into(), product)
            } else {
                BigRational::from_integer(product)
            };
            input.push(vec![(PackedMonomial::new(&powers), coefficient)]);
        }
        let rows = lift(input, MonomialOrder::Grevlex, limits).unwrap();
        assert_eq!(rows.len(), 3);
        assert!(
            rows.iter()
                .all(|row| row.terms[0].1 == BigRational::from_integer(1.into()))
        );
    }

    #[test]
    fn exhausting_a_finite_pool_without_a_certificate_is_a_resource_error() {
        let pool = crate::PrimePool::new(&[3, 5, 7]).unwrap();
        let input = vec![vec![(
            PackedMonomial::new(&[1]),
            BigRational::from_integer(105.into()),
        )]];
        assert!(matches!(
            lift_with_fields(
                &input,
                MonomialOrder::Grevlex,
                GroebnerLimits::default(),
                pool.fields()
            ),
            Err(GroebnerBasisError::ResourceLimit {
                resource: GroebnerResource::PrimeAttempts,
                limit: 3
            })
        ));
    }

    #[test]
    fn learned_pivots_replay_over_another_prime_and_the_rationals() {
        let order = MonomialOrder::Grevlex;
        let limits = GroebnerLimits::default();
        let term = |x, y, n: i32| {
            (
                PackedMonomial::new(&[x, y]),
                BigRational::from_integer(n.into()),
            )
        };
        // y·(x² + y) − x·(xy + 1) = y² − x. The next S-pair is a
        // multiple of a fixed reducer, so replay must also certify a zero row.
        let input = vec![
            vec![term(2, 0, 1), term(0, 1, 1)],
            vec![term(1, 1, 1), term(0, 0, 1)],
        ];
        let expected = vec![
            vec![term(0, 2, 1), term(1, 0, -1)],
            input[1].clone(),
            input[0].clone(),
        ];
        let learn = Zp64::new(101).unwrap();
        let image = import(learn, &input, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("valid modular inputs"));
        let (trace, _) = Trace::learn(learn, image, order, limits)
            .unwrap_or_else(|_| panic!("valid learned trace"));
        let prime = Zp64::new(103).unwrap();
        let image = import(prime, &input, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("valid second image"));
        let replay = trace
            .replay(prime, image, order, limits)
            .unwrap_or_else(|_| panic!("valid modular replay"));
        let expected_image = import(prime, &expected, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("valid expected image"));
        for (row, expected) in replay.iter().zip(&expected_image) {
            assert_eq!(row.terms, expected.terms);
        }
        assert_eq!(replay.len(), expected_image.len());
        let exact = import(RationalField, &input, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("valid exact inputs"));
        let replay = trace
            .replay(RationalField, exact, order, limits)
            .unwrap_or_else(|_| panic!("valid exact replay"));
        let terms: Vec<_> = replay.into_iter().map(|row| row.terms).collect();
        assert_eq!(terms, expected);
    }

    #[test]
    fn replay_rejects_an_unlucky_small_prime_where_a_pivot_vanishes() {
        let order = MonomialOrder::Grevlex;
        let limits = GroebnerLimits::default();
        let lucky = Zp64::new(5).unwrap();
        let unlucky = Zp64::new(3).unwrap();
        let x = PackedMonomial::new(&[1, 0]);
        let y = PackedMonomial::new(&[0, 1]);
        let integer = |n: i32| BigRational::from_integer(n.into());
        // The S-pair is −3y: ranks agree until that pivot is processed.
        let input = vec![
            vec![(x.clone(), integer(1)), (y.clone(), integer(1))],
            vec![(x, integer(1)), (y, integer(4))],
        ];
        let image = import(lucky, &input, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("valid modular inputs"));
        let (trace, _) = Trace::learn(lucky, image, order, limits)
            .unwrap_or_else(|_| panic!("valid learned trace"));
        let image = import(unlucky, &input, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("input heads survive"));
        assert!(matches!(
            trace.replay(unlucky, image, order, limits),
            Err(Error::TraceMismatch)
        ));
    }

    #[test]
    fn large_cyclic_stops_at_the_first_certified_prime() {
        use crate::groebner::{buchberger, collect_inputs, tests::large_cyclic};
        use rayon::ThreadPoolBuilder;

        let limits = GroebnerLimits::default();
        let order = MonomialOrder::Grevlex;
        for bits in [88, 129, 165] {
            let (system, variables) = collect_inputs(large_cyclic(bits), &limits).unwrap();
            let (expected, _) = buchberger(&system, variables.clone(), order, limits).unwrap();
            let mut input = super::super::align_inputs(&system, &variables, order);
            // Scaling erases the first generator at the first prime, but not the second.
            let bad = BigInt::from(crate::large_primes(1).next().unwrap());
            for (_, c) in &mut input[0] {
                *c *= &bad;
            }
            for threads in [1, 4] {
                let actual = ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let mut attempts = 0;
                        let fields = large_prime_fields(32).inspect(|_| attempts += 1);
                        let basis = lift_with_fields(&input, order, limits, fields).unwrap();
                        assert_eq!(attempts, 2, "no more primes after a full certificate");
                        basis
                            .into_iter()
                            .map(|row| row.into_polynomial(&variables))
                            .collect::<Vec<_>>()
                    });
                assert_eq!(actual, expected.polynomials);
            }
        }
    }

    #[test]
    fn unlucky_zero_pairs_are_not_a_rational_certificate() {
        let limits = GroebnerLimits::default();
        let order = MonomialOrder::Grevlex;
        let field = Zp64::new(5).unwrap();
        let row = |c: i32| {
            vec![
                (
                    PackedMonomial::new(&[1, 0]),
                    BigRational::from_integer(1.into()),
                ),
                (
                    PackedMonomial::new(&[0, 1]),
                    BigRational::from_integer(c.into()),
                ),
            ]
        };
        // The entire pair is zero mod 5 but equals -5y in characteristic zero.
        let input = vec![row(1), row(6)];
        let image = import(field, &input, &mut Budget::new(limits)).unwrap();
        let (trace, _) = Trace::learn(field, image, order, limits).unwrap();
        assert_eq!(trace.batches.len(), 1);
        assert!(trace.batches[0].pivots.is_empty());
        assert!(matches!(
            certify(field, &input, order, limits),
            Err(Error::TraceMismatch)
        ));
    }

    #[test]
    fn full_replay_matches_independent_learning_at_scale() {
        use crate::groebner::{collect_inputs, fixtures};

        let order = MonomialOrder::Grevlex;
        let limits = GroebnerLimits::default();
        for (name, system) in [
            ("Cyclic-5", fixtures::cyclic(5)),
            ("Cyclic-6", fixtures::cyclic(6)),
            ("Katsura-5", fixtures::katsura(5)),
            ("Katsura-6", fixtures::katsura(6)),
        ] {
            let (system, variables) = collect_inputs(system, &limits).unwrap();
            let input = super::super::align_inputs(&system, &variables, order);
            let mut fields = large_prime_fields(4);
            let first = fields.next().unwrap();
            let image = |field| import(field, &input, &mut Budget::new(limits)).unwrap();
            let (trace, _) = Trace::learn(first, image(first), order, limits).unwrap();
            let targets: usize = trace.batches.iter().map(|b| b.pairs.len()).sum();
            let live: usize = trace.batches.iter().map(|b| b.pivots.len()).sum();
            assert!(live > 0 && live < targets);
            for field in fields {
                let (_, fresh) = Trace::learn(field, image(field), order, limits).unwrap();
                let checked = trace.replay(field, image(field), order, limits).unwrap();
                assert_eq!(fresh, checked, "{name}");
            }
        }
    }

    #[test]
    #[ignore = "manual kernel timings, run with --release --ignored --nocapture"]
    fn measure_groebner_kernels_replay() {
        use crate::groebner::lifting::prime_batch;
        use crate::groebner::{collect_inputs, tests::large_cyclic};
        use rayon::ThreadPoolBuilder;

        let limits = GroebnerLimits::default();
        let order = MonomialOrder::Grevlex;
        let (system, variables) = collect_inputs(large_cyclic(165), &limits).unwrap();
        let input = super::super::align_inputs(&system, &variables, order);
        let mut fields = large_prime_fields(25);
        let first = fields.next().unwrap();
        let trace = import(first, &input, &mut Budget::new(limits))
            .and_then(|image| Trace::learn(first, image, order, limits))
            .unwrap_or_else(|_| panic!("valid trace"))
            .0;
        let primes: Vec<_> = fields.collect();
        for threads in [1, 4] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut times = [std::time::Duration::ZERO; 3];
            for time in &mut times {
                let start = std::time::Instant::now();
                pool.install(|| {
                    let mut fields = primes.iter().copied();
                    let mut completed = 0;
                    while completed < primes.len() {
                        let batch = prime_batch(&mut fields, 4, |field| {
                            import(field, &input, &mut Budget::new(limits))
                                .and_then(|image| trace.replay(field, image, order, limits))
                                .unwrap_or_else(|_| panic!("replay mismatch"))
                        });
                        completed += std::hint::black_box(batch).len();
                    }
                });
                *time = start.elapsed();
            }
            times.sort_unstable();
            eprintln!(
                "24 Cyclic5 trace replays with {threads} worker(s): {:?}",
                times[1]
            );
        }
    }
}
