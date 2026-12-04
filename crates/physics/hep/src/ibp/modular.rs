//! Per-prime projections and target-specific row-space probes.

use std::sync::OnceLock;

use num_bigint::{BigInt, Sign};
use symrs_algebra::{Polynomial, RationalFunction, Symbol, Zp64};

use super::linear::{BlockEchelon, SectorBlocks, SparseRow};

pub(super) type Exponents = Vec<u32>;
pub(super) type Row = SparseRow<RationalFunction>;
pub(super) type Sample = Vec<SparseRow<u64>>;

pub(super) struct Probe {
    selected: Vec<usize>,
    selected_pivots: Vec<usize>,
    full_pivots: Vec<usize>,
}

impl Probe {
    pub(super) fn witness_rows(&self, rows: &[Row]) -> Vec<Row> {
        self.selected.iter().map(|&row| rows[row].clone()).collect()
    }

    pub(super) fn profile_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.full_pivots
            .len()
            .cmp(&other.full_pivots.len())
            .then_with(|| other.full_pivots.cmp(&self.full_pivots))
    }

    pub(super) fn has_free_columns(&self, columns: usize) -> bool {
        self.full_pivots.len() < columns
    }

    pub(super) fn precompile(&self, prime: &PrimeRows<'_>) -> Option<()> {
        for &source in &self.selected {
            prime.compiled_row(source)?;
        }
        Some(())
    }

    pub(super) fn sample(
        &self,
        prime: &PrimeRows<'_>,
        targets: &[usize],
        point: &[u64],
    ) -> Option<Sample> {
        if let Some(selected) = prime.factor(&self.selected, point, false)
            && selected
                .pivot_columns()
                .eq(self.selected_pivots.iter().copied())
        {
            let sample = selected.expansions(targets);
            if sample
                .iter()
                .flatten()
                .all(|&(column, _)| self.full_pivots.binary_search(&column).is_err())
            {
                return Some(sample);
            }
        }
        // A vanishing minor or a new dependency on an omitted pivot can
        // invalidate the witness without invalidating the full solve.
        self.full_sample(prime, targets, point)
    }

    pub(super) fn full_sample(
        &self,
        prime: &PrimeRows<'_>,
        targets: &[usize],
        point: &[u64],
    ) -> Option<Sample> {
        let full = prime.factor(&prime.full.sources, point, false)?;
        full.pivot_columns()
            .eq(self.full_pivots.iter().copied())
            .then(|| full.expansions(targets))
    }
}

pub(super) struct ActiveRows<'a> {
    sources: Vec<usize>,
    blocks: &'a SectorBlocks,
}

impl<'a> ActiveRows<'a> {
    pub(super) fn full(rows: &[Row], blocks: &'a SectorBlocks) -> Self {
        Self {
            sources: (0..rows.len()).collect(),
            blocks,
        }
    }
}

pub(super) struct PrimeRows<'a> {
    field: Zp64,
    rows: &'a [Row],
    full: &'a ActiveRows<'a>,
    compiled: Vec<OnceLock<Option<CompiledRow>>>,
    variables: &'a [Symbol],
}

impl<'a> PrimeRows<'a> {
    pub(super) fn new(
        field: Zp64,
        rows: &'a [Row],
        full: &'a ActiveRows<'a>,
        variables: &'a [Symbol],
    ) -> Self {
        Self {
            field,
            rows,
            full,
            compiled: (0..rows.len()).map(|_| OnceLock::new()).collect(),
            variables,
        }
    }

    pub(super) fn probe(&self, targets: &[usize], point: &[u64]) -> Option<Probe> {
        let full = self.factor(&self.full.sources, point, true)?;
        let selected = full
            .witness_sources(targets)
            .into_iter()
            .map(|index| self.full.sources[index])
            .collect::<Vec<_>>();
        let witness = self.factor(&selected, point, false)?;
        Some(Probe {
            selected,
            selected_pivots: witness.pivot_columns().collect(),
            full_pivots: full.pivot_columns().collect(),
        })
    }

    fn factor(&self, sources: &[usize], point: &[u64], trace: bool) -> Option<BlockEchelon<Zp64>> {
        let rows = self.evaluate(sources, point)?;
        Some(BlockEchelon::factor(
            self.full.blocks,
            rows,
            self.field,
            trace,
        ))
    }

    fn compiled_row(&self, source: usize) -> Option<&CompiledRow> {
        self.compiled[source]
            .get_or_init(|| CompiledRow::new(self.field, &self.rows[source], self.variables))
            .as_ref()
    }

    fn evaluate(&self, sources: &[usize], point: &[u64]) -> Option<Vec<SparseRow<u64>>> {
        sources
            .iter()
            .map(|&source| {
                let compiled = self.compiled_row(source)?;
                let mut row = Vec::with_capacity(compiled.entries.len());
                for (column, coefficient) in &compiled.entries {
                    let value = coefficient.evaluate(self.field, point)?;
                    if value != 0 {
                        row.push((*column, value));
                    }
                }
                Some(row)
            })
            .collect()
    }
}

struct CompiledRow {
    entries: Vec<(usize, ProjectedFunction)>,
}

impl CompiledRow {
    fn new(field: Zp64, row: &Row, variables: &[Symbol]) -> Option<Self> {
        let entries = row
            .iter()
            .map(|(column, value)| {
                Some((*column, ProjectedFunction::new(field, value, variables)?))
            })
            .collect::<Option<_>>()?;
        Some(Self { entries })
    }
}

pub(super) struct ProjectedFunction {
    numerator: Terms,
    denominator: Terms,
}

impl ProjectedFunction {
    pub(super) fn new(field: Zp64, value: &RationalFunction, variables: &[Symbol]) -> Option<Self> {
        let mut numerator = compile(field, value.numerator(), variables)?;
        let mut denominator = compile(field, value.denominator(), variables)?;
        match denominator.as_slice() {
            [] => return None,
            [(exponents, constant)] if exponents.iter().all(|&power| power == 0) => {
                if *constant != 1 {
                    let inverse = field.inv(*constant).expect("nonzero constant");
                    for (_, coefficient) in &mut numerator {
                        *coefficient = field.mul(*coefficient, inverse);
                    }
                }
                denominator.clear();
            }
            _ => {}
        }
        Some(Self {
            numerator,
            denominator,
        })
    }

    pub(super) fn evaluate(&self, field: Zp64, point: &[u64]) -> Option<u64> {
        let numerator = evaluate(field, &self.numerator, point);
        if self.denominator.is_empty() {
            Some(numerator)
        } else {
            field.div(numerator, evaluate(field, &self.denominator, point))
        }
    }
}

type Terms = Vec<(Exponents, u64)>;

fn compile(field: Zp64, polynomial: &Polynomial, variables: &[Symbol]) -> Option<Terms> {
    let positions = polynomial
        .variables()
        .iter()
        .map(|symbol| {
            variables
                .iter()
                .position(|variable| variable == symbol)
                .expect("all coefficient symbols are sampled")
        })
        .collect::<Vec<_>>();
    let coefficients = polynomial.terms();
    let mut terms = Vec::with_capacity(coefficients.size_hint().0);
    for (exponents, coefficient) in coefficients {
        let numerator = bigint_mod(coefficient.numer(), field);
        let denominator = bigint_mod(coefficient.denom(), field);
        let coefficient = if denominator == 1 {
            numerator
        } else {
            field.div(numerator, denominator)?
        };
        if coefficient != 0 {
            let mut powers = vec![0; variables.len()];
            for (&position, &exponent) in positions.iter().zip(exponents) {
                powers[position] = exponent;
            }
            terms.push((powers, coefficient));
        }
    }
    terms.sort_unstable_by(|(left, _), (right, _)| right.cmp(left));
    Some(terms)
}

fn bigint_mod(value: &BigInt, field: Zp64) -> u64 {
    let modulus = u128::from(field.characteristic());
    let residue = value.iter_u64_digits().rev().fold(0_u128, |residue, limb| {
        ((residue << 64) | u128::from(limb)) % modulus
    }) as u64;
    if value.sign() == Sign::Minus {
        field.neg(residue)
    } else {
        residue
    }
}

fn evaluate(field: Zp64, terms: &Terms, point: &[u64]) -> u64 {
    let [point] = point else {
        return terms.iter().fold(0, |sum, (exponents, coefficient)| {
            field.add(sum, evaluate_term(field, point, exponents, *coefficient))
        });
    };
    let Some(((exponents, value), rest)) = terms.split_first() else {
        return 0;
    };
    let mut previous = exponents[0];
    let mut value = *value;
    let power = |exponent| {
        if exponent == 1 {
            *point
        } else {
            field.pow(*point, u64::from(exponent))
        }
    };
    for (exponents, coefficient) in rest {
        let exponent = exponents[0];
        value = field.add(field.mul(value, power(previous - exponent)), *coefficient);
        previous = exponent;
    }
    if previous == 0 {
        value
    } else {
        field.mul(value, power(previous))
    }
}

pub(super) fn evaluate_term(
    field: Zp64,
    point: &[u64],
    exponents: &[u32],
    coefficient: u64,
) -> u64 {
    point.iter().zip(exponents).fold(
        coefficient,
        |value, (&coordinate, &exponent)| match exponent {
            0 => value,
            1 => field.mul(value, coordinate),
            _ => field.mul(value, field.pow(coordinate, u64::from(exponent))),
        },
    )
}

#[cfg(test)]
mod tests {
    use symrs_algebra::Symbol;

    use super::*;
    use crate::ibp::family::{fraction, integer};

    fn test_blocks(width: usize) -> SectorBlocks {
        SectorBlocks::new(std::iter::repeat_n(1, width))
    }

    #[test]
    fn probe_keeps_only_target_witness_and_recovers_rank_at_bad_samples() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("d")];
        let d = RationalFunction::variable(Symbol::new("d"));
        let rows = vec![
            vec![(0, d.clone()), (4, d)],
            vec![(1, integer(1)), (3, integer(1))],
            vec![(0, integer(1)), (4, integer(1))],
        ];
        let targets = &[0];
        let blocks = test_blocks(5);
        let full = ActiveRows::full(&rows, &blocks);
        let probe_prime = PrimeRows::new(Zp64::new(103).unwrap(), &rows, &full, &variables);
        let probe = probe_prime.probe(targets, &[5]).unwrap();
        assert_eq!(probe.witness_rows(&rows), vec![rows[0].clone()]);
        assert_eq!(probe.selected, vec![0]);
        let prime = PrimeRows::new(field, &rows, &full, &variables);
        let expected = vec![vec![(4, field.neg(1))]];
        assert_eq!(probe.sample(&prime, targets, &[5]), Some(expected.clone()));
        assert!(prime.compiled[1..].iter().all(|row| row.get().is_none()));
        assert_eq!(probe.sample(&prime, targets, &[0]), Some(expected));
        assert!(prime.compiled.iter().all(|row| row.get().is_some()));
    }

    #[test]
    fn probe_checks_for_dependencies_that_vanished_only_at_the_probe() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("d")];
        let d = RationalFunction::variable(Symbol::new("d"));
        let rows = vec![
            vec![
                (0, integer(1)),
                (1, d.sub(&integer(5)).unwrap()),
                (2, integer(1)),
            ],
            vec![(1, integer(1)), (2, integer(1))],
        ];
        let targets = &[0];
        let blocks = test_blocks(3);
        let full = ActiveRows::full(&rows, &blocks);
        let prime = PrimeRows::new(field, &rows, &full, &variables);
        let probe = prime.probe(targets, &[5]).unwrap();
        assert_eq!(probe.witness_rows(&rows), vec![rows[0].clone()]);
        assert_eq!(probe.sample(&prime, targets, &[6]), Some(vec![vec![]]));
        assert_eq!(
            probe.sample(&prime, targets, &[7]),
            Some(vec![vec![(2, 1)]])
        );
    }

    #[test]
    fn sparse_horner_projects_fractional_coefficients_and_detects_poles() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("d")];
        let d = RationalFunction::variable(Symbol::new("d"));
        let numerator = d.pow(5).unwrap().sub(&fraction(2, 3)).unwrap();
        let denominator = d.sub(&integer(2)).unwrap();
        let rows = vec![vec![(0, numerator.div(&denominator).unwrap())]];
        let blocks = test_blocks(1);
        let full = ActiveRows::full(&rows, &blocks);
        let prime = PrimeRows::new(field, &rows, &full, &variables);
        assert_eq!(
            prime.evaluate(&full.sources, &[0]),
            Some(vec![vec![(0, field.inv(3).unwrap())]])
        );
        assert_eq!(prime.evaluate(&full.sources, &[2]), None);
        let expected = field
            .div(field.sub(field.pow(4, 5), field.div(2, 3).unwrap()), 2)
            .unwrap();
        assert_eq!(
            prime.evaluate(&full.sources, &[4]),
            Some(vec![vec![(0, expected)]])
        );
    }
}
