//! Exact maximal-minor valence screening and assembly of global invariant factors.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::check_cancelled;

use crate::Zp64;
use crate::modular::number_theory::integer_gcd;
use crate::ntheory::try_factor_int;

use super::front::{Front, Row, subtract};

use super::{IntegerRow, NormalFormError, Work, local};

type Basis = BTreeMap<usize, Row>;

pub(super) fn factors(
    input: &[IntegerRow],
    work: &mut Work,
) -> Result<Vec<BigInt>, NormalFormError> {
    let mut front = Front::new(input)?;
    let units = front.peel(work)?;
    let mut factors = vec![BigInt::one(); units];
    front.components(|block| append_block(block, &mut factors, work))?;
    divisibility_chain(&mut factors[units..], work)?;
    Ok(factors)
}

fn append_block(
    core: &[IntegerRow],
    factors: &mut Vec<BigInt>,
    work: &mut Work,
) -> Result<(), NormalFormError> {
    if let [row] = core {
        let content = row
            .iter()
            .fold(BigInt::ZERO, |g, (_, v)| integer_gcd(&g, v));
        factors.push(content);
        return Ok(());
    }
    let rows = core.iter().map(|row| row.iter().cloned().collect());
    let basis = echelon(rows, work)?;
    let rank = basis.len();
    if basis.values().all(|row| row.len() == 1) {
        return append_diagonal(basis, factors, work);
    }
    let Some(primes) = valence(&basis)? else {
        // A non-word cofactor need not be prime. Never treat probable primes
        // as fields: finish by exact unimodular operations on sparse rows.
        return append_diagonal(basis, factors, work);
    };
    drop(basis);
    let offset = factors.len();
    factors.resize(offset + rank, BigInt::one());
    for (p, valuation) in primes {
        let field = Zp64::new(p).expect("deterministically factored machine prime");
        let counts = screened_layers(core, field, valuation, rank, work)?;
        let mut start = offset;
        let mut power = BigInt::one();
        for (i, count) in counts.into_iter().enumerate() {
            if start == factors.len() {
                break;
            }
            check_cancelled()?;
            if i != 0 {
                power *= p;
            }
            for factor in &mut factors[start..start + count] {
                *factor *= &power;
                work.coefficient(factor)?;
            }
            start += count;
        }
    }
    Ok(())
}

// After unimodular row elimination the pivot columns give a triangular
// maximal minor B. Its characteristic-polynomial valence |det B| is a
// multiple of the last determinantal divisor, even for rectangular A.
// Screen its factors separately: do not build a huge determinant just to
// rediscover repeated small primes.
fn valence(basis: &Basis) -> Result<Option<BTreeMap<u64, usize>>, NormalFormError> {
    let mut primes = BTreeMap::<u64, usize>::new();
    let mut pivots = BTreeMap::<u64, usize>::new();
    for (&column, row) in basis {
        check_cancelled()?;
        let Some(pivot) = row[&column].magnitude().to_u64() else {
            return Ok(None);
        };
        *pivots.entry(pivot).or_default() += 1;
    }
    for (pivot, occurrences) in pivots {
        for (p, exponent) in try_factor_int(&pivot.into())? {
            let p = p.to_u64().expect("factor of a machine word");
            let total = primes.entry(p).or_default();
            let Some(sum) = occurrences
                .checked_mul(exponent as usize)
                .and_then(|v| total.checked_add(v))
            else {
                return Ok(None);
            };
            *total = sum;
        }
    }
    Ok(Some(primes))
}

// Valence bounds the *sum*, not the largest valuation. Start at p²,
// doubling precision only while unseen higher powers could change the answer.
fn screened_layers(
    core: &[IntegerRow],
    field: Zp64,
    valuation: usize,
    rank: usize,
    work: &mut Work,
) -> Result<Vec<usize>, NormalFormError> {
    let mut precision = valuation.min(2);
    loop {
        let counts = local::multiplicities(core, field, precision, rank, work)?;
        let used: usize = counts.iter().enumerate().map(|(i, n)| i * n).sum();
        if counts[precision] == 0 || used == valuation {
            return Ok(counts);
        }
        // Each visible factor accounts for its exact valuation; every
        // invisible one accounts for at least `precision` more digits.
        precision += (valuation - used).min(precision);
    }
}

fn echelon(rows: impl IntoIterator<Item = Row>, work: &mut Work) -> Result<Basis, NormalFormError> {
    let mut basis = Basis::new();
    let mut entries = 0;
    for mut row in rows {
        check_cancelled()?;
        while let Some(&column) = row.keys().next() {
            let Some(pivot) = basis.get_mut(&column) else {
                entries += row.len();
                work.entries(entries)?;
                basis.insert(column, row);
                break;
            };
            if row[&column].magnitude() < pivot[&column].magnitude() {
                entries -= pivot.len();
                std::mem::swap(pivot, &mut row);
                entries += pivot.len();
            }
            let quotient = &row[&column] / &pivot[&column];
            subtract(&mut row, pivot, &quotient, work, |_, _| {})?;
            work.entries(entries + row.len())?;
        }
    }
    Ok(basis)
}

fn append_diagonal(
    mut basis: Basis,
    factors: &mut Vec<BigInt>,
    work: &mut Work,
) -> Result<(), NormalFormError> {
    // Alternating axes either clears a triangular matrix or decreases the
    // first changed absolute pivot. Row order is significant for this descent.
    while basis.values().any(|row| row.len() > 1) {
        let mut columns = Basis::new();
        for (i, row) in basis.into_values().enumerate() {
            check_cancelled()?;
            for (j, v) in row {
                columns.entry(j).or_default().insert(i, v);
            }
        }
        basis = echelon(columns.into_values(), work)?;
    }
    factors.extend(basis.into_iter().map(|(column, row)| row[&column].abs()));
    Ok(())
}

// A block direct sum gives diagonal entries, not necessarily a Smith chain.
// A folded bitonic network sorts *all* prime valuations simultaneously via
// (gcd, lcm). Missing entries of the last run behave like infinite valuations.
fn divisibility_chain(factors: &mut [BigInt], work: &mut Work) -> Result<(), NormalFormError> {
    factors.sort_unstable();
    if factors
        .windows(2)
        .all(|pair| (&pair[1] % &pair[0]).is_zero())
    {
        return Ok(());
    }
    let mut half = 1;
    while half < factors.len() {
        let mut gap = half;
        while gap > 0 {
            check_cancelled()?;
            // First compare the runs in mirrored order, then halve the stride
            // within each resulting bitonic subsequence.
            let mask = if gap == half { 2 * half - 1 } else { gap };
            for i in 0..factors.len() {
                let j = i ^ mask;
                if i >= j || j >= factors.len() || (&factors[j] % &factors[i]).is_zero() {
                    continue;
                }
                work.charge()?;
                let gcd = integer_gcd(&factors[i], &factors[j]);
                factors[j] = (&factors[j] / &gcd) * &factors[i];
                work.coefficient(&factors[j])?;
                factors[i] = gcd;
            }
            gap /= 2;
        }
        // A BigInt slice occupies at least two bytes per element.
        half *= 2;
    }
    Ok(())
}
