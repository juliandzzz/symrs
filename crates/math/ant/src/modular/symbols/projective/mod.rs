//! The left cosets Γ₀(N)\SL₂(ℤ), encoded by their local projective charts.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::ToPrimitive;

use super::super::level::FactoredLevel;
use crate::{AntError, Result};

#[derive(Clone, Debug)]
pub(super) struct ProjectiveLine {
    level: u64,
    charts: Vec<Chart>,
    len: usize,
}

impl ProjectiveLine {
    pub(super) fn new(level: &FactoredLevel, max_cosets: usize) -> Result<Self> {
        let number = level.number();
        let mut len = 1_usize;
        let mut charts = Vec::new();
        for &(prime, exponent) in level.prime_powers() {
            let modulus = prime.pow(exponent);
            let size = modulus
                .checked_add(modulus / prime)
                .and_then(|size| usize::try_from(size).ok())
                .ok_or(AntError::ResourceLimit("Manin symbol generators"))?;
            len = len
                .checked_mul(size)
                .ok_or(AntError::ResourceLimit("Manin symbol generators"))?;
            let cofactor = number / modulus;
            charts.push(Chart {
                prime,
                modulus,
                size,
                crt: cofactor * inverse(cofactor, modulus),
            });
        }
        if len > max_cosets {
            return Err(AntError::ResourceLimit("Manin symbol generators"));
        }
        Ok(Self {
            level: number,
            charts,
            len,
        })
    }

    pub(super) const fn len(&self) -> usize {
        self.len
    }

    pub(super) fn residues(&self, mut index: usize) -> [u64; 2] {
        let modulus = u128::from(self.level);
        let mut pair = [0_u128; 2];
        for chart in &self.charts {
            let [c, d] = chart.pair((index % chart.size) as u64);
            index /= chart.size;
            pair[0] = (pair[0] + u128::from(chart.crt) * u128::from(c)) % modulus;
            pair[1] = (pair[1] + u128::from(chart.crt) * u128::from(d)) % modulus;
        }
        pair.map(|x| u64::try_from(x).expect("CRT residue fits its modulus"))
    }

    pub(super) fn index(&self, [c, d]: [u64; 2]) -> Option<usize> {
        let mut index = 0;
        let mut stride = 1;
        for chart in &self.charts {
            index += stride * chart.digit(c % chart.modulus, d % chart.modulus)?;
            stride *= chart.size;
        }
        Some(index)
    }

    pub(super) fn integral_index(&self, pair: [BigInt; 2]) -> Option<usize> {
        self.index(pair.map(|x| {
            x.mod_floor(&BigInt::from(self.level))
                .to_u64()
                .expect("a residue modulo a u64 fits in u64")
        }))
    }

    pub(super) fn lift(&self, index: usize) -> [BigInt; 4] {
        let [c, d] = self.residues(index);
        let c = if c == 0 { self.level } else { c };
        let mut coprime_part = c;
        while let divisor @ 2.. = coprime_part.gcd(&self.level) {
            coprime_part /= divisor;
        }
        let mut d = BigInt::from(d);
        if coprime_part > 1 {
            let modulus = BigInt::from(coprime_part);
            let adjustment =
                ((BigInt::from(1) - &d) * inverse(self.level, coprime_part)).mod_floor(&modulus);
            d += BigInt::from(self.level) * adjustment;
        }
        let c = BigInt::from(c);
        let bezout = d.extended_gcd(&c);
        [bezout.x, -bezout.y, c, d]
    }
}

#[derive(Clone, Debug)]
struct Chart {
    prime: u64,
    modulus: u64,
    size: usize,
    crt: u64,
}

impl Chart {
    fn pair(&self, digit: u64) -> [u64; 2] {
        if digit < self.modulus {
            [digit, 1]
        } else {
            [1, (digit - self.modulus) * self.prime]
        }
    }

    fn digit(&self, c: u64, d: u64) -> Option<usize> {
        let normalize = |x, unit| {
            let scaled = u128::from(x) * u128::from(inverse(unit, self.modulus));
            u64::try_from(scaled % u128::from(self.modulus)).expect("local residue fits u64")
        };
        let digit = if !d.is_multiple_of(self.prime) {
            normalize(c, d)
        } else if !c.is_multiple_of(self.prime) {
            self.modulus + normalize(d, c) / self.prime
        } else {
            return None;
        };
        Some(usize::try_from(digit).expect("local chart size fits usize"))
    }
}

fn inverse(unit: u64, modulus: u64) -> u64 {
    let modulus = i128::from(modulus);
    u64::try_from(
        i128::from(unit)
            .extended_gcd(&modulus)
            .x
            .rem_euclid(modulus),
    )
    .expect("local inverse fits u64")
}
