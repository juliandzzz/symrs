//! Buchberger strict representations in the certificate’s coordinate order.

use std::cmp::Ordering;

use num_rational::BigRational;
use symrs::{Polynomial, Symbol};
use symrs_core::check_cancelled;

use super::{InvalidWitness, Order, Replay, Result, SparsePolynomial, expand, powers};
use crate::polynomial::Work;

impl Replay {
    pub(super) fn buchberger(
        &mut self,
        variables: &[Symbol],
        basis: &[SparsePolynomial],
        order: Order,
        cofactors: &[SparsePolynomial],
        pairs: &[Vec<usize>],
    ) -> Result<()> {
        let generators = expand(basis, variables)?;
        let leads = basis
            .iter()
            .map(|g| order.leading(g, variables.len()))
            .collect::<Result<Vec<_>>>()?;
        let mut rows = pairs.iter();
        for (i, f) in leads.iter().enumerate() {
            for (j, g) in leads.iter().enumerate().skip(i + 1) {
                check_cancelled()?;
                let row = rows.next().ok_or(InvalidWitness("missing critical pair"))?;
                let lcm: Vec<_> = f
                    .powers
                    .iter()
                    .zip(&g.powers)
                    .map(|(&a, &b)| a.max(b))
                    .collect();
                let a = f.multiple(&mut self.work, variables, &lcm, &generators[i])?;
                let b = g.multiple(&mut self.work, variables, &lcm, &generators[j])?;
                let s = self.work.sub(&a, &b)?;
                self.row(&generators, row, &s)?;
                for (&index, lead) in row.iter().zip(&leads) {
                    order.check_strict(&cofactors[index], lead, &lcm)?;
                }
            }
        }
        if rows.next().is_some() {
            return Err(InvalidWitness("extra critical pair"));
        }
        Ok(())
    }
}

impl Order {
    fn leading(self, p: &SparsePolynomial, width: usize) -> Result<Lead<'_>> {
        let mut best: Option<Lead<'_>> = None;
        for t in &p.0 {
            check_cancelled()?;
            let powers = powers(t, width);
            if best
                .as_ref()
                .is_none_or(|b| self.compare(&powers, &b.powers).is_gt())
            {
                best = Some(Lead {
                    powers,
                    coefficient: &t.c.0,
                });
            }
        }
        best.ok_or(InvalidWitness("zero Gröbner basis element"))
    }

    // Test the summands before cancellation: S itself is always below its LCM.
    fn check_strict(self, c: &SparsePolynomial, lead: &Lead<'_>, lcm: &[u32]) -> Result<()> {
        for term in &c.0 {
            check_cancelled()?;
            let mut product = lead.powers.clone();
            for &(i, e) in &term.e {
                product[i] = product[i]
                    .checked_add(e)
                    .ok_or(InvalidWitness("monomial exponent overflow"))?;
            }
            if !self.compare(&product, lcm).is_lt() {
                return Err(InvalidWitness(
                    "critical pair representation not strictly below its lcm",
                ));
            }
        }
        Ok(())
    }

    fn compare(self, a: &[u32], b: &[u32]) -> Ordering {
        match self {
            Self::Lex => a.cmp(b),
            Self::Grevlex => {
                // Even usize::MAX u32 exponents fit in a u128 total degree.
                let degree = |v: &[u32]| v.iter().copied().map(u128::from).sum::<u128>();
                degree(a)
                    .cmp(&degree(b))
                    .then_with(|| b.iter().rev().cmp(a.iter().rev()))
            }
        }
    }
}

struct Lead<'a> {
    powers: Vec<u32>,
    coefficient: &'a BigRational,
}

impl Lead<'_> {
    fn multiple(
        &self,
        work: &mut Work,
        variables: &[Symbol],
        lcm: &[u32],
        p: &Polynomial,
    ) -> Result<Polynomial> {
        let shift: Vec<_> = lcm.iter().zip(&self.powers).map(|(l, e)| l - e).collect();
        let monomial = work.monomial(variables, &shift)?;
        let multiplier = work.scale(&monomial, self.coefficient.recip())?;
        Ok(work.mul(p, &multiplier)?)
    }
}
