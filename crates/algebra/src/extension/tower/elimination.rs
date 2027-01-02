//! Log-side LLL, exact verification, and elimination in definition order.

use super::evaluation::{Balls, Involved, enclose};
use super::proof::Rules;
use super::*;
use crate::extension::{integer_relation_candidates, integer_relation_residual};
use crate::linear::normal_forms::{
    DenseMatrix, NormalFormError, NormalFormLimits, integer_row_hermite_form_with_limits,
};

/// The exact pair (l, exp(l)). A logarithm here need not be principal.
struct Entry {
    symbol: Symbol,
    kind: Kind,
    log: Fraction,
    exp: Fraction,
}

impl TowerContext {
    fn verify_relation(
        &self,
        relation: &Candidate<'_>,
        rules: &Rules,
        residual: &ComplexBall,
        balls: &Balls,
        p: BinaryPrecision,
    ) -> AlgebraResult<Option<Fraction>> {
        let top = &relation.entries[0];
        let equal = |a: &Fraction, b: &Fraction| -> AlgebraResult<bool> {
            let difference = rules.reduce(&a.sub(b).map_err(formal)?)?;
            Ok(self.algebraic_zero(difference.numerator())?.is_true())
        };
        let log = relation.log_image()?;
        match &top.kind {
            Kind::Period => Ok(None),
            Kind::Exp => {
                if !equal(&top.log, &log)? {
                    return Ok(None);
                }
                Ok(Some(relation.exp_image()?))
            }
            Kind::Log | Kind::Angle => {
                // Once exponentiation gives 1 the difference is in 2πi Z.
                // A certified |Im| < 6 therefore singles out the zero lift.
                if residual.imaginary().abs().upper() >= BigInt::from(6).into()
                    || !equal(
                        &top.exp.pow(relation.n).map_err(formal)?,
                        &relation.exp_image()?,
                    )?
                {
                    return Ok(None);
                }
                if matches!(top.kind, Kind::Angle) {
                    let twice_i = integer(2).mul(&self.i().value).map_err(formal)?;
                    return Ok(Some(log.div(&twice_i).map_err(formal)?));
                }
                Ok(Some(log))
            }
            Kind::Lambert(z) => {
                // (log * exp(log))^n = z^n verified below the W generator.
                let power = log
                    .pow(relation.n)
                    .map_err(formal)?
                    .mul(&relation.exp_image()?)
                    .map_err(formal)?;
                if !equal(&power, &z.pow(relation.n).map_err(formal)?)? {
                    return Ok(None);
                }
                let candidate = enclose(&log, balls, p)?;
                if relation.n > 1 {
                    let ratio = candidate
                        .mul(&candidate.exp().map_err(numeric)?)
                        .div(&enclose(z, balls, p)?)
                        .map_err(numeric)?;
                    // The nearest distinct n-th root of unity is at distance >= 4/n.
                    if ratio
                        .sub(&ComplexBall::one(p))
                        .abs()
                        .mul_int(relation.n)
                        .upper()
                        >= BigInt::from(4).into()
                    {
                        return Ok(None);
                    }
                }
                // The derivative averaged along the segment joining two roots
                // must vanish. Excluding zero on the convex hull proves identity.
                let hull = candidate.hull(&enclose(&top.log, balls, p)?);
                let derivative = hull
                    .add(&ComplexBall::one(p))
                    .mul(&hull.exp().map_err(numeric)?);
                Ok((!derivative.contains_zero()).then_some(log))
            }
        }
    }
}

enum Kind {
    Period,
    Log,
    Angle,
    Exp,
    Lambert(Fraction),
}

impl TowerContext {
    pub(super) fn eliminate(
        &self,
        involved: &Involved<'_>,
        balls: &Balls,
        p: BinaryPrecision,
        rules: &mut Rules,
    ) -> AlgebraResult<bool> {
        let mut entries = Vec::new();
        let mut values = Vec::new();
        // Newest first: HNF chooses the smallest possible positive power
        // of each leading generator. Verify the pivots in the opposite order.
        for (symbol, g) in involved.iter().rev() {
            check_cancelled()?;
            let Some(entry) = Entry::from_generator(symbol, g)? else {
                continue;
            };
            match enclose(&entry.log, balls, p) {
                Ok(value) => {
                    entries.push(entry);
                    values.push(value);
                }
                Err(AlgebraError::Unable(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        if entries.is_empty() || entries.iter().all(|e| matches!(e.kind, Kind::Period)) {
            return Ok(false);
        }
        let mut rows = integer_relation_candidates(&values)?;
        let height = (p.bits() as usize / 2 / values.len()).max(3) as u64;
        rows.retain(|row| row.iter().all(|x| x.bits() <= height));
        if rows.len() > 1 {
            let mut pivots = hermite_rows(&rows, values.len())?;
            // An unproved near-relation can spoil a true relation in HNF.
            // Retain original reduced rows as independent alternatives.
            pivots.append(&mut rows);
            rows = pivots;
        }
        let mut changed = false;
        for mut row in rows {
            check_cancelled()?;
            let Some(j) = row.iter().position(|c| !c.is_zero()) else {
                continue;
            };
            let top = &entries[j];
            if matches!(top.kind, Kind::Period)
                || row.iter().any(|c| {
                    c.magnitude()
                        .to_u32()
                        .is_none_or(|n| n > self.limits.max_relation_power)
                })
            {
                continue;
            }
            if row[j].is_negative() {
                for c in &mut row {
                    *c = -std::mem::take(c);
                }
            }
            let n = magnitude(&row[j])?;
            let degree = if matches!(top.kind, Kind::Exp) { n } else { 1 };
            if !rules.improves(&top.symbol, degree) {
                continue;
            }
            let residual = integer_relation_residual(&values, &row)?;
            if !residual.contains_zero() {
                continue;
            }
            let relation = Candidate {
                entries: &entries[j..],
                coefficients: &row[j..],
                n,
            };
            match self.verify_relation(&relation, rules, &residual, balls, p) {
                Ok(Some(rhs)) => {
                    rules.record(top.symbol.clone(), degree, rhs);
                    changed = true;
                }
                Ok(None) | Err(AlgebraError::Unable(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(changed)
    }
}

impl Entry {
    fn from_generator(symbol: &Symbol, generator: &Generator) -> AlgebraResult<Option<Self>> {
        let x = Fraction::variable(symbol.clone());
        let i = Fraction::variable(Symbol::from("_i"));
        let twice_i = || i.mul(&integer(2)).map_err(formal);
        let (kind, log, exp) = match generator {
            Generator::Pi => (
                Kind::Period,
                twice_i()?.mul(&x).map_err(formal)?,
                Fraction::one(),
            ),
            Generator::Step(Operation::Exp, u) => (Kind::Exp, u.clone(), x),
            Generator::Step(Operation::Log, u) => (Kind::Log, x, u.clone()),
            Generator::Step(Operation::Atan, u) => {
                let iu = i.mul(u).map_err(formal)?;
                let plus = Fraction::one().add(&iu).map_err(formal)?;
                let minus = Fraction::one().sub(&iu).map_err(formal)?;
                (
                    Kind::Angle,
                    twice_i()?.mul(&x).map_err(formal)?,
                    plus.div(&minus).map_err(formal)?,
                )
            }
            Generator::Step(Operation::Lambert(_), z) => {
                let exp = z.div(&x).map_err(formal)?;
                (Kind::Lambert(z.clone()), x, exp)
            }
            _ => return Ok(None),
        };
        Ok(Some(Self {
            symbol: symbol.clone(),
            kind,
            log,
            exp,
        }))
    }
}

/// n*l_0 = -sum(c_j*l_j, j>0), n>0. The proposed equation is not
/// available during its own verification, only earlier certified rules are.
struct Candidate<'a> {
    entries: &'a [Entry],
    coefficients: &'a [BigInt],
    n: u32,
}

impl Candidate<'_> {
    fn log_image(&self) -> AlgebraResult<Fraction> {
        let mut sum = Fraction::zero();
        for (entry, c) in self.entries.iter().zip(self.coefficients).skip(1) {
            check_cancelled()?;
            if !c.is_zero() {
                let term = entry.log.mul(&integer(c.clone())).map_err(formal)?;
                sum = sum.sub(&term).map_err(formal)?;
            }
        }
        sum.div(&integer(self.n)).map_err(formal)
    }

    fn exp_image(&self) -> AlgebraResult<Fraction> {
        let mut product = Fraction::one();
        for (entry, c) in self.entries.iter().zip(self.coefficients).skip(1) {
            check_cancelled()?;
            if c.is_zero() || entry.exp.is_one() {
                continue;
            }
            let factor = entry.exp.pow(magnitude(c)?).map_err(formal)?;
            product = if c.is_negative() {
                product.mul(&factor)
            } else {
                product.div(&factor)
            }
            .map_err(formal)?;
        }
        Ok(product)
    }
}

fn magnitude(c: &BigInt) -> AlgebraResult<u32> {
    c.magnitude()
        .to_u32()
        .ok_or(AlgebraError::Unable("relation exponent overflow"))
}

fn hermite_rows(rows: &[Vec<BigInt>], columns: usize) -> AlgebraResult<Vec<Vec<BigInt>>> {
    let matrix = DenseMatrix::new(
        rows.len(),
        columns,
        rows.iter().flatten().cloned().collect(),
    )
    .map_err(|_| AlgebraError::Unable("relation matrix size"))?;
    let (h, _) = integer_row_hermite_form_with_limits(&matrix, NormalFormLimits::unbounded())
        .map_err(|e| match e {
            NormalFormError::Cancelled(reason) => reason.into(),
            _ => AlgebraError::Unable("relation row reduction"),
        })?;
    Ok(h.as_slice()
        .chunks_exact(columns)
        .rev()
        .map(<[_]>::to_vec)
        .collect())
}
