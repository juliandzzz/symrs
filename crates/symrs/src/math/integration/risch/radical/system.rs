//! Clear denominators once per differential block and compare sparse monomial
//! coefficients, without ever introducing symbolic unknowns into the field.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs_algebra::{Polynomial, SparseMatrixLimits, SparseRationalFunctionMatrix};
use symrs_core::check_cancelled;

use crate::math::RationalFunctionError;
use crate::{Expr, RationalFunction as Function, Symbol};

use super::{Poly, Result, RischLimits, RischUnsupported, Tower, scalar, units, univariate};

pub(super) struct Bounds {
    denominator: Poly,
    poles: Poly,
    weight: i128,
    sheets: BTreeSet<u32>,
    monomials: BTreeSet<Vec<u32>>,
    constants: BTreeSet<Vec<u32>>,
}

impl Bounds {
    pub(super) fn integrate(tower: &Tower<'_>, source: &Function) -> Result<Option<Expr>> {
        let bounds = Bounds::derive(tower, source)?;
        let mut blocks = Vec::new();
        for powers in &bounds.monomials {
            for &sheet in &bounds.sheets {
                if let Some(degree) = bounds.degree(tower, sheet)? {
                    blocks.push(block(tower, &bounds.denominator, powers, sheet, degree)?);
                }
            }
        }
        // A degree-one rise in a primitive is possible only in the kernel of
        // the coefficient derivation: e.g. t^k Dt integrates to t^(k+1)/(k+1).
        for powers in &bounds.constants {
            blocks.push(block(tower, &Poly::one(), powers, 0, 0)?);
        }
        for (expression, derivative) in
            units::logarithms(tower, &bounds.poles, bounds.sheets.contains(&0))?
        {
            blocks.push(Block {
                expression,
                derivative,
                factor: Function::zero(),
                degree: 0,
            });
        }
        solve(tower, &blocks, source)
    }

    fn derive(tower: &Tower<'_>, source: &Function) -> Result<Self> {
        let mut poles = univariate(source.denominator(), tower.x, tower.limits)?;
        let d = poles.degree().expect("nonzero denominator");
        let n = i128::from(tower.degree());
        let m = tower.q.degree().unwrap_or(0) as i128;
        let numerator = source.numerator();
        let power = |powers: &[u32], v: &Symbol| {
            numerator
                .variables()
                .iter()
                .position(|s| s == v)
                .map_or(0, |i| powers[i])
        };
        let mut weight = 0;
        let mut monomials = BTreeSet::new();
        let mut sheets = BTreeSet::new();
        for (powers, _) in numerator.terms() {
            check_cancelled()?;
            let k = power(powers, tower.x);
            let j = tower
                .field
                .simple_root()?
                .map_or(0, |r| power(powers, &r.symbol));
            sheets.insert(j);
            // At infinity x has weight n and y has weight deg(q). Integration
            // raises the weight by n, with constants allowed at weight zero.
            weight = weight.max(n * (i128::from(k) - d as i128 + 1) + i128::from(j) * m);
            monomials.insert(
                tower
                    .generators
                    .iter()
                    .map(|g| power(powers, &g.symbol))
                    .collect::<Vec<_>>(),
            );
        }
        for generator in &tower.generators {
            let den = univariate(generator.growth.denominator(), tower.x, tower.limits)?;
            poles = lcm(&poles, &den)?;
            if let Some(root) = tower.field.simple_root()?
                && generator
                    .growth
                    .numerator()
                    .variables()
                    .contains(&root.symbol)
            {
                for j in 0..root.degree {
                    check_cancelled()?;
                    sheets.insert(j);
                }
            }
        }
        // A pole of order e costs e-1 in the rational part. Repeated roots
        // of q can additionally cancel poles against powers of the sheet.
        let repeated = tower.q.gcd(&tower.q.derivative());
        let denominator = poles
            .gcd(&poles.derivative())
            .try_mul(&repeated)
            .map_err(RationalFunctionError::from)?;
        weight += n * denominator.degree().unwrap_or(0) as i128;
        let mut constants = BTreeSet::new();
        let mut pending = monomials.iter().cloned().collect::<Vec<_>>();
        while let Some(powers) = pending.pop() {
            check_cancelled()?;
            for (i, generator) in tower.generators.iter().enumerate() {
                if generator.exponential {
                    continue;
                }
                if powers[i] != 0 {
                    let mut lower = powers.clone();
                    lower[i] -= 1;
                    if monomials.insert(lower.clone()) {
                        pending.push(lower);
                    }
                }
                let mut upper = powers.clone();
                upper[i] = upper[i]
                    .checked_add(1)
                    .ok_or(RischUnsupported::Limit("primitive degree"))?;
                if upper[i] as usize <= tower.limits.max_degree {
                    constants.insert(upper);
                }
            }
        }
        constants.retain(|p| !monomials.contains(p));
        Ok(Self {
            denominator,
            poles,
            weight,
            sheets,
            monomials,
            constants,
        })
    }

    fn degree(&self, tower: &Tower<'_>, sheet: u32) -> Result<Option<u32>> {
        let remaining = self.weight - i128::from(sheet) * tower.q.degree().unwrap_or(0) as i128;
        if remaining < 0 {
            return Ok(None);
        }
        let degree = u32::try_from(remaining / i128::from(tower.degree()))
            .map_err(|_| RischUnsupported::Limit("radical numerator degree"))?;
        if degree as usize > tower.limits.max_degree
            || degree as usize > tower.limits.max_rde_degree
        {
            return Err(RischUnsupported::Limit("radical numerator degree").into());
        }
        Ok(Some(degree))
    }
}

struct Block {
    expression: Expr,
    derivative: Function,
    factor: Function,
    degree: u32,
}

fn block(
    tower: &Tower<'_>,
    denominator: &Poly,
    powers: &[u32],
    sheet: u32,
    degree: u32,
) -> Result<Block> {
    check_cancelled()?;
    let den = denominator.to_polynomial(tower.x);
    let mut expression = Expr::pow(den.to_expr(), -1)?;
    let mut factor = Function::from_polynomial(den).reciprocal()?;
    let mut growth = denominator
        .derivative()
        .neg()
        .to_rational_function(denominator, tower.x)?;
    if sheet != 0 {
        let root = tower.field.simple_root()?.expect("nonzero sheet");
        expression *= Expr::pow(root.expression.clone(), sheet)?;
        factor = factor.mul(&Function::variable(root.symbol.clone()).pow(sheet)?)?;
        let ratio = Function::from_rational(BigRational::new(sheet.into(), root.degree.into()));
        let logarithmic = tower
            .q
            .derivative()
            .to_rational_function(&tower.q, tower.x)?;
        growth = growth.add(&ratio.mul(&logarithmic)?)?;
    }
    for (&power, generator) in powers.iter().zip(&tower.generators) {
        if power == 0 {
            continue;
        }
        let t = Function::variable(generator.symbol.clone());
        expression *= Expr::pow(generator.atom.clone(), power)?;
        factor = factor.mul(&t.pow(power)?)?;
        let mut term = scalar(power).mul(&generator.growth)?;
        if !generator.exponential {
            term = term.div(&t)?;
        }
        growth = growth.add(&term)?;
    }
    let derivative = tower.field.reduce(factor.mul(&growth)?)?;
    Ok(Block {
        expression,
        derivative,
        factor,
        degree,
    })
}

fn lcm(a: &Poly, b: &Poly) -> Result<Poly> {
    let extra = b.exact_quotient(&a.gcd(b)).expect("the GCD divides b");
    Ok(a.try_mul(&extra).map_err(RationalFunctionError::from)?)
}

fn solve(tower: &Tower<'_>, blocks: &[Block], source: &Function) -> Result<Option<Expr>> {
    let mut common = univariate(source.denominator(), tower.x, tower.limits)?;
    for block in blocks {
        for part in [&block.factor, &block.derivative] {
            common = lcm(
                &common,
                &univariate(part.denominator(), tower.x, RischLimits::unbounded())?,
            )?;
        }
    }
    let multiplier = Function::from_polynomial(common.to_polynomial(tower.x));
    let clear = |f: &Function| f.mul(&multiplier)?.to_polynomial();
    let mut columns = Columns::default();
    let mut width = 0;
    for block in blocks {
        let derivative = clear(&block.derivative)?;
        let factor = clear(&block.factor)?;
        // D(x^k b) = x^k Db + k x^(k-1) b. Shift sparse rows, not polynomials.
        for k in 0..=block.degree {
            check_cancelled()?;
            columns.insert(width, &derivative, tower.x, k, 1)?;
            if k != 0 {
                columns.insert(width, &factor, tower.x, k - 1, k)?;
            }
            width += 1;
        }
    }
    columns.insert(width, &clear(source)?, tower.x, 0, 1)?;
    let limits = SparseMatrixLimits::unbounded();
    let matrix = SparseRationalFunctionMatrix::from_triplets_with_limits(
        columns.rows.len(),
        width + 1,
        columns.entries,
        limits,
    )?;
    let kernel = matrix.nullspace_basis_with_limits(limits)?;
    let Some((_, column, rhs)) = kernel.iter_nonzero().find(|&(row, _, _)| row == width) else {
        return Ok(None);
    };
    let scale = rhs.neg().reciprocal()?;
    let mut offset = 0;
    let mut terms = Vec::new();
    for block in blocks {
        let mut coefficients = Vec::new();
        for k in 0..=block.degree {
            if let Some(c) = kernel.get(offset, column) {
                let value = c
                    .mul(&scale)?
                    .as_rational()
                    .expect("rational coefficient matrix");
                let coefficient = Expr::from(value);
                coefficients.push(if k == 0 {
                    coefficient
                } else {
                    coefficient * Expr::pow(Expr::from(tower.x), k)?
                });
            }
            offset += 1;
        }
        if !coefficients.is_empty() {
            terms.push(&block.expression * Expr::add(coefficients));
        }
    }
    Ok(Some(Expr::add(terms)))
}

#[derive(Default)]
struct Columns {
    rows: BTreeMap<Vec<(Symbol, u32)>, usize>,
    entries: Vec<(usize, usize, Function)>,
}

impl Columns {
    fn insert(
        &mut self,
        column: usize,
        polynomial: &Polynomial,
        x: &Symbol,
        shift: u32,
        scale: u32,
    ) -> Result<()> {
        for (powers, coefficient) in polynomial.terms() {
            let mut key = Vec::new();
            let mut degree = shift;
            for (symbol, &power) in polynomial.variables().iter().zip(powers) {
                if symbol == x {
                    degree = degree
                        .checked_add(power)
                        .ok_or(RischUnsupported::Limit("matrix degree"))?;
                } else if power > 0 {
                    key.push((symbol.clone(), power));
                }
            }
            key.push((x.clone(), degree));
            let next = self.rows.len();
            let row = *self.rows.entry(key).or_insert(next);
            self.entries.push((
                row,
                column,
                Function::from_rational(coefficient * num_bigint::BigInt::from(scale)),
            ));
        }
        Ok(())
    }
}
