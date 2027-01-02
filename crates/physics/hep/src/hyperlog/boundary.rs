use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{CompactPoly, RationalFunction, RationalFunctionError, integer_gcd};
use symrs_core::{Expr, ExprView};

use super::algebra::HyperlogWord;
use super::rational::{Kernel, RationalKernelError, integer};

#[derive(Clone, Copy)]
pub(super) enum Endpoint {
    Zero,
    Infinity,
}

pub(super) struct Boundary {
    endpoint: Endpoint,
    coefficients: BTreeMap<(i32, usize, Vec<Expr>), RationalFunction>,
}

impl Boundary {
    pub(super) fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint,
            coefficients: BTreeMap::new(),
        }
    }

    pub(super) fn accumulate(
        &mut self,
        coefficient: &RationalFunction,
        constants: &[Expr],
        kernel: &Kernel,
        letters: &[RationalFunction],
    ) -> Result<(), RationalKernelError> {
        let first = first_power(kernel, self.endpoint);
        if first > 0 {
            return Ok(());
        }
        let rational = kernel_series(kernel, self.endpoint, first)?;
        let hyperlog = hyperlog_series(letters, self.endpoint, -first)?;
        for ((power, log, word), value) in hyperlog {
            symrs_core::check_cancelled()?;
            let mut basis = constants.to_vec();
            if !word.is_empty() {
                let point = Expr::integer(1);
                let word = HyperlogWord::new(word);
                let constant = if word.weight() == 1 {
                    word.to_expr(&point)
                } else {
                    word.to_formal_expr(&point)
                };
                basis.push(constant);
                basis.sort_unstable();
            }
            for (shift, factor) in rational.iter().enumerate() {
                let degree = first + shift as i32 + power;
                if degree <= 0 {
                    combine(
                        &mut self.coefficients,
                        (degree, log, basis.clone()),
                        coefficient.mul(&value)?.mul(factor)?,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn consolidate_logs(&mut self) -> Result<(), RationalKernelError> {
        let mut normalized = Vec::new();
        for ((power, log, atoms), coefficient) in std::mem::take(&mut self.coefficients) {
            symrs_core::check_cancelled()?;
            let atoms = atoms
                .into_iter()
                .map(normalize_endpoint_atom)
                .collect::<Result<Vec<_>, _>>()?;
            for (factors, scalar) in endpoint_products(&atoms)? {
                normalized.push((
                    power,
                    log,
                    factors,
                    coefficient.mul(&RationalFunction::from_rational(scalar))?,
                ));
            }
        }
        let generators = gcd_free_basis(normalized.iter().flat_map(|(_, _, constants, _)| {
            constants
                .iter()
                .filter_map(rational_log)
                .flat_map(|arg| [arg.numer(), arg.denom()])
        }))?;
        for (power, log, atoms, coefficient) in normalized {
            symrs_core::check_cancelled()?;
            for (factors, value) in expand_atoms(&atoms, coefficient, |atom| {
                rational_log(atom).map_or_else(
                    || vec![(atom.clone(), 1)],
                    |argument| expand_log(argument, &generators),
                )
            })? {
                combine(&mut self.coefficients, (power, log, factors), value)?;
            }
        }
        Ok(())
    }

    pub(super) fn divergence(&self) -> Result<Option<(i32, usize)>, RationalKernelError> {
        let terms = self
            .coefficients
            .iter()
            .filter(|((power, log, _), _)| *power < 0 || *log > 0);
        // On the real chamber ln(r) = ln|r|. A GCD-free basis certifies
        // cancellation of log-products without choosing signs of symbolic factors.
        let logs = divergent_log_basis(terms.clone().flat_map(|((_, _, atoms), _)| atoms))?;
        let mut coefficients = BTreeMap::new();
        for ((power, log, atoms), coefficient) in terms {
            symrs_core::check_cancelled()?;
            for (factors, value) in expand_atoms(atoms, coefficient.clone(), |atom| {
                logs.get(atom)
                    .cloned()
                    .unwrap_or_else(|| vec![(LogAtom::Value(atom.clone()), 1)])
            })? {
                combine(&mut coefficients, (*power, *log, factors), value)?;
            }
        }
        Ok(coefficients
            .into_keys()
            .next()
            .map(|(power, log, _)| (power, log)))
    }

    pub(super) fn finite_part(self) -> Result<Expr, RationalFunctionError> {
        self.coefficients
            .into_iter()
            .filter(|((power, log, _), _)| *power == 0 && *log == 0)
            .map(|((_, _, basis), coefficient)| {
                Ok(Expr::mul(
                    std::iter::once(coefficient.to_expr()?).chain(basis),
                ))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Expr::add)
    }
}

type EndpointProducts = Vec<(Vec<Expr>, BigRational)>;

fn endpoint_products(factors: &[Expr]) -> Result<EndpointProducts, RationalKernelError> {
    let mut terms = vec![(Vec::new(), BigRational::one())];
    for factor in factors {
        let image = endpoint_expression(factor)?;
        let mut next = Vec::new();
        for (left, scale) in terms {
            for (right, other) in &image {
                symrs_core::check_cancelled()?;
                let atoms = left.iter().chain(right).cloned().collect();
                next.push((atoms, &scale * other));
            }
        }
        terms = next;
    }
    Ok(terms)
}

fn endpoint_expression(expression: &Expr) -> Result<EndpointProducts, RationalKernelError> {
    Ok(match expression.view() {
        ExprView::Rational(r) if r.is_zero() => Vec::new(),
        ExprView::Rational(r) => vec![(Vec::new(), r.clone())],
        ExprView::Add(terms) => {
            let mut result = Vec::new();
            for term in terms {
                result.extend(endpoint_expression(term)?);
            }
            result
        }
        ExprView::Mul(factors) => endpoint_products(factors)?,
        ExprView::Pow { base, exponent } if exponent.is_positive() => {
            let power = exponent
                .to_usize()
                .ok_or(RationalKernelError::EndpointCapacity)?;
            if !crate::fits_dense_buffer::<Expr>(&[power]) {
                return Err(RationalKernelError::EndpointCapacity);
            }
            let mut atoms = Vec::new();
            atoms
                .try_reserve_exact(power)
                .map_err(|_| RationalKernelError::EndpointCapacity)?;
            for _ in 0..power {
                symrs_core::check_cancelled()?;
                atoms.push(base.clone());
            }
            vec![(atoms, BigRational::one())]
        }
        _ => vec![(vec![expression.clone()], BigRational::one())],
    })
}

fn normalize_endpoint_atom(atom: Expr) -> Result<Expr, RationalFunctionError> {
    let ExprView::Function { function, args } = atom.view() else {
        return Ok(atom);
    };
    if !matches!((function.name(), args), ("Log", [_]) | ("G", [_, ..])) {
        return Ok(atom);
    }
    // The stage uses rational-function semantics; guard metadata inherited
    // from a containing product must not distinguish equal endpoint values.
    let mut normalized = Vec::with_capacity(args.len());
    for argument in args {
        match RationalFunction::from_expr_algebraic(argument) {
            Ok(value) => normalized.push(value.to_expr()?),
            Err(RationalFunctionError::UnsupportedExpression(_)) => return Ok(atom),
            Err(error) => return Err(error),
        }
    }
    if function.name() == "G"
        && let Some((point, letters)) = normalized.split_last()
        && normalized
            .iter()
            .all(|argument| argument.as_rational().is_some())
    {
        return Ok(HyperlogWord::new(letters.iter().cloned()).to_expr(point));
    }
    Ok(Expr::apply(function.name(), normalized))
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
enum LogAtom {
    Value(Expr),
    AbsolutePolynomial(Expr),
}

struct LogDivisors {
    scale: BigRational,
    numerator: CompactPoly,
    denominator: CompactPoly,
}

impl LogDivisors {
    fn from_atom(atom: &Expr) -> Result<Option<Self>, RationalFunctionError> {
        let Some(argument) = log_argument(atom) else {
            return Ok(None);
        };
        let rational = match RationalFunction::from_expr_algebraic(argument) {
            Ok(value) => value,
            Err(RationalFunctionError::UnsupportedExpression(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        if rational
            .as_rational()
            .is_some_and(|value| !value.is_positive())
        {
            return Ok(None);
        }
        let (numerator, n_clear) = CompactPoly::from_polynomial(rational.numerator());
        let (denominator, d_clear) = CompactPoly::from_polynomial(rational.denominator());
        let scale = BigRational::new(
            numerator.content().to_bigint() * d_clear,
            denominator.content().to_bigint() * n_clear,
        );
        Ok(Some(Self {
            scale,
            numerator: positive_primitive(numerator),
            denominator: positive_primitive(denominator),
        }))
    }

    fn expand(
        &self,
        integers: &BTreeSet<BigInt>,
        polynomials: &BTreeMap<Expr, CompactPoly>,
    ) -> Result<Vec<(LogAtom, i64)>, RationalFunctionError> {
        let mut terms = expand_log(&self.scale, integers)
            .into_iter()
            .map(|(atom, order)| (LogAtom::Value(atom), order))
            .collect::<Vec<_>>();
        for (polynomial, sign) in [(&self.numerator, 1), (&self.denominator, -1)] {
            let mut quotient = polynomial.clone();
            for (expression, divisor) in polynomials {
                let mut order = 0;
                while let Some(next) = quotient.div_exact(divisor)? {
                    quotient = next;
                    order += 1;
                }
                if order != 0 {
                    terms.push((
                        LogAtom::AbsolutePolynomial(expression.clone()),
                        sign * order,
                    ));
                }
            }
            debug_assert!(quotient.to_polynomial().to_expr().as_rational().is_some());
        }
        Ok(terms)
    }
}

fn divergent_log_basis<'a>(
    atoms: impl Iterator<Item = &'a Expr>,
) -> Result<BTreeMap<Expr, Vec<(LogAtom, i64)>>, RationalKernelError> {
    let mut logs = BTreeMap::new();
    for atom in atoms.collect::<BTreeSet<_>>() {
        symrs_core::check_cancelled()?;
        if let Some(log) = LogDivisors::from_atom(atom)? {
            logs.insert(atom.clone(), log);
        }
    }
    let integers = gcd_free_basis(
        logs.values()
            .flat_map(|log| [log.scale.numer(), log.scale.denom()]),
    )?;
    let mut polynomials = BTreeMap::new();
    for polynomial in logs
        .values()
        .flat_map(|log| [&log.numerator, &log.denominator])
    {
        insert_nonconstant(&mut polynomials, polynomial.clone());
    }
    while split_shared_factor(&mut polynomials)? {
        symrs_core::check_cancelled()?;
    }
    logs.into_iter()
        .map(|(atom, log)| Ok((atom, log.expand(&integers, &polynomials)?)))
        .collect()
}

fn split_shared_factor(
    basis: &mut BTreeMap<Expr, CompactPoly>,
) -> Result<bool, RationalFunctionError> {
    for (left_key, left) in basis.iter() {
        for (right_key, right) in basis.range((
            std::ops::Bound::Excluded(left_key),
            std::ops::Bound::Unbounded,
        )) {
            let gcd = positive_primitive(left.gcd_zp64(right)?);
            if gcd.to_polynomial().to_expr().as_rational().is_some() {
                continue;
            }
            let left_quotient = left.div_exact(&gcd)?.expect("certified GCD divides left");
            let right_quotient = right.div_exact(&gcd)?.expect("certified GCD divides right");
            let left_key = left_key.clone();
            let right_key = right_key.clone();
            basis.remove(&left_key);
            basis.remove(&right_key);
            for factor in [gcd, left_quotient, right_quotient] {
                insert_nonconstant(basis, positive_primitive(factor));
            }
            return Ok(true);
        }
    }
    Ok(false)
}

fn insert_nonconstant(basis: &mut BTreeMap<Expr, CompactPoly>, polynomial: CompactPoly) {
    let expression = polynomial.to_polynomial().to_expr();
    if expression.as_rational().is_none() {
        basis.insert(expression, polynomial);
    }
}

fn positive_primitive(polynomial: CompactPoly) -> CompactPoly {
    let polynomial = polynomial.primitive_part();
    if polynomial
        .to_polynomial()
        .terms()
        .next_back()
        .is_some_and(|(_, c)| c.is_negative())
    {
        polynomial.neg()
    } else {
        polynomial
    }
}

fn expand_atoms<'a, A: Clone + Ord>(
    atoms: impl IntoIterator<Item = &'a Expr>,
    coefficient: RationalFunction,
    mut images: impl FnMut(&Expr) -> Vec<(A, i64)>,
) -> Result<BTreeMap<Vec<A>, RationalFunction>, RationalKernelError> {
    let mut expansion = BTreeMap::from([(Vec::new(), coefficient)]);
    for atom in atoms {
        let mut next = BTreeMap::new();
        let factors = images(atom);
        for (word, coefficient) in expansion {
            symrs_core::check_cancelled()?;
            // Collect equal products at every step instead of storing all permutations.
            for (factor, order) in &factors {
                let position = word.partition_point(|entry| entry < factor);
                let mut product = word.clone();
                product.insert(position, factor.clone());
                combine(&mut next, product, coefficient.mul(&integer(*order))?)?;
            }
        }
        expansion = next;
    }
    Ok(expansion)
}

fn rational_log(atom: &Expr) -> Option<&BigRational> {
    log_argument(atom)?
        .as_rational()
        .filter(|value| value.is_positive())
}

fn log_argument(atom: &Expr) -> Option<&Expr> {
    let ExprView::Function {
        function,
        args: [argument],
    } = atom.view()
    else {
        return None;
    };
    (function.name() == "Log").then_some(argument)
}

fn gcd_free_basis<'a>(
    arguments: impl Iterator<Item = &'a BigInt>,
) -> Result<BTreeSet<BigInt>, symrs_core::Cancelled> {
    let mut basis = arguments
        .filter(|factor| !factor.is_one())
        .cloned()
        .collect::<BTreeSet<_>>();
    // Repeated gcd splits yield pairwise coprime generators without a prime
    // factorization, even for large exact rational logarithm arguments.
    loop {
        symrs_core::check_cancelled()?;
        let common = basis.iter().enumerate().find_map(|(i, a)| {
            basis.iter().skip(i + 1).find_map(|b| {
                let g = integer_gcd(a, b);
                (!g.is_one()).then(|| (a.clone(), b.clone(), g))
            })
        });
        let Some((a, b, common)) = common else {
            return Ok(basis);
        };
        basis.remove(&a);
        basis.remove(&b);
        basis.extend(
            [&a / &common, &b / &common, common]
                .into_iter()
                .filter(|factor| !factor.is_one()),
        );
    }
}

fn expand_log(argument: &BigRational, generators: &BTreeSet<BigInt>) -> Vec<(Expr, i64)> {
    let mut numerator = argument.numer().clone();
    let mut denominator = argument.denom().clone();
    let mut result = Vec::new();
    for factor in generators {
        let mut exponent = 0;
        while (&numerator % factor).is_zero() {
            numerator /= factor;
            exponent += 1;
        }
        while (&denominator % factor).is_zero() {
            denominator /= factor;
            exponent -= 1;
        }
        if exponent != 0 {
            result.push((
                Expr::apply("Log", [Expr::integer(factor.clone())]),
                exponent,
            ));
        }
    }
    assert!(
        numerator.is_one() && denominator.is_one(),
        "complete gcd-free basis"
    );
    result
}

type WordSeries = BTreeMap<(i32, usize, Vec<Expr>), RationalFunction>;

fn first_power(kernel: &Kernel, endpoint: Endpoint) -> i32 {
    match (kernel, endpoint) {
        (Kernel::Power(power), Endpoint::Zero) => *power,
        (Kernel::Power(power), Endpoint::Infinity) => -*power,
        (Kernel::Pole { .. }, Endpoint::Zero) => 0,
        (Kernel::Pole { order, .. }, Endpoint::Infinity) => *order as i32,
    }
}

fn kernel_series(
    kernel: &Kernel,
    endpoint: Endpoint,
    first: i32,
) -> Result<Vec<RationalFunction>, RationalKernelError> {
    let Kernel::Pole { root, order } = kernel else {
        return Ok(vec![RationalFunction::one()]);
    };
    let ratio = match endpoint {
        Endpoint::Zero => root.reciprocal()?,
        Endpoint::Infinity => root.clone(),
    };
    let mut coefficient = match endpoint {
        Endpoint::Zero => ratio.neg().pow(*order)?,
        Endpoint::Infinity => RationalFunction::one(),
    };
    let mut result = vec![coefficient.clone()];
    for index in 1..=i64::from(-first) {
        symrs_core::check_cancelled()?;
        coefficient = coefficient
            .mul(&ratio)?
            .mul(&integer(i64::from(*order) + index - 1))?
            .div(&integer(index))?;
        result.push(coefficient.clone());
    }
    Ok(result)
}

fn hyperlog_series(
    letters: &[RationalFunction],
    endpoint: Endpoint,
    limit: i32,
) -> Result<WordSeries, RationalKernelError> {
    symrs_core::check_cancelled()?;
    let Some((first, rest)) = letters.split_first() else {
        return Ok(BTreeMap::from([(
            (0, 0, Vec::new()),
            RationalFunction::one(),
        )]));
    };
    let tail = hyperlog_series(rest, endpoint, limit)?;
    let mut result = match endpoint {
        Endpoint::Zero => BTreeMap::new(),
        Endpoint::Infinity => infinity_value(letters)?
            .into_iter()
            .map(|(word, coefficient)| ((0, 0, word), coefficient))
            .collect(),
    };
    let log_derivative = match endpoint {
        Endpoint::Zero if first.is_zero() => integer(1),
        Endpoint::Zero => integer(0),
        Endpoint::Infinity => integer(-1),
    };
    let mut kernels = vec![(-1, log_derivative)];
    if !first.is_zero() && limit > 0 {
        let ratio = match endpoint {
            Endpoint::Zero => first.reciprocal()?,
            Endpoint::Infinity => first.clone(),
        };
        let mut coefficient = ratio.neg();
        for degree in 0..limit {
            symrs_core::check_cancelled()?;
            kernels.push((degree, coefficient.clone()));
            coefficient = coefficient.mul(&ratio)?;
        }
    }
    for ((power, log, word), value) in tail {
        symrs_core::check_cancelled()?;
        for (shift, kernel) in &kernels {
            symrs_core::check_cancelled()?;
            if *shift >= limit - power {
                break;
            }
            if kernel.is_zero() {
                continue;
            }
            let integrated_power = power + shift + 1;
            let coefficient = value.mul(kernel)?;
            integrate_monomial(&mut result, integrated_power, log, &word, coefficient)?;
        }
    }
    Ok(result)
}

fn integrate_monomial(
    output: &mut WordSeries,
    power: i32,
    log: usize,
    word: &[Expr],
    mut coefficient: RationalFunction,
) -> Result<(), RationalFunctionError> {
    if power == 0 {
        let coefficient = coefficient.div(&integer((log + 1) as i64))?;
        return combine(output, (0, log + 1, word.to_vec()), coefficient);
    }
    let divisor = integer(i64::from(power));
    coefficient = coefficient.div(&divisor)?;
    for log_degree in (0..=log).rev() {
        combine(
            output,
            (power, log_degree, word.to_vec()),
            coefficient.clone(),
        )?;
        coefficient = coefficient
            .mul(&integer(-(log_degree as i64)))?
            .div(&divisor)?;
    }
    Ok(())
}

/// Constant term of `G(letters; x)` at positive infinity, in words at one.
pub(super) fn infinity_value(
    letters: &[RationalFunction],
) -> Result<BTreeMap<Vec<Expr>, RationalFunction>, RationalKernelError> {
    // x=t/(1-t) preserves the tangential basepoint at zero and maps
    // dlog(x-a) to dlog(t-a/(1+a)) - dlog(t-1).
    let one = RationalFunction::one();
    let mut words = vec![(Vec::new(), 1)];
    for letter in letters {
        let denominator = one.add(letter)?;
        let mut next = Vec::new();
        for (mut word, sign) in words {
            symrs_core::check_cancelled()?;
            if !denominator.is_zero() {
                let mut mapped = word.clone();
                mapped.push(letter.div(&denominator)?.to_expr()?);
                next.push((mapped, sign));
            }
            word.push(Expr::integer(1));
            next.push((word, -sign));
        }
        words = next;
    }
    let mut result = BTreeMap::new();
    for (word, sign) in words {
        regularize_one(&mut result, word, integer(sign))?;
    }
    Ok(result)
}

fn regularize_one(
    output: &mut BTreeMap<Vec<Expr>, RationalFunction>,
    mut word: Vec<Expr>,
    coefficient: RationalFunction,
) -> Result<(), RationalKernelError> {
    symrs_core::check_cancelled()?;
    let one = Expr::integer(1);
    let leading = word.iter().take_while(|letter| **letter == one).count();
    if leading == 0 {
        if !word.is_empty() && word.iter().all(|letter| *letter == Expr::integer(0)) {
            return Ok(());
        }
        return Ok(combine(output, word, coefficient)?);
    }
    if leading == word.len() {
        return Ok(());
    }
    // The shuffle of [1] with the tail has zero constant part at t=1.
    word.remove(0);
    let factor = coefficient.neg().div(&integer(leading as i64))?;
    for index in leading..=word.len() {
        let mut inserted = word.clone();
        inserted.insert(index, one.clone());
        regularize_one(output, inserted, factor.clone())?;
    }
    Ok(())
}

fn combine<K: Ord>(
    output: &mut BTreeMap<K, RationalFunction>,
    key: K,
    value: RationalFunction,
) -> Result<(), RationalFunctionError> {
    if !value.is_zero() {
        match output.entry(key) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(value);
            }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                let sum = entry.get().add(&value)?;
                if sum.is_zero() {
                    entry.remove();
                } else {
                    entry.insert(sum);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_power_expansion_respects_representation_not_default_weight() {
        let log = Expr::apply("Log", [Expr::integer(2)]);
        let power = Expr::pow(log.clone(), 11).unwrap();
        assert_eq!(
            endpoint_expression(&power).unwrap(),
            vec![(vec![log.clone(); 11], BigRational::one())]
        );
        let oversized = Expr::pow(log, BigInt::from(usize::MAX)).unwrap();
        assert!(matches!(
            endpoint_expression(&oversized),
            Err(RationalKernelError::EndpointCapacity)
        ));
    }

    #[test]
    fn endpoint_series_preserves_timeout_errors() {
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            hyperlog_series(&[integer(-1)], Endpoint::Zero, 257)
        });
        assert!(
            matches!(result, Err(RationalKernelError::Cancelled(reason)) if reason.is_timeout())
        );
    }
}
