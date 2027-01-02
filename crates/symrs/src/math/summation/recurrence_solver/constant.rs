use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{ExactConstant, Expr, Symbol, free_symbols};

use crate::math::diffeq::higher_order_ode::{CharacteristicRoot, characteristic_roots};
use crate::math::{RationalFunction, SymbolicExprMatrix, univariate::UniPolynomial};

use super::{RecurrenceSolveError, fresh_symbols, scale};

use forcing::ForcingMode;

const MAX_DEGREE: usize = 128;

/// Closed form and exact integer evaluation of a constant-coefficient recurrence.
#[derive(Clone, Debug)]
pub struct LinearRecurrenceSolution {
    expression: Expr,
    constants: Vec<Symbol>,
    characteristic: UniPolynomial,
    initial_state: Vec<Expr>,
    particular: Vec<ForcingMode>,
}

impl LinearRecurrenceSolution {
    /// The closed form in the supplied index, including any free constants.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Independent initial values not fixed by the supplied conditions.
    pub fn arbitrary_constants(&self) -> &[Symbol] {
        &self.constants
    }

    /// Evaluates exactly without approximating characteristic roots. Backward evaluation
    /// is available when the coefficient at shift zero is nonzero. Index magnitudes
    /// above 16,384 return [`RecurrenceSolveError::IndexLimit`].
    pub fn value_at(&self, index: i64) -> Result<Expr, RecurrenceSolveError> {
        super::check_index(index.unsigned_abs())?;
        let weights = quotient_power(&self.characteristic, index)?;
        Ok(Expr::add([
            weighted_state(&weights, &self.initial_state),
            forcing::value_at(&self.particular, index)?,
        ]))
    }
}

fn check_initial_system_size(rows: usize, order: usize) -> Result<(), RecurrenceSolveError> {
    let entries = rows
        .checked_add(order)
        .and_then(|columns| rows.checked_mul(columns))
        .ok_or(RecurrenceSolveError::InitialSystemLimit)?;
    std::alloc::Layout::array::<Expr>(entries)
        .map_err(|_| RecurrenceSolveError::InitialSystemLimit)?;
    Ok(())
}

/// Solves `sum_j coeffs[j] * a(n+j) = forcing(n)` in ascending shift order.
///
/// The coefficients are rational. The forcing may be a sum of rational polynomials
/// times `Power(r,n)` for rational nonzero `r`, or `exp(b*n+c)` for rational `b,c`.
/// Initial values need not be consecutive. The closed form uses exact radicals or
/// algebraic roots and accepts nonnegative integer indices; if the constant
/// characteristic coefficient is nonzero it also accepts negative integer indices.
/// Initial indices must have magnitude at most 16,384 and the augmented initial
/// system dimensions must fit the address space.
pub fn rsolve_linear_constant(
    coeffs: &[Expr],
    forcing: &Expr,
    var: &Symbol,
    initial_conditions: &[(i64, Expr)],
) -> Result<LinearRecurrenceSolution, RecurrenceSolveError> {
    if coeffs.len() <= 1 {
        return Err(RecurrenceSolveError::InvalidOrder);
    }
    if coeffs.len() > MAX_DEGREE + 1 {
        return Err(RecurrenceSolveError::DegreeLimit(MAX_DEGREE));
    }
    let coefficients: Vec<_> = coeffs
        .iter()
        .map(|expr| {
            expr.as_rational()
                .filter(|_| expr.domain_conditions().is_empty())
                .cloned()
                .ok_or(RecurrenceSolveError::NonRationalCoefficient)
        })
        .collect::<Result<_, _>>()?;
    if coefficients.last().is_some_and(Zero::is_zero) {
        return Err(RecurrenceSolveError::InvalidOrder);
    }
    let characteristic = UniPolynomial::from_coefficients(coefficients.iter().cloned());
    let particular = forcing::solve(forcing, var, &coefficients)?;
    check_initial_system_size(initial_conditions.len(), coeffs.len() - 1)?;
    let mut occupied = free_symbols(forcing);
    occupied.insert(var.clone());
    for (point, value) in initial_conditions {
        super::check_index(point.unsigned_abs())?;
        let symbols = free_symbols(value);
        if symbols.contains(var) {
            return Err(RecurrenceSolveError::IndexDependentInitialValue);
        }
        occupied.extend(symbols);
    }
    let (initial_state, constants) =
        fit_initial_state(&characteristic, &particular, initial_conditions, &occupied)?;
    let index = Expr::symbol(var.name());
    let expression = Expr::add([
        render_homogeneous(&coefficients, &initial_state, &occupied, &index)?,
        Expr::add(particular.iter().map(|mode| mode.render(&index))),
    ]);
    Ok(LinearRecurrenceSolution {
        expression,
        constants,
        characteristic,
        initial_state,
        particular,
    })
}

fn fit_initial_state(
    characteristic: &UniPolynomial,
    particular: &[ForcingMode],
    conditions: &[(i64, Expr)],
    occupied: &BTreeSet<Symbol>,
) -> Result<(Vec<Expr>, Vec<Symbol>), RecurrenceSolveError> {
    let order = characteristic.degree().expect("validated recurrence order");
    let mut rhs = Vec::with_capacity(conditions.len());
    let mut rows = Vec::with_capacity(conditions.len());
    for (row, (point, value)) in conditions.iter().enumerate() {
        rhs.push(Expr::add([
            value.clone(),
            negate(forcing::value_at(particular, *point)?),
        ]));
        let weights = quotient_power(characteristic, *point)?;
        let mut entries: Vec<_> = (0..order)
            .map(|j| Expr::from_normalized_rational(weights.coefficient(j)))
            .collect();
        entries.extend((0..conditions.len()).map(|j| Expr::integer(i64::from(j == row))));
        rows.push(entries);
    }
    let mut candidates = fresh_symbols(occupied.clone(), "C");
    let mut constants = Vec::new();
    let mut free_constant = || {
        let constant = candidates.next().expect("unbounded constant names");
        let expression = Expr::symbol(constant.name());
        constants.push(constant);
        expression
    };
    if rows.is_empty() {
        let state = (0..order).map(|_| free_constant()).collect();
        return Ok((state, constants));
    }
    // Reduce [A | I] so the same exact row operations can act on an arbitrary Expr RHS.
    let reduced = SymbolicExprMatrix::from_rows(rows)?.rref()?;
    let matrix = reduced.matrix();
    let pivots = reduced.pivot_columns();
    let mut state: Vec<_> = (0..order)
        .map(|column| {
            if pivots.contains(&column) {
                Expr::integer(0)
            } else {
                free_constant()
            }
        })
        .collect();
    for (row, &pivot) in pivots.iter().enumerate() {
        let value = normalize_rational(Expr::add(rhs.iter().enumerate().map(|(col, item)| {
            Expr::mul([
                matrix.entry(row, order + col).expect("valid column"),
                item.clone(),
            ])
        })));
        if pivot >= order {
            match value.as_rational() {
                Some(q) if q.is_zero() => (),
                Some(_) => return Err(RecurrenceSolveError::InconsistentInitialConditions),
                None => return Err(RecurrenceSolveError::UndecidableInitialConditions),
            }
        } else {
            let correction = Expr::add((0..order).filter(|col| !pivots.contains(col)).map(|col| {
                Expr::mul([
                    matrix.entry(row, col).expect("valid column"),
                    state[col].clone(),
                ])
            }));
            state[pivot] = normalize_rational(Expr::add([value, negate(correction)]));
        }
    }
    Ok((state, constants))
}

fn quotient_power(
    characteristic: &UniPolynomial,
    index: i64,
) -> Result<UniPolynomial, RecurrenceSolveError> {
    let mut base = if index < 0 {
        let constant = characteristic.coefficient(0);
        if constant.is_zero() {
            return Err(RecurrenceSolveError::NegativeIndex);
        }
        let degree = characteristic.degree().expect("validated recurrence order");
        UniPolynomial::from_coefficients(
            (1..=degree).map(|i| -characteristic.coefficient(i) / &constant),
        )
    } else {
        UniPolynomial::monomial(1, BigRational::one())
    };
    let reduce = |polynomial: UniPolynomial| {
        polynomial
            .div_rem(characteristic)
            .expect("nonzero characteristic")
            .1
    };
    let mut state = UniPolynomial::one();
    let mut exponent = index.unsigned_abs();
    while exponent != 0 {
        if exponent & 1 == 1 {
            state = reduce(state.mul(&base));
        }
        exponent >>= 1;
        if exponent != 0 {
            base = reduce(base.mul(&base));
        }
    }
    Ok(state)
}

fn render_homogeneous(
    characteristic: &[BigRational],
    state: &[Expr],
    occupied: &BTreeSet<Symbol>,
    index: &Expr,
) -> Result<Expr, RecurrenceSolveError> {
    let order = state.len();
    let numerator: Vec<_> = (0..order)
        .map(|degree| {
            Expr::add(
                state[..order - degree]
                    .iter()
                    .enumerate()
                    .map(|(j, value)| scale(&characteristic[degree + j + 1], value.clone())),
            )
        })
        .collect();
    let denominator: Vec<_> = characteristic
        .iter()
        .cloned()
        .map(Expr::from_normalized_rational)
        .collect();
    let roots = characteristic_roots(characteristic, occupied)
        .map_err(RecurrenceSolveError::Characteristic)?;
    let mut terms = Vec::with_capacity(order);
    // The homogeneous sequence is the Laurent expansion of numerator(z)/characteristic(z)
    // at infinity. A pole (z-r)^(-j-1) contributes binomial(n,j)*r^(n-j).
    for (root, multiplicity) in roots.into_iter().flat_map(discrete_roots) {
        let inverse = Expr::pow(taylor_coefficient(&denominator, &root, multiplicity), -1)?;
        let mut quotient: Vec<Expr> = Vec::with_capacity(multiplicity);
        for degree in 0..multiplicity {
            let correction = Expr::add((1..=degree).map(|j| {
                Expr::mul([
                    taylor_coefficient(&denominator, &root, multiplicity + j),
                    quotient[degree - j].clone(),
                ])
            }));
            quotient.push(Expr::mul([
                inverse.clone(),
                Expr::add([
                    taylor_coefficient(&numerator, &root, degree),
                    negate(correction),
                ]),
            ]));
        }
        terms.extend(
            quotient
                .into_iter()
                .rev()
                .enumerate()
                .map(|(shift, amount)| {
                    let basis = if root.as_rational().is_some_and(Zero::is_zero) {
                        Expr::apply("KroneckerDelta", [index.clone(), Expr::integer(shift)])
                    } else {
                        Expr::mul([
                            binomial_expr(index, shift),
                            exponential(&root, shift_index(index, shift)),
                        ])
                    };
                    Expr::mul([amount, basis])
                }),
        );
    }
    Ok(Expr::add(terms))
}

fn discrete_roots(
    (root, count): (CharacteristicRoot, usize),
) -> impl Iterator<Item = (Expr, usize)> {
    let (first, second) = match root {
        CharacteristicRoot::Real(root) => ((root, count), None),
        CharacteristicRoot::Pair { re, im } => {
            let imaginary = Expr::mul([Expr::exact_constant(ExactConstant::ImaginaryUnit), im]);
            let upper = Expr::add([re.clone(), imaginary.clone()]);
            let lower = Expr::add([re, negate(imaginary)]);
            ((upper, count), Some((lower, count)))
        }
    };
    std::iter::once(first).chain(second)
}

fn taylor_coefficient(polynomial: &[Expr], center: &Expr, order: usize) -> Expr {
    polynomial.iter().enumerate().skip(order).rev().fold(
        Expr::integer(0),
        |sum, (degree, value)| {
            Expr::add([
                Expr::mul([center.clone(), sum]),
                Expr::mul([
                    Expr::integer(binomial(BigInt::from(degree), order)),
                    value.clone(),
                ]),
            ])
        },
    )
}

fn weighted_state(weights: &UniPolynomial, state: &[Expr]) -> Expr {
    Expr::add(
        state
            .iter()
            .enumerate()
            .map(|(j, value)| scale(&weights.coefficient(j), value.clone())),
    )
}

fn normalize_rational(expression: Expr) -> Expr {
    RationalFunction::simplify_expr_preserving_domain(&expression).unwrap_or(expression)
}

fn negate(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn exponential(base: &Expr, exponent: Expr) -> Expr {
    if base.as_rational().is_some_and(One::is_one) {
        Expr::integer(1)
    } else {
        Expr::apply("Power", [base.clone(), exponent])
    }
}

fn shift_index(index: &Expr, amount: usize) -> Expr {
    Expr::add([index.clone(), Expr::integer(-BigInt::from(amount))])
}

fn binomial_expr(index: &Expr, degree: usize) -> Expr {
    let factorial: BigInt = (1..=degree).map(BigInt::from).product();
    Expr::mul((0..degree).map(|shift| shift_index(index, shift)).chain([
        Expr::from_normalized_rational(BigRational::new(BigInt::one(), factorial)),
    ]))
}

fn binomial(index: BigInt, degree: usize) -> BigInt {
    (0..degree).fold(BigInt::one(), |value, shift| {
        value * (&index - shift) / (shift + 1)
    })
}

mod forcing {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Signed, ToPrimitive, Zero};
    use symrs_core::{DomainCondition, Expr, ExprView, Symbol};

    use crate::math::{Polynomial, REAL_POWER_DOMAIN_PREDICATE, univariate::UniPolynomial};

    use super::{
        MAX_DEGREE, RecurrenceSolveError, binomial, binomial_expr, exponential, negate, scale,
    };

    #[derive(Clone, Debug)]
    pub(super) struct ForcingMode {
        base: Expr,
        coefficients: Vec<Expr>,
    }

    impl ForcingMode {
        pub(super) fn render(&self, index: &Expr) -> Expr {
            let polynomial =
                Expr::add(self.coefficients.iter().enumerate().map(|(degree, value)| {
                    Expr::mul([value.clone(), binomial_expr(index, degree)])
                }));
            Expr::mul([exponential(&self.base, index.clone()), polynomial])
        }
    }

    pub(super) fn solve(
        forcing: &Expr,
        var: &Symbol,
        characteristic: &[BigRational],
    ) -> Result<Vec<ForcingMode>, RecurrenceSolveError> {
        validate_forcing_conditions(forcing)?;
        let terms = match forcing.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(forcing),
        };
        terms
            .iter()
            .filter(|term| !term.as_rational().is_some_and(Zero::is_zero))
            .map(|term| solve_mode(term, var, characteristic))
            .collect()
    }

    fn validate_forcing_conditions(forcing: &Expr) -> Result<(), RecurrenceSolveError> {
        for condition in forcing.domain_conditions() {
            match condition {
                DomainCondition::Predicate { name, args }
                    if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE =>
                {
                    let [base, _] = args.as_ref() else {
                        return Err(RecurrenceSolveError::UnsupportedForcing);
                    };
                    if !base.as_rational().is_some_and(|base| base.is_positive()) {
                        return Err(RecurrenceSolveError::UnsupportedForcing);
                    }
                }
                _ => return Err(RecurrenceSolveError::UnsupportedForcing),
            }
        }
        Ok(())
    }

    pub(super) fn value_at(
        modes: &[ForcingMode],
        index: i64,
    ) -> Result<Expr, RecurrenceSolveError> {
        let expressions: Result<Vec<_>, RecurrenceSolveError> = modes
            .iter()
            .map(|mode| {
                let polynomial =
                    Expr::add(mode.coefficients.iter().enumerate().map(|(degree, value)| {
                        Expr::mul([
                            value.clone(),
                            Expr::integer(binomial(BigInt::from(index), degree)),
                        ])
                    }));
                let exponential = if index == 0 {
                    Expr::integer(1)
                } else {
                    Expr::pow(mode.base.clone(), index)?
                };
                Ok(Expr::mul([exponential, polynomial]))
            })
            .collect();
        Ok(Expr::add(expressions?))
    }

    fn solve_mode(
        term: &Expr,
        var: &Symbol,
        characteristic: &[BigRational],
    ) -> Result<ForcingMode, RecurrenceSolveError> {
        let (base, amplitude, polynomial) = forcing_mode(term, var)?;
        let differences = forward_coefficients(&polynomial);
        let mut operator = Vec::with_capacity(characteristic.len());
        let weighted_coefficients = characteristic
            .iter()
            .enumerate()
            .map(|(j, coefficient)| {
                if j == 0 {
                    Ok(Expr::from_normalized_rational(coefficient.clone()))
                } else {
                    Ok(scale(coefficient, Expr::pow(base.clone(), j)?))
                }
            })
            .collect::<Result<Vec<_>, symrs_core::ExprError>>()?;
        // The shift of a binomial polynomial is 1+Delta, where Delta lowers the binomial degree.
        for degree in 0..characteristic.len() {
            operator.push(Expr::add(
                weighted_coefficients
                    .iter()
                    .enumerate()
                    .skip(degree)
                    .map(|(j, weighted)| {
                        Expr::mul([
                            weighted.clone(),
                            Expr::integer(binomial(BigInt::from(j), degree)),
                        ])
                    }),
            ));
        }
        let resonance = operator
            .iter()
            .position(|term| !term.as_rational().is_some_and(Zero::is_zero))
            .expect("the leading shift coefficient times a nonzero exponential base cannot vanish");
        let inverse = Expr::pow(operator[resonance].clone(), -1)?;
        let mut coefficients = vec![Expr::integer(0); differences.len() + resonance];
        for (degree, target) in differences.iter().enumerate().rev() {
            let correction = Expr::add(operator.iter().enumerate().skip(resonance + 1).filter_map(
                |(j, weight)| {
                    coefficients
                        .get(degree + j)
                        .map(|coefficient| Expr::mul([weight.clone(), coefficient.clone()]))
                },
            ));
            coefficients[degree + resonance] = Expr::mul([
                inverse.clone(),
                Expr::add([scale(target, amplitude.clone()), negate(correction)]),
            ]);
        }
        Ok(ForcingMode { base, coefficients })
    }

    fn forcing_mode(
        term: &Expr,
        var: &Symbol,
    ) -> Result<(Expr, Expr, UniPolynomial), RecurrenceSolveError> {
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        let (mut geometric, mut prefactor) = (BigRational::one(), BigRational::one());
        let (mut rate, mut offset) = (BigRational::zero(), BigRational::zero());
        let mut polynomial = UniPolynomial::one();
        for factor in factors {
            if let ExprView::Function { function, args } = factor.view() {
                match (function.name(), args) {
                    ("exp" | "Exp", [argument]) => {
                        let affine = affine(argument, var)?;
                        rate += affine.coefficient(1);
                        offset += affine.coefficient(0);
                        continue;
                    }
                    ("Power" | "real_power", [base, exponent]) => {
                        let base = base
                            .as_rational()
                            .filter(|b| !b.is_zero())
                            .ok_or(RecurrenceSolveError::UnsupportedForcing)?;
                        let affine = affine(exponent, var)?;
                        let slope = integer_exponent(&affine.coefficient(1))?;
                        let intercept = integer_exponent(&affine.coefficient(0))?;
                        geometric *= base.pow(slope);
                        prefactor *= base.pow(intercept);
                        continue;
                    }
                    _ => {}
                }
            }
            polynomial = polynomial.mul(&parse_polynomial(factor, var, MAX_DEGREE)?);
            if polynomial
                .degree()
                .is_some_and(|degree| degree > MAX_DEGREE)
            {
                return Err(RecurrenceSolveError::DegreeLimit(MAX_DEGREE));
            }
        }
        Ok((
            scale(&geometric, exp(rate)),
            scale(&prefactor, exp(offset)),
            polynomial,
        ))
    }

    fn forward_coefficients(polynomial: &UniPolynomial) -> Vec<BigRational> {
        let Some(degree) = polynomial.degree() else {
            return Vec::new();
        };
        let mut values: Vec<_> = (0..=degree)
            .map(|index| polynomial.evaluate(&BigRational::from_integer(BigInt::from(index))))
            .collect();
        let mut result = Vec::with_capacity(values.len());
        while let Some(first) = values.first() {
            result.push(first.clone());
            for i in 0..values.len() - 1 {
                values[i] = &values[i + 1] - &values[i];
            }
            values.pop();
        }
        result
    }

    fn affine(expr: &Expr, var: &Symbol) -> Result<UniPolynomial, RecurrenceSolveError> {
        parse_polynomial(expr, var, 1)
    }

    fn parse_polynomial(
        expr: &Expr,
        var: &Symbol,
        degree: usize,
    ) -> Result<UniPolynomial, RecurrenceSolveError> {
        let polynomial =
            Polynomial::from_expr(expr).map_err(|_| RecurrenceSolveError::UnsupportedForcing)?;
        UniPolynomial::from_polynomial(&polynomial, var, degree)
            .map_err(|_| RecurrenceSolveError::UnsupportedForcing)
    }

    fn integer_exponent(value: &BigRational) -> Result<i32, RecurrenceSolveError> {
        if !value.is_integer() {
            return Err(RecurrenceSolveError::UnsupportedForcing);
        }
        let exponent = value
            .to_integer()
            .to_i32()
            .ok_or(RecurrenceSolveError::UnsupportedForcing)?;
        if exponent.unsigned_abs() as usize > MAX_DEGREE {
            return Err(RecurrenceSolveError::DegreeLimit(MAX_DEGREE));
        }
        Ok(exponent)
    }

    fn exp(argument: BigRational) -> Expr {
        if argument.is_zero() {
            Expr::integer(1)
        } else {
            Expr::apply("exp", [Expr::from_normalized_rational(argument)])
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Symbol;
    use crate::math::real_power;

    use super::{Expr, rsolve_linear_constant};

    #[test]
    fn indexed_root_polynomials_are_fresh_for_initial_parameters() {
        let n = Symbol::new("n");
        let t = Expr::symbol("t");
        let reserved = Expr::symbol("__characteristic");
        let solution = rsolve_linear_constant(
            &[-2, 0, 0, 1].map(Expr::integer),
            &Expr::integer(0),
            &n,
            &[(0, t.clone()), (1, reserved.clone()), (2, Expr::integer(0))],
        )
        .unwrap();
        let specialized = crate::traversal::substitute(
            solution.expression(),
            &[(t, Expr::integer(3)), (reserved, Expr::integer(7))].into(),
        )
        .unwrap();
        let mut heads = std::collections::BTreeSet::new();
        for node in specialized.subexprs() {
            if let crate::ExprView::Function { function, args } = node.view()
                && matches!(function.name(), "Root" | "ComplexRoot")
            {
                heads.insert(function.name());
                let variables = symrs_core::free_symbols(&args[0]);
                assert_eq!(variables.len(), 1);
                assert!(!variables.contains(&n));
            }
        }
        assert_eq!(
            heads,
            std::collections::BTreeSet::from(["ComplexRoot", "Root"])
        );
    }

    #[test]
    fn rejects_oversized_indices_and_dense_initial_systems_before_evaluation() {
        let n = Symbol::new("n");
        let coeffs = [-2, 1].map(Expr::integer);
        let solve =
            |data: &[(i64, Expr)]| rsolve_linear_constant(&coeffs, &Expr::integer(0), &n, data);
        let solution = solve(&[]).unwrap();
        for index in [i64::MIN, i64::MAX] {
            assert!(matches!(
                solution.value_at(index),
                Err(super::RecurrenceSolveError::IndexLimit(_))
            ));
            assert!(matches!(
                solve(&[(index, Expr::integer(0))]),
                Err(super::RecurrenceSolveError::IndexLimit(_))
            ));
        }
        assert!(matches!(
            super::check_initial_system_size(usize::MAX.isqrt() + 1, 1),
            Err(super::RecurrenceSolveError::InitialSystemLimit)
        ));
    }

    #[test]
    fn polynomial_times_exponential_forcing_is_solved_on_its_real_power_guard() {
        let n = Symbol::new("n");
        let forcing = Expr::mul([
            Expr::symbol(n.name()),
            real_power(Expr::integer(2), Expr::symbol(n.name())),
        ]);
        let solution = rsolve_linear_constant(
            &[Expr::integer(-2), Expr::integer(1)],
            &forcing,
            &n,
            &[(0, Expr::integer(0))],
        )
        .unwrap();
        assert_eq!(solution.value_at(0).unwrap(), Expr::integer(0));
        assert_eq!(solution.value_at(1).unwrap(), Expr::integer(0));
        assert_eq!(solution.value_at(2).unwrap(), Expr::integer(2));
        assert_eq!(solution.value_at(5).unwrap(), Expr::integer(160));
    }
}
