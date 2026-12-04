//! Exact Master and Akra–Bazzi analysis of weighted divide-and-conquer recurrences.
//!
//! The recurrence is `T(x) = sum(a_i T(b_i x)) + g(x)` above a fixed base
//! threshold, with base values bounded above and below by positive constants.
//! All weights `a_i` are positive and all contractions satisfy `0 < b_i < 1`.
//! Arguments are unperturbed; this API does not model rounding or arbitrary
//! perturbations. Tolls are finite sums of `c*x^q*log(x)^k` with nonnegative
//! rational `c`, rational `q` and signed 32-bit integer `k`.

use std::cmp::Ordering;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::{Expr, ExprView, Symbol};

use crate::{TcsError, TcsLimits};

/// One term `weight * T(contraction * x)` in a recurrence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrenceBranch {
    pub weight: BigRational,
    pub contraction: BigRational,
}

/// Certificate for the unique real solution of `sum(a_i b_i^p) = 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CriticalExponent {
    Rational(BigRational),
    /// Strict rational endpoints. This does not assert that the root is irrational.
    Isolated {
        lower: BigRational,
        upper: BigRational,
    },
}

/// Polynomial factor of a tight asymptotic bound.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GrowthPower {
    Rational(BigRational),
    /// Use the root certified by [`RecurrenceSolution::critical_exponent`].
    Critical,
}

/// Factor multiplying the polynomial part of a tight bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogFactor {
    /// `log(x)^k`; zero means no logarithmic factor.
    Power(i64),
    /// `log(log(x))`.
    LogLog,
}

/// `Theta(x^power * log_factor)` as `x` tends to infinity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ThetaBound {
    pub power: GrowthPower,
    pub log_factor: LogFactor,
}

/// A certified critical exponent, tight growth bound and symbolic toll integral.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrenceSolution {
    critical: CriticalExponent,
    theta: ThetaBound,
    toll: Vec<Monomial>,
}

impl CriticalExponent {
    /// Verifies the claimed root or sign-changing interval by exact arithmetic.
    ///
    /// Returns `Ok(false)` for a disproven claim and a typed error for
    /// malformed inputs or resource exhaustion.
    pub fn verify(
        &self,
        branches: &[RecurrenceBranch],
        limits: &TcsLimits,
    ) -> Result<bool, TcsError> {
        let mut budget = WorkBudget::new(limits);
        let branches = validated_branches(branches, &mut budget)?;
        match self {
            Self::Rational(exponent) => {
                let exponent = normalize_rational(exponent, &mut budget)?;
                Ok(compare_characteristic(&branches, &exponent, &mut budget)? == Ordering::Equal)
            }
            Self::Isolated { lower, upper } => {
                let lower = normalize_rational(lower, &mut budget)?;
                let upper = normalize_rational(upper, &mut budget)?;
                Ok(lower < upper
                    && compare_characteristic(&branches, &lower, &mut budget)? == Ordering::Greater
                    && compare_characteristic(&branches, &upper, &mut budget)? == Ordering::Less)
            }
        }
    }
}

impl RecurrenceSolution {
    #[must_use]
    pub fn critical_exponent(&self) -> &CriticalExponent {
        &self.critical
    }

    #[must_use]
    pub fn theta(&self) -> &ThetaBound {
        &self.theta
    }

    /// Returns the closed form of `integral_b^x g(u) / u^(p+1) du` on `x >= b`.
    ///
    /// `b = 1` for regular tolls, and `b = e` if a negative log power makes
    /// the integral from `1` diverge. An isolated root is represented by
    /// `exponent_parameter`, bound to the unique root in the certificate.
    /// Choose a parameter distinct from `variable` when the root is isolated.
    pub fn akra_bazzi_integral(
        &self,
        variable: &Symbol,
        exponent_parameter: &Symbol,
        limits: &TcsLimits,
    ) -> Result<Expr, TcsError> {
        self.symbolic_integral(variable, exponent_parameter, &mut WorkBudget::new(limits))
    }

    /// Returns the Akra–Bazzi comparison function `x^p * (1 + integral)`.
    ///
    /// This is a symbolic representative of the tight asymptotic class,
    /// not an exact solution of the recurrence. The lower endpoint and
    /// binding of `exponent_parameter` are as in [`Self::akra_bazzi_integral`].
    pub fn akra_bazzi_expression(
        &self,
        variable: &Symbol,
        exponent_parameter: &Symbol,
        limits: &TcsLimits,
    ) -> Result<Expr, TcsError> {
        let mut budget = WorkBudget::new(limits);
        let integral = self.symbolic_integral(variable, exponent_parameter, &mut budget)?;
        let x_power = match &self.critical {
            CriticalExponent::Rational(exponent) if exponent.is_zero() => Expr::from(1),
            CriticalExponent::Rational(exponent) => {
                budget.charge(rational_bits(exponent)?)?;
                Expr::pow_rational(Expr::from(variable), exponent.clone())
                    .map_err(|_| TcsError::InvalidInput("undefined symbolic critical power"))?
            }
            CriticalExponent::Isolated { .. } => Expr::apply(
                "exp",
                [Expr::mul([
                    Expr::from(exponent_parameter),
                    Expr::apply("log", [Expr::from(variable)]),
                ])],
            ),
        };
        Ok(Expr::mul([x_power, Expr::add([Expr::from(1), integral])]))
    }

    fn symbolic_integral(
        &self,
        variable: &Symbol,
        exponent_parameter: &Symbol,
        budget: &mut WorkBudget<'_>,
    ) -> Result<Expr, TcsError> {
        if matches!(self.critical, CriticalExponent::Isolated { .. })
            && variable == exponent_parameter
        {
            return Err(TcsError::InvalidInput(
                "variable and exponent parameter must differ",
            ));
        }
        budget.reserve_states(self.toll.len())?;
        let at_x = Expr::apply("log", [Expr::from(variable)]);
        let at_lower = Expr::from(i32::from(self.toll.iter().any(|term| term.log_power < 0)));
        let integrals = self
            .toll
            .iter()
            .map(|term| term.integral(&self.critical, exponent_parameter, &at_x, &at_lower, budget))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Expr::add(integrals))
    }
}

/// Master analysis of `T(x) = weight * T(x / divisor) + g(x)`.
///
/// `weight > 0` and `divisor > 1` may be rational. Toll and base assumptions
/// are identical to [`akra_bazzi`], including the critical logarithmic cases.
pub fn master_theorem(
    weight: BigRational,
    divisor: BigRational,
    toll: &Expr,
    variable: &Symbol,
    limits: &TcsLimits,
) -> Result<RecurrenceSolution, TcsError> {
    let mut budget = WorkBudget::new(limits);
    let divisor = normalize_rational(&divisor, &mut budget)?;
    if divisor <= BigRational::one() {
        return Err(TcsError::InvalidInput("Master divisor must exceed one"));
    }
    analyze(
        &[RecurrenceBranch {
            weight,
            contraction: divisor.recip(),
        }],
        toll,
        variable,
        &mut budget,
    )
}

/// Akra–Bazzi analysis for a nonempty collection of weighted rational contractions.
///
/// The toll must be a normalized sum of `c*x^q*log(x)^k` monomials (unit
/// factors can be omitted). Only canonical power guards are accepted;
/// unknown functions, undistributed products of sums and other guards give
/// [`TcsError::Unsupported`]. Negative coefficients are invalid.
///
/// Returns an exact rational root when recognized; otherwise returns a
/// sign-changing rational interval of width at most `1/16`. In either case
/// the reported growth uses the exact comparison with the toll exponent.
pub fn akra_bazzi(
    branches: &[RecurrenceBranch],
    toll: &Expr,
    variable: &Symbol,
    limits: &TcsLimits,
) -> Result<RecurrenceSolution, TcsError> {
    analyze(branches, toll, variable, &mut WorkBudget::new(limits))
}

fn analyze(
    branches: &[RecurrenceBranch],
    toll: &Expr,
    variable: &Symbol,
    budget: &mut WorkBudget<'_>,
) -> Result<RecurrenceSolution, TcsError> {
    let branches = validated_branches(branches, budget)?;
    let toll = parse_toll(toll, variable, budget)?;
    let mut critical = isolate_critical_exponent(&branches, budget)?;
    let mut dominant: Option<&Monomial> = None;
    for term in &toll {
        refine_against_toll(&mut critical, &term.power, &branches, budget)?;
        if let Some(previous) = dominant {
            budget.charge_pair(&term.power, &previous.power)?;
            if (&term.power, term.log_power) <= (&previous.power, previous.log_power) {
                continue;
            }
        }
        dominant = Some(term);
    }
    let theta = match dominant {
        None => critical_growth(LogFactor::Power(0)),
        Some(term) => term.growth(&critical, budget)?,
    };
    Ok(RecurrenceSolution {
        critical,
        theta,
        toll,
    })
}

fn critical_growth(log_factor: LogFactor) -> ThetaBound {
    ThetaBound {
        power: GrowthPower::Critical,
        log_factor,
    }
}

fn validated_branches(
    branches: &[RecurrenceBranch],
    budget: &mut WorkBudget<'_>,
) -> Result<Vec<RecurrenceBranch>, TcsError> {
    if branches.is_empty() {
        return Err(TcsError::InvalidInput(
            "a recurrence needs at least one branch",
        ));
    }
    budget.reserve_states(branches.len())?;
    branches.iter().map(|branch| {
        let weight = normalize_rational(&branch.weight, budget)?;
        let contraction = normalize_rational(&branch.contraction, budget)?;
        if !weight.is_positive() || !contraction.is_positive() || contraction >= BigRational::one() {
            return Err(TcsError::InvalidInput("branches require positive weights and contractions strictly between zero and one"));
        }
        Ok(RecurrenceBranch { weight, contraction })
    }).collect()
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Monomial {
    coefficient: BigRational,
    power: BigRational,
    log_power: i32,
}

impl Monomial {
    fn growth(
        &self,
        critical: &CriticalExponent,
        budget: &mut WorkBudget<'_>,
    ) -> Result<ThetaBound, TcsError> {
        let order = match critical {
            CriticalExponent::Rational(root) => {
                budget.charge_pair(&self.power, root)?;
                self.power.cmp(root)
            }
            CriticalExponent::Isolated { upper, .. } => {
                budget.charge_pair(&self.power, upper)?;
                if &self.power >= upper {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
        };
        Ok(match (order, self.log_power) {
            (Ordering::Greater, k) => ThetaBound {
                power: GrowthPower::Rational(self.power.clone()),
                log_factor: LogFactor::Power(i64::from(k)),
            },
            (Ordering::Equal, -1) => critical_growth(LogFactor::LogLog),
            (Ordering::Equal, k) if k >= 0 => critical_growth(LogFactor::Power(i64::from(k) + 1)),
            _ => critical_growth(LogFactor::Power(0)),
        })
    }

    fn integral(
        &self,
        critical: &CriticalExponent,
        exponent_parameter: &Symbol,
        log_x: &Expr,
        log_lower: &Expr,
        budget: &mut WorkBudget<'_>,
    ) -> Result<Expr, TcsError> {
        budget.charge(rational_bits(&self.coefficient)?)?;
        let delta = match critical {
            CriticalExponent::Rational(exponent) => {
                budget.charge_pair(&self.power, exponent)?;
                Expr::from(&self.power - exponent)
            }
            CriticalExponent::Isolated { .. } => {
                budget.charge(rational_bits(&self.power)?)?;
                Expr::add([
                    Expr::from(self.power.clone()),
                    Expr::mul([Expr::from(-1), Expr::from(exponent_parameter)]),
                ])
            }
        };
        let integral = if delta.is_zero() {
            critical_integral(log_x.clone(), log_lower.clone(), self.log_power)?
        } else {
            noncritical_integral(
                &delta,
                log_x.clone(),
                log_lower.clone(),
                self.log_power,
                budget,
            )?
        };
        Ok(Expr::mul([Expr::from(self.coefficient.clone()), integral]))
    }

    fn parse(
        term: &Expr,
        variable: &Symbol,
        budget: &mut WorkBudget<'_>,
    ) -> Result<Self, TcsError> {
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        if factors.len() > 3 {
            return Err(UNSUPPORTED_TOLL);
        }
        let mut coefficient = BigRational::one();
        let mut power = BigRational::zero();
        let mut log_power = 0;
        for factor in factors {
            budget.charge(1)?;
            if let Some(value) = factor.as_rational() {
                coefficient = normalize_rational(value, budget)?;
                continue;
            }
            let (base, exponent) = match factor.view() {
                ExprView::Pow { base, exponent } => {
                    budget.charge_bits(exponent.bits())?;
                    (base, BigRational::from_integer(exponent.clone()))
                }
                ExprView::RationalPow { base, exponent } => {
                    (base, normalize_rational(exponent, budget)?)
                }
                _ => (factor, BigRational::one()),
            };
            if base.as_symbol() == Some(variable) && power.is_zero() {
                power = exponent;
            } else if is_log_of(base, variable) && log_power == 0 && exponent.is_integer() {
                log_power = exponent.numer().to_i32().ok_or(UNSUPPORTED_TOLL)?;
            } else {
                return Err(UNSUPPORTED_TOLL);
            }
        }
        if coefficient.is_negative() {
            return Err(TcsError::InvalidInput(
                "recurrence toll coefficients must be nonnegative",
            ));
        }
        Ok(Self {
            coefficient,
            power,
            log_power,
        })
    }

    fn expression(&self, variable: &Symbol) -> Result<Expr, TcsError> {
        let x = Expr::from(variable);
        let log_x = Expr::apply("log", [x.clone()]);
        let x_power = if self.power.is_zero() {
            Expr::from(1)
        } else {
            Expr::pow_rational(x, self.power.clone()).map_err(|_| UNSUPPORTED_TOLL)?
        };
        let log_factor = integer_power(log_x, i64::from(self.log_power))?;
        Ok(Expr::mul([
            Expr::from(self.coefficient.clone()),
            x_power,
            log_factor,
        ]))
    }
}

fn parse_toll(
    toll: &Expr,
    variable: &Symbol,
    budget: &mut WorkBudget<'_>,
) -> Result<Vec<Monomial>, TcsError> {
    let terms = match toll.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(toll),
    };
    budget.reserve_states(terms.len())?;
    let mut monomials = Vec::with_capacity(terms.len());
    let mut canonical_terms = Vec::with_capacity(terms.len());
    for term in terms {
        let term = Monomial::parse(term, variable, budget)?;
        canonical_terms.push(term.expression(variable)?);
        if !term.coefficient.is_zero() {
            monomials.push(term);
        }
    }
    if toll != &Expr::add(canonical_terms) {
        return Err(UNSUPPORTED_TOLL);
    }
    Ok(monomials)
}

fn is_log_of(expr: &Expr, variable: &Symbol) -> bool {
    matches!(expr.view(), ExprView::Function { function, args: [argument] }
        if function.name() == "log" && argument.as_symbol() == Some(variable))
}

fn isolate_critical_exponent(
    branches: &[RecurrenceBranch],
    budget: &mut WorkBudget<'_>,
) -> Result<CriticalExponent, TcsError> {
    let zero = BigRational::zero();
    let at_zero = compare_characteristic(branches, &zero, budget)?;
    if at_zero == Ordering::Equal {
        return Ok(CriticalExponent::Rational(zero));
    }
    let mut near = zero;
    let mut far = BigRational::from_integer(BigInt::from(if at_zero == Ordering::Greater {
        1
    } else {
        -1
    }));
    loop {
        match compare_characteristic(branches, &far, budget)? {
            Ordering::Equal => return Ok(CriticalExponent::Rational(far)),
            sign if sign == at_zero => {
                budget.charge(rational_bits(&far)?)?;
                near = far;
                far = &near * BigInt::from(2);
            }
            _ => break,
        }
    }
    let (mut lower, mut upper) = if at_zero == Ordering::Greater {
        (near, far)
    } else {
        (far, near)
    };
    let width = BigRational::new(1.into(), ISOLATION_DENOMINATOR.into());
    loop {
        budget.charge_pair(&lower, &upper)?;
        if &upper - &lower <= width {
            break;
        }
        let midpoint = (&lower + &upper) / BigInt::from(2);
        match compare_characteristic(branches, &midpoint, budget)? {
            Ordering::Equal => return Ok(CriticalExponent::Rational(midpoint)),
            Ordering::Greater => lower = midpoint,
            Ordering::Less => upper = midpoint,
        }
    }
    // A dyadic bracket need not encounter a small non-dyadic rational root.
    // Probe at most one candidate of each denominator within the strict bracket.
    for denominator in 2..=ISOLATION_DENOMINATOR {
        budget.charge_pair(&lower, &upper)?;
        let denominator = BigInt::from(denominator);
        let numerator = (lower.numer() * &denominator).div_floor(lower.denom()) + BigInt::one();
        let probe = BigRational::new(numerator, denominator.clone());
        if probe < upper
            && probe.denom() == &denominator
            && exact_characteristic(branches, &probe, budget)? == Some(Ordering::Equal)
        {
            return Ok(CriticalExponent::Rational(probe));
        }
    }
    Ok(CriticalExponent::Isolated { lower, upper })
}

// Keep every rational toll exponent outside the open interval or identify it
// as the exact root, so the closed form never divides by a vanishing delta.
fn refine_against_toll(
    certificate: &mut CriticalExponent,
    power: &BigRational,
    branches: &[RecurrenceBranch],
    budget: &mut WorkBudget<'_>,
) -> Result<(), TcsError> {
    if let CriticalExponent::Isolated { lower, upper } = certificate {
        budget.charge_pair(power, lower)?;
        budget.charge_pair(power, upper)?;
        if &*lower < power && power < &*upper {
            match compare_characteristic(branches, power, budget)? {
                Ordering::Equal => *certificate = CriticalExponent::Rational(power.clone()),
                Ordering::Greater => *lower = power.clone(),
                Ordering::Less => *upper = power.clone(),
            }
        }
    }
    Ok(())
}

fn compare_characteristic(
    branches: &[RecurrenceBranch],
    exponent: &BigRational,
    budget: &mut WorkBudget<'_>,
) -> Result<Ordering, TcsError> {
    let power = RationalPower::from_rational(exponent)?;
    if let [branch] = branches {
        // The degree-th power preserves the comparison with 1 on positive reals.
        let weight = rational_integer_power(&branch.weight, power.degree, false, budget)?;
        let contraction =
            rational_integer_power(&branch.contraction, power.magnitude, power.negative, budget)?;
        budget.charge_pair(&weight, &contraction)?;
        return Ok((weight * contraction).cmp(&BigRational::one()));
    }
    budget.charge(branches.len())?;
    let mut exact_sum = BigRational::zero();
    let mut radicals = Vec::new();
    for branch in branches {
        if let Some(value) = power.exact_value(&branch.contraction, budget)? {
            add_weighted(&mut exact_sum, &branch.weight, value, budget)?;
        } else {
            let radicand = rational_integer_power(
                &branch.contraction,
                power.magnitude,
                power.negative,
                budget,
            )?;
            radicals.push((&branch.weight, radicand));
        }
    }
    let one = BigRational::one();
    if radicals.is_empty() {
        return Ok(exact_sum.cmp(&one));
    }
    if exact_sum >= one {
        return Ok(Ordering::Greater);
    }

    let mut precision = 8_u64;
    loop {
        let shift = precision
            .checked_mul(u64::from(power.degree))
            .ok_or(WORK_OVERFLOW)?;
        budget.charge_bits(precision)?;
        let scale = BigInt::one() << precision;
        budget.charge_pair(&exact_sum, &exact_sum)?;
        let mut lower = exact_sum.clone();
        let mut upper = exact_sum.clone();
        for (weight, radicand) in &radicals {
            budget.charge_bits(shift)?;
            budget.charge(rational_bits(radicand)?)?;
            // floor(root_d(floor(2^(d*precision) * radicand))) / 2^precision.
            let scaled = (radicand.numer().magnitude() << shift) / radicand.denom().magnitude();
            let (root, _) = integer_root(&scaled, power.degree, budget)?;
            let root = BigInt::from(root);
            add_weighted(
                &mut upper,
                weight,
                BigRational::new(&root + 1, scale.clone()),
                budget,
            )?;
            add_weighted(
                &mut lower,
                weight,
                BigRational::new(root, scale.clone()),
                budget,
            )?;
        }
        // Each non-rational radical is strictly between its dyadic endpoints.
        if lower >= one {
            return Ok(Ordering::Greater);
        }
        if upper <= one {
            return Ok(Ordering::Less);
        }
        precision = precision.checked_mul(2).ok_or(WORK_OVERFLOW)?;
    }
}

fn exact_characteristic(
    branches: &[RecurrenceBranch],
    exponent: &BigRational,
    budget: &mut WorkBudget<'_>,
) -> Result<Option<Ordering>, TcsError> {
    let power = RationalPower::from_rational(exponent)?;
    let mut sum = BigRational::zero();
    for branch in branches {
        let Some(value) = power.exact_value(&branch.contraction, budget)? else {
            return Ok(None);
        };
        add_weighted(&mut sum, &branch.weight, value, budget)?;
    }
    Ok(Some(sum.cmp(&BigRational::one())))
}

fn add_weighted(
    sum: &mut BigRational,
    weight: &BigRational,
    value: BigRational,
    budget: &mut WorkBudget<'_>,
) -> Result<(), TcsError> {
    budget.charge_pair(weight, &value)?;
    let term = weight * value;
    budget.charge_pair(sum, &term)?;
    *sum += term;
    Ok(())
}

#[derive(Clone, Copy)]
struct RationalPower {
    magnitude: u32,
    degree: u32,
    negative: bool,
}

impl RationalPower {
    fn from_rational(value: &BigRational) -> Result<Self, TcsError> {
        Ok(Self {
            magnitude: value.numer().magnitude().to_u32().ok_or(WORK_OVERFLOW)?,
            degree: value.denom().to_u32().ok_or(WORK_OVERFLOW)?,
            negative: value.is_negative(),
        })
    }

    fn exact_value(
        self,
        base: &BigRational,
        budget: &mut WorkBudget<'_>,
    ) -> Result<Option<BigRational>, TcsError> {
        if self.degree == 1 {
            return rational_integer_power(base, self.magnitude, self.negative, budget).map(Some);
        }
        let (denominator, exact) = integer_root(base.denom().magnitude(), self.degree, budget)?;
        if !exact {
            return Ok(None);
        }
        let (numerator, exact) = integer_root(base.numer().magnitude(), self.degree, budget)?;
        if !exact {
            return Ok(None);
        }
        // Roots of the coprime numerator and denominator remain coprime.
        let root = BigRational::new_raw(numerator.into(), denominator.into());
        rational_integer_power(&root, self.magnitude, self.negative, budget).map(Some)
    }
}

fn rational_integer_power(
    base: &BigRational,
    exponent: u32,
    reciprocal: bool,
    budget: &mut WorkBudget<'_>,
) -> Result<BigRational, TcsError> {
    let magnitude = usize::try_from(exponent.max(1)).map_err(|_| WORK_OVERFLOW)?;
    budget.charge(
        rational_bits(base)?
            .checked_mul(magnitude)
            .ok_or(WORK_OVERFLOW)?,
    )?;
    let (numerator, denominator) = if reciprocal {
        (base.denom(), base.numer())
    } else {
        (base.numer(), base.denom())
    };
    Ok(BigRational::new_raw(
        numerator.pow(exponent),
        denominator.pow(exponent),
    ))
}

fn integer_root(
    value: &BigUint,
    degree: u32,
    budget: &mut WorkBudget<'_>,
) -> Result<(BigUint, bool), TcsError> {
    let bits = value.bits();
    budget.charge_bits(bits.max(1))?;
    if degree == 1 || value.is_zero() || value.is_one() {
        return Ok((value.clone(), true));
    }
    if bits <= u64::from(degree) {
        return Ok((BigUint::one(), false));
    }
    // Bitwise search avoids floating-point starting guesses.
    let mut root = BigUint::zero();
    for bit in (0..bits.div_ceil(u64::from(degree))).rev() {
        let trial = &root | (BigUint::one() << bit);
        let power_bits = trial
            .bits()
            .checked_mul(u64::from(degree))
            .ok_or(WORK_OVERFLOW)?;
        budget.charge_bits(power_bits)?;
        match trial.pow(degree).cmp(value) {
            Ordering::Equal => return Ok((trial, true)),
            Ordering::Less => root = trial,
            Ordering::Greater => (),
        }
    }
    Ok((root, false))
}

fn critical_integral(log_x: Expr, log_lower: Expr, log_power: i32) -> Result<Expr, TcsError> {
    let degree = i64::from(log_power) + 1;
    if degree == 0 {
        return Ok(Expr::apply("log", [log_x]));
    }
    Ok(Expr::mul([
        Expr::from(BigRational::new(1.into(), degree.into())),
        Expr::add([
            integer_power(log_x, degree)?,
            Expr::mul([Expr::from(-1), integer_power(log_lower, degree)?]),
        ]),
    ]))
}

fn noncritical_integral(
    delta: &Expr,
    log_x: Expr,
    log_lower: Expr,
    log_power: i32,
    budget: &mut WorkBudget<'_>,
) -> Result<Expr, TcsError> {
    let count = usize::try_from(log_power.unsigned_abs())
        .map_err(|_| WORK_OVERFLOW)?
        .checked_add(1)
        .ok_or(WORK_OVERFLOW)?;
    budget.reserve_states(count)?;
    let delta_bits = delta
        .as_rational()
        .map(rational_bits)
        .transpose()?
        .unwrap_or(1);
    let bits_per_degree = delta_bits.checked_add(32).ok_or(WORK_OVERFLOW)?;
    // Each endpoint has at most `count` terms, of bounded power and factorial size.
    budget.charge(
        count
            .checked_mul(count)
            .and_then(|n| n.checked_mul(bits_per_degree))
            .and_then(|n| n.checked_mul(2))
            .ok_or(WORK_OVERFLOW)?,
    )?;
    let upper = noncritical_primitive(delta, log_x, i64::from(log_power))?;
    let lower = noncritical_primitive(delta, log_lower, i64::from(log_power))?;
    Ok(Expr::add([upper, Expr::mul([Expr::from(-1), lower])]))
}

fn noncritical_primitive(delta: &Expr, t: Expr, log_power: i64) -> Result<Expr, TcsError> {
    let argument = Expr::mul([delta.clone(), t.clone()]);
    let exponential = if argument.is_zero() {
        Expr::from(1)
    } else {
        Expr::apply("exp", [argument.clone()])
    };
    let mut terms = Vec::new();
    if log_power >= 0 {
        let mut coefficient = BigInt::one();
        for degree in (0..=log_power).rev() {
            terms.push(Expr::mul([
                Expr::from(coefficient.clone()),
                integer_power(delta.clone(), degree - log_power - 1)?,
                integer_power(t.clone(), degree)?,
            ]));
            coefficient *= -degree;
        }
        Ok(Expr::mul([exponential, Expr::add(terms)]))
    } else {
        // I_{-m} = (delta I_{-(m-1)} - exp(delta*t) / t^(m-1)) / (m-1).
        let mut coefficient = BigRational::one();
        for j in (1..-log_power).rev() {
            coefficient /= BigInt::from(j);
            terms.push(Expr::mul([
                Expr::from(-&coefficient),
                integer_power(delta.clone(), -log_power - j - 1)?,
                integer_power(t.clone(), -j)?,
            ]));
        }
        let ei = Expr::mul([
            Expr::from(coefficient),
            integer_power(delta.clone(), -log_power - 1)?,
            symrs::math::exp_integral_ei(argument),
        ]);
        if terms.is_empty() {
            Ok(ei)
        } else {
            Ok(Expr::add([ei, Expr::mul([exponential, Expr::add(terms)])]))
        }
    }
}

fn integer_power(base: Expr, degree: i64) -> Result<Expr, TcsError> {
    if degree == 0 {
        return Ok(Expr::from(1));
    }
    Expr::pow(base, degree).map_err(|_| TcsError::InvalidInput("undefined symbolic power"))
}

fn normalize_rational(
    value: &BigRational,
    budget: &mut WorkBudget<'_>,
) -> Result<BigRational, TcsError> {
    if value.denom().is_zero() {
        return Err(TcsError::InvalidInput("zero rational denominator"));
    }
    budget.charge(rational_bits(value)?)?;
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

fn rational_bits(value: &BigRational) -> Result<usize, TcsError> {
    let bits = value
        .numer()
        .bits()
        .checked_add(value.denom().bits())
        .ok_or(WORK_OVERFLOW)?;
    usize::try_from(bits).map_err(|_| WORK_OVERFLOW)
}

const ISOLATION_DENOMINATOR: u32 = 16;
const UNSUPPORTED_TOLL: TcsError =
    TcsError::Unsupported("toll must be a canonical sum of rational power-log monomials");
const WORK_OVERFLOW: TcsError = TcsError::LimitExceeded("recurrence arithmetic size");

// Charge the cumulative size of integer/rational intermediates, including
// predicted power and shift sizes before allocating them.
struct WorkBudget<'a> {
    limits: &'a TcsLimits,
    used: usize,
}

impl<'a> WorkBudget<'a> {
    fn new(limits: &'a TcsLimits) -> Self {
        Self { limits, used: 0 }
    }

    fn reserve_states(&mut self, count: usize) -> Result<(), TcsError> {
        self.limits.require_states(count)?;
        self.charge(count)
    }

    fn charge(&mut self, work: usize) -> Result<(), TcsError> {
        let used = self.used.checked_add(work).ok_or(WORK_OVERFLOW)?;
        self.limits.require_work(used)?;
        self.used = used;
        Ok(())
    }

    fn charge_bits(&mut self, bits: u64) -> Result<(), TcsError> {
        self.charge(usize::try_from(bits).map_err(|_| WORK_OVERFLOW)?)
    }

    fn charge_pair(&mut self, left: &BigRational, right: &BigRational) -> Result<(), TcsError> {
        self.charge(
            rational_bits(left)?
                .checked_add(rational_bits(right)?)
                .ok_or(WORK_OVERFLOW)?,
        )
    }
}

#[cfg(test)]
mod tests;
