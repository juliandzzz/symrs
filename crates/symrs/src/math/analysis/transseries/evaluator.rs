//! Exact jet expansion and source-domain checks for one approach side.

use std::cmp::Ordering::{self, Equal, Greater};
use std::cmp::Reverse;
use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::series::{OrderedTermIter, pow_by};

use crate::{ExactConstant, Expr, ExprView, Symbol};

use super::Transmonomial as Scale;
use super::coefficient::{
    Coefficients, coefficient_power, constant_exp, constant_log, power_in_domain,
};
use super::jet::Jet;
use super::{Failure, Result};

pub(in crate::math::analysis) struct Evaluator<'a> {
    variable: &'a Symbol,
    coordinate: Jet,
    order: usize,
    used_singular_scale: bool,
    saw_bounded_oscillation: bool,
    work: symrs_core::WorkGuard,
    has_parameters: bool,
    coefficients: &'a Coefficients,
    // The evaluator fixes the side and coefficient context; refinement starts a new order.
    // Retain each source handle, including temporary exponential differences, to pin its ID.
    expansions: HashMap<usize, (Expr, Jet)>,
}

impl<'a> Evaluator<'a> {
    pub(super) fn at_infinity(
        variable: &'a Symbol,
        coefficients: &'a Coefficients,
        order: usize,
        source: &Expr,
    ) -> Result<Jet> {
        let has_parameters = source.free_symbols_iter().any(|name| name != variable);
        let mut evaluator = Self::new(variable, 1, usize::MAX, has_parameters, coefficients);
        evaluator.coordinate = Jet::term(Scale::power(Q::one()), Expr::integer(1));
        evaluator.order = order;
        let combined = evaluator.product_phase(source)?;
        let jet = evaluator.expand(combined.as_ref().unwrap_or(source))?;
        if evaluator.saw_bounded_oscillation {
            return Err(Failure::Unsupported);
        }
        Ok(jet)
    }

    pub(in crate::math::analysis) fn new(
        variable: &'a Symbol,
        local_sign: i8,
        work: usize,
        has_parameters: bool,
        coefficients: &'a Coefficients,
    ) -> Self {
        Self {
            variable,
            coordinate: Jet::term(Scale::power(-Q::one()), Expr::integer(local_sign)),
            order: 0,
            used_singular_scale: false,
            saw_bounded_oscillation: false,
            work: symrs_core::WorkGuard::with_limit(Some(work)),
            has_parameters,
            coefficients,
            expansions: HashMap::new(),
        }
    }

    pub(in crate::math::analysis) fn refine(&mut self, max_order: usize) -> bool {
        if self.saw_bounded_oscillation || self.order >= max_order {
            return false;
        }
        self.order = self.order.saturating_mul(2).max(1).min(max_order);
        self.expansions.clear();
        true
    }

    pub(in crate::math::analysis) fn expansion_metadata(&self) -> (usize, bool) {
        (self.order, self.used_singular_scale || self.has_parameters)
    }

    pub(in crate::math::analysis) fn undecided_expansion(&self) -> Failure {
        if self.saw_bounded_oscillation {
            Failure::Unsupported
        } else {
            Failure::NeedMoreTerms
        }
    }

    // Compare pure exponential products in logarithmic coordinates before
    // attempting to truncate the individual, potentially infinite large phases.
    fn product_phase(&mut self, expression: &Expr) -> Result<Option<Expr>> {
        let ExprView::Mul(factors) = expression.view() else {
            return Ok(None);
        };
        let mut phases = Vec::new();
        for factor in factors {
            let (base, weight) = match factor.view() {
                ExprView::Pow { base, exponent } => (base, Some(exponent)),
                _ => (factor, None),
            };
            let ExprView::Function {
                function,
                args: [phase],
            } = base.view()
            else {
                return Ok(None);
            };
            if function.name() != "exp" {
                return Ok(None);
            }
            phases.push((phase, weight));
        }
        let mut terms = Vec::new();
        for (phase, weight) in phases {
            // Even a cancelled phase must be defined on this side.
            self.expand(phase)?;
            terms.push(match weight {
                Some(n) => Expr::integer(n.clone()) * phase,
                None => phase.clone(),
            });
        }
        Ok(Some(Expr::apply("exp", [Expr::add(terms)])))
    }

    pub(in crate::math::analysis) fn expand_for_limit(
        &mut self,
        expression: &Expr,
    ) -> Result<(Jet, bool)> {
        let combined = self.product_phase(expression)?;
        let expression = combined.as_ref().unwrap_or(expression);
        let failure = match self.expand(expression) {
            Ok(jet) => return Ok((jet, false)),
            Err(failure @ (Failure::Unsupported | Failure::NeedMoreTerms)) => failure,
            Err(error) => return Err(error),
        };
        // A divergent log is enough to decide exp(f) even if f has infinitely
        // many large terms (e.g. exp(x + 1/x)) or symbolic leading coefficients.
        let phase = match expression.view() {
            ExprView::Function {
                function,
                args: [argument],
            } if function.name() == "exp" => self.expand(argument)?,
            ExprView::Function {
                function,
                args: [base, exponent],
            } if function.name() == "real_power" => self.power_argument(base, exponent)?,
            _ => return Err(failure),
        };
        if phase
            .terms
            .last_key_value()
            .is_some_and(|(scale, _)| *scale > Scale::default())
        {
            self.used_singular_scale = true;
            Ok((phase, true))
        } else {
            Err(failure)
        }
    }

    pub(in crate::math::analysis) fn sign(&self, jet: &Jet) -> Result<Ordering> {
        match jet.leading()? {
            Some((_, coefficient)) => match self.coefficients.sign(coefficient)? {
                Equal => Err(Failure::Unknown),
                sign => Ok(sign),
            },
            None => Ok(Equal),
        }
    }

    pub(in crate::math::analysis) fn spend(&mut self, cost: usize) -> Result<()> {
        self.work.charge(cost).map_err(|_| Failure::ResourceLimit)
    }

    pub(in crate::math::analysis) fn expand(&mut self, expression: &Expr) -> Result<Jet> {
        if let Some((_, jet)) = self.expansions.get(&expression.value_node_id()) {
            return Ok(jet.clone());
        }
        // Postorder scheduling keeps tall towers off the call stack. Shared DAG
        // nodes retain the same expansion even when reached at different depths.
        let mut stack = vec![(expression, false)];
        while let Some((node, ready)) = stack.pop() {
            let key = node.value_node_id();
            if self.expansions.contains_key(&key) {
                continue;
            }
            if !ready {
                self.spend(1)?;
                stack.push((node, true));
                stack.extend(node.children().iter().map(|child| (child, false)));
                continue;
            }
            let jet = self.expand_uncached(node)?;
            self.expansions.insert(key, (node.clone(), jet));
        }
        Ok(self.expansions[&expression.value_node_id()].1.clone())
    }

    fn expand_uncached(&mut self, expression: &Expr) -> Result<Jet> {
        match expression.view() {
            ExprView::Rational(coefficient) => Ok(Jet::constant(Expr::from_normalized_rational(
                coefficient.clone(),
            ))),
            ExprView::Symbol(symbol) if symbol == self.variable => Ok(self.coordinate.clone()),
            ExprView::Symbol(symbol) => Ok(Jet::constant(Expr::symbol(symbol.name()))),
            ExprView::Add(terms) => {
                if let [a, b] = terms
                    && let Some(difference) = self.exponential_difference(a, b)?
                {
                    return Ok(difference);
                }
                let mut sum = Jet::default();
                for term in terms {
                    let term = self.expand(term)?;
                    self.add(&mut sum, term)?;
                }
                Ok(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = Jet::constant(Expr::integer(1));
                for factor in factors {
                    let term = self.expand(factor)?;
                    product = self.multiply(&product, &term)?;
                }
                Ok(product)
            }
            ExprView::Pow { base, exponent } => {
                let base = self.expand(base)?;
                self.power(base, &Q::from_integer(exponent.clone()))
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.expand(base)?;
                self.power(base, exponent)
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("exp", [argument]) => {
                    let argument = self.expand(argument)?;
                    self.exp(argument)
                }
                ("log", [argument]) => {
                    let argument = self.expand(argument)?;
                    self.log(argument)
                }
                ("sin" | "cos", [argument]) => {
                    let z = self.expand(argument)?;
                    self.trigonometric(z, function.name() == "sin")
                }
                ("sqrt" | "Sqrt", [argument]) => {
                    let argument = self.expand(argument)?;
                    self.power(argument, &Q::new(1.into(), 2.into()))
                }
                ("abs" | "Abs", [argument]) => self.abs(argument),
                ("atan" | "arctan" | "ArcTan", [argument]) => self.atan(argument),
                ("tanh" | "Tanh", [argument]) => self.tanh(argument),
                ("SinIntegral", [argument]) => self.sin_integral(argument),
                ("Pi" | "E", []) => Ok(Jet::constant(expression.without_conditions())),
                ("erf" | "Erf" | "erfc" | "Erfc", [argument]) => {
                    let z = self.expand(argument)?;
                    self.erf(z, matches!(function.name(), "erfc" | "Erfc"))
                }
                (
                    "Gamma" | "gamma" | "LogGamma" | "ln_gamma" | "log_gamma" | "loggamma",
                    [argument],
                ) => {
                    let z = self.expand(argument)?;
                    let log = self.log_gamma(z)?;
                    if matches!(function.name(), "gamma" | "Gamma") {
                        self.exp(log)
                    } else {
                        Ok(log)
                    }
                }
                ("Ei" | "ExpIntegralEi", [argument]) => {
                    let z = self.expand(argument)?;
                    if z.extent().is_none_or(|s| *s <= Scale::default()) {
                        return Err(Failure::Unsupported);
                    }
                    self.sign(&z)?;
                    self.exponential_tail(z, false)
                }
                ("real_power", [base, exponent]) => {
                    let argument = self.power_argument(base, exponent)?;
                    self.exp(argument)
                }
                _ => Err(Failure::Unsupported),
            },
        }
    }

    fn exponential_difference(&mut self, a: &Expr, b: &Expr) -> Result<Option<Jet>> {
        let (Some((a_sign, a_arg)), Some((b_sign, b_arg))) =
            (signed_exponent(a), signed_exponent(b))
        else {
            return Ok(None);
        };
        if a_sign == b_sign {
            return Ok(None);
        }
        let delta = self.expand(&(a_arg - b_arg))?;
        if delta
            .extent()
            .is_some_and(|extent| extent >= &Scale::default())
        {
            return Ok(None);
        }
        let tail = self.taylor(&delta, Taylor::Expm1)?;
        let base = self.expand(b_arg)?;
        let factor = self.exp(base)?;
        let signed_factor = self.multiply(&factor, &Jet::constant(Expr::integer(a_sign)))?;
        self.multiply(&signed_factor, &tail).map(Some)
    }

    fn abs(&mut self, argument: &Expr) -> Result<Jet> {
        let argument = self.expand(argument)?;
        self.used_singular_scale = true;
        match self.sign(&argument)? {
            Greater => Ok(argument),
            Ordering::Less => self.multiply(&argument, &Jet::constant(Expr::integer(-1))),
            Equal => Ok(Jet::default()),
        }
    }

    fn trigonometric(&mut self, mut argument: Jet, sine: bool) -> Result<Jet> {
        let one = Scale::default();
        if argument.extent().is_some_and(|s| s > &one) || argument.remainder.as_ref() == Some(&one)
        {
            self.used_singular_scale = true;
            self.saw_bounded_oscillation |= argument
                .terms
                .last_key_value()
                .is_some_and(|(scale, _)| scale > &one);
            let mut bounded = Jet::default();
            bounded.truncate(one);
            return Ok(bounded);
        }
        let Some(angle) = argument.terms.remove(&one) else {
            return self.taylor(&argument, if sine { Taylor::Sin } else { Taylor::Cos });
        };
        let value = |head| {
            crate::math::elementary_simplification::exact_trig_value(head, &angle)
                .unwrap_or_else(|| Expr::apply(head, [angle.clone()]))
        };
        let center = Jet::constant(value(if sine { "sin" } else { "cos" }));
        if argument.extent().is_none() {
            return Ok(center);
        }
        let slope = Jet::constant(if sine { value("cos") } else { -value("sin") });
        let sin = self.taylor(&argument, Taylor::Sin)?;
        let cos = self.taylor(&argument, Taylor::Cos)?;
        let mut result = self.multiply(&center, &cos)?;
        let odd = self.multiply(&slope, &sin)?;
        self.add(&mut result, odd)?;
        Ok(result)
    }

    fn atan(&mut self, argument: &Expr) -> Result<Jet> {
        let z = self.expand(argument)?;
        let Some(extent) = z.extent() else {
            return Ok(z);
        };
        self.used_singular_scale = true;
        match extent.cmp(&Scale::default()) {
            Ordering::Less => self.taylor(&z, Taylor::Atan),
            Equal => Err(Failure::Unsupported),
            Greater => {
                let value = self.signed_half_pi(&z)?;
                let negative_inverse = self.power(z, &(-Q::one()))?;
                let negative_inverse =
                    self.multiply(&negative_inverse, &Jet::constant(Expr::integer(-1)))?;
                let mut result = self.taylor(&negative_inverse, Taylor::Atan)?;
                result.insert(Scale::default(), value);
                Ok(result)
            }
        }
    }

    fn tanh(&mut self, argument: &Expr) -> Result<Jet> {
        let z = self.expand(argument)?;
        self.used_singular_scale = true;
        let doubled = self.multiply(&z, &Jet::constant(Expr::integer(2)))?;
        let mut numerator = self.exp(doubled)?;
        let mut denominator = numerator.clone();
        numerator.insert(Scale::default(), Expr::integer(-1));
        denominator.insert(Scale::default(), Expr::integer(1));
        let inverse = self.power(denominator, &(-Q::one()))?;
        self.multiply(&numerator, &inverse)
    }

    fn sin_integral(&mut self, argument: &Expr) -> Result<Jet> {
        let z = self.expand(argument)?;
        let Some(extent) = z.extent() else {
            return Ok(z);
        };
        self.used_singular_scale = true;
        match extent.cmp(&Scale::default()) {
            Ordering::Less => self.taylor(&z, Taylor::SinIntegral),
            Equal => Err(Failure::Unsupported),
            Greater => {
                self.saw_bounded_oscillation = true;
                let mut result = Jet::constant(self.signed_half_pi(&z)?);
                result.truncate(extent.raised(&(-Q::one())));
                Ok(result)
            }
        }
    }

    fn signed_half_pi(&self, z: &Jet) -> Result<Expr> {
        let sign = if self.sign(z)? == Greater { 1 } else { -1 };
        Ok(
            Expr::from_normalized_rational(Q::new(sign.into(), 2.into()))
                * Expr::exact_constant(ExactConstant::Pi),
        )
    }

    // Stirling is expanded for log Gamma first. This keeps both the factorial
    // phase and lower corrections visible to the same log/exp cancellation rules.
    fn log_gamma(&mut self, z: Jet) -> Result<Jet> {
        let extent = z
            .extent()
            .filter(|s| **s > Scale::default())
            .ok_or(Failure::Unsupported)?
            .clone();
        if self.sign(&z)? != Greater {
            return Err(Failure::Unsupported);
        }
        let log = self.log(z.clone())?;
        let mut shifted = z.clone();
        shifted.insert(
            Scale::default(),
            Expr::from_normalized_rational(Q::new((-1).into(), 2.into())),
        );
        let mut result = self.multiply(&shifted, &log)?;
        let negative = self.multiply(&z, &Jet::constant(Expr::integer(-1)))?;
        self.add(&mut result, negative)?;
        let root = coefficient_power(
            &(Expr::integer(2) * Expr::exact_constant(ExactConstant::Pi)),
            &Q::new(1.into(), 2.into()),
        );
        result.insert(Scale::default(), constant_log(root));
        let degree = self
            .order
            .checked_add(self.order % 2)
            .ok_or(Failure::ResourceLimit)?;
        self.spend(degree)?;
        let bernoulli = symrs_algebra::ntheory::bernoulli_numbers(degree)
            .map_err(|_| Failure::ResourceLimit)?;
        for k in (2..=degree).step_by(2) {
            crate::check_cancelled().map_err(|_| Failure::ResourceLimit)?;
            let coefficient = &bernoulli[k] / BigInt::from(k) / BigInt::from(k - 1);
            let inverse = self.power(z.clone(), &Q::from_integer(-BigInt::from(k - 1)))?;
            let term = self.multiply(
                &inverse,
                &Jet::constant(Expr::from_normalized_rational(coefficient)),
            )?;
            self.add(&mut result, term)?;
        }
        result.truncate(extent.raised(&Q::from_integer(-BigInt::from(degree) - 1)));
        Ok(result)
    }

    // Ei(z) ~ exp(z)/z sum k!/z^k; erfc(z) has step z^-2 and
    // coefficient ratio -(2k-1)/2. Both are Poincaré, not convergent, series.
    fn exponential_tail(&mut self, z: Jet, gaussian: bool) -> Result<Jet> {
        let inverse = self.power(z.clone(), &(-Q::one()))?;
        let (phase, step, prefactor) = if gaussian {
            let square = self.multiply(&z, &z)?;
            let negative = self.multiply(&square, &Jet::constant(Expr::integer(-1)))?;
            let scale = coefficient_power(
                &Expr::exact_constant(ExactConstant::Pi),
                &Q::new((-1).into(), 2.into()),
            );
            (
                negative,
                self.multiply(&inverse, &inverse)?,
                self.multiply(&inverse, &Jet::constant(scale))?,
            )
        } else {
            (z, inverse.clone(), inverse)
        };
        let exp = self.exp(phase)?;
        let prefactor = self.multiply(&prefactor, &exp)?;
        let mut sum = Jet::constant(Expr::integer(1));
        let mut term = sum.clone();
        for k in 1..=self.order {
            crate::check_cancelled().map_err(|_| Failure::ResourceLimit)?;
            let mut factor = Q::from_integer(k.into());
            if gaussian {
                factor = Q::new(1.into(), 2.into()) - factor;
            }
            term = self.multiply(&term, &step)?;
            term = self.multiply(
                &term,
                &Jet::constant(Expr::from_normalized_rational(factor)),
            )?;
            self.add(&mut sum, term.clone())?;
        }
        let step = step.extent().ok_or(Failure::Unknown)?;
        sum.truncate(step.raised(&Q::from_integer(BigInt::from(self.order) + 1)));
        self.multiply(&prefactor, &sum)
    }

    fn erf(&mut self, argument: Jet, complement: bool) -> Result<Jet> {
        let mut value = Jet::default();
        if let Some(extent) = argument.extent().cloned() {
            self.used_singular_scale = true;
            if extent > Scale::default() {
                let sign = self.sign(&argument)?;
                let tail = self.exponential_tail(argument, true)?;
                value = self.multiply(&tail, &Jet::constant(Expr::integer(-1)))?;
                value.insert(
                    Scale::default(),
                    Expr::integer(if sign == Greater { 1 } else { -1 }),
                );
            } else if extent < Scale::default() {
                let pi = Expr::exact_constant(ExactConstant::Pi);
                let scale =
                    Expr::integer(2) * coefficient_power(&pi, &Q::new((-1).into(), 2.into()));
                let square = self.multiply(&argument, &argument)?;
                let mut term = self.multiply(&argument, &Jet::constant(scale))?;
                value = term.clone();
                for k in 1..=self.order / 2 {
                    let n = BigInt::from(k);
                    let q = Q::new(1 - &n * 2, (&n * 2 + 1) * n);
                    term = self.multiply(&term, &square)?;
                    term =
                        self.multiply(&term, &Jet::constant(Expr::from_normalized_rational(q)))?;
                    self.add(&mut value, term.clone())?;
                }
                value.truncate(
                    extent.raised(&Q::from_integer(BigInt::from(self.order / 2) * 2 + 3)),
                );
            } else {
                return Err(Failure::Unsupported);
            }
        }
        if complement {
            value = self.multiply(&value, &Jet::constant(Expr::integer(-1)))?;
            value.insert(Scale::default(), Expr::integer(1));
        }
        Ok(value)
    }

    fn power_argument(&mut self, base: &Expr, exponent: &Expr) -> Result<Jet> {
        let base = self.expand(base)?;
        let log = self.log(base)?;
        let exponent = self.expand(exponent)?;
        self.multiply(&log, &exponent)
    }

    pub(in crate::math::analysis) fn add(&mut self, sum: &mut Jet, other: Jet) -> Result<()> {
        if let Some(remainder) = other.remainder {
            sum.truncate(remainder);
        }
        // Inserting a monomial must not rebuild the accumulated support.
        if other.terms.len() <= 1 {
            if let Some((scale, coefficient)) = other.terms.into_iter().next() {
                self.spend(coefficient.node_count())?;
                sum.insert(scale, coefficient);
            }
            return Ok(());
        }
        let left: Vec<_> = std::mem::take(&mut sum.terms).into_iter().collect();
        let right: Vec<_> = other.terms.into_iter().collect();
        for (_, coefficient) in &right {
            self.spend(coefficient.node_count())?;
        }
        for term in OrderedTermIter::add(&left, &right, &CanonicalRing) {
            let (scale, coefficient) = term.map_err(|_| Failure::ResourceLimit)?;
            sum.insert(scale, coefficient);
        }
        Ok(())
    }

    pub(in crate::math::analysis) fn multiply(&mut self, left: &Jet, right: &Jet) -> Result<Jet> {
        let mut product = Jet::default();
        let (Some(left_extent), Some(right_extent)) = (left.extent(), right.extent()) else {
            return Ok(product);
        };
        if let Some(remainder) = &left.remainder {
            product.truncate(remainder.product(right_extent));
        }
        if let Some(remainder) = &right.remainder {
            product.truncate(remainder.product(left_extent));
        }
        if left.terms.is_empty() || right.terms.is_empty() {
            return Ok(product);
        }
        let lhs = self.product_support(left, right.terms.len())?;
        let rhs = self.product_support(right, left.terms.len())?;
        if let ([(a, x)], [(b, y)]) = (lhs.as_slice(), rhs.as_slice()) {
            product.insert(a.0.product(&b.0), normalize_product(x * y));
            return Ok(product);
        }
        let scale = |a: &Reverse<Scale>, b: &Reverse<Scale>| Reverse(a.0.product(&b.0));
        for term in OrderedTermIter::mul_by(&lhs, &rhs, scale, &CanonicalRing) {
            let (Reverse(key), coefficient) = term.map_err(|_| Failure::ResourceLimit)?;
            if product
                .remainder
                .as_ref()
                .is_some_and(|bound| key <= *bound)
            {
                break;
            }
            product.insert(key, normalize_product(coefficient));
        }
        Ok(product)
    }

    // Each term participates in one pair per term of the opposite support.
    // Charge the full product even when the remainder bounds stop the stream early.
    fn product_support(
        &mut self,
        jet: &Jet,
        partners: usize,
    ) -> Result<Vec<(Reverse<Scale>, Expr)>> {
        jet.terms
            .iter()
            .rev()
            .map(|(key, coefficient)| {
                let work = coefficient
                    .node_count()
                    .checked_add(key.phase_size())
                    .and_then(|cost| cost.checked_mul(partners))
                    .ok_or(Failure::ResourceLimit)?;
                self.spend(work)?;
                Ok((Reverse(key.clone()), coefficient.clone()))
            })
            .collect()
    }

    pub(in crate::math::analysis) fn relative_tail(
        &mut self,
        tail: &Jet,
        scale: &Scale,
        coefficient: &Expr,
    ) -> Result<Jet> {
        if tail.extent().is_none() {
            return Ok(Jet::default());
        }
        let inverse = -Q::one();
        self.multiply(
            tail,
            &Jet::term(
                scale.raised(&inverse),
                coefficient_power(coefficient, &inverse),
            ),
        )
    }

    fn power(&mut self, mut base: Jet, exponent: &Q) -> Result<Jet> {
        if self.has_parameters && exponent.is_integer() && exponent.is_positive() {
            let power = exponent.numer().to_usize().ok_or(Failure::ResourceLimit)?;
            return pow_by(Jet::constant(Expr::integer(1)), base, power, |a, b| {
                self.multiply(a, b)
            });
        }
        let leading = base.leading()?;
        if leading.is_none() {
            return if exponent.is_positive() {
                Ok(base)
            } else {
                Err(Failure::OutsideDomain)
            };
        };
        if exponent.is_integer() {
            let (_, coefficient) = leading.expect("nonzero base has a leading term");
            if !self.coefficients.nonzero(coefficient)? {
                return Err(Failure::Unknown);
            }
        } else if !power_in_domain(self.sign(&base)?, exponent) {
            return Err(Failure::OutsideDomain);
        }
        let (scale, coefficient) = base
            .terms
            .pop_last()
            .expect("nonzero base has a leading term");
        if base.extent().is_none() {
            return Ok(Jet::term(
                scale.raised(exponent),
                coefficient_power(&coefficient, exponent),
            ));
        }
        let relative = self.relative_tail(&base, &scale, &coefficient)?;
        let factor = Jet::term(
            scale.raised(exponent),
            coefficient_power(&coefficient, exponent),
        );
        let series = self.taylor(&relative, Taylor::Binomial(exponent))?;
        self.multiply(&factor, &series)
    }

    fn exp(&mut self, mut argument: Jet) -> Result<Jet> {
        let one = Scale::default();
        if argument
            .remainder
            .as_ref()
            .is_some_and(|bound| bound >= &one)
        {
            return Err(self.undecided_expansion());
        }
        let significant = argument.terms.split_off(&one);
        let mut scale = Scale::default();
        let mut coefficient = Expr::integer(1);
        for (growth, value) in significant {
            if growth == one {
                coefficient = constant_exp(value);
            } else {
                scale.insert_phase(
                    growth,
                    value.as_rational().ok_or(Failure::Unsupported)?.clone(),
                );
            }
        }
        self.used_singular_scale |= scale != one;
        if argument.extent().is_none() {
            return Ok(Jet::term(scale, coefficient));
        }
        let series = self.taylor(&argument, Taylor::Exp)?;
        self.multiply(&Jet::term(scale, coefficient), &series)
    }

    fn log(&mut self, mut argument: Jet) -> Result<Jet> {
        if self.sign(&argument)? != Greater {
            return Err(Failure::OutsideDomain);
        }
        let (scale, coefficient) = argument
            .terms
            .pop_last()
            .expect("positive argument has a leading term");
        self.used_singular_scale |= scale != Scale::default();
        let relative = self.relative_tail(&argument, &scale, &coefficient)?;
        let mut series = self.taylor(&relative, Taylor::Log1p)?;
        for (growth, value) in scale.phase() {
            series.insert(growth, Expr::from_normalized_rational(value));
        }
        series.insert(Scale::default(), constant_log(coefficient));
        Ok(series)
    }

    fn taylor(&mut self, correction: &Jet, function: Taylor<'_>) -> Result<Jet> {
        let mut coefficient = Q::one();
        let unit = || Jet::constant(Expr::integer(1));
        let mut series = if matches!(
            function,
            Taylor::Log1p | Taylor::Sin | Taylor::SinIntegral | Taylor::Atan | Taylor::Expm1
        ) {
            Jet::default()
        } else {
            unit()
        };
        let Some(extent) = correction.extent() else {
            return Ok(series);
        };
        assert!(
            extent < &Scale::default(),
            "analytic correction must vanish"
        );
        let mut power = unit();
        let last = self.order.checked_add(1).ok_or(Failure::ResourceLimit)?;
        for k in 1..=last {
            crate::check_cancelled().map_err(|_| Failure::ResourceLimit)?;
            let n = Q::from_integer(k.into());
            coefficient = match function {
                Taylor::Exp | Taylor::Sin | Taylor::Cos | Taylor::SinIntegral | Taylor::Expm1 => {
                    coefficient / &n
                }
                Taylor::Atan => Q::one() / &n,
                Taylor::Log1p => {
                    Q::from_integer(if k % 2 == 0 { (-1).into() } else { 1.into() }) / &n
                }
                Taylor::Binomial(exponent) => coefficient * (exponent + (Q::one() - &n)) / &n,
            };
            if coefficient.is_zero() {
                break;
            }
            if k > self.order {
                // It is cheaper to prune before multiplying by another correction.
                series.truncate(extent.raised(&n));
                break;
            }
            power = self.multiply(&power, correction)?;
            let term = self.multiply(
                &power,
                &Jet::constant(Expr::from_normalized_rational(
                    if matches!(function, Taylor::SinIntegral) {
                        &coefficient / &n
                    } else {
                        coefficient.clone()
                    },
                )),
            )?;
            if match function {
                Taylor::Sin | Taylor::SinIntegral | Taylor::Atan => k % 2 == 1,
                Taylor::Cos => k % 2 == 0,
                _ => true,
            } {
                let sign = if matches!(
                    function,
                    Taylor::Sin | Taylor::Cos | Taylor::SinIntegral | Taylor::Atan
                ) && k / 2 % 2 == 1
                {
                    -1
                } else {
                    1
                };
                let term = if sign < 0 {
                    self.multiply(&term, &Jet::constant(Expr::integer(sign)))?
                } else {
                    term
                };
                self.add(&mut series, term)?;
            }
        }
        Ok(series)
    }
}

fn normalize_product(coefficient: Expr) -> Expr {
    if coefficient.as_rational().is_some() {
        coefficient
    } else {
        crate::math::combine_fractional_powers(&coefficient, None)
    }
}

fn signed_exponent(expr: &Expr) -> Option<(i8, &Expr)> {
    match expr.view() {
        ExprView::Function {
            function,
            args: [arg],
        } if function.name() == "exp" => Some((1, arg)),
        ExprView::Mul([first, exp]) if first.as_rational().is_some_and(|x| x == &(-Q::one())) => {
            let ExprView::Function {
                function,
                args: [arg],
            } = exp.view()
            else {
                return None;
            };
            (function.name() == "exp").then_some((-1, arg))
        }
        _ => None,
    }
}

enum Taylor<'a> {
    Exp,
    Expm1,
    Sin,
    SinIntegral,
    Atan,
    Cos,
    Log1p,
    Binomial(&'a Q),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Assumptions;

    fn coefficients(variable: &Symbol) -> Coefficients {
        let Ok(Ok(coefficients)) = Coefficients::new(variable, &Assumptions::new(), &[]) else {
            panic!("empty assumptions must be consistent");
        };
        coefficients
    }

    #[test]
    fn shared_analytic_jets_refine_under_a_linear_work_budget() {
        let variable = Symbol::new("x");
        let coefficients = coefficients(&variable);
        let mut expression = Expr::symbol("x");
        for depth in 1..=30 {
            expression = Expr::add([
                Expr::apply("sin", [expression.clone()]),
                Expr::apply("atan", [expression]),
            ]);
            if matches!(depth, 8 | 16 | 30) {
                let mut evaluator = Evaluator::new(&variable, -1, 32 * depth, false, &coefficients);
                let Ok(coarse) = evaluator.expand(&expression) else {
                    panic!("coarse jet exceeded its budget at depth {depth}");
                };
                assert!(coarse.terms.is_empty());
                assert!(coarse.remainder.is_some());
                assert!(evaluator.refine(1));
                let Ok((jet, false)) = evaluator.expand_for_limit(&expression) else {
                    panic!("refined jet exceeded its budget at depth {depth}");
                };
                assert_eq!(
                    jet.terms.get(&Scale::power(-Q::one())),
                    Some(&Expr::integer(-(1_i64 << depth))),
                );
            }
        }
    }

    #[test]
    fn cached_jets_respect_depth_and_temporary_exponential_differences() {
        let variable = Symbol::new("x");
        let coefficients = coefficients(&variable);
        let mut evaluator = Evaluator::new(&variable, 1, 4096, false, &coefficients);
        assert!(evaluator.refine(1));
        let x = Expr::symbol("x");
        let exp_x = Expr::apply("exp", [x.clone()]);
        assert!(evaluator.expand(&exp_x).is_ok());
        let mut tower = x.clone();
        for _ in 0..128 {
            tower = Expr::apply("sin", [tower]);
        }
        assert_eq!(
            evaluator
                .expand(&tower)
                .unwrap()
                .terms
                .get(&Scale::power(-Q::one())),
            Some(&Expr::integer(1))
        );
        for n in 2..=16 {
            let difference = Expr::apply("exp", [Expr::integer(n) * x.clone()]) - &exp_x;
            let Ok(jet) = evaluator.expand(&difference) else {
                panic!("expected a linear leading term for exp({n}x) - exp(x)");
            };
            assert_eq!(
                jet.terms.get(&Scale::power(-Q::one())),
                Some(&Expr::integer(n - 1))
            );
        }
    }
}
