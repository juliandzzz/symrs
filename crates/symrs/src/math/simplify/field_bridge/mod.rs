//! A reversible, system-wide alphabet for exact rational-function calculations.
//!
//! The rational field itself cannot encode algebraic relations or holes. Call
//! [`ExprFieldBridge::reduce`] after external field arithmetic (or [`ExprFieldBridge::restore`],
//! which reduces automatically). A formal nonzero is not proof of analytic nonvanishing.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::{AlgebraicLift, extension::ExtensionError};
use thiserror::Error;

mod conversion;
mod powers;
pub(super) mod quadratic;

pub use conversion::ConversionLimits;

use super::{
    AtomTable, map_rational, protect_nonrational_atoms,
    radical_simplification::combine_fractional_powers,
};
use crate::math::RationalFunctionError;
use crate::{
    DomainCondition, Expr, ExprView, RationalFunction, Symbol, check_cancelled, substitute,
};
use quadratic::cancel_quadratic_radicals;

/// By default all nonrational atoms are independent and domain guards survive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BridgeOptions {
    /// Reduce the exact imaginary constant, not a symbol named `I`.
    pub gaussian_i: bool,
    /// Reduce algebraic constants, symbolic square roots and guarded affine factors.
    pub quadratic_radicals: bool,
    pub preserve_conditions: bool,
    pub allow_opaque_atoms: bool,
    /// Optional per-operation bound on nodes visited by bridge passes.
    pub max_steps: Option<usize>,
    /// Optional bound on each expression DAG inspected by the bridge.
    pub max_nodes: Option<usize>,
}

impl Default for BridgeOptions {
    fn default() -> Self {
        Self {
            gaussian_i: false,
            quadratic_radicals: false,
            preserve_conditions: true,
            allow_opaque_atoms: true,
            max_steps: None,
            max_nodes: None,
        }
    }
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum BridgeError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error("nonrational atom in a strict field embedding")]
    OpaqueAtom(Expr),
    #[error("field bridge exceeded the {resource} bound of {limit}")]
    Limit {
        resource: &'static str,
        limit: usize,
    },
}

impl From<ExtensionError> for BridgeError {
    fn from(error: ExtensionError) -> Self {
        match error {
            ExtensionError::Cancelled(reason) => reason.into(),
            ExtensionError::DivisionByZero => RationalFunctionError::ZeroDenominator.into(),
            other => RationalFunctionError::UnsupportedExpression(other.to_string()).into(),
        }
    }
}

/// Use a single bridge per system. Each restored result carries the union of
/// guards from all successfully interned entries, including canceled factors.
/// Use separate bridges for expressions with independent domains.
///
/// ```
/// use symrs::math::simplify::ExprFieldBridge;
/// use symrs::Expr;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let f = Expr::apply("f", [Expr::symbol("x")]);
/// let mut bridge = ExprFieldBridge::default();
/// let entries = bridge.intern_many([&f, &(&f + 1)])?;
/// assert_eq!(bridge.restore(&entries[1].sub(&entries[0])?)?, Expr::integer(1));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Default)]
pub struct ExprFieldBridge {
    options: BridgeOptions,
    table: AtomTable,
    conversion: ConversionLimits,
    guards: BTreeSet<DomainCondition>,
    constants: HashMap<Expr, Expr>,
    squares: HashMap<Expr, Expr>,
}

/// Combines denominators and cancels common factors, restoring the original atom alphabet.
pub fn together_expr(expr: &Expr, options: BridgeOptions) -> Result<Expr, BridgeError> {
    let mut bridge = ExprFieldBridge::new(options);
    let value = bridge.intern_expr(expr)?;
    bridge.restore_reduced(&value, &mut Budget::new(options))
}

/// Opaque field identities do not assume any relation among distinct atoms.
#[derive(Clone, Copy, Debug)]
pub(crate) enum OpaquePolicy {
    Independent,
    /// Use B^(n+r) = B^n B^r with 0 <= r < 1 on the source domain.
    SplitFractionalPowers,
}

pub(crate) fn normalize_opaque(
    expr: &Expr,
    policy: OpaquePolicy,
    max_nodes: Option<usize>,
) -> Result<Expr, BridgeError> {
    let (bridge, formal) = ExprFieldBridge::opaque_value(expr, policy, max_nodes)?;
    let reduced = match policy {
        OpaquePolicy::Independent => RationalFunction::simplify_expr_preserving_domain(&formal)?,
        // The extra negative integral powers exist only in the formalization.
        OpaquePolicy::SplitFractionalPowers => RationalFunction::cancel_expr_algebraic(&formal)?,
    };
    bridge.restore_expr(&reduced)
}

/// A sufficient identity test on a domain already certified by the caller.
pub(crate) fn prove_opaque_zero(expr: &Expr) -> bool {
    ExprFieldBridge::opaque_value(expr, OpaquePolicy::Independent, None).is_ok_and(|(_, formal)| {
        formal != expr.without_conditions()
            && crate::math::exact_equal(&formal, &Expr::integer(0))
                == crate::math::PredicateDecision::True
    })
}

impl ExprFieldBridge {
    pub fn new(options: BridgeOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Apply intermediate field bounds in addition to the DAG traversal budget.
    #[must_use]
    pub const fn with_conversion_limits(mut self, limits: ConversionLimits) -> Self {
        self.conversion = limits;
        self
    }

    /// Protect a system in one shared alphabet, reserving even the symbols in later equations.
    pub fn protect_many(
        &mut self,
        expressions: &[Expr],
        reserved: &[Symbol],
    ) -> Result<Vec<Expr>, BridgeError> {
        self.reserve_symbols(reserved.iter().cloned());
        for expr in expressions {
            self.reserve_input(expr, &mut Budget::new(self.options))?;
        }
        expressions
            .iter()
            .map(|expr| {
                self.table
                    .protect(expr, self.options.allow_opaque_atoms, |_| true)
            })
            .collect()
    }

    /// Protect opaque leaves without expanding powers or cancelling denominators.
    /// Use this before a solver that enforces its own expansion budget. Unlike
    /// `intern_expr`, this only renames atoms (also in guards), preserving each
    /// input domain separately; no generator relations are applied. Reserve the
    /// symbols of a batch before the first call.
    pub fn protect_expr(&mut self, expr: &Expr) -> Result<Expr, BridgeError> {
        self.protect_expr_where(expr, |_| true)
    }

    /// Select among function calls and rational powers by their unguarded value.
    /// Every source symbol, even in an unselected node or guard, is reserved.
    pub(crate) fn protect_expr_where(
        &mut self,
        expr: &Expr,
        select: impl Fn(&Expr) -> bool,
    ) -> Result<Expr, BridgeError> {
        self.reserve_input(expr, &mut Budget::new(self.options))?;
        self.table
            .protect(expr, self.options.allow_opaque_atoms, select)
    }

    // Reserve before stripping conditions: their symbols must stay outside the
    // formal alphabet even when only the algebraic value enters the field.
    fn opaque_value(
        expr: &Expr,
        policy: OpaquePolicy,
        max_nodes: Option<usize>,
    ) -> Result<(Self, Expr), BridgeError> {
        let mut bridge = Self::new(BridgeOptions {
            max_nodes,
            ..Default::default()
        });
        let mut budget = Budget::new(bridge.options);
        bridge.reserve_input(expr, &mut budget)?;
        let value = expr.without_conditions();
        let formal = match policy {
            OpaquePolicy::Independent => bridge.table.protect(&value, true, |_| true)?,
            OpaquePolicy::SplitFractionalPowers => {
                powers::SplitPowers::new(&mut bridge.table).encode(&value)?
            }
        };
        budget.inspect(&formal, |_| Ok(()))?;
        bridge
            .guards
            .extend(expr.domain_conditions().iter().cloned());
        Ok((bridge, formal))
    }

    /// Reserve external coordinates (for example a partial-fraction variable)
    /// before interning any expressions.
    pub fn reserve_symbols(&mut self, symbols: impl IntoIterator<Item = Symbol>) {
        self.table.reserve(symbols);
    }

    /// Pre-reserve the whole input alphabet so ordinary variables are unchanged.
    pub fn intern_many<'a>(
        &mut self,
        expressions: impl IntoIterator<Item = &'a Expr>,
    ) -> Result<Vec<RationalFunction>, BridgeError> {
        let mut entries = Vec::new();
        for expr in expressions {
            let mut budget = Budget::new(self.options);
            self.reserve_input(expr, &mut budget)?;
            entries.push((expr, budget));
        }
        entries
            .into_iter()
            .map(|(expr, budget)| self.embed(expr, budget))
            .collect()
    }

    /// Lower an entry, reusing every matching value regardless of attached guards.
    pub fn intern_expr(&mut self, expr: &Expr) -> Result<RationalFunction, BridgeError> {
        let mut budget = Budget::new(self.options);
        self.reserve_input(expr, &mut budget)?;
        self.embed(expr, budget)
    }

    /// Reapply the generator relations after a matrix, solve or other field operation.
    pub fn reduce(&self, value: &RationalFunction) -> Result<RationalFunction, BridgeError> {
        self.reduce_with(value.clone(), &mut Budget::new(self.options))
    }

    pub fn restore(&self, value: &RationalFunction) -> Result<Expr, BridgeError> {
        let mut budget = Budget::new(self.options);
        let reduced = self.reduce_with(value.clone(), &mut budget)?;
        self.restore_reduced(&reduced, &mut budget)
    }

    fn restore_reduced(
        &self,
        value: &RationalFunction,
        budget: &mut Budget,
    ) -> Result<Expr, BridgeError> {
        let formal = value.to_expr()?;
        let restored = self.table.restore(&formal)?;
        self.project(combine_fractional_powers(&restored, None), budget)
    }

    /// Decode formal polynomial parts or guarded expressions produced by a solver.
    /// Substitution is simultaneous and also acts on solver-generated predicates.
    pub fn restore_expr(&self, formal: &Expr) -> Result<Expr, BridgeError> {
        check_cancelled()?;
        self.project(self.table.restore(formal)?, &mut Budget::new(self.options))
    }

    fn project(&self, expr: Expr, budget: &mut Budget) -> Result<Expr, BridgeError> {
        let result = if self.options.preserve_conditions {
            expr.with_conditions(self.guards.iter().cloned())
        } else {
            expr.without_conditions()
        };
        budget.inspect(&result, |_| Ok(()))?;
        Ok(result)
    }

    fn reserve_input(&mut self, expr: &Expr, budget: &mut Budget) -> Result<(), BridgeError> {
        budget.inspect(expr, |node| {
            if let Some(s) = node.as_symbol() {
                self.table.reserve([s.clone()]);
            }
            Ok(())
        })
    }

    fn embed(&mut self, expr: &Expr, mut budget: Budget) -> Result<RationalFunction, BridgeError> {
        let normalized = if self.options.quadratic_radicals {
            cancel_quadratic_radicals(expr)?
        } else {
            None
        };
        let value = normalized.as_ref().unwrap_or(expr).without_conditions();
        let formal = self.encode(&value)?;
        let fraction = self.conversion.convert(&formal)?;
        let result = self.reduce_with(fraction, &mut budget)?;
        if self.options.preserve_conditions {
            self.guards.extend(expr.domain_conditions().iter().cloned());
        }
        Ok(result)
    }

    fn encode(&mut self, value: &Expr) -> Result<Expr, BridgeError> {
        map_rational(value, |node| {
            check_cancelled()?;
            match node.view() {
                ExprView::Symbol(_) => Ok(self.table.encode_symbol(node)),
                ExprView::Function { function, args: [] }
                    if self.options.gaussian_i && function.name() == "I" =>
                {
                    Ok(self.algebraic_atom(node))
                }
                ExprView::RationalPow { base, .. }
                    if self.options.quadratic_radicals && base.as_rational().is_some() =>
                {
                    Ok(self.algebraic_atom(node))
                }
                ExprView::RationalPow { base, exponent }
                    if self.options.quadratic_radicals && exponent.denom() == &2.into() =>
                {
                    let root = self.square_root(base)?;
                    Ok(Expr::pow(root, exponent.numer().clone())?)
                }
                ExprView::Function {
                    function,
                    args: [base],
                } if self.options.quadratic_radicals
                    && matches!(function.name(), "sqrt" | "Sqrt") =>
                {
                    self.square_root(base)
                }
                _ if !self.options.allow_opaque_atoms => Err(BridgeError::OpaqueAtom(node.clone())),
                ExprView::Function {
                    function,
                    args: [base, exponent],
                } if matches!(function.name(), "principal_power" | "real_power")
                    && exponent.as_rational().is_some_and(Signed::is_negative) =>
                {
                    let positive = Expr::apply(function.name(), [base.clone(), -exponent.clone()]);
                    Ok(Expr::pow(self.table.intern(&positive), -1)?)
                }
                _ => Ok(self.table.opaque(node)),
            }
        })
    }

    fn algebraic_atom(&mut self, value: &Expr) -> Expr {
        let name = self.table.intern(value);
        self.constants
            .insert(name.clone(), value.without_conditions());
        name
    }

    // Keep the public formal alphabet stable as new entries are interned.
    // A primitive element is local to this reduction: only the constants
    // present in this value need to share a number field.
    fn reduce_constants(
        &self,
        value: RationalFunction,
        budget: &mut Budget,
    ) -> Result<RationalFunction, BridgeError> {
        if self.constants.is_empty() {
            return Ok(value);
        }
        let formal = value.to_expr()?.without_conditions();
        let mut active = HashMap::new();
        budget.inspect(&formal, |node| {
            if let Some(atom) = self.constants.get(node) {
                active.insert(node.clone(), atom.clone());
            }
            Ok(())
        })?;
        if active.is_empty() {
            return Ok(value);
        }
        let expr = substitute(&formal, &active)?;
        let Some(lift) = AlgebraicLift::from_exprs_default([&expr])? else {
            return Ok(value);
        };
        let lifted = self.conversion.convert(&lift.lift_expr(&expr)?)?;
        let reduced = self.conversion.check(reduce_fraction(&lift, &lifted)?)?;
        let lowered = lift.lower_expr(&reduced.to_expr()?.without_conditions())?;
        let names = active
            .into_iter()
            .map(|(name, atom)| (atom, name))
            .collect();
        self.conversion.convert(&substitute(&lowered, &names)?)
    }

    fn square_root(&mut self, base: &Expr) -> Result<Expr, BridgeError> {
        if base.as_rational().is_some_and(Signed::is_negative) {
            return Ok(self.algebraic_atom(&Expr::apply("sqrt", [base.clone()])));
        }
        let root = Expr::pow_rational(base.clone(), BigRational::new(1.into(), 2.into()))?
            .without_conditions();
        if root.as_rational().is_some() {
            return Ok(root);
        }
        if base.as_rational().is_some() {
            return Ok(self.algebraic_atom(&root));
        }
        let name = self.table.intern(&root);
        if !self.squares.contains_key(&name) {
            let square = self.encode(base)?;
            self.squares.insert(name.clone(), square);
        }
        Ok(name)
    }

    fn reduce_with(
        &self,
        mut value: RationalFunction,
        budget: &mut Budget,
    ) -> Result<RationalFunction, BridgeError> {
        check_cancelled()?;
        // A generator only depends on proper subexpressions of its radicand.
        // Reducing the outermost powers can expose powers of these inner roots.
        while !self.squares.is_empty() {
            let expr = value.to_expr()?.without_conditions();
            let mut replacements = HashMap::new();
            let mut stack = vec![(&expr, false)];
            let mut nodes = 0usize;
            while let Some((node, in_sum)) = stack.pop() {
                budget.charge(nodes)?;
                nodes += 1;
                if let ExprView::Pow { base, exponent } = node.view()
                    && let Some(square) = self.squares.get(base)
                {
                    let is_even = !exponent.is_zero() && !exponent.bit(0);
                    // Reduce odd powers of symbolic radicals inside sums to expose
                    // cancellations, while keeping isolated monomial powers compact.
                    if is_even || (in_sum && exponent > &1.into()) {
                        let whole = Expr::pow(square.clone(), exponent >> 1usize)?;
                        let reduced = if exponent.bit(0) {
                            Expr::mul([whole, base.clone()])
                        } else {
                            whole
                        };
                        replacements.insert(node.clone(), reduced);
                        continue;
                    }
                }
                match node.view() {
                    ExprView::Add(terms) => {
                        for term in terms {
                            stack.push((term, true));
                        }
                    }
                    ExprView::Mul(factors) => {
                        for factor in factors {
                            stack.push((factor, in_sum));
                        }
                    }
                    ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                        stack.push((base, in_sum));
                    }
                    ExprView::Function { args, .. } => {
                        for arg in args {
                            stack.push((arg, in_sum));
                        }
                    }
                    ExprView::Rational(_) | ExprView::Symbol(_) => {}
                }
            }
            if replacements.is_empty() {
                break;
            }
            value = self
                .conversion
                .convert(&substitute(&expr, &replacements)?)?;
        }
        self.reduce_constants(value, budget)
    }
}

fn reduce_fraction(
    lift: &AlgebraicLift,
    value: &RationalFunction,
) -> Result<RationalFunction, BridgeError> {
    let fraction = lift.reduce_preserving_poles(value)?;
    // A quotient with no remaining denominator is also safe to project.
    if lift.contains_parameters(fraction.numerator())
        && lift.contains_parameters(fraction.denominator())
    {
        let quotient = lift.reduce_rational(&fraction)?;
        if quotient.denominator().variables().is_empty() {
            return Ok(quotient);
        }
    }
    Ok(fraction)
}

struct Budget {
    options: BridgeOptions,
    steps: usize,
}

impl Budget {
    fn new(options: BridgeOptions) -> Self {
        Self { options, steps: 0 }
    }

    fn charge(&mut self, index: usize) -> Result<(), BridgeError> {
        check_cancelled()?;
        if let Some(limit) = self.options.max_nodes
            && index >= limit
        {
            return Err(BridgeError::Limit {
                resource: "nodes",
                limit,
            });
        }
        if let Some(limit) = self.options.max_steps {
            if self.steps >= limit {
                return Err(BridgeError::Limit {
                    resource: "steps",
                    limit,
                });
            }
            self.steps += 1;
        }
        Ok(())
    }

    fn inspect(
        &mut self,
        expr: &Expr,
        mut visit: impl FnMut(&Expr) -> Result<(), BridgeError>,
    ) -> Result<(), BridgeError> {
        for (i, node) in expr.subexprs().enumerate() {
            self.charge(i)?;
            visit(node)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CancellationToken, ExactConstant, ParseMode, ParseOptions, parse_expr_with,
        with_cancellation,
    };

    fn e(text: &str) -> Expr {
        parse_expr_with(
            text,
            ParseOptions::new().with_mode(ParseMode::MathematicaRealRationalPowers),
        )
        .unwrap()
    }

    #[test]
    fn atom_free_inputs_are_shared_even_in_mixed_batches() {
        let x = Expr::symbol("x");
        let pure = Expr::add([Expr::integer(1), Expr::pow(x.clone(), -2).unwrap()]);
        let mut protector = ExprFieldBridge::default();
        let untouched = protector.protect_expr(&pure).unwrap();
        assert!(untouched.shares_value_node(&pure));
        assert!(
            protector
                .restore_expr(&pure)
                .unwrap()
                .shares_value_node(&pure)
        );
        let root = Expr::pow_rational(
            x.clone(),
            num_rational::BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        let opaque = Expr::add([Expr::apply("f", [x]), root]);
        let batch = [pure, opaque];
        let mut protector = ExprFieldBridge::default();
        let protected = protector.protect_many(&batch, &[]).unwrap();
        assert!(protected[0].shares_value_node(&batch[0]));
        assert!(RationalFunction::from_expr_algebraic(&protected[1]).is_ok());
        assert_eq!(
            protector
                .restore_expr(&protected[1])
                .unwrap()
                .without_conditions(),
            batch[1].without_conditions()
        );
    }

    #[test]
    fn opaque_atom_names_do_not_collide_with_source_or_reserved_symbols() {
        let existing = Expr::symbol("__symrs_atom_0");
        let variable = Symbol::new("__symrs_atom_1");
        let opaque = Expr::apply("f", [existing.clone()]);
        let input = Expr::add([existing.clone(), opaque]);
        let mut protector = ExprFieldBridge::default();
        let protected = protector
            .protect_many(std::slice::from_ref(&input), &[variable])
            .unwrap();
        assert_eq!(
            protected,
            [Expr::add([existing, Expr::symbol("__symrs_atom_2")])]
        );
        assert_eq!(protector.restore_expr(&protected[0]).unwrap(), input);
    }

    #[test]
    fn unexpanded_protection_keeps_each_input_domain_separate() {
        let mut bridge = ExprFieldBridge::default();
        let f = Expr::apply("f", [e("x")]);
        let guarded = f.with_domain_condition(DomainCondition::NonZero(e("t")));
        let a = bridge.protect_expr(&guarded).unwrap();
        let b = bridge.protect_expr(&f).unwrap();
        assert_eq!(a.without_conditions(), b);
        assert_eq!(bridge.restore_expr(&a).unwrap(), guarded);
        assert_eq!(bridge.restore_expr(&b).unwrap(), f);
        let large = Expr::pow(&f + 1, 1000000).unwrap();
        let protected = bridge.protect_expr(&large).unwrap();
        assert_eq!(bridge.restore_expr(&protected).unwrap(), large);
    }

    #[test]
    fn selective_protection_reserves_guards_and_does_not_reuse_prior_selections() {
        let x = Symbol::new("x");
        let f = Expr::apply("f", [Expr::from(x.clone())]);
        let g = Expr::apply("g", [e("t")]);
        let reserved = Expr::symbol("__symrs_atom_0");
        let guard = DomainCondition::NonZero(reserved.clone());
        let mut bridge = ExprFieldBridge::default();
        let first = bridge
            .protect_expr(&f.with_domain_condition(guard.clone()))
            .unwrap();
        assert_ne!(first.without_conditions(), reserved);
        let input = (&f + &g).with_domain_condition(guard.clone());
        let selective = bridge
            .protect_expr_where(&input, |v| !v.contains_symbol(&x))
            .unwrap();
        assert!(selective.subexprs().any(|v| v == &f));
        assert!(!selective.subexprs().any(|v| v == &g));
        assert_eq!(bridge.restore_expr(&selective).unwrap(), input);

        let late = first.without_conditions().with_domain_condition(guard);
        let encoded = bridge.protect_expr(&late).unwrap();
        assert_ne!(encoded.without_conditions(), first.without_conditions());
        assert_eq!(bridge.restore_expr(&encoded).unwrap(), late);
    }

    #[test]
    fn split_powers_cancel_integral_offsets_and_keep_the_original_domain() {
        let reserved = Expr::symbol("__symrs_atom_0");
        let guard = DomainCondition::NonZero(reserved);
        for input in [
            e("(x+1)^(-2/3) + x*(x+1)^(-2/3) - (x+1)^(1/3)"),
            e("(y*x^(1/2))^2-y^2*x"),
        ] {
            assert!(!input.is_zero());
            let input = input.with_domain_condition(guard.clone());
            let result =
                normalize_opaque(&input, OpaquePolicy::SplitFractionalPowers, None).unwrap();
            assert!(result.is_zero(), "{result}");
            assert_eq!(result.domain_conditions(), input.domain_conditions());
            let (_, independent) =
                ExprFieldBridge::opaque_value(&input, OpaquePolicy::Independent, None).unwrap();
            assert!(
                !RationalFunction::from_expr_algebraic(&independent)
                    .unwrap()
                    .is_zero()
            );
            let bound = input.node_count() - 1;
            assert!(matches!(
                normalize_opaque(&input, OpaquePolicy::SplitFractionalPowers, Some(bound)),
                Err(BridgeError::Limit { resource: "nodes", limit }) if limit == bound
            ));
        }
    }

    #[test]
    fn conversion_limits_check_intermediates_and_signed_powers() {
        let source = e("(x+1)^(-3)");
        let convert = |limits| {
            ExprFieldBridge::default()
                .with_conversion_limits(limits)
                .intern_expr(&source)
        };
        let exact = ConversionLimits::unbounded()
            .with_exponent(3)
            .with_terms(5)
            .with_depth(2)
            .with_steps(4);
        assert_eq!(
            convert(exact).unwrap(),
            RationalFunction::from_expr_algebraic(&source).unwrap()
        );
        for (limits, expected) in [
            (exact.with_depth(1), "scalar nesting depth"),
            (exact.with_steps(3), "scalar conversion steps"),
            (exact.with_exponent(2), "scalar exponent magnitude"),
            (exact.with_terms(4), "scalar polynomial terms"),
            (exact.with_bytes(0), "scalar field bytes"),
        ] {
            assert!(
                matches!(convert(limits), Err(BridgeError::Limit { resource, .. }) if resource == expected)
            );
        }
    }

    #[test]
    fn collisions_in_guards_late_inputs_and_reserved_names_are_simultaneous() {
        let mut bridge = ExprFieldBridge::default();
        bridge.reserve_symbols([Symbol::new("__symrs_atom_0")]);
        let guard = DomainCondition::predicate("test::positive", [Expr::symbol("__symrs_atom_1")]);
        let atom = Expr::apply("sin", [e("x")]);
        let f = bridge
            .intern_expr(&atom.with_domain_condition(guard.clone()))
            .unwrap();
        let late = Expr::symbol("__symrs_atom_2");
        assert_eq!(f.to_expr().unwrap(), late);
        let variable = bridge.intern_expr(&late).unwrap();
        assert_ne!(variable, f);
        assert_eq!(bridge.intern_expr(&atom).unwrap(), f);
        let expected = (&atom + &late).with_domain_condition(guard);
        assert_eq!(
            bridge.restore(&f.add(&variable).unwrap()).unwrap(),
            expected
        );
        let reciprocal = bridge.restore(&f.reciprocal().unwrap()).unwrap();
        assert!(
            reciprocal
                .domain_conditions()
                .contains(&DomainCondition::NonZero(atom))
        );
    }

    #[test]
    fn one_alphabet_for_a_system_and_cancelled_denominator_holes() {
        let f = Expr::apply("f", [e("x")]);
        let hole = &f - 1;
        let value = (Expr::pow(f.clone(), 2).unwrap() - 1).div(&hole).unwrap();
        let mut bridge = ExprFieldBridge::default();
        let variable = Expr::symbol("__symrs_atom_0");
        let system = bridge.intern_many([&f, &value, &variable]).unwrap();
        assert_eq!(system[2].to_expr().unwrap(), variable);
        assert!(system[1].sub(&system[0]).unwrap().is_one());
        let result = bridge.restore(&system[1]).unwrap();
        assert_eq!(result.without_conditions(), &f + 1);
        assert!(
            result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(hole))
        );
        let algebraic = together_expr(
            &value,
            BridgeOptions {
                preserve_conditions: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(algebraic, f + 1);
    }

    #[test]
    fn imaginary_constant_reduces_across_products_without_capturing_i() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let variable = Expr::symbol("I");
        let opts = BridgeOptions {
            gaussian_i: true,
            allow_opaque_atoms: false,
            ..Default::default()
        };
        let mut bridge = ExprFieldBridge::new(opts);
        let scalar = bridge.intern_expr(&i).unwrap();
        let square = scalar.mul(&scalar).unwrap();
        assert!(bridge.reduce(&square).unwrap().neg().is_one());
        assert_eq!(bridge.restore(&square).unwrap(), Expr::integer(-1));
        let identity = (&variable + &i) * (&variable - &i) - Expr::pow(variable, 2).unwrap();
        assert!(bridge.intern_expr(&identity).unwrap().is_one());
        assert!(matches!(
            bridge.intern_expr(&Expr::apply("sin", [i])),
            Err(BridgeError::OpaqueAtom(_))
        ));
    }

    #[test]
    fn algebraic_constants_reduce_across_independent_interns_and_preserve_holes() {
        let options = BridgeOptions {
            quadratic_radicals: true,
            gaussian_i: true,
            allow_opaque_atoms: false,
            ..Default::default()
        };
        let mut bridge = ExprFieldBridge::new(options);
        let cube = bridge.intern_expr(&e("2^(1/3)")).unwrap();
        let square = bridge.intern_expr(&e("4^(1/3)")).unwrap();
        let product = cube.mul(&square).unwrap();
        assert_eq!(bridge.restore(&product).unwrap(), Expr::integer(2));
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let identity = e("2^(1/2)*3^(1/2)-6^(1/2)");
        assert!(together_expr(&identity, options).unwrap().is_zero());
        let x = Expr::symbol("_alpha0");
        let hole = &x - e("2^(1/3)");
        let guarded = (Expr::pow(x.clone(), 3).unwrap() - 2).div(&hole).unwrap();
        let result = together_expr(&guarded, options).unwrap();
        assert_eq!(
            result.without_conditions(),
            Expr::pow(x.clone(), 2).unwrap() + &x * e("2^(1/3)") + e("2^(2/3)")
        );
        assert!(
            result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(hole))
        );
        let reciprocal = Expr::pow(&x + e("2^(1/2)"), -1).unwrap();
        assert_eq!(together_expr(&reciprocal, options).unwrap(), reciprocal);
        let mixed = (&i + e("2^(1/3)")) * (&i - e("2^(1/3)")) + e("1+4^(1/3)");
        assert!(together_expr(&mixed, options).unwrap().is_zero());
        let principal = Expr::apply("sqrt", [Expr::integer(-2)]);
        let difference = principal - &i * e("2^(1/2)");
        assert!(together_expr(&difference, options).unwrap().is_zero());
        let odd = e("(-2)^(1/3) + 2^(1/3)");
        assert!(together_expr(&odd, options).unwrap().is_zero());
    }

    #[test]
    fn boulware_deser_five_dimensional_lapse_satisfies_the_quadratic_field_equation() {
        // h=(1-f)/r² for f=1+r²(1-S)/(4a): h + 2a h² = M/r⁴ + Λ/6.
        let h = e("((1+8*a*M/r^4+4*a*L/3)^(1/2)-1)/(4*a)");
        let equation = &h + e("2*a") * &h * &h - e("M/r^4 + L/6");
        let options = BridgeOptions {
            quadratic_radicals: true,
            ..Default::default()
        };
        let result = together_expr(&equation, options).unwrap();
        assert!(result.is_zero(), "{result}");
        for guard in equation.domain_conditions() {
            assert!(result.domain_conditions().contains(guard));
        }
        let affine = e("((1+x)^(1/2)-1)/x");
        let reduced = together_expr(&affine, options).unwrap();
        assert_eq!(
            reduced.without_conditions(),
            e("1/(1+(1+x)^(1/2))").without_conditions()
        );
    }

    #[test]
    fn together_preserves_compact_isolated_odd_radical_powers() {
        let expr = e("x^2*D^-2*(1-D^-2*x^2)^(-3/2) + (1-D^-2*x^2)^(-1/2)");
        let options = BridgeOptions {
            quadratic_radicals: true,
            ..Default::default()
        };
        let reduced = together_expr(&expr, options).unwrap();
        assert_eq!(
            reduced.without_conditions(),
            e("(1-D^-2*x^2)^(-3/2)").without_conditions()
        );
    }

    #[test]
    fn nested_and_fractional_powers_share_the_same_radical() {
        let mut bridge = ExprFieldBridge::new(BridgeOptions {
            quadratic_radicals: true,
            ..Default::default()
        });
        let root = bridge.intern_expr(&e("x^(1/2)")).unwrap();
        let high = bridge.intern_expr(&e("x^(3/2)")).unwrap();
        assert_eq!(bridge.reduce(&root.pow(3).unwrap()).unwrap(), high);
        let inv = bridge.intern_expr(&e("x^(-3/2)")).unwrap();
        assert!(bridge.reduce(&inv.mul(&high).unwrap()).unwrap().is_one());
        let nested = bridge.intern_expr(&e("(1+x^(1/2))^(1/2)")).unwrap();
        assert_eq!(
            bridge.reduce(&nested.pow(2).unwrap()).unwrap(),
            root.add(&RationalFunction::one()).unwrap()
        );
    }

    #[test]
    fn optional_budgets_are_exact_and_cancellation_is_propagated() {
        let input = Expr::apply("cos", [e("x")]);
        let n = input.node_count();
        let options = BridgeOptions {
            max_nodes: Some(n),
            max_steps: Some(n),
            ..Default::default()
        };
        assert_eq!(together_expr(&input, options).unwrap(), input);
        for smaller in [
            BridgeOptions {
                max_steps: Some(n - 1),
                ..options
            },
            BridgeOptions {
                max_nodes: Some(n - 1),
                ..options
            },
        ] {
            assert!(matches!(
                together_expr(&input, smaller),
                Err(BridgeError::Limit { .. })
            ));
        }
        let token = CancellationToken::new();
        token.cancel();
        assert!(matches!(
            with_cancellation(&token, || together_expr(&input, options)),
            Err(BridgeError::Cancelled(_))
        ));
    }

    #[test]
    fn shared_alphabet_scales_across_distinct_tensor_entries() {
        let atom = Expr::apply("f", [e("x")]);
        assert_eq!(
            together_expr(&atom, BridgeOptions::default()).unwrap(),
            atom
        );
        for n in [64, 256, 1024] {
            let entries: Vec<_> = (0..n).map(|k| &atom + Expr::integer(k)).collect();
            let mut bridge = ExprFieldBridge::default();
            let timer = std::time::Instant::now();
            let values = bridge.intern_many(&entries).unwrap();
            for (formal, original) in values.iter().zip(&entries) {
                assert_eq!(&bridge.restore(formal).unwrap(), original);
            }
            eprintln!("entries {n}: {:?}", timer.elapsed());
        }
    }
}
