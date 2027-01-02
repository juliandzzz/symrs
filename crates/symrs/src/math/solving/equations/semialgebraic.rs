//! Exact semialgebraic lowering of rational relations, rational powers, and piecewise terms.

use std::collections::{BTreeSet, HashMap};

use super::{SolveError, SolveResult};
use crate::math::declarations::strip_symbol_declarations;
use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use crate::{
    DomainCondition, Expr, ExprView, Polynomial, RationalFunction, Symbol,
    real_geometry::{
        CadLimits,
        formula::{RealFormula, RelationOp},
    },
};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

pub const MAX_CONSTRUCTION_DEPTH: usize = 256;

pub fn compare(lhs: &Expr, rhs: &Expr, relation: RelationOp) -> SolveResult<RealFormula> {
    crate::check_cancelled()?;
    if lhs.domain_conditions().is_empty()
        && rhs.domain_conditions().is_empty()
        && let (Ok(lhs), Ok(rhs)) = (Polynomial::from_expr(lhs), Polynomial::from_expr(rhs))
    {
        return Ok(RealFormula::atom(&lhs - &rhs, relation));
    }
    if RealFormula::proves_bounded_comparison(lhs, rhs, relation, CadLimits::default())
        .map_err(SolveError::invalid)?
    {
        return Ok(RealFormula::True);
    }

    let lhs = strip_symbol_declarations(lhs);
    let rhs = strip_symbol_declarations(rhs);
    let conditions: Vec<DomainCondition> = lhs
        .domain_conditions()
        .iter()
        .chain(rhs.domain_conditions())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    // Each split duplicates the expression and its guards on both branches.
    let width = lhs.node_count().saturating_add(rhs.node_count());
    let branches = CadLimits::default().elimination_limits().max_input_terms / width;
    lower_with_piecewise(
        &lhs.without_conditions(),
        &rhs.without_conditions(),
        relation,
        &conditions,
        branches,
    )
}

#[derive(Clone)]
enum PiecewiseTarget {
    Abs {
        node: Expr,
        arg: Expr,
    },
    Min {
        node: Expr,
        left: Expr,
        right: Expr,
        rest: Vec<Expr>,
    },
    Max {
        node: Expr,
        left: Expr,
        right: Expr,
        rest: Vec<Expr>,
    },
}

fn find_piecewise(expr: &Expr) -> Option<PiecewiseTarget> {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => None,
        ExprView::Add(items) | ExprView::Mul(items) => items.iter().find_map(find_piecewise),
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => find_piecewise(base),
        ExprView::Function { function, args } => {
            if let Some(found) = args.iter().find_map(find_piecewise) {
                return Some(found);
            }
            match (function.name(), args) {
                ("abs" | "Abs", [arg]) => Some(PiecewiseTarget::Abs {
                    node: expr.without_conditions(),
                    arg: arg.without_conditions(),
                }),
                ("Min", [left, right, rest @ ..]) => Some(PiecewiseTarget::Min {
                    node: expr.without_conditions(),
                    left: left.without_conditions(),
                    right: right.without_conditions(),
                    rest: rest.iter().map(Expr::without_conditions).collect(),
                }),
                ("Max", [left, right, rest @ ..]) => Some(PiecewiseTarget::Max {
                    node: expr.without_conditions(),
                    left: left.without_conditions(),
                    right: right.without_conditions(),
                    rest: rest.iter().map(Expr::without_conditions).collect(),
                }),
                _ => None,
            }
        }
    }
}

fn replace_exact(expr: &Expr, target: &Expr, replacement: &Expr) -> Expr {
    if expr.without_conditions() == *target {
        return replacement.clone();
    }
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => expr.clone(),
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| replace_exact(term, target, replacement)),
        ),
        ExprView::Mul(factors) => Expr::mul(
            factors
                .iter()
                .map(|factor| replace_exact(factor, target, replacement)),
        ),
        ExprView::Pow { base, exponent } => {
            let next = replace_exact(base, target, replacement);
            Expr::pow(next, exponent.clone()).unwrap_or_else(|_| expr.clone())
        }
        ExprView::RationalPow { base, exponent } => {
            let next = replace_exact(base, target, replacement);
            Expr::pow_rational(next, exponent.clone()).unwrap_or_else(|_| expr.clone())
        }
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter()
                .map(|arg| replace_exact(arg, target, replacement)),
        ),
    }
}

fn replace_in_conditions(
    conditions: &[DomainCondition],
    target: &Expr,
    replacement: &Expr,
) -> Vec<DomainCondition> {
    conditions
        .iter()
        .map(|cond| match cond {
            DomainCondition::NonZero(arg) => {
                DomainCondition::NonZero(replace_exact(arg, target, replacement))
            }
            DomainCondition::Predicate { name, args } => DomainCondition::predicate(
                name.as_ref(),
                args.iter()
                    .map(|arg| replace_exact(arg, target, replacement)),
            ),
        })
        .collect()
}

fn lower_with_piecewise(
    lhs: &Expr,
    rhs: &Expr,
    relation: RelationOp,
    conditions: &[DomainCondition],
    budget: usize,
) -> SolveResult<RealFormula> {
    crate::check_cancelled()?;
    let target = find_piecewise(lhs)
        .or_else(|| find_piecewise(rhs))
        .or_else(|| {
            conditions.iter().find_map(|cond| match cond {
                DomainCondition::NonZero(arg) => find_piecewise(arg),
                DomainCondition::Predicate { args, .. } => args.iter().find_map(find_piecewise),
            })
        });
    if let Some(target) = target
        && budget >= 2
    {
        let half = budget / 2;
        let zero = Expr::integer(0);
        let (cond_a, cond_b, node, repl_a, repl_b) = match target {
            PiecewiseTarget::Abs { node, arg } => (
                lower_with_piecewise(&arg, &zero, RelationOp::Ge, &[], half)?,
                lower_with_piecewise(&arg, &zero, RelationOp::Lt, &[], half)?,
                node,
                arg.clone(),
                -arg,
            ),
            PiecewiseTarget::Min {
                node,
                left,
                right,
                rest,
            } => {
                let wrap = |chosen: Expr| {
                    if rest.is_empty() {
                        chosen
                    } else {
                        let mut all = vec![chosen];
                        all.extend(rest.iter().cloned());
                        Expr::apply("Min", all)
                    }
                };
                (
                    lower_with_piecewise(&left, &right, RelationOp::Le, &[], half)?,
                    lower_with_piecewise(&left, &right, RelationOp::Gt, &[], half)?,
                    node,
                    wrap(left),
                    wrap(right),
                )
            }
            PiecewiseTarget::Max {
                node,
                left,
                right,
                rest,
            } => {
                let wrap = |chosen: Expr| {
                    if rest.is_empty() {
                        chosen
                    } else {
                        let mut all = vec![chosen];
                        all.extend(rest.iter().cloned());
                        Expr::apply("Max", all)
                    }
                };
                (
                    lower_with_piecewise(&left, &right, RelationOp::Ge, &[], half)?,
                    lower_with_piecewise(&left, &right, RelationOp::Lt, &[], half)?,
                    node,
                    wrap(left),
                    wrap(right),
                )
            }
        };
        let branch_a = lower_with_piecewise(
            &replace_exact(lhs, &node, &repl_a),
            &replace_exact(rhs, &node, &repl_a),
            relation,
            &replace_in_conditions(conditions, &node, &repl_a),
            half,
        )?;
        let branch_b = lower_with_piecewise(
            &replace_exact(lhs, &node, &repl_b),
            &replace_exact(rhs, &node, &repl_b),
            relation,
            &replace_in_conditions(conditions, &node, &repl_b),
            half,
        )?;
        return Ok(RealFormula::or_all([
            RealFormula::and_all([cond_a, branch_a]),
            RealFormula::and_all([cond_b, branch_b]),
        ]));
    }
    lower_radicals(lhs, rhs, relation, conditions)
}

struct LiftedRoot {
    symbol: Symbol,
    radicand: Expr,
    degree: u32,
    strict_positive: bool,
}

fn lower_radicals(
    lhs: &Expr,
    rhs: &Expr,
    relation: RelationOp,
    conditions: &[DomainCondition],
) -> SolveResult<RealFormula> {
    let mut names: BTreeSet<Symbol> = lhs
        .free_symbols_iter()
        .chain(rhs.free_symbols_iter())
        .cloned()
        .collect();
    for cond in conditions {
        crate::check_cancelled()?;
        match cond {
            DomainCondition::NonZero(arg) => names.extend(arg.free_symbols_iter().cloned()),
            DomainCondition::Predicate { args, .. } => {
                for arg in args {
                    names.extend(arg.free_symbols_iter().cloned());
                }
            }
        }
    }
    let mut lift = AtomLift {
        names,
        next_root: 0,
        values: HashMap::new(),
        root_values: HashMap::new(),
        roots: Vec::new(),
        piecewise_defs: Vec::new(),
    };
    let lhs_value = lift.value(lhs)?;
    let rhs_value = lift.value(rhs)?;
    let diff = Expr::add([lhs_value, -rhs_value]);

    let mut guard_atoms = Vec::new();
    for condition in conditions {
        crate::check_cancelled()?;
        if let Some(atom) = lift.guard_atom(condition)? {
            guard_atoms.push(atom);
        }
    }

    // Try direct elimination while the intermediate expansion fits the CAD budget.
    let all_square_roots = lift.piecewise_defs.is_empty()
        && !lift.roots.is_empty()
        && lift.roots.iter().all(|root| root.degree == 2);
    if all_square_roots
        && let Some(formula) =
            eliminate_square_roots_qf(&diff, relation, &guard_atoms, &lift.roots)?
    {
        return Ok(formula);
    }

    // General fallback: exact existential lifting for higher roots or large formulas.
    if lift.roots.len().saturating_add(lift.piecewise_defs.len()) > MAX_CONSTRUCTION_DEPTH {
        return Err(SolveError::invalid(format!(
            "formula depth exceeds {MAX_CONSTRUCTION_DEPTH}"
        )));
    }
    let mut clauses = vec![compare_to_zero(&diff, relation)?];
    for (expr, rel) in guard_atoms {
        crate::check_cancelled()?;
        clauses.push(compare_to_zero(&expr, rel)?);
    }
    let mut bound_vars = Vec::new();
    for (sym, def) in lift.piecewise_defs {
        crate::check_cancelled()?;
        clauses.push(def);
        bound_vars.push(sym);
    }
    for root in &lift.roots {
        crate::check_cancelled()?;
        let sym_expr = Expr::symbol(root.symbol.name());
        let power =
            Expr::pow(sym_expr.clone(), BigInt::from(root.degree)).map_err(SolveError::invalid)?;
        clauses.push(compare_to_zero(
            &(power - root.radicand.clone()),
            RelationOp::Eq,
        )?);
        if root.degree % 2 == 0 {
            let sign_op = if root.strict_positive {
                RelationOp::Gt
            } else {
                RelationOp::Ge
            };
            clauses.push(compare_to_zero(&sym_expr, sign_op)?);
        } else if root.strict_positive {
            clauses.push(compare_to_zero(&sym_expr, RelationOp::Ne)?);
        }
        bound_vars.push(root.symbol.clone());
    }
    let matrix = RealFormula::and_all(clauses);
    Ok(bound_vars
        .into_iter()
        .rev()
        .fold(matrix, |body, var| RealFormula::exists(var, body)))
}

struct AtomLift {
    names: BTreeSet<Symbol>,
    next_root: usize,
    values: HashMap<Expr, Expr>,
    root_values: HashMap<(Expr, u32), Expr>,
    roots: Vec<LiftedRoot>,
    piecewise_defs: Vec<(Symbol, RealFormula)>,
}

impl AtomLift {
    fn fresh_symbol(&mut self, prefix: &str) -> SolveResult<Symbol> {
        loop {
            crate::check_cancelled()?;
            let candidate = Symbol::new(format!("{prefix}{}", self.next_root));
            self.next_root = self
                .next_root
                .checked_add(1)
                .ok_or_else(|| SolveError::limit("too many lifted symbols"))?;
            if self.names.insert(candidate.clone()) {
                return Ok(candidate);
            }
        }
    }

    fn value(&mut self, source: &Expr) -> SolveResult<Expr> {
        crate::check_cancelled()?;
        let bare = source.without_conditions();
        if let Some(value) = self.values.get(&bare) {
            return Ok(value.clone());
        }
        let value = match bare.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => bare.clone(),
            ExprView::Add(terms) => Expr::add(self.values(terms)?),
            ExprView::Mul(factors) => Expr::mul(self.values(factors)?),
            ExprView::Pow { base, exponent } => {
                Expr::pow(self.value(base)?, exponent.clone()).map_err(SolveError::invalid)?
            }
            ExprView::RationalPow { base, exponent } => self.rational_power(base, exponent)?,
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sqrt" | "Sqrt", [base]) => {
                    self.rational_power(base, &BigRational::new(1.into(), 2.into()))?
                }
                ("real_power" | "principal_power", [base, exponent])
                    if exponent.as_rational().is_some() =>
                {
                    let exp = exponent.as_rational().unwrap();
                    self.rational_power(base, exp)?
                }
                ("abs" | "Abs", [arg]) => self.lift_abs(arg)?,
                ("Min", [first, rest @ ..]) => self.lift_extremum(first, rest, false)?,
                ("Max", [first, rest @ ..]) => self.lift_extremum(first, rest, true)?,
                _ => return Err(unsupported(source)),
            },
        };
        self.values.insert(bare, value.clone());
        Ok(value)
    }

    fn values(&mut self, source: &[Expr]) -> SolveResult<Vec<Expr>> {
        source.iter().map(|child| self.value(child)).collect()
    }

    fn lift_abs(&mut self, arg: &Expr) -> SolveResult<Expr> {
        let inner = self.value(arg)?;
        let sym = self.fresh_symbol("_pw_")?;
        let sym_expr = Expr::symbol(sym.name());
        let def = RealFormula::or_all([
            RealFormula::and_all([
                compare_to_zero(&inner, RelationOp::Ge)?,
                compare_to_zero(&(sym_expr.clone() - inner.clone()), RelationOp::Eq)?,
            ]),
            RealFormula::and_all([
                compare_to_zero(&inner, RelationOp::Lt)?,
                compare_to_zero(&(sym_expr.clone() + inner), RelationOp::Eq)?,
            ]),
        ]);
        self.piecewise_defs.push((sym, def));
        Ok(sym_expr)
    }

    fn lift_extremum(&mut self, first: &Expr, rest: &[Expr], is_max: bool) -> SolveResult<Expr> {
        let mut acc = self.value(first)?;
        for next in rest {
            let right = self.value(next)?;
            let sym = self.fresh_symbol("_pw_")?;
            let sym_expr = Expr::symbol(sym.name());
            let diff = acc.clone() - right.clone();
            let (op_left, op_right) = if is_max {
                (RelationOp::Ge, RelationOp::Lt)
            } else {
                (RelationOp::Le, RelationOp::Gt)
            };
            let def = RealFormula::or_all([
                RealFormula::and_all([
                    compare_to_zero(&diff, op_left)?,
                    compare_to_zero(&(sym_expr.clone() - acc), RelationOp::Eq)?,
                ]),
                RealFormula::and_all([
                    compare_to_zero(&diff, op_right)?,
                    compare_to_zero(&(sym_expr.clone() - right), RelationOp::Eq)?,
                ]),
            ]);
            self.piecewise_defs.push((sym, def));
            acc = sym_expr;
        }
        Ok(acc)
    }

    fn rational_power(&mut self, base: &Expr, exponent: &BigRational) -> SolveResult<Expr> {
        if exponent.is_integer() {
            let lifted = self.value(base)?;
            return Expr::pow(lifted, exponent.to_integer()).map_err(SolveError::invalid);
        }
        let Some(q) = exponent.denom().to_u32() else {
            return Err(unsupported(base));
        };
        let p = exponent.numer().clone();
        // Simplify sqrt(inner^(2k+1)) -> inner^k * sqrt(inner) to keep radicand degree minimal.
        if q == 2
            && let ExprView::Pow {
                base: inner,
                exponent: inner_exp,
            } = base.without_conditions().view()
            && (inner_exp % 2u8) != BigInt::zero()
        {
            let combined = BigRational::new(inner_exp * &p, BigInt::from(2));
            return self.rational_power(inner, &combined);
        }
        let strict_positive = p.is_negative();
        let base_val = self.value(base)?;
        // Dyadic denominator q = 2^m (m >= 1): decompose into nested square roots.
        if q.is_power_of_two() {
            let m = q.trailing_zeros();
            let mut tower = Vec::with_capacity(m as usize);
            let mut current = base_val.clone();
            for level in 0..m {
                let root_sym = self.nth_root(current, 2, strict_positive && level == 0)?;
                tower.push(root_sym.clone());
                current = root_sym;
            }
            let q_big = BigInt::from(q);
            let mut int_part = &p / &q_big;
            let mut rem = &p % &q_big;
            if rem.is_negative() {
                int_part -= 1;
                rem += &q_big;
            }
            let rem_u32 = rem
                .to_u32()
                .expect("normalized remainder is below the u32 denominator");
            let mut factors = Vec::new();
            if !int_part.is_zero() {
                factors.push(Expr::pow(base_val, int_part).map_err(SolveError::invalid)?);
            }
            for level in 0..m {
                let bit = 1u32 << (m - 1 - level);
                if (rem_u32 & bit) != 0 {
                    factors.push(tower[level as usize].clone());
                }
            }
            return Ok(if factors.is_empty() {
                Expr::integer(1)
            } else {
                Expr::mul(factors)
            });
        }
        // General q-th root (q >= 3, not power of two).
        let root_sym = self.nth_root(base_val, q, strict_positive)?;
        Expr::pow(root_sym, p).map_err(SolveError::invalid)
    }

    fn nth_root(
        &mut self,
        radicand: Expr,
        degree: u32,
        strict_positive: bool,
    ) -> SolveResult<Expr> {
        let key = (radicand.without_conditions(), degree);
        if let Some(existing) = self.root_values.get(&key) {
            if strict_positive
                && let Some(entry) = self.roots.iter_mut().find(|root| {
                    root.radicand.without_conditions() == key.0 && root.degree == degree
                })
            {
                entry.strict_positive = true;
            }
            return Ok(existing.clone());
        }
        let sym = self.fresh_symbol("_rad_")?;
        let sym_expr = Expr::symbol(sym.name());
        self.roots.push(LiftedRoot {
            symbol: sym,
            radicand: radicand.without_conditions(),
            degree,
            strict_positive,
        });
        self.root_values.insert(key, sym_expr.clone());
        Ok(sym_expr)
    }

    fn guard_atom(
        &mut self,
        condition: &DomainCondition,
    ) -> SolveResult<Option<(Expr, RelationOp)>> {
        let (source, relation) = match condition {
            DomainCondition::NonZero(source) => (source, RelationOp::Ne),
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [base]) => {
                    (base, RelationOp::Gt)
                }
                (
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                    [base],
                ) => (base, RelationOp::Ge),
                (
                    REAL_RATIONAL_POWER_DOMAIN_PREDICATE | REAL_POWER_DOMAIN_PREDICATE,
                    [base, exponent],
                ) => {
                    let Some(exp) = exponent.as_rational() else {
                        return Err(SolveError::invalid(format!(
                            "CAD cannot lower symbolic-exponent domain condition {name:?}"
                        )));
                    };
                    let even_denom = (exp.denom() % 2u8).is_zero();
                    if even_denom {
                        if exp.is_negative() {
                            (base, RelationOp::Gt)
                        } else {
                            (base, RelationOp::Ge)
                        }
                    } else if exp.is_negative() {
                        (base, RelationOp::Ne)
                    } else {
                        return Ok(None);
                    }
                }
                _ => {
                    return Err(SolveError::invalid(format!(
                        "CAD cannot lower domain condition {name:?}"
                    )));
                }
            },
        };
        Ok(Some((self.value(&source.without_conditions())?, relation)))
    }
}

#[derive(Clone)]
enum RadFormula {
    True,
    False,
    Atom(Expr, RelationOp),
    And(Vec<RadFormula>),
    Or(Vec<RadFormula>),
}

impl RadFormula {
    fn and_all(items: impl IntoIterator<Item = Self>) -> Self {
        let mut out = Vec::new();
        for item in items {
            match item {
                Self::False => return Self::False,
                Self::True => {}
                Self::And(inner) => out.extend(inner),
                other => out.push(other),
            }
        }
        match out.len() {
            0 => Self::True,
            1 => out.pop().unwrap(),
            _ => Self::And(out),
        }
    }

    fn or_all(items: impl IntoIterator<Item = Self>) -> Self {
        let mut out = Vec::new();
        for item in items {
            match item {
                Self::True => return Self::True,
                Self::False => {}
                Self::Or(inner) => out.extend(inner),
                other => out.push(other),
            }
        }
        match out.len() {
            0 => Self::False,
            1 => out.pop().unwrap(),
            _ => Self::Or(out),
        }
    }

    fn atom(expr: Expr, rel: RelationOp) -> Self {
        if let Some(value) = expr.as_rational() {
            let holds = match rel {
                RelationOp::Eq => value.is_zero(),
                RelationOp::Ne => !value.is_zero(),
                RelationOp::Lt => value.is_negative(),
                RelationOp::Le => !value.is_positive(),
                RelationOp::Gt => value.is_positive(),
                RelationOp::Ge => !value.is_negative(),
            };
            return if holds { Self::True } else { Self::False };
        }
        Self::Atom(expr, rel)
    }
}

fn eliminate_square_roots_qf(
    diff: &Expr,
    relation: RelationOp,
    guard_atoms: &[(Expr, RelationOp)],
    roots: &[LiftedRoot],
) -> SolveResult<Option<RealFormula>> {
    tracing::debug!(target: "symrs::real_geometry", roots = roots.len(), guards = guard_atoms.len(), "eliminate_square_roots_qf");
    let mut clauses = vec![RadFormula::atom(diff.clone(), relation)];
    for (expr, rel) in guard_atoms {
        crate::check_cancelled()?;
        clauses.push(RadFormula::atom(expr.clone(), *rel));
    }
    for root in roots {
        crate::check_cancelled()?;
        let op = if root.strict_positive {
            RelationOp::Gt
        } else {
            RelationOp::Ge
        };
        clauses.push(RadFormula::atom(root.radicand.clone(), op));
    }
    let mut formula = RadFormula::and_all(clauses);
    let mut remaining = CadLimits::default()
        .elimination_limits()
        .max_intermediate_terms;
    for root in roots.iter().rev() {
        let Some(next) = eliminate_one_sqrt(&formula, root, &mut remaining, 0, true)? else {
            return Ok(None);
        };
        formula = next;
    }
    lower_rad_formula(&formula).map(Some)
}

fn eliminate_one_sqrt(
    formula: &RadFormula,
    root: &LiftedRoot,
    remaining: &mut usize,
    depth: usize,
    clear_denominators: bool,
) -> SolveResult<Option<RadFormula>> {
    crate::check_cancelled()?;
    if depth >= MAX_CONSTRUCTION_DEPTH || *remaining == 0 {
        return Ok(None);
    }
    *remaining -= 1;
    let result = match formula {
        RadFormula::True | RadFormula::False => formula.clone(),
        RadFormula::And(items) | RadFormula::Or(items) => {
            if items.len() > *remaining {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(next) =
                    eliminate_one_sqrt(item, root, remaining, depth + 1, clear_denominators)?
                else {
                    return Ok(None);
                };
                out.push(next);
            }
            if matches!(formula, RadFormula::And(_)) {
                RadFormula::and_all(out)
            } else {
                RadFormula::or_all(out)
            }
        }
        RadFormula::Atom(expr, _) if !expr.contains_symbol(&root.symbol) => formula.clone(),
        RadFormula::Atom(expr, rel) if clear_denominators => {
            let Some(cleared) = clear_denominator_rad(expr, *rel) else {
                return Ok(None);
            };
            return eliminate_one_sqrt(&cleared, root, remaining, depth + 1, false);
        }
        RadFormula::Atom(expr, rel) => {
            let Ok(poly) = Polynomial::from_expr(&expr.without_conditions()) else {
                return Ok(None);
            };
            let Some((a, b)) = reduce_mod_sqrt(&poly, &root.symbol, &root.radicand)? else {
                return Ok(None);
            };
            // Squaring A + B sqrt(R) generates A² and B² R. Charge the whole
            // elimination, not a fixed number of roots or a per-atom cutoff.
            let a_nodes = a.node_count();
            let b_nodes = b.node_count();
            let cost = a_nodes.saturating_pow(2).saturating_add(
                b_nodes
                    .saturating_pow(2)
                    .saturating_mul(root.radicand.node_count()),
            );
            let Some(left) = remaining.checked_sub(cost) else {
                return Ok(None);
            };
            *remaining = left;
            eliminate_linear_sqrt(a, b, &root.radicand, *rel)
        }
    };
    Ok(Some(result))
}

fn clear_denominator_rad(expr: &Expr, rel: RelationOp) -> Option<RadFormula> {
    if let Ok(poly) = Polynomial::from_expr(&expr.without_conditions()) {
        return Some(RadFormula::atom(poly.to_expr(), rel));
    }
    let rational = RationalFunction::from_expr_algebraic(&expr.without_conditions()).ok()?;
    let num = rational.numerator().to_expr();
    let den = rational.denominator().to_expr();
    if let Some(d) = den.as_rational() {
        if d.is_positive() {
            return Some(RadFormula::atom(num, rel));
        }
        if d.is_negative() {
            return Some(RadFormula::atom(num, flip_relation(rel)));
        }
        return Some(RadFormula::False);
    }
    match rel {
        RelationOp::Eq | RelationOp::Ne => Some(RadFormula::and_all([
            RadFormula::atom(den, RelationOp::Ne),
            RadFormula::atom(num, rel),
        ])),
        _ => Some(RadFormula::or_all([
            RadFormula::and_all([
                RadFormula::atom(den.clone(), RelationOp::Gt),
                RadFormula::atom(num.clone(), rel),
            ]),
            RadFormula::and_all([
                RadFormula::atom(den, RelationOp::Lt),
                RadFormula::atom(num, flip_relation(rel)),
            ]),
        ])),
    }
}

/// Reduces a polynomial `P(x, sym)` modulo `sym^2 = radicand` into `(A, B)` with `P == A + B*sym`.
fn reduce_mod_sqrt(
    poly: &Polynomial,
    sym: &Symbol,
    radicand: &Expr,
) -> SolveResult<Option<(Expr, Expr)>> {
    let vars = poly.variables();
    let Some(sym_idx) = vars.iter().position(|v| v == sym) else {
        return Ok(None);
    };
    let mut even_terms = Vec::new();
    let mut odd_terms = Vec::new();
    for (exps, coeff) in poly.terms() {
        crate::check_cancelled()?;
        let mut factors = vec![Expr::from_normalized_rational(coeff.clone())];
        for (idx, (var, &exp)) in vars.iter().zip(exps.iter()).enumerate() {
            if idx == sym_idx || exp == 0 {
                continue;
            }
            factors.push(
                Expr::pow(Expr::symbol(var.name()), BigInt::from(exp))
                    .map_err(SolveError::invalid)?,
            );
        }
        let power = exps[sym_idx];
        let pair_count = power / 2;
        if pair_count > 0 {
            factors.push(
                Expr::pow(radicand.clone(), BigInt::from(pair_count))
                    .map_err(SolveError::invalid)?,
            );
        }
        let term = Expr::mul(factors);
        if power % 2 == 0 {
            even_terms.push(term);
        } else {
            odd_terms.push(term);
        }
    }
    let a = if even_terms.is_empty() {
        Expr::integer(0)
    } else {
        Expr::add(even_terms)
    };
    let b = if odd_terms.is_empty() {
        Expr::integer(0)
    } else {
        Expr::add(odd_terms)
    };
    Ok(Some((a, b)))
}

/// Exact quantifier-free elimination of `A + B*sqrt(R) <rel> 0` assuming `R >= 0`.
fn eliminate_linear_sqrt(a: Expr, b: Expr, radicand: &Expr, rel: RelationOp) -> RadFormula {
    if b.as_rational().is_some_and(Zero::is_zero) {
        return RadFormula::atom(a, rel);
    }
    if a.as_rational().is_some_and(Zero::is_zero) {
        return match rel {
            RelationOp::Eq => RadFormula::or_all([
                RadFormula::atom(b, RelationOp::Eq),
                RadFormula::atom(radicand.clone(), RelationOp::Eq),
            ]),
            RelationOp::Ne => RadFormula::and_all([
                RadFormula::atom(b, RelationOp::Ne),
                RadFormula::atom(radicand.clone(), RelationOp::Ne),
            ]),
            RelationOp::Ge => RadFormula::or_all([
                RadFormula::atom(b, RelationOp::Ge),
                RadFormula::atom(radicand.clone(), RelationOp::Eq),
            ]),
            RelationOp::Gt => RadFormula::and_all([
                RadFormula::atom(b, RelationOp::Gt),
                RadFormula::atom(radicand.clone(), RelationOp::Gt),
            ]),
            RelationOp::Le => RadFormula::or_all([
                RadFormula::atom(b, RelationOp::Le),
                RadFormula::atom(radicand.clone(), RelationOp::Eq),
            ]),
            RelationOp::Lt => RadFormula::and_all([
                RadFormula::atom(b, RelationOp::Lt),
                RadFormula::atom(radicand.clone(), RelationOp::Gt),
            ]),
        };
    }
    let (a, b, rel) = match rel {
        RelationOp::Le => (-a, -b, RelationOp::Ge),
        RelationOp::Lt => (-a, -b, RelationOp::Gt),
        other => (a, b, other),
    };
    let a_sq = Expr::pow(a.clone(), 2).expect("squaring is defined");
    let b_sq = Expr::pow(b.clone(), 2).expect("squaring is defined");
    let diff = a_sq - Expr::mul([b_sq, radicand.clone()]);
    match rel {
        RelationOp::Eq => RadFormula::and_all([
            RadFormula::atom(Expr::mul([a, b]), RelationOp::Le),
            RadFormula::atom(diff, RelationOp::Eq),
        ]),
        RelationOp::Ne => RadFormula::or_all([
            RadFormula::atom(Expr::mul([a, b]), RelationOp::Gt),
            RadFormula::atom(diff, RelationOp::Ne),
        ]),
        RelationOp::Ge => RadFormula::or_all([
            RadFormula::and_all([
                RadFormula::atom(a.clone(), RelationOp::Ge),
                RadFormula::or_all([
                    RadFormula::atom(b.clone(), RelationOp::Ge),
                    RadFormula::atom(diff.clone(), RelationOp::Ge),
                ]),
            ]),
            RadFormula::and_all([
                RadFormula::atom(a, RelationOp::Lt),
                RadFormula::atom(b, RelationOp::Gt),
                RadFormula::atom(diff, RelationOp::Le),
            ]),
        ]),
        RelationOp::Gt => RadFormula::or_all([
            RadFormula::and_all([
                RadFormula::atom(a.clone(), RelationOp::Gt),
                RadFormula::or_all([
                    RadFormula::atom(b.clone(), RelationOp::Ge),
                    RadFormula::atom(diff.clone(), RelationOp::Gt),
                ]),
            ]),
            RadFormula::and_all([
                RadFormula::atom(a, RelationOp::Le),
                RadFormula::atom(b, RelationOp::Gt),
                RadFormula::atom(diff, RelationOp::Lt),
            ]),
        ]),
        RelationOp::Le | RelationOp::Lt => unreachable!("normalized above"),
    }
}

fn lower_rad_formula(formula: &RadFormula) -> SolveResult<RealFormula> {
    crate::check_cancelled()?;
    match formula {
        RadFormula::True => Ok(RealFormula::True),
        RadFormula::False => Ok(RealFormula::False),
        RadFormula::Atom(expr, rel) => compare_to_zero(expr, *rel),
        RadFormula::And(items) => Ok(RealFormula::and_all(
            items
                .iter()
                .map(lower_rad_formula)
                .collect::<SolveResult<Vec<_>>>()?,
        )),
        RadFormula::Or(items) => Ok(RealFormula::or_all(
            items
                .iter()
                .map(lower_rad_formula)
                .collect::<SolveResult<Vec<_>>>()?,
        )),
    }
}

fn flip_relation(relation: RelationOp) -> RelationOp {
    match relation {
        RelationOp::Eq => RelationOp::Eq,
        RelationOp::Ne => RelationOp::Ne,
        RelationOp::Lt => RelationOp::Gt,
        RelationOp::Le => RelationOp::Ge,
        RelationOp::Gt => RelationOp::Lt,
        RelationOp::Ge => RelationOp::Le,
    }
}

fn compare_to_zero(expression: &Expr, relation: RelationOp) -> SolveResult<RealFormula> {
    if let Ok(polynomial) = Polynomial::from_expr(&expression.without_conditions()) {
        return Ok(RealFormula::atom(polynomial, relation));
    }
    let rational =
        RationalFunction::from_expr_algebraic(expression).map_err(SolveError::invalid)?;
    let numerator = rational.numerator();
    let denominator = rational.denominator();
    let numerator_holds = RealFormula::atom(numerator.clone(), relation);
    let reversed = match relation {
        RelationOp::Eq | RelationOp::Ne => {
            return Ok(RealFormula::and_all([
                RealFormula::atom(denominator.clone(), RelationOp::Ne),
                numerator_holds,
            ]));
        }
        _ => flip_relation(relation),
    };
    Ok(RealFormula::or_all([
        RealFormula::and_all([
            RealFormula::atom(denominator.clone(), RelationOp::Gt),
            numerator_holds,
        ]),
        RealFormula::and_all([
            RealFormula::atom(denominator.clone(), RelationOp::Lt),
            RealFormula::atom(numerator.clone(), reversed),
        ]),
    ]))
}

fn unsupported(source: &Expr) -> SolveError {
    SolveError::invalid(format!(
        "CAD expects a rational expression with optional rational powers, Abs, Min, or Max, got {source}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_order_roots_keep_an_exact_lifting() {
        let x = Expr::symbol("x");
        let root = Expr::pow_rational(x, BigRational::new(1.into(), 17.into())).unwrap();
        let formula = lower_radicals(&root, &Expr::integer(1), RelationOp::Eq, &[]).unwrap();
        assert!(matches!(formula, RealFormula::Exists(..)));
    }

    #[test]
    fn four_square_roots_need_not_introduce_quantifiers() {
        let roots = ["a", "b", "c", "d"].map(|name| Expr::apply("sqrt", [Expr::symbol(name)]));
        let formula =
            lower_radicals(&Expr::mul(roots), &Expr::integer(0), RelationOp::Eq, &[]).unwrap();
        assert!(!matches!(formula, RealFormula::Exists(..)));
    }

    #[test]
    fn interrupted_comparison_is_not_a_polynomial_fast_path_success() {
        let token = crate::CancellationToken::new();
        token.cancel();
        let result = crate::with_cancellation(&token, || {
            compare(&Expr::symbol("x"), &Expr::integer(0), RelationOp::Eq)
        });
        assert!(result.is_err());
    }
}
