//! Exact quantifier elimination over algebraically closed fields of characteristic zero.

use std::collections::{BTreeSet, HashMap};

use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use symrs_algebra::polynomial::{Polynomial, canonical_support};
use symrs_core::Symbol;

use crate::{Budget, LogicError, LogicLimits};

mod dnf;
mod fiber;
mod univariate;

/// A first-order formula over a field containing the rational coefficients.
/// An atomic polynomial denotes equality or inequality with zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AcfFormula {
    True,
    False,
    Eq(Polynomial),
    Ne(Polynomial),
    Not(Box<Self>),
    And(Vec<Self>),
    Or(Vec<Self>),
    Implies(Box<Self>, Box<Self>),
    Exists(Symbol, Box<Self>),
    ForAll(Symbol, Box<Self>),
}

impl AcfFormula {
    pub fn exists(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::Exists(variable.into(), Box::new(body))
    }

    pub fn forall(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::ForAll(variable.into(), Box::new(body))
    }

    /// Returns an equivalent quantifier-free formula in ACF₀.
    pub fn eliminate_quantifiers(&self, limits: &LogicLimits) -> Result<Self, LogicError> {
        eliminate_quantifiers(self, limits)
    }

    /// Decides a closed sentence in ACF₀; free variables are rejected.
    pub fn decide(&self, limits: &LogicLimits) -> Result<bool, LogicError> {
        decide(self, limits)
    }
}

/// Eliminates quantifiers without taking the Zariski closure of the projected sets.
/// Returns an error if the input is malformed or the computation exceeds its limits.
pub fn eliminate_quantifiers(
    formula: &AcfFormula,
    limits: &LogicLimits,
) -> Result<AcfFormula, LogicError> {
    let mut budget = Budget::new(limits);
    validate_input(formula, false, &mut budget)?;
    Ok(reduce(formula, &mut budget)?.formula)
}

/// Decides a closed ACF₀ sentence exactly, or reports invalid input or exhaustion.
pub fn decide(formula: &AcfFormula, limits: &LogicLimits) -> Result<bool, LogicError> {
    let mut budget = Budget::new(limits);
    validate_input(formula, true, &mut budget)?;
    match reduce(formula, &mut budget)?.formula {
        AcfFormula::True => Ok(true),
        AcfFormula::False => Ok(false),
        _ => unreachable!("eliminating a closed ACF sentence yields a Boolean constant"),
    }
}

fn validate_input(
    formula: &AcfFormula,
    closed: bool,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    Validation {
        closed,
        bound: BTreeSet::new(),
        nodes: 0,
        budget,
    }
    .visit(formula, 1)
}

struct Validation<'a, 'b> {
    closed: bool,
    bound: BTreeSet<&'a Symbol>,
    nodes: usize,
    budget: &'b mut Budget,
}

impl<'a> Validation<'a, '_> {
    fn visit(&mut self, formula: &'a AcfFormula, depth: usize) -> Result<(), LogicError> {
        use AcfFormula::*;
        self.budget.depth(depth)?;
        self.budget.tick()?;
        self.nodes = self.nodes.saturating_add(1);
        self.budget.nodes(self.nodes)?;
        match formula {
            True | False => {}
            Eq(polynomial) | Ne(polynomial) => self.polynomial(polynomial)?,
            Not(body) => self.visit(body, depth + 1)?,
            And(children) | Or(children) => {
                for child in children {
                    self.visit(child, depth + 1)?;
                }
            }
            Implies(left, right) => {
                self.visit(left, depth + 1)?;
                self.visit(right, depth + 1)?;
            }
            Exists(variable, body) | ForAll(variable, body) => {
                let inserted = self.bound.insert(variable);
                self.visit(body, depth + 1)?;
                if inserted {
                    self.bound.remove(variable);
                }
            }
        }
        Ok(())
    }

    fn polynomial(&mut self, polynomial: &Polynomial) -> Result<(), LogicError> {
        univariate::charge_polynomial(polynomial, self.budget)?;
        let variables = polynomial.variables();
        if !variables.is_sorted() || variables.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(LogicError::InvalidInput(
                "ACF polynomial variables must be sorted and distinct".into(),
            ));
        }
        for (exponents, coefficient) in polynomial {
            if exponents.len() != variables.len()
                || coefficient.is_zero()
                || !coefficient.denom().is_positive()
                || !coefficient.numer().gcd(coefficient.denom()).is_one()
            {
                return Err(LogicError::InvalidInput(
                    "invalid monomial or rational coefficient in ACF polynomial".into(),
                ));
            }
            if self.closed
                && let Some((variable, _)) = variables
                    .iter()
                    .zip(exponents)
                    .find(|(variable, power)| **power != 0 && !self.bound.contains(variable))
            {
                return Err(LogicError::InvalidInput(format!(
                    "free variable {} in ACF sentence",
                    variable.name()
                )));
            }
        }
        Ok(())
    }
}

fn reduce(formula: &AcfFormula, budget: &mut Budget) -> Result<Reduced, LogicError> {
    use AcfFormula::*;
    budget.tick()?;
    Ok(match formula {
        True | False => Reduced::truth(matches!(formula, True)),
        Eq(polynomial) | Ne(polynomial) => {
            univariate::charge_polynomial(polynomial, budget)?;
            Reduced::atom(polynomial.clone(), matches!(formula, Ne(_)))
        }
        Not(body) => reduce(body, budget)?.negate(budget)?,
        And(children) | Or(children) => group(
            children.iter().map(|child| (child, false)),
            matches!(formula, Or(_)),
            budget,
        )?,
        Implies(left, right) => group(
            [(left.as_ref(), true), (right.as_ref(), false)],
            true,
            budget,
        )?,
        Exists(variable, body) | ForAll(variable, body) => {
            let body = reduce(body, budget)?;
            quantify(variable, body, matches!(formula, ForAll(..)), budget)?
        }
    })
}

fn quantify(
    variable: &Symbol,
    body: Reduced,
    universal: bool,
    budget: &mut Budget,
) -> Result<Reduced, LogicError> {
    use AcfFormula::*;
    if !mentions(&body.formula, variable, budget)? {
        return Ok(body);
    }
    // Lift independent factors before constructing any disjunctive products.
    let disjunction = matches!(body.formula, Or(_));
    let mut outer = Junction::new(disjunction);
    let matrix = match body.formula {
        And(children) | Or(children) => {
            let mut local = Vec::new();
            for child in children {
                if mentions(&child, variable, budget)? {
                    local.push(child);
                } else if matches!(child, Eq(_) | Ne(_)) {
                    outer.push(Reduced::leaf(child), budget)?;
                } else {
                    outer.push(reduce(&child, budget)?, budget)?;
                }
            }
            if disjunction { Or(local) } else { And(local) }
        }
        atom => atom,
    };
    let projected = fiber::project(variable, &matrix, universal, &outer, budget)?;
    let result = if universal {
        projected.negate(budget)?
    } else {
        projected
    };
    outer.push(result, budget)?;
    Ok(outer.finish())
}

fn group<'a>(
    children: impl IntoIterator<Item = (&'a AcfFormula, bool)>,
    disjunction: bool,
    budget: &mut Budget,
) -> Result<Reduced, LogicError> {
    let mut group = Junction::new(disjunction);
    let mut pending: Vec<_> = children.into_iter().collect();
    pending.reverse();
    while let Some((child, negate)) = pending.pop() {
        if !negate
            && let AcfFormula::And(nested) | AcfFormula::Or(nested) = child
            && matches!(child, AcfFormula::Or(_)) == disjunction
        {
            budget.tick()?;
            pending.extend(nested.iter().rev().map(|operand| (operand, false)));
            continue;
        }
        let child = reduce(child, budget)?;
        group.push(if negate { child.negate(budget)? } else { child }, budget)?;
        if group.absorbed {
            break;
        }
    }
    Ok(group.finish())
}

struct Reduced {
    formula: AcfFormula,
    nodes: usize,
    depth: usize,
}

impl Reduced {
    fn truth(value: bool) -> Self {
        Self::leaf(if value {
            AcfFormula::True
        } else {
            AcfFormula::False
        })
    }

    fn atom(polynomial: Polynomial, nonzero: bool) -> Self {
        if let Some(is_zero) = constant_zero(&polynomial) {
            Self::truth(is_zero != nonzero)
        } else {
            let polynomial = monic(polynomial);
            Self::leaf(if nonzero {
                AcfFormula::Ne(polynomial)
            } else {
                AcfFormula::Eq(polynomial)
            })
        }
    }

    fn leaf(formula: AcfFormula) -> Self {
        Self {
            formula,
            nodes: 1,
            depth: 1,
        }
    }

    fn negate(self, budget: &mut Budget) -> Result<Self, LogicError> {
        use AcfFormula::*;
        let Self {
            formula,
            nodes,
            depth,
        } = self;
        Ok(match formula {
            True => Self::truth(false),
            False => Self::truth(true),
            Eq(polynomial) => Self::leaf(Ne(polynomial)),
            Ne(polynomial) => Self::leaf(Eq(polynomial)),
            Not(formula) => Self {
                formula: *formula,
                nodes: nodes - 1,
                depth: depth - 1,
            },
            formula => {
                budget.depth(depth + 1)?;
                budget.nodes(nodes.saturating_add(1))?;
                budget.tick()?;
                Self {
                    formula: Not(Box::new(formula)),
                    nodes: nodes + 1,
                    depth: depth + 1,
                }
            }
        })
    }
}

fn monic(polynomial: Polynomial) -> Polynomial {
    let mut polynomial = canonical_support(polynomial);
    let leading = polynomial
        .terms
        .values()
        .next_back()
        .expect("nonzero polynomial")
        .clone();
    if !leading.is_one() {
        for coefficient in polynomial.terms.values_mut() {
            *coefficient /= &leading;
        }
    }
    polynomial
}

fn mentions(
    formula: &AcfFormula,
    variable: &Symbol,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    use AcfFormula::*;
    budget.tick()?;
    match formula {
        True | False => Ok(false),
        // All reduced atoms have canonical support, unlike raw input rings.
        Eq(p) | Ne(p) => Ok(p.variables().binary_search(variable).is_ok()),
        Not(body) => mentions(body, variable, budget),
        And(children) | Or(children) => {
            for child in children {
                if mentions(child, variable, budget)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => unreachable!("reduced ACF formulas have no quantifiers or implication"),
    }
}

struct Junction {
    disjunction: bool,
    absorbed: bool,
    children: Vec<Reduced>,
    atoms: HashMap<Polynomial, bool>,
    nodes: usize,
    depth: usize,
}

impl Junction {
    fn new(disjunction: bool) -> Self {
        Self {
            disjunction,
            absorbed: false,
            children: Vec::new(),
            atoms: HashMap::new(),
            nodes: 0,
            depth: 0,
        }
    }

    // The local fiber only matters when every independent conjunct is true
    // or every independent disjunct is false, regardless of the quantifier.
    fn required_nonzero(&self, polynomial: &Polynomial) -> Option<bool> {
        self.atoms
            .get(polynomial)
            .map(|&nonzero| nonzero != self.disjunction)
    }

    fn push(&mut self, child: Reduced, budget: &mut Budget) -> Result<(), LogicError> {
        if self.absorbed {
            return Ok(());
        }
        if let AcfFormula::Eq(p) | AcfFormula::Ne(p) = &child.formula {
            let nonzero = matches!(child.formula, AcfFormula::Ne(_));
            univariate::charge_polynomial(p, budget)?;
            if let Some(&known) = self.atoms.get(p) {
                self.absorbed = known != nonzero;
                return Ok(());
            }
            self.atoms.insert(p.clone(), nonzero);
        }
        let value = match child.formula {
            AcfFormula::True => true,
            AcfFormula::False => false,
            _ => {
                let nodes = self.nodes.saturating_add(child.nodes);
                let depth = self.depth.max(child.depth);
                let junction = usize::from(!self.children.is_empty());
                budget.depth(depth + junction)?;
                budget.nodes(nodes.saturating_add(junction))?;
                budget.tick()?;
                self.nodes = nodes;
                self.depth = depth;
                self.children.push(child);
                return Ok(());
            }
        };
        if value == self.disjunction {
            self.absorbed = true;
            self.children.clear();
        }
        Ok(())
    }

    fn finish(mut self) -> Reduced {
        if self.absorbed {
            return Reduced::truth(self.disjunction);
        }
        match self.children.as_mut_slice() {
            [] => Reduced::truth(!self.disjunction),
            [_] => self.children.pop().expect("one child"),
            _ => {
                let children = self
                    .children
                    .into_iter()
                    .map(|child| child.formula)
                    .collect();
                Reduced {
                    formula: if self.disjunction {
                        AcfFormula::Or(children)
                    } else {
                        AcfFormula::And(children)
                    },
                    nodes: self.nodes + 1,
                    depth: self.depth + 1,
                }
            }
        }
    }
}

fn constant_zero(polynomial: &Polynomial) -> Option<bool> {
    match polynomial.terms().len() {
        0 => Some(true),
        1 if polynomial
            .terms()
            .all(|(powers, _)| powers.iter().all(|&power| power == 0)) =>
        {
            Some(false)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};
    use symrs_algebra::polynomial::{Monomial, Polynomial};
    use symrs_core::{Expr, Symbol};

    use super::AcfFormula::*;
    use super::{AcfFormula, decide, eliminate_quantifiers};
    use crate::{LogicError, LogicLimits};

    #[test]
    fn shifted_fibers_scale_across_independent_spectators() {
        for degree in [2, 4, 8, 16] {
            for count in [1, 8] {
                let y = if count == 1 {
                    sym("y")
                } else {
                    sym("y") + int(3)
                };
                let base = if count == 1 {
                    sym("x") - int(1)
                } else {
                    product([int(-2), sym("x")]) + int(5)
                };
                let equation = product([y.clone(), power(base, degree)]) - int(1);
                let scaled = product([
                    Expr::rational(if count == 1 { 1 } else { -5 }, 3).unwrap(),
                    equation.clone(),
                ]);
                let names: Vec<_> = (0..count).map(|i| format!("z{i}")).collect();
                let mut constraints = Vec::new();
                for name in &names {
                    let z = sym(name);
                    constraints.push(Or(vec![
                        ne(product([y.clone(), z.clone()])),
                        ne(product([y.clone(), z - int(1)])),
                    ]));
                }
                constraints.push(eq(scaled));
                let matrix = And(vec![And(constraints), eq(equation)]);
                let body = names
                    .iter()
                    .fold(matrix, |body, name| AcfFormula::exists(name.as_str(), body));
                let formula = AcfFormula::exists("x", body);
                let limits = LogicLimits::unbounded();
                let projected = formula.eliminate_quantifiers(&limits).unwrap();
                let expected = ne(y);
                for (left, right) in [(expected.clone(), projected.clone()), (projected, expected)]
                {
                    let sentence =
                        AcfFormula::forall("y", Implies(Box::new(left), Box::new(right)));
                    assert!(sentence.decide(&limits).unwrap());
                }
            }
        }
    }

    #[test]
    fn cofinite_fibers_distribute_through_mixed_open_choices() {
        let mut choices = Vec::new();
        for i in 1..=24 {
            let factor = sym("y") - int(i);
            let z = sym("z");
            choices.push(Or(vec![
                ne(product([factor.clone(), z.clone() - int(i)])),
                ne(product([factor, power(z + int(i), 2)])),
            ]));
        }
        let formula = AcfFormula::exists("z", And(choices));
        let projection = formula
            .eliminate_quantifiers(&LogicLimits::unbounded().with_max_nodes(256))
            .unwrap();
        for y in 0..=25 {
            let point = HashMap::from([(Symbol::new("y"), BigInt::from(y))]);
            assert_eq!(evaluate(&projection, &point), !(1..=24).contains(&y));
        }
    }

    #[test]
    fn lifted_literals_supply_the_right_polarity_to_both_quantifiers() {
        let ax = product([sym("a"), sym("x")]);
        let unrestricted = AcfFormula::forall("x", Or(vec![ne(sym("a")), ne(ax.clone() - int(1))]));
        let restricted = AcfFormula::exists("x", And(vec![eq(sym("a")), eq(ax - int(1))]));
        for a in -1..=1 {
            assert_fiber(&unrestricted, &[("a", a)], true);
            assert_fiber(&restricted, &[("a", a)], false);
        }
    }

    #[test]
    fn projects_the_constructible_image_not_its_closure() {
        let f = AcfFormula::exists("x", eq(product([sym("a"), sym("x")]) - sym("b")));
        for a in -1..=1 {
            for b in -1..=1 {
                assert_fiber(&f, &[("a", a), ("b", b)], a != 0 || b == 0);
            }
        }
    }

    #[test]
    fn specializes_leading_coefficients_of_equations_and_remainders() {
        let x = sym("x");
        let p = power(x.clone(), 2) - sym("a");
        let q = sum([
            power(x.clone(), 2),
            product([sym("b"), x.clone()]),
            sym("c"),
        ]);
        let f = AcfFormula::exists("x", And(vec![eq(p), eq(q)]));
        for a in -1i64..=2 {
            for b in -1i64..=1 {
                for c in -2i64..=1 {
                    let expected = if b == 0 {
                        a + c == 0
                    } else {
                        (a + c).pow(2) == a * b.pow(2)
                    };
                    assert_fiber(&f, &[("a", a), ("b", b), ("c", c)], expected);
                }
            }
        }

        let f = AcfFormula::exists(
            "x",
            And(vec![
                eq(sum([
                    product([sym("a"), power(x.clone(), 2)]),
                    x.clone(),
                    sym("b"),
                ])),
                eq(sum([product([sym("a"), x]), int(1)])),
            ]),
        );
        for a in -1..=1 {
            for b in -1..=1 {
                assert_fiber(&f, &[("a", a), ("b", b)], a != 0 && b == 0);
            }
        }
    }

    #[test]
    fn intersects_all_equations_instead_of_checking_pairs_only() {
        let x = sym("x");
        let a = x.clone() - int(1);
        let b = x.clone() - int(2);
        let pairs = [
            eq(product([x.clone(), a.clone()])),
            eq(product([x.clone(), b.clone()])),
            eq(product([a.clone(), b])),
        ];
        for i in 0..pairs.len() {
            assert!(holds(AcfFormula::exists(
                "x",
                And(vec![pairs[i].clone(), pairs[(i + 1) % pairs.len()].clone()])
            )));
        }
        assert!(!holds(AcfFormula::exists("x", And(pairs.to_vec()))));
        assert!(holds(AcfFormula::exists(
            "x",
            And(vec![pairs[0].clone(), pairs[1].clone(), ne(a)])
        )));
    }

    #[test]
    fn inequations_exclude_roots_regardless_of_multiplicity() {
        let x = sym("x");
        let minus = x.clone() - int(1);
        let plus = x.clone() + int(1);
        let repeated = eq(power(minus.clone(), 3));
        assert!(!holds(AcfFormula::exists(
            "x",
            And(vec![repeated, ne(minus.clone())])
        )));
        let p = eq(product([power(minus.clone(), 3), power(plus.clone(), 2)]));
        assert!(holds(AcfFormula::exists(
            "x",
            And(vec![p.clone(), ne(minus.clone())])
        )));
        assert!(!holds(AcfFormula::exists(
            "x",
            And(vec![p, ne(minus), ne(plus)])
        )));

        let f = AcfFormula::exists(
            "x",
            And(vec![eq(power(x.clone(), 2) - sym("a")), ne(x - sym("b"))]),
        );
        for a in -1..=1 {
            for b in -1..=1 {
                assert_fiber(&f, &[("a", a), ("b", b)], a != 0 || b != 0);
            }
        }
    }

    #[test]
    fn modular_saturation_agrees_with_the_explicit_rabinowitsch_lift() {
        let x = sym("x");
        let a = sym("a");
        let equation = eq(product([power(x.clone() - a.clone(), 2), x.clone() + a]));
        let h = x - sym("b");
        let direct = AcfFormula::exists("x", And(vec![equation.clone(), ne(h.clone())]));
        // Eliminate x first, so that the lift is not immediately rewritten as H != 0.
        let lifted = AcfFormula::exists(
            "t",
            AcfFormula::exists(
                "x",
                And(vec![equation, eq(product([sym("t"), h]) - int(1))]),
            ),
        );
        let limits = LogicLimits::default();
        let direct = eliminate_quantifiers(&direct, &limits).unwrap();
        let lifted = eliminate_quantifiers(&lifted, &limits).unwrap();
        for a in -2..=2 {
            for b in -2..=2 {
                let values =
                    HashMap::from([(Symbol::new("a"), a.into()), (Symbol::new("b"), b.into())]);
                let expected = a != b || -a != b;
                assert_eq!(evaluate(&direct, &values), expected, "direct: a={a}, b={b}");
                assert_eq!(evaluate(&lifted, &values), expected, "lifted: a={a}, b={b}");
            }
        }
    }

    #[test]
    fn tests_inequations_on_fibers_where_all_equations_vanish() {
        let x = sym("x");
        let f = AcfFormula::exists(
            "x",
            And(vec![
                eq(product([sym("c"), x.clone()])),
                ne(sum([product([sym("a"), x.clone()]), sym("b")])),
                ne(x),
            ]),
        );
        for a in -1..=1 {
            for b in -1..=1 {
                for c in -1..=1 {
                    assert_fiber(
                        &f,
                        &[("a", a), ("b", b), ("c", c)],
                        c == 0 && (a != 0 || b != 0),
                    );
                }
            }
        }
    }

    #[test]
    fn handles_alternation_boolean_duality_and_lexical_shadowing() {
        let x = sym("x");
        let y = sym("y");
        assert!(holds(AcfFormula::forall(
            "x",
            AcfFormula::exists("y", eq(power(y.clone(), 2) - x.clone()))
        )));
        assert!(holds(AcfFormula::exists(
            "x",
            eq(power(x.clone(), 2) + int(1))
        )));
        assert!(!holds(AcfFormula::exists(
            "y",
            AcfFormula::forall("x", eq(power(y.clone(), 2) - x.clone()))
        )));
        let inverse = AcfFormula::exists("y", eq(product([x.clone(), y]) - int(1)));
        assert!(holds(AcfFormula::forall(
            "x",
            And(vec![
                AcfFormula::exists("x", eq(x.clone())),
                Implies(Box::new(ne(x.clone())), Box::new(inverse)),
                Not(Box::new(AcfFormula::forall("x", ne(x.clone())))),
            ])
        )));
        assert!(holds(AcfFormula::exists(
            "x",
            And(vec![
                Or(vec![eq(x.clone()), eq(x.clone() - int(1))]),
                Or(vec![ne(x.clone()), eq(x - int(1))]),
            ])
        )));
        assert!(holds(Not(Box::new(Or(vec![])))));
        assert!(holds(And(vec![])));
    }

    #[test]
    fn exact_rational_coefficients_survive_projection() {
        let half = Polynomial {
            variables: vec![],
            terms: BTreeMap::from([(Monomial(Box::new([])), BigRational::new(1.into(), 2.into()))]),
        };
        let x = polynomial(sym("x"));
        let ax = polynomial(product([sym("a"), sym("x")]));
        let f = AcfFormula::exists("x", And(vec![Eq(ax - &half), Ne(x - &half)]));
        for a in -2..=2 {
            assert_fiber(&f, &[("a", a)], a != 0 && a != 1);
        }
    }

    #[test]
    fn sparse_degree_does_not_force_dense_allocation_or_overflow() {
        let x = sym("x");
        let f = AcfFormula::exists("x", And(vec![eq(power(x.clone(), u32::MAX)), ne(x)]));
        assert!(!holds(f));
    }

    #[test]
    fn rejects_open_sentences_and_malformed_polynomials_before_short_circuiting() {
        let limits = LogicLimits::default();
        let x = sym("x");
        let open = Or(vec![True, AcfFormula::exists("x", eq(x.clone())), ne(x)]);
        assert!(matches!(
            decide(&open, &limits),
            Err(LogicError::InvalidInput(_))
        ));
        assert_eq!(eliminate_quantifiers(&open, &limits), Ok(True));

        let column_mismatch = Polynomial {
            variables: vec![Symbol::new("x")],
            terms: BTreeMap::from([(Monomial(Box::new([])), BigRational::one())]),
        };
        let bad_coefficient = Polynomial {
            variables: vec![],
            terms: BTreeMap::from([(
                Monomial(Box::new([])),
                BigRational::new_raw(1.into(), 0.into()),
            )]),
        };
        for malformed in [column_mismatch, bad_coefficient] {
            let hidden = Or(vec![True, AcfFormula::exists("x", Eq(malformed))]);
            assert!(matches!(
                decide(&hidden, &limits),
                Err(LogicError::InvalidInput(_))
            ));
            assert!(matches!(
                eliminate_quantifiers(&hidden, &limits),
                Err(LogicError::InvalidInput(_))
            ));
        }
        // The ambient-ring tag alone does not make a symbol free.
        assert!(holds(Eq(&polynomial(sym("x")) - &polynomial(sym("x")))));
    }

    #[test]
    fn rejects_bounded_work_before_uncontrolled_dnf_expansion() {
        let x = sym("x");
        // x - 0 and x + 0 would collapse to the same alternative.
        let choices: Vec<_> = (1..=4)
            .map(|k| Or(vec![eq(x.clone() - int(k)), eq(x.clone() + int(k))]))
            .collect();
        let f = AcfFormula::exists("x", And(choices));
        let limits = LogicLimits {
            max_nodes: 40,
            ..LogicLimits::default()
        };
        assert!(matches!(
            decide(&f, &limits),
            Err(LogicError::LimitExceeded("structure size"))
        ));
        let limits = LogicLimits {
            max_steps: 0,
            ..LogicLimits::default()
        };
        assert!(matches!(
            decide(&f, &limits),
            Err(LogicError::LimitExceeded("work steps"))
        ));
        let limits = LogicLimits {
            max_depth: 1,
            ..LogicLimits::default()
        };
        assert!(matches!(
            decide(&f, &limits),
            Err(LogicError::LimitExceeded("depth"))
        ));
    }

    fn holds(formula: AcfFormula) -> bool {
        decide(&formula, &LogicLimits::default()).unwrap()
    }

    fn assert_fiber(formula: &AcfFormula, assignments: &[(&str, i64)], expected: bool) {
        let assignments = assignments
            .iter()
            .map(|(name, value)| (Symbol::new(name), BigInt::from(*value)))
            .collect();
        let projected = eliminate_quantifiers(formula, &LogicLimits::default()).unwrap();
        assert_eq!(
            evaluate(&projected, &assignments),
            expected,
            "specialization: {assignments:?}; projection: {projected:?}"
        );
    }

    fn evaluate(formula: &AcfFormula, assignments: &HashMap<Symbol, BigInt>) -> bool {
        match formula {
            True => true,
            False => false,
            Eq(polynomial) => polynomial.evaluate(assignments).unwrap().is_zero(),
            Ne(polynomial) => !polynomial.evaluate(assignments).unwrap().is_zero(),
            Not(child) => !evaluate(child, assignments),
            And(children) => children.iter().all(|child| evaluate(child, assignments)),
            Or(children) => children.iter().any(|child| evaluate(child, assignments)),
            Implies(left, right) => !evaluate(left, assignments) || evaluate(right, assignments),
            Exists(..) | ForAll(..) => panic!("a projection must be quantifier-free"),
        }
    }

    fn eq(expression: Expr) -> AcfFormula {
        Eq(polynomial(expression))
    }
    fn ne(expression: Expr) -> AcfFormula {
        Ne(polynomial(expression))
    }
    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).unwrap()
    }
    fn sym(name: &str) -> Expr {
        Expr::symbol(name)
    }
    fn int(value: i64) -> Expr {
        Expr::integer(value)
    }
    fn power(base: Expr, exponent: u32) -> Expr {
        Expr::pow(base, exponent).unwrap()
    }
    fn sum<const N: usize>(terms: [Expr; N]) -> Expr {
        Expr::add(terms)
    }
    fn product<const N: usize>(factors: [Expr; N]) -> Expr {
        Expr::mul(factors)
    }
}
