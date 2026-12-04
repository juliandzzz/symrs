//! Expression lowering, hash-consing, Horner factoring, and SSA optimization.

use std::collections::{BTreeMap, HashMap};

use num_traits::ToPrimitive;

use crate::{Expr, ExprView, Symbol};

use super::graph::{Node, postorder};
use super::linearizer::{compile, ssa};
use super::{
    MAX_OPTIMIZED_EVALUATION_DEPTH, MAX_OPTIMIZED_EVALUATION_VISITS, OptFunction,
    OptimizationError, OptimizedProgram,
};

/// Optimizes an expression for repeated binary64 evaluation.
///
/// Positional variables are the expression's free symbols in lexical order.
///
/// # Errors
/// Returns [`OptimizationError`] for domain conditions, unsupported heads,
/// non-binary64 constants, or exceeded optimizer bounds.
pub fn optimize_for_evaluation(expression: &Expr) -> Result<OptimizedProgram, OptimizationError> {
    optimize_with_variables(expression, None)
}

/// Optimizes an expression using an explicit positional variable order.
///
/// # Errors
/// Returns [`OptimizationError`] when the declared variables are duplicated,
/// omit a free symbol, or the expression is outside the optimized subset.
pub fn optimize_for_evaluation_with_variables(
    expression: &Expr,
    variables: &[Symbol],
) -> Result<OptimizedProgram, OptimizationError> {
    optimize_with_variables(expression, Some(variables))
}

fn optimize_with_variables(
    expression: &Expr,
    declared: Option<&[Symbol]>,
) -> Result<OptimizedProgram, OptimizationError> {
    let mut builder = Builder::new(declared)?;
    let root = builder.lower(expression)?;
    let root = builder.optimize(root)?;
    builder.finish(root)
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum NodeKey {
    Constant(u64),
    Variable(usize),
    Add(Vec<usize>),
    Multiply(Vec<usize>),
    Power(usize, i32),
    Call(OptFunction, Vec<usize>),
}

struct Builder {
    nodes: Vec<Node>,
    keys: HashMap<NodeKey, usize>,
    variables: Vec<Symbol>,
    indices: HashMap<Symbol, usize>,
    explicit_variables: bool,
}

impl Builder {
    fn new(declared: Option<&[Symbol]>) -> Result<Self, OptimizationError> {
        let variables = declared.unwrap_or_default().to_vec();
        let mut indices = HashMap::with_capacity(variables.len());
        for (index, symbol) in variables.iter().enumerate() {
            if indices.insert(symbol.clone(), index).is_some() {
                return Err(OptimizationError::DuplicateVariable {
                    name: symbol.name().to_owned(),
                });
            }
        }
        Ok(Self {
            nodes: Vec::new(),
            keys: HashMap::new(),
            variables,
            indices,
            explicit_variables: declared.is_some(),
        })
    }

    fn intern(&mut self, node: Node) -> usize {
        let key = match &node {
            Node::Constant(value) => NodeKey::Constant(value.to_bits()),
            Node::Variable(index) => NodeKey::Variable(*index),
            Node::Add(children) => NodeKey::Add(children.clone()),
            Node::Multiply(children) => NodeKey::Multiply(children.clone()),
            Node::Power(base, exponent) => NodeKey::Power(*base, *exponent),
            Node::Call(function, arguments) => NodeKey::Call(*function, arguments.clone()),
        };
        if let Some(&index) = self.keys.get(&key) {
            return index;
        }
        let index = self.nodes.len();
        self.nodes.push(node);
        self.keys.insert(key, index);
        index
    }

    fn constant(&mut self, value: f64) -> usize {
        let value = if value == 0.0 { 0.0 } else { value };
        self.intern(Node::Constant(value))
    }

    fn make_add(&mut self, children: Vec<usize>) -> usize {
        let mut constant = 0.0;
        let mut terms = Vec::with_capacity(children.len());
        for child in children {
            if let Node::Constant(value) = &self.nodes[child] {
                constant += *value;
            } else {
                terms.push(child);
            }
        }
        if constant != 0.0 || terms.is_empty() {
            let constant_register = self.constant(constant);
            terms.push(constant_register);
        }
        terms.sort_unstable();
        if terms.len() == 1 {
            terms[0]
        } else {
            self.intern(Node::Add(terms))
        }
    }

    fn make_mul(&mut self, children: Vec<usize>) -> usize {
        let mut product = 1.0;
        let mut factors = Vec::with_capacity(children.len());
        for child in children {
            if let Node::Constant(value) = &self.nodes[child] {
                product *= *value;
            } else {
                factors.push(child);
            }
        }
        if product == 0.0 {
            return self.constant(0.0);
        }
        if product != 1.0 || factors.is_empty() {
            let constant_register = self.constant(product);
            factors.push(constant_register);
        }
        factors.sort_unstable();
        if factors.len() == 1 {
            factors[0]
        } else {
            self.intern(Node::Multiply(factors))
        }
    }

    fn make_power(&mut self, base: usize, exponent: i32) -> Result<usize, OptimizationError> {
        if exponent == 0 {
            return Ok(self.constant(1.0));
        }
        if exponent == 1 {
            return Ok(base);
        }
        if exponent == i32::MIN {
            return Err(OptimizationError::UnsupportedExpression);
        }
        if let Node::Constant(value) = &self.nodes[base] {
            let folded = if exponent > 0 {
                value.powi(exponent)
            } else {
                if exponent == i32::MIN {
                    let inv = 1.0 / value;
                    inv.powi(i32::MAX) * inv
                } else {
                    (1.0 / value).powi(-exponent)
                }
            };
            if folded.is_finite() {
                return Ok(self.constant(folded));
            }
        }
        Ok(self.intern(Node::Power(base, exponent)))
    }

    fn make_call(&mut self, function: OptFunction, arguments: Vec<usize>) -> usize {
        self.intern(Node::Call(function, arguments))
    }

    fn lower(&mut self, expression: &Expr) -> Result<usize, OptimizationError> {
        if !expression.domain_conditions().is_empty() {
            return Err(OptimizationError::DomainConditions);
        }
        let mut stack = vec![(expression, expression.children().iter())];
        let root = expr_identity(expression);
        let mut memo = HashMap::from([(root, None)]);
        let mut visits = 1;
        while let Some((value, remaining)) = stack.last_mut() {
            if let Some(child) = remaining.next() {
                visits += 1;
                if visits > MAX_OPTIMIZED_EVALUATION_VISITS {
                    return Err(OptimizationError::ResourceLimit {
                        resource: "source visit count",
                        limit: MAX_OPTIMIZED_EVALUATION_VISITS,
                    });
                }
                match memo.entry(expr_identity(child)) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        if entry.get().is_none() {
                            return Err(OptimizationError::UnsupportedExpression);
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        if !child.domain_conditions().is_empty() {
                            return Err(OptimizationError::DomainConditions);
                        }
                        if stack.len() > MAX_OPTIMIZED_EVALUATION_DEPTH {
                            return Err(OptimizationError::ResourceLimit {
                                resource: "expression depth",
                                limit: MAX_OPTIMIZED_EVALUATION_DEPTH,
                            });
                        }
                        entry.insert(None);
                        stack.push((child, child.children().iter()));
                    }
                }
                continue;
            }
            let child_ids = || {
                value
                    .children()
                    .iter()
                    .map(|child| memo[&expr_identity(child)].expect("lowered child"))
            };
            let id = match value.view() {
                ExprView::Rational(rational) => {
                    let constant = rational
                        .to_f64()
                        .filter(|value| value.is_finite())
                        .ok_or(OptimizationError::UnsupportedExpression)?;
                    self.constant(constant)
                }
                ExprView::Symbol(symbol) => self.lower_symbol(symbol)?,
                ExprView::Add(_) => self.make_add(child_ids().collect()),
                ExprView::Mul(_) => self.make_mul(child_ids().collect()),
                ExprView::Pow { exponent, .. } => {
                    let exponent = exponent
                        .to_i32()
                        .ok_or(OptimizationError::UnsupportedExpression)?;
                    self.make_power(child_ids().next().expect("power base"), exponent)?
                }
                ExprView::RationalPow { exponent, .. } => {
                    if exponent.numer() != &1.into() || exponent.denom() != &2.into() {
                        return Err(OptimizationError::UnsupportedExpression);
                    }
                    self.make_call(OptFunction::Sqrt, child_ids().collect())
                }
                ExprView::Function { function, args } => {
                    let function = OptFunction::from_name(function.name())
                        .filter(|f| f.arity() == args.len())
                        .ok_or(OptimizationError::UnsupportedExpression)?;
                    self.make_call(function, child_ids().collect())
                }
            };
            memo.insert(expr_identity(value), Some(id));
            stack.pop();
        }
        Ok(memo[&root].expect("lowered root"))
    }

    fn lower_symbol(&mut self, symbol: &Symbol) -> Result<usize, OptimizationError> {
        let index = if let Some(&index) = self.indices.get(symbol) {
            index
        } else if self.explicit_variables {
            return Err(OptimizationError::UndeclaredSymbol {
                name: symbol.name().to_owned(),
            });
        } else {
            let index = self.variables.len();
            self.variables.push(symbol.clone());
            self.indices.insert(symbol.clone(), index);
            index
        };
        Ok(self.intern(Node::Variable(index)))
    }

    fn optimize(&mut self, root: usize) -> Result<usize, OptimizationError> {
        // Optional Horner search compares whole sub-DAG costs. Large graphs
        // retain the hash-consed, folded result without repeat walks.
        const HORNER_SOURCE_WORK: usize = 4_096;
        let work: usize = self
            .nodes
            .iter()
            .map(|node| 1 + node.children().len())
            .sum();
        if work > HORNER_SOURCE_WORK {
            return Ok(root);
        }
        let mut optimized = vec![0; self.nodes.len()];
        for id in postorder(&self.nodes, root) {
            let current = self.nodes[id].clone();
            optimized[id] = match current {
                Node::Constant(_) | Node::Variable(_) => id,
                Node::Add(children) => {
                    let terms = children
                        .into_iter()
                        .map(|child| self.decompose(optimized[child]))
                        .collect();
                    self.optimize_sum(terms, 32)?
                }
                Node::Multiply(children) => {
                    self.make_mul(children.into_iter().map(|id| optimized[id]).collect())
                }
                Node::Power(base, exponent) => self.make_power(optimized[base], exponent)?,
                Node::Call(function, arguments) => self.make_call(
                    function,
                    arguments.into_iter().map(|id| optimized[id]).collect(),
                ),
            };
        }
        Ok(optimized[root])
    }

    fn decompose(&self, term: usize) -> Mono {
        let mut mono = Mono::one();
        match &self.nodes[term] {
            Node::Constant(value) => mono.coefficient = *value,
            Node::Multiply(factors) => {
                for &factor in factors {
                    self.decompose_factor(factor, &mut mono);
                }
            }
            Node::Power(base, exponent) if *exponent > 0 => {
                mono.add_power(*base, *exponent as u64);
            }
            _ => mono.add_power(term, 1),
        }
        mono
    }

    fn decompose_factor(&self, factor: usize, mono: &mut Mono) {
        match &self.nodes[factor] {
            Node::Constant(value) => mono.coefficient *= *value,
            Node::Power(base, exponent) if *exponent > 0 => {
                mono.add_power(*base, *exponent as u64);
            }
            _ => mono.add_power(factor, 1),
        }
    }

    fn optimize_sum(
        &mut self,
        monomials: Vec<Mono>,
        levels: usize,
    ) -> Result<usize, OptimizationError> {
        let monomials = merge_monomials(monomials);
        match monomials.len() {
            0 => return Ok(self.constant(0.0)),
            1 => return self.build_mono(&monomials[0]),
            _ => {}
        }
        let plain = self.build_plain_sum(&monomials)?;
        let Some(atom) = (levels > 0).then(|| choose_atom(&monomials)).flatten() else {
            return Ok(plain);
        };
        let factored = self.build_horner(atom, &monomials, levels - 1)?;
        if self.estimate_cost(factored)? < self.estimate_cost(plain)? {
            Ok(factored)
        } else {
            Ok(plain)
        }
    }

    fn build_plain_sum(&mut self, monomials: &[Mono]) -> Result<usize, OptimizationError> {
        let mut terms = Vec::with_capacity(monomials.len());
        for monomial in monomials {
            terms.push(self.build_mono(monomial)?);
        }
        Ok(self.make_add(terms))
    }

    fn build_mono(&mut self, monomial: &Mono) -> Result<usize, OptimizationError> {
        let mut factors = Vec::with_capacity(monomial.factors.len() + 1);
        if monomial.coefficient != 1.0 || monomial.factors.is_empty() {
            let coefficient = self.constant(monomial.coefficient);
            factors.push(coefficient);
        }
        for (&atom, &exponent) in &monomial.factors {
            if exponent == 1 {
                factors.push(atom);
            } else {
                let exponent = i32::try_from(exponent)
                    .map_err(|_| OptimizationError::UnsupportedExpression)?;
                factors.push(self.make_power(atom, exponent)?);
            }
        }
        Ok(self.make_mul(factors))
    }

    fn build_horner(
        &mut self,
        atom: usize,
        monomials: &[Mono],
        levels: usize,
    ) -> Result<usize, OptimizationError> {
        let minimum = monomials
            .iter()
            .map(|monomial| monomial.factors.get(&atom).copied().unwrap_or(0))
            .min()
            .unwrap_or(0);
        let mut groups: BTreeMap<u64, Vec<Mono>> = BTreeMap::new();
        for monomial in monomials {
            let mut reduced = monomial.clone();
            let exponent = reduced.factors.remove(&atom).unwrap_or(0);
            groups.entry(exponent).or_default().push(reduced);
        }
        let mut coefficients = Vec::with_capacity(groups.len());
        for (exponent, group) in groups {
            let coefficient = self.optimize_sum(group, levels)?;
            coefficients.push((exponent - minimum, coefficient));
        }
        let mut coefficients = coefficients.into_iter().rev();
        let (mut previous, mut result) = coefficients
            .next()
            .ok_or(OptimizationError::UnsupportedExpression)?;
        for (exponent, coefficient) in coefficients {
            let gap = previous - exponent;
            if gap > 0 {
                let power = self.make_power(
                    atom,
                    i32::try_from(gap).map_err(|_| OptimizationError::UnsupportedExpression)?,
                )?;
                result = self.make_mul(vec![result, power]);
            }
            result = self.make_add(vec![result, coefficient]);
            previous = exponent;
        }
        if minimum > 0 {
            let power = self.make_power(
                atom,
                i32::try_from(minimum).map_err(|_| OptimizationError::UnsupportedExpression)?,
            )?;
            result = self.make_mul(vec![power, result]);
        }
        Ok(result)
    }

    fn finish(mut self, root: usize) -> Result<OptimizedProgram, OptimizationError> {
        drop(self.keys);
        let (mut instructions, output) = ssa(&self.nodes, root)?;
        drop(self.nodes);
        if !self.explicit_variables {
            self.variables.sort_unstable();
            let mut remap = vec![0; self.variables.len()];
            for (position, symbol) in self.variables.iter().enumerate() {
                remap[self.indices[symbol]] = position;
            }
            for instruction in &mut instructions {
                if let super::OptOp::Variable(index) = instruction {
                    *index = remap[*index];
                }
            }
        }
        let kernel = compile(&instructions, output, self.variables.len())?;
        Ok(OptimizedProgram::new(
            self.variables,
            instructions,
            output,
            kernel,
        ))
    }

    fn estimate_cost(&self, node: usize) -> Result<usize, OptimizationError> {
        let (instructions, _) = ssa(&self.nodes, node)?;
        let counts = super::OpCounts::of(&instructions);
        Ok(counts.muls + counts.adds + counts.calls * 8 + counts.pows * 8)
    }
}

// The payload address identifies the stored Expr node without invoking its
// recursive structural Hash or Eq. Canonical Add/Mul slices are nonempty.
fn expr_identity(expression: &Expr) -> usize {
    match expression.view() {
        ExprView::Rational(value) => std::ptr::from_ref(value).addr(),
        ExprView::Symbol(symbol) => std::ptr::from_ref(symbol).addr(),
        ExprView::Add(children) | ExprView::Mul(children) => children.as_ptr().addr(),
        ExprView::Pow { exponent, .. } => std::ptr::from_ref(exponent).addr(),
        ExprView::RationalPow { exponent, .. } => std::ptr::from_ref(exponent).addr(),
        ExprView::Function { function, .. } => std::ptr::from_ref(function).addr(),
    }
}

#[derive(Clone, Debug)]
struct Mono {
    coefficient: f64,
    factors: BTreeMap<usize, u64>,
}

impl Mono {
    fn one() -> Self {
        Self {
            coefficient: 1.0,
            factors: BTreeMap::new(),
        }
    }

    fn add_power(&mut self, atom: usize, exponent: u64) {
        *self.factors.entry(atom).or_insert(0) += exponent;
    }
}

fn merge_monomials(monomials: Vec<Mono>) -> Vec<Mono> {
    let mut merged: BTreeMap<Vec<(usize, u64)>, f64> = BTreeMap::new();
    for monomial in monomials {
        let key = monomial.factors.into_iter().collect::<Vec<_>>();
        *merged.entry(key).or_insert(0.0) += monomial.coefficient;
    }
    merged
        .into_iter()
        .filter_map(|(key, coefficient)| {
            let coefficient = if coefficient == 0.0 { 0.0 } else { coefficient };
            (coefficient != 0.0).then(|| Mono {
                coefficient,
                factors: key.into_iter().collect(),
            })
        })
        .collect()
}

fn choose_atom(monomials: &[Mono]) -> Option<usize> {
    let mut frequencies: BTreeMap<usize, (usize, u64)> = BTreeMap::new();
    for monomial in monomials {
        for (&atom, &exponent) in &monomial.factors {
            let entry = frequencies.entry(atom).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += exponent;
        }
    }
    let mut best: Option<(usize, usize, u64)> = None;
    for (atom, (frequency, degree)) in frequencies {
        if frequency < 2 {
            continue;
        }
        let replace = match best {
            None => true,
            Some((_, best_frequency, best_degree)) => {
                frequency > best_frequency || (frequency == best_frequency && degree > best_degree)
            }
        };
        if replace {
            best = Some((atom, frequency, degree));
        }
    }
    best.map(|(atom, _, _)| atom)
}
