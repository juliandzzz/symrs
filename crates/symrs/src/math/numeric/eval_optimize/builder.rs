//! Expression lowering, hash-consing, Horner factoring, and SSA optimization.

use std::collections::{HashMap, hash_map::Entry};

use num_traits::{One, ToPrimitive, Zero};

use crate::{Expr, ExprView, Symbol};

use super::graph::{Node, Operands};
use super::kernel::Fold;
use super::linearizer::{compile, compile_many, ssa};
use super::{
    MAX_OPTIMIZED_EVALUATION_DEPTH, MAX_OPTIMIZED_EVALUATION_VISITS, OptFunction,
    OptimizationError, OptimizedMultiProgram, OptimizedProgram,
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
    let Linearized {
        variables,
        instructions,
        outputs,
    } = Builder::new(declared)?.build(std::slice::from_ref(expression))?;
    let output = outputs[0];
    let kernel = compile(&instructions, output)?;
    Ok(OptimizedProgram::new(
        variables,
        instructions,
        output,
        kernel,
    ))
}

/// Compiles ordered binary64 outputs together, sharing common computations.
/// Duplicate expressions retain their original positions in the output.
///
/// # Errors
/// Returns [`OptimizationError`] for invalid variable declarations, unsupported
/// or guarded expressions, and resource exhaustion across the entire graph.
pub fn optimize_many_for_evaluation_with_variables(
    exprs: &[Expr],
    variables: &[Symbol],
) -> Result<OptimizedMultiProgram, OptimizationError> {
    let Linearized {
        variables,
        instructions,
        outputs,
    } = Builder::new(Some(variables))?.build(exprs)?;
    let kernel = compile_many(&instructions, &outputs)?;
    Ok(OptimizedMultiProgram::new(variables, &instructions, kernel))
}

struct Linearized {
    variables: Vec<Symbol>,
    instructions: Vec<super::OptOp>,
    outputs: Vec<usize>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum NodeKey {
    Constant(u64),
    Variable(usize),
    Add(Operands),
    Multiply(Operands),
    Power(usize, i32),
    Call(OptFunction, Operands),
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
        *self.keys.entry(key).or_insert_with(|| {
            let index = self.nodes.len();
            self.nodes.push(node);
            index
        })
    }

    fn constant(&mut self, value: f64) -> usize {
        let value = if value == 0.0 { 0.0 } else { value };
        self.intern(Node::Constant(value))
    }

    fn make_fold(&mut self, fold: Fold, operands: impl ExactSizeIterator<Item = usize>) -> usize {
        let mut ids = Operands::Empty;
        let capacity = operands.len();
        let mut constant = fold.identity();
        for id in operands {
            if let Node::Constant(value) = self.nodes[id] {
                match fold {
                    Fold::Add => constant += value,
                    Fold::Multiply => constant *= value,
                }
            } else {
                ids.push(id, capacity);
            }
        }
        if fold == Fold::Multiply && constant == 0.0 {
            return self.constant(0.0);
        }
        if constant != fold.identity() || ids.is_empty() {
            ids.push(self.constant(constant), capacity);
        }
        if let Operands::One([id]) = ids {
            return id;
        }
        ids.sort();
        self.intern(match fold {
            Fold::Add => Node::Add(ids),
            Fold::Multiply => Node::Multiply(ids),
        })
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
            let folded = super::super::eval::binary64_integer_power(*value, exponent);
            if folded.is_finite() {
                return Ok(self.constant(folded));
            }
        }
        Ok(self.intern(Node::Power(base, exponent)))
    }

    fn lower(&mut self, expressions: &[Expr]) -> Result<Vec<usize>, OptimizationError> {
        let SourceGraph {
            order: source,
            edges,
            roots,
        } = source_order(expressions, MAX_OPTIMIZED_EVALUATION_DEPTH)?;
        self.nodes.reserve(source.len());
        self.keys.reserve(source.len());
        let mut lowered: Vec<Option<usize>> = Vec::with_capacity(source.len());
        let mut occurrences = Occurrences::default();
        let mut factor_storage = Vec::new();
        for node in &source {
            if node.inline_product {
                lowered.push(None);
                continue;
            }
            let register = |&child: &usize| lowered[child].expect("materialized operand");
            let children = &edges[node.children.clone()];
            let arguments = || match children {
                [a] => Operands::One([register(a)]),
                [a, b] => Operands::Pair([register(a), register(b)]),
                _ => unreachable!("checked function arity"),
            };
            let id = match node.expression.view() {
                ExprView::Rational(rational) => self.constant(rational_to_f64(rational)?),
                ExprView::Symbol(symbol) => self.lower_symbol(symbol)?,
                ExprView::Add(_) => {
                    let mut terms = Vec::with_capacity(children.len());
                    // Inline products have one consumer, so these spans together are
                    // bounded by the visited source edges. Reuse storage between sums.
                    let width: usize = children
                        .iter()
                        .map(|&id| {
                            if source[id].inline_product {
                                source[id].children.len()
                            } else {
                                1
                            }
                        })
                        .sum();
                    factor_storage.resize(width, (0, 0));
                    let mut storage = factor_storage.as_mut_slice();
                    for &child in children {
                        let mono = match lowered[child] {
                            Some(id) => self.decompose(std::iter::once(id), &mut storage)?,
                            None => self.decompose(
                                edges[source[child].children.clone()].iter().map(register),
                                &mut storage,
                            )?,
                        };
                        if mono.coefficient != 0.0 {
                            terms.push(mono);
                        }
                    }
                    occurrences.prepare(self.nodes.len());
                    self.horner(&mut terms, &mut occurrences, 64)?
                }
                ExprView::Mul(_) => self.make_fold(Fold::Multiply, children.iter().map(register)),
                ExprView::Pow { exponent, .. } => {
                    let exponent = exponent
                        .to_i32()
                        .ok_or(OptimizationError::UnsupportedExpression)?;
                    self.make_power(register(&children[0]), exponent)?
                }
                ExprView::RationalPow { exponent, .. } => {
                    if !exponent.numer().is_one() || exponent.denom().to_u32() != Some(2) {
                        return Err(OptimizationError::UnsupportedExpression);
                    }
                    self.intern(Node::Call(OptFunction::Sqrt, arguments()))
                }
                ExprView::Function { function, args }
                    if function.name() == "Pi" && args.is_empty() =>
                {
                    self.constant(std::f64::consts::PI)
                }
                ExprView::Function { function, args } => {
                    let function = OptFunction::from_name(function.name())
                        .filter(|f| f.arity() == args.len())
                        .ok_or(OptimizationError::UnsupportedExpression)?;
                    self.intern(Node::Call(function, arguments()))
                }
            };
            lowered.push(Some(id));
        }
        Ok(roots
            .into_iter()
            .map(|root| lowered[root].expect("materialized root"))
            .collect())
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

    fn decompose<'a>(
        &self,
        factors: impl ExactSizeIterator<Item = usize>,
        storage: &mut &'a mut [(usize, u32)],
    ) -> Result<Mono<'a>, OptimizationError> {
        let mut coefficient = 1.0;
        let powers = storage
            .split_off_mut(..factors.len())
            .expect("reserved factors");
        let mut len = 0;
        for id in factors {
            powers[len] = match self.nodes[id] {
                Node::Constant(value) => {
                    coefficient *= value;
                    continue;
                }
                Node::Power(base, exponent) if exponent > 0 => (base, exponent as u32),
                _ => (id, 1),
            };
            len += 1;
        }
        let powers = &mut powers[..len];
        powers.sort_unstable_by_key(|&(atom, _)| atom);
        let mut count = 0;
        for i in 0..powers.len() {
            let (atom, exponent) = powers[i];
            if count > 0 && powers[count - 1].0 == atom {
                let power = &mut powers[count - 1].1;
                *power = power
                    .checked_add(exponent)
                    .filter(|&degree| degree <= i32::MAX as u32)
                    .ok_or(OptimizationError::UnsupportedExpression)?;
            } else {
                powers[count] = (atom, exponent);
                count += 1;
            }
        }
        Ok(Mono {
            coefficient,
            factors: &mut powers[..count],
            exponent: 0,
        })
    }

    // Each level scans disjoint slices of the original terms. No subtree cost
    // walks, speculative graphs or per-level copies of the factor vectors.
    fn horner(
        &mut self,
        terms: &mut [Mono<'_>],
        occurrences: &mut Occurrences,
        levels: usize,
    ) -> Result<usize, OptimizationError> {
        if let [term] = terms {
            return self.build_mono(term);
        }
        let Some(atom) = (levels > 0).then(|| occurrences.choose(terms)).flatten() else {
            let mut sum = Vec::with_capacity(terms.len());
            for term in terms {
                sum.push(self.build_mono(term)?);
            }
            return Ok(self.make_fold(Fold::Add, sum.into_iter()));
        };
        for term in terms.iter_mut() {
            term.exponent = term.take_power(atom);
        }
        terms.sort_by_key(|term| std::cmp::Reverse(term.exponent));
        let mut groups = terms.chunk_by_mut(|a, b| a.exponent == b.exponent);
        let first = groups.next().expect("repeated factor");
        let mut degree = first[0].exponent;
        let mut value = self.horner(first, occurrences, levels - 1)?;
        for group in groups {
            let next = group[0].exponent;
            let coefficient = self.horner(group, occurrences, levels - 1)?;
            let power = self.make_power(atom, (degree - next) as i32)?;
            let product = self.make_fold(Fold::Multiply, [value, power].into_iter());
            value = self.make_fold(Fold::Add, [product, coefficient].into_iter());
            degree = next;
        }
        if degree != 0 {
            let power = self.make_power(atom, degree as i32)?;
            value = self.make_fold(Fold::Multiply, [value, power].into_iter());
        }
        Ok(value)
    }

    fn build_mono(&mut self, term: &Mono<'_>) -> Result<usize, OptimizationError> {
        if term.factors.is_empty() {
            return Ok(self.constant(term.coefficient));
        }
        if term.coefficient == 1.0
            && let &[(base, exponent)] = &*term.factors
        {
            return self.make_power(base, exponent as i32);
        }
        let mut factors = Vec::with_capacity(term.factors.len() + 1);
        if term.coefficient != 1.0 {
            factors.push(self.constant(term.coefficient));
        }
        for &(atom, exponent) in term.factors.iter() {
            factors.push(self.make_power(atom, exponent as i32)?);
        }
        Ok(self.make_fold(Fold::Multiply, factors.into_iter()))
    }

    // Factor only a repeated initial pair of a left fold. Other pairs would
    // reassociate floating-point arithmetic; unrelated reductions stay wide.
    fn share_prefixes(&mut self) {
        let mut first: HashMap<NodeKey, usize> = HashMap::new();
        for id in 0..self.nodes.len() {
            let node = &self.nodes[id];
            let &[left, right, _, ..] = node.children() else {
                continue;
            };
            let key = match node {
                Node::Add(_) => NodeKey::Add(Operands::Pair([left, right])),
                Node::Multiply(_) => NodeKey::Multiply(Operands::Pair([left, right])),
                _ => continue,
            };
            let prefix = if let Some(&known) = self.keys.get(&key) {
                known
            } else if let Some(other) = first.remove(&key) {
                let pair = match node {
                    Node::Add(_) => Node::Add(Operands::Pair([left, right])),
                    _ => Node::Multiply(Operands::Pair([left, right])),
                };
                let prefix = self.intern(pair);
                self.nodes[other].replace_prefix(prefix);
                prefix
            } else {
                first.insert(key, id);
                continue;
            };
            self.nodes[id].replace_prefix(prefix);
        }
    }

    fn build(mut self, expressions: &[Expr]) -> Result<Linearized, OptimizationError> {
        let roots = self.lower(expressions)?;
        self.share_prefixes();
        drop(self.keys);
        let (mut instructions, outputs) = ssa(&self.nodes, &roots)?;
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
        Ok(Linearized {
            variables: self.variables,
            instructions,
            outputs,
        })
    }
}

fn rational_to_f64(value: &num_rational::BigRational) -> Result<f64, OptimizationError> {
    if value.is_integer()
        && let Some(n) = value.numer().to_i64()
    {
        return Ok(n as f64);
    }
    // num-rational already uses i128 for small fractions and rounds the quotient
    // once. Casting the numerator and denominator separately can double-round.
    value
        .to_f64()
        .filter(|x| x.is_finite() && (*x != 0.0 || value.is_zero()))
        .ok_or(OptimizationError::UnsupportedExpression)
}

// Keep single-use terms out of the intern table: most will disappear into
// Horner groups. Shared products stay atomic so a DAG edge never expands
// into a fresh copy of an arbitrarily wide product.
struct SourceNode<'a> {
    expression: &'a Expr,
    children: std::ops::Range<usize>,
    inline_product: bool,
    height: u32,
}

struct SourceGraph<'a> {
    order: Vec<SourceNode<'a>>,
    edges: Vec<usize>,
    roots: Vec<usize>,
}

fn source_order(
    expressions: &[Expr],
    max_depth: usize,
) -> Result<SourceGraph<'_>, OptimizationError> {
    let width = expressions
        .first()
        .map_or(0, |expr| expr.children().len())
        .max(expressions.len())
        .min(MAX_OPTIMIZED_EVALUATION_VISITS);
    // A virtual parent consumes each output, including roots that were already
    // encountered as children. Such products must not be inlined into a sum.
    let mut stack = vec![(None::<&Expr>, expressions.iter(), false)];
    let mut memo = HashMap::with_capacity(width + 1);
    let mut order: Vec<SourceNode<'_>> = Vec::with_capacity(width + 1);
    // Each frame consumes its completed operands from the back of `pending`.
    // Store all child lists together rather than allocating one Vec per product.
    let mut pending = Vec::with_capacity(width);
    let mut edges = Vec::with_capacity(width);
    let mut visits = 0;
    while let Some((parent, children, _)) = stack.last_mut() {
        let Some(child) = children.next() else {
            let (Some(expression), _, inline_product) = stack.pop().expect("current node") else {
                break;
            };
            let id = order.len();
            let start = pending.len() - expression.children().len();
            let first = edges.len();
            // A later output may extend a path through an already materialized root.
            let height = pending[start..]
                .iter()
                .map(|&id: &usize| order[id].height + 1)
                .max()
                .unwrap_or(0);
            if height as usize > max_depth {
                return Err(OptimizationError::ResourceLimit {
                    resource: "expression depth",
                    limit: max_depth,
                });
            }
            edges.extend_from_slice(&pending[start..]);
            pending.truncate(start);
            pending.push(id);
            memo.insert(expression.value_node_id(), Some(id));
            order.push(SourceNode {
                expression,
                children: first..edges.len(),
                height,
                inline_product,
            });
            continue;
        };
        visits += 1;
        if visits > MAX_OPTIMIZED_EVALUATION_VISITS {
            return Err(OptimizationError::ResourceLimit {
                resource: "source visit count",
                limit: MAX_OPTIMIZED_EVALUATION_VISITS,
            });
        }
        match memo.entry(child.value_node_id()) {
            Entry::Occupied(entry) => {
                let id = entry
                    .get()
                    .ok_or(OptimizationError::UnsupportedExpression)?;
                order[id].inline_product = false;
                pending.push(id);
            }
            Entry::Vacant(entry) => {
                if !child.domain_conditions().is_empty() {
                    return Err(OptimizationError::DomainConditions);
                }
                let inline = parent.is_some_and(|expr| matches!(expr.view(), ExprView::Add(_)))
                    && matches!(child.view(), ExprView::Mul(_));
                if stack.len() - 1 > max_depth {
                    return Err(OptimizationError::ResourceLimit {
                        resource: "expression depth",
                        limit: max_depth,
                    });
                }
                entry.insert(None);
                stack.push((Some(child), child.children().iter(), inline));
            }
        }
    }
    Ok(SourceGraph {
        order,
        edges,
        roots: pending,
    })
}

struct Mono<'a> {
    coefficient: f64,
    factors: &'a mut [(usize, u32)],
    exponent: u32,
}

impl Mono<'_> {
    fn take_power(&mut self, atom: usize) -> u32 {
        let Ok(index) = self.factors.binary_search_by_key(&atom, |&(id, _)| id) else {
            return 0;
        };
        let exponent = self.factors[index].1;
        self.factors.copy_within(index + 1.., index);
        self.factors.split_off_last_mut().expect("matched atom");
        exponent
    }
}

#[derive(Default)]
struct Occurrences {
    counts: Vec<usize>,
    touched: Vec<usize>,
}

impl Occurrences {
    fn prepare(&mut self, atoms: usize) {
        self.counts.resize(atoms, 0);
    }

    fn choose(&mut self, terms: &[Mono<'_>]) -> Option<usize> {
        // Bare powers of two already share a single squaring chain in SSA.
        // Horner gaps in x² + x⁴ + x⁸ would cost four multiplies, not three.
        if terms.iter().all(|term| {
            term.factors.is_empty()
                || (term.coefficient == 1.0
                    && matches!(&*term.factors, [(_, e)] if e.is_power_of_two()))
        }) {
            return None;
        }
        for term in terms {
            for &(atom, _) in term.factors.iter() {
                if self.counts[atom] == 0 {
                    self.touched.push(atom);
                }
                self.counts[atom] += 1;
            }
        }
        let mut best = None;
        for atom in self.touched.drain(..) {
            let count = std::mem::take(&mut self.counts[atom]);
            if count >= 2 {
                best = best.max(Some((count, std::cmp::Reverse(atom))));
            }
        }
        best.map(|(_, std::cmp::Reverse(atom))| atom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_order_cannot_hide_a_deeper_path_to_a_shared_root() {
        let nested = (0..64).fold(Expr::symbol("x"), |value, _| Expr::apply("sin", [value]));
        let deeper = Expr::apply("cos", [nested.clone()]);
        assert!(source_order(std::slice::from_ref(&nested), 64).is_ok());
        for roots in [[nested.clone(), deeper.clone()], [deeper, nested]] {
            assert!(matches!(
                source_order(&roots, 64),
                Err(OptimizationError::ResourceLimit {
                    resource: "expression depth",
                    limit: 64
                })
            ));
        }
    }

    #[test]
    fn shared_product_is_materialized_before_either_consumer() {
        let product = || Expr::mul([Expr::symbol("x"), Expr::symbol("y")]);
        let sum = Expr::add([product(), Expr::symbol("z")]);
        let shared = sum
            .children()
            .iter()
            .find(|child| matches!(child.view(), ExprView::Mul(_)))
            .unwrap();
        let variables = ["z", "y", "x"].map(Symbol::new);
        let compile = |operand| {
            let expr = Expr::apply("atan2", [sum.clone(), operand]);
            optimize_for_evaluation_with_variables(&expr, &variables).unwrap()
        };
        let program = compile(shared.clone());
        assert_eq!(program, compile(product()));
        assert_eq!(program.op_counts().muls, 1);
        assert_eq!(
            program.eval_point_f64(&[3.0, -2.0, 0.5]).unwrap().to_bits(),
            2.0_f64.atan2(-1.0).to_bits()
        );
    }

    #[test]
    fn invalid_declarations_and_source_guards_precede_lowering_errors() {
        let x = Symbol::new("x");
        let unsupported = Expr::apply("unknown", [Expr::symbol("y")]);
        let guarded = Expr::pow(Expr::symbol("x"), -1).unwrap();
        // Structural input can have a nested guard without a copy on the parent.
        let source = Expr::from_structure(
            crate::expr::ExprStructure::Function {
                function: "atan2".into(),
                args: vec![unsupported, guarded],
            },
            Vec::new(),
        )
        .unwrap();
        assert_eq!(
            optimize_for_evaluation_with_variables(&source, &[x.clone(), x]),
            Err(OptimizationError::DuplicateVariable {
                name: "x".to_owned()
            })
        );
        assert_eq!(
            optimize_for_evaluation(&source),
            Err(OptimizationError::DomainConditions)
        );
    }

    #[test]
    fn literal_lowering_rounds_once_across_integer_and_fraction_paths() {
        for (n, d) in [(i64::MAX, 1), (i64::MIN, 1), ((1_i64 << 53) + 1, 7), (1, 3)] {
            let literal = Expr::rational(n, d).unwrap();
            let reference = literal.as_rational().unwrap().to_f64().unwrap();
            let program = optimize_for_evaluation(&literal).unwrap();
            assert_eq!(
                program.eval_point_f64(&[]).unwrap().to_bits(),
                reference.to_bits()
            );
        }
    }
}
