//! Typed noncommutative polynomial reduction and cyclic scalar trace forms.

// MatrixExpr ordering depends only on immutable DAG contents, not scalar caches.
#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs::{Expr, Symbol};
use symrs_algebra::ideal::noncommutative::{
    NcGroebnerBasis, NcMonomialOrder, NcPolynomial, NcWord,
};

use super::super::{MatrixCalcError, MatrixExpr, Op, Shape};

/// An equality assumption between two matrices of the same symbolic shape.
#[derive(Clone, Debug)]
pub struct MatrixRelation {
    lhs: MatrixExpr,
    rhs: MatrixExpr,
}

impl MatrixRelation {
    pub fn new(lhs: MatrixExpr, rhs: MatrixExpr) -> Result<Self, MatrixCalcError> {
        lhs.same_shape(&rhs)?;
        Ok(Self { lhs, rhs })
    }

    pub fn sides(&self) -> (&MatrixExpr, &MatrixExpr) {
        (&self.lhs, &self.rhs)
    }
}

/// Expand rational matrix sums and products using a typed two-sided Gröbner basis.
/// Cyclic trace reduction modulo relations is sound but not complete.
pub fn simplify_matrix(
    expression: &MatrixExpr,
    relations: &[MatrixRelation],
) -> Result<MatrixExpr, MatrixCalcError> {
    let nodes = expression.postorder();
    let value = normalize(&expand_blocks(&nodes), &expand_relations(relations))?;
    Ok(value.restrict_to_primal_domain(&nodes))
}

/// Prove equality on the common domain; false does not refute equality.
pub fn matrices_equivalent(
    left: &MatrixExpr,
    right: &MatrixExpr,
    relations: &[MatrixRelation],
) -> Result<bool, MatrixCalcError> {
    is_zero(&left.minus(right)?, relations)
}

pub(crate) fn trace_polynomial_is_zero(expr: &MatrixExpr) -> Result<bool, MatrixCalcError> {
    if expr.shape() != &Shape::scalar() || !is_trace_polynomial(expr) {
        return Err(MatrixCalcError::NotMatrixPolynomial);
    }
    is_zero(expr, &[])
}

fn is_zero(expr: &MatrixExpr, relations: &[MatrixRelation]) -> Result<bool, MatrixCalcError> {
    let value = normalize(
        &expand_blocks(&expr.postorder()),
        &expand_relations(relations),
    )?;
    Ok(is_zero_literal(&value))
}

fn normalize(
    expr: &MatrixExpr,
    relations: &[MatrixRelation],
) -> Result<MatrixExpr, MatrixCalcError> {
    let Op::Block(rows) = expr.op() else {
        return Normalizer::compile(expr, relations)?.normalize(expr);
    };
    let rows = rows
        .iter()
        .map(|row| row.iter().map(|cell| normalize(cell, relations)).collect())
        .collect::<Result<Vec<Vec<_>>, _>>()?;
    if rows.iter().flatten().all(is_zero_literal) {
        return Ok(MatrixExpr::zero(expr.shape()));
    }
    Ok(block(rows))
}

fn expand_relations(relations: &[MatrixRelation]) -> Vec<MatrixRelation> {
    let mut expanded = Vec::with_capacity(relations.len());
    for relation in relations {
        let lhs = expand_blocks(&relation.lhs.postorder());
        let rhs = expand_blocks(&relation.rhs.postorder());
        push_relation(lhs, rhs, &mut expanded);
    }
    expanded
}

fn push_relation(lhs: MatrixExpr, rhs: MatrixExpr, relations: &mut Vec<MatrixRelation>) {
    if let (Op::Block(a), Op::Block(b)) = (lhs.op(), rhs.op())
        && same_partition(a, b)
    {
        for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
            push_relation(x.clone(), y.clone(), relations);
        }
    }
    relations.push(MatrixRelation { lhs, rhs });
}

fn expand_blocks(nodes: &[MatrixExpr]) -> MatrixExpr {
    let root = nodes.last().expect("postorder includes the root");
    if !nodes.iter().any(|node| matches!(node.op(), Op::Block(_))) {
        return root.clone();
    }
    let mut expanded: HashMap<_, MatrixExpr> = HashMap::with_capacity(nodes.len());
    for node in nodes {
        let child = |x: &MatrixExpr| expanded[&x.id()].clone();
        let rebuild = |op| MatrixExpr::node(node.shape().clone(), op);
        let value = match node.op() {
            Op::Block(rows) => block(
                rows.iter()
                    .map(|row| row.iter().map(child).collect())
                    .collect(),
            ),
            Op::Restricted { value, .. } => child(value),
            Op::Transpose(x) => transpose(&child(x)),
            Op::Scale(c, x) => scale(c, &child(x)),
            Op::Add(a, b) => add(child(a), child(b)),
            Op::Matmul(a, b) => matmul(&child(a), &child(b)),
            Op::MatrixPower(x, p) => block_power(child(x), p),
            Op::BlockSlice {
                source,
                layout,
                row,
                col,
            } => child(source).block_slice(layout, *row, *col),
            Op::Hadamard(a, b) => rebuild(Op::Hadamard(child(a), child(b))),
            Op::Tensor(map, a, b) => rebuild(Op::Tensor(map.clone(), child(a), child(b))),
            Op::Inverse(x) => rebuild(Op::Inverse(child(x))),
            Op::Sylvester(a, b) => rebuild(Op::Sylvester(child(a), child(b))),
            Op::Trace(x) => rebuild(Op::Trace(child(x))),
            Op::LogDet(x) => rebuild(Op::LogDet(child(x))),
            Op::Softmax(x) => rebuild(Op::Softmax(child(x))),
            Op::Map(map, x) => rebuild(Op::Map(map.clone(), child(x))),
            Op::Reindex(order, x) => rebuild(Op::Reindex(order.clone(), child(x))),
            Op::Variable(_)
            | Op::AttributedVariable(..)
            | Op::Fill(_)
            | Op::Extent(_)
            | Op::Identity => node.clone(),
        };
        expanded.insert(node.id(), value);
    }
    expanded.remove(&root.id()).expect("expanded root")
}

fn block(mut rows: Vec<Vec<MatrixExpr>>) -> MatrixExpr {
    if rows.len() == 1 && rows[0].len() == 1 {
        return rows.remove(0).remove(0);
    }
    MatrixExpr::block(rows).expect("block expansion preserves partitions")
}

fn transpose(expr: &MatrixExpr) -> MatrixExpr {
    let Op::Block(rows) = expr.op() else {
        return expr.transpose();
    };
    block(
        (0..rows[0].len())
            .map(|j| rows.iter().map(|row| transpose(&row[j])).collect())
            .collect(),
    )
}

fn scale(c: &Expr, expr: &MatrixExpr) -> MatrixExpr {
    if is_zero_literal(expr) {
        return expr.clone();
    }
    let Op::Block(rows) = expr.op() else {
        return expr.scale(c.clone());
    };
    block(
        rows.iter()
            .map(|row| row.iter().map(|x| scale(c, x)).collect())
            .collect(),
    )
}

fn add(left: MatrixExpr, right: MatrixExpr) -> MatrixExpr {
    if is_zero_literal(&left) {
        return right;
    }
    if is_zero_literal(&right) {
        return left;
    }
    if let (Op::Block(a), Op::Block(b)) = (left.op(), right.op())
        && same_partition(a, b)
    {
        return block(
            a.iter()
                .zip(b)
                .map(|(ra, rb)| {
                    ra.iter()
                        .zip(rb)
                        .map(|(x, y)| add(x.clone(), y.clone()))
                        .collect()
                })
                .collect(),
        );
    }
    left.add_unchecked(&right)
}

fn matmul(left: &MatrixExpr, right: &MatrixExpr) -> MatrixExpr {
    if let (Op::Block(a), Op::Block(b)) = (left.op(), right.op())
        && matching_inner_partition(a, b)
    {
        return block(
            a.iter()
                .map(|row| {
                    (0..b[0].len())
                        .map(|j| {
                            row.iter()
                                .zip(b)
                                .map(|(x, bs)| matmul(x, &bs[j]))
                                .reduce(add)
                                .expect("nonempty inner partition")
                        })
                        .collect()
                })
                .collect(),
        );
    }
    left.mul_unchecked(right)
}

fn block_power(base: MatrixExpr, exponent: &Expr) -> MatrixExpr {
    if let Op::Block(rows) = base.op()
        && let Some(n) = integer_power(exponent)
    {
        match n {
            0 => return MatrixExpr::identity(base.shape().rows.clone()),
            1 => return base,
            // Limit the number of summands per cell in the expanded power.
            _ if matching_inner_partition(rows, rows)
                && rows.len().saturating_pow((n - 1) as u32) <= 256 =>
            {
                return (1..n).fold(base.clone(), |acc, _| matmul(&acc, &base));
            }
            _ => {}
        }
    }
    MatrixExpr::node(
        base.shape().clone(),
        Op::MatrixPower(base, exponent.clone()),
    )
}

fn same_partition(a: &[Vec<MatrixExpr>], b: &[Vec<MatrixExpr>]) -> bool {
    a.len() == b.len()
        && a[0].len() == b[0].len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x[0].shape().rows == y[0].shape().rows)
        && a[0]
            .iter()
            .zip(&b[0])
            .all(|(x, y)| x.shape().cols == y.shape().cols)
}

fn matching_inner_partition(a: &[Vec<MatrixExpr>], b: &[Vec<MatrixExpr>]) -> bool {
    a[0].iter()
        .map(|x| &x.shape().cols)
        .eq(b.iter().map(|row| &row[0].shape().rows))
}

fn is_zero_literal(expr: &MatrixExpr) -> bool {
    matches!(expr.op(), Op::Fill(x) if x.is_zero())
}

struct Normalizer {
    letters: BTreeMap<MatrixExpr, Symbol>,
    atoms: BTreeMap<Symbol, MatrixExpr>,
    basis: NcGroebnerBasis,
}

impl Normalizer {
    fn compile(expr: &MatrixExpr, relations: &[MatrixRelation]) -> Result<Self, MatrixCalcError> {
        let mut collection = AtomSet::default();
        collection.visit(expr);
        let mut equalities = Vec::new();
        for relation in relations {
            let (left, right) = relation.sides();
            for equation in [
                (left.clone(), right.clone()),
                (
                    expand_blocks(&left.transpose().postorder()),
                    expand_blocks(&right.transpose().postorder()),
                ),
            ] {
                collection.visit(&equation.0);
                collection.visit(&equation.1);
                equalities.push(equation);
            }
        }
        for expression in collection.atoms.clone() {
            for (left, right) in intrinsic_relations(&expression) {
                collection.visit(&left);
                collection.visit(&right);
                equalities.push((left, right));
            }
        }
        let encoder = Encoder::new(collection.atoms);
        let mut generators = encoder.units();
        for (lhs, rhs) in equalities {
            if contains_trace(&lhs) || contains_trace(&rhs) {
                return Err(MatrixCalcError::NotMatrixPolynomial);
            }
            generators.push(&encoder.polynomial(&lhs)? - &encoder.polynomial(&rhs)?);
        }
        let basis = NcGroebnerBasis::compute(generators, NcMonomialOrder::DegreeLex)?;
        let Encoder { letters, atoms } = encoder;
        Ok(Self {
            letters,
            atoms,
            basis,
        })
    }

    fn normalize(&self, expr: &MatrixExpr) -> Result<MatrixExpr, MatrixCalcError> {
        let mut output = BTreeMap::<MatrixExpr, BigRational>::new();
        self.sum(expr, &BigRational::one(), &mut output)?;
        Ok(output
            .into_iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(value, c)| {
                if value.shape() == &Shape::scalar() && matches!(value.op(), Op::Identity) {
                    MatrixExpr::fill(Shape::scalar(), rational(c))
                } else {
                    value.scale(rational(c))
                }
            })
            .reduce(|a, b| a.add_unchecked(&b))
            .unwrap_or_else(|| MatrixExpr::zero(expr.shape())))
    }

    fn sum(
        &self,
        expr: &MatrixExpr,
        coefficient: &BigRational,
        output: &mut BTreeMap<MatrixExpr, BigRational>,
    ) -> Result<(), MatrixCalcError> {
        match expr.op() {
            Op::Restricted { value, .. } => self.sum(value, coefficient, output),
            Op::Add(a, b) => {
                self.sum(a, coefficient, output)?;
                self.sum(b, coefficient, output)
            }
            Op::Scale(c, x) if c.as_rational().is_some() => self.sum(
                x,
                &(coefficient * c.as_rational().expect("rational scale")),
                output,
            ),
            Op::Trace(x) => {
                let raw = encode(x, &self.letters)?;
                for (word, c) in self.trace_normal_form(&raw)?.terms() {
                    let product = self.decode(word);
                    let value = if matches!(product.op(), Op::Identity) {
                        if product.shape() == &Shape::scalar() {
                            product
                        } else {
                            MatrixExpr::extent(product.shape().rows.clone())
                        }
                    } else if product.shape() == &Shape::scalar() {
                        product
                    } else {
                        MatrixExpr::node(Shape::scalar(), Op::Trace(product))
                    };
                    *output.entry(value).or_default() += coefficient * c;
                }
                Ok(())
            }
            _ => {
                for (word, c) in self
                    .basis
                    .normal_form(&encode(expr, &self.letters)?)?
                    .terms()
                {
                    *output.entry(self.decode(word)).or_default() += coefficient * c;
                }
                Ok(())
            }
        }
    }

    fn trace_normal_form(
        &self,
        polynomial: &NcPolynomial,
    ) -> Result<NcPolynomial, MatrixCalcError> {
        let mut result = NcPolynomial::zero();
        for (word, coefficient) in polynomial.terms() {
            result += &self
                .reduce_cycle(&self.canonical_cycle(word))?
                .scale(coefficient);
        }
        Ok(result)
    }

    fn reduce_cycle(&self, word: &NcWord) -> Result<NcPolynomial, MatrixCalcError> {
        let mut best = None;
        for rotated in self.rotations(word) {
            let reduced = self
                .basis
                .normal_form(&NcPolynomial::monomial(rotated, BigRational::one()))?;
            let reduced = NcPolynomial::from_terms(
                reduced
                    .terms()
                    .map(|(w, c)| (self.canonical_cycle(w), c.clone())),
            );
            if reduced.terms().all(|(term, _)| term < word)
                && best.as_ref().is_none_or(|current: &NcPolynomial| {
                    reduced.terms().rev().cmp(current.terms().rev()).is_lt()
                })
            {
                best = Some(reduced);
            }
        }
        let Some(reduction) = best else {
            return Ok(NcPolynomial::monomial(word.clone(), BigRational::one()));
        };
        self.trace_normal_form(&reduction)
    }

    fn canonical_cycle(&self, word: &NcWord) -> NcWord {
        self.rotations(word)
            .into_iter()
            .min()
            .expect("typed words are nonempty")
    }

    fn rotations(&self, word: &NcWord) -> Vec<NcWord> {
        let forward = word.letters();
        let reverse = forward
            .iter()
            .rev()
            .map(|letter| self.letters[&self.atoms[letter].transpose()].clone())
            .collect::<Vec<_>>();
        [forward, reverse.as_slice()]
            .into_iter()
            .flat_map(|letters| {
                (0..letters.len()).map(move |start| {
                    NcWord::new(letters[start..].iter().chain(&letters[..start]).cloned())
                })
            })
            .collect()
    }

    fn decode(&self, word: &NcWord) -> MatrixExpr {
        word.letters()
            .iter()
            .map(|name| self.atoms[name].clone())
            .reduce(|a, b| a.mul_unchecked(&b))
            .expect("typed words are nonempty")
    }
}

#[derive(Default)]
struct AtomSet {
    atoms: BTreeSet<MatrixExpr>,
    seen: BTreeSet<MatrixExpr>,
}

impl AtomSet {
    fn visit(&mut self, expr: &MatrixExpr) {
        if !self.seen.insert(expr.clone()) {
            return;
        }
        match expr.op() {
            Op::Add(a, b) | Op::Matmul(a, b) => {
                self.visit(a);
                self.visit(b);
            }
            Op::Restricted { value: x, .. } => self.visit(x),
            Op::Trace(x) => {
                self.atoms.insert(expr.clone());
                self.identity(&expr.shape().rows);
                self.visit(x);
            }
            Op::Scale(c, x) if c.as_rational().is_some() => self.visit(x),
            Op::MatrixPower(x, p) if integer_power(p).is_some() => {
                self.visit(x);
                self.identity(&x.shape().rows);
            }
            Op::Fill(c) if c.is_zero() => {}
            Op::Fill(c) if expr.shape() == &Shape::scalar() && c.as_rational().is_some() => {
                self.identity(&expr.shape().rows)
            }
            _ => {
                self.atoms.insert(expr.clone());
                self.atoms.insert(expr.transpose());
                self.identity(&expr.shape().rows);
                self.identity(&expr.shape().cols);
                if let Op::MatrixPower(base, _) = expr.op() {
                    self.visit(base);
                }
            }
        }
    }

    fn identity(&mut self, dimension: &super::super::Dimension) {
        self.atoms.insert(MatrixExpr::identity(dimension.clone()));
    }
}

struct Encoder {
    letters: BTreeMap<MatrixExpr, Symbol>,
    atoms: BTreeMap<Symbol, MatrixExpr>,
}

impl Encoder {
    fn new(atoms: BTreeSet<MatrixExpr>) -> Self {
        let mut ordered = atoms.into_iter().collect::<Vec<_>>();
        ordered.sort_by_key(|atom| (matches!(atom.op(), Op::MatrixPower(_, _)), atom.clone()));
        let letters = ordered
            .into_iter()
            .enumerate()
            .map(|(i, atom)| (atom, Symbol::new(format!("a{i:016x}"))))
            .collect::<BTreeMap<_, _>>();
        let atoms = letters
            .iter()
            .map(|(atom, letter)| (letter.clone(), atom.clone()))
            .collect();
        Self { letters, atoms }
    }

    fn units(&self) -> Vec<NcPolynomial> {
        self.letters
            .iter()
            .flat_map(|(atom, letter)| {
                let left = self.letters[&MatrixExpr::identity(atom.shape().rows.clone())].clone();
                let right = self.letters[&MatrixExpr::identity(atom.shape().cols.clone())].clone();
                let v = NcWord::new([letter.clone()]);
                [
                    NcWord::new([left, letter.clone()]),
                    NcWord::new([letter.clone(), right]),
                ]
                .map(|w| {
                    NcPolynomial::from_terms([
                        (w, BigRational::one()),
                        (v.clone(), -BigRational::one()),
                    ])
                })
            })
            .collect()
    }

    fn polynomial(&self, expression: &MatrixExpr) -> Result<NcPolynomial, MatrixCalcError> {
        encode(expression, &self.letters)
    }
}

fn encode(
    expr: &MatrixExpr,
    letters: &BTreeMap<MatrixExpr, Symbol>,
) -> Result<NcPolynomial, MatrixCalcError> {
    let visit = |x| encode(x, letters);
    let atom = |x: &MatrixExpr, c| NcPolynomial::monomial(NcWord::new([letters[x].clone()]), c);
    Ok(match expr.op() {
        Op::Add(a, b) => &visit(a)? + &visit(b)?,
        Op::Matmul(a, b) => product(&visit(a)?, &visit(b)?)?,
        Op::Restricted { value, .. } => visit(value)?,
        Op::Scale(c, x) if c.as_rational().is_some() => {
            visit(x)?.scale(c.as_rational().expect("rational scale"))
        }
        Op::MatrixPower(x, p) if integer_power(p).is_some() => {
            let id = atom(
                &MatrixExpr::identity(x.shape().rows.clone()),
                BigRational::one(),
            );
            let n = integer_power(p).expect("nonnegative bounded integer");
            let base = visit(x)?;
            (0..n).try_fold(id, |acc, _| product(&acc, &base))?
        }
        Op::Fill(c) if c.is_zero() => NcPolynomial::zero(),
        Op::Fill(c) if expr.shape() == &Shape::scalar() && c.as_rational().is_some() => atom(
            &MatrixExpr::identity(expr.shape().rows.clone()),
            c.as_rational().expect("rational coefficient").clone(),
        ),
        _ => atom(expr, BigRational::one()),
    })
}

fn product(a: &NcPolynomial, b: &NcPolynomial) -> Result<NcPolynomial, MatrixCalcError> {
    if a.term_count().saturating_mul(b.term_count()) > 16_384 {
        return Err(MatrixCalcError::MatrixExpansionLimit);
    }
    Ok(a * b)
}

fn intrinsic_relations(expression: &MatrixExpr) -> Vec<(MatrixExpr, MatrixExpr)> {
    match expression.op() {
        Op::AttributedVariable(_, attrs) => {
            let mut relations = Vec::new();
            let x = expression;
            if attrs.is_projector() {
                relations.push((x.mul_unchecked(x), x.clone()));
            }
            if attrs.is_orthonormal() {
                let xt = x.transpose();
                relations.push((
                    xt.mul_unchecked(x),
                    MatrixExpr::identity(x.shape().cols.clone()),
                ));
                if x.shape().rows == x.shape().cols {
                    relations.push((
                        x.mul_unchecked(&xt),
                        MatrixExpr::identity(x.shape().rows.clone()),
                    ));
                }
            }
            relations
        }
        Op::MatrixPower(x, p)
            if p.as_rational()
                .is_some_and(|p| p.numer() == &1.into() && p.denom() == &2.into())
                && x.spectral_psd() =>
        {
            vec![(expression.mul_unchecked(expression), x.clone())]
        }
        _ => Vec::new(),
    }
}

fn integer_power(p: &Expr) -> Option<usize> {
    let p = p.as_rational()?;
    p.is_integer()
        .then(|| p.numer().to_usize())
        .flatten()
        .filter(|&n| n <= 63)
}

fn rational(c: BigRational) -> Expr {
    Expr::from_rational(c).expect("canonical exact coefficient")
}

fn contains_trace(expr: &MatrixExpr) -> bool {
    expr.postorder()
        .iter()
        .any(|e| matches!(e.op(), Op::Trace(_)))
}

fn is_trace_polynomial(expr: &MatrixExpr) -> bool {
    match expr.op() {
        Op::Add(a, b) => is_trace_polynomial(a) && is_trace_polynomial(b),
        Op::Scale(c, x) => c.as_rational().is_some() && is_trace_polynomial(x),
        Op::Trace(x) => is_matrix_polynomial(x),
        Op::Fill(c) => c.as_rational().is_some(),
        _ => false,
    }
}

fn is_matrix_polynomial(expr: &MatrixExpr) -> bool {
    match expr.op() {
        Op::Identity | Op::Variable(_) | Op::AttributedVariable(_, _) => true,
        Op::Transpose(x) => is_matrix_polynomial(x),
        Op::Fill(c) => c.as_rational().is_some(),
        Op::Scale(c, x) => c.as_rational().is_some() && is_matrix_polynomial(x),
        Op::Add(a, b) | Op::Matmul(a, b) => is_matrix_polynomial(a) && is_matrix_polynomial(b),
        Op::MatrixPower(x, p) => integer_power(p).is_some() && is_matrix_polynomial(x),
        _ => false,
    }
}
