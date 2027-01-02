//! Bounded acyclic equivalence classes. Integer powers become shared binary
//! chains, and each sum has at most two additional fused representatives.
//! Only earlier classes are operands, so extraction needs no saturation loop.

use super::super::ir::{ExactConstant, Op, Program};
use super::{Func, StageInput};
use num_traits::ToPrimitive;
use std::collections::HashMap;

pub(super) const INTRINSICS: [&str; 3] = ["atan2", "copysign", "sech"];

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Operation {
    Load(StageInput),
    Literal(u64),
    Add(usize, usize),
    Mul(usize, usize),
    Min(usize, usize),
    Max(usize, usize),
    Atan2(usize, usize),
    CopySign(usize, usize),
    Power(usize, usize),
    Recip(usize),
    Unary(Func, usize),
    Fma(usize, usize, usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Instruction {
    pub dst: usize,
    pub op: Operation,
}

pub(super) struct Plan {
    pub instructions: Vec<Instruction>,
    pub preheader: usize,
    pub outputs: Vec<usize>,
}

pub(super) fn extract(program: &Program, inputs: &[StageInput]) -> Result<Plan, String> {
    let mut graph = Graph::default();
    let mut classes = Vec::with_capacity(program.register_count());
    for &input in inputs {
        classes.push(graph.intern(Operation::Load(input)));
    }
    for (_, op) in program.instructions() {
        symrs_core::check_cancelled().map_err(|e| e.to_string())?;
        classes.push(graph.lower(program, op, &classes)?);
    }
    let outputs = program
        .outputs()
        .iter()
        .map(|&i| classes[i as usize])
        .collect();
    graph.select(outputs)
}

#[derive(Default)]
struct Graph {
    known: HashMap<Operation, usize>,
    nodes: Vec<Operation>,
    varying: Vec<bool>,
}

impl Graph {
    fn lower(&mut self, p: &Program, op: &Op, classes: &[usize]) -> Result<usize, String> {
        use Operation::*;
        let id = |i: u32| classes[i as usize];
        let node = match *op {
            Op::Constant(n) => Literal(p.constants()[n as usize].to_bits()),
            Op::Add(a, b) => Add(id(a), id(b)),
            Op::Mul(a, b) => Mul(id(a), id(b)),
            Op::Min(a, b) => Min(id(a), id(b)),
            Op::Max(a, b) => Max(id(a), id(b)),
            Op::Func(f, a) => Unary(f, id(a)),
            Op::Pow(a, n) => return Ok(self.power(id(a), n)),
            Op::Power(a, b, _) => Power(id(a), id(b)),
            Op::PowConst(a, n, branch) => {
                let base = id(a);
                let n = n as usize;
                if let ExactConstant::Rational(r) = &p.exact_constants[n] {
                    if r.is_integer()
                        && let Some(exp) = r.numer().to_i32()
                    {
                        return Ok(self.power(base, exp));
                    }
                    if r.denom() == &2.into()
                        && let Some(exp) = r.numer().to_i32()
                    {
                        let root = self.intern(Unary(Func::Sqrt, base));
                        return Ok(self.power(root, exp));
                    }
                }
                let exponent = self.intern(Literal(p.constants()[n].to_bits()));
                if let Some(sign) = branch.negative_sign() {
                    let abs = self.intern(Unary(Func::Abs, base));
                    let magnitude = self.intern(Power(abs, exponent));
                    if sign < 0 {
                        CopySign(magnitude, base)
                    } else {
                        return Ok(magnitude);
                    }
                } else {
                    Power(base, exponent)
                }
            }
            Op::Custom(index, ref args) => match (INTRINSICS[index as usize], args.as_slice()) {
                ("atan2", [a, b]) => Atan2(id(*a), id(*b)),
                ("copysign", [a, b]) => CopySign(id(*a), id(*b)),
                ("sech", [a]) => self.sech(id(*a)),
                _ => return Err("invalid stage intrinsic or arity".into()),
            },
            _ => return Err(format!("unsupported real stage operation {op:?}")),
        };
        Ok(self.intern(node))
    }

    // 2e^(-|x|)/(1+e^(-2|x|)) remains finite when cosh would overflow.
    fn sech(&mut self, x: usize) -> Operation {
        use Operation::*;
        let abs = self.intern(Unary(Func::Abs, x));
        let minus_one = self.intern(Literal((-1.0f64).to_bits()));
        let negative = self.intern(Mul(abs, minus_one));
        let e = self.intern(Unary(Func::Exp, negative));
        let twice = self.intern(Add(e, e));
        let square = self.intern(Mul(e, e));
        let one = self.intern(Literal(1.0f64.to_bits()));
        let denominator = self.intern(Add(one, square));
        let inverse = self.intern(Recip(denominator));
        Mul(twice, inverse)
    }

    fn power(&mut self, mut base: usize, exponent: i32) -> usize {
        if exponent < 0 {
            base = self.intern(Operation::Recip(base));
        }
        let mut n = exponent.unsigned_abs();
        let mut result = None;
        while n != 0 {
            if n & 1 == 1 {
                result = Some(match result {
                    Some(r) => self.intern(Operation::Mul(r, base)),
                    None => base,
                });
            }
            n >>= 1;
            if n != 0 {
                base = self.intern(Operation::Mul(base, base));
            }
        }
        result.unwrap_or_else(|| self.intern(Operation::Literal(1.0f64.to_bits())))
    }

    fn intern(&mut self, node: Operation) -> usize {
        use Operation::*;
        let node = match node {
            Mul(a, b) if a > b => Mul(b, a),
            Add(a, b) if a > b => Add(b, a),
            _ => node,
        };
        if let Some(&known) = self.known.get(&node) {
            return known;
        }
        let mut varying = matches!(node, Load(i) if i.stride != 0);
        node.map(|i| {
            varying |= self.varying[i];
            i
        });
        let index = self.nodes.len();
        self.nodes.push(node);
        self.varying.push(varying);
        self.known.insert(node, index);
        index
    }

    fn select(self, outputs: Vec<usize>) -> Result<Plan, String> {
        let mut uses = vec![0usize; self.nodes.len()];
        for &out in &outputs {
            uses[out] += 1;
        }
        for &op in &self.nodes {
            op.map(|i| {
                uses[i] += 1;
                i
            });
        }
        let mut live = vec![false; self.nodes.len()];
        for &out in &outputs {
            live[out] = true;
        }
        let mut selected = Vec::new();
        for (i, &node) in self.nodes.iter().enumerate().rev() {
            symrs_core::check_cancelled().map_err(|e| e.to_string())?;
            if !live[i] {
                continue;
            }
            let op = self.cheapest(i, node, &uses);
            op.map(|j| {
                live[j] = true;
                j
            });
            selected.push(Instruction { dst: i, op });
        }
        // Stable partition preserves SSA ordering within each region.
        let mut remap = vec![0; self.nodes.len()];
        let mut instructions = Vec::with_capacity(selected.len());
        let mut preheader = 0;
        for varying in [false, true] {
            for inst in selected
                .iter()
                .rev()
                .filter(|s| self.varying[s.dst] == varying)
            {
                let dst = instructions.len();
                remap[inst.dst] = dst;
                instructions.push(Instruction {
                    dst,
                    op: inst.op.map(|i| remap[i]),
                });
            }
            if !varying {
                preheader = instructions.len();
            }
        }
        Ok(Plan {
            instructions,
            preheader,
            outputs: outputs.iter().map(|&i| remap[i]).collect(),
        })
    }

    fn cheapest(&self, index: usize, op: Operation, uses: &[usize]) -> Operation {
        // Fusion saves exactly one operation iff the product dies in this
        // region. Never duplicate a shared product or undo invariant hoisting.
        if let Operation::Add(a, b) = op {
            for (product, z) in [(a, b), (b, a)] {
                if uses[product] == 1
                    && self.varying[index] == self.varying[product]
                    && let Operation::Mul(x, y) = self.nodes[product]
                {
                    return Operation::Fma(x, y, z);
                }
            }
        }
        op
    }
}

impl Operation {
    fn map(self, mut f: impl FnMut(usize) -> usize) -> Self {
        use Operation::*;
        match self {
            Load(_) | Literal(_) => self,
            Add(a, b) => Add(f(a), f(b)),
            Mul(a, b) => Mul(f(a), f(b)),
            Min(a, b) => Min(f(a), f(b)),
            Max(a, b) => Max(f(a), f(b)),
            Power(a, b) => Power(f(a), f(b)),
            Atan2(a, b) => Atan2(f(a), f(b)),
            CopySign(a, b) => CopySign(f(a), f(b)),
            Recip(a) => Recip(f(a)),
            Unary(fun, a) => Unary(fun, f(a)),
            Fma(a, b, c) => Fma(f(a), f(b), f(c)),
        }
    }
}
