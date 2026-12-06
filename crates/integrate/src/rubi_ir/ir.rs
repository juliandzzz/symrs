//! Typed, immutable arenas produced by the offline RUBI compiler.

use symrs_core::{Expr, Symbol};

pub type SlotId = u8;
pub type PatId = u32;
pub type ExprId = u32;

/// An offset and length in one of the static arenas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Span {
    start: u32,
    len: u32,
}

impl Span {
    pub const fn new(start: u32, len: u32) -> Self {
        Self { start, len }
    }

    pub(super) fn select<T>(self, arena: &[T]) -> &[T] {
        let start = self.start as usize;
        &arena[start..start + self.len as usize]
    }

    #[cfg(test)]
    pub(super) const fn start(self) -> u32 {
        self.start
    }

    #[cfg(test)]
    pub(super) const fn len(self) -> u32 {
        self.len
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PatNode {
    Var(SlotId),
    Blank(Option<SlotId>, BlankKind),
    IntegrationVar,
    OptVar {
        slot: SlotId,
        default_op: DefaultOp,
    },
    Optional(PatId, DefaultOp),
    Int(i64),
    Rat(i64, i64),
    Sym(&'static str),
    Add(Span),
    Mul(Span),
    /// Evaluate with current bindings, then compare structurally.
    Value(ExprId),
    Pow(PatId, PatId),
    Call(&'static str, Span),
    CallSlot(SlotId, Span),
    Alternatives(Span),
    PatternTest(PatId, PredId),
    Condition(PatId, ExprId),
    Capture(SlotId, PatId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlankKind {
    Any,
    Integer,
    Rational,
    Real,
    Symbol,
    Head(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DefaultOp {
    Add,
    Mul,
    Pow,
    Explicit(ExprId),
}

/// A host builtin registered by its exact upstream name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BuiltinId(&'static str);

impl BuiltinId {
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    pub const fn name(self) -> &'static str {
        self.0
    }
}

/// A host predicate registered by its exact upstream name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PredId(&'static str);

impl PredId {
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    pub const fn name(self) -> &'static str {
        self.0
    }
}

/// Each expression program leaves one result on its local operand stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    PushSlot(SlotId),
    PushVar,
    PushInt(i64),
    PushRat(i64, i64),
    PushSym(&'static str),
    Add(u8),
    Mul(u8),
    Pow,
    Call(&'static str, u8),
    CallValue(u8),
    Builtin(BuiltinId, u8),
    Pred(PredId, u8),
    And(ExprId, ExprId),
    Or(ExprId, ExprId),
    Not,
    IfElse(ExprId, ExprId),
    /// Define a local name without pushing a result.
    FreshSymbol(SlotId),
    MatchQ(PatId),
    FiniteSum {
        var_slot: SlotId,
        lower: ExprId,
        upper: ExprId,
        body: ExprId,
    },
    Eval(ExprId),
    BindLocal(SlotId),
    Drop,
    Dist(u8),
    Subst,
    RecurseInt,
    Unintegrable,
    Reject,
}

pub type GuardOp = Op;
pub type RhsOp = Op;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Any,
    Atom,
    Add,
    Mul,
    Call,
    Pow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExponentClass {
    Any,
    NegativeInt,
    PositiveInt,
    HalfInt,
    Rational,
    Symbolic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DispatchKey {
    shape: Shape,
    exponent: ExponentClass,
    heads: u64,
}

impl DispatchKey {
    pub const fn new(shape: Shape, exponent: ExponentClass, heads: u64) -> Self {
        Self {
            shape,
            exponent,
            heads,
        }
    }

    pub const fn admits(self, shape: Shape, exponent: ExponentClass, heads: u64) -> bool {
        let shape_matches = matches!(self.shape, Shape::Any) || self.shape as u8 == shape as u8;
        let exponent_matches = !matches!(self.shape, Shape::Pow)
            || matches!(self.exponent, ExponentClass::Any)
            || self.exponent as u8 == exponent as u8;
        shape_matches && exponent_matches && self.accepts_heads(heads)
    }

    pub(super) const fn accepts_heads(self, heads: u64) -> bool {
        self.heads & heads == self.heads
    }

    #[cfg(test)]
    pub(super) const fn parts(self) -> (Shape, ExponentClass, u64) {
        (self.shape, self.exponent, self.heads)
    }
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct RawTableParts {
    pub rules: &'static [CompiledRubiRule],
    pub patterns: &'static [PatNode],
    pub edges: &'static [PatId],
    pub programs: &'static [Span],
    pub dictionary: &'static [Op],
    pub indices: &'static [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompiledRubiRule {
    pub id: &'static str,
    pub chapter: u8,
    pub section: &'static str,
    pub order: u32,
    pub key: DispatchKey,
    pub pat_root: PatId,
    pub guard: Option<ExprId>,
    pub rhs: ExprId,
}

/// Static typed code and metadata. The offline compiler guarantees valid arena
/// indices and arranges the rules in the intended precedence order.
#[derive(Debug)]
pub struct RubiRuleTable {
    rules: &'static [CompiledRubiRule],
    patterns: &'static [PatNode],
    edges: &'static [PatId],
    programs: &'static [Span],
    code: Bytecode,
}

impl RubiRuleTable {
    pub const fn new(
        rules: &'static [CompiledRubiRule],
        patterns: &'static [PatNode],
        edges: &'static [PatId],
        programs: &'static [Span],
        ops: &'static [Op],
    ) -> Self {
        Self {
            rules,
            patterns,
            edges,
            programs,
            code: Bytecode::Direct(ops),
        }
    }

    pub(super) const fn indexed(
        rules: &'static [CompiledRubiRule],
        patterns: &'static [PatNode],
        edges: &'static [PatId],
        programs: &'static [Span],
        dictionary: &'static [Op],
        indices: &'static [u8],
    ) -> Self {
        assert!(indices.len().is_multiple_of(2));
        Self {
            rules,
            patterns,
            edges,
            programs,
            code: Bytecode::Indexed {
                dictionary,
                indices,
            },
        }
    }

    pub const fn rules(&self) -> &'static [CompiledRubiRule] {
        self.rules
    }

    #[cfg(test)]
    pub(super) fn raw_parts(&self) -> RawTableParts {
        let (dictionary, indices) = match self.code {
            Bytecode::Indexed {
                dictionary,
                indices,
            } => (dictionary, indices),
            Bytecode::Direct(ops) => (ops, &[][..]),
        };
        RawTableParts {
            rules: self.rules,
            patterns: self.patterns,
            edges: self.edges,
            programs: self.programs,
            dictionary,
            indices,
        }
    }

    pub fn pattern(&self, id: PatId) -> PatNode {
        self.patterns[id as usize]
    }

    pub fn children(&self, edges: Span) -> &'static [PatId] {
        edges.select(self.edges)
    }

    pub fn program(&self, id: ExprId) -> ProgramOps {
        let span = self.programs[id as usize];
        ProgramOps(match self.code {
            Bytecode::Direct(ops) => Bytecode::Direct(span.select(ops)),
            Bytecode::Indexed {
                dictionary,
                indices,
            } => Bytecode::Indexed {
                dictionary,
                indices: Span::new(2 * span.start, 2 * span.len).select(indices),
            },
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Bytecode {
    Direct(&'static [Op]),
    Indexed {
        dictionary: &'static [Op],
        indices: &'static [u8],
    },
}

pub struct ProgramOps(Bytecode);

impl Iterator for ProgramOps {
    type Item = Op;

    fn next(&mut self) -> Option<Op> {
        match &mut self.0 {
            Bytecode::Direct(ops) => {
                let (op, rest) = ops.split_first()?;
                *ops = rest;
                Some(*op)
            }
            Bytecode::Indexed {
                dictionary,
                indices,
            } => {
                let (encoded, rest) = indices.split_first_chunk()?;
                *indices = rest;
                Some(dictionary[usize::from(u16::from_le_bytes(*encoded))])
            }
        }
    }
}

pub trait RubiHost {
    fn eval_builtin(&self, id: BuiltinId, args: &[Expr], var: &Symbol) -> Option<Expr>;
    fn eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> bool;
    fn recurse_integrate(&mut self, integrand: &Expr, var: &Symbol) -> Option<Expr>;

    fn recurse_integrate_hidden(&mut self, integrand: &Expr, var: &Symbol) -> Option<Expr> {
        self.recurse_integrate(integrand, var)
    }

    fn integrate_sum(&mut self, args: &[Expr], var: &Symbol) -> Option<Expr> {
        self.eval_builtin(BuiltinId::new("IntSum"), args, var)
    }

    /// A host with tri-state predicates should return `None` for an unsupported
    /// or undecidable test so that a negated test also rejects the candidate.
    fn try_eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> Option<bool> {
        Some(self.eval_pred(id, args, var))
    }
}

#[derive(Clone, Default)]
pub(super) struct Bindings(Vec<Option<Expr>>);

impl Bindings {
    pub(super) fn get(&self, slot: SlotId) -> Option<&Expr> {
        self.0.get(usize::from(slot)).and_then(Option::as_ref)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = (SlotId, &Expr)> {
        self.0
            .iter()
            .zip(0..=SlotId::MAX)
            .filter_map(|(value, slot)| Some((slot, value.as_ref()?)))
    }

    pub(super) fn trace_bindings(&self) -> symrs_core::pattern::Bindings {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(slot, value)| Some((slot.to_string(), value.as_ref()?.clone())))
            .collect()
    }

    pub(super) fn replace(&mut self, slot: SlotId, value: Option<Expr>) -> Option<Expr> {
        let i = usize::from(slot);
        if i >= self.0.len() {
            self.0.resize_with(i + 1, || None);
        }
        std::mem::replace(&mut self.0[i], value)
    }
}

pub(super) fn canonical_head(name: &str) -> &str {
    match name {
        "Exp" => "exp",
        "Log" => "log",
        "Sin" => "sin",
        "Cos" => "cos",
        "Tan" => "tan",
        "Cot" => "cot",
        "Sec" => "sec",
        "Csc" => "csc",
        "Sinh" => "sinh",
        "Cosh" => "cosh",
        "Tanh" => "tanh",
        "Coth" => "coth",
        "Sech" => "sech",
        "Csch" => "csch",
        "arcsin" => "ArcSin",
        "arccos" => "ArcCos",
        "arctan" => "ArcTan",
        "arcsec" => "ArcSec",
        "arccsc" => "ArcCsc",
        "arccot" => "ArcCot",
        "arcsinh" => "ArcSinh",
        "arccosh" => "ArcCosh",
        "arctanh" => "ArcTanh",
        "arccoth" => "ArcCoth",
        "arcsech" => "ArcSech",
        "arccsch" => "ArcCsch",
        "erf" => "Erf",
        "gamma" => "Gamma",
        "erfi" => "Erfi",
        "erfc" => "Erfc",
        "fresnels" => "FresnelS",
        "fresnelc" => "FresnelC",
        "product_log" | "productlog" => "ProductLog",
        "exp_integral_e" | "expintegrale" => "ExpIntegralE",
        "expintegralei" | "Ei" => "ExpIntegralEi",
        "sinintegral" | "Si" => "SinIntegral",
        "cosintegral" | "Ci" => "CosIntegral",
        "sinhintegral" | "Shi" => "SinhIntegral",
        "coshintegral" | "Chi" => "CoshIntegral",
        "poly_log" | "polylog" => "PolyLog",
        "polygamma" => "PolyGamma",
        "log_gamma" | "loggamma" => "LogGamma",
        "zeta" => "Zeta",
        "symrs::math::EllipticFParameter" => "EllipticF",
        "symrs::math::EllipticEParameter" => "EllipticE",
        "symrs::math::EllipticPiParameter" => "EllipticPi",
        _ => name,
    }
}

#[cfg(test)]
mod tests {
    use super::{Op, RubiRuleTable, Span};

    #[test]
    fn indexed_programs_decode_little_endian_and_respect_spans() {
        static DICTIONARY: [Op; 257] = {
            let mut entries = [Op::Reject; 257];
            entries[1] = Op::PushInt(1);
            entries[256] = Op::PushInt(256);
            entries
        };
        static PROGRAMS: [Span; 2] = [Span::new(0, 1), Span::new(1, 2)];
        static INDEXED: RubiRuleTable =
            RubiRuleTable::indexed(&[], &[], &[], &PROGRAMS, &DICTIONARY, &[1, 0, 0, 1, 1, 0]);
        static DIRECT: RubiRuleTable = RubiRuleTable::new(
            &[],
            &[],
            &[],
            &PROGRAMS,
            &[Op::PushInt(1), Op::PushInt(256), Op::PushInt(1)],
        );

        for id in 0..2 {
            assert!(INDEXED.program(id).eq(DIRECT.program(id)));
        }
    }
}
