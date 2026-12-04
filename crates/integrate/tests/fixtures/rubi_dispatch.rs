use symrs_core::{ExactConstant, Expr};
use symrs_integrate::rubi_ir::{
    dispatch::{HEAD_BUCKETS, RubiDecisionTree, SHAPE_COUNT},
    ir::{CompiledRubiRule, DispatchKey, ExponentClass, RubiRuleTable, Shape, Span},
};

pub(super) fn probes() -> [(Expr, Shape, ExponentClass, u64); 12] {
    let x = Expr::symbol("x");
    let cos = Expr::apply("cos", [x.clone()]);
    [
        (x.clone(), Shape::Atom, ExponentClass::Any, 0),
        (
            Expr::add([Expr::integer(2), x.clone()]),
            Shape::Add,
            ExponentClass::Any,
            0,
        ),
        (
            Expr::mul([Expr::integer(2), x.clone()]),
            Shape::Mul,
            ExponentClass::Any,
            0,
        ),
        (
            Expr::pow(x.clone(), 3).unwrap(),
            Shape::Pow,
            ExponentClass::PositiveInt,
            0,
        ),
        (
            Expr::pow(x.clone(), -3).unwrap(),
            Shape::Pow,
            ExponentClass::NegativeInt,
            0,
        ),
        (
            Expr::pow_rational(
                x.clone(),
                num_rational::BigRational::new(1.into(), 2.into()),
            )
            .unwrap(),
            Shape::Pow,
            ExponentClass::HalfInt,
            0,
        ),
        (
            Expr::pow_rational(
                x.clone(),
                num_rational::BigRational::new(1.into(), 3.into()),
            )
            .unwrap(),
            Shape::Pow,
            ExponentClass::Rational,
            0,
        ),
        (
            Expr::apply("real_power", [x.clone(), x.clone()]),
            Shape::Pow,
            ExponentClass::Symbolic,
            0,
        ),
        (
            Expr::apply("exp", [x.clone()]),
            Shape::Pow,
            ExponentClass::Symbolic,
            EXP,
        ),
        (
            Expr::apply(
                "Power",
                [Expr::exact_constant(ExactConstant::EulerNumber), x.clone()],
            ),
            Shape::Pow,
            ExponentClass::Symbolic,
            EXP,
        ),
        (
            Expr::apply("Sin", [x]),
            Shape::Call,
            ExponentClass::Any,
            SIN,
        ),
        (
            Expr::apply("sin", [cos]),
            Shape::Call,
            ExponentClass::Any,
            SIN | COS,
        ),
    ]
}

const COS: u64 = 1 << 0;
const ERF: u64 = 1 << 1;
const EXP: u64 = 1 << 2;
const LOG: u64 = 1 << 3;
const SIN: u64 = 1 << 4;
const SINH: u64 = 1 << 5;
const HEADS: &[&str] = &["cos", "erf", "exp", "log", "sin", "sinh"];
pub(super) const RULE_COUNT: usize = 8192;
pub(super) static SCALE_RULES: [CompiledRubiRule; RULE_COUNT] = SCALE.0;
static SCALE_LAYOUT: Layout<{ RULE_COUNT * 2 }> = build_layout(&SCALE.0, &SCALE.1);
static SCALE_TABLE: RubiRuleTable = RubiRuleTable::new(&SCALE_RULES, &[], &[], &[], &[]);
pub(super) static SCALE_TREE: RubiDecisionTree = RubiDecisionTree::new(
    &SCALE_TABLE,
    HEADS,
    &SCALE_LAYOUT.spans,
    &SCALE_LAYOUT.postings,
);

static SCALE: ([CompiledRubiRule; RULE_COUNT], [usize; RULE_COUNT]) = {
    let blank = CompiledRubiRule {
        id: "synthetic",
        chapter: 0,
        section: "",
        order: 0,
        key: DispatchKey::new(Shape::Any, ExponentClass::Any, 0),
        pat_root: 0,
        guard: None,
        rhs: 0,
    };
    let mut rules = [blank; RULE_COUNT];
    let mut primary = [0; RULE_COUNT];
    let mut i = 0;
    while i < RULE_COUNT {
        let (shape, exponent, heads) = match i % 64 {
            0 => (Shape::Pow, ExponentClass::PositiveInt, 0),
            1 => (Shape::Pow, ExponentClass::NegativeInt, 0),
            2 => (Shape::Pow, ExponentClass::HalfInt, 0),
            3 => (Shape::Pow, ExponentClass::Rational, 0),
            4 => (Shape::Pow, ExponentClass::Symbolic, 0),
            5 => (Shape::Call, ExponentClass::Any, SIN),
            6 => (Shape::Pow, ExponentClass::Any, EXP),
            7 => (Shape::Call, ExponentClass::Any, COS),
            8 => (Shape::Call, ExponentClass::Any, SIN | COS),
            9 => (Shape::Any, ExponentClass::Any, 0),
            10 => (Shape::Call, ExponentClass::Any, ERF),
            11..=40 => (Shape::Call, ExponentClass::Any, LOG),
            _ => (Shape::Mul, ExponentClass::Any, SINH),
        };
        rules[i] = CompiledRubiRule {
            order: i as u32,
            key: DispatchKey::new(shape, exponent, heads),
            ..blank
        };
        primary[i] = if heads == 0 {
            0
        } else {
            heads.trailing_zeros() as usize + 1
        };
        i += 1;
    }
    (rules, primary)
};

const ROWS: [(Shape, ExponentClass); SHAPE_COUNT] = [
    (Shape::Atom, ExponentClass::Any),
    (Shape::Add, ExponentClass::Any),
    (Shape::Mul, ExponentClass::Any),
    (Shape::Call, ExponentClass::Any),
    (Shape::Pow, ExponentClass::NegativeInt),
    (Shape::Pow, ExponentClass::PositiveInt),
    (Shape::Pow, ExponentClass::HalfInt),
    (Shape::Pow, ExponentClass::Rational),
    (Shape::Pow, ExponentClass::Symbolic),
];

pub(super) struct Layout<const N: usize> {
    pub(super) spans: [Span; SHAPE_COUNT * HEAD_BUCKETS],
    pub(super) postings: [u32; N],
}

pub(super) const fn build_layout<const N: usize>(
    rules: &[CompiledRubiRule],
    primary: &[usize],
) -> Layout<N> {
    let mut layout = Layout {
        spans: [Span::new(0, 0); SHAPE_COUNT * HEAD_BUCKETS],
        postings: [0; N],
    };
    let mut row = 0;
    let mut offset = 0;
    while row < SHAPE_COUNT {
        let (shape, exponent) = ROWS[row];
        let mut lengths = [0; HEAD_BUCKETS];
        let mut i = 0;
        while i < rules.len() {
            if rules[i].key.admits(shape, exponent, u64::MAX) {
                lengths[primary[i]] += 1;
            }
            i += 1;
        }
        let mut next = [0; HEAD_BUCKETS];
        let mut bucket = 0;
        while bucket < HEAD_BUCKETS {
            layout.spans[row * HEAD_BUCKETS + bucket] = Span::new(offset as u32, lengths[bucket]);
            next[bucket] = offset;
            offset += lengths[bucket] as usize;
            bucket += 1;
        }
        i = 0;
        while i < rules.len() {
            if rules[i].key.admits(shape, exponent, u64::MAX) {
                let bucket = primary[i];
                layout.postings[next[bucket]] = i as u32;
                next[bucket] += 1;
            }
            i += 1;
        }
        row += 1;
    }
    layout
}
