//! Compact binary codec for offline-compiled RUBI IR tables.
//!
//! All strings and opcode byte slices are borrowed directly from the static
//! `include_bytes!` payload with zero per-string heap allocation.

use super::dispatch::RubiDecisionTree;
use super::ir::{
    BlankKind, BuiltinId, CompiledRubiRule, DefaultOp, DispatchKey, ExponentClass, Op, PatNode,
    PredId, RubiRuleTable, Shape, Span,
};

const MAGIC: &[u8; 8] = b"RUBITBL\x01";
const HEADER_LEN: usize = 48;

/// Returns the rule count directly from the binary header at compile time.
pub(super) const fn rule_count(blob: &[u8]) -> usize {
    assert!(blob.len() >= HEADER_LEN);
    u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize
}

/// Decodes a static offline-compiled RUBI table blob into a `'static` decision tree.
pub(super) fn decode_decision_tree(blob: &'static [u8]) -> RubiDecisionTree {
    let mut reader = Reader::new(blob);
    let magic = reader.take(8);
    assert_eq!(magic, MAGIC, "invalid RUBI table magic/version");

    let rule_count = reader.u32() as usize;
    let pattern_count = reader.u32() as usize;
    let edge_count = reader.u32() as usize;
    let program_count = reader.u32() as usize;
    let op_dict_count = reader.u32() as usize;
    let opcode_count = reader.u32() as usize;
    let head_count = reader.u32() as usize;
    let bucket_count = reader.u32() as usize;
    let posting_count = reader.u32() as usize;
    let string_bytes_len = reader.u32() as usize;

    let strings =
        std::str::from_utf8(reader.take(string_bytes_len)).expect("valid UTF-8 string pool");
    let rules = decode_rules(&mut reader, strings, rule_count);
    let patterns = decode_patterns(&mut reader, strings, pattern_count);
    let edges = decode_u32_vec(&mut reader, edge_count);
    let programs = decode_spans(&mut reader, program_count);
    let op_dict = decode_ops(&mut reader, strings, op_dict_count);
    let opcodes = reader.take(opcode_count * 2);
    let heads = decode_str_vec(&mut reader, strings, head_count);
    let buckets = decode_spans(&mut reader, bucket_count);
    let postings = decode_u32_vec(&mut reader, posting_count);
    assert!(reader.is_empty(), "trailing bytes in RUBI table blob");

    let table: &'static RubiRuleTable = Box::leak(Box::new(RubiRuleTable::indexed(
        Box::leak(rules.into_boxed_slice()),
        Box::leak(patterns.into_boxed_slice()),
        Box::leak(edges.into_boxed_slice()),
        Box::leak(programs.into_boxed_slice()),
        Box::leak(op_dict.into_boxed_slice()),
        opcodes,
    )));
    RubiDecisionTree::new(
        table,
        Box::leak(heads.into_boxed_slice()),
        Box::leak(buckets.into_boxed_slice()),
        Box::leak(postings.into_boxed_slice()),
    )
}

fn decode_rules(
    reader: &mut Reader<'static>,
    strings: &'static str,
    count: usize,
) -> Vec<CompiledRubiRule> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let id = reader.str_ref(strings);
        let section = reader.str_ref(strings);
        let chapter = reader.u8();
        let shape = decode_shape(reader.u8());
        let exponent = decode_exponent(reader.u8());
        let _pad = reader.u8();
        let order = reader.u32();
        let heads = reader.u64();
        let pat_root = reader.u32();
        let guard_raw = reader.u32();
        let guard = (guard_raw != u32::MAX).then_some(guard_raw);
        let rhs = reader.u32();
        out.push(CompiledRubiRule {
            id,
            chapter,
            section,
            order,
            key: DispatchKey::new(shape, exponent, heads),
            pat_root,
            guard,
            rhs,
        });
    }
    out
}

fn decode_patterns(
    reader: &mut Reader<'static>,
    strings: &'static str,
    count: usize,
) -> Vec<PatNode> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let node = match reader.u8() {
            0 => PatNode::Var(reader.u8()),
            1 => {
                let slot_raw = reader.u8();
                let slot = (slot_raw != u8::MAX).then_some(slot_raw);
                let kind = decode_blank_kind(reader, strings);
                PatNode::Blank(slot, kind)
            }
            2 => PatNode::IntegrationVar,
            3 => PatNode::OptVar {
                slot: reader.u8(),
                default_op: decode_default_op(reader),
            },
            4 => PatNode::Optional(reader.u32(), decode_default_op(reader)),
            5 => PatNode::Int(reader.i64()),
            6 => PatNode::Rat(reader.i64(), reader.i64()),
            7 => PatNode::Sym(reader.str_ref(strings)),
            8 => PatNode::Add(reader.span()),
            9 => PatNode::Mul(reader.span()),
            10 => PatNode::Value(reader.u32()),
            11 => PatNode::Pow(reader.u32(), reader.u32()),
            12 => PatNode::Call(reader.str_ref(strings), reader.span()),
            13 => PatNode::CallSlot(reader.u8(), reader.span()),
            14 => PatNode::Alternatives(reader.span()),
            15 => PatNode::PatternTest(reader.u32(), PredId::new(reader.str_ref(strings))),
            16 => PatNode::Condition(reader.u32(), reader.u32()),
            17 => PatNode::Capture(reader.u8(), reader.u32()),
            tag => panic!("invalid RUBI PatNode tag: {tag}"),
        };
        out.push(node);
    }
    out
}

fn decode_ops(reader: &mut Reader<'static>, strings: &'static str, count: usize) -> Vec<Op> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let op = match reader.u8() {
            0 => Op::PushSlot(reader.u8()),
            1 => Op::PushVar,
            2 => Op::PushInt(reader.i64()),
            3 => Op::PushRat(reader.i64(), reader.i64()),
            4 => Op::PushSym(reader.str_ref(strings)),
            5 => Op::Add(reader.u8()),
            6 => Op::Mul(reader.u8()),
            7 => Op::Pow,
            8 => Op::Call(reader.str_ref(strings), reader.u8()),
            9 => Op::CallValue(reader.u8()),
            10 => Op::Builtin(BuiltinId::new(reader.str_ref(strings)), reader.u8()),
            11 => Op::Pred(PredId::new(reader.str_ref(strings)), reader.u8()),
            12 => Op::And(reader.u32(), reader.u32()),
            13 => Op::Or(reader.u32(), reader.u32()),
            14 => Op::Not,
            15 => Op::IfElse(reader.u32(), reader.u32()),
            16 => Op::FreshSymbol(reader.u8()),
            17 => Op::MatchQ(reader.u32()),
            18 => Op::FiniteSum {
                var_slot: reader.u8(),
                lower: reader.u32(),
                upper: reader.u32(),
                body: reader.u32(),
            },
            19 => Op::Eval(reader.u32()),
            20 => Op::BindLocal(reader.u8()),
            21 => Op::Drop,
            22 => Op::Dist(reader.u8()),
            23 => Op::Subst,
            24 => Op::RecurseInt,
            25 => Op::Unintegrable,
            26 => Op::Reject,
            tag => panic!("invalid RUBI Op tag: {tag}"),
        };
        out.push(op);
    }
    out
}

fn decode_u32_vec(reader: &mut Reader<'static>, count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(reader.u32());
    }
    out
}

fn decode_spans(reader: &mut Reader<'static>, count: usize) -> Vec<Span> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(reader.span());
    }
    out
}

fn decode_str_vec(
    reader: &mut Reader<'static>,
    strings: &'static str,
    count: usize,
) -> Vec<&'static str> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(reader.str_ref(strings));
    }
    out
}

fn decode_shape(tag: u8) -> Shape {
    match tag {
        0 => Shape::Any,
        1 => Shape::Atom,
        2 => Shape::Add,
        3 => Shape::Mul,
        4 => Shape::Call,
        5 => Shape::Pow,
        _ => panic!("invalid RUBI Shape tag: {tag}"),
    }
}

fn decode_exponent(tag: u8) -> ExponentClass {
    match tag {
        0 => ExponentClass::Any,
        1 => ExponentClass::NegativeInt,
        2 => ExponentClass::PositiveInt,
        3 => ExponentClass::HalfInt,
        4 => ExponentClass::Rational,
        5 => ExponentClass::Symbolic,
        _ => panic!("invalid RUBI ExponentClass tag: {tag}"),
    }
}

fn decode_blank_kind(reader: &mut Reader<'static>, strings: &'static str) -> BlankKind {
    match reader.u8() {
        0 => BlankKind::Any,
        1 => BlankKind::Integer,
        2 => BlankKind::Rational,
        3 => BlankKind::Real,
        4 => BlankKind::Symbol,
        5 => BlankKind::Head(reader.str_ref(strings)),
        tag => panic!("invalid RUBI BlankKind tag: {tag}"),
    }
}

fn decode_default_op(reader: &mut Reader<'static>) -> DefaultOp {
    match reader.u8() {
        0 => DefaultOp::Add,
        1 => DefaultOp::Mul,
        2 => DefaultOp::Pow,
        3 => DefaultOp::Explicit(reader.u32()),
        tag => panic!("invalid RUBI DefaultOp tag: {tag}"),
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn take(&mut self, len: usize) -> &'a [u8] {
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        head
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().expect("4 bytes"))
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().expect("8 bytes"))
    }

    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().expect("8 bytes"))
    }

    fn span(&mut self) -> Span {
        Span::new(self.u32(), self.u32())
    }

    fn str_ref(&mut self, pool: &'a str) -> &'a str {
        let start = self.u32() as usize;
        let len = self.u32() as usize;
        &pool[start..start + len]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::rubi_ir::DECISION_TREE;

    struct StringPool {
        bytes: Vec<u8>,
        offsets: HashMap<&'static str, (u32, u32)>,
    }

    impl StringPool {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                offsets: HashMap::new(),
            }
        }

        fn intern(&mut self, s: &'static str) -> (u32, u32) {
            if let Some(&span) = self.offsets.get(s) {
                return span;
            }
            let start = u32::try_from(self.bytes.len()).expect("string pool fits u32");
            let len = u32::try_from(s.len()).expect("string fits u32");
            self.bytes.extend_from_slice(s.as_bytes());
            self.offsets.insert(s, (start, len));
            (start, len)
        }
    }

    fn push_str(out: &mut Vec<u8>, pool: &mut StringPool, s: &'static str) {
        let (start, len) = pool.intern(s);
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
    }

    fn push_span(out: &mut Vec<u8>, span: Span) {
        out.extend_from_slice(&span.start().to_le_bytes());
        out.extend_from_slice(&span.len().to_le_bytes());
    }

    fn encode_shape(shape: Shape) -> u8 {
        match shape {
            Shape::Any => 0,
            Shape::Atom => 1,
            Shape::Add => 2,
            Shape::Mul => 3,
            Shape::Call => 4,
            Shape::Pow => 5,
        }
    }

    fn encode_exponent(exponent: ExponentClass) -> u8 {
        match exponent {
            ExponentClass::Any => 0,
            ExponentClass::NegativeInt => 1,
            ExponentClass::PositiveInt => 2,
            ExponentClass::HalfInt => 3,
            ExponentClass::Rational => 4,
            ExponentClass::Symbolic => 5,
        }
    }

    fn push_default(out: &mut Vec<u8>, default: DefaultOp) {
        match default {
            DefaultOp::Add => out.push(0),
            DefaultOp::Mul => out.push(1),
            DefaultOp::Pow => out.push(2),
            DefaultOp::Explicit(id) => {
                out.push(3);
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
    }

    fn encode_decision_tree(tree: &RubiDecisionTree) -> Vec<u8> {
        let parts = tree.table().raw_parts();
        let (rules, patterns, edges, programs, op_dict, opcodes) = (
            parts.rules,
            parts.patterns,
            parts.edges,
            parts.programs,
            parts.dictionary,
            parts.indices,
        );
        let (heads, buckets, postings) = tree.raw_index_parts();
        assert!(opcodes.len().is_multiple_of(2));

        let mut pool = StringPool::new();
        let mut body = Vec::new();

        for rule in rules {
            push_str(&mut body, &mut pool, rule.id);
            push_str(&mut body, &mut pool, rule.section);
            let (shape, exponent, head_mask) = rule.key.parts();
            body.push(rule.chapter);
            body.push(encode_shape(shape));
            body.push(encode_exponent(exponent));
            body.push(0);
            body.extend_from_slice(&rule.order.to_le_bytes());
            body.extend_from_slice(&head_mask.to_le_bytes());
            body.extend_from_slice(&rule.pat_root.to_le_bytes());
            body.extend_from_slice(&rule.guard.unwrap_or(u32::MAX).to_le_bytes());
            body.extend_from_slice(&rule.rhs.to_le_bytes());
        }

        for &pat in patterns {
            match pat {
                PatNode::Var(slot) => {
                    body.push(0);
                    body.push(slot);
                }
                PatNode::Blank(slot, kind) => {
                    body.push(1);
                    body.push(slot.unwrap_or(u8::MAX));
                    match kind {
                        BlankKind::Any => body.push(0),
                        BlankKind::Integer => body.push(1),
                        BlankKind::Rational => body.push(2),
                        BlankKind::Real => body.push(3),
                        BlankKind::Symbol => body.push(4),
                        BlankKind::Head(h) => {
                            body.push(5);
                            push_str(&mut body, &mut pool, h);
                        }
                    }
                }
                PatNode::IntegrationVar => body.push(2),
                PatNode::OptVar { slot, default_op } => {
                    body.push(3);
                    body.push(slot);
                    push_default(&mut body, default_op);
                }
                PatNode::Optional(child, default_op) => {
                    body.push(4);
                    body.extend_from_slice(&child.to_le_bytes());
                    push_default(&mut body, default_op);
                }
                PatNode::Int(v) => {
                    body.push(5);
                    body.extend_from_slice(&v.to_le_bytes());
                }
                PatNode::Rat(n, d) => {
                    body.push(6);
                    body.extend_from_slice(&n.to_le_bytes());
                    body.extend_from_slice(&d.to_le_bytes());
                }
                PatNode::Sym(s) => {
                    body.push(7);
                    push_str(&mut body, &mut pool, s);
                }
                PatNode::Add(span) => {
                    body.push(8);
                    push_span(&mut body, span);
                }
                PatNode::Mul(span) => {
                    body.push(9);
                    push_span(&mut body, span);
                }
                PatNode::Value(id) => {
                    body.push(10);
                    body.extend_from_slice(&id.to_le_bytes());
                }
                PatNode::Pow(b, e) => {
                    body.push(11);
                    body.extend_from_slice(&b.to_le_bytes());
                    body.extend_from_slice(&e.to_le_bytes());
                }
                PatNode::Call(h, span) => {
                    body.push(12);
                    push_str(&mut body, &mut pool, h);
                    push_span(&mut body, span);
                }
                PatNode::CallSlot(slot, span) => {
                    body.push(13);
                    body.push(slot);
                    push_span(&mut body, span);
                }
                PatNode::Alternatives(span) => {
                    body.push(14);
                    push_span(&mut body, span);
                }
                PatNode::PatternTest(child, pred) => {
                    body.push(15);
                    body.extend_from_slice(&child.to_le_bytes());
                    push_str(&mut body, &mut pool, pred.name());
                }
                PatNode::Condition(child, expr) => {
                    body.push(16);
                    body.extend_from_slice(&child.to_le_bytes());
                    body.extend_from_slice(&expr.to_le_bytes());
                }
                PatNode::Capture(slot, child) => {
                    body.push(17);
                    body.push(slot);
                    body.extend_from_slice(&child.to_le_bytes());
                }
            }
        }

        for &edge in edges {
            body.extend_from_slice(&edge.to_le_bytes());
        }
        for &span in programs {
            push_span(&mut body, span);
        }
        for &op in op_dict {
            match op {
                Op::PushSlot(slot) => {
                    body.push(0);
                    body.push(slot);
                }
                Op::PushVar => body.push(1),
                Op::PushInt(v) => {
                    body.push(2);
                    body.extend_from_slice(&v.to_le_bytes());
                }
                Op::PushRat(n, d) => {
                    body.push(3);
                    body.extend_from_slice(&n.to_le_bytes());
                    body.extend_from_slice(&d.to_le_bytes());
                }
                Op::PushSym(s) => {
                    body.push(4);
                    push_str(&mut body, &mut pool, s);
                }
                Op::Add(n) => {
                    body.push(5);
                    body.push(n);
                }
                Op::Mul(n) => {
                    body.push(6);
                    body.push(n);
                }
                Op::Pow => body.push(7),
                Op::Call(h, n) => {
                    body.push(8);
                    push_str(&mut body, &mut pool, h);
                    body.push(n);
                }
                Op::CallValue(n) => {
                    body.push(9);
                    body.push(n);
                }
                Op::Builtin(b, n) => {
                    body.push(10);
                    push_str(&mut body, &mut pool, b.name());
                    body.push(n);
                }
                Op::Pred(p, n) => {
                    body.push(11);
                    push_str(&mut body, &mut pool, p.name());
                    body.push(n);
                }
                Op::And(a, b) => {
                    body.push(12);
                    body.extend_from_slice(&a.to_le_bytes());
                    body.extend_from_slice(&b.to_le_bytes());
                }
                Op::Or(a, b) => {
                    body.push(13);
                    body.extend_from_slice(&a.to_le_bytes());
                    body.extend_from_slice(&b.to_le_bytes());
                }
                Op::Not => body.push(14),
                Op::IfElse(a, b) => {
                    body.push(15);
                    body.extend_from_slice(&a.to_le_bytes());
                    body.extend_from_slice(&b.to_le_bytes());
                }
                Op::FreshSymbol(slot) => {
                    body.push(16);
                    body.push(slot);
                }
                Op::MatchQ(p) => {
                    body.push(17);
                    body.extend_from_slice(&p.to_le_bytes());
                }
                Op::FiniteSum {
                    var_slot,
                    lower,
                    upper,
                    body: sum_body,
                } => {
                    body.push(18);
                    body.push(var_slot);
                    body.extend_from_slice(&lower.to_le_bytes());
                    body.extend_from_slice(&upper.to_le_bytes());
                    body.extend_from_slice(&sum_body.to_le_bytes());
                }
                Op::Eval(id) => {
                    body.push(19);
                    body.extend_from_slice(&id.to_le_bytes());
                }
                Op::BindLocal(slot) => {
                    body.push(20);
                    body.push(slot);
                }
                Op::Drop => body.push(21),
                Op::Dist(n) => {
                    body.push(22);
                    body.push(n);
                }
                Op::Subst => body.push(23),
                Op::RecurseInt => body.push(24),
                Op::Unintegrable => body.push(25),
                Op::Reject => body.push(26),
            }
        }
        body.extend_from_slice(opcodes);
        for &head in heads {
            push_str(&mut body, &mut pool, head);
        }
        for &bucket in buckets {
            push_span(&mut body, bucket);
        }
        for &posting in postings {
            body.extend_from_slice(&posting.to_le_bytes());
        }

        let mut out = Vec::with_capacity(HEADER_LEN + pool.bytes.len() + body.len());
        out.extend_from_slice(MAGIC);
        for count in [
            rules.len(),
            patterns.len(),
            edges.len(),
            programs.len(),
            op_dict.len(),
            opcodes.len() / 2,
            heads.len(),
            buckets.len(),
            postings.len(),
            pool.bytes.len(),
        ] {
            out.extend_from_slice(&u32::try_from(count).expect("count fits u32").to_le_bytes());
        }
        out.extend_from_slice(&pool.bytes);
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn binary_codec_roundtrips_full_rubi_decision_tree_exactly() {
        let encoded = encode_decision_tree(&DECISION_TREE);
        assert_eq!(rule_count(&encoded), DECISION_TREE.table().rules().len());
        let leaked: &'static [u8] = Box::leak(encoded.into_boxed_slice());
        let decoded = decode_decision_tree(leaked);
        assert_eq!(
            decoded.table().raw_parts(),
            DECISION_TREE.table().raw_parts()
        );
        assert_eq!(decoded.raw_index_parts(), DECISION_TREE.raw_index_parts());
    }
}
