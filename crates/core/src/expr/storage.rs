//! Immutable DAG allocations. An `Expr` owns one strong reference to a header.
//! Its tag selects both the payload layout and the matching destruction path.
//! Only the reference count and derived structural hash mutate after publication.

use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    mem::{ManuallyDrop, size_of, size_of_val},
    ptr::{self, NonNull},
    slice,
    sync::{
        OnceLock,
        atomic::{
            AtomicU64, AtomicUsize,
            Ordering::{Acquire, Relaxed, Release},
            fence,
        },
    },
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};

use super::{Expr, FunctionSymbol, Symbol};

// Guards belong to the expression layer. The allocator only needs the
// borrowed edges for metadata and an owning walk for iterative destruction.
pub(super) trait Guarded: Sized {
    type Guard: Send + Sync;
    fn guard_edges(guard: &Self::Guard) -> &[Self];
    fn release_guard(guard: Self::Guard, release: impl FnMut(Self));
    fn guard_heap_bytes(guard: &Self::Guard) -> usize;
}

pub(super) enum Payload<'a, E> {
    Rational(&'a BigRational),
    Symbol(&'a Symbol),
    Add(&'a [E]),
    Mul(&'a [E]),
    Pow(&'a E, &'a BigInt),
    RationalPow(&'a E, &'a BigRational),
    Function(&'a FunctionSymbol, &'a [E]),
}

// Non-copyable outside this module; only the constructors below mint a handle.
#[repr(transparent)]
pub(super) struct NodePtr {
    ptr: NonNull<NodeHeader>,
}

// SAFETY: All payloads are Send + Sync; ownership transfers use an atomic
// strong count and the last owner acquires all previous releases before drop.
unsafe impl Send for Expr {}
// SAFETY: Shared access exposes only immutable payloads and atomic metadata.
unsafe impl Sync for Expr {}

const IMMORTAL_REFCOUNT: usize = usize::MAX >> 1;
const TAG_MASK: u32 = 0xf;
const CONDITIONS_FREE: u32 = 1 << 4;
const HAS_CONDITIONS: u32 = 1 << 5;
const UNGUARDED_POLYNOMIAL: u32 = 1 << 6;

const HAS_FUNCTION: u32 = 1 << 7;
const HAS_RATIONAL_POW: u32 = 1 << 8;
const HAS_IMAGINARY_UNIT: u32 = 1 << 9;
const HAS_SQRT_HEAD: u32 = 1 << 10;
const HAS_UNDERSCORE_SYMBOL: u32 = 1 << 11;
const HAS_ROOT_HEAD: u32 = 1 << 12;
const FEATURES: u32 = HAS_FUNCTION
    | HAS_RATIONAL_POW
    | HAS_IMAGINARY_UNIT
    | HAS_SQRT_HEAD
    | HAS_UNDERSCORE_SYMBOL
    | HAS_ROOT_HEAD;
#[derive(Clone, Copy)]
#[repr(u32)]
enum NodeTag {
    Rational,
    Symbol,
    Add,
    Mul,
    PowStatic,
    PowBig,
    RationalPow,
    Function,
    Conditioned,
}

#[repr(C, align(8))]
struct NodeHeader {
    refcount: AtomicUsize,
    hash: AtomicU64,
    sym_mask: u64,
    meta: u32,
    len: u32,
}

impl NodeHeader {
    fn new(tag: NodeTag, sym_mask: u64, conditions_free: bool, polynomial: bool) -> Self {
        let mut meta = tag as u32;
        if conditions_free {
            meta |= CONDITIONS_FREE;
        }
        if polynomial {
            meta |= UNGUARDED_POLYNOMIAL;
        }
        if matches!(tag, NodeTag::Conditioned) {
            meta |= HAS_CONDITIONS;
        }
        Self {
            refcount: AtomicUsize::new(1),
            hash: AtomicU64::new(0),
            sym_mask,
            meta,
            len: 0,
        }
    }

    fn with_features(mut self, meta: u32) -> Self {
        self.meta |= meta & FEATURES;
        self
    }

    fn immortal(mut self) -> Self {
        self.refcount = AtomicUsize::new(IMMORTAL_REFCOUNT);
        self
    }

    fn tag(&self) -> NodeTag {
        match self.meta & TAG_MASK {
            tag if tag == NodeTag::Rational as u32 => NodeTag::Rational,
            tag if tag == NodeTag::Symbol as u32 => NodeTag::Symbol,
            tag if tag == NodeTag::Add as u32 => NodeTag::Add,
            tag if tag == NodeTag::Mul as u32 => NodeTag::Mul,
            tag if tag == NodeTag::PowStatic as u32 => NodeTag::PowStatic,
            tag if tag == NodeTag::PowBig as u32 => NodeTag::PowBig,
            tag if tag == NodeTag::RationalPow as u32 => NodeTag::RationalPow,
            tag if tag == NodeTag::Function as u32 => NodeTag::Function,
            tag if tag == NodeTag::Conditioned as u32 => NodeTag::Conditioned,
            _ => unreachable!("invalid node tag"),
        }
    }

    fn release(&self) -> bool {
        if self.refcount.load(Relaxed) >= IMMORTAL_REFCOUNT
            || self.refcount.fetch_sub(1, Release) != 1
        {
            return false;
        }
        fence(Acquire);
        true
    }
}

#[repr(C)]
struct RationalNode {
    header: NodeHeader,
    value: BigRational,
}
#[repr(C)]
struct SymbolNode {
    header: NodeHeader,
    symbol: Symbol,
}
#[repr(C)]
struct SliceNode {
    header: NodeHeader,
}
#[repr(C)]
struct FuncNode {
    header: NodeHeader,
    function: FunctionSymbol,
}
#[repr(C)]
struct PowerNode<T, E> {
    header: NodeHeader,
    base: T,
    exp: E,
}

// An inline edge is always an owning Expr. Keep payload layout independent
// of the recursive expression type and specialize it at each access site.
type PowStaticNode<T> = PowerNode<T, &'static BigInt>;
type PowBigNode<T> = PowerNode<T, BigInt>;
type RationalPowNode<T> = PowerNode<T, BigRational>;
#[repr(C)]
struct ConditionedNode<T: Guarded> {
    header: NodeHeader,
    inner: T,
    conditions: Box<[T::Guard]>,
}

impl Clone for Expr {
    #[inline]
    fn clone(&self) -> Self {
        let count = &self.header().refcount;
        if count.load(Relaxed) < IMMORTAL_REFCOUNT
            && count.fetch_add(1, Relaxed) >= IMMORTAL_REFCOUNT - 1
        {
            std::process::abort();
        }
        Self::from_node(self.0.ptr)
    }
}

impl Drop for Expr {
    #[inline]
    fn drop(&mut self) {
        if self.header().release() {
            // SAFETY: The final release uniquely transfers the allocation to drop_slow.
            unsafe { Self::drop_slow(self.0.ptr) };
        }
    }
}

impl Expr {
    fn from_node(ptr: NonNull<NodeHeader>) -> Self {
        const {
            const fn send_sync<T: Send + Sync>() {}
            send_sync::<(Expr, RationalNode, SymbolNode, SliceNode, FuncNode)>();
            send_sync::<(
                PowStaticNode<Expr>,
                PowBigNode<Expr>,
                RationalPowNode<Expr>,
                ConditionedNode<Expr>,
            )>();
            assert!(size_of::<Expr>() == size_of::<usize>());
            assert!(size_of::<NodeHeader>() == 32);
        };
        Self(NodePtr { ptr })
    }

    #[inline]
    fn header(&self) -> &NodeHeader {
        // SAFETY: Every live handle points to the first field of a live node.
        unsafe { self.0.ptr.as_ref() }
    }

    /// Returns a stable node identity for use in DAG memo tables. Keep the
    /// source graph alive: the allocator can reuse addresses after drop.
    #[inline]
    pub fn value_node_id(&self) -> usize {
        self.0.ptr.as_ptr() as usize
    }

    /// Returns true if both handles point to the same node, guards included.
    #[inline]
    pub fn shares_value_node(&self, other: &Self) -> bool {
        self.0.ptr == other.0.ptr
    }

    /// Returns [`Self::value_node_id`] only for non-immortal nodes with more
    /// than one live handle. This is a memoization hint: unshared trees and
    /// constant-time immortal leaves need no table entries. Keep the source
    /// DAG alive for the lifetime of the table; reference counts may change.
    pub fn shared_node_id(&self) -> Option<usize> {
        let count = self.header().refcount.load(Relaxed);
        (count > 1 && count < IMMORTAL_REFCOUNT).then_some(self.value_node_id())
    }

    #[inline]
    pub(crate) fn sym_mask(&self) -> u64 {
        self.header().sym_mask
    }

    /// Whether `symbol` may occur in this value or its conditions. A false
    /// result is definitive; a true result may be a Bloom filter collision.
    #[inline]
    pub fn may_contain_symbol(&self, symbol: &Symbol) -> bool {
        let mask = symbol.bloom_mask();
        self.sym_mask() & mask == mask
    }

    /// Whether a function application occurs in the value or its guards.
    #[inline]
    pub fn has_function(&self) -> bool {
        self.header().meta & HAS_FUNCTION != 0
    }

    /// Whether a non-integer rational power occurs in the value or its guards.
    #[inline]
    pub fn has_rational_pow(&self) -> bool {
        self.header().meta & HAS_RATIONAL_POW != 0
    }

    /// Whether the exact imaginary unit occurs in the value or its guards.
    #[inline]
    pub fn has_imaginary_unit(&self) -> bool {
        self.header().meta & HAS_IMAGINARY_UNIT != 0
    }

    /// Whether a binary `Root` or `ComplexRoot` application occurs in the value
    /// or its guards.
    #[inline]
    pub fn has_root_head(&self) -> bool {
        self.header().meta & HAS_ROOT_HEAD != 0
    }

    /// Whether the value or its guards contain `I`, a unary `sqrt`, a binary
    /// `Root`/`ComplexRoot`, or a rational power. Their arguments need not be
    /// constant.
    #[inline]
    pub fn may_have_algebraic_constants(&self) -> bool {
        self.header().meta & (HAS_RATIONAL_POW | HAS_IMAGINARY_UNIT | HAS_SQRT_HEAD | HAS_ROOT_HEAD)
            != 0
    }

    /// Whether a symbol starting with `_` occurs in the value or its guards.
    #[inline]
    pub fn has_underscore_symbol(&self) -> bool {
        self.header().meta & HAS_UNDERSCORE_SYMBOL != 0
    }

    /// True for trees built only from rationals, symbols, sums, products and
    /// positive integer powers, with no domain restrictions at any depth.
    #[inline]
    pub fn is_unguarded_polynomial(&self) -> bool {
        self.header().meta & UNGUARDED_POLYNOMIAL != 0
    }

    pub(super) fn conditions_free(&self) -> bool {
        self.header().meta & CONDITIONS_FREE != 0
    }

    pub(super) fn cached_hash(&self) -> u64 {
        self.header().hash.load(Relaxed)
    }

    pub(super) fn cache_hash(&self, hash: u64) -> u64 {
        // Competing writers derive the same value solely from immutable data.
        let hash = hash.max(1);
        self.header().hash.store(hash, Relaxed);
        hash
    }

    fn conditioned(&self) -> Option<&ConditionedNode<Expr>> {
        if self.header().meta & HAS_CONDITIONS == 0 {
            return None;
        }
        // SAFETY: Only a ConditionedNode sets HAS_CONDITIONS. Its entire
        // allocation remains live for the borrow of this handle.
        Some(unsafe { self.0.ptr.cast::<ConditionedNode<Expr>>().as_ref() })
    }

    pub(super) fn unconditioned(&self) -> &Self {
        self.conditioned().map_or(self, |node| &node.inner)
    }

    pub(super) fn guards(&self) -> &[<Self as Guarded>::Guard] {
        self.conditioned().map_or(&[], |node| &node.conditions)
    }

    #[inline]
    pub(super) fn payload(&self) -> Payload<'_, Self> {
        let node = self.unconditioned();
        let ptr = node.0.ptr;
        let header = node.header();
        // SAFETY: Each constructor fixes the tag to its repr(C) allocation.
        // Inline payloads contain exactly len initialized Exprs after their
        // prefix. The handle keeps the entire immutable allocation alive.
        unsafe {
            match header.tag() {
                NodeTag::Rational => Payload::Rational(&ptr.cast::<RationalNode>().as_ref().value),
                NodeTag::Symbol => Payload::Symbol(&ptr.cast::<SymbolNode>().as_ref().symbol),
                NodeTag::Add | NodeTag::Mul => {
                    let children = slice::from_raw_parts(
                        ptr.cast::<SliceNode>().as_ptr().add(1).cast(),
                        header.len as usize,
                    );
                    if matches!(header.tag(), NodeTag::Add) {
                        Payload::Add(children)
                    } else {
                        Payload::Mul(children)
                    }
                }
                NodeTag::PowStatic => {
                    let power = ptr.cast::<PowStaticNode<Expr>>().as_ref();
                    Payload::Pow(&power.base, power.exp)
                }
                NodeTag::PowBig => {
                    let power = ptr.cast::<PowBigNode<Expr>>().as_ref();
                    Payload::Pow(&power.base, &power.exp)
                }
                NodeTag::RationalPow => {
                    let power = ptr.cast::<RationalPowNode<Expr>>().as_ref();
                    Payload::RationalPow(&power.base, &power.exp)
                }
                NodeTag::Function => {
                    let function = &ptr.cast::<FuncNode>().as_ref().function;
                    let args = slice::from_raw_parts(
                        ptr.cast::<FuncNode>().as_ptr().add(1).cast(),
                        header.len as usize,
                    );
                    Payload::Function(function, args)
                }
                NodeTag::Conditioned => unreachable!("nested condition wrapper"),
            }
        }
    }
}

impl Expr {
    /// Constructs an exact integer without an intermediate big integer on a cache hit.
    #[inline]
    pub fn from_i64(value: i64) -> Self {
        Self::cached_integer(value)
            .unwrap_or_else(|| Self::rational_node(BigRational::from_integer(value.into())))
    }

    fn cached_integer(value: i64) -> Option<Self> {
        const MIN: i64 = -1024;
        const MAX: i64 = 4096;
        static INTEGERS: OnceLock<Box<[RationalNode]>> = OnceLock::new();
        if !(MIN..=MAX).contains(&value) {
            return None;
        }
        let nodes = INTEGERS.get_or_init(|| {
            (MIN..=MAX)
                .map(|n| RationalNode {
                    header: NodeHeader::new(NodeTag::Rational, 0, true, true).immortal(),
                    value: BigRational::from_integer(n.into()),
                })
                .collect()
        });
        Some(Self::from_node(
            NonNull::from(&nodes[(value - MIN) as usize]).cast(),
        ))
    }

    /// Creates an expression from a rational that is already reduced.
    pub fn from_normalized_rational(value: BigRational) -> Self {
        if value.denom().is_one()
            && let Some(expr) = value.numer().to_i64().and_then(Self::cached_integer)
        {
            return expr;
        }
        Self::rational_node(value)
    }

    fn alloc_box<T>(node: T) -> Self {
        Self::from_node(Box::into_non_null(Box::new(node)).cast())
    }

    fn rational_node(value: BigRational) -> Self {
        let header = NodeHeader::new(NodeTag::Rational, 0, true, true);
        Self::alloc_box(RationalNode { header, value })
    }

    /// Creates a symbol with the given name.
    pub fn symbol(name: impl AsRef<str>) -> Self {
        let name = name.as_ref();
        if let Some(index) = symbol_index(name) {
            static SYMBOLS: OnceLock<Box<[SymbolNode]>> = OnceLock::new();
            let nodes = SYMBOLS.get_or_init(|| {
                ('a'..='z')
                    .chain('A'..='Z')
                    .map(|c| c.to_string())
                    .chain((0..32).map(|n| format!("x{n}")))
                    .chain((0..16).map(|n| format!("y{n}")))
                    .map(|name| {
                        let symbol = Symbol::new(name);
                        let header =
                            NodeHeader::new(NodeTag::Symbol, symbol.bloom_mask(), true, true)
                                .immortal();
                        SymbolNode { header, symbol }
                    })
                    .collect()
            });
            return Self::from_node(NonNull::from(&nodes[index]).cast());
        }
        let symbol = Symbol::new(name);
        let mut header = NodeHeader::new(NodeTag::Symbol, symbol.bloom_mask(), true, true);
        if name.starts_with('_') {
            header.meta |= HAS_UNDERSCORE_SYMBOL;
        }
        Self::alloc_box(SymbolNode { header, symbol })
    }

    pub(super) fn power_node(base: Expr, exponent: BigInt) -> Self {
        let polynomial = base.is_unguarded_polynomial() && exponent.is_positive();
        if let Some(exp) = exponent.to_i64().and_then(static_exponent) {
            let header = NodeHeader::new(
                NodeTag::PowStatic,
                base.sym_mask(),
                base.conditions_free(),
                polynomial,
            )
            .with_features(base.header().meta);
            Self::alloc_box(PowStaticNode { header, base, exp })
        } else {
            let header = NodeHeader::new(
                NodeTag::PowBig,
                base.sym_mask(),
                base.conditions_free(),
                polynomial,
            )
            .with_features(base.header().meta);
            Self::alloc_box(PowBigNode {
                header,
                base,
                exp: exponent,
            })
        }
    }

    pub(super) fn rational_power_node(base: Expr, exp: BigRational) -> Self {
        let header = NodeHeader::new(
            NodeTag::RationalPow,
            base.sym_mask(),
            base.conditions_free(),
            false,
        )
        .with_features(base.header().meta | HAS_RATIONAL_POW);
        Self::alloc_box(RationalPowNode { header, base, exp })
    }

    pub(super) fn with_canonical_conditions(
        self,
        conditions: Vec<<Self as Guarded>::Guard>,
    ) -> Self {
        if conditions.is_empty() {
            return self;
        }
        assert!(self.conditioned().is_none());
        let mut mask = self.sym_mask();
        let mut features = self.header().meta;
        for operand in conditions.iter().flat_map(Self::guard_edges) {
            mask |= operand.sym_mask();
            features |= operand.header().meta;
        }
        let header =
            NodeHeader::new(NodeTag::Conditioned, mask, false, false).with_features(features);
        let node = ConditionedNode {
            header,
            inner: self,
            conditions: conditions.into_boxed_slice(),
        };
        Self::alloc_box(node)
    }
}

fn symbol_index(name: &str) -> Option<usize> {
    match *name.as_bytes() {
        [c @ b'a'..=b'z'] => Some(usize::from(c - b'a')),
        [c @ b'A'..=b'Z'] => Some(26 + usize::from(c - b'A')),
        [prefix @ (b'x' | b'y'), ref suffix @ ..] => {
            let n = match *suffix {
                [digit @ b'0'..=b'9'] => digit - b'0',
                [tens @ b'1'..=b'3', ones @ b'0'..=b'9'] => (tens - b'0') * 10 + ones - b'0',
                _ => return None,
            };
            match prefix {
                b'x' if n < 32 => Some(52 + usize::from(n)),
                b'y' if n < 16 => Some(84 + usize::from(n)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn static_exponent(value: i64) -> Option<&'static BigInt> {
    const MIN: i64 = -128;
    const MAX: i64 = 1024;
    static EXPONENTS: OnceLock<Box<[BigInt]>> = OnceLock::new();
    if !(MIN..=MAX).contains(&value) {
        return None;
    }
    let table = EXPONENTS.get_or_init(|| (MIN..=MAX).map(BigInt::from).collect());
    Some(&table[(value - MIN) as usize])
}

pub(super) enum Inline {
    Add,
    Mul,
    Function(FunctionSymbol),
}

impl Expr {
    pub(super) fn inline_node(
        kind: Inline,
        len: usize,
        children: impl IntoIterator<Item = Expr>,
    ) -> Self {
        let len = u32::try_from(len).expect("too many expression operands");
        let tag = match kind {
            Inline::Add => NodeTag::Add,
            Inline::Mul => NodeTag::Mul,
            Inline::Function(_) => NodeTag::Function,
        };
        let (layout, offset) = Self::inline_layout(tag, len);
        // SAFETY: The layout has a nonzero header, even for nullary functions.
        let ptr =
            NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout));
        // SAFETY: offset is the aligned start of the tail, possibly one past the prefix.
        let tail = unsafe { ptr.as_ptr().add(offset).cast::<Expr>() };
        let mut init = InlineInit {
            ptr,
            layout,
            tail,
            written: 0,
        };
        let mut mask = 0;
        let mut features = match &kind {
            Inline::Function(head) => {
                HAS_FUNCTION
                    | match (head.name(), len) {
                        ("I", 0) => HAS_IMAGINARY_UNIT,
                        ("sqrt", 1) => HAS_SQRT_HEAD,
                        ("Root" | "ComplexRoot", 2) => HAS_ROOT_HEAD,
                        _ => 0,
                    }
            }
            _ => 0,
        };
        let mut free = true;
        let mut polynomial = !matches!(kind, Inline::Function(_));
        for child in children {
            assert!(init.written < len as usize, "more operands than declared");
            mask |= child.sym_mask();
            features |= child.header().meta;
            free &= child.conditions_free();
            polynomial &= child.is_unguarded_polynomial();
            // SAFETY: The checked cursor points to a fresh slot in the tail.
            unsafe { tail.add(init.written).write(child) };
            init.written += 1;
        }
        assert_eq!(init.written, len as usize, "fewer operands than declared");
        let mut header = NodeHeader::new(tag, mask, free, polynomial).with_features(features);
        header.len = len;
        // SAFETY: inline_layout reserves precisely this prefix before the now
        // initialized tail. No fallible work remains before ownership transfers.
        unsafe {
            match kind {
                Inline::Function(function) => {
                    ptr.cast::<FuncNode>().write(FuncNode { header, function })
                }
                Inline::Add | Inline::Mul => ptr.cast::<SliceNode>().write(SliceNode { header }),
            }
        }
        std::mem::forget(init);
        Self::from_node(ptr.cast())
    }

    fn inline_layout(tag: NodeTag, len: u32) -> (Layout, usize) {
        let prefix = match tag {
            NodeTag::Add | NodeTag::Mul => Layout::new::<SliceNode>(),
            NodeTag::Function => Layout::new::<FuncNode>(),
            _ => unreachable!("not an inline node"),
        };
        let tail = Layout::array::<Expr>(len as usize).expect("expression slice too large");
        let (layout, offset) = prefix.extend(tail).expect("expression node too large");
        // Views use prefix.add(1) to locate the first operand.
        assert_eq!(offset, prefix.size());
        (layout.pad_to_align(), offset)
    }
}

// The input iterator can panic or report the wrong size. Until publication
// only the first `written` tail slots own values; the prefix is uninitialized.
struct InlineInit<T> {
    ptr: NonNull<u8>,
    layout: Layout,
    tail: *mut T,
    written: usize,
}

impl<T> Drop for InlineInit<T> {
    fn drop(&mut self) {
        // SAFETY: The initialization loop advances written only after each move.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(self.tail, self.written));
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

// Keep the next node inline: releasing a leaf or an arbitrarily long unary
// chain does not allocate a work list. Only branching dead subgraphs spill.
struct DropStack {
    next: Option<NonNull<NodeHeader>>,
    rest: Vec<NonNull<NodeHeader>>,
}

impl Expr {
    fn release_into(self, stack: &mut DropStack) {
        let child = ManuallyDrop::new(self);
        if child.header().release()
            && let Some(previous) = stack.next.replace(child.0.ptr)
        {
            stack.rest.push(previous);
        }
    }

    /// # Safety
    /// `root` must be a non-immortal allocation whose last owner just released it.
    unsafe fn drop_slow(root: NonNull<NodeHeader>) {
        let mut stack = DropStack {
            next: Some(root),
            rest: Vec::new(),
        };
        while let Some(node) = stack.next.take().or_else(|| stack.rest.pop()) {
            // SAFETY: Only final releases enqueue nodes. The tag and length still
            // describe the exact allocation; moving out the edges avoids recursive
            // Expr destructors. Fixed-size nodes came from one Box of the named type.
            unsafe {
                let tag = node.as_ref().tag();
                match tag {
                    NodeTag::Symbol => drop(Box::from_raw(node.cast::<SymbolNode>().as_ptr())),
                    NodeTag::Rational => drop(Box::from_raw(node.cast::<RationalNode>().as_ptr())),
                    NodeTag::PowStatic => {
                        Box::from_raw(node.cast::<PowStaticNode<Expr>>().as_ptr())
                            .base
                            .release_into(&mut stack)
                    }
                    NodeTag::PowBig => Box::from_raw(node.cast::<PowBigNode<Expr>>().as_ptr())
                        .base
                        .release_into(&mut stack),
                    NodeTag::RationalPow => {
                        Box::from_raw(node.cast::<RationalPowNode<Expr>>().as_ptr())
                            .base
                            .release_into(&mut stack)
                    }
                    NodeTag::Add | NodeTag::Mul | NodeTag::Function => {
                        let len = node.as_ref().len;
                        let (layout, offset) = Self::inline_layout(tag, len);
                        let ptr = node.cast::<u8>().as_ptr();
                        let tail = ptr.add(offset).cast::<Expr>();
                        for index in 0..len as usize {
                            tail.add(index).read().release_into(&mut stack);
                        }
                        if matches!(tag, NodeTag::Function) {
                            ptr::drop_in_place(node.cast::<FuncNode>().as_ptr());
                        }
                        dealloc(ptr, layout);
                    }
                    NodeTag::Conditioned => {
                        let ConditionedNode {
                            inner, conditions, ..
                        } = *Box::from_raw(node.cast::<ConditionedNode<Expr>>().as_ptr());
                        inner.release_into(&mut stack);
                        for condition in conditions.into_vec() {
                            Self::release_guard(condition, |edge| edge.release_into(&mut stack));
                        }
                    }
                }
            }
        }
    }

    pub(super) fn node_storage_bytes(&self) -> usize {
        let header = self.header();
        let bytes = match header.tag() {
            NodeTag::Rational => size_of::<RationalNode>(),
            NodeTag::Symbol => size_of::<SymbolNode>(),
            tag @ (NodeTag::Add | NodeTag::Mul | NodeTag::Function) => {
                Self::inline_layout(tag, header.len).0.size()
            }
            NodeTag::PowStatic => return size_of::<PowStaticNode<Expr>>(),
            NodeTag::PowBig => size_of::<PowBigNode<Expr>>(),
            NodeTag::RationalPow => size_of::<RationalPowNode<Expr>>(),
            NodeTag::Conditioned => {
                let conditions = self.guards();
                let mut bytes =
                    size_of::<ConditionedNode<Expr>>().saturating_add(size_of_val(conditions));
                for condition in conditions {
                    bytes = bytes.saturating_add(Self::guard_heap_bytes(condition));
                }
                return bytes;
            }
        };
        bytes.saturating_add(match self.payload() {
            Payload::Rational(value) | Payload::RationalPow(_, value) => {
                bigint_storage_bytes(value.numer())
                    .saturating_add(bigint_storage_bytes(value.denom()))
            }
            Payload::Symbol(symbol) => arc_str_storage_bytes(symbol.name()),
            Payload::Pow(_, exponent) => bigint_storage_bytes(exponent),
            Payload::Function(function, _) => arc_str_storage_bytes(function.name()),
            Payload::Add(_) | Payload::Mul(_) => 0,
        })
    }
}

fn bigint_storage_bytes(value: &BigInt) -> usize {
    // num-bigint stores a single limb inline.
    if value.bits() <= usize::BITS.into() {
        return 0;
    }
    usize::try_from(value.bits().div_ceil(8)).unwrap_or(usize::MAX)
}

pub(super) fn arc_str_storage_bytes(value: &str) -> usize {
    value.len().saturating_add(2 * size_of::<usize>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn compact_node_layouts() {
        assert_eq!(size_of::<Expr>(), size_of::<usize>());
        assert_eq!(size_of::<NodeHeader>(), 32);
        assert_eq!(size_of::<RationalNode>(), 96);
        assert_eq!(size_of::<SymbolNode>(), 48);
        assert_eq!(size_of::<PowStaticNode<Expr>>(), 48);
        assert_eq!(size_of::<PowBigNode<Expr>>(), 72);
        assert_eq!(size_of::<RationalPowNode<Expr>>(), 104);
        assert_eq!(size_of::<ConditionedNode<Expr>>(), 56);
        for n in [0, 1, 2, 101] {
            let bytes = n as usize * size_of::<Expr>();
            assert_eq!(Expr::inline_layout(NodeTag::Add, n).0.size(), 32 + bytes);
            assert_eq!(Expr::inline_layout(NodeTag::Mul, n).0.size(), 32 + bytes);
            assert_eq!(
                Expr::inline_layout(NodeTag::Function, n).0.size(),
                48 + bytes
            );
        }
    }

    #[test]
    fn partial_tail_is_released_if_an_iterator_panics() {
        let retained = Expr::symbol("not_cached");
        let result = std::panic::catch_unwind(|| {
            Expr::apply(
                "f",
                (0..5).map(|i| {
                    assert_ne!(i, 3);
                    retained.clone()
                }),
            )
        });
        assert!(result.is_err());
        assert_eq!(retained.shared_node_id(), None);
        assert_eq!(retained.as_symbol().unwrap().name(), "not_cached");
    }
}
