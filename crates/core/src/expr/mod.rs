//! Exact symbolic expressions, borrowed views, and domain conditions.
//!
//! Use [`Expr::add`], [`Expr::mul`], [`Expr::pow`], and [`Expr::pow_rational`]
//! to construct canonical sums, products, and powers.

use std::{
    borrow::Borrow,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, hash_map::DefaultHasher},
    convert::Infallible,
    fmt::{self, Write as _},
    hash::{Hash, Hasher},
    iter::FusedIterator,
    str::FromStr,
    sync::Arc,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use rayon::prelude::*;
use thiserror::Error;

mod display;
mod function;
mod nonzero;
mod polynomial;
mod rational_roots;
mod storage;

pub use function::{ExactConstant, FunctionSymbol};
pub use polynomial::PolyTermCoeff;
pub use rational_roots::{exact_rational_nth_root, exact_rational_sqrt};
use storage::Inline;

const PARALLEL_TERM_THRESHOLD: usize = 4096;

const REAL_RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE: &str = "symrs::math::real_nonnegative";

#[cfg(test)]
mod tests;

/// Creates a symbolic variable.
pub fn sym(name: &str) -> Expr {
    Expr::symbol(name)
}

/// Creates an exact integer.
pub fn int(value: i64) -> Expr {
    Expr::from_i64(value)
}

/// Creates an exact rational, rejecting a zero denominator.
pub fn rat(num: i64, den: i64) -> Result<Expr, ExprError> {
    Expr::rational(num, den)
}

/// An immutable exact symbolic expression backed by a reference-counted DAG.
///
/// Cloning is constant-time. Independently constructed equal expressions need
/// not share storage. Small integers and common symbols use immortal nodes.
#[repr(transparent)]
pub struct Expr(storage::NodePtr);

impl From<i64> for Expr {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl From<&Expr> for Expr {
    fn from(value: &Expr) -> Self {
        value.clone()
    }
}

impl From<i32> for Expr {
    fn from(value: i32) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<u64> for Expr {
    fn from(value: u64) -> Self {
        Self::integer(value)
    }
}

impl From<usize> for Expr {
    fn from(value: usize) -> Self {
        Self::integer(value)
    }
}

impl From<BigInt> for Expr {
    fn from(value: BigInt) -> Self {
        Self::integer(value)
    }
}

impl From<BigRational> for Expr {
    fn from(value: BigRational) -> Self {
        Self::from_normalized_rational(value)
    }
}

impl From<Symbol> for Expr {
    fn from(symbol: Symbol) -> Self {
        Self::symbol(symbol)
    }
}

impl From<&Symbol> for Expr {
    fn from(symbol: &Symbol) -> Self {
        Self::symbol(symbol)
    }
}

/// A borrowed structural view that does not expose the expression's storage.
#[derive(Clone, Copy, Debug)]
pub enum ExprView<'a> {
    /// An exact rational number.
    Rational(&'a BigRational),
    /// A symbol.
    Symbol(&'a Symbol),
    /// A normalized n-ary sum.
    Add(&'a [Expr]),
    /// A normalized n-ary commutative product.
    Mul(&'a [Expr]),
    /// An integer power.
    Pow {
        /// The base expression.
        base: &'a Expr,
        /// The exact integer exponent.
        exponent: &'a BigInt,
    },
    /// A real rational power with a reduced, non-integer exponent.
    RationalPow {
        /// The base expression.
        base: &'a Expr,
        /// The reduced rational exponent.
        exponent: &'a BigRational,
    },
    /// A symbolic function application.
    Function {
        /// The symbolic function head.
        function: &'a FunctionSymbol,
        /// The arguments in application order.
        args: &'a [Expr],
    },
}

/// Owned structural representation of an [`Expr`] node without attached conditions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExprStructure {
    Rational(BigRational),
    Symbol(Symbol),
    Add(Vec<Expr>),
    Mul(Vec<Expr>),
    Pow {
        base: Expr,
        exponent: BigInt,
    },
    RationalPow {
        base: Expr,
        exponent: BigRational,
    },
    Function {
        function: FunctionSymbol,
        args: Vec<Expr>,
    },
}

/// Structural invariant violated when rebuilding an [`Expr`] via [`Expr::from_structure`].
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ExprStructureError {
    #[error("{kind} node requires at least two operands")]
    ArityTooSmall { kind: &'static str },
    #[error("{kind} operands are not in canonical order")]
    UnsortedOperands { kind: &'static str },
    #[error("{kind} contains an unflattened nested {kind} child")]
    NestedAssociative { kind: &'static str },
    #[error("Pow exponent cannot be 0 or 1")]
    TrivialIntegerPower,
    #[error("RationalPow exponent must be non-integer (denominator > 1)")]
    IntegerRationalPower,
    #[error("numeric power is undefined or non-canonical over the reals")]
    InvalidNumericPower,
}

/// A restriction that must hold wherever an expression is defined.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DomainCondition {
    /// The expression must be nonzero.
    NonZero(Expr),
    /// An opaque package-defined predicate over exact expressions.
    Predicate {
        /// A package-qualified predicate name.
        name: Arc<str>,
        /// The predicate arguments.
        args: Box<[Expr]>,
    },
}

impl DomainCondition {
    /// Returns the canonical restrictions for `value != 0`, including inherited
    /// domain conditions. Splits products and powers and removes nonzero rational
    /// content and common monomial factors from sums.
    pub fn canonical_nonzero(value: &Expr) -> Vec<Self> {
        Expr::canonical_conditions(vec![Self::NonZero(value.clone())])
    }

    /// Creates an uninterpreted package-defined domain predicate.
    ///
    /// The core preserves and substitutes the predicate but does not decide
    /// its truth; the owning mathematical package supplies its meaning.
    pub fn predicate(name: impl AsRef<str>, args: impl IntoIterator<Item = Expr>) -> Self {
        Self::Predicate {
            name: Arc::from(name.as_ref()),
            args: args.into_iter().collect::<Vec<_>>().into_boxed_slice(),
        }
    }

    fn operands(&self) -> &[Expr] {
        match self {
            Self::NonZero(expr) => std::slice::from_ref(expr),
            Self::Predicate { args, .. } => args,
        }
    }
}

impl storage::Guarded for Expr {
    type Guard = DomainCondition;

    fn guard_edges(guard: &DomainCondition) -> &[Self] {
        guard.operands()
    }

    fn release_guard(guard: DomainCondition, mut release: impl FnMut(Self)) {
        match guard {
            DomainCondition::NonZero(expr) => release(expr),
            DomainCondition::Predicate { args, .. } => {
                args.into_vec().into_iter().for_each(release)
            }
        }
    }

    fn guard_heap_bytes(guard: &DomainCondition) -> usize {
        match guard {
            DomainCondition::NonZero(_) => 0,
            DomainCondition::Predicate { name, args } => std::mem::size_of_val(args.as_ref())
                .saturating_add(storage::arc_str_storage_bytes(name)),
        }
    }
}

impl Expr {
    /// Returns the complete canonical set of restrictions on this expression.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.guards()
    }

    /// Returns a symbolic view without exposing storage details.
    #[inline]
    pub fn view(&self) -> ExprView<'_> {
        use storage::Payload;
        match self.payload() {
            Payload::Rational(r) => ExprView::Rational(r),
            Payload::Symbol(s) => ExprView::Symbol(s),
            Payload::Add(terms) => ExprView::Add(terms),
            Payload::Mul(factors) => ExprView::Mul(factors),
            Payload::Pow(base, exponent) => ExprView::Pow { base, exponent },
            Payload::RationalPow(base, exponent) => ExprView::RationalPow { base, exponent },
            Payload::Function(function, args) => ExprView::Function { function, args },
        }
    }
}

/// Errors raised when constructing exact expressions.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ExprError {
    /// Expression expansion was interrupted.
    #[error(transparent)]
    Cancelled(crate::Cancelled),
    /// A rational denominator cannot be zero.
    #[error("rational denominator must be nonzero")]
    ZeroDenominator,
    /// Zero raised to a non-positive integer or rational power is undefined.
    #[error("zero raised to a non-positive integer power is undefined")]
    UndefinedZeroPower,
    /// A negative real base cannot have a real rational power with even denominator.
    #[error("a negative base with an even denominator has no real rational power")]
    NegativeBaseEvenDenominator,
}

/// Coarse structural classification of an expression node.
///
/// Powers include both integer and exact rational exponents. Conditions are
/// metadata and do not change the classification.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AtomKind {
    /// An exact rational number.
    Num,
    /// A named symbol.
    Var,
    /// A normalized n-ary sum.
    Add,
    /// A normalized n-ary product.
    Mul,
    /// An integer or rational power.
    Pow,
    /// A symbolic function application.
    Fn,
}

/// Returns the coarse structural kind of `expr`.
pub fn atom_kind(expr: &Expr) -> AtomKind {
    expr.atom_kind()
}

/// A named scalar variable. Names identify symbols structurally.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Symbol(Arc<str>);

impl Symbol {
    /// Creates a symbol from its name.
    pub fn new(name: impl AsRef<str>) -> Self {
        Self(Arc::from(name.as_ref()))
    }
    /// Returns the symbol name.
    pub fn name(&self) -> &str {
        &self.0
    }

    pub(crate) fn bloom_mask(&self) -> u64 {
        symbol_bloom_mask(self.name())
    }
}

fn symbol_bloom_mask(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in name.as_bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    // A final mix spreads short names across the filter. An odd offset
    // guarantees distinct bits even for an empty symbol name.
    let mixed = (hash ^ (hash >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let bit = mixed >> 58;
    let other = (bit + ((mixed >> 40) | 1)) & 63;
    (1 << bit) | (1 << other)
}

impl Borrow<str> for Symbol {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for Symbol {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Symbol {
    fn from(name: &str) -> Self {
        Self::new(name)
    }
}

impl From<String> for Symbol {
    fn from(name: String) -> Self {
        Self::new(name)
    }
}

impl From<&String> for Symbol {
    fn from(name: &String) -> Self {
        Self::new(name)
    }
}

impl FromStr for Symbol {
    type Err = Infallible;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Ok(Self::new(name))
    }
}

impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Converts a name or an existing value into a scalar [`Symbol`].
///
/// Text inputs use [`Symbol::new`]. An owned symbol is returned unchanged,
/// and a borrowed symbol is cloned without allocating a new name.
///
/// # Examples
///
/// ```
/// use symrs_core::{IntoSymbol, Symbol};
///
/// let symbol = Symbol::new("x");
/// let name = String::from("x");
/// assert_eq!("x".into_symbol(), symbol);
/// assert_eq!((&name).into_symbol(), symbol);
/// assert_eq!(name.into_symbol(), symbol);
/// assert_eq!((&symbol).into_symbol(), symbol);
/// assert_eq!(symbol.into_symbol().name(), "x");
/// ```
pub trait IntoSymbol {
    /// Returns the scalar symbol represented by this value.
    #[must_use]
    fn into_symbol(self) -> Symbol;
}

impl IntoSymbol for Symbol {
    fn into_symbol(self) -> Symbol {
        self
    }
}

impl IntoSymbol for &Symbol {
    fn into_symbol(self) -> Symbol {
        self.clone()
    }
}

impl IntoSymbol for &str {
    fn into_symbol(self) -> Symbol {
        Symbol::new(self)
    }
}

impl IntoSymbol for String {
    fn into_symbol(self) -> Symbol {
        Symbol::new(self)
    }
}

impl IntoSymbol for &String {
    fn into_symbol(self) -> Symbol {
        Symbol::new(self)
    }
}

/// Predicate name for a defined real argument strictly between -1 and 1.
///
/// This is a package-defined domain requirement; expression construction does
/// not decide whether it holds.
pub const REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE: &str = "symrs::math::real_open_unit_interval";

/// Predicate name for a defined real argument below -1 or above 1.
///
/// This is a package-defined domain requirement; expression construction does
/// not decide whether it holds.
pub const REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE: &str =
    "symrs::math::real_outside_closed_unit_interval";
/// Predicate documenting the real domain of a rational power.
pub const REAL_RATIONAL_POWER_DOMAIN_PREDICATE: &str = "symrs::math::real_rational_power_domain";

/// Function head for the principal real inverse tangent.
pub const ARCTAN_FUNCTION_NAME: &str = "ArcTan";
/// Function head for the principal real inverse cotangent.
pub const ARCCOT_FUNCTION_NAME: &str = "ArcCot";
/// Function head for the real inverse hyperbolic tangent.
pub const ARCTANH_FUNCTION_NAME: &str = "ArcTanh";
/// Function head for the real inverse hyperbolic cotangent.
pub const ARCCOTH_FUNCTION_NAME: &str = "ArcCoth";

impl Expr {
    /// Creates an exact integer.
    pub fn integer(value: impl Into<BigInt>) -> Self {
        let value = value.into();
        if let Some(small) = value.to_i64() {
            return Self::from_i64(small);
        }
        Self::from_normalized_rational(BigRational::from_integer(value))
    }

    /// Creates and reduces an exact rational number.
    ///
    /// # Errors
    /// Returns ExprError::ZeroDenominator when the denominator is zero.
    pub fn rational(
        numerator: impl Into<BigInt>,
        denominator: impl Into<BigInt>,
    ) -> Result<Self, ExprError> {
        let denominator = denominator.into();
        if denominator.is_zero() {
            return Err(ExprError::ZeroDenominator);
        }
        Ok(Self::make_rational(
            BigRational::new(numerator.into(), denominator),
            Vec::new(),
        ))
    }

    /// Creates an expression from an exact rational and ensures it is reduced.
    ///
    /// # Errors
    /// Returns ExprError::ZeroDenominator if given a raw ratio with zero denominator.
    pub fn from_rational(value: BigRational) -> Result<Self, ExprError> {
        if value.denom().is_zero() {
            return Err(ExprError::ZeroDenominator);
        }
        Ok(Self::from_normalized_rational(BigRational::new(
            value.numer().clone(),
            value.denom().clone(),
        )))
    }

    /// Constructs an exact named constant, distinct from a variable with the same name.
    pub fn exact_constant(constant: ExactConstant) -> Self {
        Self::apply(constant.name(), [])
    }

    /// Creates an unevaluated symbolic function application.
    ///
    /// Arguments contribute their domain restrictions. Unary `ArcTanh` and
    /// `ArcCoth` also attach their real-domain predicates; other heads do not
    /// introduce additional conditions.
    pub fn apply(function: impl AsRef<str>, args: impl IntoIterator<Item = Expr>) -> Self {
        let args = args.into_iter();
        let kind = Inline::Function(FunctionSymbol::new(function));
        let node = match args.size_hint() {
            (len, Some(max)) if len == max => Self::inline_node(kind, len, args),
            _ => {
                let args: Vec<_> = args.collect();
                Self::inline_node(kind, args.len(), args)
            }
        };
        let ExprView::Function { function, args } = node.view() else {
            unreachable!()
        };
        let extra = Self::builtin_function_conditions(function, args);
        let conditions = Self::inherited_conditions(args, extra);
        node.with_canonical_conditions(conditions)
    }

    /// Constructs the principal real inverse tangent, with range `(-π/2, π/2)`.
    pub fn arctan(argument: Self) -> Self {
        Self::apply(ARCTAN_FUNCTION_NAME, [argument])
    }

    /// Constructs the principal real inverse cotangent, with range `(0, π)`.
    pub fn arccot(argument: Self) -> Self {
        Self::apply(ARCCOT_FUNCTION_NAME, [argument])
    }

    /// Constructs the real inverse hyperbolic tangent with its `(-1, 1)` domain guard.
    pub fn arctanh(argument: Self) -> Self {
        Self::apply(ARCTANH_FUNCTION_NAME, [argument])
    }

    /// Constructs the real inverse hyperbolic cotangent with its `|x| > 1` domain guard.
    pub fn arccoth(argument: Self) -> Self {
        Self::apply(ARCCOTH_FUNCTION_NAME, [argument])
    }

    /// Constructs the real logarithm of an absolute value, requiring a nonzero argument.
    pub fn log_abs(argument: Self) -> Self {
        Self::apply("log_abs", [argument.clone()])
            .with_domain_condition(DomainCondition::NonZero(argument))
    }

    /// Constructs a normalized commutative sum.
    ///
    /// This performs exact algebraic normalization only: flattening, rational
    /// coefficient collection, zero removal, and deterministic ordering. It
    /// does not expand products or evaluate named functions.
    pub fn add(terms: impl IntoIterator<Item = Expr>) -> Expr {
        Self::commutative(terms, Self::binary_sum, Self::normalize_sum)
    }

    fn binary_sum(a: Expr, b: Expr) -> Expr {
        if !a.conditions_free()
            || !b.conditions_free()
            || !a.simple_summand()
            || !b.simple_summand()
        {
            return Self::normalize_sum(vec![a, b]);
        }
        if a.is_zero() {
            return b;
        }
        if b.is_zero() {
            return a;
        }
        if let (Some(x), Some(y)) = (a.as_rational(), b.as_rational()) {
            return Self::from_normalized_rational(x + y);
        }
        match a.cmp(&b) {
            Ordering::Less => Self::inline_node(Inline::Add, 2, [a, b]),
            Ordering::Greater => Self::inline_node(Inline::Add, 2, [b, a]),
            Ordering::Equal => Self::inline_node(Inline::Mul, 2, [Self::from_i64(2), a]),
        }
    }

    fn simple_summand(&self) -> bool {
        match self.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) | ExprView::Function { .. } => true,
            ExprView::Pow { base, exponent } => {
                exponent.is_positive() && base.as_rational().is_none()
            }
            _ => false,
        }
    }

    fn normalize_sum(terms: Vec<Expr>) -> Expr {
        let conditions = Self::inherited_conditions(&terms, []);
        let flat = Self::flatten_associative(terms, AtomKind::Add);
        let (numeric, coefficients) =
            Self::collect_sum_coefficients(flat.into_iter().map(Self::into_value));
        let mut normalized =
            Vec::with_capacity(coefficients.len() + usize::from(!numeric.is_zero()));
        for (base, coefficient) in coefficients {
            if coefficient.is_zero() {
                continue;
            }
            // Rebuilding stripped powers can introduce guards or evaluate
            // numeric bases. Structural imports may also contain unmerged factors.
            let term = if base.can_scale_directly() {
                Self::scale_canonical_base(coefficient, base)
            } else {
                Self::normalize_product(vec![Self::from_normalized_rational(coefficient), base])
            };
            normalized.push(term);
        }
        if !numeric.is_zero() {
            normalized.push(Self::from_normalized_rational(numeric));
        }
        Self::finish_commutative(normalized, conditions, 0, Inline::Add)
    }

    fn scale_canonical_base(coeff: BigRational, base: Expr) -> Expr {
        if coeff.is_one() {
            return base;
        }
        let coefficient = Self::from_normalized_rational(coeff);
        if let ExprView::Mul(factors) = base.view() {
            return Self::inline_node(
                Inline::Mul,
                factors.len() + 1,
                std::iter::once(coefficient).chain(factors.iter().cloned()),
            );
        }
        Self::inline_node(Inline::Mul, 2, [coefficient, base])
    }

    fn can_scale_directly(&self) -> bool {
        if !self.conditions_free() {
            return false;
        }
        match self.view() {
            ExprView::Mul(factors) => Self::distinct_plain_factors(factors),
            ExprView::Add(_) => true,
            _ => self.as_rational().is_none() && self.simple_summand(),
        }
    }

    fn distinct_plain_factors(factors: &[Expr]) -> bool {
        let mut previous: Option<&Expr> = None;
        for factor in factors {
            let base = match factor.view() {
                ExprView::Symbol(_) | ExprView::Add(_) | ExprView::Function { .. } => factor,
                ExprView::Pow { base, exponent }
                    if exponent.is_positive() && base.as_rational().is_none() =>
                {
                    base
                }
                _ => return false,
            };
            if previous.is_some_and(|prev| prev >= base) {
                return false;
            }
            previous = Some(base);
        }
        true
    }

    /// Constructs a normalized commutative product.
    ///
    /// This performs exact algebraic normalization only: flattening, rational
    /// coefficient and exact-exponent collection, zero/identity
    /// handling, and deterministic ordering. It does not distribute over sums.
    pub fn mul(factors: impl IntoIterator<Item = Expr>) -> Self {
        Self::commutative(factors, Self::binary_product, Self::normalize_product)
    }

    fn commutative(
        items: impl IntoIterator<Item = Expr>,
        binary: fn(Expr, Expr) -> Expr,
        normalize: fn(Vec<Expr>) -> Expr,
    ) -> Expr {
        let mut items = items.into_iter();
        if items.size_hint().0 > 2 {
            return normalize(items.collect());
        }
        let Some(a) = items.next() else {
            return normalize(Vec::new());
        };
        let Some(b) = items.next() else {
            return normalize(vec![a]);
        };
        if let Some(c) = items.next() {
            return normalize([a, b, c].into_iter().chain(items).collect());
        }
        binary(a, b)
    }

    fn binary_product(a: Expr, b: Expr) -> Expr {
        if !a.conditions_free() || !b.conditions_free() {
            return Self::normalize_product(vec![a, b]);
        }
        if a.is_zero() || b.is_zero() {
            return Self::from_i64(0);
        }
        if a.is_one() && b.is_normal_product() {
            return b;
        }
        if b.is_one() && a.is_normal_product() {
            return a;
        }
        if let (Some(x), Some(y)) = (a.as_rational(), b.as_rational()) {
            return Self::from_normalized_rational(x * y);
        }
        if !a.simple_factor() || !b.simple_factor() {
            return Self::normalize_product(vec![a, b]);
        }
        match a.cmp(&b) {
            Ordering::Less => Self::inline_node(Inline::Mul, 2, [a, b]),
            Ordering::Greater => Self::inline_node(Inline::Mul, 2, [b, a]),
            Ordering::Equal => Self::power_node(a, 2.into()),
        }
    }

    fn simple_factor(&self) -> bool {
        matches!(
            self.view(),
            ExprView::Rational(_)
                | ExprView::Symbol(_)
                | ExprView::Add(_)
                | ExprView::Function { .. }
        )
    }

    fn is_normal_product(&self) -> bool {
        match self.view() {
            ExprView::Mul([first, rest @ ..]) if first.as_rational().is_some() => {
                !first.is_zero() && !first.is_one() && Self::distinct_plain_factors(rest)
            }
            _ => self.as_rational().is_some() || self.can_scale_directly(),
        }
    }

    fn normalize_product(factors: Vec<Expr>) -> Expr {
        let mut conditions = Self::inherited_conditions(&factors, []);
        let inherited_len = conditions.len();
        let flat = Self::flatten_associative(factors, AtomKind::Mul);
        let (mut coefficient, exponents) =
            Self::collect_product_exponents(flat.into_iter().map(Self::into_value));

        if coefficient.is_zero() {
            return Expr::make_rational(BigRational::zero(), conditions);
        }

        let mut normalized = Vec::with_capacity(exponents.len() + 1);
        for (base, exponent) in exponents {
            if exponent.is_zero() {
                if !base.is_known_nonzero() {
                    conditions.extend(DomainCondition::canonical_nonzero(&base));
                }
                continue;
            }
            let power = if exponent.denom().is_one() {
                Self::power_with_conditions(base, exponent.numer().clone(), false).unwrap_or_else(
                    |_| unreachable!("nonzero-normalization accepts integer powers"),
                )
            } else {
                Self::rational_power_with_conditions(base, exponent).unwrap_or_else(|_| {
                    unreachable!("products of defined powers have defined combined powers")
                })
            };
            if let ExprView::Rational(value) = power.view() {
                conditions.extend(power.domain_conditions().iter().cloned());
                coefficient *= value;
                if coefficient.is_zero() {
                    return Expr::make_rational(
                        BigRational::zero(),
                        Self::dedup_conditions(conditions),
                    );
                }
            } else {
                normalized.push(power);
            }
        }
        if !coefficient.is_one() {
            normalized.push(Expr::from_normalized_rational(coefficient));
        }
        if conditions.len() != inherited_len {
            conditions = Self::dedup_conditions(conditions);
        }
        Self::finish_commutative(normalized, conditions, 1, Inline::Mul)
    }

    /// Raises an expression to an exact integer power.
    ///
    /// Nested integer powers multiply their exponents, preserving all inherited
    /// conditions. A negative exponent requires the underlying base to be nonzero
    /// unless it is a known nonzero rational. Thus `(x^-1)^-1` returns `x` with
    /// the restriction `x != 0`. Non-integer rational powers stay nested.
    /// Exponent zero returns `1` with the inherited conditions.
    ///
    /// # Errors
    /// Returns [`ExprError::UndefinedZeroPower`] for zero to a non-positive power.
    pub fn pow(base: Expr, exponent: impl Into<BigInt>) -> Result<Expr, ExprError> {
        Self::power_with_conditions(base, exponent.into(), true)
    }

    /// Raises an expression to an exact rational power over the reals.
    ///
    /// The exponent is canonicalized as a reduced rational. Negative bases are
    /// permitted only for odd reduced denominators; zero is permitted only for
    /// positive exponents. Perfect rational roots are folded exactly, while
    /// non-rational algebraic roots remain exact rational-power nodes. Reduced
    /// integer exponents use [`Expr::pow`]. Non-integer exponents preserve nesting
    /// because real branch conditions can invalidate exponent multiplication.
    pub fn pow_rational(base: Expr, exponent: BigRational) -> Result<Expr, ExprError> {
        if exponent.denom().is_zero() {
            return Err(ExprError::ZeroDenominator);
        }
        let exponent = BigRational::new(exponent.numer().clone(), exponent.denom().clone());
        if exponent.denom().is_one() {
            return Self::pow(base, exponent.numer().clone());
        }
        Self::rational_power_with_conditions(base, exponent)
    }

    /// Returns the coarse structural kind of this expression.
    pub fn atom_kind(&self) -> AtomKind {
        match self.view() {
            ExprView::Rational(_) => AtomKind::Num,
            ExprView::Symbol(_) => AtomKind::Var,
            ExprView::Add(_) => AtomKind::Add,
            ExprView::Mul(_) => AtomKind::Mul,
            ExprView::Pow { .. } | ExprView::RationalPow { .. } => AtomKind::Pow,
            ExprView::Function { .. } => AtomKind::Fn,
        }
    }

    /// Returns the immediate value children. Domain-condition expressions are
    /// available separately through domain_conditions().
    pub fn children(&self) -> &[Expr] {
        match self.view() {
            ExprView::Add(children)
            | ExprView::Mul(children)
            | ExprView::Function { args: children, .. } => children,
            ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                std::slice::from_ref(base)
            }
            ExprView::Rational(_) | ExprView::Symbol(_) => &[],
        }
    }

    /// Lazily iterates over each distinct stored value node and condition operand once.
    pub fn subexprs(&self) -> UniqueSubexprIter<'_> {
        UniqueSubexprIter {
            pending: vec![self],
            visited: HashSet::new(),
            target_mask: 0,
            skip_bound_roots: false,
        }
    }

    /// Whether this node is a valid indexed algebraic root `Root(p, k)` or
    /// `ComplexRoot(p, k)` whose univariate rational polynomial `p` binds its
    /// dummy variable.
    ///
    /// Excludes `Root(x, n)` with bare symbol `x` and `n != 0`, which denotes an
    /// ordinary symbolic `n`-th root.
    pub fn is_indexed_algebraic_root(&self) -> bool {
        let ExprView::Function {
            function,
            args: [polynomial, index],
        } = self.view()
        else {
            return false;
        };
        if !matches!(function.name(), "Root" | "ComplexRoot")
            || !index.domain_conditions().is_empty()
        {
            return false;
        }
        let Some(idx) = index
            .as_rational()
            .filter(|n| n.is_integer())
            .and_then(ToPrimitive::to_usize)
        else {
            return false;
        };
        if polynomial.as_symbol().is_some() && idx != 0 {
            return false;
        }
        if !polynomial.is_unguarded_polynomial() {
            return false;
        }
        let mut dummy: Option<&Symbol> = None;
        for node in polynomial.subexprs() {
            if let ExprView::Symbol(symbol) = node.view() {
                if let Some(existing) = dummy {
                    if existing != symbol {
                        return false;
                    }
                } else {
                    dummy = Some(symbol);
                }
            }
        }
        dummy.is_some()
    }

    /// Lazily iterates over free symbol nodes in this expression and its domain
    /// conditions, skipping bound dummy variables inside indexed `Root`/`ComplexRoot`.
    pub fn free_symbols_iter(&self) -> impl Iterator<Item = &Symbol> + '_ {
        let mut nodes = self.subexprs();
        nodes.skip_bound_roots = self.has_root_head();
        nodes.filter_map(|node| match node.view() {
            ExprView::Symbol(symbol) => Some(symbol),
            _ => None,
        })
    }

    /// Returns true when `symbol` appears free in this expression or its domain
    /// conditions, ignoring bound dummy variables inside indexed `Root`/`ComplexRoot`.
    pub fn contains_symbol(&self, symbol: &Symbol) -> bool {
        let target_mask = symbol.bloom_mask();
        if self.sym_mask() & target_mask != target_mask {
            return false;
        }
        let mut nodes = self.subexprs();
        nodes.target_mask = target_mask;
        nodes.skip_bound_roots = self.has_root_head();
        nodes.any(|node| node.as_symbol() == Some(symbol))
    }

    /// Visits each distinct stored value node and condition operand once.
    pub fn visit_unique(&self, mut visitor: impl FnMut(&Expr)) {
        for expr in self.subexprs() {
            visitor(expr);
        }
    }

    /// Counts distinct value nodes reachable from this expression, including
    /// nodes referenced by domain conditions.
    pub fn node_count(&self) -> usize {
        self.subexprs().count()
    }

    /// Estimates owned heap bytes reachable through the immutable DAG.
    ///
    /// The estimate includes node allocations, child/condition slices, symbol
    /// text, and large integer limbs. It omits allocator metadata and may
    /// overcount shared strings or undercount private big-number internals.
    pub fn estimated_size_bytes(&self) -> usize {
        let mut nodes = self.subexprs();
        let mut total = 0usize;
        while let Some(expr) = nodes.next() {
            total = total.saturating_add(expr.node_storage_bytes());
            // A wrapper exposes the same children as its inner allocation,
            // which can also be held by other wrappers or explicit DAG edges.
            let inner = expr.unconditioned();
            if !expr.shares_value_node(inner) && nodes.mark_visited(inner) {
                total = total.saturating_add(inner.node_storage_bytes());
            }
        }
        total
    }

    /// Returns the exact rational value when this node is rational.
    pub fn as_rational(&self) -> Option<&BigRational> {
        match self.view() {
            ExprView::Rational(value) => Some(value),
            _ => None,
        }
    }

    /// Returns whether this expression has the exact rational value zero.
    pub fn is_zero(&self) -> bool {
        self.as_rational().is_some_and(Zero::is_zero)
    }

    /// Returns the symbol when this node is a symbol.
    pub fn as_symbol(&self) -> Option<&Symbol> {
        match self.view() {
            ExprView::Symbol(symbol) => Some(symbol),
            _ => None,
        }
    }

    /// Adds a domain restriction without changing the expression value.
    pub fn with_domain_condition(&self, condition: DomainCondition) -> Self {
        self.with_conditions([condition])
    }

    /// Adds domain restrictions without changing the expression value.
    pub fn with_conditions(&self, extra: impl IntoIterator<Item = DomainCondition>) -> Self {
        let extra = Self::canonical_conditions(extra.into_iter().collect());
        self.with_merged_conditions(extra)
    }

    fn with_merged_conditions(&self, extra: Vec<DomainCondition>) -> Self {
        if extra.is_empty() {
            return self.clone();
        }
        let conditions = Self::merge_conditions(extra, [self]);
        if conditions.as_slice() == self.domain_conditions() {
            return self.clone();
        }
        self.unconditioned()
            .clone()
            .with_canonical_conditions(conditions)
    }

    /// Returns this expression with every attached and nested domain condition removed.
    ///
    /// Call this only when intentionally discarding domain guards (e.g., for algebraic display).
    pub fn without_conditions(&self) -> Self {
        self.strip_conditions_for_algebraic()
    }

    /// Returns this expression with every domain condition removed.
    ///
    /// Unlike `value_only`, this helper inspects the cached descendant flag, so
    /// it cannot skip a nested restriction merely because the current node has
    /// no conditions of its own. Algebraic mode calls it explicitly.
    pub(crate) fn strip_conditions_for_algebraic(&self) -> Expr {
        self.stripped(StripMode::Algebraic)
    }

    /// Reconstructs an expression node from its structural variant and exact
    /// domain conditions without re-evaluating or attaching default guards.
    pub fn from_structure(
        structure: ExprStructure,
        conditions: Vec<DomainCondition>,
    ) -> Result<Self, ExprStructureError> {
        let node = match structure {
            ExprStructure::Rational(value) => Self::from_normalized_rational(value),
            ExprStructure::Symbol(symbol) => Self::symbol(symbol),
            ExprStructure::Add(terms) => {
                Self::validate_commutative_structure("Add", &terms, AtomKind::Add)?;
                Self::inline_node(Inline::Add, terms.len(), terms)
            }
            ExprStructure::Mul(factors) => {
                Self::validate_commutative_structure("Mul", &factors, AtomKind::Mul)?;
                Self::inline_node(Inline::Mul, factors.len(), factors)
            }
            ExprStructure::Pow { base, exponent } => {
                Self::validate_pow_structure(&base, &exponent, &conditions)?;
                Self::power_node(base, exponent)
            }
            ExprStructure::RationalPow { base, exponent } => {
                Self::validate_rational_pow_structure(&base, &exponent)?;
                Self::rational_power_node(base, exponent)
            }
            ExprStructure::Function { function, args } => {
                Self::inline_node(Inline::Function(function), args.len(), args)
            }
        };
        Ok(node.with_canonical_conditions(Self::canonical_conditions(conditions)))
    }

    fn validate_pow_structure(
        base: &Expr,
        exponent: &BigInt,
        conditions: &[DomainCondition],
    ) -> Result<(), ExprStructureError> {
        if exponent.is_zero() || exponent.is_one() {
            return Err(ExprStructureError::TrivialIntegerPower);
        }
        if let ExprView::Rational(value) = base.view()
            && value.is_zero()
            && (exponent.is_positive()
                || !conditions
                    .iter()
                    .any(|c| matches!(c, DomainCondition::NonZero(expr) if expr == base)))
        {
            return Err(ExprStructureError::InvalidNumericPower);
        }
        Ok(())
    }

    fn validate_rational_pow_structure(
        base: &Expr,
        exponent: &BigRational,
    ) -> Result<(), ExprStructureError> {
        if exponent.denom() <= &BigInt::one() {
            return Err(ExprStructureError::IntegerRationalPower);
        }
        if let ExprView::Rational(value) = base.view()
            && (value.is_zero()
                || (value.is_negative() && (exponent.denom() % BigInt::from(2u8)).is_zero()))
        {
            return Err(ExprStructureError::InvalidNumericPower);
        }
        Ok(())
    }

    fn validate_commutative_structure(
        kind: &'static str,
        operands: &[Expr],
        associative_kind: AtomKind,
    ) -> Result<(), ExprStructureError> {
        if operands.len() < 2 {
            return Err(ExprStructureError::ArityTooSmall { kind });
        }
        if operands
            .iter()
            .any(|operand| operand.atom_kind() == associative_kind)
        {
            return Err(ExprStructureError::NestedAssociative { kind });
        }
        if operands.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(ExprStructureError::UnsortedOperands { kind });
        }
        Ok(())
    }

    fn make_rational(value: BigRational, conditions: Vec<DomainCondition>) -> Self {
        Self::from_normalized_rational(value).with_canonical_conditions(conditions)
    }

    fn is_one(&self) -> bool {
        matches!(self.view(), ExprView::Rational(value) if value.is_one())
    }
    fn is_known_nonzero(&self) -> bool {
        matches!(self.view(), ExprView::Rational(value) if !value.is_zero())
    }

    fn inherited_conditions<'a>(
        exprs: impl IntoIterator<Item = &'a Expr>,
        extra: impl IntoIterator<Item = DomainCondition>,
    ) -> Vec<DomainCondition> {
        Self::merge_conditions(
            Self::canonical_conditions(extra.into_iter().collect()),
            exprs,
        )
    }

    fn merge_conditions<'a>(
        mut conditions: Vec<DomainCondition>,
        exprs: impl IntoIterator<Item = &'a Expr>,
    ) -> Vec<DomainCondition> {
        let mut merged = false;
        for expr in exprs {
            let inherited = expr.domain_conditions();
            if inherited.is_empty() || inherited == conditions {
                continue;
            }
            if conditions.is_empty() {
                conditions = inherited.to_vec();
                continue;
            }
            merged = true;
            conditions.extend_from_slice(inherited);
        }
        if merged {
            Self::dedup_conditions(conditions)
        } else {
            conditions
        }
    }

    fn canonical_conditions(conditions: Vec<DomainCondition>) -> Vec<DomainCondition> {
        if conditions.is_empty() {
            return Vec::new();
        }
        let mut pending = conditions;
        let mut seen = BTreeSet::new();
        let mut normalized = Vec::new();
        while let Some(condition) = pending.pop() {
            if !seen.insert(condition.clone()) {
                continue;
            }
            for operand in condition.operands() {
                Self::collect_nested_conditions(operand, &mut normalized);
            }
            match condition {
                DomainCondition::NonZero(value) => {
                    let inner = value.strip_conditions_for_algebraic();
                    if let Some(atom) = inner.normalize_nonzero(&mut pending) {
                        normalized.push(DomainCondition::NonZero(atom));
                    }
                }
                predicate => normalized.push(predicate),
            }
        }
        Self::dedup_conditions(normalized)
    }

    fn dedup_conditions(mut conditions: Vec<DomainCondition>) -> Vec<DomainCondition> {
        if conditions.len() < 2 {
            return conditions;
        }
        conditions.sort_unstable();
        conditions.dedup();
        // NonZero operands are already stripped. Predicates retain a unique
        // wrapper but distinct wrappers of the same value collapse to that value.
        let first = conditions.partition_point(|c| matches!(c, DomainCondition::NonZero(_)));
        if !conditions[first..]
            .iter()
            .any(|c| c.operands().iter().any(|e| !e.conditions_free()))
        {
            return conditions;
        }
        let mut predicates = BTreeMap::new();
        for condition in conditions.drain(first..) {
            let DomainCondition::Predicate { name, args } = &condition else {
                unreachable!()
            };
            let stripped = DomainCondition::Predicate {
                name: name.clone(),
                args: args
                    .iter()
                    .map(Self::strip_conditions_for_algebraic)
                    .collect(),
            };
            predicates
                .entry(stripped.clone())
                .and_modify(|stored| *stored = stripped)
                .or_insert(condition);
        }
        conditions.extend(predicates.into_values());
        conditions
    }

    fn collect_nested_conditions(expr: &Expr, pending: &mut Vec<DomainCondition>) {
        if expr.conditions_free() {
            return;
        }
        expr.visit_unique(|node| {
            pending.extend(node.domain_conditions().iter().cloned());
        });
    }

    fn normalize_nonzero(&self, pending: &mut Vec<DomainCondition>) -> Option<Expr> {
        use DomainCondition::NonZero;
        match self.view() {
            ExprView::Rational(value) if !value.is_zero() => None,
            ExprView::Mul(factors) => {
                pending.extend(factors.iter().cloned().map(NonZero));
                None
            }
            // Both power node types exclude zero exponents by construction.
            ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                pending.push(NonZero(base.clone()));
                None
            }
            ExprView::Add(terms) => {
                self.primitive_nonzero_sum(terms, |factor| pending.push(NonZero(factor)))
            }
            _ => Some(self.clone()),
        }
    }

    fn guard_monomial(&self) -> nonzero::Monomial<&Expr> {
        let factors = match self.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(self),
        };
        let mut coefficient = BigRational::one();
        let mut powers = BTreeMap::<_, BigInt>::new();
        for factor in factors {
            match factor.view() {
                ExprView::Rational(value) => coefficient *= value,
                ExprView::Pow { base, exponent } => *powers.entry(base).or_default() += exponent,
                // Fractional powers stay opaque: never combine their exponents.
                _ => *powers.entry(factor).or_default() += 1,
            }
        }
        nonzero::Monomial {
            coefficient,
            powers,
        }
    }

    fn flatten_associative(mut pending: Vec<Expr>, kind: AtomKind) -> Vec<Expr> {
        if pending.iter().all(|expr| expr.atom_kind() != kind) {
            return pending;
        }
        let mut flat = Vec::with_capacity(pending.len());
        while let Some(expr) = pending.pop() {
            if expr.atom_kind() == kind {
                pending.extend(expr.children().iter().cloned());
            } else {
                flat.push(expr);
            }
        }
        flat
    }

    fn collect_sum_coefficients(
        terms: impl Iterator<Item = Expr>,
    ) -> (BigRational, BTreeMap<Expr, BigRational>) {
        let mut numeric = BigRational::zero();
        let mut coefficients = BTreeMap::<Expr, BigRational>::new();
        for term in terms {
            if let ExprView::Rational(value) = term.view() {
                numeric += value;
                continue;
            }
            let (coefficient, base) = Self::coefficient_and_base(term);
            if base.is_one() {
                numeric += coefficient;
            } else {
                Self::accumulate(&mut coefficients, base, coefficient);
            }
        }
        (numeric, coefficients)
    }

    fn accumulate(map: &mut BTreeMap<Expr, BigRational>, base: Expr, value: BigRational) {
        use std::collections::btree_map::Entry;
        match map.entry(base) {
            Entry::Vacant(slot) => {
                slot.insert(value);
            }
            Entry::Occupied(mut slot) => *slot.get_mut() += value,
        }
    }

    fn collect_product_exponents(
        factors: impl Iterator<Item = Expr>,
    ) -> (BigRational, BTreeMap<Expr, BigRational>) {
        let mut coefficient = BigRational::one();
        let mut exponents = BTreeMap::new();
        for factor in factors {
            match factor.view() {
                ExprView::Rational(value) => coefficient *= value,
                ExprView::Pow { base, exponent } => Self::accumulate(
                    &mut exponents,
                    base.clone(),
                    BigRational::from_integer(exponent.clone()),
                ),
                ExprView::RationalPow { base, exponent } => {
                    Self::accumulate(&mut exponents, base.clone(), exponent.clone())
                }
                _ => Self::accumulate(&mut exponents, factor, BigRational::one()),
            }
        }
        (coefficient, exponents)
    }

    fn finish_commutative(
        mut terms: Vec<Expr>,
        conditions: Vec<DomainCondition>,
        identity: i64,
        kind: Inline,
    ) -> Expr {
        if terms.len() >= PARALLEL_TERM_THRESHOLD {
            terms.par_sort_unstable();
        } else {
            terms.sort_unstable();
        }
        match terms.len() {
            0 => Self::from_i64(identity).with_canonical_conditions(conditions),
            1 => terms
                .pop()
                .expect("length was checked")
                .with_merged_conditions(conditions),
            _ => Self::inline_node(kind, terms.len(), terms).with_canonical_conditions(conditions),
        }
    }

    fn coefficient_and_base(term: Expr) -> (BigRational, Expr) {
        if let ExprView::Mul([first, rest @ ..]) = term.view()
            && let Some(coefficient) = first.as_rational()
        {
            let base = match rest {
                [] => Self::from_i64(1),
                [base] => Self::value_only(base),
                _ => Self::inline_node(Inline::Mul, rest.len(), rest.iter().cloned()),
            };
            return (coefficient.clone(), base);
        }
        (BigRational::one(), term)
    }

    fn into_value(self) -> Expr {
        if self.domain_conditions().is_empty() {
            self
        } else {
            self.value_only()
        }
    }

    fn value_only(&self) -> Expr {
        self.stripped(StripMode::Value)
    }

    fn stripped(&self, mode: StripMode) -> Expr {
        self.strip_with_memo(mode, &mut None)
    }

    fn strip_with_memo(&self, mode: StripMode, memo: &mut Option<HashMap<usize, Expr>>) -> Expr {
        if self.conditions_free()
            || (mode == StripMode::Value && self.domain_conditions().is_empty())
        {
            return self.clone();
        }
        let shared = self.shared_node_id();
        if let Some(id) = shared
            && let Some(result) = memo.as_ref().and_then(|cache| cache.get(&id))
        {
            return result.clone();
        }
        let mut strip = |child: &Expr| child.strip_with_memo(mode, memo);
        let normalized = match self.view() {
            ExprView::Add(children) if mode != StripMode::Exact => {
                Self::add(children.iter().map(strip))
            }
            ExprView::Mul(children) if mode != StripMode::Exact => {
                Self::mul(children.iter().map(strip))
            }
            _ if self.unconditioned().conditions_free() => return self.unconditioned().clone(),
            ExprView::Add(children) => {
                Self::inline_node(Inline::Add, children.len(), children.iter().map(strip))
            }
            ExprView::Mul(children) => {
                Self::inline_node(Inline::Mul, children.len(), children.iter().map(strip))
            }
            ExprView::Pow { base, exponent } => Self::power_node(strip(base), exponent.clone()),
            ExprView::RationalPow { base, exponent } => {
                Self::rational_power_node(strip(base), exponent.clone())
            }
            ExprView::Function { function, args } => Self::inline_node(
                Inline::Function(function.clone()),
                args.len(),
                args.iter().map(strip),
            ),
            ExprView::Rational(_) | ExprView::Symbol(_) => return self.unconditioned().clone(),
        };
        let result = match mode {
            StripMode::Algebraic => normalized.stripped(StripMode::Exact),
            StripMode::Value if !normalized.domain_conditions().is_empty() => {
                normalized.value_only()
            }
            _ => normalized,
        };
        if let Some(id) = shared {
            memo.get_or_insert_with(HashMap::new)
                .insert(id, result.clone());
        }
        result
    }

    fn power_with_conditions(
        base: Expr,
        exponent: BigInt,
        reject_undefined: bool,
    ) -> Result<Expr, ExprError> {
        if exponent.is_one() {
            return Ok(base);
        }
        if exponent.is_zero() {
            if base.is_zero() && reject_undefined {
                return Err(ExprError::UndefinedZeroPower);
            }
            let extra = base
                .is_zero()
                .then(|| DomainCondition::NonZero(base.clone()));
            return Ok(Self::from_i64(1)
                .with_canonical_conditions(Self::inherited_conditions([&base], extra)));
        }

        if let ExprView::Rational(value) = base.view() {
            if value.is_zero() {
                if exponent.is_negative() {
                    if reject_undefined {
                        return Err(ExprError::UndefinedZeroPower);
                    }
                    let conditions = DomainCondition::canonical_nonzero(&base);
                    return Ok(
                        Expr::power_node(base, exponent).with_canonical_conditions(conditions)
                    );
                }
                return Ok(base);
            }
            if let Some(powered) = Self::rational_integer_power(value, &exponent) {
                return Ok(Expr::make_rational(
                    powered,
                    base.domain_conditions().to_vec(),
                ));
            }
        } else if let ExprView::Pow {
            base: inner,
            exponent: power,
        } = base.view()
        {
            // Structural imports can carry guards only on the inner expression.
            let mut conditions = base.domain_conditions().to_vec();
            Self::collect_nested_conditions(inner, &mut conditions);
            let inner = inner.without_conditions();
            if exponent.is_negative() && !inner.is_known_nonzero() {
                conditions.extend(DomainCondition::canonical_nonzero(&inner));
            }
            let conditions = Self::dedup_conditions(conditions);
            let combined = power * exponent;
            if combined.is_one() || (inner.is_zero() && combined.is_positive()) {
                return Ok(inner.with_canonical_conditions(conditions));
            }
            return Ok(Self::power_node(inner, combined).with_canonical_conditions(conditions));
        }
        let conditions = if exponent.is_negative() && !base.is_known_nonzero() {
            DomainCondition::canonical_nonzero(&base)
        } else {
            base.domain_conditions().to_vec()
        };
        Ok(Expr::power_node(base, exponent).with_canonical_conditions(conditions))
    }

    fn rational_power_with_conditions(
        base: Expr,
        exponent: BigRational,
    ) -> Result<Expr, ExprError> {
        let numerator = exponent.numer();
        let denominator = exponent.denom();
        let denominator_is_even = (denominator % BigInt::from(2u8)).is_zero();
        let exponent_expression = Expr::from_normalized_rational(exponent.clone());

        if let ExprView::Rational(value) = base.view() {
            if value.is_zero() && !numerator.is_positive() {
                return Err(ExprError::UndefinedZeroPower);
            }
            if value.is_negative() && denominator_is_even {
                return Err(ExprError::NegativeBaseEvenDenominator);
            }
        }

        let mut extra = Vec::new();
        Self::push_rational_power_conditions(
            &base,
            exponent_expression,
            numerator,
            denominator_is_even,
            &mut extra,
        );
        let conditions = Self::inherited_conditions([&base], extra);

        if let ExprView::Rational(value) = base.view()
            && let Some(root) = exact_rational_nth_root(value, denominator)
        {
            let root = Expr::from_normalized_rational(root);
            return Self::pow(root, numerator.clone())
                .map(|result| result.with_merged_conditions(conditions));
        }
        Ok(Self::rational_power_node(base, exponent).with_canonical_conditions(conditions))
    }

    fn rational_integer_power(value: &BigRational, exponent: &BigInt) -> Option<BigRational> {
        let power = exponent.magnitude().to_u32()?;
        Some(if exponent.is_negative() {
            BigRational::new(value.denom().pow(power), value.numer().pow(power))
        } else {
            BigRational::new(value.numer().pow(power), value.denom().pow(power))
        })
    }

    fn push_rational_power_conditions(
        base: &Expr,
        exponent_expression: Expr,
        numerator: &BigInt,
        denominator_is_even: bool,
        conditions: &mut Vec<DomainCondition>,
    ) {
        if matches!(base.view(), ExprView::Rational(_)) {
            return;
        }
        conditions.push(DomainCondition::predicate(
            REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
            [base.clone(), exponent_expression],
        ));
        if denominator_is_even {
            conditions.push(DomainCondition::predicate(
                REAL_RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [base.clone()],
            ));
        }
        if numerator.is_negative() && !base.is_known_nonzero() {
            conditions.push(DomainCondition::NonZero(base.clone()));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StripMode {
    // Algebraic normalization removes guards at all depths, including any
    // reintroduced during product normalization. Exact only drops wrappers.
    Algebraic,
    Exact,
    // The value projection stops at children without top-level guards.
    Value,
}

impl ExprView<'_> {
    const fn discriminant(&self) -> u8 {
        match self {
            Self::Rational(_) => 0,
            Self::Symbol(_) => 1,
            Self::Add(_) => 2,
            Self::Mul(_) => 3,
            Self::Pow { .. } => 4,
            Self::RationalPow { .. } => 5,
            Self::Function { .. } => 6,
        }
    }

    fn hash_kind<H: Hasher>(self, state: &mut H) {
        self.discriminant().hash(state);
        match self {
            Self::Rational(value) => hash_big_rational(value, state),
            Self::Symbol(symbol) => symbol.hash(state),
            Self::Add(children) | Self::Mul(children) => children.hash(state),
            Self::Pow { base, exponent } => {
                base.hash(state);
                exponent.hash(state);
            }
            Self::RationalPow { base, exponent } => {
                base.hash(state);
                hash_big_rational(exponent, state);
            }
            Self::Function { function, args } => {
                function.hash(state);
                args.hash(state);
            }
        }
    }
}

impl Expr {
    /// Compares two expression DAGs structurally, memoizing deep pointer pairs.
    /// Equality compares reduced rational components directly without cross products.
    fn structural_cmp<const ORDERED: bool>(
        &self,
        other: &Self,
        depth: usize,
        seen: &mut Option<HashSet<(usize, usize)>>,
    ) -> Ordering {
        use ExprView::*;

        if self.shares_value_node(other) {
            return Ordering::Equal;
        }
        if !ORDERED {
            if self.sym_mask() != other.sym_mask()
                || self.domain_conditions().len() != other.domain_conditions().len()
            {
                return Ordering::Less;
            }
            let (left, right) = (self.cached_hash(), other.cached_hash());
            if left != 0 && right != 0 && left != right {
                return Ordering::Less;
            }
        }
        if depth >= 4
            && !seen
                .get_or_insert_with(HashSet::new)
                .insert((self.value_node_id(), other.value_node_id()))
        {
            return Ordering::Equal;
        }
        let next = depth + 1;
        let kind = match (self.view(), other.view()) {
            (Rational(x), Rational(y)) => cmp_big_rational::<ORDERED>(x, y),
            (Symbol(x), Symbol(y)) => x.cmp(y),
            (Add(x), Add(y)) | (Mul(x), Mul(y)) => Self::cmp_children::<ORDERED>(x, y, next, seen),
            (
                Pow {
                    base: x,
                    exponent: m,
                },
                Pow {
                    base: y,
                    exponent: n,
                },
            ) => x
                .structural_cmp::<ORDERED>(y, next, seen)
                .then_with(|| m.cmp(n)),
            (
                RationalPow {
                    base: x,
                    exponent: m,
                },
                RationalPow {
                    base: y,
                    exponent: n,
                },
            ) => x
                .structural_cmp::<ORDERED>(y, next, seen)
                .then_with(|| cmp_big_rational::<ORDERED>(m, n)),
            (
                Function {
                    function: f,
                    args: x,
                },
                Function {
                    function: g,
                    args: y,
                },
            ) => f
                .cmp(g)
                .then_with(|| Self::cmp_children::<ORDERED>(x, y, next, seen)),
            (x, y) => x.discriminant().cmp(&y.discriminant()),
        };
        kind.then_with(|| {
            compare_slices(
                self.domain_conditions(),
                other.domain_conditions(),
                |left, right| {
                    use DomainCondition::{NonZero, Predicate};
                    match (left, right) {
                        (NonZero(x), NonZero(y)) => x.structural_cmp::<ORDERED>(y, next, seen),
                        (NonZero(_), Predicate { .. }) => Ordering::Less,
                        (Predicate { .. }, NonZero(_)) => Ordering::Greater,
                        (Predicate { name: f, args: x }, Predicate { name: g, args: y }) => f
                            .cmp(g)
                            .then_with(|| Self::cmp_children::<ORDERED>(x, y, next, seen)),
                    }
                },
            )
        })
    }

    fn cmp_children<const ORDERED: bool>(
        a: &[Expr],
        b: &[Expr],
        depth: usize,
        seen: &mut Option<HashSet<(usize, usize)>>,
    ) -> Ordering {
        if !ORDERED && a.len() != b.len() {
            return Ordering::Less;
        }
        compare_slices(a, b, |x, y| x.structural_cmp::<ORDERED>(y, depth, seen))
    }
}

fn compare_slices<T>(a: &[T], b: &[T], mut cmp: impl FnMut(&T, &T) -> Ordering) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        let order = cmp(x, y);
        if !order.is_eq() {
            return order;
        }
    }
    a.len().cmp(&b.len())
}

/// Exact non-recursive ordering for reduced `BigRational` values (positive denominators).
/// Avoids `num-rational 0.4`'s recursive continued-fraction `Ratio::cmp` stack overflow.
fn cmp_big_rational<const ORDERED: bool>(a: &BigRational, b: &BigRational) -> Ordering {
    if a.denom() == b.denom() {
        return a.numer().cmp(b.numer());
    }
    if !ORDERED {
        return Ordering::Less;
    }
    let sign = a.numer().sign().cmp(&b.numer().sign());
    if !sign.is_eq() {
        return sign;
    }
    if let (Some(an), Some(ad), Some(bn), Some(bd)) = (
        a.numer().to_i64(),
        a.denom().to_i64(),
        b.numer().to_i64(),
        b.denom().to_i64(),
    ) {
        return (i128::from(an) * i128::from(bd)).cmp(&(i128::from(bn) * i128::from(ad)));
    }
    (a.numer() * b.denom()).cmp(&(b.numer() * a.denom()))
}

/// Exact non-recursive hashing for reduced `BigRational` values.
/// Avoids `num-rational 0.4`'s recursive Euclidean `Ratio::hash` stack overflow.
fn hash_big_rational<H: Hasher>(value: &BigRational, state: &mut H) {
    value.numer().hash(state);
    value.denom().hash(state);
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_value(f, 0)?;
        if !self.domain_conditions().is_empty() {
            f.write_str(" where ")?;
            for (index, condition) in self.domain_conditions().iter().enumerate() {
                if index > 0 {
                    f.write_str(" and ")?;
                }
                let (name, args) = match condition {
                    DomainCondition::NonZero(value) => ("nonzero", std::slice::from_ref(value)),
                    DomainCondition::Predicate { name, args } => (name.as_ref(), args.as_ref()),
                };
                display::application(name, args, f, Self::fmt_value)?;
            }
        }
        Ok(())
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Self) -> bool {
        self.structural_cmp::<false>(other, 0, &mut None).is_eq()
    }
}
impl Eq for Expr {}
impl PartialOrd for Expr {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Expr {
    fn cmp(&self, other: &Self) -> Ordering {
        self.structural_cmp::<true>(other, 0, &mut None)
    }
}
impl Hash for Expr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.structural_hash().hash(state);
    }
}

impl Expr {
    fn fmt_value(&self, f: &mut fmt::Formatter<'_>, parent_precedence: u8) -> fmt::Result {
        let parenthesize = self.precedence() < parent_precedence;
        if parenthesize {
            f.write_char('(')?;
        }
        match self.view() {
            ExprView::Rational(value) => display::rational(value, f)?,
            ExprView::Symbol(symbol) => f.write_str(symbol.name())?,
            ExprView::Add(terms) => {
                for (index, term) in terms.iter().enumerate() {
                    let (coefficient, factors) = term.split_add_term();
                    display::term(coefficient, factors, index == 0, f, Self::fmt_value)?;
                }
            }
            ExprView::Mul(factors) => {
                let (coefficient, rest) = Self::split_product(factors);
                display::term(coefficient, rest, true, f, Self::fmt_value)?;
            }
            ExprView::Pow { base, exponent } => {
                base.fmt_value(f, 4)?;
                f.write_char('^')?;
                display::integer(exponent, f)?;
            }
            ExprView::RationalPow { base, exponent } => {
                base.fmt_value(f, 4)?;
                f.write_str("^(")?;
                display::rational(exponent, f)?;
                f.write_char(')')?;
            }
            ExprView::Function { function, args } => {
                if args.is_empty()
                    && let Some(constant) = ExactConstant::from_name(function.name())
                {
                    f.write_str(constant.name())?;
                } else {
                    display::application(function.name(), args, f, Self::fmt_value)?;
                }
            }
        }
        if parenthesize {
            f.write_char(')')?;
        }
        Ok(())
    }

    fn split_add_term(&self) -> (Option<&BigRational>, &[Expr]) {
        match self.view() {
            ExprView::Rational(value) => (Some(value), &[]),
            ExprView::Mul(items) => Self::split_product(items),
            _ => (None, std::slice::from_ref(self)),
        }
    }

    fn split_product(items: &[Expr]) -> (Option<&BigRational>, &[Expr]) {
        if let [first, rest @ ..] = items
            && let Some(value) = first.as_rational()
        {
            (Some(value), rest)
        } else {
            (None, items)
        }
    }

    fn precedence(&self) -> u8 {
        match self.view() {
            ExprView::Add(_) => 1,
            ExprView::Mul(_) => 2,
            ExprView::Pow { .. } | ExprView::RationalPow { .. } => 3,
            ExprView::Rational(_) | ExprView::Symbol(_) | ExprView::Function { .. } => 4,
        }
    }

    fn structural_hash(&self) -> u64 {
        let cached = self.cached_hash();
        if cached != 0 {
            return cached;
        }
        let mut hasher = DefaultHasher::new();
        self.view().hash_kind(&mut hasher);
        self.domain_conditions().hash(&mut hasher);
        self.cache_hash(hasher.finish())
    }

    fn builtin_function_conditions(
        function: &FunctionSymbol,
        args: &[Expr],
    ) -> Vec<DomainCondition> {
        match (function.name(), args) {
            (ARCTANH_FUNCTION_NAME, [argument]) => vec![DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            )],
            (ARCCOTH_FUNCTION_NAME, [argument]) => vec![DomainCondition::predicate(
                REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            )],
            _ => Vec::new(),
        }
    }
}

/// Lazily iterates over each distinct stored value node and condition operand once.
#[derive(Debug)]
pub struct UniqueSubexprIter<'a> {
    pending: Vec<&'a Expr>,
    visited: HashSet<usize>,
    target_mask: u64,
    skip_bound_roots: bool,
}

impl<'a> UniqueSubexprIter<'a> {
    fn mark_visited(&mut self, expr: &'a Expr) -> bool {
        self.visited.insert(expr.value_node_id())
    }

    fn enqueue_children(&mut self, expr: &'a Expr) {
        let children = if self.skip_bound_roots && expr.is_indexed_algebraic_root() {
            &[][..]
        } else {
            expr.children()
        };
        let candidates = children.iter().chain(
            expr.domain_conditions()
                .iter()
                .flat_map(DomainCondition::operands),
        );
        let mask = self.target_mask;
        if mask == 0 {
            self.pending.extend(candidates);
        } else {
            self.pending
                .extend(candidates.filter(|child| child.sym_mask() & mask == mask));
        }
    }
}

impl<'a> Iterator for UniqueSubexprIter<'a> {
    type Item = &'a Expr;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(expr) = self.pending.pop() {
            if !self.mark_visited(expr) {
                continue;
            }
            self.enqueue_children(expr);
            return Some(expr);
        }
        None
    }
}

impl FusedIterator for UniqueSubexprIter<'_> {}
