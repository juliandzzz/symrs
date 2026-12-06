//! Exact symbolic expressions, borrowed views, and domain conditions.
//!
//! Use [`Expr::add`], [`Expr::mul`], [`Expr::pow`], and [`Expr::pow_rational`]
//! to construct canonical sums, products, and powers.

#![allow(clippy::mutable_key_type)] // Expr's OnceLock is a derived hash cache; equality and ordering ignore its state.

use std::{
    borrow::Borrow,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashSet, hash_map::DefaultHasher},
    convert::Infallible,
    fmt::{self, Write as _},
    hash::{Hash, Hasher},
    iter::FusedIterator,
    mem::size_of,
    str::FromStr,
    sync::{Arc, OnceLock},
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

mod display;
mod rational_roots;

const REAL_RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE: &str = "symrs::math::real_nonnegative";

#[cfg(test)]
mod tests;

/// Creates a symbolic variable.
pub fn sym(name: &str) -> Expr {
    Expr::symbol(name)
}

/// Creates an exact integer.
pub fn int(value: i64) -> Expr {
    Expr::integer(value)
}

/// Creates an exact rational, rejecting a zero denominator.
pub fn rat(num: i64, den: i64) -> Result<Expr, ExprError> {
    Expr::rational(num, den)
}

/// An immutable exact symbolic expression backed by a reference-counted DAG.
///
/// Cloning an expression is constant-time. Algebraic constructors preserve
/// sharing of existing subexpressions, flatten associative sums/products, and
/// collect exact rational coefficients. Independently constructed equal nodes
/// remain structurally equal but are not necessarily pointer-identical.
#[derive(Clone)]
pub struct Expr(Arc<Node>);

impl From<i64> for Expr {
    fn from(value: i64) -> Self {
        Self::integer(value)
    }
}

impl From<&Expr> for Expr {
    fn from(value: &Expr) -> Self {
        value.clone()
    }
}

impl From<i32> for Expr {
    fn from(value: i32) -> Self {
        Self::integer(value)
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
}

/// Errors raised when constructing exact expressions.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ExprError {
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

/// The name of a symbolic function. Function semantics are supplied separately.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FunctionSymbol(Arc<str>);

impl FunctionSymbol {
    /// Creates a function head from its name.
    pub fn new(name: impl AsRef<str>) -> Self {
        Self(Arc::from(name.as_ref()))
    }
    /// Returns the function name.
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for FunctionSymbol {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for FunctionSymbol {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for FunctionSymbol {
    fn from(name: &str) -> Self {
        Self::new(name)
    }
}

impl From<String> for FunctionSymbol {
    fn from(name: String) -> Self {
        Self::new(name)
    }
}

impl From<&String> for FunctionSymbol {
    fn from(name: &String) -> Self {
        Self::new(name)
    }
}

impl fmt::Display for FunctionSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An exact named mathematical constant represented symbolically.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ExactConstant {
    /// Euler's number, conventionally written E.
    EulerNumber,
    /// The circle constant, conventionally written Pi.
    Pi,
    /// The imaginary unit, conventionally written I.
    ImaginaryUnit,
}

impl ExactConstant {
    /// Returns the canonical symbolic name for this constant.
    pub fn name(self) -> &'static str {
        match self {
            Self::EulerNumber => "E",
            Self::Pi => "Pi",
            Self::ImaginaryUnit => "I",
        }
    }

    /// Recognizes a canonical exact-constant name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "E" => Some(Self::EulerNumber),
            "Pi" => Some(Self::Pi),
            "I" => Some(Self::ImaginaryUnit),
            _ => None,
        }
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
        Self::make_rational(BigRational::from_integer(value.into()), Vec::new())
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

    /// Creates an expression from a rational that is already reduced.
    pub fn from_normalized_rational(value: BigRational) -> Self {
        Self::make_rational(value, Vec::new())
    }

    /// Creates a symbol with the given name.
    pub fn symbol(name: impl AsRef<str>) -> Self {
        Self::make(ExprKind::Symbol(Symbol::new(name)), Vec::new())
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
        let args = args.into_iter().collect::<Vec<_>>();
        let function = FunctionSymbol::new(function);
        let extra_conditions = Self::builtin_function_conditions(&function, args.as_slice());
        let conditions = Self::inherited_conditions(args.iter(), extra_conditions);
        Self::make(
            ExprKind::Function(function, args.into_boxed_slice()),
            conditions,
        )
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
        let terms = terms.into_iter().collect::<Vec<_>>();
        let conditions = Expr::inherited_conditions(terms.iter(), []);
        let flat = Self::flatten_associative(terms, |kind| match kind {
            ExprKind::Add(terms) => Some(terms),
            _ => None,
        });
        let (numeric, coefficients) =
            Self::collect_sum_coefficients(flat.into_iter().map(|term| Self::value_only(&term)));

        let mut normalized =
            Vec::with_capacity(coefficients.len() + usize::from(!numeric.is_zero()));
        for (base, coefficient) in coefficients {
            if !coefficient.is_zero() {
                normalized.push(Self::mul([
                    Expr::from_normalized_rational(coefficient),
                    base,
                ]));
            }
        }
        if !numeric.is_zero() {
            normalized.push(Expr::from_normalized_rational(numeric));
        }
        Self::finish_commutative(normalized, conditions, BigRational::zero, ExprKind::Add)
    }

    /// Constructs a normalized commutative product.
    ///
    /// This performs exact algebraic normalization only: flattening, rational
    /// coefficient and exact-exponent collection, zero/identity
    /// handling, and deterministic ordering. It does not distribute over sums.
    pub fn mul(factors: impl IntoIterator<Item = Expr>) -> Self {
        let factors = factors.into_iter().collect::<Vec<_>>();
        let mut conditions = Expr::inherited_conditions(factors.iter(), []);
        let flat = Self::flatten_associative(factors, |kind| match kind {
            ExprKind::Mul(factors) => Some(factors),
            _ => None,
        });
        let (mut coefficient, exponents) = Self::collect_product_exponents(
            flat.into_iter().map(|factor| Self::value_only(&factor)),
        );

        if coefficient.is_zero() {
            return Expr::make_rational(BigRational::zero(), conditions);
        }

        let mut normalized = Vec::with_capacity(exponents.len() + 1);
        for (base, exponent) in exponents {
            if exponent.is_zero() {
                if !base.is_known_nonzero() {
                    conditions.push(DomainCondition::NonZero(base));
                }
                continue;
            }
            let power = if exponent.denom().is_one() {
                Self::power_with_conditions(
                    base.clone(),
                    exponent.numer().clone(),
                    base.domain_conditions().to_vec(),
                    false,
                )
                .unwrap_or_else(|_| unreachable!("nonzero-normalization accepts integer powers"))
            } else {
                Self::rational_power_with_conditions(
                    base.clone(),
                    exponent,
                    base.domain_conditions().to_vec(),
                )
                .unwrap_or_else(|_| {
                    unreachable!("products of defined powers have defined combined powers")
                })
            };
            if let ExprKind::Rational(value) = &power.0.kind {
                conditions.extend(power.domain_conditions().iter().cloned());
                coefficient *= value;
                if coefficient.is_zero() {
                    return Expr::make_rational(BigRational::zero(), conditions);
                }
            } else {
                normalized.push(power);
            }
        }
        if !coefficient.is_one() {
            normalized.push(Expr::from_normalized_rational(coefficient));
        }
        Self::finish_commutative(normalized, conditions, BigRational::one, ExprKind::Mul)
    }

    /// Raises an expression to an exact integer power.
    ///
    /// Negative powers and exponent-zero identities add a nonzero condition
    /// unless the base is a known nonzero rational.
    ///
    /// # Errors
    /// Returns ExprError::UndefinedZeroPower for zero to a non-positive power.
    pub fn pow(base: Expr, exponent: impl Into<BigInt>) -> Result<Expr, ExprError> {
        let exponent = exponent.into();
        Self::power_with_conditions(
            base.clone(),
            exponent,
            base.domain_conditions().to_vec(),
            true,
        )
    }

    /// Raises an expression to an exact rational power over the reals.
    ///
    /// The exponent is canonicalized as a reduced rational. Negative bases are
    /// permitted only for odd reduced denominators; zero is permitted only for
    /// positive exponents. Perfect rational roots are folded exactly, while
    /// non-rational algebraic roots remain exact rational-power nodes. Nested
    /// powers are deliberately not flattened because real branch conditions
    /// can make nested-power multiplication invalid.
    pub fn pow_rational(base: Expr, exponent: BigRational) -> Result<Expr, ExprError> {
        if exponent.denom().is_zero() {
            return Err(ExprError::ZeroDenominator);
        }
        let exponent = BigRational::new(exponent.numer().clone(), exponent.denom().clone());
        if exponent.denom().is_one() {
            return Self::pow(base, exponent.numer().clone());
        }
        Self::rational_power_with_conditions(
            base.clone(),
            exponent,
            base.domain_conditions().to_vec(),
        )
    }

    /// Returns a symbolic view without exposing storage details.
    pub fn view(&self) -> ExprView<'_> {
        match &self.0.kind {
            ExprKind::Rational(value) => ExprView::Rational(value),
            ExprKind::Symbol(symbol) => ExprView::Symbol(symbol),
            ExprKind::Add(children) => ExprView::Add(children),
            ExprKind::Mul(children) => ExprView::Mul(children),
            ExprKind::Pow(base, exponent) => ExprView::Pow { base, exponent },
            ExprKind::RationalPow(base, exponent) => ExprView::RationalPow { base, exponent },
            ExprKind::Function(function, args) => ExprView::Function { function, args },
        }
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
        match &self.0.kind {
            ExprKind::Add(children) | ExprKind::Mul(children) => children,
            ExprKind::Pow(base, _) => std::slice::from_ref(base),
            ExprKind::RationalPow(base, _) => std::slice::from_ref(base),
            ExprKind::Function(_, args) => args,
            ExprKind::Rational(_) | ExprKind::Symbol(_) => &[],
        }
    }

    /// Returns the complete canonical set of restrictions on this expression.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.0.conditions
    }

    /// Lazily iterates over each distinct stored value node and condition operand once.
    pub fn subexprs(&self) -> UniqueSubexprIter<'_> {
        UniqueSubexprIter {
            pending: vec![self],
            visited: HashSet::new(),
        }
    }

    /// Lazily iterates over symbol nodes in this expression and its domain conditions.
    pub fn free_symbols_iter(&self) -> impl Iterator<Item = &Symbol> + '_ {
        self.subexprs().filter_map(|node| match node.view() {
            ExprView::Symbol(symbol) => Some(symbol),
            _ => None,
        })
    }

    /// Returns true when `symbol` appears anywhere in this expression or its domain conditions.
    pub fn contains_symbol(&self, symbol: &Symbol) -> bool {
        self.free_symbols_iter()
            .any(|candidate| candidate == symbol)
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
        self.subexprs().fold(0usize, |total, expr| {
            total.saturating_add(expr.node_storage_bytes())
        })
    }

    /// Returns true when both handles reference the same value node.
    /// Structural equality does not require pointer identity.
    pub fn shares_value_node(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Returns the exact rational value when this node is rational.
    pub fn as_rational(&self) -> Option<&BigRational> {
        match &self.0.kind {
            ExprKind::Rational(value) => Some(value),
            _ => None,
        }
    }

    /// Returns whether this expression has the exact rational value zero.
    pub fn is_zero(&self) -> bool {
        self.as_rational().is_some_and(Zero::is_zero)
    }

    /// Returns the symbol when this node is a symbol.
    pub fn as_symbol(&self) -> Option<&Symbol> {
        match &self.0.kind {
            ExprKind::Symbol(symbol) => Some(symbol),
            _ => None,
        }
    }

    /// Adds a domain restriction without changing the expression value.
    pub fn with_domain_condition(&self, condition: DomainCondition) -> Self {
        self.with_conditions([condition])
    }

    /// Adds domain restrictions without changing the expression value.
    pub fn with_conditions(&self, extra: impl IntoIterator<Item = DomainCondition>) -> Self {
        let mut conditions = self.domain_conditions().to_vec();
        conditions.extend(extra);
        let conditions = Self::canonical_conditions(conditions);
        if conditions.as_slice() == self.domain_conditions() {
            return self.clone();
        }
        Self::make(self.0.kind.clone(), conditions)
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
        if self.0.conditions_free {
            return self.clone();
        }
        let normalized = match &self.0.kind {
            ExprKind::Rational(value) => Expr::from_normalized_rational(value.clone()),
            ExprKind::Symbol(symbol) => Expr::symbol(symbol.name()),
            ExprKind::Add(children) => {
                Self::add(children.iter().map(Self::strip_conditions_for_algebraic))
            }
            ExprKind::Mul(children) => {
                Self::mul(children.iter().map(Self::strip_conditions_for_algebraic))
            }
            ExprKind::Pow(base, exponent) => Expr::make(
                ExprKind::Pow(Self::strip_conditions_for_algebraic(base), exponent.clone()),
                Vec::new(),
            ),
            ExprKind::RationalPow(base, exponent) => Expr::make(
                ExprKind::RationalPow(Self::strip_conditions_for_algebraic(base), exponent.clone()),
                Vec::new(),
            ),
            ExprKind::Function(function, args) => Expr::make(
                ExprKind::Function(
                    function.clone(),
                    args.iter()
                        .map(Self::strip_conditions_for_algebraic)
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                ),
                Vec::new(),
            ),
        };
        Self::strip_conditions(&normalized)
    }

    /// Reconstructs an expression node from its structural variant and exact
    /// domain conditions without re-evaluating or attaching default guards.
    pub fn from_structure(
        structure: ExprStructure,
        conditions: Vec<DomainCondition>,
    ) -> Result<Self, ExprStructureError> {
        let kind = match structure {
            ExprStructure::Rational(value) => ExprKind::Rational(value),
            ExprStructure::Symbol(symbol) => ExprKind::Symbol(symbol),
            ExprStructure::Add(terms) => {
                Self::validate_commutative_structure("Add", &terms, |k| {
                    matches!(k, ExprKind::Add(_))
                })?;
                ExprKind::Add(terms.into_boxed_slice())
            }
            ExprStructure::Mul(factors) => {
                Self::validate_commutative_structure("Mul", &factors, |k| {
                    matches!(k, ExprKind::Mul(_))
                })?;
                ExprKind::Mul(factors.into_boxed_slice())
            }
            ExprStructure::Pow { base, exponent } => {
                Self::validate_pow_structure(&base, &exponent, &conditions)?;
                ExprKind::Pow(base, exponent)
            }
            ExprStructure::RationalPow { base, exponent } => {
                Self::validate_rational_pow_structure(&base, &exponent)?;
                ExprKind::RationalPow(base, exponent)
            }
            ExprStructure::Function { function, args } => {
                ExprKind::Function(function, args.into_boxed_slice())
            }
        };
        Ok(Self::make(kind, conditions))
    }

    fn validate_pow_structure(
        base: &Expr,
        exponent: &BigInt,
        conditions: &[DomainCondition],
    ) -> Result<(), ExprStructureError> {
        if exponent.is_zero() || exponent.is_one() {
            return Err(ExprStructureError::TrivialIntegerPower);
        }
        if let ExprKind::Rational(value) = &base.0.kind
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
        if let ExprKind::Rational(value) = &base.0.kind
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
        is_same_kind: fn(&ExprKind) -> bool,
    ) -> Result<(), ExprStructureError> {
        if operands.len() < 2 {
            return Err(ExprStructureError::ArityTooSmall { kind });
        }
        if operands.iter().any(|operand| is_same_kind(&operand.0.kind)) {
            return Err(ExprStructureError::NestedAssociative { kind });
        }
        if operands.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(ExprStructureError::UnsortedOperands { kind });
        }
        Ok(())
    }

    fn make(kind: ExprKind, conditions: Vec<DomainCondition>) -> Self {
        let conditions = Self::canonical_conditions(conditions);
        let conditions_free = conditions.is_empty() && kind.children_are_condition_free();
        Self(Arc::new(Node {
            kind,
            conditions: conditions.into_boxed_slice(),
            conditions_free,
            hash: OnceLock::new(),
        }))
    }

    fn make_rational(value: BigRational, conditions: Vec<DomainCondition>) -> Self {
        Self::make(ExprKind::Rational(value), conditions)
    }

    fn inherited_conditions<'a>(
        exprs: impl IntoIterator<Item = &'a Expr>,
        extra: impl IntoIterator<Item = DomainCondition>,
    ) -> Vec<DomainCondition> {
        let mut conditions = extra.into_iter().collect::<Vec<_>>();
        for expr in exprs {
            conditions.extend(expr.domain_conditions().iter().cloned());
        }
        Self::canonical_conditions(conditions)
    }

    fn is_one(&self) -> bool {
        matches!(&self.0.kind, ExprKind::Rational(value) if value.is_one())
    }
    fn is_exact_zero(&self) -> bool {
        matches!(&self.0.kind, ExprKind::Rational(value) if value.is_zero())
    }
    fn is_known_nonzero(&self) -> bool {
        matches!(&self.0.kind, ExprKind::Rational(value) if !value.is_zero())
    }

    fn canonical_conditions(conditions: Vec<DomainCondition>) -> Vec<DomainCondition> {
        if conditions.is_empty() {
            return Vec::new();
        }
        let mut pending = conditions;
        let mut seen = BTreeSet::new();
        let mut by_value = BTreeMap::<DomainCondition, DomainCondition>::new();
        while let Some(condition) = pending.pop() {
            if !seen.insert(condition.clone()) {
                continue;
            }
            let stripped = match &condition {
                DomainCondition::NonZero(value) => {
                    Self::collect_nested_conditions(value, &mut pending);
                    DomainCondition::NonZero(value.strip_conditions_for_algebraic())
                }
                DomainCondition::Predicate { name, args } => {
                    let stripped_args = args
                        .iter()
                        .map(|argument| {
                            Self::collect_nested_conditions(argument, &mut pending);
                            argument.strip_conditions_for_algebraic()
                        })
                        .collect::<Vec<_>>()
                        .into_boxed_slice();
                    DomainCondition::Predicate {
                        name: name.clone(),
                        args: stripped_args,
                    }
                }
            };
            match by_value.entry(stripped.clone()) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(condition);
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    if *slot.get() != condition {
                        slot.insert(stripped);
                    }
                }
            }
        }
        by_value.into_values().collect()
    }

    fn collect_nested_conditions(expr: &Expr, pending: &mut Vec<DomainCondition>) {
        if expr.0.conditions_free {
            return;
        }
        expr.visit_unique(|node| {
            pending.extend(node.domain_conditions().iter().cloned());
        });
    }

    fn flatten_associative(
        mut pending: Vec<Expr>,
        children: impl Fn(&ExprKind) -> Option<&[Expr]>,
    ) -> Vec<Expr> {
        let mut flat = Vec::new();
        while let Some(expr) = pending.pop() {
            if let Some(operands) = children(&expr.0.kind) {
                pending.extend(operands.iter().cloned());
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
            if let ExprKind::Rational(value) = &term.0.kind {
                numeric += value;
                continue;
            }
            let (coefficient, base) = Self::coefficient_and_base(term);
            if base.is_one() {
                numeric += coefficient;
            } else {
                *coefficients.entry(base).or_insert_with(BigRational::zero) += coefficient;
            }
        }
        (numeric, coefficients)
    }

    fn collect_product_exponents(
        factors: impl Iterator<Item = Expr>,
    ) -> (BigRational, BTreeMap<Expr, BigRational>) {
        let mut coefficient = BigRational::one();
        let mut exponents = BTreeMap::<Expr, BigRational>::new();
        for factor in factors {
            match &factor.0.kind {
                ExprKind::Rational(value) => coefficient *= value,
                ExprKind::Pow(base, exponent) => {
                    *exponents
                        .entry(base.clone())
                        .or_insert_with(BigRational::zero) +=
                        BigRational::from_integer(exponent.clone());
                }
                ExprKind::RationalPow(base, exponent) => {
                    *exponents
                        .entry(base.clone())
                        .or_insert_with(BigRational::zero) += exponent;
                }
                _ => {
                    *exponents.entry(factor).or_insert_with(BigRational::zero) +=
                        BigRational::one();
                }
            }
        }
        (coefficient, exponents)
    }

    fn finish_commutative(
        mut terms: Vec<Expr>,
        conditions: Vec<DomainCondition>,
        identity: impl FnOnce() -> BigRational,
        new_kind: fn(Box<[Expr]>) -> ExprKind,
    ) -> Expr {
        terms.sort_unstable();
        match terms.len() {
            0 => Expr::make_rational(identity(), conditions),
            1 => terms
                .pop()
                .expect("length was checked")
                .with_conditions(conditions),
            _ => Expr::make(new_kind(terms.into_boxed_slice()), conditions),
        }
    }

    fn coefficient_and_base(term: Expr) -> (BigRational, Expr) {
        if let ExprKind::Mul(factors) = &term.0.kind
            && let Some(ExprKind::Rational(coefficient)) = factors.first().map(|x| &x.0.kind)
        {
            let base = match factors.len() {
                1 => Expr::integer(1),
                2 => Self::value_only(&factors[1]),
                _ => Expr::make(
                    ExprKind::Mul(factors[1..].to_vec().into_boxed_slice()),
                    Vec::new(),
                ),
            };
            return (coefficient.clone(), base);
        }
        (BigRational::one(), term)
    }

    pub(super) fn value_only(expr: &Expr) -> Expr {
        if expr.domain_conditions().is_empty() {
            return expr.clone();
        }
        match &expr.0.kind {
            ExprKind::Rational(value) => Expr::from_normalized_rational(value.clone()),
            ExprKind::Symbol(symbol) => Expr::symbol(symbol.name()),
            ExprKind::Add(children) => {
                let normalized = Self::add(children.iter().map(Self::value_only));
                if normalized.domain_conditions().is_empty() {
                    normalized
                } else {
                    Self::value_only(&normalized)
                }
            }
            ExprKind::Mul(children) => {
                let normalized = Self::mul(children.iter().map(Self::value_only));
                if normalized.domain_conditions().is_empty() {
                    normalized
                } else {
                    Self::value_only(&normalized)
                }
            }
            ExprKind::Pow(base, exponent) => Expr::make(
                ExprKind::Pow(Self::value_only(base), exponent.clone()),
                Vec::new(),
            ),
            ExprKind::RationalPow(base, exponent) => Expr::make(
                ExprKind::RationalPow(Self::value_only(base), exponent.clone()),
                Vec::new(),
            ),
            ExprKind::Function(function, args) => Expr::make(
                ExprKind::Function(
                    function.clone(),
                    args.iter()
                        .map(Self::value_only)
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                ),
                Vec::new(),
            ),
        }
    }

    fn power_with_conditions(
        base: Expr,
        exponent: BigInt,
        mut conditions: Vec<DomainCondition>,
        reject_undefined: bool,
    ) -> Result<Expr, ExprError> {
        conditions.extend(base.domain_conditions().iter().cloned());
        if exponent.is_zero() {
            if base.is_exact_zero() {
                if reject_undefined {
                    return Err(ExprError::UndefinedZeroPower);
                }
                conditions.push(DomainCondition::NonZero(base));
                return Ok(Expr::make_rational(BigRational::one(), conditions));
            }
            if !base.is_known_nonzero() {
                conditions.push(DomainCondition::NonZero(base));
            }
            return Ok(Expr::make_rational(BigRational::one(), conditions));
        }
        if exponent.is_one() {
            return Ok(base.with_conditions(conditions));
        }

        if let ExprKind::Rational(value) = &base.0.kind {
            if value.is_zero() {
                if exponent.is_negative() {
                    if reject_undefined {
                        return Err(ExprError::UndefinedZeroPower);
                    }
                    conditions.push(DomainCondition::NonZero(base.clone()));
                    return Ok(Expr::make(ExprKind::Pow(base, exponent), conditions));
                }
                return Ok(Expr::make_rational(BigRational::zero(), conditions));
            }
            if let Some(powered) = Self::rational_integer_power(value, &exponent) {
                return Ok(Expr::make_rational(powered, conditions));
            }
        } else if exponent.is_negative() && !base.is_known_nonzero() {
            conditions.push(DomainCondition::NonZero(base.clone()));
        }
        Ok(Expr::make(ExprKind::Pow(base, exponent), conditions))
    }

    fn rational_power_with_conditions(
        base: Expr,
        exponent: BigRational,
        mut conditions: Vec<DomainCondition>,
    ) -> Result<Expr, ExprError> {
        let numerator = exponent.numer();
        let denominator = exponent.denom();
        let denominator_is_even = (denominator % BigInt::from(2u8)).is_zero();
        let exponent_expression = Expr::from_normalized_rational(exponent.clone());

        if let ExprKind::Rational(value) = &base.0.kind {
            if value.is_zero() && !numerator.is_positive() {
                return Err(ExprError::UndefinedZeroPower);
            }
            if value.is_negative() && denominator_is_even {
                return Err(ExprError::NegativeBaseEvenDenominator);
            }
        }

        conditions.extend(base.domain_conditions().iter().cloned());
        Self::push_rational_power_conditions(
            &base,
            exponent_expression,
            numerator,
            denominator_is_even,
            &mut conditions,
        );

        if let ExprKind::Rational(value) = &base.0.kind
            && let Some(root) = rational_roots::exact_rational_nth_root(value, denominator)
        {
            let root = Expr::from_normalized_rational(root);
            return Self::pow(root, numerator.clone())
                .map(|result| result.with_conditions(conditions));
        }

        Ok(Expr::make(
            ExprKind::RationalPow(base, exponent),
            conditions,
        ))
    }

    fn rational_integer_power(value: &BigRational, exponent: &BigInt) -> Option<BigRational> {
        let power = exponent.abs().to_u32()?;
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
        if matches!(&base.0.kind, ExprKind::Rational(_)) {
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

    fn strip_conditions(expr: &Expr) -> Expr {
        if expr.0.conditions_free {
            return expr.clone();
        }
        let kind = match &expr.0.kind {
            ExprKind::Rational(value) => return Expr::from_normalized_rational(value.clone()),
            ExprKind::Symbol(symbol) => return Expr::symbol(symbol.name()),
            ExprKind::Add(children) => ExprKind::Add(
                children
                    .iter()
                    .map(Self::strip_conditions)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            ExprKind::Mul(children) => ExprKind::Mul(
                children
                    .iter()
                    .map(Self::strip_conditions)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            ExprKind::Pow(base, exponent) => {
                ExprKind::Pow(Self::strip_conditions(base), exponent.clone())
            }
            ExprKind::RationalPow(base, exponent) => {
                ExprKind::RationalPow(Self::strip_conditions(base), exponent.clone())
            }
            ExprKind::Function(function, args) => ExprKind::Function(
                function.clone(),
                args.iter()
                    .map(Self::strip_conditions)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
        };
        Expr::make(kind, Vec::new())
    }
}

#[derive(Clone, Debug)]
enum ExprKind {
    Rational(BigRational),
    Symbol(Symbol),
    Add(Box<[Expr]>),
    Mul(Box<[Expr]>),
    Pow(Expr, BigInt),
    RationalPow(Expr, BigRational),
    Function(FunctionSymbol, Box<[Expr]>),
}

struct Node {
    kind: ExprKind,
    // Every constructor stores restrictions inherited from its operands, plus
    // any new restrictions introduced by normalization.
    conditions: Box<[DomainCondition]>,
    // Derived from the node and its descendants; equality and ordering ignore it.
    conditions_free: bool,
    // This cache is derived solely from immutable kind/conditions; equality
    // and ordering never depend on whether it has been initialized.
    hash: OnceLock<u64>,
}

impl ExprKind {
    fn children_are_condition_free(&self) -> bool {
        match self {
            Self::Rational(_) | Self::Symbol(_) => true,
            Self::Add(children) | Self::Mul(children) | Self::Function(_, children) => {
                children.iter().all(|child| child.0.conditions_free)
            }
            Self::Pow(base, _) | Self::RationalPow(base, _) => base.0.conditions_free,
        }
    }
}

impl ExprKind {
    const fn discriminant(&self) -> u8 {
        match self {
            Self::Rational(_) => 0,
            Self::Symbol(_) => 1,
            Self::Add(_) => 2,
            Self::Mul(_) => 3,
            Self::Pow(_, _) => 4,
            Self::RationalPow(_, _) => 5,
            Self::Function(_, _) => 6,
        }
    }
}

impl PartialEq for ExprKind {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Rational(a), Self::Rational(b)) => eq_big_rational(a, b),
            (Self::Symbol(a), Self::Symbol(b)) => a == b,
            (Self::Add(a), Self::Add(b)) | (Self::Mul(a), Self::Mul(b)) => a == b,
            (Self::Pow(ab, ae), Self::Pow(bb, be)) => ab == bb && ae == be,
            (Self::RationalPow(ab, ae), Self::RationalPow(bb, be)) => {
                ab == bb && eq_big_rational(ae, be)
            }
            (Self::Function(af, aa), Self::Function(bf, ba)) => af == bf && aa == ba,
            _ => false,
        }
    }
}

impl Eq for ExprKind {}

impl PartialOrd for ExprKind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ExprKind {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Rational(a), Self::Rational(b)) => cmp_big_rational(a, b),
            (Self::Symbol(a), Self::Symbol(b)) => a.cmp(b),
            (Self::Add(a), Self::Add(b)) | (Self::Mul(a), Self::Mul(b)) => a.cmp(b),
            (Self::Pow(ab, ae), Self::Pow(bb, be)) => ab.cmp(bb).then_with(|| ae.cmp(be)),
            (Self::RationalPow(ab, ae), Self::RationalPow(bb, be)) => {
                ab.cmp(bb).then_with(|| cmp_big_rational(ae, be))
            }
            (Self::Function(af, aa), Self::Function(bf, ba)) => af.cmp(bf).then_with(|| aa.cmp(ba)),
            _ => self.discriminant().cmp(&other.discriminant()),
        }
    }
}

impl Hash for ExprKind {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.discriminant().hash(state);
        match self {
            Self::Rational(value) => hash_big_rational(value, state),
            Self::Symbol(symbol) => symbol.hash(state),
            Self::Add(children) | Self::Mul(children) => children.hash(state),
            Self::Pow(base, exponent) => {
                base.hash(state);
                exponent.hash(state);
            }
            Self::RationalPow(base, exponent) => {
                base.hash(state);
                hash_big_rational(exponent, state);
            }
            Self::Function(function, args) => {
                function.hash(state);
                args.hash(state);
            }
        }
    }
}

/// Exact non-recursive ordering for reduced `BigRational` values (positive denominators).
/// Avoids `num-rational 0.4`'s recursive continued-fraction `Ratio::cmp` stack overflow.
fn cmp_big_rational(a: &BigRational, b: &BigRational) -> Ordering {
    if eq_big_rational(a, b) {
        return Ordering::Equal;
    }
    let sign_ord = a.numer().sign().cmp(&b.numer().sign());
    if sign_ord != Ordering::Equal {
        return sign_ord;
    }
    (a.numer() * b.denom()).cmp(&(b.numer() * a.denom()))
}

/// Exact non-recursive hashing for reduced `BigRational` values.
/// Avoids `num-rational 0.4`'s recursive Euclidean `Ratio::hash` stack overflow.
fn hash_big_rational<H: Hasher>(value: &BigRational, state: &mut H) {
    value.numer().hash(state);
    value.denom().hash(state);
}

/// Exact non-recursive equality for reduced `BigRational` values (positive denominators).
/// Avoids `num-rational 0.4`'s `Ratio::eq` -> `Ratio::cmp` recursive stack overflow.
fn eq_big_rational(a: &BigRational, b: &BigRational) -> bool {
    a.numer() == b.numer() && a.denom() == b.denom()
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
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.kind == other.0.kind && self.0.conditions == other.0.conditions)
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
        self.0
            .kind
            .cmp(&other.0.kind)
            .then_with(|| self.0.conditions.cmp(&other.0.conditions))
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
        match &self.0.kind {
            ExprKind::Rational(value) => display::rational(value, f)?,
            ExprKind::Symbol(symbol) => f.write_str(symbol.name())?,
            ExprKind::Add(terms) => {
                for (index, term) in terms.iter().enumerate() {
                    let (coefficient, factors) = term.split_add_term();
                    display::term(coefficient, factors, index == 0, f, Self::fmt_value)?;
                }
            }
            ExprKind::Mul(factors) => {
                let coefficient = factors.first().and_then(Self::as_rational);
                display::product(coefficient, factors, f, Self::fmt_value)?;
            }
            ExprKind::Pow(base, exponent) => {
                base.fmt_value(f, 4)?;
                write!(f, "^{exponent}")?;
            }
            ExprKind::RationalPow(base, exponent) => {
                base.fmt_value(f, 4)?;
                f.write_str("^(")?;
                display::rational(exponent, f)?;
                f.write_char(')')?;
            }
            ExprKind::Function(function, args) => {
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

    fn split_add_term(&self) -> (BigRational, Option<&[Expr]>) {
        match &self.0.kind {
            ExprKind::Rational(value) => (value.clone(), None),
            ExprKind::Mul(items) => match items.first().map(|x| &x.0.kind) {
                Some(ExprKind::Rational(value)) if items.len() > 1 => {
                    (value.clone(), Some(&items[1..]))
                }
                _ => (BigRational::one(), Some(std::slice::from_ref(self))),
            },
            _ => (BigRational::one(), Some(std::slice::from_ref(self))),
        }
    }

    fn precedence(&self) -> u8 {
        match &self.0.kind {
            ExprKind::Add(_) => 1,
            ExprKind::Mul(_) => 2,
            ExprKind::Pow(_, _) | ExprKind::RationalPow(_, _) => 3,
            ExprKind::Rational(_) | ExprKind::Symbol(_) | ExprKind::Function(_, _) => 4,
        }
    }

    fn structural_hash(&self) -> u64 {
        *self.0.hash.get_or_init(|| {
            let mut hasher = DefaultHasher::new();
            self.0.kind.hash(&mut hasher);
            self.0.conditions.hash(&mut hasher);
            hasher.finish()
        })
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

    fn node_storage_bytes(&self) -> usize {
        let node = &self.0;
        (size_of::<Node>() + 2 * size_of::<usize>())
            .saturating_add(Self::conditions_storage_bytes(&node.conditions))
            .saturating_add(Self::kind_storage_bytes(&node.kind))
    }

    fn conditions_storage_bytes(conditions: &[DomainCondition]) -> usize {
        let mut total = std::mem::size_of_val(conditions);
        for condition in conditions {
            if let DomainCondition::Predicate { name, args } = condition {
                total = total.saturating_add(std::mem::size_of_val(args.as_ref()));
                total = total.saturating_add(arc_str_storage_bytes(name));
            }
        }
        total
    }

    fn kind_storage_bytes(kind: &ExprKind) -> usize {
        match kind {
            ExprKind::Rational(value) => bigint_storage_bytes(value.numer())
                .saturating_add(bigint_storage_bytes(value.denom())),
            ExprKind::Symbol(symbol) => arc_str_storage_bytes(symbol.name()),
            ExprKind::Function(function, args) => std::mem::size_of_val(args.as_ref())
                .saturating_add(arc_str_storage_bytes(function.name())),
            ExprKind::Add(children) | ExprKind::Mul(children) => {
                std::mem::size_of_val(children.as_ref())
            }
            ExprKind::Pow(_, exponent) => bigint_storage_bytes(exponent),
            ExprKind::RationalPow(_, exponent) => bigint_storage_bytes(exponent.numer())
                .saturating_add(bigint_storage_bytes(exponent.denom())),
        }
    }
}

fn bigint_storage_bytes(value: &BigInt) -> usize {
    usize::try_from(value.bits().saturating_add(7) / 8).unwrap_or(usize::MAX)
}
fn arc_str_storage_bytes(value: &str) -> usize {
    value.len().saturating_add(2 * size_of::<usize>())
}

/// Lazily iterates over each distinct stored value node and condition operand once.
#[derive(Debug)]
pub struct UniqueSubexprIter<'a> {
    pending: Vec<&'a Expr>,
    visited: HashSet<usize>,
}

impl<'a> UniqueSubexprIter<'a> {
    fn mark_visited(&mut self, expr: &'a Expr) -> bool {
        self.visited.insert(Arc::as_ptr(&expr.0) as usize)
    }

    fn enqueue_children(&mut self, expr: &'a Expr) {
        self.pending.extend(expr.children());
        self.enqueue_conditions(expr.domain_conditions());
    }

    fn enqueue_conditions(&mut self, conditions: &'a [DomainCondition]) {
        for condition in conditions {
            match condition {
                DomainCondition::NonZero(value) => self.pending.push(value),
                DomainCondition::Predicate { args, .. } => self.pending.extend(args),
            }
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
