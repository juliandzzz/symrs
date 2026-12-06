#![allow(clippy::mutable_key_type)]

//! Core expression model, matching, traversal, and rewriting for CAS.

pub mod attributes;
pub mod conditional_matching;
pub mod expr;
mod operators;
pub mod pattern;
pub mod prelude;
pub mod replacement;
pub mod rewrite;
pub mod transformer;
pub mod traversal;

pub use attributes::{
    SymbolAttribute, SymbolAttributes, SymbolAttributesIter, SymbolRegistry,
    canonicalize_attributes,
};
pub use conditional_matching::{
    ConditionalMatchOutcome, match_assignments, match_conditional, match_conditional_detailed,
    match_modulo,
};
pub use expr::{
    ARCCOT_FUNCTION_NAME, ARCCOTH_FUNCTION_NAME, ARCTAN_FUNCTION_NAME, ARCTANH_FUNCTION_NAME,
    AtomKind, DomainCondition, ExactConstant, Expr, ExprError, ExprStructure, ExprStructureError,
    ExprView, FunctionSymbol, IntoSymbol, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, Symbol, UniqueSubexprIter, int, rat, sym,
};
pub use pattern::{
    AttributeMap, Bindings, Comparison, ConditionValue, ExprHead, HeadAttributes, LocatedMatch,
    MatchError, MatchIter, MatchLimits, MatchOptions, MatchResult, Pattern, PatternCondition,
    find_all_matches, match_all_iter, match_at_site, match_pattern,
};
pub use replacement::{
    Replacement, RewriteError, RewriteRuleSpec, replace_all, replace_iter, replace_multiple,
    replace_once,
};
pub use rewrite::{AlgebraicRewrite, RewriteRule, SimplifyResult, rewrite_bottom_up, simplify};
pub use transformer::{Predicate, Transformer, expand};
pub use traversal::{free_symbols, substitute};
