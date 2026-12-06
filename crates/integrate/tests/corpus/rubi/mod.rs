mod algebraic;
mod circular;
mod direct;
mod transcendental;
mod witnesses;

use symrs_core::Expr;

pub fn cases() -> Vec<(String, Expr)> {
    let mut result = direct::cases();
    result.extend(algebraic::cases());
    result.extend(circular::cases());
    result.extend(transcendental::cases());
    result.extend(witnesses::cases());
    result
}
