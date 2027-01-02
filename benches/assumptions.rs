//! Time insertion and readback separately on a growing set of independent facts.

use std::hint::black_box;
use std::time::Instant;

use symrs::math::PredicateDecision;
use symrs::{Assumptions, Expr, Predicate};

fn main() {
    let limit = std::env::args()
        .nth(1)
        .map(|size| size.parse::<usize>().expect("positive fact count"))
        .unwrap_or(4096);
    let facts: Vec<_> = (0..limit)
        .map(|i| Predicate::positive(Expr::symbol(format!("x{i}"))))
        .collect();
    for n in std::iter::successors(Some(16usize), |n| n.checked_mul(2)).take_while(|&n| n <= limit)
    {
        let mut scope = Assumptions::new();
        let start = Instant::now();
        for fact in &facts[..n] {
            scope.assume(black_box(fact.clone()), true).unwrap();
        }
        let build = start.elapsed();
        assert_eq!(scope.len(), n);
        let start = Instant::now();
        for fact in &facts[..n] {
            assert_eq!(scope.decide(black_box(fact)), PredicateDecision::True);
        }
        println!("{n} facts: insert={build:?}, query={:?}", start.elapsed());
    }
}
