use super::{Assumptions, Expr, Predicate};

impl Assumptions {
    pub(super) fn equality_class(&self, seed: &Expr) -> Vec<Expr> {
        let mut class = vec![seed.clone()];
        loop {
            let previous_len = class.len();
            for (predicate, truth) in &self.facts {
                if let Some((left, right)) = equality_pair(predicate, *truth) {
                    let left_present = class.iter().any(|member| member == left);
                    let right_present = class.iter().any(|member| member == right);
                    if left_present && !right_present {
                        class.push(right.clone());
                    } else if right_present && !left_present {
                        class.push(left.clone());
                    }
                }
            }
            if class.len() == previous_len {
                return class;
            }
        }
    }
}

fn equality_pair(predicate: &Predicate, truth: bool) -> Option<(&Expr, &Expr)> {
    match (predicate, truth) {
        (Predicate::Equal { left, right }, true) | (Predicate::NotEqual { left, right }, false) => {
            Some((left, right))
        }
        _ => None,
    }
}

pub(super) fn disequality_pair(predicate: &Predicate, truth: bool) -> Option<(&Expr, &Expr)> {
    match (predicate, truth) {
        (Predicate::NotEqual { left, right }, true) | (Predicate::Equal { left, right }, false) => {
            Some((left, right))
        }
        _ => None,
    }
}

pub(super) fn intersects(left: &[Expr], right: &[Expr]) -> bool {
    left.iter()
        .any(|left| right.iter().any(|right| left == right))
}
