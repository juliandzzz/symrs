//! Contour charges and the quotient of local fields by total derivatives.

use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_core::Expr;

use super::{Field, Jet, OpeAlgebra, Parity};

/// An integrated local current, represented by a field before taking the quotient.
#[derive(Clone, Debug)]
#[must_use]
pub struct ContourCharge {
    current: Field,
}

impl ContourCharge {
    /// Wraps a representative; it need not already be reduced modulo derivatives.
    pub fn new(current: Field) -> Self {
        Self { current }
    }

    /// Returns the chosen current representative, not its canonical quotient class.
    pub fn current(&self) -> &Field {
        &self.current
    }

    /// Acts on an unintegrated field by the coefficient of the simple pole.
    pub fn act(&self, algebra: &OpeAlgebra, field: &Field) -> Field {
        algebra
            .ope(&self.current, field)
            .remove(&1)
            .unwrap_or_else(Field::zero)
    }

    /// Returns the graded commutator as a reduced current.
    ///
    /// The graded contour commutator is the simple pole with no additional
    /// parity factor. For an odd charge, the self-bracket is the anticommutator
    /// (twice its square).
    pub fn bracket(&self, algebra: &OpeAlgebra, other: &Self) -> Field {
        mod_total_derivative(algebra, &self.act(algebra, other.current()))
    }
}

/// Returns a canonical representative in the quotient by total derivatives.
///
/// This uses the PBW hypothesis that the generators admit a well-founded
/// additive filtration in which contraction terms strictly lower degree.
/// Within one degree and generator multiset, compare jets from the end of
/// their sorted word. The leading term of the derivative of a nonempty
/// word advances its final jet, with coefficient equal to its multiplicity.
/// This leading term uniquely determines its primitive word.
///
/// Inverting these pivots leaves only nonleading words. Every substitution
/// decreases filtration or decreases the reversed jet order at fixed
/// multiset and total derivative order (a finite set). In a nonzero finite
/// sum of derivatives the maximal leading term cannot cancel, so the
/// remainder vanishes exactly for total derivatives. The vacuum is not a
/// pivot: its derivative is zero.
pub fn mod_total_derivative(algebra: &OpeAlgebra, field: &Field) -> Field {
    reduce_field(algebra, &algebra.canonical(field), &mut BTreeMap::new())
}

/// Returns whether a local field is a total derivative.
pub fn is_total_derivative(algebra: &OpeAlgebra, field: &Field) -> bool {
    mod_total_derivative(algebra, field).is_zero()
}

fn reduce_field(
    algebra: &OpeAlgebra,
    field: &Field,
    cache: &mut BTreeMap<Vec<Jet>, Field>,
) -> Field {
    field
        .terms()
        .fold(Field::zero(), |sum, (word, coefficient)| {
            let reduced = if let Some(reduced) = cache.get(word) {
                reduced.scale(coefficient.clone())
            } else {
                let reduced = reduce_word(algebra, word, cache);
                let scaled = reduced.scale(coefficient.clone());
                cache.insert(word.to_vec(), reduced);
                scaled
            };
            sum.plus(&reduced)
        })
}

fn reduce_word(algebra: &OpeAlgebra, word: &[Jet], cache: &mut BTreeMap<Vec<Jet>, Field>) -> Field {
    let target = Field::word(word.to_vec());
    let Some((primitive, multiplicity)) = derivative_pivot(word) else {
        return target;
    };
    let inverse = Expr::from_normalized_rational(BigRational::new(1.into(), multiplicity.into()));
    let derivative = algebra.derivative(&Field::word(primitive), 1);
    assert!(
        derivative
            .terms()
            .any(|(jets, coefficient)| jets == word && coefficient == &Expr::integer(multiplicity)),
        "derivative pivot must advance the final jet with its multiplicity"
    );
    let lower = target.minus(&derivative.scale(inverse));
    reduce_field(algebra, &lower, cache)
}

fn derivative_pivot(word: &[Jet]) -> Option<(Vec<Jet>, usize)> {
    let (last, prefix) = word.split_last()?;
    let candidate = Jet {
        generator: last.generator.clone(),
        order: last.order.checked_sub(1)?,
    };
    if let Some(previous) = prefix.last()
        && (previous > &candidate
            || (previous == &candidate && candidate.generator.parity() == Parity::Fermionic))
    {
        return None;
    }

    let multiplicity = 1 + prefix
        .iter()
        .rev()
        .take_while(|jet| *jet == &candidate)
        .count();
    let mut primitive = prefix.to_vec();
    primitive.push(candidate);
    Some((primitive, multiplicity))
}
