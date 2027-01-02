//! Streaming arithmetic on strictly increasing Laurent supports.

use std::{convert::Infallible, iter::FusedIterator};

use symrs_core::check_cancelled;

use super::{SeriesError, scalar};
use crate::{
    linear::RingContext,
    polynomial::ordered::{product_pairs, try_stream},
};

/// Nonzero terms in strictly increasing key order. Both inputs must already be
/// in this order, without duplicate keys. An error ends the stream.
#[derive(Debug)]
pub struct OrderedTermIter<'a, K, C, R> {
    left: &'a [(K, C)],
    right: &'a [(K, C)],
    ring: &'a R,
    subtract: bool,
}

impl<'a, K: Clone + Ord, C: Clone, R: RingContext<C>> OrderedTermIter<'a, K, C, R> {
    /// Merge two ordered supports using constant auxiliary space.
    pub fn add(left: &'a [(K, C)], right: &'a [(K, C)], ring: &'a R) -> Self {
        Self {
            left,
            right,
            ring,
            subtract: false,
        }
    }

    /// Subtract the second support from the first using constant auxiliary space.
    pub fn sub(left: &'a [(K, C)], right: &'a [(K, C)], ring: &'a R) -> Self {
        Self {
            left,
            right,
            ring,
            subtract: true,
        }
    }

    /// Stream a product for a key law monotone in each argument, e.g. addition
    /// of reversed exponents in a descending expansion.
    pub fn mul_by(
        left: &'a [(K, C)],
        right: &'a [(K, C)],
        product: impl Fn(&K, &K) -> K,
        ring: &'a R,
    ) -> impl Iterator<Item = Result<(K, C), SeriesError<R::Error>>> {
        products(left, right, product, None, ring, Ok)
    }

    fn merge<E>(
        &mut self,
        poll: impl Fn() -> Result<(), E>,
        error: impl Fn(R::Error) -> E,
    ) -> Result<Option<(K, C)>, E> {
        while !self.left.is_empty() || !self.right.is_empty() {
            poll()?;
            let (key, value) = match (self.left, self.right) {
                ([(i, a), left @ ..], [(j, b), right @ ..]) if i == j => {
                    self.left = left;
                    self.right = right;
                    let value = if self.subtract {
                        self.ring.sub(a, b)
                    } else {
                        self.ring.add(a, b)
                    };
                    (i, value.map_err(&error)?)
                }
                (_, [(j, b), right @ ..]) if self.left.first().is_none_or(|(i, _)| j < i) => {
                    self.right = right;
                    (
                        j,
                        if self.subtract {
                            self.ring.neg(b).map_err(&error)?
                        } else {
                            b.clone()
                        },
                    )
                }
                ([(i, a), left @ ..], _) => {
                    self.left = left;
                    (i, a.clone())
                }
                _ => unreachable!("at least one support is nonempty"),
            };
            if !self.ring.try_is_zero(&value).map_err(&error)? {
                return Ok(Some((key.clone(), value)));
            }
        }
        Ok(None)
    }
}

impl<'a, K: Clone + Ord, C: Clone, R: RingContext<C, Error = Infallible>>
    OrderedTermIter<'a, K, C, R>
{
    /// Addition for infallible callers that cannot report cancellation.
    pub fn add_infallible(
        left: &'a [(K, C)],
        right: &'a [(K, C)],
        ring: &'a R,
    ) -> impl Iterator<Item = (K, C)> {
        Self::add(left, right, ring).uninterrupted()
    }

    /// Subtraction for infallible callers that cannot report cancellation.
    pub fn sub_infallible(
        left: &'a [(K, C)],
        right: &'a [(K, C)],
        ring: &'a R,
    ) -> impl Iterator<Item = (K, C)> {
        Self::sub(left, right, ring).uninterrupted()
    }

    fn uninterrupted(mut self) -> impl Iterator<Item = (K, C)> {
        std::iter::from_fn(move || {
            let Ok(term) = self.merge(|| Ok::<_, Infallible>(()), std::convert::identity);
            term
        })
    }
}

impl<'a, C, R: RingContext<C>> OrderedTermIter<'a, i64, C, R> {
    /// Stream the product below `end` (exclusive), or the full product for
    /// `None`. The heap holds at most one entry per term of the shorter input.
    pub fn mul(
        left: &'a [(i64, C)],
        right: &'a [(i64, C)],
        end: Option<i64>,
        ring: &'a R,
    ) -> impl Iterator<Item = Result<(i64, C), SeriesError<R::Error>>> {
        // Only a retained, nonzero term needs to fit the output exponent type.
        products(
            left,
            right,
            |a, b| i128::from(*a) + i128::from(*b),
            end.map(i128::from),
            ring,
            |power| i64::try_from(power).map_err(|_| SeriesError::Overflow),
        )
    }
}

impl<K: Clone + Ord, C: Clone, R: RingContext<C>> Iterator for OrderedTermIter<'_, K, C, R> {
    type Item = Result<(K, C), SeriesError<R::Error>>;

    fn next(&mut self) -> Option<Self::Item> {
        let result = self.merge(
            || check_cancelled().map_err(SeriesError::Cancelled),
            SeriesError::Scalar,
        );
        if result.is_err() {
            self.left = &[];
            self.right = &[];
        }
        result.transpose()
    }
}

impl<K: Clone + Ord, C: Clone, R: RingContext<C>> FusedIterator for OrderedTermIter<'_, K, C, R> {}

fn products<'a, K, D: Ord, C, R: RingContext<C>>(
    left: &'a [(K, C)],
    right: &'a [(K, C)],
    product: impl Fn(&K, &K) -> D,
    end: Option<D>,
    ring: &'a R,
    output: impl Fn(D) -> Result<K, SeriesError<R::Error>>,
) -> impl Iterator<Item = Result<(K, C), SeriesError<R::Error>>> {
    let mut pairs = product_pairs(
        left,
        right,
        move |a, b| Ok(product(&a.0, &b.0)),
        || SeriesError::Overflow,
    )
    .peekable();
    try_stream(move || {
        while let Some(pair) = pairs.next() {
            check_cancelled()?;
            let (key, a, b) = pair?;
            if end.as_ref().is_some_and(|stop| key >= *stop) {
                break;
            }
            let mut coefficient = scalar(ring.mul(&a.1, &b.1))?;
            while let Some(Ok((_, a, b))) =
                pairs.next_if(|item| matches!(item, Ok((other,_,_)) if *other == key))
            {
                check_cancelled()?;
                let product = scalar(ring.mul(&a.1, &b.1))?;
                coefficient = scalar(ring.add(&coefficient, &product))?;
            }
            if !scalar(ring.try_is_zero(&coefficient))? {
                return Ok(Some((output(key)?, coefficient)));
            }
        }
        Ok(None)
    })
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_core::{CancellationToken, with_cancellation};

    use super::*;
    use crate::{
        PrimeField,
        linear::{CheckedRational, FieldRing},
    };

    #[test]
    fn reversed_keys_and_infallible_merges_keep_the_input_order() {
        use std::cmp::Reverse;
        let field = PrimeField::new(5).unwrap();
        let ring = FieldRing(&field);
        let left = [(Reverse(3), 2), (Reverse(1), 1)];
        let right = [(Reverse(3), 3), (Reverse(1), 1)];
        let product = OrderedTermIter::mul_by(&left, &right, |i, j| Reverse(i.0 + j.0), &ring)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(product, [(Reverse(6), 1), (Reverse(2), 1)]);
        assert!(OrderedTermIter::add_infallible(&left, &right, &ring).eq([(Reverse(1), 2)]));
        assert!(OrderedTermIter::sub_infallible(&left, &right, &ring).eq([(Reverse(3), 4)]));
    }

    #[test]
    fn merges_skip_explicit_zeros_and_cancellations() {
        let field = PrimeField::new(7).unwrap();
        let ring = FieldRing(&field);
        let left = [(-5, 6), (-2, 4), (0, 0), (1, 3), (9, 2)];
        let right = [(-4, 5), (-2, 3), (1, 3), (5, 7)];
        let sum = OrderedTermIter::add(&left, &right, &ring)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let diff = OrderedTermIter::sub(&left, &right, &ring)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(sum, [(-5, 6), (-4, 5), (1, 6), (9, 2)]);
        assert_eq!(diff, [(-5, 6), (-4, 2), (-2, 1), (9, 2)]);
    }

    #[test]
    fn product_merges_collisions_before_truncating_the_stream() {
        let field = PrimeField::new(7).unwrap();
        let ring = FieldRing(&field);
        let left = [(-3, 1), (0, 1), (3, 2)];
        let right = [(-2, 1), (1, 6)];
        let terms = |a: &[(i64, u64)], b: &[(i64, u64)], end| {
            OrderedTermIter::mul(a, b, end, &ring)
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
        };
        assert_eq!(terms(&left, &right, None), [(-5, 1), (1, 1), (4, 5)]);
        assert_eq!(terms(&right, &left, Some(4)), [(-5, 1), (1, 1)]);
        assert!(terms(&left, &[], None).is_empty());
        assert!(terms(&left, &right, Some(-5)).is_empty());
    }

    #[test]
    fn a_short_prefix_does_not_evaluate_the_cartesian_product() {
        let field = PrimeField::new(7).unwrap();
        let ring = FieldRing(&field);
        let left: Vec<_> = (0_i64..4096).map(|i| (i * 1_000_000_000, 1)).collect();
        let right: Vec<_> = (0_i64..4096).map(|i| (i, 1)).collect();
        let prefix = OrderedTermIter::mul(&left, &right, None, &ring)
            .take(4)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(prefix, [(0, 1), (1, 1), (2, 1), (3, 1)]);
    }

    #[test]
    fn exponent_overflow_is_reported_only_when_the_term_is_needed() {
        let field = PrimeField::new(7).unwrap();
        let ring = FieldRing(&field);
        let left = [(0, 2), (i64::MAX, 1)];
        let right = [(1, 3)];
        let mut terms = OrderedTermIter::mul(&left, &right, None, &ring);
        assert_eq!(terms.next(), Some(Ok((1, 6))));
        assert_eq!(terms.next(), Some(Err(SeriesError::Overflow)));
        assert_eq!(terms.next(), None);
        assert_eq!(
            OrderedTermIter::mul(&left, &right, Some(i64::MAX), &ring).count(),
            1
        );
        assert_eq!(
            OrderedTermIter::mul(&[(i64::MIN, 1)], &[(-1, 1)], None, &ring).next(),
            Some(Err(SeriesError::Overflow))
        );
    }

    #[test]
    fn arithmetic_failures_and_cancellation_stop_iteration() {
        let one = BigRational::from_integer(1.into());
        let two = BigRational::from_integer(2.into());
        let field = CheckedRational::new(|x| if *x == two { Err("two") } else { Ok(()) });
        let ring = FieldRing(&field);
        let left = [(0, one.clone()), (1, two.clone())];
        let right = [(0, one)];
        let mut product = OrderedTermIter::mul(&left, &right, None, &ring);
        assert_eq!(product.next(), Some(Ok(right[0].clone())));
        assert_eq!(product.next(), Some(Err(SeriesError::Scalar("two"))));
        assert_eq!(product.next(), None);
        let token = CancellationToken::new();
        token.cancel();
        let mut sum = OrderedTermIter::add(&left, &right, &ring);
        assert!(matches!(
            with_cancellation(&token, || sum.next()),
            Some(Err(SeriesError::Cancelled(_)))
        ));
        assert_eq!(sum.next(), None);
    }
}
