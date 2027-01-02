//! Linear secret sharing, Shamir reconstruction and single-use Beaver preprocessing.

use std::collections::BTreeSet;

use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_algebra::modular::{Zp64, finite_field::PrimeField};

use super::CommitmentError;

/// The first column multiplies the secret; the other columns multiply independent masks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearSecretSharing {
    field: PrimeField,
    rows: Vec<Vec<u64>>,
}

impl LinearSecretSharing {
    pub fn new(field: PrimeField, rows: Vec<Vec<u64>>) -> Result<Self, CommitmentError> {
        let columns = rows.first().map_or(0, Vec::len);
        if columns == 0
            || rows
                .iter()
                .any(|r| r.len() != columns || !canonical(field, r))
        {
            return Err(CommitmentError::Parameters);
        }
        Ok(Self { field, rows })
    }

    /// Masks must be independent uniform field elements for the privacy guarantee.
    pub fn share(&self, secret: u64, masks: &[u64]) -> Result<Vec<u64>, CommitmentError> {
        if masks.len() + 1 != self.rows[0].len()
            || !canonical(self.field, masks)
            || secret >= self.field.characteristic()
        {
            return Err(CommitmentError::Parameters);
        }
        Ok(self
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .zip(std::iter::once(&secret).chain(masks))
                    .fold(0, |sum, (&a, &b)| {
                        self.field.add(sum, self.field.multiply(a, b))
                    })
            })
            .collect())
    }

    /// The view is independent of the secret iff its secret column lies in the span
    /// of its random columns, so all affine shifts of the uniform image coincide.
    pub fn is_private(&self, coalition: &[usize]) -> Result<bool, CommitmentError> {
        let masks = self.coalition_matrix(coalition, 1, false)?;
        let all = self.coalition_matrix(coalition, 0, false)?;
        Ok(masks.try_rank()? == all.try_rank()?)
    }

    /// Reconstructs iff the selected rows span the secret coordinate vector.
    pub fn reconstruct(&self, coalition: &[(usize, u64)]) -> Result<Option<u64>, CommitmentError> {
        let parties: Vec<_> = coalition.iter().map(|&(party, _)| party).collect();
        if coalition
            .iter()
            .any(|&(_, v)| v >= self.field.characteristic())
        {
            return Err(CommitmentError::Shares);
        }
        let matrix = self.coalition_matrix(&parties, 0, true)?;
        let mut target = vec![0; self.rows[0].len()];
        target[0] = 1;
        Ok(matrix.solve(&target).map(|lambda| {
            lambda.iter().zip(coalition).fold(0, |sum, (&l, &(_, v))| {
                self.field.add(sum, self.field.multiply(l, v))
            })
        }))
    }

    fn coalition_matrix(
        &self,
        parties: &[usize],
        start: usize,
        transpose: bool,
    ) -> Result<SparseMatrixZp64, CommitmentError> {
        if parties.iter().any(|&p| p >= self.rows.len())
            || parties.iter().collect::<BTreeSet<_>>().len() != parties.len()
        {
            return Err(CommitmentError::Shares);
        }
        let columns = self.rows[0].len() - start;
        let (n, m) = if transpose {
            (columns, parties.len())
        } else {
            (parties.len(), columns)
        };
        let entries = parties.iter().enumerate().flat_map(|(i, &p)| {
            self.rows[p][start..]
                .iter()
                .enumerate()
                .map(move |(j, &v)| if transpose { (j, i, v) } else { (i, j, v) })
        });
        Ok(SparseMatrixZp64::from_triplets(
            Zp64::new(self.field.characteristic()).unwrap(),
            n,
            m,
            entries,
        )
        .unwrap())
    }
}

/// Shamir sharing at points `1, …, n`, with degree at most `threshold - 1`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Shamir {
    field: PrimeField,
    threshold: usize,
    parties: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShamirShare {
    pub point: u64,
    pub value: u64,
}

impl Shamir {
    pub fn new(
        field: PrimeField,
        threshold: usize,
        parties: usize,
    ) -> Result<Self, CommitmentError> {
        if !(1..=parties).contains(&threshold) || parties as u64 >= field.characteristic() {
            return Err(CommitmentError::Parameters);
        }
        Ok(Self {
            field,
            threshold,
            parties,
        })
    }

    /// Masks are the ascending nonconstant coefficients; choose them uniformly and independently.
    pub fn share(&self, secret: u64, masks: &[u64]) -> Result<Vec<ShamirShare>, CommitmentError> {
        if masks.len() != self.threshold - 1
            || !canonical(self.field, masks)
            || secret >= self.field.characteristic()
        {
            return Err(CommitmentError::Parameters);
        }
        Ok((1..=self.parties as u64)
            .map(|point| {
                let inner = masks.iter().rev().fold(0, |sum, &c| {
                    self.field.add(c, self.field.multiply(point, sum))
                });
                ShamirShare {
                    point,
                    value: self.field.add(secret, self.field.multiply(point, inner)),
                }
            })
            .collect())
    }

    pub fn reconstruct(&self, shares: &[ShamirShare]) -> Result<u64, CommitmentError> {
        if shares.len() < self.threshold {
            return Err(CommitmentError::Shares);
        }
        let points: Vec<_> = shares.iter().map(|s| s.point).collect();
        self.check_points(&points)?;
        if shares
            .iter()
            .any(|s| s.value >= self.field.characteristic())
        {
            return Err(CommitmentError::Shares);
        }
        let (basis, extra) = shares.split_at(self.threshold);
        let interpolate = |x| lagrange(self.field, basis, x);
        if extra.iter().any(|s| interpolate(s.point) != s.value) {
            return Err(CommitmentError::Shares);
        }
        Ok(interpolate(0))
    }

    /// Distinct nonzero points give a full-rank random-coefficient Vandermonde
    /// block: the first k columns are `diag(points)` times a Vandermonde.
    pub fn verifies_uniform_privacy(&self, points: &[u64]) -> Result<bool, CommitmentError> {
        self.check_points(points)?;
        Ok(points.len() < self.threshold)
    }

    /// Dealer preprocessing: a, b and all three polynomial masks must be independently uniform.
    pub fn beaver_triple(
        &self,
        a: u64,
        b: u64,
        masks: [&[u64]; 3],
    ) -> Result<BeaverTriple, CommitmentError> {
        Ok(BeaverTriple {
            scheme: *self,
            a: self.share(a, masks[0])?,
            b: self.share(b, masks[1])?,
            c: self.share(self.field.multiply(a, b), masks[2])?,
        })
    }

    /// The online phase opens only d=x−a and e=y−b and returns shares of
    /// `c + d b + e a + d e`. All input shares must be in party order.
    pub fn multiply_with_triple(
        &self,
        triple: BeaverTriple,
        x: &[ShamirShare],
        y: &[ShamirShare],
    ) -> Result<Vec<ShamirShare>, CommitmentError> {
        if triple.scheme != *self {
            return Err(CommitmentError::Shares);
        }
        let field = self.field;
        let open_mask = |input: &[ShamirShare], mask: &[ShamirShare]| {
            if input.len() != mask.len()
                || input
                    .iter()
                    .zip(mask)
                    .any(|(s, m)| s.point != m.point || s.value >= field.characteristic())
            {
                return Err(CommitmentError::Shares);
            }
            let differences: Vec<_> = input
                .iter()
                .zip(mask)
                .map(|(s, m)| ShamirShare {
                    point: s.point,
                    value: field.subtract(s.value, m.value),
                })
                .collect();
            self.reconstruct(&differences)
        };
        let (d, e) = (open_mask(x, &triple.a)?, open_mask(y, &triple.b)?);
        Ok(triple
            .a
            .into_iter()
            .zip(triple.b)
            .zip(triple.c)
            .map(|((a, b), c)| ShamirShare {
                point: c.point,
                value: field.add(
                    c.value,
                    field.add(
                        field.multiply(d, b.value),
                        field.add(field.multiply(e, a.value), field.multiply(d, e)),
                    ),
                ),
            })
            .collect())
    }

    fn check_points(&self, points: &[u64]) -> Result<(), CommitmentError> {
        if points
            .iter()
            .any(|p| !(1..=self.parties as u64).contains(p))
            || points.iter().collect::<BTreeSet<_>>().len() != points.len()
        {
            return Err(CommitmentError::Shares);
        }
        Ok(())
    }
}

/// Trusted dealer preprocessing; consuming it prevents reuse of masking values.
/// This is the algebraic semi-honest protocol, not a malicious-secure transport.
pub struct BeaverTriple {
    scheme: Shamir,
    a: Vec<ShamirShare>,
    b: Vec<ShamirShare>,
    c: Vec<ShamirShare>,
}

fn canonical(field: PrimeField, values: &[u64]) -> bool {
    values.iter().all(|&x| x < field.characteristic())
}

fn lagrange(field: PrimeField, shares: &[ShamirShare], x: u64) -> u64 {
    shares.iter().fold(0, |sum, s| {
        let (num, den) =
            shares
                .iter()
                .filter(|t| t.point != s.point)
                .fold((s.value, 1), |(n, d), t| {
                    (
                        field.multiply(n, field.subtract(x, t.point)),
                        field.multiply(d, field.subtract(s.point, t.point)),
                    )
                });
        field.add(
            sum,
            field
                .divide(num, den)
                .expect("distinct interpolation points"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shamir_two_share_views_are_uniform_and_beaver_share_products_reconstruct() {
        let field = PrimeField::new(7).unwrap();
        let scheme = Shamir::new(field, 3, 5).unwrap();
        for secret in [0, 4] {
            let views: BTreeSet<_> = (0..49)
                .map(|i| {
                    let s = scheme.share(secret, &[i / 7, i % 7]).unwrap();
                    (s[1].value, s[3].value)
                })
                .collect();
            assert_eq!(views.len(), 49);
        }
        assert_eq!(scheme.verifies_uniform_privacy(&[2, 4]), Ok(true));
        assert_eq!(scheme.verifies_uniform_privacy(&[2, 4, 5]), Ok(false));
        let x = scheme.share(3, &[5, 6]).unwrap();
        let y = scheme.share(4, &[4, 2]).unwrap();
        let triple = scheme
            .beaver_triple(2, 5, [&[4, 3], &[1, 0], &[3, 1]])
            .unwrap();
        let product = scheme.multiply_with_triple(triple, &x, &y).unwrap();
        assert_eq!(
            scheme.reconstruct(&[product[0], product[2], product[4]]),
            Ok(5)
        );
    }

    #[test]
    fn linear_sharing_rank_detects_authorized_and_private_coalitions() {
        let f = PrimeField::new(7).unwrap();
        let lss = LinearSecretSharing::new(f, vec![vec![0, 1], vec![1, 1], vec![0, 2]]).unwrap();
        let s = lss.share(5, &[4]).unwrap();
        assert_eq!(lss.is_private(&[0, 2]), Ok(true));
        assert_eq!(lss.reconstruct(&[(0, s[0]), (2, s[2])]), Ok(None));
        assert_eq!(lss.is_private(&[1, 2]), Ok(false));
        assert_eq!(lss.reconstruct(&[(1, s[1]), (2, s[2])]), Ok(Some(5)));
    }
}
