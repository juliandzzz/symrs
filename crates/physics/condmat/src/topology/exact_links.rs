//! Exact lattice Chern numbers for occupied frames over the Gaussian rationals.

use super::mesh::ordered_map;
use num_bigint::BigInt;
use num_traits::{Signed, Zero};
use symrs_algebra::complex_exact::{GaussianRational as G, GaussianRationalError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LinkError {
    #[error("expected an nx × ny mesh (both dimensions ≥ 2) of equally shaped nonempty frames")]
    MeshShape,
    #[error("singular occupied overlap on a link from site {site} along axis {axis}")]
    SingularLink { site: usize, axis: usize },
    #[error("plaquette at site {0} lies exactly on the principal-log branch cut")]
    BranchCut(usize),
    #[error("the supplied antiunitary matrix is not a unitary spinful time reversal")]
    TimeReversal,
    #[error("the supplied boundary frame at site {0} does not obey the Kramers sewing convention")]
    BoundaryGauge(usize),
    #[error(transparent)]
    Arithmetic(#[from] GaussianRationalError),
}

/// Computes the Fukui–Hatsugai–Suzuki integer without eigenvalue, phase, or rounding error.
/// Site `x + nx*y` stores a list of occupied columns, each a list of orbital amplitudes.
/// Frames need only span the occupied space (they need not be orthonormal). Positive
/// normalization of determinants drops out of all phase comparisons. Forward links use
/// `det(frame_next† frame_here)`, consistent with A = i⟨u|du⟩ and oriented axes (x,y).
/// This certifies the discrete bundle, not resolution of an underlying continuum model.
pub fn exact_chern_number(
    [nx, ny]: [usize; 2],
    frames: &[Vec<Vec<G>>],
) -> Result<BigInt, LinkError> {
    validate_mesh([nx, ny], frames)?;
    flux_defect(nx, ny, frames, true)
}

/// Fu–Kane–Mele index of the time-reversal completion of a half-zone cylinder.
/// The mesh is periodic in x (even nx); its first and last y rows are k_y=0,π.
/// On **both** boundary rows the supplied columns must occur in a Kramers gauge:
/// `u_{2j+1}(-k) = T u_{2j}(k)` and `u_{2j}(-k) = -T u_{2j+1}(k)`. Both equations
/// are checked for the supplied row-major antiunitary matrix `T = sewing · K`, with T²=−1.
/// No inversion, conserved spin, or global gauge on the full torus is assumed.
/// The mod-two difference of boundary connection and interior flux is evaluated
/// without computing logarithms; ambiguous plaquette branches are rejected.
pub fn exact_fu_kane_mele(
    [nx, ny]: [usize; 2],
    frames: &[Vec<Vec<G>>],
    sewing: &[Vec<G>],
) -> Result<u8, LinkError> {
    validate_mesh([nx, ny], frames)?;
    if !nx.is_multiple_of(2) || !frames[0].len().is_multiple_of(2) {
        return Err(LinkError::MeshShape);
    }
    validate_sewing(sewing, frames[0][0].len())?;
    for boundary in [0, (ny - 1) * nx] {
        for x in 0..nx {
            let k = &frames[boundary + x];
            let minus = &frames[boundary + (nx - x) % nx];
            for (p, q) in k.as_chunks::<2>().0.iter().zip(minus.as_chunks::<2>().0) {
                if time_reverse(&p[0], sewing) != q[1]
                    || !time_reverse(&p[1], sewing)
                        .iter()
                        .zip(&q[0])
                        .all(|(a, b)| a.clone() + b.clone() == G::zero())
                {
                    return Err(LinkError::BoundaryGauge(boundary + x));
                }
            }
        }
    }
    Ok(u8::from(
        (flux_defect(nx, ny, frames, false)? % 2_i32) != BigInt::zero(),
    ))
}

fn validate_mesh([nx, ny]: [usize; 2], frames: &[Vec<Vec<G>>]) -> Result<(), LinkError> {
    if nx < 2 || ny < 2 || nx.checked_mul(ny) != Some(frames.len()) {
        return Err(LinkError::MeshShape);
    }
    let rank = frames[0].len();
    let bands = frames[0].first().map_or(0, Vec::len);
    if rank == 0
        || rank > bands
        || frames
            .iter()
            .any(|f| f.len() != rank || f.iter().any(|c| c.len() != bands))
    {
        return Err(LinkError::MeshShape);
    }
    Ok(())
}

fn validate_sewing(u: &[Vec<G>], bands: usize) -> Result<(), LinkError> {
    if u.len() != bands || u.iter().any(|r| r.len() != bands) {
        return Err(LinkError::TimeReversal);
    }
    for a in 0..bands {
        for b in 0..bands {
            let gram = u.iter().fold(G::zero(), |sum, row| {
                sum + row[a].conjugate() * row[b].clone()
            });
            if u[a][b].clone() + u[b][a].clone() != G::zero()
                || gram != G::from_integer(i32::from(a == b))
            {
                return Err(LinkError::TimeReversal);
            }
        }
    }
    Ok(())
}

fn time_reverse(v: &[G], u: &[Vec<G>]) -> Vec<G> {
    u.iter()
        .map(|r| {
            r.iter()
                .zip(v)
                .fold(G::zero(), |sum, (a, b)| sum + a.clone() * b.conjugate())
        })
        .collect()
}

fn flux_defect(
    nx: usize,
    ny: usize,
    frames: &[Vec<Vec<G>>],
    periodic_y: bool,
) -> Result<BigInt, LinkError> {
    let right = |i: usize| i - i % nx + (i % nx + 1) % nx;
    let height = if periodic_y { ny } else { ny - 1 };
    let plaquettes = nx * height;
    let above = |i: usize| {
        if i >= (ny - 1) * nx {
            i - (ny - 1) * nx
        } else {
            i + nx
        }
    };
    let link = |site: usize, target: usize, axis| {
        overlap(&frames[target], &frames[site])?.ok_or(LinkError::SingularLink { site, axis })
    };
    let horizontal = ordered_map(frames.len(), |i| link(i, right(i), 0))?;
    let vertical = ordered_map(plaquettes, |i| link(i, above(i), 1))?;
    let mut defect = BigInt::zero();
    for i in 0..plaquettes {
        let winding = plaquette_winding(
            i,
            &horizontal[i],
            &vertical[right(i)],
            &horizontal[above(i)],
            &vertical[i],
        )?;
        defect -= winding;
    }
    Ok(defect)
}

fn plaquette_winding(
    site: usize,
    first: &G,
    second: &G,
    back: &G,
    down: &G,
) -> Result<i32, LinkError> {
    let mut product = first.clone();
    let mut winding = 0;
    for (z, reverse) in [(second, false), (back, true), (down, true)] {
        let factor = if reverse { z.conjugate() } else { z.clone() };
        let new = product.clone() * factor.clone();
        winding += argument_carry(&product, &factor, &new);
        // On the negative real ray Arg(conj z)=+π, but the reverse link has angle −π.
        if reverse && negative_real(z) {
            winding -= 1;
        }
        product = new;
    }
    if negative_real(&product) {
        return Err(LinkError::BranchCut(site));
    }
    Ok(winding)
}

fn overlap(bra: &[Vec<G>], ket: &[Vec<G>]) -> Result<Option<G>, LinkError> {
    let mut gram: Vec<Vec<_>> = bra
        .iter()
        .map(|u| {
            ket.iter()
                .map(|v| {
                    u.iter()
                        .zip(v)
                        .fold(G::zero(), |sum, (a, b)| sum + a.conjugate() * b.clone())
                })
                .collect()
        })
        .collect();
    let mut determinant = G::one();
    for j in 0..gram.len() {
        let Some(p) = (j..gram.len()).find(|&p| !gram[p][j].is_zero()) else {
            return Ok(None);
        };
        if p != j {
            gram.swap(p, j);
            determinant = -determinant;
        }
        let (before, after) = gram.split_at_mut(j + 1);
        let pivot = &before[j];
        determinant = determinant * pivot[j].clone();
        for row in after {
            if row[j].is_zero() {
                continue;
            }
            let multiple = row[j].try_div(&pivot[j])?;
            for (r, c) in row[j + 1..].iter_mut().zip(&pivot[j + 1..]) {
                *r = r.clone() - multiple.clone() * c.clone();
            }
        }
    }
    Ok(Some(determinant))
}

fn negative_real(z: &G) -> bool {
    z.imaginary_part().is_zero() && z.real_part().is_negative()
}

fn argument_carry(a: &G, b: &G, ab: &G) -> i32 {
    let positive = |z: &G| z.imaginary_part().is_positive() || negative_real(z);
    if positive(a) && positive(b) && !positive(ab) {
        1
    } else if a.imaginary_part().is_negative() && b.imaginary_part().is_negative() && positive(ab) {
        -1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skyrmion() -> Vec<Vec<Vec<G>>> {
        let n = vec![G::one(), G::zero()];
        let mut frames = vec![vec![n]; 25];
        frames[12] = vec![vec![G::zero(), G::one()]];
        for (site, phase) in [
            (13, G::one()),
            (17, G::imaginary_unit()),
            (11, -G::one()),
            (7, -G::imaginary_unit()),
        ] {
            frames[site] = vec![vec![G::one(), phase]];
        }
        frames
    }

    #[test]
    fn one_exact_flux_quantum_is_unchanged_under_multiband_frame_changes() -> Result<(), LinkError>
    {
        let line = skyrmion();
        assert_eq!(exact_chern_number([5, 5], &line)?, 1.into());
        let mut determinant_bundle = Vec::new();
        for (site, bands) in line.into_iter().enumerate() {
            let mut u = bands[0].clone();
            u.push(G::zero());
            let trivial = vec![G::zero(), G::zero(), G::one()];
            let phase = match site % 4 {
                0 => G::one(),
                1 => G::imaginary_unit(),
                2 => -G::one(),
                _ => -G::imaginary_unit(),
            };
            // Invertible, generically non-unitary change of the two occupied columns.
            let v = u
                .iter()
                .zip(&trivial)
                .map(|(a, b)| phase.clone() * a.clone() + b.clone())
                .collect();
            let w = trivial.into_iter().map(|x| x * phase.clone()).collect();
            determinant_bundle.push(if site % 2 == 0 {
                vec![v, w]
            } else {
                vec![w, v]
            });
        }
        assert_eq!(exact_chern_number([5, 5], &determinant_bundle)?, 1.into());
        let opposite = determinant_bundle
            .into_iter()
            .map(|frame| {
                frame
                    .into_iter()
                    .map(|orb| orb.iter().map(G::conjugate).collect())
                    .collect()
            })
            .collect::<Vec<_>>();
        assert_eq!(exact_chern_number([5, 5], &opposite)?, (-1).into());
        Ok(())
    }

    #[test]
    fn branch_cut_and_zero_determinant_are_errors_not_zero_indices() {
        let frame = |phase| vec![vec![G::one(), phase]];
        let i = G::imaginary_unit();
        let ring = vec![
            frame(G::one()),
            frame(i.clone()),
            frame(-i),
            frame(-G::one()),
        ];
        assert!(matches!(
            exact_chern_number([2, 2], &ring),
            Err(LinkError::BranchCut(_))
        ));
        let broken = vec![
            frame(G::one()),
            frame(-G::one()),
            frame(G::one()),
            frame(-G::one()),
        ];
        assert!(matches!(
            exact_chern_number([2, 2], &broken),
            Err(LinkError::SingularLink { .. })
        ));
    }

    #[test]
    fn kramers_sewn_half_zone_counts_a_single_skyrmion_modulo_two() -> Result<(), LinkError> {
        let nx = 6;
        let mut line = vec![vec![G::one(), G::zero()]; 36];
        let make_frames = |line: &[Vec<G>]| {
            (0..24)
                .map(|i| {
                    let k = &line[i];
                    let m = &line[((6 - i / 6) % 6) * 6 + (6 - i % 6) % 6];
                    vec![
                        vec![k[0].clone(), k[1].clone(), G::zero(), G::zero()],
                        vec![G::zero(), G::zero(), m[0].conjugate(), m[1].conjugate()],
                    ]
                })
                .collect::<Vec<_>>()
        };
        let t = [[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]]
            .map(|r| r.map(G::from_integer).to_vec());
        assert_eq!(exact_fu_kane_mele([nx, 4], &make_frames(&line), &t)?, 0);
        line[9] = vec![G::zero(), G::one()];
        for (i, p) in [
            (10, G::one()),
            (15, G::imaginary_unit()),
            (8, -G::one()),
            (3, -G::imaginary_unit()),
        ] {
            line[i][1] = p;
        }
        let mut frames = make_frames(&line);
        assert_eq!(exact_fu_kane_mele([nx, 4], &frames, &t)?, 1);
        // Interior occupied subspaces may mix spin. Couple one orbital across spin by a continuous, small rotation.
        let c = G::from_integer(399).try_div(&G::from_integer(401))?;
        let s = G::from_integer(40).try_div(&G::from_integer(401))?;
        for orbital in &mut frames[9] {
            let (a, b) = (orbital[1].clone(), orbital[3].clone());
            orbital[1] = c.clone() * a.clone() - s.clone() * b.clone();
            orbital[3] = s.clone() * a + c.clone() * b;
        }
        assert_eq!(exact_fu_kane_mele([nx, 4], &frames, &t)?, 1);
        frames[0][1].iter_mut().for_each(|z| *z = -z.clone());
        assert!(matches!(
            exact_fu_kane_mele([nx, 4], &frames, &t),
            Err(LinkError::BoundaryGauge(0))
        ));
        Ok(())
    }
}
