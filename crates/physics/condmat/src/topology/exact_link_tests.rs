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
fn one_exact_flux_quantum_is_unchanged_under_multiband_frame_changes() -> Result<(), LinkError> {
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
