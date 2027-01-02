//! Compare Wick expectations with the exterior-algebra representation of Fock states.

use super::{
    A, C, Contractions, LadderKind, Network, NormalBlock, RestrictedClosedShell, Space,
    SpinOrbital, Vacuum, integer, wick,
};

#[test]
fn full_contractions_match_two_mode_fock_matrices() {
    let network = Network {
        output_rank: 2,
        axes: vec![Space::occupied().into(), Space::virtuals().into()],
        factors: Vec::new(),
    };
    // Include all cuts into normal blocks through length four and all
    // un-ordered six-letter strings, including repeated-mode cancellations.
    for vacuum in [Vacuum::True, Vacuum::Fermi] {
        for length in [0_u32, 2, 4, 6] {
            let last = (1 << length.saturating_sub(1)) - 1;
            let first = if length == 6 { last } else { 0 };
            for cuts in first..=last {
                for code in 0..4_u32.pow(length) {
                    let mut blocks = Vec::<NormalBlock>::new();
                    for i in 0..length {
                        if i == 0 || cuts & (1 << (i - 1)) != 0 {
                            blocks.push(Vec::new());
                        }
                        let op = [(A, 0), (C, 0), (A, 1), (C, 1)][((code >> (2 * i)) & 3) as usize];
                        blocks.last_mut().unwrap().push(op);
                    }
                    let result =
                        wick(&network, &blocks, vacuum, SpinOrbital, Contractions::Full).unwrap();
                    let expected =
                        expectation(blocks.clone(), usize::from(vacuum == Vacuum::Fermi));
                    assert_eq!(
                        result.len(),
                        usize::from(expected != 0),
                        "{vacuum:?} {blocks:?}"
                    );
                    if expected != 0 {
                        assert_eq!(result[&network], integer(expected), "{vacuum:?} {blocks:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn spin_free_doubles_match_explicit_spin_summation() {
    let network = Network {
        output_rank: 2,
        axes: vec![Space::occupied().into(), Space::virtuals().into()],
        factors: Vec::new(),
    };
    // Each of the four columns carries an independent spin. The reference
    // occupies both spin orbitals of spatial orbital 0 and neither of 1.
    for assignments in 0..256usize {
        let blocks = [0, 4].map(|start| {
            [C, C, A, A]
                .into_iter()
                .enumerate()
                .map(|(i, kind)| (kind, (assignments >> (start + i)) & 1))
                .collect::<NormalBlock>()
        });
        let expected: i64 = (0..16usize)
            .map(|spins| {
                let mut explicit = blocks.to_vec();
                for (b, block) in explicit.iter_mut().enumerate() {
                    for ((_, axis), column) in block.iter_mut().zip([0, 1, 1, 0]) {
                        *axis = 2 * *axis + ((spins >> (2 * b + column)) & 1);
                    }
                }
                expectation(explicit, 0b11)
            })
            .sum();
        let result = wick(
            &network,
            &blocks,
            Vacuum::Fermi,
            RestrictedClosedShell,
            Contractions::Full,
        )
        .unwrap();
        assert_eq!(result.len(), usize::from(expected != 0), "{blocks:?}");
        if expected != 0 {
            assert_eq!(result[&network], integer(expected), "{blocks:?}");
        }
    }
}

fn expectation(mut blocks: Vec<NormalBlock>, reference: usize) -> i64 {
    let mut sign = 1;
    let creator = |(kind, mode): (LadderKind, usize)| (kind == C) ^ (reference & (1 << mode) != 0);
    for block in &mut blocks {
        // Normal products are signed permutations of quasiparticle letters,
        // not sums produced by applying the anticommutation relations.
        for i in 1..block.len() {
            let mut j = i;
            while j > 0 && creator(block[j]) && !creator(block[j - 1]) {
                block.swap(j - 1, j);
                sign = -sign;
                j -= 1;
            }
        }
    }
    let mut determinant = reference;
    for (kind, mode) in blocks.into_iter().flatten().rev() {
        let bit = 1usize << mode;
        if (determinant & bit != 0) == (kind == C) {
            return 0;
        }
        if (determinant & (bit - 1)).count_ones() % 2 == 1 {
            sign = -sign;
        }
        determinant ^= bit;
    }
    if determinant == reference { sign } else { 0 }
}
