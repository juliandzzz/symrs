use std::num::NonZeroUsize;

use super::*;
use crate::{
    Index, Sign, SignedPermutation, TensorCanonicalizer, TensorFactor, TensorHead, TensorLimit,
    TensorMetric, TensorProduct, Variance,
};

#[test]
fn standard_tableaux_are_complete_unique_and_validated() {
    let tableaux = YoungTableau::standard(&[2, 2]).unwrap();
    assert_eq!(
        tableaux,
        [tableau(&[&[0, 1], &[2, 3]]), curvature_tableau()]
    );
    let tableaux = YoungTableau::standard(&[3, 2, 1]).unwrap();
    assert_eq!(tableaux.len(), 16); // 6! / (5·3·1·3·1·1)
    assert_eq!(
        tableaux
            .iter()
            .map(|t| t.rows())
            .collect::<BTreeSet<_>>()
            .len(),
        16
    );
    assert!(
        tableaux
            .iter()
            .all(|t| YoungTableau::new(t.rows().to_vec()).as_ref() == Ok(t))
    );
    assert_eq!(YoungTableau::standard(&[]).unwrap(), [tableau(&[])]);
    assert_eq!(
        YoungTableau::standard(&[1, 2]),
        Err(TensorError::InvalidYoungShape)
    );
    assert_eq!(
        YoungTableau::standard(&[2, 0]),
        Err(TensorError::InvalidYoungShape)
    );
    for rows in [
        vec![vec![0, 2]],
        vec![vec![0, 1], vec![1]],
        vec![vec![1, 2], vec![0]],
    ] {
        assert_eq!(
            YoungTableau::new(rows),
            Err(TensorError::InvalidYoungTableau)
        );
    }
}

#[test]
fn exact_group_algebra_has_the_column_after_row_idempotent() {
    let projector = young(curvature_tableau(), &["a", "b", "c", "d"]);
    let terms = operator_terms(&projector);
    assert_eq!(terms.len(), 16);
    assert_eq!(terms[&vec![0, 1, 2, 3]], rational(1, 12));
    // The column transposition (0 1) follows the row transposition (0 2).
    assert_eq!(terms[&vec![2, 0, 1, 3]], rational(-1, 12));
    assert!(!terms.contains_key(&vec![1, 2, 0, 3]));
    for (shape, names) in [
        (&[3, 2][..], &["a", "b", "c", "d", "e"][..]),
        (&[2, 2][..], &["a", "b", "c", "d"][..]),
        (&[2, 1][..], &["a", "b", "c"][..]),
    ] {
        for tableau in YoungTableau::standard(shape).unwrap() {
            let terms = operator_terms(&young(tableau, names));
            let mut squared = BTreeMap::new();
            for (p, x) in &terms {
                for (q, y) in &terms {
                    let composition: Vec<_> = q.iter().map(|&j| p[j]).collect();
                    *squared.entry(composition).or_default() += x * y;
                }
            }
            squared.retain(|_, coefficient: &mut BigRational| *coefficient != rational(0, 1));
            assert_eq!(squared, terms);
        }
    }
}

#[test]
fn curvature_projection_imposes_bianchi_without_multiterm_reduction() {
    let names = ["a", "b", "c", "d"];
    let projector = young(curvature_tableau(), &names);
    let head = TensorHead::unsymmetric("T", vec![Variance::Covariant; 4]);
    let input = singleton(vec![lowered(&head, &names)]);
    let output = projector.project(&input).unwrap();
    assert_eq!(output.terms().len(), 16);
    let canon = TensorCanonicalizer::default();
    let normal = canon.canonicalize(&output).unwrap();
    assert_eq!(
        canon
            .canonicalize(&projector.project(&normal).unwrap())
            .unwrap(),
        normal
    );

    let residuals = projector.garnir_relations(&output).unwrap();
    assert_eq!(residuals.len(), 2);
    assert!(
        residuals
            .iter()
            .all(|r| canon.canonicalize(r).unwrap().is_zero())
    );
    assert!(
        projector
            .garnir_relations(&input)
            .unwrap()
            .iter()
            .all(|r| { r.terms().len() == 3 && !canon.canonicalize(r).unwrap().is_zero() })
    );

    let cab = relabel(&output, &[("b", "c"), ("c", "d"), ("d", "b")]);
    let cba = relabel(&output, &[("b", "d"), ("c", "b"), ("d", "c")]);
    let bianchi = combination([
        (rational(1, 1), &output),
        (rational(1, 1), &cab),
        (rational(1, 1), &cba),
    ]);
    assert!(canon.canonicalize(&bianchi).unwrap().is_zero());
}

#[test]
fn nonrectangular_column_belts_also_annihilate_the_image() {
    let names = ["a", "b", "c", "d", "e", "f"];
    let head = TensorHead::unsymmetric("T", vec![Variance::Covariant; 6]);
    let input = singleton(vec![lowered(&head, &names)]);
    let tableau = tableau(&[&[0, 1, 2], &[3, 4], &[5]]);
    let projector = young(tableau, &names);
    let output = projector.project(&input).unwrap();
    let residuals = projector.garnir_relations(&output).unwrap();
    assert_eq!(residuals.len(), 3);
    assert!(residuals.iter().all(TensorSum::is_zero));
}

#[test]
fn gl_curvature_projection_and_metric_weyl_trace_removal_are_distinct() {
    let names = ["a", "b", "c", "d"];
    let projector = young(curvature_tableau(), &names);
    let head = TensorHead::unsymmetric("T", vec![Variance::Covariant; 4]);
    let curvature = projector
        .project(&singleton(vec![lowered(&head, &names)]))
        .unwrap();
    let g = TensorMetric::new("g");
    let dimension = 5;
    let canon = TensorCanonicalizer::new(NonZeroUsize::new(dimension), TensorLimits::default());
    let d = i64::try_from(dimension).unwrap();
    let ricci = attach(&curvature, vec![g.contravariant("a", "c")]);
    let scalar = attach(&ricci, vec![g.contravariant("b", "d")]);
    assert!(!canon.canonicalize(&ricci).unwrap().is_zero());
    assert!(!canon.canonicalize(&scalar).unwrap().is_zero());

    // P(g_ac Ric_bd) = (g ⊙ Ric)/3 and P(g_ac g_bd) = 2(g_ac g_bd − g_ad g_bc)/3.
    let ricci_metric = projector
        .project(&attach(&ricci, vec![g.covariant("a", "c")]))
        .unwrap();
    let scalar_metric = projector
        .project(&attach(
            &scalar,
            vec![g.covariant("a", "c"), g.covariant("b", "d")],
        ))
        .unwrap();
    let weyl = combination([
        (rational(1, 1), &curvature),
        (rational(-3, d - 2), &ricci_metric),
        (rational(3, 2 * (d - 1) * (d - 2)), &scalar_metric),
    ]);
    assert!(!canon.canonicalize(&weyl).unwrap().is_zero());
    for (first, second) in [("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")] {
        let trace = attach(&weyl, vec![g.contravariant(first, second)]);
        assert!(canon.canonicalize(&trace).unwrap().is_zero());
    }
}

#[test]
fn lovelock_alternation_spans_commuting_curvature_factors() {
    // Quadratic Lovelock building block: R_[ab|ef| R_cd]gh.
    let names = ["a", "b", "c", "d"];
    let alternating = young(tableau(&[&[0], &[1], &[2], &[3]]), &names);
    let riemann = TensorHead::riemann("R");
    let r = lowered(&riemann, &["a", "b", "e", "f"]);
    let s = lowered(&riemann, &["c", "d", "g", "h"]);
    let output = alternating
        .project(&singleton(vec![r.clone(), s.clone()]))
        .unwrap();
    assert_eq!(output, alternating.project(&singleton(vec![s, r])).unwrap());
    assert_eq!(output.free_indices().len(), 8);
    let component: BigRational = output
        .terms()
        .map(|(coefficient, product)| {
            let factor_value: i64 = product
                .factors()
                .iter()
                .map(|factor| {
                    let mut i = factor
                        .indices()
                        .iter()
                        .map(|index| "abcdefgh".find(index.name().unwrap()).unwrap() % 4);
                    let (a, b, c, d) = (
                        i.next().unwrap(),
                        i.next().unwrap(),
                        i.next().unwrap(),
                        i.next().unwrap(),
                    );
                    i64::from(a == c && b == d) - i64::from(a == d && b == c)
                })
                .product();
            coefficient * BigInt::from(factor_value)
        })
        .sum();
    assert_eq!(component, rational(1, 6));
}

#[test]
fn axis_targeting_rejects_bad_names_and_variance_and_keeps_dummy_pairs() {
    let t = tableau(&[&[0, 1]]);
    assert!(matches!(
        YoungProjector::new(t.clone(), names(&["a"])),
        Err(TensorError::YoungSlotCount {
            expected: 2,
            actual: 1
        })
    ));
    assert!(
        matches!(YoungProjector::new(t.clone(), names(&["a", "a"])), Err(TensorError::YoungSlotTarget { name }) if name == "a")
    );
    let projector = young(t.clone(), &["a", "b"]);
    let delta = TensorMetric::identity("a", "b");
    assert_eq!(
        projector.project(&singleton(vec![delta])),
        Err(TensorError::YoungSlotVariance { name: "b".into() })
    );
    let covariant = Variance::Covariant;
    let f = TensorHead::unsymmetric("F", vec![covariant; 2]);
    let v = TensorHead::unsymmetric("V", vec![Variance::Contravariant, covariant]);
    let product = singleton(vec![
        lowered(&f, &["a", "j"]),
        TensorFactor::new(v, vec![Index::contravariant("j"), Index::covariant("b")]).unwrap(),
    ]);
    let output = projector.project(&product).unwrap();
    assert_eq!(output.free_indices(), product.free_indices());
    assert_eq!(output.terms().len(), 2);
    for (_, term) in output.terms() {
        assert_eq!(term.indices().filter(|i| i.name() == Some("j")).count(), 2);
    }
    assert_eq!(
        young(t, &["a", "j"]).project(&product),
        Err(TensorError::YoungSlotTarget { name: "j".into() })
    );
    let zero =
        TensorSum::new([(rational(0, 1), product.terms().next().unwrap().1.clone())]).unwrap();
    assert_eq!(projector.project(&zero).unwrap(), zero);
    let scalar = singleton(Vec::new());
    assert_eq!(young(tableau(&[]), &[]).project(&scalar).unwrap(), scalar);
}

#[test]
fn rank_and_expansion_limits_fail_instead_of_truncating() {
    let small_rank = TensorLimits::new(1, 0, 100);
    let small_work = TensorLimits::new(10, 0, 1);
    let limits = |resource, limit| TensorError::LimitExceeded { resource, limit };
    assert_eq!(
        YoungTableau::standard_with_limits(&[2], small_rank),
        Err(limits(TensorLimit::MonomialSize, 1))
    );
    assert_eq!(
        YoungTableau::standard_with_limits(&[2], small_work),
        Err(limits(TensorLimit::RelationSteps, 1))
    );
    let t = tableau(&[&[0, 1]]);
    assert_eq!(
        YoungProjector::with_limits(t.clone(), names(&["a", "b"]), small_work).unwrap_err(),
        limits(TensorLimit::RelationSteps, 1)
    );
    let tight =
        YoungProjector::with_limits(t, names(&["a", "b"]), TensorLimits::new(10, 0, 3)).unwrap();
    let head = TensorHead::new(
        "A",
        vec![Variance::Covariant; 2],
        vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
    )
    .unwrap();
    let a = singleton(vec![lowered(&head, &["a", "b"])]);
    let double = combination([(rational(1, 1), &a), (rational(1, 1), &a)]);
    assert_eq!(
        tight.project(&double),
        Err(limits(TensorLimit::RelationSteps, 3))
    );
    assert!(
        TensorCanonicalizer::default()
            .canonicalize(&tight.project(&a).unwrap())
            .unwrap()
            .is_zero()
    );
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn tableau(rows: &[&[usize]]) -> YoungTableau {
    YoungTableau::new(rows.iter().map(|row| row.to_vec()).collect()).unwrap()
}

fn curvature_tableau() -> YoungTableau {
    tableau(&[&[0, 2], &[1, 3]])
}

fn names(slots: &[&str]) -> Vec<String> {
    slots.iter().map(|slot| (*slot).to_owned()).collect()
}

fn young(tableau: YoungTableau, slots: &[&str]) -> YoungProjector {
    YoungProjector::new(tableau, names(slots)).unwrap()
}

fn operator_terms(projector: &YoungProjector) -> BTreeMap<Vec<usize>, BigRational> {
    projector
        .terms()
        .map(|(c, p)| (p.to_vec(), c.clone()))
        .collect()
}

fn lowered(head: &TensorHead, names: &[&str]) -> TensorFactor {
    TensorFactor::new(
        head.clone(),
        names.iter().copied().map(Index::covariant).collect(),
    )
    .unwrap()
}

fn singleton(factors: Vec<TensorFactor>) -> TensorSum {
    TensorSum::new([(rational(1, 1), TensorProduct::new(factors).unwrap())]).unwrap()
}

fn relabel(sum: &TensorSum, mapping: &[(&str, &str)]) -> TensorSum {
    TensorSum::new(sum.terms().map(|(coefficient, product)| {
        let labels = product.indices().map(|index| {
            mapping
                .iter()
                .find(|&&(from, _)| Some(from) == index.name())
                .map_or_else(
                    || index.label().clone(),
                    |&(_, to)| Index::covariant(to).label().clone(),
                )
        });
        (coefficient.clone(), product.relabeled(labels))
    }))
    .unwrap()
}

fn combination<'a>(summands: impl IntoIterator<Item = (BigRational, &'a TensorSum)>) -> TensorSum {
    TensorSum::new(summands.into_iter().flat_map(|(weight, sum)| {
        sum.terms()
            .map(move |(coefficient, product)| (&weight * coefficient, product.clone()))
    }))
    .unwrap()
}

fn attach(sum: &TensorSum, factors: Vec<TensorFactor>) -> TensorSum {
    let metrics = TensorProduct::new(factors).unwrap();
    TensorSum::new(
        sum.terms().map(|(coefficient, product)| {
            (coefficient.clone(), product.multiply(&metrics).unwrap())
        }),
    )
    .unwrap()
}
