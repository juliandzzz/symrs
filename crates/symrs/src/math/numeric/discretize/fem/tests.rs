use super::*;
use crate::substitute;

#[test]
fn reference_shapes_interpolate_their_nodes() {
    for element in [
        ReferenceElement::IntervalP1,
        ReferenceElement::IntervalP2,
        ReferenceElement::TriangleP1,
        ReferenceElement::TriangleP2,
        ReferenceElement::QuadrilateralQ1,
    ] {
        let nodes = element.nodes();
        let coordinates = &symbols()[..nodes[0].len()];
        let shapes = element.shape_functions(coordinates).unwrap();
        assert_eq!(shapes.len(), nodes.len());
        for (i, node) in nodes.into_iter().enumerate() {
            let values = coordinates
                .iter()
                .zip(node)
                .map(|(symbol, value)| {
                    (
                        Expr::symbol(symbol.name()),
                        Expr::from_normalized_rational(value),
                    )
                })
                .collect();
            for (j, shape) in shapes.iter().enumerate() {
                assert_eq!(
                    substitute(shape, &values).unwrap(),
                    Expr::integer(i == j),
                    "{element:?}, node {i}, shape {j}"
                );
            }
        }
    }
}

#[test]
fn interval_p1_and_p2_mass_and_stiffness_are_exact() {
    let one = Polynomial::one();
    use ReferenceElement::{IntervalP1, IntervalP2};
    let p1_mass = reference_assembly(IntervalP1, FemForm::Mass(&one));
    let p1_stiffness = reference_assembly(IntervalP1, FemForm::Stiffness(&one));
    let p2_mass = reference_assembly(IntervalP2, FemForm::Mass(&one));
    let p2_stiffness = reference_assembly(IntervalP2, FemForm::Stiffness(&one));
    assert_entries(&p1_mass, (2, 2), 3, &[2, 1, 1, 2]);
    assert_entries(&p1_stiffness, (2, 2), 2, &[1, -1, -1, 1]);
    assert_entries(&p2_mass, (3, 3), 15, &[4, 2, -1, 2, 16, 2, -1, 2, 4]);
    assert_entries(&p2_stiffness, (3, 3), 6, &[7, -8, 1, -8, 16, -8, 1, -8, 7]);
    assert_partition_invariants(&p1_mass, &p1_stiffness, rational(2, 1));
    assert_partition_invariants(&p2_mass, &p2_stiffness, rational(2, 1));
}

#[test]
fn triangle_p1_and_p2_mass_and_stiffness_are_exact() {
    let one = Polynomial::one();
    use ReferenceElement::{TriangleP1, TriangleP2};
    let p1_mass = reference_assembly(TriangleP1, FemForm::Mass(&one));
    let p1_stiffness = reference_assembly(TriangleP1, FemForm::Stiffness(&one));
    let p2_mass = reference_assembly(TriangleP2, FemForm::Mass(&one));
    let p2_stiffness = reference_assembly(TriangleP2, FemForm::Stiffness(&one));
    assert_entries(&p1_mass, (3, 3), 24, &[2, 1, 1, 1, 2, 1, 1, 1, 2]);
    assert_entries(&p1_stiffness, (3, 3), 2, &[2, -1, -1, -1, 1, 0, -1, 0, 1]);
    let mass = [
        [6, -1, -1, 0, -4, 0],
        [-1, 6, -1, 0, 0, -4],
        [-1, -1, 6, -4, 0, 0],
        [0, 0, -4, 32, 16, 16],
        [-4, 0, 0, 16, 32, 16],
        [0, -4, 0, 16, 16, 32],
    ];
    let stiffness = [
        [6, 1, 1, -4, 0, -4],
        [1, 3, 0, -4, 0, 0],
        [1, 0, 3, 0, 0, -4],
        [-4, -4, 0, 16, -8, 0],
        [0, 0, 0, -8, 16, -8],
        [-4, 0, -4, 0, -8, 16],
    ];
    assert_entries(&p2_mass, (6, 6), 360, mass.as_flattened());
    assert_entries(&p2_stiffness, (6, 6), 6, stiffness.as_flattened());
    assert_partition_invariants(&p1_mass, &p1_stiffness, rational(1, 2));
    assert_partition_invariants(&p2_mass, &p2_stiffness, rational(1, 2));
}

#[test]
fn quadrilateral_q1_uses_tensor_product_moments() {
    let one = Polynomial::one();
    let q1 = ReferenceElement::QuadrilateralQ1;
    let mass = reference_assembly(q1, FemForm::Mass(&one));
    let stiffness = reference_assembly(q1, FemForm::Stiffness(&one));
    assert_entries(
        &mass,
        (4, 4),
        9,
        &[4, 2, 1, 2, 2, 4, 2, 1, 1, 2, 4, 2, 2, 1, 2, 4],
    );
    assert_entries(
        &stiffness,
        (4, 4),
        6,
        &[4, -1, -2, -1, -1, 4, -1, -2, -2, -1, 4, -1, -1, -2, -1, 4],
    );
    assert_partition_invariants(&mass, &stiffness, rational(4, 1));
}

#[test]
fn symbolic_matrix_conversion_preserves_shape_and_exact_entries() {
    let speed = Expr::symbol("speed");
    let velocity = [polynomial(&speed)];
    let convection =
        reference_assembly(ReferenceElement::IntervalP1, FemForm::Convection(&velocity));
    let matrix = convection.to_symbolic_matrix().unwrap();
    assert_eq!(matrix.shape(), (2, 2));
    let negative = Expr::mul([Expr::rational(-1, 2).unwrap(), speed.clone()]);
    let positive = Expr::mul([Expr::rational(1, 2).unwrap(), speed]);
    for row in 0..2 {
        assert_eq!(matrix.entry(row, 0).unwrap(), negative);
        assert_eq!(matrix.entry(row, 1).unwrap(), positive);
    }

    let load = reference_assembly(
        ReferenceElement::TriangleP2,
        FemForm::Load(&Polynomial::one()),
    );
    let column = load.to_symbolic_matrix().unwrap();
    assert_eq!(column.shape(), (6, 1));
    assert_eq!(column.stored_entries(), 3);
    for row in 0..3 {
        assert_eq!(column.entry(row, 0).unwrap(), Expr::integer(0));
        assert_eq!(
            column.entry(row + 3, 0).unwrap(),
            Expr::rational(1, 6).unwrap()
        );
    }
}

#[test]
fn affine_pullback_handles_shear_translation_and_negative_orientation() {
    let t = ReferenceElement::TriangleP1;
    let axes = symbols();
    let map = AffineMap::plane(
        [rational(1, 1), rational(-2, 1)],
        [
            [rational(0, 1), rational(2, 1)],
            [rational(3, 1), rational(1, 1)],
        ],
    )
    .unwrap();
    let one = Polynomial::one();
    let x = polynomial(&Expr::symbol(axes[0].name()));
    let velocity = [one.clone(), polynomial(&Expr::integer(2))];
    let stiffness = t.assemble(&map, &axes, FemForm::Stiffness(&one)).unwrap();
    let mass = t.assemble(&map, &axes, FemForm::Mass(&one)).unwrap();
    let convection = t
        .assemble(&map, &axes, FemForm::Convection(&velocity))
        .unwrap();
    let load = t.assemble(&map, &axes, FemForm::Load(&x)).unwrap();
    assert_entries(&stiffness, (3, 3), 12, &[8, -2, -6, -2, 5, -3, -6, -3, 9]);
    assert_entries(&mass, (3, 3), 4, &[2, 1, 1, 1, 2, 1, 1, 1, 2]);
    assert_entries(&convection, (3, 3), 2, &[-2, 1, 1, -2, 1, 1, -2, 1, 1]);
    assert_entries(&load, (3, 1), 2, &[3, 3, 4]);
    assert_partition_invariants(&mass, &stiffness, rational(3, 1));
}

#[test]
fn reversed_interval_flips_convection_but_not_stiffness_measure() {
    let p1 = ReferenceElement::IntervalP1;
    let axes = &symbols()[..1];
    let map = AffineMap::interval(rational(6, 1), rational(2, 1)).unwrap();
    let one = Polynomial::one();
    let stiffness = p1.assemble(&map, axes, FemForm::Stiffness(&one)).unwrap();
    let convection = p1
        .assemble(&map, axes, FemForm::Convection(&[one]))
        .unwrap();
    assert_entries(&stiffness, (2, 2), 4, &[1, -1, -1, 1]);
    assert_entries(&convection, (2, 2), 2, &[1, -1, 1, -1]);
}

#[test]
fn reference_integration_preserves_parameters_and_respects_degree_bound() {
    let axes = symbols();
    let x = Expr::symbol(axes[0].name());
    let y = Expr::symbol(axes[1].name());
    let a = Expr::symbol("a");
    let field = polynomial(&Expr::mul([a.clone(), Expr::pow(x.clone(), 2).unwrap(), y]));
    assert_eq!(
        ReferenceElement::TriangleP2
            .integrate(&axes, &field)
            .unwrap(),
        Expr::mul([a, Expr::rational(1, 60).unwrap()])
    );

    let p1 = ReferenceElement::IntervalP1;
    let degree_eight = polynomial(&Expr::pow(x.clone(), 8).unwrap());
    assert_eq!(
        p1.integrate(&axes[..1], &degree_eight).unwrap(),
        Expr::rational(2, 9).unwrap()
    );
    let degree_nine = polynomial(&Expr::pow(x, 9).unwrap());
    assert!(matches!(
        p1.integrate(&axes[..1], &degree_nine),
        Err(FemError::ResourceLimit {
            resource: "coefficient total degree",
            limit: 8
        })
    ));
}

#[test]
fn invalid_inputs_return_typed_errors() {
    let p1 = ReferenceElement::IntervalP1;
    assert_eq!(
        AffineMap::interval(rational(2, 1), rational(2, 1)),
        Err(FemError::SingularMap)
    );
    let one = Polynomial::one();
    let axes = symbols();
    let map = ReferenceElement::TriangleP1.identity_map();
    assert!(matches!(
        p1.assemble(&map, &axes[..1], FemForm::Mass(&one)),
        Err(FemError::DimensionMismatch {
            quantity: "affine map dimensions",
            ..
        })
    ));
    assert_eq!(
        ReferenceElement::TriangleP1.shape_functions(&[axes[0].clone(), axes[0].clone()]),
        Err(FemError::DuplicateCoordinate)
    );
    assert!(matches!(
        ReferenceElement::TriangleP1.assemble(
            &map,
            &axes,
            FemForm::Convection(std::slice::from_ref(&one))
        ),
        Err(FemError::DimensionMismatch {
            quantity: "velocity components",
            ..
        })
    ));
    let mass = reference_assembly(p1, FemForm::Mass(&one));
    assert!(matches!(
        mass.generate_source(FemCodegenTarget::C99, "not-an-identifier"),
        Err(FemError::Codegen(CodegenError::InvalidFunctionName { .. }))
    ));
}

#[test]
fn unrepresentable_nonzero_binary64_entry_is_not_emitted_as_zero() {
    let quad = ReferenceElement::QuadrilateralQ1;
    let tiny = BigRational::new(1.into(), BigInt::one() << 200);
    let zero = BigRational::zero();
    let map = AffineMap::plane(
        [zero.clone(), zero.clone()],
        [[tiny.clone(), zero.clone()], [zero, tiny]],
    )
    .unwrap();
    let axes = symbols();
    let source = polynomial(&Expr::pow(Expr::symbol(axes[0].name()), 4).unwrap());
    let load = quad.assemble(&map, &axes, FemForm::Load(&source)).unwrap();
    assert!(!load.entries()[0].as_rational().unwrap().is_zero());
    assert!(matches!(
        load.generate_source(FemCodegenTarget::Rust, "underflow"),
        Err(FemError::Codegen(
            CodegenError::UnrepresentableRational { .. }
        ))
    ));
}

#[cfg(unix)]
#[test]
fn generated_c99_and_rust_compile_and_assemble_runtime_coefficients() {
    let element = ReferenceElement::IntervalP1;
    let axes = &symbols()[..1];
    let map = AffineMap::interval(rational(2, 1), rational(6, 1)).unwrap();
    let velocity = polynomial(&Expr::add([
        Expr::symbol("a"),
        Expr::mul([Expr::symbol("b"), Expr::symbol(axes[0].name())]),
    ]));
    let convection = element
        .assemble(&map, axes, FemForm::Convection(&[velocity]))
        .unwrap();
    assert_eq!(
        convection.parameters(),
        [Symbol::new("a"), Symbol::new("b")]
    );
    let c = convection
        .generate_source(FemCodegenTarget::C99, "convection")
        .unwrap();
    let rust = convection
        .generate_source(FemCodegenTarget::Rust, "convection")
        .unwrap();
    assert_eq!(
        rust,
        convection
            .generate_source(FemCodegenTarget::Rust, "convection")
            .unwrap()
    );

    let build = KernelBuild::new();
    build.compile_and_run(
        "cc",
        "test.c",
        &c,
        r#"
#include <assert.h>
int main(void) {
    double out[4];
    const double expected[4] = {-6.0, 6.0, -8.0, 8.0};
    symrs_fem_convection(2.0, 3.0, out);
    for (int i = 0; i < 4; ++i) {
        assert(fabs(out[i] - expected[i]) < 1e-12);
    }
    return 0;
}
"#,
        &["-std=c99", "-pedantic", "-Wall", "-Wextra", "-Werror"],
        &["-lm"],
    );
    build.compile_and_run(
        "rustc",
        "test.rs",
        &rust,
        r#"
fn main() {
    let actual = symrs_fem_convection(2.0, 3.0);
    for (value, expected) in actual.into_iter().zip([-6.0, 6.0, -8.0, 8.0]) {
        assert!((value - expected).abs() < 1e-12);
    }
}
"#,
        &["--edition=2024", "-Dwarnings"],
        &[],
    );
}

fn reference_assembly(element: ReferenceElement, form: FemForm<'_>) -> LocalAssembly {
    element
        .assemble(
            &element.identity_map(),
            &symbols()[..element.dimension()],
            form,
        )
        .unwrap()
}

fn symbols() -> [Symbol; 2] {
    [Symbol::new("z_x"), Symbol::new("a_y")]
}

fn polynomial(expression: &Expr) -> Polynomial {
    Polynomial::from_expr(expression).unwrap()
}

fn assert_entries(
    assembly: &LocalAssembly,
    shape: (usize, usize),
    denominator: i32,
    numerators: &[i32],
) {
    assert_eq!(assembly.shape(), shape);
    assert_eq!(assembly.entries().len(), numerators.len());
    for (index, (actual, &numerator)) in assembly.entries().iter().zip(numerators).enumerate() {
        assert_eq!(
            actual.as_rational(),
            Some(&rational(numerator, denominator)),
            "entry {index}"
        );
    }
}

fn assert_partition_invariants(
    mass: &LocalAssembly,
    stiffness: &LocalAssembly,
    measure: BigRational,
) {
    assert_eq!(
        mass.entries()
            .iter()
            .map(|value| value.as_rational().unwrap())
            .sum::<BigRational>(),
        measure
    );
    for row in stiffness.entries().chunks_exact(stiffness.shape().1) {
        assert!(
            row.iter()
                .map(|value| value.as_rational().unwrap())
                .sum::<BigRational>()
                .is_zero()
        );
    }
}

#[cfg(unix)]
struct KernelBuild(std::path::PathBuf);

#[cfg(unix)]
impl KernelBuild {
    fn new() -> Self {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let path =
            std::env::temp_dir().join(format!("symrs-fem-codegen-{}-{nanos}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn compile_and_run(
        &self,
        compiler: &str,
        filename: &str,
        source: &str,
        main: &str,
        flags: &[&str],
        link: &[&str],
    ) {
        use std::process::Command;

        let input = self.0.join(filename);
        let binary = self.0.join("kernel");
        std::fs::write(&input, format!("{source}{main}")).unwrap();
        let compile = Command::new(compiler)
            .args(flags)
            .arg(&input)
            .arg("-o")
            .arg(&binary)
            .args(link)
            .output()
            .unwrap();
        assert!(
            compile.status.success(),
            "{compiler}: {}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run = Command::new(binary).output().unwrap();
        assert!(
            run.status.success(),
            "kernel emitted for {compiler}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

#[cfg(unix)]
impl Drop for KernelBuild {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
