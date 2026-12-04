use symrs::{differentiate, parse_expr};

use super::*;
use crate::multibody::scalar::{prove_zero, sub, value};

const PLANAR_RR: &str = include_str!("planar_rr.urdf");

#[test]
fn planar_rr_recovers_textbook_kinematics_and_mass_matrix() {
    let model = UrdfModel::from_xml(PLANAR_RR).unwrap();
    let chain = model.to_serial_chain().unwrap();
    assert_eq!(chain.coordinate_names(), ["shoulder", "elbow"]);
    let q = [Symbol::new("q1"), Symbol::new("q2")];
    let [q1, q2] = q.each_ref().map(value);
    let positions = [q1.clone(), q2.clone()];
    let [s1, c1, s2, c2] = [
        Expr::apply("sin", [q1.clone()]),
        Expr::apply("cos", [q1]),
        Expr::apply("sin", [q2.clone()]),
        Expr::apply("cos", [q2]),
    ];
    let c12 = sub(
        Expr::mul([c1.clone(), c2.clone()]),
        Expr::mul([s1.clone(), s2.clone()]),
    );
    let s12 = Expr::add([
        Expr::mul([s1.clone(), c2.clone()]),
        Expr::mul([c1.clone(), s2]),
    ]);
    let x = Expr::add([
        Expr::mul([Expr::integer(2), c1]),
        Expr::mul([Expr::integer(3), c12.clone()]),
    ]);
    let y = Expr::add([
        Expr::mul([Expr::integer(2), s1]),
        Expr::mul([Expr::integer(3), s12.clone()]),
    ]);
    let fk = chain
        .forward_kinematics(&positions)
        .unwrap()
        .matrix()
        .unwrap();
    assert_exact(fk.entry(0, 0).unwrap(), c12);
    assert_exact(fk.entry(1, 0).unwrap(), s12);
    assert_exact(fk.entry(0, 3).unwrap(), x.clone());
    assert_exact(fk.entry(1, 3).unwrap(), y.clone());
    let jacobian = chain.jacobian(&positions).unwrap();
    for (column, symbol) in q.iter().enumerate() {
        assert_exact(jacobian.entry(2, column).unwrap(), Expr::integer(1));
        assert_exact(
            jacobian.entry(3, column).unwrap(),
            differentiate(&x, symbol).unwrap(),
        );
        assert_exact(
            jacobian.entry(4, column).unwrap(),
            differentiate(&y, symbol).unwrap(),
        );
    }
    let coordinates = vec![coordinate(&q[0], "v1", "a1"), coordinate(&q[1], "v2", "a2")];
    let gravity = [Expr::integer(0), Expr::integer(-10), Expr::integer(0)];
    let lagrangian = chain
        .lagrangian_system(coordinates, Symbol::new("t"), &gravity)
        .unwrap();
    let equations = lagrangian.manipulator_equations().unwrap();
    let mass = equations.mass_matrix();
    assert_exact(
        mass.entry(0, 0).unwrap(),
        Expr::add([
            Expr::integer(37),
            Expr::mul([Expr::integer(20), c2.clone()]),
        ]),
    );
    let off_diagonal = Expr::add([Expr::integer(12), Expr::mul([Expr::integer(10), c2])]);
    assert_exact(mass.entry(0, 1).unwrap(), off_diagonal.clone());
    assert_exact(mass.entry(1, 0).unwrap(), off_diagonal);
    assert_exact(mass.entry(1, 1).unwrap(), Expr::integer(12));

    let residuals = lagrangian.euler_lagrange(&zeros()[..2]).unwrap();
    let rne = chain
        .inverse_dynamics(
            &positions,
            &[Expr::symbol("v1"), Expr::symbol("v2")],
            &[Expr::symbol("a1"), Expr::symbol("a2")],
            &gravity,
            &Wrench::zero(),
        )
        .unwrap();
    for (residual, effort) in residuals.into_iter().zip(rne) {
        assert_exact(effort, residual);
    }
}

#[test]
fn reads_file_and_retains_exact_limit_declarations() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/multibody/urdf/planar_rr.urdf"
    );
    let model = UrdfModel::from_file(path).unwrap();
    assert_eq!(model.name(), "planar_rr");
    let limits = model.joint_limits("elbow").unwrap();
    assert_eq!(
        limits.position().unwrap(),
        &[
            -BigRational::new(5.into(), 2.into()),
            BigRational::new(5.into(), 2.into())
        ]
    );
    assert_eq!(limits.max_effort(), &BigRational::from_integer(40.into()));
    assert_eq!(limits.max_velocity(), &BigRational::from_integer(6.into()));
    assert!(matches!(
        UrdfModel::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/not_a_urdf_file")),
        Err(UrdfError::Io { .. })
    ));
}

#[test]
fn fixed_payload_contributes_rotated_tensor_com_and_terminal_wrench() {
    let xml = r#"<robot name="payload">
        <link name="base"/><link name="moving"/><link name="load">
          <inertial><origin xyz="1 0 0" rpy="0 1 0"/><mass value="3"/>
            <inertia ixx="2" ixy="0" ixz="1" iyy="4" iyz="0" izz="5"/>
          </inertial>
        </link><link name="tool"/>
        <joint name="motor" type="continuous"><parent link="base"/><child link="moving"/><axis xyz="0 0 1"/></joint>
        <joint name="mount" type="fixed"><parent link="moving"/><child link="load"/><origin xyz="2 0 0"/></joint>
        <joint name="tip" type="fixed"><parent link="load"/><child link="tool"/><origin xyz="1 0 0" rpy="0 0 1"/></joint>
    </robot>"#;
    let chain = UrdfModel::from_xml(xml).unwrap().to_serial_chain().unwrap();
    let q = Symbol::new("q");
    let expected_mass = parse_expr("27+2*sin(1)^2-2*sin(1)*cos(1)+5*cos(1)^2").unwrap();
    let gravity = [Expr::integer(0), Expr::integer(-1), Expr::integer(0)];
    let system = chain
        .lagrangian_system(vec![coordinate(&q, "v", "a")], Symbol::new("t"), &gravity)
        .unwrap();
    let equations = system.manipulator_equations().unwrap();
    assert_exact(
        equations.mass_matrix().entry(0, 0).unwrap(),
        expected_mass.clone(),
    );
    let expected_gravity = Expr::mul([Expr::integer(9), Expr::apply("cos", [value(&q)])]);
    assert_exact(
        equations.gravity_vector().entry(0, 0).unwrap(),
        expected_gravity.clone(),
    );
    let tool_force = Wrench::new(
        zeros(),
        [Expr::integer(0), Expr::integer(2), Expr::integer(0)],
    );
    let efforts = chain
        .inverse_dynamics(
            &[value(&q)],
            &[Expr::integer(0)],
            &[Expr::integer(1)],
            &gravity,
            &tool_force,
        )
        .unwrap();
    let tip_moment = Expr::mul([Expr::integer(6), Expr::apply("cos", [Expr::integer(1)])]);
    assert_exact(
        efforts[0].clone(),
        Expr::add([expected_mass, expected_gravity, tip_moment]),
    );
}

#[test]
fn prismatic_axis_is_local_normalized_and_uses_urdf_rpy_order() {
    let xml = r#"<robot name="slide"><link name="base"/><link name="mount"/><link name="slider"/>
        <joint name="fixed" type="fixed"><parent link="base"/><child link="mount"/><origin xyz="1.25 -2/3 1e-1"/></joint>
        <joint name="slide" type="prismatic"><parent link="mount"/><child link="slider"/>
            <origin xyz="2 0 0" rpy="1 2 3"/><axis xyz="0 3 4"/><limit effort="5" velocity="6"/>
        </joint></robot>"#;
    let chain = UrdfModel::from_xml(xml).unwrap().to_serial_chain().unwrap();
    let q = Expr::symbol("q");
    let pose = chain.forward_kinematics(std::slice::from_ref(&q)).unwrap();
    let rotated = Rotation::rz(Expr::integer(3)).apply(&Rotation::ry(Expr::integer(2)).apply(
        &Rotation::rx(Expr::integer(1)).apply(&[
            Expr::integer(0),
            Expr::rational(3, 5).unwrap(),
            Expr::rational(4, 5).unwrap(),
        ]),
    ));
    let fk = pose.matrix().unwrap();
    let jacobian = chain.jacobian(std::slice::from_ref(&q)).unwrap();
    let origin = [
        Expr::rational(13, 4).unwrap(),
        Expr::rational(-2, 3).unwrap(),
        Expr::rational(1, 10).unwrap(),
    ];
    for i in 0..3 {
        assert_exact(
            fk.entry(i, 3).unwrap(),
            Expr::add([
                origin[i].clone(),
                Expr::mul([rotated[i].clone(), q.clone()]),
            ]),
        );
        assert_exact(jacobian.entry(i, 0).unwrap(), Expr::integer(0));
        assert_exact(jacobian.entry(i + 3, 0).unwrap(), rotated[i].clone());
    }
}

#[test]
fn folds_fixed_frames_before_and_between_moving_joints() {
    let xml = r#"<robot name="rp">
        <link name="base"/><link name="mount"/><link name="arm"/><link name="actuator"/>
        <link name="slider"><inertial><mass value="2"/>
            <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>
        </inertial></link>
        <joint name="mount" type="fixed"><parent link="base"/><child link="mount"/>
            <origin xyz="1 0 0" rpy="0 0 1"/>
        </joint>
        <joint name="rotor" type="continuous"><parent link="mount"/><child link="arm"/><axis xyz="0 0 1"/></joint>
        <joint name="offset" type="fixed"><parent link="arm"/><child link="actuator"/><origin xyz="3 0 0"/></joint>
        <joint name="slide" type="prismatic"><parent link="actuator"/><child link="slider"/><limit effort="5" velocity="6"/></joint>
    </robot>"#;
    let chain = UrdfModel::from_xml(xml).unwrap().to_serial_chain().unwrap();
    assert_eq!(chain.coordinate_names(), ["rotor", "slide"]);
    let origin = chain
        .forward_kinematics(&[Expr::integer(0), Expr::integer(2)])
        .unwrap()
        .apply_point(&zeros());
    assert_exact(origin[0].clone(), parse_expr("1+5*cos(1)").unwrap());
    assert_exact(origin[1].clone(), parse_expr("5*sin(1)").unwrap());
    let q = Symbol::new("q");
    let s = Symbol::new("s");
    let coords = vec![coordinate(&q, "vq", "aq"), coordinate(&s, "vs", "as")];
    let system = chain
        .lagrangian_system(coords.clone(), Symbol::new("t"), &zeros())
        .unwrap();
    let equations = system.manipulator_equations().unwrap();
    let mass = equations.mass_matrix();
    assert_exact(mass.entry(0, 0).unwrap(), parse_expr("2*(3+s)^2").unwrap());
    assert_exact(mass.entry(0, 1).unwrap(), Expr::integer(0));
    assert_exact(mass.entry(1, 0).unwrap(), Expr::integer(0));
    assert_exact(mass.entry(1, 1).unwrap(), Expr::integer(2));
    let gravity = [value(&q), Expr::integer(0), Expr::integer(0)];
    assert!(
        matches!(chain.lagrangian_system(coords, Symbol::new("t"), &gravity),
        Err(MechanicsError::ForbiddenSymbol(symbol)) if symbol == q)
    );
}

#[test]
fn normalization_handles_irrational_axes_and_fixed_chain_has_no_coordinates() {
    let slide = r#"<robot name="slide"><link name="base"/><link name="tip"/>
        <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
            <axis xyz="1 1 0"/><limit effort="5" velocity="6"/>
        </joint></robot>"#;
    let chain = UrdfModel::from_xml(slide)
        .unwrap()
        .to_serial_chain()
        .unwrap();
    let jacobian = chain.jacobian(&[Expr::integer(0)]).unwrap();
    let squared_norm = Expr::add([3, 4].map(|i| {
        let value = jacobian.entry(i, 0).unwrap();
        Expr::mul([value.clone(), value])
    }));
    assert_exact(squared_norm, Expr::integer(1));

    let fixed = r#"<robot name="fixed"><link name="base"/><link name="tip"/>
        <joint name="mount" type="fixed"><parent link="base"/><child link="tip"/><origin xyz="5 0 0"/></joint>
    </robot>"#;
    let chain = UrdfModel::from_xml(fixed)
        .unwrap()
        .to_serial_chain()
        .unwrap();
    assert!(chain.coordinate_names().is_empty());
    assert_eq!(
        chain
            .forward_kinematics(&[])
            .unwrap()
            .matrix()
            .unwrap()
            .entry(0, 3)
            .unwrap(),
        Expr::integer(5)
    );
    let jacobian = chain.jacobian(&[]).unwrap();
    assert_eq!((jacobian.rows(), jacobian.columns()), (6, 0));
    assert!(
        chain
            .inverse_dynamics(&[], &[], &[], &zeros(), &Wrench::zero())
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        chain.lagrangian_system(Vec::new(), Symbol::new("t"), &zeros()),
        Err(MechanicsError::Dimension { .. })
    ));
}

#[test]
fn strict_xml_validates_even_ignored_metadata() {
    let valid = concat!(
        "\u{feff}",
        r#"<?xml version="1.0" encoding="utf-8" standalone="yes"?> <!-- header --> <robot name="α&amp;&#x3b2;&#32;bot"><link name="b"><visual><geometry><mesh filename="a&amp;b.stl"/></geometry></visual></link><gazebo>tré&#115;</gazebo></robot>"#
    );
    assert_eq!(UrdfModel::from_xml(valid).unwrap().name(), "α&β bot");
    for bad in [
        r#"<robot name="a"name="b"/>"#,
        r#"<robot name="a" name="b"/>"#,
        r#"<robot name="a"><link name="b"></robot>"#,
        r#"<robot name="a"><link name="b"/></robot><extra/>"#,
        r#"<robot name="a"><link name="b"/></robot>garbage"#,
        r#"<robot name="a"><link name="b"/><gazebo><a attr=x/></gazebo></robot>"#,
        r#"<robot name="a"><link name="b"/><gazebo>&unresolved;</gazebo></robot>"#,
        r#"<robot name="a"><link name="b"/><gazebo>&#xD800;</gazebo></robot>"#,
        r#"<robot name="a"><link name="b"/><gazebo>&#+32;</gazebo></robot>"#,
        r#"<robot name="a"><link name="b"/><gazebo><![CDATA[trailing]]></gazebo></robot>"#,
        r#"<!DOCTYPE robot [<!ENTITY x SYSTEM 'file:///unspecified'>]><robot name="&x;"/>"#,
        r#"<!-- bad -- comment --><robot name="a"/>"#,
        r#"<?xml version="1.1"?><robot name="a"/>"#,
        "<robot name='a\x01'/>",
    ] {
        assert!(
            matches!(UrdfModel::from_xml(bad), Err(UrdfError::Xml { .. })),
            "{bad}"
        );
    }
    let nested = format!("<robot name='x'>{}</robot>", "<gazebo>".repeat(130));
    assert!(matches!(
        UrdfModel::from_xml(&nested),
        Err(UrdfError::Xml {
            reason: "XML element nesting exceeds 128 levels",
            ..
        })
    ));
}

#[test]
fn rejects_non_urdf_content_and_bad_exact_numbers() {
    for bad in [
        PLANAR_RR.replace(r#"xyz="0 0 1""#, r#"xyz="0 0 0""#),
        PLANAR_RR.replace(r#"xyz="0 0 1""#, r#"xyz="0 0""#),
        PLANAR_RR.replace("2.50", "1/0"),
        PLANAR_RR.replace("2.50", "1e2147483647"),
        PLANAR_RR.replace("2.50", "NaN"),
        PLANAR_RR.replace("2.50", "-3"),
        PLANAR_RR.replace(r#"effort="4e1""#, r#"effort="-4e1""#),
        PLANAR_RR.replace(
            r#"<mass value="5"/>"#,
            r#"<mass value="5"/><mass value="3"/>"#,
        ),
        PLANAR_RR.replace(r#"<mass value="5"/>"#, "<mass><value/></mass>"),
        PLANAR_RR.replace(
            r#"<mass value="5"/>"#,
            r#"<mass value="5">unexpected</mass>"#,
        ),
        PLANAR_RR.replace(
            r#"<child link="link2"/>"#,
            r#"<child link="link2"/><mimic joint="shoulder"/>"#,
        ),
        PLANAR_RR.replace(
            r#"<child link="link2"/>"#,
            r#"<child link="link2"/><dynamics damping="1"/>"#,
        ),
        PLANAR_RR.replace(r#"type="revolute""#, r#"type="floating""#),
    ] {
        assert!(
            matches!(UrdfModel::from_xml(&bad), Err(UrdfError::Invalid { .. })),
            "{bad}"
        );
    }
}

#[test]
fn rejects_invalid_graphs_and_reports_branching_only_at_serial_conversion() {
    let branch = r#"<robot name="branched"><link name="base"/><link name="x"/><link name="y"/>
      <joint name="jx" type="fixed"><parent link="base"/><child link="x"/></joint>
      <joint name="jy" type="fixed"><parent link="base"/><child link="y"/></joint>
    </robot>"#;
    let model = UrdfModel::from_xml(branch).unwrap();
    assert!(matches!(model.to_serial_chain(), Err(UrdfError::Branched(link)) if link == "base"));
    let cycle = branch
        .replace(
            r#"name="jx" type="fixed"><parent link="base""#,
            r#"name="jx" type="fixed"><parent link="y""#,
        )
        .replace(
            r#"name="jy" type="fixed"><parent link="base""#,
            r#"name="jy" type="fixed"><parent link="x""#,
        );
    assert!(
        matches!(UrdfModel::from_xml(&cycle), Err(UrdfError::InvalidTree(reason)) if reason.contains("cycle"))
    );
    assert!(matches!(
        UrdfModel::from_xml(r#"<robot name="r"><link name="a"/><link name="b"/></robot>"#),
        Err(UrdfError::InvalidTree(_))
    ));
    for bad in [
        branch.replace(r#"<link name="y"/>"#, r#"<link name="x"/>"#),
        branch.replace(r#"name="jy""#, r#"name="jx""#),
        branch.replace(r#"<child link="y"/>"#, r#"<child link="x"/>"#),
        branch.replace(r#"<child link="y"/>"#, r#"<child link="base"/>"#),
        branch.replace(r#"<child link="y"/>"#, r#"<child link="missing"/>"#),
    ] {
        assert!(
            matches!(UrdfModel::from_xml(&bad), Err(UrdfError::Invalid { .. })),
            "{bad}"
        );
    }
}

fn coordinate(q: &Symbol, speed: &str, acceleration: &str) -> GeneralizedCoord {
    GeneralizedCoord::new(q.clone(), Symbol::new(speed), Symbol::new(acceleration))
}

fn assert_exact(actual: Expr, expected: Expr) {
    assert!(
        prove_zero(
            &sub(actual.clone(), expected.clone()),
            MechanicsLimits::default()
        )
        .unwrap(),
        "actual {actual:?}; expected {expected:?}"
    );
}
