use symrs_core::Expr;
use symrs_hep::Kinematics;

use super::support::*;

#[test]
fn kinematics_massless_dot_products() {
    let kinematics = Kinematics::massless();
    let momenta = kinematics.momenta();
    assert_rational_eq(
        &kinematics.dot_indexed(0, 1).expect("dot"),
        &Expr::mul([Expr::rational(1, 2).expect("one half"), Expr::symbol("s")]),
    );
    assert_rational_eq(
        &kinematics.dot_indexed(0, 2).expect("dot"),
        &Expr::mul([
            Expr::rational(-1, 2).expect("minus one half"),
            Expr::symbol("t"),
        ]),
    );
    assert_rational_eq(
        &kinematics.dot_indexed(0, 3).expect("dot"),
        &Expr::mul([
            Expr::rational(-1, 2).expect("minus one half"),
            Expr::symbol("u"),
        ]),
    );
    assert_eq!(
        kinematics.dot(&momenta[0], &momenta[0]).expect("on-shell"),
        Expr::integer(0)
    );
}

#[test]
fn kinematics_massive_dot_products() {
    let electron = Expr::symbol("me");
    let muon = Expr::symbol("mm");
    let kinematics = Kinematics::new([
        electron.clone(),
        electron.clone(),
        muon.clone(),
        muon.clone(),
    ]);
    let masses = Expr::add([
        Expr::mul([electron.clone(), electron.clone()]),
        Expr::mul([electron.clone(), electron.clone()]),
        Expr::mul([muon.clone(), muon.clone()]),
        Expr::mul([muon.clone(), muon.clone()]),
    ]);
    let s_from_dots = Expr::add([
        Expr::mul([Expr::integer(2), kinematics.dot_indexed(0, 1).expect("dot")]),
        Expr::mul([electron.clone(), electron.clone()]),
        Expr::mul([electron.clone(), electron.clone()]),
    ]);
    let t_from_dots = Expr::add([
        Expr::mul([electron.clone(), electron.clone()]),
        Expr::mul([muon.clone(), muon.clone()]),
        Expr::mul([
            Expr::integer(-2),
            kinematics.dot_indexed(0, 2).expect("dot"),
        ]),
    ]);
    let u_from_dots = Expr::add([
        Expr::mul([electron.clone(), electron.clone()]),
        Expr::mul([muon.clone(), muon.clone()]),
        Expr::mul([
            Expr::integer(-2),
            kinematics.dot_indexed(0, 3).expect("dot"),
        ]),
    ]);
    assert_rational_eq(&s_from_dots, &kinematics.s());
    assert_rational_eq(&t_from_dots, &kinematics.t());
    assert_rational_eq(&u_from_dots, &kinematics.u());
    let _ = masses;
    assert_eq!(kinematics.masses().len(), 4);
}
