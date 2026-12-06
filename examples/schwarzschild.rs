use std::error::Error;

use symrs_core::{Symbol, sym};
use symrs_gravity::bhpt::{
    schwarzschild::DarbouxPair,
    spectrum::{schwarzschild_gravitational_fundamental, schwarzschild_leaver_residual},
};

fn main() -> Result<(), Box<dyn Error>> {
    let pair = DarbouxPair::new(Symbol::new("r"), &sym("M"), &sym("ell"))?;
    println!("Both symbolic Darboux identities hold: {}", pair.certify()?);
    let root = schwarzschild_gravitational_fundamental()?;
    let residual = schwarzschild_leaver_residual(-2, 2, &root, 1536)?;
    let re = root.real().to_f64().ok_or("non-finite real frequency")?;
    let im = root
        .imaginary()
        .to_f64()
        .ok_or("non-finite imaginary frequency")?;
    let residual_re = residual.real().to_f64().ok_or("non-finite residual")?;
    let residual_im = residual.imaginary().to_f64().ok_or("non-finite residual")?;
    println!("Schwarzschild (s,l,n)=(-2,2,0): Mω = {re:.15} {im:+.15}i");
    println!(
        "Depth-1536 |continued-fraction residual| = {:.3e}",
        residual_re.hypot(residual_im)
    );
    Ok(())
}
