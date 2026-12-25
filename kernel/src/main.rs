#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]
#![feature(unsize)]
#![feature(coerce_unsized)]
#![feature(try_trait_v2)]
#![feature(try_trait_v2_residual)]

pub mod arch;
pub mod driver;
pub mod fs;
pub mod kernel;
pub mod mem;
pub mod sched;
pub mod user;
pub mod utils;

#[cfg(test)]
fn main() {
    // Must never be used - just to make the compiler happy
    loop {}
}
