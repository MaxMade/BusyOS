#![no_std]
#![no_main]

pub mod arch;
pub mod elf_loader;
pub mod gop;
pub mod initrd;
pub mod memory_map;
pub mod paging;

extern crate alloc;

use busyos::kernel::locking::{Init, RootToken};
use uefi::prelude::*;
use uefi::println;

use crate::arch::generic::features::Features;
use crate::arch::generic::handover::HandOver;

/// Path to the kernel ELF on the ESP, relative to the volume root.
pub const KERNEL_PATH: &str = r"\EFI\BOOT\busyos.elf";

/// Path to the optional initrd on the ESP, relative to the volume root.
pub const INITRD_PATH: &str = r"\EFI\BOOT\initrd.img";

#[entry]
fn main() -> Status {
    uefi::helpers::init().unwrap();

    // Starting the bootloader
    println!("Welcome to BUSYOS!");
    println!("Starting BUSYOS UEFI Bootloader...");

    // The bootloader runs before anything schedules, so it holds an init
    // token, which reaches every level, the epilogue level at the top
    // included.
    let token = Init(unsafe { RootToken::forge() });

    // Try to load BUSYOS kernel ELF
    let handle = uefi::boot::image_handle();
    let kernel_elf = elf_loader::ELF::read(KERNEL_PATH, handle);
    let bootinfo = kernel_elf.load();

    // Load the initrd, if the ESP provides one
    match initrd::load(INITRD_PATH, handle) {
        Some((start, size)) => {
            println!("Loaded initrd ({} bytes)", size);
            bootinfo.initrd_start = start;
            bootinfo.initrd_size = size;
        }
        None => println!("No initrd found, continuing without"),
    }

    // Check and active extensions
    arch::Features::activate();

    // Create page tables for hand-over
    let (mut handover, token) = arch::HandOver::prepare(bootinfo, token);

    // Begin handover
    println!("Beginning handover to BUSYOS Kernel...");

    // Exit boot service.
    //
    // # Safety
    //
    // From then on, only UEFI configuration tables and runtime service can be used.
    let memory_map = unsafe { uefi::boot::exit_boot_services(None) };
    memory_map::parse(memory_map, bootinfo);

    // Done with the locking hierarchy.
    drop(token);

    // Perform handover
    // TODO(@MaxMade): Currently only the boot processor is started...
    let poweroff = unsafe { handover.handover(0) };

    // Perform shutdown
    if poweroff {
        uefi::runtime::reset(runtime::ResetType::SHUTDOWN, Status::SUCCESS, None);
    } else {
        uefi::runtime::reset(runtime::ResetType::WARM, Status::SUCCESS, None);
    }
}
