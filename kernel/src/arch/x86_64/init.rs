use crate::arch::BOOT_CPUID;
use crate::arch::CPU;
use crate::arch::CPUID;
use crate::arch::Paging;
use crate::arch::generic::cpu::CPU as _;
use crate::arch::generic::cpu::CPUID;
use crate::arch::generic::paging::Paging as _;
use crate::arch::x86_64::gdt::Gdt;
use crate::arch::x86_64::idt::Idt;
use crate::arch::x86_64::paging::KERNEL_PAGING;
use crate::core_local;
use crate::driver::irq::IRQCapable;
use crate::driver::module::Modules;
use crate::driver::timer::{Timer as _, Timers};
use crate::driver::x86_64::x2apic::X2Apic;
use crate::fs::{initrd, vfs};
use crate::kernel::bootinfo::{BOOTINFO, Bootinfo};
use crate::kernel::core_local::{PerCPU, init_block_base};
use crate::kernel::handler::Epilogue;
use crate::kernel::locking::{Init, RootToken};
use crate::kernel::printk;
use crate::kernel::printk::LogLevel;
use crate::kernel::time::MilliSeconds;
use crate::kernel::time::TimeUnit;
use crate::kernel::tresult::TResult;
use crate::mem::heap::Heap;
use crate::mem::page_frames::EarlyPageFrames;
use crate::mem::page_frames::PageFrames;
use crate::printkln;

use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

unsafe extern "C" {
    /// First byte of the `.percpu` template, defined by the linker script.
    static _percpu_start: u8;
}

#[repr(C, align(16))] // TODO(@MaxMade): Somehow, use CPU::STACK_ALIGNMENT instead...
#[derive(Debug, Clone, Copy)]
pub struct Stack([u8; CPU::KERNEL_STACK_SIZE]);

core_local! {
    #[export_offset(__boot_stack_offset)]
    /// Stack the bootstrap stub runs on, one per core.
    ///
    /// Never read as a Rust value: the stub reaches it before any core has a
    /// `GS` base, as
    ///
    /// ```text
    /// _percpu_start + __boot_stack_offset(cpu_id) + __BOOT_STACK_SIZE
    /// ```
    ///
    /// which is the top of this core's stack, and grows down from there.
    pub static BOOT_STACK: Stack = Stack([0; CPU::KERNEL_STACK_SIZE]);
}

/// Size of one boot stack, for the bootstrap stub to turn
/// `__boot_stack_offset` into a stack pointer.
///
/// `__boot_stack_offset` names the *start* of a core's `BOOT_STACK` slot,
/// while a stack has to be entered at its top, so the stub needs the size as
/// well — and it cannot see `CPU::KERNEL_STACK_SIZE` itself, since `head.S`
/// is assembled on its own.
///
/// The slot holds a `PerCPU<Stack>`, i.e. the stack behind a header of
/// unspecified size, so the top computed this way can be up to that header's
/// size below the slot's end. It is never *past* it, which is what matters:
/// growing down from it stays inside this core's own slot. The stack stays
/// aligned, too — the slot is `align_of::<Stack>()`-aligned and the size is a
/// multiple of that.
#[unsafe(no_mangle)]
pub static __BOOT_STACK_SIZE: usize = size_of::<Stack>();

/// Points `gs` at the core-local block of `cpu_id` and installs the id in it.
///
/// Publishing the id here is what makes it reachable as `CPUID.with(...)`
/// from anywhere on this core, instead of being threaded through call chains
/// from the entry point. It has to happen after `GS` is set, since the store
/// resolves this core's block through it like every other core-local access.
///
/// # Safety
///
/// `cpu_id` must be the id this core was handed, and below the number of
/// cores the bootloader replicated the core-local template for. Calling this
/// with another core's id points two cores at the same block.
///
/// This must further be the first Rust code to run on this core, and run
/// exactly once: the id is written into the block directly, without the
/// guards a regular core-local store takes.
///
/// # Panics
///
/// If `cpu_id` does not fit a [`CPUID`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __init_gs(cpu_id: usize) {
    // SAFETY: the caller guarantees that `cpu_id` is this core's own id and
    // that no core-local variable has been touched yet.
    let base = unsafe { init_block_base(cpu_id) };

    // SAFETY: `base` is the block belonging to this core, which is what `GS`
    // is expected to anchor; `CR4.FSGSBASE` is set per the contract above.
    unsafe { CPU::set_gs_base(base as _) };

    let id = match CPUID::try_from(cpu_id) {
        Ok(id) => id,
        Err(_) => panic!("core id {cpu_id} does not fit a `CPUID`"),
    };

    // Installed by hand instead of through `CPUID.set`, which wants a token
    // this early in boot and would mask interrupts to keep a prologue on this
    // core out of the slot — there is no lock hierarchy yet, and no prologue
    // to fend off. The slot is reached the way `offset` prescribes,
    // `_percpu_start + VAR.offset(cpu_id)`, which is how the stub finds this
    // core's boot stack as well.
    let slot = (&raw const _percpu_start) as usize + CPUID.offset(cpu_id);

    // SAFETY: `slot` is this core's copy of `CPUID`, so it is a `PerCPU`
    // living in the `.percpu` template `with_value` asks for. Nothing can
    // observe the write: this core has touched no core-local variable yet,
    // and no other core reaches this block.
    unsafe {
        core::ptr::with_exposed_provenance_mut::<PerCPU<CPUID>>(slot).write(PerCPU::with_value(id))
    };
}

static RAW_CPUID: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn start() -> i32 {
    let root_token = unsafe { RootToken::forge() };

    // Start-up runs on the epilogue level, the top of the hierarchy: an
    // interrupt only runs its prologue, and its epilogue waits until the
    // level is left. `schedule` hands the level over to the core's first
    // thread, and the idle thread leaves it, once the core can schedule. The
    // boot context never leaves it: it ends in `schedule`, which never
    // returns. Its token is an init one, so that a mutex spins rather than
    // sleeps, see `InitToken`.
    let mut epilogue = Epilogue::enter_init(root_token);
    epilogue.execute(|token| ((), init_boot_core(token)));

    crate::sched::scheduler::schedule(epilogue)
}

/// Sets up what the boot core needs, for itself and for all the other cores,
/// and then starts the other cores.
fn init_boot_core(token: InitToken) -> InitToken {
    // Get current cpu ID
    let (cpu_id, mut token) = CPUID.with_mut(token, |cpuid| {
        let id = CPUID::try_from(RAW_CPUID.fetch_add(1, AtomicOrdering::Relaxed)).unwrap();
        *cpuid = id;
        id
    });

    // TODO(@MaxMade): Remove me as soon as BOOTINFO is actually used.
    let bootinfo = unsafe { BOOTINFO.assume_init_ref() };

    // Initialise global heap allocator
    if cpu_id == BOOT_CPUID {
        token = unsafe { Heap::early_initialisation(token) };
    }

    // Setup kernel mapping
    let (paging, t): (Paging<EarlyPageFrames>, InitToken) =
        match Paging::kernel_mapping(bootinfo, token) {
            TResult::Ok((paging, t)) => (paging, t),
            TResult::Err((error, _)) => panic!("Unable to setup kernel mapping: {}", error),
        };
    token = t;
    unsafe { paging.activate() };

    // Kept for good, see `KERNEL_PAGING`: page tables must never be dropped,
    // and every core keeps running on these.
    let (mut kernel_paging, t) = KERNEL_PAGING.acquire(token);
    if let Some(previous) = kernel_paging.replace(paging) {
        // Forgotten rather than dropped, which would panic on its own.
        core::mem::forget(previous);
        panic!("Kernel page tables set up twice");
    }
    token = kernel_paging.release(t);

    // Prepare page frames
    token = PageFrames::handover_from_early(token);
    token = unsafe { PageFrames::init_from_bootinfo(token) };

    // Prepare GDT and IDT, which every core shares
    token = unsafe { Gdt::init(token) };
    token = unsafe { Idt::init(token) };

    // What every core does for itself, the boot core included
    token = unsafe { init_core(token) };

    // Prepare printk!
    token = printk::init(LogLevel::Info, token);
    crate::printkln!(LogLevel::Info, "BusyOS Kernel");

    // Initialise modules
    token = Modules::init(token);

    // Setup timer
    token = init_timer(token);

    // Create the root filesystem from the initrd
    token = init_root(bootinfo, token);

    // Start the other cores, now that everything they rely on is in place
    crate::arch::x86_64::smp::start_other_cores(token)
}

/// Creates the root filesystem, filled from the initrd if there is one, and
/// makes it the root directory of the system.
///
/// On the boot core only, before the others start, so that every core finds a
/// root directory.
///
/// # Panics
///
/// If the root filesystem cannot be created: there is nothing to go on with.
fn init_root(bootinfo: &Bootinfo, token: InitToken) -> InitToken {
    // SAFETY: the bootloader passed `bootinfo`. It loaded the initrd into
    // memory it does not report as free, so no allocator hands it out, and
    // nothing writes to it.
    let archive = unsafe { initrd::archive(bootinfo) };

    match initrd::create_root(archive, token) {
        TResult::Ok((root, token)) => {
            vfs::set_root(root);
            token
        }
        TResult::Err((error, _)) => panic!("Unable to create root filesystem: {}", error),
    }
}

/// The token every core starts out with: its root token as an init one, which
/// the epilogue level, the top of the hierarchy, hands to start-up, see
/// `start`.
///
/// The core does not run threads before `schedule`, so nothing may sleep: a
/// mutex taken with a token acquired on top of this one spins instead.
type InitToken = Init<RootToken>;

/// What every core has to set up for itself, the boot core included.
///
/// Loads the GDT and IDT the boot core built, since `GDTR` and `IDTR` are
/// per-core registers, and switches the core's own local APIC into x2APIC
/// mode, since every core has one of its own.
///
/// # Safety
///
/// [`Gdt::init`] and [`Idt::init`] must have run, on the boot core, and this
/// must run once per core, before the core uses its local APIC.
unsafe fn init_core(token: InitToken) -> InitToken {
    // SAFETY: the boot core built both tables, see the function's contract.
    let token = unsafe { Gdt::load(token) };
    let token = unsafe { Idt::load(token) };

    // A core without x2APIC simply goes on without: the x2APIC driver does
    // not register then, on the boot core, and nothing else uses it.
    //
    // SAFETY: nothing on this core uses its local APIC yet. Once it is in
    // x2APIC mode, its identifier can be read, and `__init_gs` has set the
    // core's `CPUID`.
    if unsafe { X2Apic::enable_local() } {
        unsafe { X2Apic::record_local_id() };
    }

    // Counted once it can be reached, so that a panic waits for it to stop
    crate::driver::ipi::core_online();

    token
}

/// Starts the calling core's timer, ticking every 10 ms.
///
/// Every core does this for itself: a timer such as the local APIC's only
/// interrupts the core it is set up on. A core that cannot have one logs why
/// and goes on without.
fn init_timer(token: InitToken) -> InitToken {
    let mut token = token;

    match Timers::get(token) {
        (Some(timer), t) => {
            let t = match timer.enable_irqs(t) {
                TResult::Ok(((), t)) => t,
                TResult::Err((error, t)) => printkln!(
                    LogLevel::Error,
                    t,
                    "Unable to unmask system timer: {}",
                    error
                ),
            };

            let interval = MilliSeconds::from(10).to_nanoseconds_lossy();
            match timer.setup(interval, true, t) {
                TResult::Ok(((), t)) => token = t,
                TResult::Err((error, t)) => {
                    token = printkln!(
                        LogLevel::Error,
                        t,
                        "Unable to setup system timer: {}",
                        error
                    );
                }
            }
        }
        (None, t) => {
            token = printkln!(
                LogLevel::Warn,
                t,
                "Unable to setup system timer: no timer found"
            );
        }
    }

    token
}

/// Rust entry of every core but the boot core.
///
/// Called by `__ap_start` (see `ap_trampoline.S`) once the core runs on its
/// own boot stack, with the kernel's page tables, the boot core's `CR4` and
/// `EFER`, and its own core-local block in `GS`, whose `CPUID` `__init_gs`
/// has filled in with `cpu_id`.
///
/// Everything the boot core sets up for all of them, such as the heap, the
/// page tables, the GDT and IDT and the drivers, is already in place: the
/// boot core only starts the others once it is.
#[unsafe(no_mangle)]
pub extern "C" fn start_ap(cpu_id: usize) -> ! {
    // SAFETY: this is the core's first Rust code after `__init_gs`, and it
    // holds no token yet.
    let root_token = unsafe { RootToken::forge() };

    // On the epilogue level, with an init token, as on the boot core, see
    // `start`.
    let mut epilogue = Epilogue::enter_init(root_token);
    epilogue.execute(|token| {
        // SAFETY: the boot core has built the GDT and IDT before starting
        // this core, and this runs once, before the core uses its local APIC.
        let token = unsafe { init_core(token) };

        let token = printkln!(LogLevel::Info, token, "Core {} is up", cpu_id);

        // The timer the boot core set up for itself only interrupts the boot
        // core, so this core arms its own.
        ((), init_timer(token))
    });

    crate::sched::scheduler::schedule(epilogue)
}
