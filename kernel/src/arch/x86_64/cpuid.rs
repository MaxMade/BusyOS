use bitfield_struct::bitfield;

/// Typed interface for a single CPUID leaf.
///
/// `EAX` is the primary leaf index and `ECX` is the sub-leaf index passed
/// to the `CPUID` instruction. Most leaves use `ECX = 0`.
///
/// Implementors define how the four raw output registers map to typed fields
/// via [`from_raw`](CPUID::from_raw).
pub trait CPUID<const EAX: u32, const ECX: u32>
where
    Self: Sized,
{
    /// Returns the raw EAX output register value.
    fn eax(&self) -> u32;

    /// Returns the raw EBX output register value.
    fn ebx(&self) -> u32;

    /// Returns the raw ECX output register value.
    fn ecx(&self) -> u32;

    /// Returns the raw EDX output register value.
    fn edx(&self) -> u32;

    /// Constructs a typed leaf value from the four raw CPUID output registers.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the values were produced by executing
    /// `CPUID` with leaf `EAX` and sub-leaf `ECX`. Passing arbitrary values
    /// is safe in the memory-safety sense but will produce a meaningless result.
    unsafe fn from_raw(eax: u32, ebx: u32, ecx: u32, edx: u32) -> Self;

    /// Executes `CPUID` with the leaf and sub-leaf encoded in the type
    /// parameters and returns the typed result.
    ///
    /// # Safety
    ///
    /// The caller must verify that the CPU supports this leaf before calling:
    /// - For basic leaves (`EAX < 0x80000000`): leaf `0x00000000` EAX must
    ///   be >= `EAX`.
    /// - For extended leaves (`EAX >= 0x80000000`): leaf `0x80000000` EAX
    ///   must be >= `EAX`.
    ///
    /// Executing `CPUID` with an unsupported leaf returns undefined values.
    unsafe fn read() -> Self {
        let (eax, ebx, ecx, edx): (u32, u32, u32, u32);
        unsafe {
            // LLVM reserves `rbx`, so it cannot be named as an output. It is kept
            // in another register meanwhile, and the exchange restores it and
            // fetches the result in one step.
            core::arch::asm!(
                "mov {rbx_tmp:r}, rbx",
                "cpuid",
                "xchg {rbx_tmp:r}, rbx",
                inout("eax") EAX     => eax,
                inout("ecx") ECX     => ecx,
                out("edx")   edx,
                rbx_tmp = out(reg)   ebx,
                options(nostack, nomem, preserves_flags),
            );
        }
        unsafe { Self::from_raw(eax, ebx, ecx, edx) }
    }
}

/// CPUID leaf `0x00000001` ECX — feature information.
///
/// Only the bits the kernel acts on are named; the rest are left unnamed
/// rather than described, since nothing reads them.
#[bitfield(u32)]
pub struct FeatureInformationECX {
    /// Reserved/Unused (bits [20:0]).
    #[bits(21)]
    __: u32,

    /// x2APIC Support (`X2APIC`, bit 21).
    ///
    /// When set, the processor supports the x2APIC capability and can be placed
    /// into the x2APIC mode.
    #[bits(1, access = RO)]
    pub x2apic: bool,

    /// Reserved/Unused (bits [31:22]).
    #[bits(10)]
    __: u16,
}

/// CPUID leaf `0x00000001` EDX — feature information.
///
/// Only the bits the kernel acts on are named; the rest are left unnamed
/// rather than described, since nothing reads them.
#[bitfield(u32)]
pub struct FeatureInformationEDX {
    /// Reserved (bits [15:0]).
    #[bits(16)]
    __: u16,

    /// Page Attribute Table (`PAT`, bit 16).
    ///
    /// When set, the `IA32_PAT` MSR exists and the `PAT` bit of a leaf page
    /// table entry selects one of its eight memory types. Must be checked
    /// before `IA32_PAT` is read or written, see
    /// [`install_pat`](crate::arch::x86_64::paging::install_pat).
    #[bits(1, access = RO)]
    pub pat: bool,

    /// Reserved (bits [31:17]).
    #[bits(15)]
    __: u16,
}

/// Typed result of CPUID leaf `0x00000001`.
///
/// Provides processor signature and feature information.
///
/// Note: EAX (processor signature) and EBX (brand index, `CLFLUSH` size, local
/// APIC id) are exposed as raw `u32` values since their sub-fields are not
/// required for feature detection.
pub struct FeatureInformation {
    eax: u32,
    ebx: u32,
    /// Feature Information `ecx` register.
    pub ecx: FeatureInformationECX,
    /// Feature Information `edx` register.
    pub edx: FeatureInformationEDX,
}

impl CPUID<0x00000001, 0x0> for FeatureInformation {
    fn eax(&self) -> u32 {
        self.eax
    }

    fn ebx(&self) -> u32 {
        self.ebx
    }

    fn ecx(&self) -> u32 {
        self.ecx.into_bits()
    }

    fn edx(&self) -> u32 {
        self.edx.into_bits()
    }

    unsafe fn from_raw(eax: u32, ebx: u32, ecx: u32, edx: u32) -> Self {
        Self {
            eax,
            ebx,
            ecx: FeatureInformationECX::from_bits(ecx),
            edx: FeatureInformationEDX::from_bits(edx),
        }
    }
}

/// CPUID leaf `0x80000001` ECX — extended feature identifiers.
///
/// Note: EAX (extended processor signature) and EBX (reserved on Intel,
/// brand/package on AMD) are exposed as raw `u32` values since their
/// sub-fields are either reserved or not required for feature detection.
#[bitfield(u32)]
pub struct ExtendedFunctionECX {
    /// `LAHF`/`SAHF` in 64-bit mode (bit 0).
    ///
    /// When set, the `LAHF` and `SAHF` instructions are available in 64-bit
    /// mode.
    #[bits(1, access = RO)]
    pub lahf_lm: bool,

    /// Reserved (bits [4:1]).
    #[bits(4)]
    __: u8,

    /// `LZCNT` instruction (bit 5).
    ///
    /// When set, the `LZCNT` (leading zero count) instruction is available.
    #[bits(1, access = RO)]
    pub lzcnt: bool,

    /// Reserved (bits [7:6]).
    #[bits(2)]
    __: u8,

    /// `PREFETCHW` instruction (bit 8).
    ///
    /// When set, the `PREFETCHW` instruction is available for write-intent
    /// prefetching.
    #[bits(1, access = RO)]
    pub prefetchw: bool,

    /// Reserved (bits [31:9]).
    #[bits(23)]
    __: u32,
}

/// CPUID leaf `0x80000001` EDX — extended feature identifiers.
#[bitfield(u32)]
pub struct ExtendedFunctionEDX {
    /// Reserved (bits [10:0]).
    #[bits(11)]
    __: u16,

    /// `SYSCALL`/`SYSRET` in 64-bit mode (bit 11).
    ///
    /// When set, `SYSCALL` and `SYSRET` are available in 64-bit mode.
    /// Both this bit and [`EFER::sce`] must be set for `SYSCALL` to work.
    #[bits(1, access = RO)]
    pub syscall: bool,

    /// Reserved (bits [19:12]).
    #[bits(8)]
    __: u8,

    /// No-Execute page protection (`NX`/`XD`, bit 20).
    ///
    /// When set, the Execute Disable bit (bit 63) in page table entries is
    /// supported. Must be set before enabling [`EFER::nxe`].
    #[bits(1, access = RO)]
    pub nx: bool,

    /// Reserved (bits [25:21]).
    #[bits(5)]
    __: u8,

    /// 1 GiB page support (`PDPE1GB`, bit 26).
    ///
    /// When set, the PS bit in PDPE entries can be used to map 1 GiB pages.
    /// Must be verified before using [`Granularity::Gigantic`].
    #[bits(1, access = RO)]
    pub pdpe1gb: bool,

    /// `RDTSCP` instruction and `IA32_TSC_AUX` MSR (bit 27).
    #[bits(1, access = RO)]
    pub rdtscp: bool,

    /// Reserved (bit 28).
    #[bits(1)]
    __: u8,

    /// Long mode (`LM`, bit 29).
    ///
    /// When set, the CPU supports 64-bit long mode. Must be set before
    /// enabling [`EFER::lme`].
    #[bits(1, access = RO)]
    pub lm: bool,

    /// Reserved (bits [31:30]).
    #[bits(2)]
    __: u8,
}

/// Typed result of CPUID leaf `0x80000001`.
///
/// Provides extended processor and feature information
pub struct ExtendedFunction {
    eax: u32,
    ebx: u32,
    /// Extended Feature `ecx` register.
    pub ecx: ExtendedFunctionECX,
    /// Extended Feature `edx` register.
    pub edx: ExtendedFunctionEDX,
}

impl CPUID<0x80000001, 0x0> for ExtendedFunction {
    fn eax(&self) -> u32 {
        self.eax
    }

    fn ebx(&self) -> u32 {
        self.ebx
    }

    fn ecx(&self) -> u32 {
        self.ecx.into_bits()
    }

    fn edx(&self) -> u32 {
        self.edx.into_bits()
    }

    unsafe fn from_raw(eax: u32, ebx: u32, ecx: u32, edx: u32) -> Self {
        Self {
            eax,
            ebx,
            ecx: ExtendedFunctionECX::from_bits(ecx),
            edx: ExtendedFunctionEDX::from_bits(edx),
        }
    }
}

/// CPUID leaf `0x00000007` sub-leaf `0x0` EBX — structured extended feature
/// identifiers.
#[bitfield(u32)]
pub struct StructuredExtendedFeatureEBX {
    /// `FSGSBASE` instructions (bit 0).
    ///
    /// When set, the `RDFSBASE`, `RDGSBASE`, `WRFSBASE` and `WRGSBASE`
    /// instructions are supported. Executing them additionally requires
    /// `CR4.FSGSBASE` to be set, otherwise a `#UD` exception is raised.
    #[bits(1, access = RO)]
    pub fsgsbase: bool,

    /// Reserved (bits [31:1]).
    #[bits(31)]
    __: u32,
}

/// Typed result of CPUID leaf `0x00000007` sub-leaf `0x0`.
///
/// Provides structured extended feature information.
///
/// Note: EAX (maximum supported sub-leaf), ECX and EDX are exposed as raw
/// `u32` values since their sub-fields are not required for feature detection.
pub struct StructuredExtendedFeature {
    eax: u32,
    /// Structured Extended Feature `ebx` register.
    pub ebx: StructuredExtendedFeatureEBX,
    ecx: u32,
    edx: u32,
}

impl CPUID<0x00000007, 0x0> for StructuredExtendedFeature {
    fn eax(&self) -> u32 {
        self.eax
    }

    fn ebx(&self) -> u32 {
        self.ebx.into_bits()
    }

    fn ecx(&self) -> u32 {
        self.ecx
    }

    fn edx(&self) -> u32 {
        self.edx
    }

    unsafe fn from_raw(eax: u32, ebx: u32, ecx: u32, edx: u32) -> Self {
        Self {
            eax,
            ebx: StructuredExtendedFeatureEBX::from_bits(ebx),
            ecx,
            edx,
        }
    }
}

/// Typed result of CPUID leaf `0x80000000`.
///
/// Tells which extended leaves exist, which has to be checked before reading
/// any other of them. This one can be read on every CPU with long mode.
///
/// Note: EBX, ECX and EDX (vendor string on AMD, reserved on Intel) are exposed
/// as raw `u32` values since they are not required for feature detection.
pub struct ExtendedFunctionLimit {
    /// The highest extended leaf the CPU supports.
    pub eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
}

impl CPUID<0x80000000, 0x0> for ExtendedFunctionLimit {
    fn eax(&self) -> u32 {
        self.eax
    }

    fn ebx(&self) -> u32 {
        self.ebx
    }

    fn ecx(&self) -> u32 {
        self.ecx
    }

    fn edx(&self) -> u32 {
        self.edx
    }

    unsafe fn from_raw(eax: u32, ebx: u32, ecx: u32, edx: u32) -> Self {
        Self { eax, ebx, ecx, edx }
    }
}

/// CPUID leaf `0x80000007` EDX — advanced power management.
///
/// Only the bits the kernel acts on are named; the rest are left unnamed
/// rather than described, since nothing reads them.
#[bitfield(u32)]
pub struct AdvancedPowerManagementEDX {
    /// Reserved/Unused (bits [7:0]).
    #[bits(8)]
    __: u8,

    /// Invariant TSC (bit 8, `TscInvariant` on AMD).
    ///
    /// When set, the time stamp counter runs at a constant rate in all P-, C-
    /// and T-states, so it can serve as a clock. Says neither what that rate
    /// is, nor that the counters of all cores agree.
    ///
    /// A hypervisor may hide the bit although the TSC is invariant, as a guest
    /// that relies on it cannot be moved to another host.
    #[bits(1, access = RO)]
    pub invariant_tsc: bool,

    /// Reserved/Unused (bits [31:9]).
    #[bits(23)]
    __: u32,
}

/// Typed result of CPUID leaf `0x80000007`.
///
/// Provides advanced power management information. Only exists if
/// [`ExtendedFunctionLimit::eax`] is at least `0x80000007`. Without it, the TSC
/// is not known to be invariant.
///
/// Note: EAX, EBX and ECX (reserved on Intel, processor feedback and RAS
/// capabilities on AMD) are exposed as raw `u32` values since their sub-fields
/// are not required for feature detection.
pub struct AdvancedPowerManagement {
    eax: u32,
    ebx: u32,
    ecx: u32,
    /// Advanced Power Management `edx` register.
    pub edx: AdvancedPowerManagementEDX,
}

impl CPUID<0x80000007, 0x0> for AdvancedPowerManagement {
    fn eax(&self) -> u32 {
        self.eax
    }

    fn ebx(&self) -> u32 {
        self.ebx
    }

    fn ecx(&self) -> u32 {
        self.ecx
    }

    fn edx(&self) -> u32 {
        self.edx.into_bits()
    }

    unsafe fn from_raw(eax: u32, ebx: u32, ecx: u32, edx: u32) -> Self {
        Self {
            eax,
            ebx,
            ecx,
            edx: AdvancedPowerManagementEDX::from_bits(edx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invariant_tsc_is_bit_eight() {
        assert!(AdvancedPowerManagementEDX::from_bits(1 << 8).invariant_tsc());
        assert!(!AdvancedPowerManagementEDX::from_bits(!(1 << 8)).invariant_tsc());
    }

    /// The bootloader relies on this bit for the kernel's clock.
    #[test]
    fn rdtscp_is_bit_27() {
        let leaf = unsafe { ExtendedFunction::read() };
        let expected = core::arch::x86_64::__cpuid(0x8000_0001);
        assert_eq!(leaf.edx.rdtscp(), expected.edx & (1 << 27) != 0);

        let with = |edx| unsafe { ExtendedFunction::from_raw(0, 0, 0, edx) };
        assert!(with(1 << 27).edx.rdtscp());
        assert!(!with(!(1 << 27)).edx.rdtscp());
    }

    /// The leaf is read from the CPU the test runs on, as `core` does.
    #[test]
    fn advanced_power_management_matches_core() {
        let limit = unsafe { ExtendedFunctionLimit::read() };
        assert_eq!(limit.eax, core::arch::x86_64::__cpuid(0x8000_0000).eax);
        if limit.eax < 0x8000_0007 {
            return;
        }

        let leaf = unsafe { AdvancedPowerManagement::read() };
        let expected = core::arch::x86_64::__cpuid(0x8000_0007);
        assert_eq!(leaf.edx(), expected.edx);
        assert_eq!(leaf.edx.invariant_tsc(), expected.edx & (1 << 8) != 0);
    }

    /// `ebx` takes a detour, as LLVM reserves `rbx`. The vendor string in leaf
    /// `0x80000000` or the features in leaf `0x7` show whether it arrives.
    #[test]
    fn ebx_matches_core() {
        let limit = unsafe { ExtendedFunctionLimit::read() };
        assert_eq!(limit.ebx(), core::arch::x86_64::__cpuid(0x8000_0000).ebx);

        if core::arch::x86_64::__cpuid(0).eax >= 7 {
            let features = unsafe { StructuredExtendedFeature::read() };
            let expected = core::arch::x86_64::__cpuid_count(7, 0);
            assert_eq!(features.ebx(), expected.ebx);
        }
    }
}
