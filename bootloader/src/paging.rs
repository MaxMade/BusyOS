use busyos::kernel::tresult::TResult;
use core::ffi::c_void;

use busyos::{
    arch::generic::paging::{Error as PagingError, PageFrameAllocator, PhysicalAddress},
    kernel::locking::{
        CanAcquire, PreviousToken,
        level::{Memory, MemoryManagement},
    },
};

/// A static [`PageFrameAllocator`].
pub struct UEFIPageFrameAllocator;

impl PageFrameAllocator for UEFIPageFrameAllocator {
    fn allocate<Token>(token: Token) -> TResult<Token, PhysicalAddress<c_void>, PagingError>
    where
        Token: CanAcquire<Memory> + PreviousToken,
    {
        // One 4 KiB page, which is all UEFI hands out anyway.
        let phys_addr = match uefi::boot::allocate_pages(
            uefi::boot::AllocateType::AnyPages,
            uefi::boot::MemoryType::LOADER_DATA,
            1,
        ) {
            Ok(mem) => PhysicalAddress::new(mem.as_ptr().cast()),
            Err(_) => {
                return TResult::Err((PagingError::OutOfMemory, token));
            }
        };

        TResult::Ok((phys_addr, token))
    }

    unsafe fn deallocate<Token>(_: PhysicalAddress<c_void>, token: Token) -> Token
    where
        Token: CanAcquire<Memory> + PreviousToken,
    {
        // XXX: Leak memory...
        //
        // The `UEFIPageFrameAllocator` is only available as part of the boot
        // services. Therefore, we even try to free the pages...

        token
    }
}

pub type Paging = busyos::arch::Paging<UEFIPageFrameAllocator>;

pub fn prepare_handover<Token>(token: Token) -> (Paging, Token)
where
    Token: CanAcquire<MemoryManagement> + PreviousToken,
{
    match unsafe { Paging::temporary_upper_half(token) } {
        TResult::Ok((paging, token)) => (paging, token),
        TResult::Err((error, _)) => {
            panic!("Unable to prepare page tables for hand-over: {}", error);
        }
    }
}
