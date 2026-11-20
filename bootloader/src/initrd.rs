//! Helpers for loading the optional initial ramdisk.

use core::ffi::c_void;

use busyos::arch::generic::paging::PhysicalAddress;
use uefi::proto::media::file::{File, FileAttribute, FileMode, FileType};

/// Try to load the initrd at `path` from the EFI root volume (identified by
/// `image_handle`) into memory that outlives boot services.
///
/// Returns its physical address (UEFI identity maps memory) and size, or
/// [`None`] if there is no such file or it is empty.
///
/// # Panics
///
/// If the file exists but cannot be read.
pub fn load(path: &str, image_handle: uefi::Handle) -> Option<(PhysicalAddress<c_void>, usize)> {
    let mut file_system = uefi::boot::get_image_file_system(image_handle)
        .unwrap_or_else(|error| panic!("Unable to get image file system: {}", error));
    let mut volume = file_system
        .open_volume()
        .unwrap_or_else(|error| panic!("Unable to open volume: {}", error));

    let mut buf = [0u16; 128];
    let path = uefi::CStr16::from_str_with_buf(path, &mut buf).unwrap();

    // A missing initrd is not an error
    let file = volume
        .open(path, FileMode::Read, FileAttribute::empty())
        .ok()?;
    let mut file = match file.into_type() {
        Ok(FileType::Regular(file)) => file,
        Ok(FileType::Dir(_)) => panic!("Unable to open file \"{}\": Is a directory", path),
        Err(error) => panic!("Unable to open file \"{}\": {}", path, error),
    };

    let mut buf = [0u8; 256];
    let size = file
        .get_info::<uefi::proto::media::file::FileInfo>(&mut buf)
        .unwrap_or_else(|error| panic!("Unable to query \"{}\": {}", path, error))
        .file_size() as usize;
    if size == 0 {
        return None;
    }

    // Page-aligned loader data stays untouched by the kernel's allocator
    let pages = size.div_ceil(uefi::boot::PAGE_SIZE);
    let mem = uefi::boot::allocate_pages(
        uefi::boot::AllocateType::AnyPages,
        uefi::boot::MemoryType::LOADER_DATA,
        pages,
    )
    .unwrap_or_else(|error| panic!("Unable to allocate memory for initrd: {}", error));
    let data =
        unsafe { core::slice::from_raw_parts_mut(mem.as_ptr(), pages * uefi::boot::PAGE_SIZE) };
    data.fill(0);

    let read = file
        .read(&mut data[..size])
        .unwrap_or_else(|error| panic!("Unable to read \"{}\": {}", path, error));

    Some((PhysicalAddress::new(mem.as_ptr() as *mut c_void), read))
}
