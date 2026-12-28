//! Common error return values.

use core::error::Error;
use core::fmt::Display;

/// Common error return values.
///
/// The discriminants are the Linux values, so an `Errno` can be handed to
/// user space as it is.
#[derive(Debug, PartialEq, Eq)]
pub enum Errno {
    /// Operation not permitted.
    EPERM = 1,
    /// No such file or directory.
    ENOENT = 2,
    /// Input/output error.
    EIO = 5,
    /// Bad file descriptor.
    EBADF = 9,
    /// Cannot allocate memory.
    ENOMEM = 12,
    /// Permission denied.
    EACCES = 13,
    /// Bad address.
    EFAULT = 14,
    /// Device or resource busy.
    EBUSY = 16,
    /// Resource exists.
    EEXISTS = 17,
    /// Cross-device link.
    EXDEV = 18,
    /// Not a directory.
    ENOTDIR = 20,
    /// Is a directory.
    EISDIR = 21,
    /// Invalid argument.
    EINVAL = 22,
    /// Inappropriate ioctl for device.
    ENOTTY = 25,
    /// File too large.
    EFBIG = 27,
    /// No space left on device.
    ENOSPC = 28,
    /// Illegal seek.
    ESPIPE = 29,
    /// Read-only file system.
    EROFS = 30,
    /// File name too long.
    ENAMETOOLONG = 36,
    /// Function not implemented.
    ENOSYS = 38,
    /// Directory not empty.
    ENOTEMPTY = 39,
    /// Too many levels of symbolic links.
    ELOOP = 40,
}

impl Display for Errno {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Errno::EPERM => write!(f, "operation not permitted"),
            Errno::ENOENT => write!(f, "no such file or directory"),
            Errno::EIO => write!(f, "input/output error"),
            Errno::EBADF => write!(f, "bad file descriptor"),
            Errno::ENOMEM => write!(f, "cannot allocate memory"),
            Errno::EACCES => write!(f, "permission denied"),
            Errno::EFAULT => write!(f, "bad address"),
            Errno::EBUSY => write!(f, "device or resource busy"),
            Errno::EEXISTS => write!(f, "resource exists"),
            Errno::EXDEV => write!(f, "cross-device link"),
            Errno::ENOTDIR => write!(f, "not a directory"),
            Errno::EISDIR => write!(f, "is a directory"),
            Errno::EINVAL => write!(f, "invalid argument"),
            Errno::ENOTTY => write!(f, "inappropriate ioctl for device"),
            Errno::EFBIG => write!(f, "file too large"),
            Errno::ENOSPC => write!(f, "no space left on device"),
            Errno::ESPIPE => write!(f, "illegal seek"),
            Errno::EROFS => write!(f, "read-only file system"),
            Errno::ENAMETOOLONG => write!(f, "file name too long"),
            Errno::ENOSYS => write!(f, "function not implemented"),
            Errno::ENOTEMPTY => write!(f, "directory not empty"),
            Errno::ELOOP => write!(f, "too many levels of symbolic links"),
        }
    }
}

impl Into<usize> for Errno {
    fn into(self) -> usize {
        self as usize
    }
}

impl Into<isize> for Errno {
    fn into(self) -> isize {
        self as isize
    }
}

/// Trait to convert [`Error`]s to [`Errno`] value.
pub trait ToErrno: Error {
    /// Convert [`Error`] to [`Errno`].
    fn to_errno(&self) -> Errno;
}
