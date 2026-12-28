//! Generic, filesystem-independent inode metadata.
//!
//! This module defines the strongly typed building blocks (inode number,
//! file type, permission bits, ownership, timestamps, size, device number)
//! that make up an inode's attributes, [`InodeAttr`]. The layouts follow the
//! Linux/POSIX conventions, so that filesystems and archive formats (e.g. the
//! cpio archive of the initrd) can map their metadata onto them without loss.

use core::{ffi::c_ulong, fmt::Display};

use bitfield_struct::bitfield;

use crate::kernel::time::NanoSeconds;

/// Unique identifier of an inode within a single filesystem (`st_ino`).
///
/// Inode numbers are only meaningful together with the filesystem that
/// handed them out; they are not globally unique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InodeNumber(c_ulong);

impl InodeNumber {
    /// Creates an inode number from a raw value.
    pub const fn new(value: c_ulong) -> Self {
        Self(value)
    }

    /// Fallible conversion from any type convertible into [`c_ulong`].
    ///
    /// Useful for on-disk formats with differently sized fields.
    ///
    /// # Errors
    ///
    /// Returns the conversion error of `T` if `t` does not fit.
    pub fn try_new<T: TryInto<c_ulong>>(t: T) -> Result<Self, T::Error> {
        let value = t.try_into()?;
        Ok(Self(value))
    }
}

impl Display for InodeNumber {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<c_ulong> for InodeNumber {
    fn from(value: c_ulong) -> Self {
        Self(value)
    }
}

/// Type of a file, stored in bits 12..16 of the mode (`S_IFMT >> 12`).
///
/// The discriminants are the POSIX `S_IF*` values shifted right by 12 bits,
/// so they can be taken directly from a raw `st_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FileType {
    /// Named pipe (`S_IFIFO`).
    Fifo = 0o01,
    /// Character device (`S_IFCHR`).
    Char = 0o02,
    /// Directory (`S_IFDIR`).
    Dir = 0o04,
    /// Block device (`S_IFBLK`).
    Block = 0o06,
    /// Regular file (`S_IFREG`).
    Regular = 0o10,
    /// Symbolic link (`S_IFLNK`).
    Symlink = 0o12,
    /// Socket (`S_IFSOCK`).
    Socket = 0o14,
    /// Any bit pattern that does not name a valid file type.
    ///
    /// Decoding is lossy: every unknown value maps to this variant.
    Invalid = 0o17,
}

impl Display for FileType {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FileType::Fifo => write!(f, "fifo"),
            FileType::Char => write!(f, "character device"),
            FileType::Dir => write!(f, "directory"),
            FileType::Block => write!(f, "block device"),
            FileType::Regular => write!(f, "regular file"),
            FileType::Symlink => write!(f, "symlink"),
            FileType::Socket => write!(f, "socket"),
            FileType::Invalid => write!(f, "invalid"),
        }
    }
}

impl FileType {
    /// Encodes the file type into its 4-bit representation (used by [`Mode`]).
    const fn into_bits(self) -> u8 {
        self as u8
    }

    /// Decodes a 4-bit file type (used by [`Mode`]).
    ///
    /// Unknown values yield [`FileType::Invalid`].
    const fn from_bits(v: u8) -> Self {
        match v {
            0o01 => Self::Fifo,
            0o02 => Self::Char,
            0o04 => Self::Dir,
            0o06 => Self::Block,
            0o10 => Self::Regular,
            0o12 => Self::Symlink,
            0o14 => Self::Socket,
            _ => Self::Invalid,
        }
    }
}

/// Read/write/execute permissions of one class (user, group or other).
///
/// Bit layout (matches the POSIX octal digit): `x` = 1, `w` = 2, `r` = 4.
#[bitfield(u8)]
#[derive(PartialEq, Eq)]
pub struct Perm {
    /// Execute (files) or search (directories) permission.
    pub x: bool,
    /// Write permission.
    pub w: bool,
    /// Read permission.
    pub r: bool,
    #[bits(5)]
    __: u8,
}

/// File mode (`st_mode`): file type, set-id/sticky flags and permissions.
///
/// Bit layout, from least significant bit:
///
/// | bits   | field                |
/// |--------|----------------------|
/// | 0..3   | `other` permissions  |
/// | 3..6   | `group` permissions  |
/// | 6..9   | `user` permissions   |
/// | 9      | `sticky`             |
/// | 10     | `setgid`             |
/// | 11     | `setuid`             |
/// | 12..16 | `file_type`          |
#[bitfield(u16)]
#[derive(PartialEq, Eq)]
pub struct Mode {
    /// Permissions for everybody else.
    #[bits(3)]
    pub other: Perm,
    /// Permissions for members of the owning group.
    #[bits(3)]
    pub group: Perm,
    /// Permissions for the owning user.
    #[bits(3)]
    pub user: Perm,
    /// Sticky bit (`S_ISVTX`).
    pub sticky: bool,
    /// Set-group-ID bit (`S_ISGID`).
    pub setgid: bool,
    /// Set-user-ID bit (`S_ISUID`).
    pub setuid: bool,
    /// Type of the file (`S_IFMT >> 12`).
    #[bits(4)]
    pub file_type: FileType,
}

/// User identifier of the owner of an inode (`st_uid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UID(u32);

impl UID {
    /// Creates a user id from a raw value.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Fallible conversion from any type convertible into `u32`.
    ///
    /// # Errors
    ///
    /// Returns the conversion error of `T` if `t` does not fit.
    pub fn try_new<T: TryInto<u32>>(t: T) -> Result<Self, T::Error> {
        let value = t.try_into()?;
        Ok(Self(value))
    }
}

impl Display for UID {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<u32> for UID {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

/// Group identifier of the owning group of an inode (`st_gid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GID(u32);

impl GID {
    /// Creates a group id from a raw value.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Fallible conversion from any type convertible into `u32`.
    ///
    /// # Errors
    ///
    /// Returns the conversion error of `T` if `t` does not fit.
    pub fn try_new<T: TryInto<u32>>(t: T) -> Result<Self, T::Error> {
        let value = t.try_into()?;
        Ok(Self(value))
    }
}

impl Display for GID {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<u32> for GID {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

/// Number of hard links referring to an inode (`st_nlink`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LinkCount(u32);

impl LinkCount {
    /// Creates a link count from a raw value.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Fallible conversion from any type convertible into `u32`.
    ///
    /// # Errors
    ///
    /// Returns the conversion error of `T` if `t` does not fit.
    pub fn try_new<T: TryInto<u32>>(t: T) -> Result<Self, T::Error> {
        let value = t.try_into()?;
        Ok(Self(value))
    }

    /// Returns the raw link count.
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl Display for LinkCount {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<u32> for LinkCount {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

/// A point in time, relative to the Unix epoch, with nanosecond resolution.
///
/// Ordering is chronological (seconds first, then nanoseconds), assuming
/// `nano_seconds < 1_000_000_000`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Time {
    /// Seconds since the Unix epoch (may be negative).
    seconds: i64,
    /// Sub-second part in nanoseconds, expected to be below 10^9.
    nano_seconds: u32,
}

impl Time {
    /// Creates a timestamp with whole-second precision.
    pub const fn seconds(seconds: i64) -> Self {
        Self {
            seconds,
            nano_seconds: 0,
        }
    }
}

impl From<NanoSeconds> for Time {
    /// The point in time `since_epoch` after the Unix epoch.
    fn from(since_epoch: NanoSeconds) -> Self {
        const NANOS_PER_SEC: usize = 1_000_000_000;
        let nanos = usize::from(since_epoch);

        // Neither cast cuts anything off
        Self {
            seconds: (nanos / NANOS_PER_SEC) as i64,
            nano_seconds: (nanos % NANOS_PER_SEC) as u32,
        }
    }
}

impl Display for Time {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}s {}ns", self.seconds, self.nano_seconds)
    }
}

/// Size of a file in bytes (`st_size`).
///
/// Signed to mirror `off_t`; negative values are not valid sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Filesize(i64);

impl Filesize {
    /// Creates a file size from a raw byte count.
    pub const fn new(value: i64) -> Self {
        Self(value)
    }

    /// Fallible conversion from any type convertible into `i64`.
    ///
    /// # Errors
    ///
    /// Returns the conversion error of `T` if `t` does not fit.
    pub fn try_new<T: TryInto<i64>>(t: T) -> Result<Self, T::Error> {
        let value = t.try_into()?;
        Ok(Self(value))
    }

    /// Returns the raw size in bytes.
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl Display for Filesize {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<i64> for Filesize {
    fn from(value: i64) -> Self {
        Self(value)
    }
}

/// Device number (`dev_t`) of a character or block special file.
///
/// Uses the Linux in-kernel layout: 12 bits major, 20 bits minor.
#[bitfield(u32)]
#[derive(PartialEq, Eq, Hash)]
pub struct Device {
    /// Minor number (20 bits).
    #[bits(20)]
    pub minor: u32,
    /// Major number (12 bits).
    #[bits(12)]
    pub major: u16,
}

impl Device {
    /// Largest representable major number.
    pub const MAX_MAJOR: u32 = (1 << 12) - 1;
    /// Largest representable minor number.
    pub const MAX_MINOR: u32 = (1 << 20) - 1;

    /// Creates a device number, or `None` if `major` or `minor` is out of
    /// range (see [`Self::MAX_MAJOR`] and [`Self::MAX_MINOR`]).
    pub fn try_new(major: u32, minor: u32) -> Option<Self> {
        if major > Self::MAX_MAJOR || minor > Self::MAX_MINOR {
            return None;
        }

        Some(Self::new().with_major(major as u16).with_minor(minor))
    }

    /// Legacy 16-bit encoding: `major << 8 | minor`.
    ///
    /// Only lossless if both major and minor are below 256; larger values
    /// are silently truncated.
    pub const fn old_encode_dev(self) -> u16 {
        let major = self.major();
        let minor = self.minor() as u16;
        major << 8 | minor
    }

    /// 32-bit encoding used by `stat` (Linux `new_encode_dev`).
    ///
    /// Layout: minor bits 0..8 in bits 0..8, major in bits 8..20 and the
    /// remaining minor bits (8..20) in bits 20..32.
    pub const fn new_encode_dev(self) -> u32 {
        let major = self.major() as u32;
        let minor = self.minor();

        (minor & 0xff) | major << 8 | (minor & !0xff) << 12
    }

    /// 64-bit encoding (Linux `huge_encode_dev`); currently identical to
    /// [`Self::new_encode_dev`], zero-extended.
    pub const fn huge_encode_dev(self) -> u64 {
        Self::new_encode_dev(self) as _
    }
}

/// Filesystem-independent attributes of an inode: everything `stat` reports
/// that may change over the inode's life.
///
/// The inode number and the file type are not here: the number never changes
/// and is kept by the inode itself, the type is part of [`mode`](Self::mode).
/// Concrete filesystems fill this from their own on-disk representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InodeAttr {
    /// Permission bits, set-id/sticky flags and file type.
    pub mode: Mode,
    /// Owning user.
    pub uid: UID,
    /// Owning group.
    pub gid: GID,
    /// Number of hard links.
    pub links: LinkCount,
    /// Last data modification time.
    pub mtime: Time,
    /// Last inode status change time.
    pub ctime: Time,
    /// Size in bytes.
    pub size: Filesize,
    /// Device number; only meaningful for character and block devices.
    pub rdev: Device,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_type_bits_match_posix() {
        // S_IF* constants from <sys/stat.h>.
        let cases = [
            (0o010000, FileType::Fifo),
            (0o020000, FileType::Char),
            (0o040000, FileType::Dir),
            (0o060000, FileType::Block),
            (0o100000, FileType::Regular),
            (0o120000, FileType::Symlink),
            (0o140000, FileType::Socket),
        ];
        for (s_if, file_type) in cases {
            assert_eq!(Mode::from_bits(s_if).file_type(), file_type);
            assert_eq!(Mode::new().with_file_type(file_type).into_bits(), s_if);
        }
    }

    #[test]
    fn file_type_invalid() {
        for bits in [0o00, 0o03, 0o05, 0o07, 0o11, 0o13, 0o15, 0o16, 0o17] {
            assert_eq!(FileType::from_bits(bits), FileType::Invalid, "{bits:o}");
        }
        assert_eq!(Mode::from_bits(0).file_type(), FileType::Invalid);
    }

    #[test]
    fn mode_layout() {
        let mode = Mode::from_bits(0o107531);
        assert_eq!(mode.file_type(), FileType::Regular);
        assert!(mode.setuid() && mode.setgid() && mode.sticky());
        // user = 5 (r-x), group = 3 (-wx), other = 1 (--x)
        assert_eq!(mode.user(), Perm::new().with_r(true).with_x(true));
        assert_eq!(mode.group(), Perm::new().with_w(true).with_x(true));
        assert_eq!(mode.other(), Perm::new().with_x(true));

        let built = Mode::new()
            .with_file_type(FileType::Dir)
            .with_user(Perm::new().with_r(true).with_w(true).with_x(true))
            .with_group(Perm::new().with_r(true).with_x(true))
            .with_other(Perm::new().with_r(true).with_x(true));
        assert_eq!(built.into_bits(), 0o040755);
    }

    #[test]
    fn device_limits() {
        assert!(Device::try_new(Device::MAX_MAJOR, Device::MAX_MINOR).is_some());
        assert!(Device::try_new(Device::MAX_MAJOR + 1, 0).is_none());
        assert!(Device::try_new(0, Device::MAX_MINOR + 1).is_none());

        let dev = Device::try_new(Device::MAX_MAJOR, Device::MAX_MINOR).unwrap();
        assert_eq!(dev.major() as u32, Device::MAX_MAJOR);
        assert_eq!(dev.minor(), Device::MAX_MINOR);
    }

    #[test]
    fn device_encodings() {
        // Values as computed by Linux' old/new/huge_encode_dev(MKDEV(..)).
        let sda1 = Device::try_new(8, 1).unwrap();
        assert_eq!(sda1.old_encode_dev(), 0x0801);
        assert_eq!(sda1.new_encode_dev(), 0x0000_0801);
        assert_eq!(sda1.huge_encode_dev(), 0x0000_0801);

        let nvme = Device::try_new(259, 0x1_2345).unwrap();
        assert_eq!(nvme.new_encode_dev(), 0x1231_0345);
        assert_eq!(nvme.huge_encode_dev(), 0x1231_0345);

        let max = Device::try_new(Device::MAX_MAJOR, Device::MAX_MINOR).unwrap();
        assert_eq!(max.new_encode_dev(), 0xffff_ffff);
    }

    #[test]
    fn time_from_nanoseconds() {
        let time = |nanos| Time::from(NanoSeconds::from(nanos));

        assert_eq!(time(0), Time::seconds(0));
        assert_eq!(time(2_000_000_000), Time::seconds(2));
        assert_eq!(
            time(1_798_465_559_999_999_999),
            Time {
                seconds: 1_798_465_559,
                nano_seconds: 999_999_999,
            }
        );
        assert!(time(usize::MAX) > Time::seconds(0));
    }

    #[test]
    fn time_ordering() {
        assert!(Time::seconds(-1) < Time::seconds(0));
        assert!(Time::seconds(1) < Time::seconds(2));
        let later = Time {
            seconds: 1,
            nano_seconds: 1,
        };
        assert!(Time::seconds(1) < later);
        assert!(later < Time::seconds(2));
    }
}
