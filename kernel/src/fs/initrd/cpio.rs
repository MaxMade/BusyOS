//! Parser for cpio archives in the "new" portable ASCII format (`newc`).
//!
//! This is the format produced by `cpio -H newc` (see `initrd/build.sh`) and
//! used by Linux for initramfs images. An archive is a sequence of entries,
//! each laid out as
//!
//! | part   | size               | alignment                      |
//! |--------|--------------------|--------------------------------|
//! | header | 110 bytes          | entry starts 4 byte aligned    |
//! | path   | `namesize` bytes   | NUL terminated, padded to 4    |
//! | data   | `filesize` bytes   | padded to 4                    |
//!
//! All numeric header fields are 8 ASCII hex digits. The archive ends with an
//! entry named `TRAILER!!!`, usually followed by zero padding up to a
//! multiple of 512 bytes.
//!
//! Format specifics a consumer has to be aware of:
//!
//! - Paths are relative and stored as given to `cpio` (e.g. `dir/file`,
//!   without a leading `/` or `./`). Directories are separate entries and
//!   precede their contents if the input list was sorted.
//! - The data of a symbolic link is its target path (not NUL terminated).
//! - Hard links share an inode number; only the *last* entry of a hard link
//!   group carries the data, all others have a size of zero.
//!
//! Parsing is zero-copy: [`Entry`] borrows its path and data from the archive.

use core::{ffi::CStr, fmt::Display};

use crate::fs::inode::{Device, Filesize, GID, InodeNumber, LinkCount, Mode, Time, UID};

/// Path of the entry that terminates an archive.
const TRAILER: &CStr = c"TRAILER!!!";

/// Magic of the "new" portable ASCII format (`cpio -H newc`).
const MAGIC_NEWC: [u8; 6] = *b"070701";
/// Magic of the "new" portable ASCII format with checksums (`cpio -H crc`).
///
/// The layout is identical to [`MAGIC_NEWC`]; the checksum is not verified.
const MAGIC_CRC: [u8; 6] = *b"070702";

/// Errors while parsing an archive entry.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// A device major or minor number does not fit into [`Device`].
    BadDevice,
    /// A header field contains a character that is not an ASCII hex digit.
    BadHexField,
    /// The mode does not fit into the 16 bits of [`Mode`].
    BadMode,
    /// The path is empty, not NUL terminated or contains an interior NUL.
    BadPath,
    /// Fewer bytes than a full header are left.
    InvalidHeaderLength,
    /// The header does not start with a `newc` or `crc` magic.
    InvalidMagic,
    /// The path or data extends past the end of the archive.
    Truncated,
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        None
    }

    fn description(&self) -> &str {
        "description() is deprecated; use Display"
    }

    fn cause(&self) -> Option<&dyn core::error::Error> {
        self.source()
    }
}

impl Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::BadDevice => write!(f, "device number out of range"),
            Error::BadHexField => write!(f, "invalid ascii hex value"),
            Error::BadMode => write!(f, "invalid mode"),
            Error::BadPath => write!(f, "invalid path"),
            Error::InvalidHeaderLength => write!(f, "invalid header length"),
            Error::InvalidMagic => write!(f, "invalid magic"),
            Error::Truncated => write!(f, "truncated entry"),
        }
    }
}

/// On-disk header of an entry. Every field but `magic` is 8 ASCII hex digits.
#[repr(C, packed)]
struct RawHeader {
    /// [`MAGIC_NEWC`] or [`MAGIC_CRC`].
    magic: [u8; 6],
    /// Inode number; shared by the entries of a hard link group.
    ino: [u8; 8],
    /// File type and permissions (`st_mode`).
    mode: [u8; 8],
    /// Owning user.
    uid: [u8; 8],
    /// Owning group.
    gid: [u8; 8],
    /// Number of hard links.
    nlink: [u8; 8],
    /// Modification time in seconds since the Unix epoch.
    mtime: [u8; 8],
    /// Size of the data following the path.
    filesize: [u8; 8],
    /// Major number of the device containing the file.
    devmajor: [u8; 8],
    /// Minor number of the device containing the file.
    devminor: [u8; 8],
    /// Major number of a character or block special file.
    rdevmajor: [u8; 8],
    /// Minor number of a character or block special file.
    rdevminor: [u8; 8],
    /// Length of the path, including its NUL terminator.
    namesize: [u8; 8],
    /// Checksum of the data for [`MAGIC_CRC`], zero otherwise (not verified).
    #[allow(dead_code)]
    check: [u8; 8],
}

const _: () = assert!(
    core::mem::size_of::<RawHeader>() == 110,
    "Invalid Header Size"
);

impl RawHeader {
    /// Decodes one 8 digit ASCII hex field (upper or lower case).
    fn ascii_hex_to_value(bytes: &[u8; 8]) -> Result<u32, Error> {
        let mut result: u32 = 0;

        for digit in bytes.iter() {
            let i = match digit {
                b'0'..=b'9' => digit - b'0',
                b'a'..=b'f' => digit - b'a' + 10,
                b'A'..=b'F' => digit - b'A' + 10,
                _ => return Err(Error::BadHexField),
            };

            result = (result << 4) | i as u32;
        }

        Ok(result)
    }

    /// Decodes several fields, see
    /// [`ascii_hex_to_value`](Self::ascii_hex_to_value).
    fn values<const N: usize>(fields: [&[u8; 8]; N]) -> Result<[u32; N], Error> {
        let mut values = [0; N];
        for (value, field) in values.iter_mut().zip(fields) {
            *value = Self::ascii_hex_to_value(field)?;
        }

        Ok(values)
    }

    /// Decodes the mode.
    fn mode(&self) -> Result<Mode, Error> {
        let mode = Self::ascii_hex_to_value(&self.mode)?;

        u16::try_from(mode)
            .map(Mode::from_bits)
            .map_err(|_| Error::BadMode)
    }

    /// Decodes a device number from its two fields.
    fn device(major: &[u8; 8], minor: &[u8; 8]) -> Result<Device, Error> {
        let major = Self::ascii_hex_to_value(major)?;
        let minor = Self::ascii_hex_to_value(minor)?;

        Device::try_new(major, minor).ok_or(Error::BadDevice)
    }

    /// Reinterprets the start of `bytes` as a header.
    ///
    /// Neither the magic nor any field is validated.
    fn parse(bytes: &[u8]) -> Result<&Self, Error> {
        if bytes.len() < core::mem::size_of::<Self>() {
            return Err(Error::InvalidHeaderLength);
        }

        // SAFETY: `bytes` holds at least `size_of::<Self>()` bytes, `Self`
        // only consists of byte arrays (alignment 1) and every bit pattern
        // is valid for it.
        let header = unsafe { &*(bytes.as_ptr() as *const RawHeader) };
        Ok(header)
    }
}

/// One parsed archive entry, borrowing path and data from the archive.
pub struct Entry<'a> {
    /// Relative path of the file within the archive.
    path: &'a CStr,
    /// Inode number; only unique within this archive, and there only together
    /// with `dev`.
    ino: InodeNumber,
    /// File type and permissions.
    mode: Mode,
    /// Owning user.
    uid: UID,
    /// Owning group.
    gid: GID,
    /// Number of hard links.
    links: LinkCount,
    /// Modification time.
    mtime: Time,
    /// Size of `data` in bytes.
    #[allow(dead_code)] // Read by tests only: `data` knows its length
    size: Filesize,
    /// Device containing the file on the system the archive was created on.
    #[allow(dead_code)] // Read by tests only
    dev: Device,
    /// Device number of a character or block special file.
    rdev: Device,
    /// File contents; the target path for symbolic links.
    data: &'a [u8],
}

impl<'a> Entry<'a> {
    /// Parses the entry at the start of `bytes`.
    ///
    /// `bytes` must start at a 4 byte aligned offset within the archive (as
    /// every entry does), since padding is computed relative to it. Returns
    /// the entry and the remaining bytes, starting at the next entry. The
    /// padding after the last entry of an archive may be missing.
    ///
    /// The trailer is returned like any other entry; see [`Entry::is_trailer`].
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if the header is malformed or path or data do not
    /// fit into `bytes`.
    pub fn parse(bytes: &'a [u8]) -> Result<(Self, &'a [u8]), Error> {
        let raw_header = RawHeader::parse(bytes)?;
        if raw_header.magic != MAGIC_NEWC && raw_header.magic != MAGIC_CRC {
            return Err(Error::InvalidMagic);
        }

        // All at once: in a debug build, every `?` here takes stack of its own.
        let [ino, uid, gid, links, mtime, filesize, namesize] = RawHeader::values([
            &raw_header.ino,
            &raw_header.uid,
            &raw_header.gid,
            &raw_header.nlink,
            &raw_header.mtime,
            &raw_header.filesize,
            &raw_header.namesize,
        ])?;
        let mode = raw_header.mode()?;
        let dev = RawHeader::device(&raw_header.devmajor, &raw_header.devminor)?;
        let rdev = RawHeader::device(&raw_header.rdevmajor, &raw_header.rdevminor)?;
        let (path, data, rest) = Self::split(bytes, namesize as usize, filesize as usize)?;

        let entry = Entry {
            path,
            ino: InodeNumber::new(ino.into()),
            mode,
            uid: UID::new(uid),
            gid: GID::new(gid),
            links: LinkCount::new(links),
            mtime: Time::seconds(mtime.into()),
            size: Filesize::new(filesize.into()),
            dev,
            rdev,
            data,
        };

        Ok((entry, rest))
    }

    /// Splits the entry at the start of `bytes` into its path, its data and
    /// what follows it, given the sizes from its header.
    fn split(
        bytes: &'a [u8],
        namesize: usize,
        filesize: usize,
    ) -> Result<(&'a CStr, &'a [u8], &'a [u8]), Error> {
        // The path (including its NUL terminator) directly follows the
        // header; header and path together are padded to 4 bytes.
        let path_start = core::mem::size_of::<RawHeader>();
        let path_end = path_start.checked_add(namesize).ok_or(Error::Truncated)?;
        let path_bytes = bytes.get(path_start..path_end).ok_or(Error::Truncated)?;
        let path = CStr::from_bytes_with_nul(path_bytes).map_err(|_| Error::BadPath)?;

        // The file data follows, again padded to 4 bytes. Without data, the
        // padding after the path may be missing at the end of the archive.
        let data_start = path_end.next_multiple_of(4).min(bytes.len());
        let data_end = data_start.checked_add(filesize).ok_or(Error::Truncated)?;
        let data = bytes.get(data_start..data_end).ok_or(Error::Truncated)?;

        // The archive may end without padding the last entry.
        let next = data_end.next_multiple_of(4).min(bytes.len());

        Ok((path, data, &bytes[next..]))
    }

    /// Relative path of the file within the archive.
    pub fn path(&self) -> &'a CStr {
        self.path
    }

    /// Inode number; only unique within this archive.
    pub fn ino(&self) -> InodeNumber {
        self.ino
    }

    /// File type and permissions.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Owning user.
    pub fn uid(&self) -> UID {
        self.uid
    }

    /// Owning group.
    pub fn gid(&self) -> GID {
        self.gid
    }

    /// Number of hard links.
    pub fn links(&self) -> LinkCount {
        self.links
    }

    /// Modification time.
    pub fn mtime(&self) -> Time {
        self.mtime
    }

    /// Device number of a character or block special file.
    pub fn rdev(&self) -> Device {
        self.rdev
    }

    /// File contents; the target path for symbolic links.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Whether this entry is the `TRAILER!!!` that terminates an archive.
    pub fn is_trailer(&self) -> bool {
        self.path == TRAILER
    }
}

/// A `newc` cpio archive in memory, e.g. the initrd passed by the bootloader.
#[allow(dead_code)] // Not used yet, see `Iterator` and `Entry::parse`
pub struct CPIO<'a>(&'a [u8]);

impl<'a> CPIO<'a> {
    /// Wraps the raw archive bytes. Nothing is validated until iteration.
    pub const fn new(raw: &'a [u8]) -> Self {
        Self(raw)
    }
}

/// Iterator over the entries of an archive, in archive order.
///
/// Ends at the trailer (which is not yielded) or at the first entry that
/// fails to parse; parse errors are not reported. Once it has returned
/// `None`, it keeps returning `None`.
pub struct Iterator<'a>(&'a [u8]);

impl<'a> core::iter::Iterator for Iterator<'a> {
    type Item = Entry<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let (entry, data) = match Entry::parse(self.0) {
            Ok(result) => result,
            Err(_) => return None,
        };

        if entry.is_trailer() {
            return None;
        }

        self.0 = data;
        Some(entry)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::fs::inode::FileType;

    /// `echo test.txt | cpio -o -H newc --owner=0:0 --reproducible` for a
    /// file `test.txt` containing "hello world\n" (mode 0664, mtime
    /// 1700000000), without the trailing zero padding to 512 bytes.
    const ARCHIVE: &[u8] = b"070701\
        00000000000081B4000000000000000000000001\
        6553F1000000000C000000000000000000000000\
        000000000000000900000000\
        test.txt\0\0\
        hello world\n\
        070701\
        0000000000000000000000000000000000000001\
        0000000000000000000000000000000000000000\
        000000000000000B00000000\
        TRAILER!!!\0\0\0\0";

    #[test]
    fn hex_field() {
        assert_eq!(RawHeader::ascii_hex_to_value(b"00000000"), Ok(0));
        assert_eq!(RawHeader::ascii_hex_to_value(b"0000000a"), Ok(0xa));
        assert_eq!(RawHeader::ascii_hex_to_value(b"DEADbeef"), Ok(0xdead_beef));
        assert_eq!(RawHeader::ascii_hex_to_value(b"ffffffff"), Ok(u32::MAX));
        assert_eq!(
            RawHeader::ascii_hex_to_value(b"0000000g"),
            Err(Error::BadHexField)
        );
    }

    #[test]
    fn parse_entry() {
        let (entry, rest) = Entry::parse(ARCHIVE).unwrap();

        assert_eq!(entry.path, c"test.txt");
        assert_eq!(entry.ino, InodeNumber::new(0));
        assert_eq!(entry.mode.file_type(), FileType::Regular);
        assert_eq!(entry.mode.into_bits() & 0o7777, 0o664);
        assert_eq!(entry.uid, UID::new(0));
        assert_eq!(entry.gid, GID::new(0));
        assert_eq!(entry.links, LinkCount::new(1));
        assert_eq!(entry.mtime, Time::seconds(1_700_000_000));
        assert_eq!(entry.size, Filesize::new(12));
        assert_eq!(entry.dev, Device::try_new(0, 0).unwrap());
        assert_eq!(entry.rdev, Device::try_new(0, 0).unwrap());
        assert_eq!(entry.data, b"hello world\n");

        let (trailer, rest) = Entry::parse(rest).unwrap();
        assert_eq!(trailer.path, c"TRAILER!!!");
        assert!(trailer.data.is_empty());
        assert!(rest.is_empty());
    }

    #[test]
    fn parse_errors() {
        assert_eq!(
            Entry::parse(&ARCHIVE[..109]).err(),
            Some(Error::InvalidHeaderLength)
        );

        let mut bad_magic = ARCHIVE.to_vec();
        bad_magic[5] = b'7';
        assert_eq!(Entry::parse(&bad_magic).err(), Some(Error::InvalidMagic));

        let mut bad_hex = ARCHIVE.to_vec();
        bad_hex[6] = b'x';
        assert_eq!(Entry::parse(&bad_hex).err(), Some(Error::BadHexField));

        // Path cut short / data cut short.
        assert_eq!(Entry::parse(&ARCHIVE[..115]).err(), Some(Error::Truncated));
        assert_eq!(Entry::parse(&ARCHIVE[..125]).err(), Some(Error::Truncated));

        // Path not NUL terminated within namesize.
        let mut bad_path = ARCHIVE.to_vec();
        bad_path[118] = b'!';
        assert_eq!(Entry::parse(&bad_path).err(), Some(Error::BadPath));
    }

    /// Appends one newc entry (header, path and data, each padded to 4
    /// bytes) to `archive`.
    pub fn push_entry(archive: &mut Vec<u8>, path: &str, mode: u32, mtime: u32, data: &[u8]) {
        let fields = [
            0,                     // ino
            mode,                  // mode
            0,                     // uid
            0,                     // gid
            1,                     // nlink
            mtime,                 // mtime
            data.len() as u32,     // filesize
            0,                     // devmajor
            0,                     // devminor
            0,                     // rdevmajor
            0,                     // rdevminor
            path.len() as u32 + 1, // namesize
            0,                     // check
        ];

        archive.extend_from_slice(b"070701");
        for field in fields {
            archive.extend_from_slice(format!("{field:08X}").as_bytes());
        }
        archive.extend_from_slice(path.as_bytes());
        archive.push(0);
        archive.resize(archive.len().next_multiple_of(4), 0);
        archive.extend_from_slice(data);
        archive.resize(archive.len().next_multiple_of(4), 0);
    }

    pub fn push_trailer(archive: &mut Vec<u8>) {
        push_entry(archive, "TRAILER!!!", 0, 0, &[]);
    }

    fn paths<'a>(iter: Iterator<'a>) -> Vec<&'a CStr> {
        iter.map(|entry| entry.path).collect()
    }

    #[test]
    fn push_entry_matches_cpio() {
        let mut archive = Vec::new();
        push_entry(
            &mut archive,
            "test.txt",
            0o100664,
            1_700_000_000,
            b"hello world\n",
        );
        push_trailer(&mut archive);
        assert_eq!(archive, ARCHIVE);
    }

    #[test]
    fn iter_single() {
        let mut iter = Iterator(ARCHIVE);

        let entry = iter.next().unwrap();
        assert_eq!(entry.path, c"test.txt");
        assert_eq!(entry.data, b"hello world\n");

        // The trailer is not yielded, and the iterator stays exhausted.
        assert!(iter.next().is_none());
        assert!(iter.next().is_none());
    }

    #[test]
    fn iter_multiple() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "dir", 0o040755, 0, &[]);
        push_entry(&mut archive, "dir/a.txt", 0o100644, 0, b"a\n");
        push_entry(&mut archive, "dir/empty", 0o100644, 0, &[]);
        push_entry(&mut archive, "b.bin", 0o100755, 0, &[0, 1, 2, 3, 4, 5, 6]);
        push_trailer(&mut archive);
        // Real archives are zero padded to a multiple of 512 bytes.
        archive.resize(archive.len().next_multiple_of(512), 0);

        let entries: Vec<_> = Iterator(&archive).collect();
        let summary: Vec<_> = entries
            .iter()
            .map(|e| (e.path, e.mode.file_type(), e.data))
            .collect();

        assert_eq!(
            summary,
            [
                (c"dir", FileType::Dir, &b""[..]),
                (c"dir/a.txt", FileType::Regular, &b"a\n"[..]),
                (c"dir/empty", FileType::Regular, &b""[..]),
                (c"b.bin", FileType::Regular, &[0, 1, 2, 3, 4, 5, 6][..]),
            ]
        );
    }

    #[test]
    fn iter_empty() {
        let mut trailer_only = Vec::new();
        push_trailer(&mut trailer_only);
        assert!(paths(Iterator(&trailer_only)).is_empty());

        assert!(paths(Iterator(&[])).is_empty());
    }

    #[test]
    fn iter_stops_at_trailer() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "a", 0o100644, 0, b"a");
        push_trailer(&mut archive);
        push_entry(&mut archive, "after_trailer", 0o100644, 0, b"b");

        assert_eq!(paths(Iterator(&archive)), [c"a"]);
    }

    #[test]
    fn iter_stops_at_invalid_entry() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "a", 0o100644, 0, b"a");
        let second = archive.len();
        push_entry(&mut archive, "b", 0o100644, 0, b"b");
        push_trailer(&mut archive);
        archive[second] = b'X'; // break the magic of the second entry

        assert_eq!(paths(Iterator(&archive)), [c"a"]);

        // A truncated archive (no trailer) ends after the last full entry.
        let mut truncated = Vec::new();
        push_entry(&mut truncated, "a", 0o100644, 0, b"a");
        push_entry(&mut truncated, "b", 0o100644, 0, b"bbbb");
        truncated.truncate(truncated.len() - 2);

        assert_eq!(paths(Iterator(&truncated)), [c"a"]);
    }

    /// Header field indices for [`set_field`] (in on-disk order).
    const MODE: usize = 1;
    const FILESIZE: usize = 6;
    const DEVMAJOR: usize = 7;
    const DEVMINOR: usize = 8;
    const RDEVMAJOR: usize = 9;
    const RDEVMINOR: usize = 10;
    const NAMESIZE: usize = 11;
    const CHECK: usize = 12;

    /// Overwrites header field `field` of the entry starting at `entry`.
    pub fn set_field(archive: &mut [u8], entry: usize, field: usize, value: u32) {
        let start = entry + 6 + 8 * field;
        archive[start..start + 8].copy_from_slice(format!("{value:08X}").as_bytes());
    }

    #[test]
    fn hex_field_rejects_non_hex() {
        for bad in [
            b"0000000g",
            b"0000000G",
            b"0000000 ",
            b"+0000000",
            b"0x000000",
        ] {
            assert_eq!(
                RawHeader::ascii_hex_to_value(bad),
                Err(Error::BadHexField),
                "{:?}",
                core::str::from_utf8(bad)
            );
        }
        assert_eq!(RawHeader::ascii_hex_to_value(b"01234567"), Ok(0x0123_4567));
        assert_eq!(RawHeader::ascii_hex_to_value(b"89abcdef"), Ok(0x89ab_cdef));
    }

    #[test]
    fn parse_lowercase_header() {
        let mut archive = ARCHIVE.to_vec();
        archive[..110].make_ascii_lowercase();

        let (entry, _) = Entry::parse(&archive).unwrap();
        assert_eq!(entry.mode.into_bits(), 0o100664);
        assert_eq!(entry.mtime, Time::seconds(0x6553_f100));
    }

    #[test]
    fn parse_crc_magic() {
        let mut archive = ARCHIVE.to_vec();
        archive[..6].copy_from_slice(&MAGIC_CRC);
        // The checksum is not verified.
        set_field(&mut archive, 0, CHECK, 0xdead_beef);

        let (entry, _) = Entry::parse(&archive).unwrap();
        assert_eq!(entry.path, c"test.txt");
    }

    #[test]
    fn parse_rejects_other_magics() {
        // Old portable ASCII ("odc") and binary formats.
        for magic in [b"070707", b"\xc7\x71\x00\x00\x00\x00", b"070700", b"070703"] {
            let mut archive = ARCHIVE.to_vec();
            archive[..6].copy_from_slice(magic);
            assert_eq!(Entry::parse(&archive).err(), Some(Error::InvalidMagic));
        }
    }

    #[test]
    fn parse_mode_out_of_range() {
        let mut archive = ARCHIVE.to_vec();
        set_field(&mut archive, 0, MODE, 0x1_0000);
        assert_eq!(Entry::parse(&archive).err(), Some(Error::BadMode));

        set_field(&mut archive, 0, MODE, 0xffff);
        assert!(Entry::parse(&archive).is_ok());
    }

    #[test]
    fn parse_device_limits() {
        for field in [DEVMAJOR, RDEVMAJOR] {
            let mut archive = ARCHIVE.to_vec();
            set_field(&mut archive, 0, field, Device::MAX_MAJOR);
            assert!(Entry::parse(&archive).is_ok());
            set_field(&mut archive, 0, field, Device::MAX_MAJOR + 1);
            assert_eq!(Entry::parse(&archive).err(), Some(Error::BadDevice));
        }
        for field in [DEVMINOR, RDEVMINOR] {
            let mut archive = ARCHIVE.to_vec();
            set_field(&mut archive, 0, field, Device::MAX_MINOR);
            assert!(Entry::parse(&archive).is_ok());
            set_field(&mut archive, 0, field, Device::MAX_MINOR + 1);
            assert_eq!(Entry::parse(&archive).err(), Some(Error::BadDevice));
        }
    }

    #[test]
    fn parse_bad_namesize() {
        let mut archive = ARCHIVE.to_vec();

        // Empty name (not even a NUL).
        set_field(&mut archive, 0, NAMESIZE, 0);
        assert_eq!(Entry::parse(&archive).err(), Some(Error::BadPath));

        // Name ends before its NUL ("test.tx").
        set_field(&mut archive, 0, NAMESIZE, 8);
        assert_eq!(Entry::parse(&archive).err(), Some(Error::BadPath));

        // Name includes the padding NUL ("test.txt\0\0").
        set_field(&mut archive, 0, NAMESIZE, 10);
        assert_eq!(Entry::parse(&archive).err(), Some(Error::BadPath));

        set_field(&mut archive, 0, NAMESIZE, u32::MAX);
        assert_eq!(Entry::parse(&archive).err(), Some(Error::Truncated));
    }

    #[test]
    fn parse_interior_nul_in_path() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "a\0b", 0o100644, 0, b"");
        assert_eq!(Entry::parse(&archive).err(), Some(Error::BadPath));
    }

    #[test]
    fn parse_bad_filesize() {
        let mut archive = ARCHIVE.to_vec();
        set_field(&mut archive, 0, FILESIZE, u32::MAX);
        assert_eq!(Entry::parse(&archive).err(), Some(Error::Truncated));

        // Exactly the remaining bytes is fine, one more is not.
        let len = (ARCHIVE.len() - 120) as u32;
        set_field(&mut archive, 0, FILESIZE, len);
        let (entry, rest) = Entry::parse(&archive).unwrap();
        assert_eq!(entry.data.len(), len as usize);
        assert!(rest.is_empty());

        set_field(&mut archive, 0, FILESIZE, len + 1);
        assert_eq!(Entry::parse(&archive).err(), Some(Error::Truncated));
    }

    #[test]
    fn parse_padding() {
        // Covers every path and data length modulo 4.
        for name_len in 1..=8 {
            for data_len in 0..=8 {
                let name: String = "n".repeat(name_len);
                let data: Vec<u8> = (0..data_len as u8).collect();

                let mut archive = Vec::new();
                push_entry(&mut archive, &name, 0o100644, 0, &data);
                let next = archive.len();
                push_entry(&mut archive, "next", 0o100644, 0, b"x");

                let (entry, rest) = Entry::parse(&archive).unwrap();
                assert_eq!(entry.path.to_bytes(), name.as_bytes());
                assert_eq!(entry.data, &data[..]);
                assert_eq!(rest.as_ptr(), archive[next..].as_ptr());
                assert_eq!(Entry::parse(rest).unwrap().0.path, c"next");
            }
        }
    }

    #[test]
    fn parse_without_final_padding() {
        for name_len in 1..=4 {
            for data_len in 0..=4 {
                let name: String = "n".repeat(name_len);
                let data: Vec<u8> = (0..data_len as u8).collect();

                let mut archive = Vec::new();
                push_entry(&mut archive, &name, 0o100644, 0, &data);
                // Strip all padding after the path or data.
                let end = if data_len == 0 {
                    110 + name_len + 1
                } else {
                    (110 + name_len + 1).next_multiple_of(4) + data_len
                };
                archive.truncate(end);

                let (entry, rest) = Entry::parse(&archive).unwrap();
                assert_eq!(entry.data, &data[..]);
                assert!(rest.is_empty());
            }
        }
    }

    #[test]
    fn parse_special_files() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "link", 0o120777, 0, b"dir/target");
        let chr = archive.len();
        push_entry(&mut archive, "dev/tty0", 0o020620, 0, b"");
        set_field(&mut archive, chr, RDEVMAJOR, 4);
        set_field(&mut archive, chr, RDEVMINOR, 0);
        let blk = archive.len();
        push_entry(&mut archive, "dev/nvme0n1", 0o060660, 0, b"");
        set_field(&mut archive, blk, RDEVMAJOR, 259);
        set_field(&mut archive, blk, RDEVMINOR, 0x1_2345);
        push_entry(&mut archive, "fifo", 0o010644, 0, b"");
        push_entry(&mut archive, "sock", 0o140755, 0, b"");
        push_trailer(&mut archive);

        let (link, rest) = Entry::parse(&archive).unwrap();
        assert_eq!(link.mode.file_type(), FileType::Symlink);
        assert_eq!(link.data, b"dir/target");

        let (tty, rest) = Entry::parse(rest).unwrap();
        assert_eq!(tty.mode.file_type(), FileType::Char);
        assert_eq!(tty.rdev, Device::try_new(4, 0).unwrap());
        assert_eq!(tty.mode.into_bits() & 0o777, 0o620);

        let (nvme, rest) = Entry::parse(rest).unwrap();
        assert_eq!(nvme.mode.file_type(), FileType::Block);
        assert_eq!(nvme.rdev, Device::try_new(259, 0x1_2345).unwrap());

        let (fifo, rest) = Entry::parse(rest).unwrap();
        assert_eq!(fifo.mode.file_type(), FileType::Fifo);

        let (sock, rest) = Entry::parse(rest).unwrap();
        assert_eq!(sock.mode.file_type(), FileType::Socket);

        let (trailer, _) = Entry::parse(rest).unwrap();
        assert!(trailer.is_trailer());
    }

    #[test]
    fn parse_mode_bits() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "suid", 0o104755, 0, b"");
        let (entry, _) = Entry::parse(&archive).unwrap();

        let mode = entry.mode;
        assert!(mode.setuid() && !mode.setgid() && !mode.sticky());
        assert!(mode.user().r() && mode.user().w() && mode.user().x());
        assert!(mode.group().r() && !mode.group().w() && mode.group().x());
        assert!(mode.other().r() && !mode.other().w() && mode.other().x());
    }

    #[test]
    fn is_trailer() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "TRAILER!!", 0o100644, 0, b"");
        push_entry(&mut archive, "TRAILER!!!!", 0o100644, 0, b"");
        push_entry(&mut archive, "dir/TRAILER!!!", 0o100644, 0, b"");
        push_trailer(&mut archive);

        // Only the exact name terminates the archive.
        assert_eq!(
            paths(Iterator(&archive)),
            [c"TRAILER!!", c"TRAILER!!!!", c"dir/TRAILER!!!"]
        );
    }

    #[test]
    fn iter_hard_links() {
        // cpio stores the data only with the last link of a group.
        let mut archive = Vec::new();
        push_entry(&mut archive, "a", 0o100644, 0, b"");
        push_entry(&mut archive, "b", 0o100644, 0, b"shared");
        push_trailer(&mut archive);

        let data: Vec<_> = Iterator(&archive).map(|e| e.data).collect();
        assert_eq!(data, [&b""[..], &b"shared"[..]]);
    }

    #[test]
    fn iter_stays_exhausted_after_error() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "a", 0o100644, 0, b"a");
        archive.extend_from_slice(b"garbage");

        let mut iter = Iterator(&archive);
        assert_eq!(iter.next().unwrap().path, c"a");
        assert!(iter.next().is_none());
        assert!(iter.next().is_none());
    }

    #[test]
    fn iter_real_initrd_layout() {
        // `find . -mindepth 1 | sort | cpio -o -H newc` as in initrd/build.sh:
        // relative paths, directories before their contents, 512 byte padding.
        let mut archive = Vec::new();
        push_entry(&mut archive, "bin", 0o040755, 0, b"");
        push_entry(&mut archive, "bin/init", 0o100755, 0, b"\x7fELF");
        push_entry(&mut archive, "bin/sh", 0o120777, 0, b"init");
        push_entry(&mut archive, "etc", 0o040755, 0, b"");
        push_entry(&mut archive, "etc/motd", 0o100644, 0, b"hi\n");
        push_trailer(&mut archive);
        archive.resize(archive.len().next_multiple_of(512), 0);

        let entries: Vec<_> = Iterator(&archive)
            .map(|e| (e.path, e.mode.file_type()))
            .collect();
        assert_eq!(
            entries,
            [
                (c"bin", FileType::Dir),
                (c"bin/init", FileType::Regular),
                (c"bin/sh", FileType::Symlink),
                (c"etc", FileType::Dir),
                (c"etc/motd", FileType::Regular),
            ]
        );
    }
}
