//! The initial root filesystem: a ramfs, filled from the initrd.
//!
//! The initrd is no filesystem of its own, but a cpio archive that the
//! bootloader has put into memory. At boot, [`create_root`] mounts an empty
//! ramfs and unpacks the archive into it, through the VFS like any other user:
//! only the VFS enters names into the dentry cache. Afterwards nothing refers
//! to the archive any more, and its memory can be freed.

pub mod cpio;

use core::slice;

use crate::{
    arch::{Paging, generic::paging::ReversePaging as _},
    fs::{
        AttrChange, Credentials, FS_ALLOC, FsAlloc, FsResult, VfsToken,
        inode::{FileType, InodeNumber},
        ramfs::RamfsType,
        vfs::{self, LastSymlink, Path, mount_root},
    },
    kernel::{bootinfo::Bootinfo, btreemap::BTreeMap, tresult::TResult},
    mem::page_frames::PageFrames,
    user::errno::Errno,
};

use cpio::Entry;

/// The files of an archive that have more than one link, by their inode number
/// in the archive, so that a later entry with the same number becomes a link.
type HardLinks = BTreeMap<InodeNumber, Path, FsAlloc>;

/// The archive the bootloader has loaded, or `None` if there is none.
///
/// # Safety
///
/// `bootinfo` must be the one passed by the bootloader, and the memory of the
/// initrd must stay mapped, unchanged and allocated for as long as the slice is
/// used.
pub unsafe fn archive(bootinfo: &Bootinfo) -> Option<&'static [u8]> {
    if bootinfo.initrd_start.is_null() {
        return None;
    }

    // SAFETY: the initrd is ordinary RAM, which the direct map covers.
    let initrd = unsafe { Paging::<PageFrames>::phys_to_virt(bootinfo.initrd_start) };

    // SAFETY: the bootloader has put `initrd_size` bytes there, and the caller
    // vouches that they stay mapped, unchanged and allocated.
    let slice = unsafe { slice::from_raw_parts(initrd.as_ptr().cast(), bootinfo.initrd_size) };

    Some(slice)
}

/// Creates the initial root filesystem and returns its root directory: a ramfs
/// with the contents of `archive`, or an empty one without.
///
/// Called once at boot, which then hands the path to
/// [`set_root`](crate::fs::vfs::set_root).
///
/// # Errors
///
/// As [`mount_root`] and [`unpack`]. There is no root then, so the caller can
/// only panic.
pub fn create_root<T: VfsToken>(archive: Option<&[u8]>, token: T) -> FsResult<Path, T> {
    let (mount, token) = mount_root::<RamfsType, _>(
        crate::fs::MountSource::None,
        crate::fs::MountFlags::NONE,
        token,
    )?;

    if let Some(archive) = archive {
        match unpack(archive, &mount, token) {
            TResult::Ok((_, token)) => return FsResult::Ok((mount, token)),
            TResult::Err((error, token)) => {
                let token = mount.release(token);
                return TResult::Err((error, token));
            }
        }
    }

    FsResult::Ok((mount, token))
}

/// Unpacks the cpio `archive` into the directory `root`, as the superuser.
///
/// Parses with [`Entry::parse`] rather than [`cpio::Iterator`], which ends
/// silently at a broken entry.
///
/// # Errors
///
/// `EINVAL` for a malformed archive, or one without a trailer, otherwise as the
/// VFS operations. What was unpacked until then stays.
pub fn unpack<T: VfsToken>(archive: &[u8], root: &Path, token: T) -> FsResult<(), T> {
    let mut links = HardLinks::new_in(FS_ALLOC);

    let (result, mut token) = for_each_entry(archive, token, |entry, token| {
        unpack_entry(entry, root, &mut links, token)
    })
    .into_parts();

    // Give the paths up, after an error, too.
    loop {
        let next = links.keys().next().copied();
        let Some(ino) = next else { break };

        let (path, t) = links.remove(&ino, token);
        token = match path {
            Some(path) => path.release(t),
            None => t,
        };
    }

    if let Err(error) = result {
        return TResult::Err((error, token));
    }

    // Only now, as creating a file changes the times of its directory.
    for_each_entry(archive, token, |entry, token| {
        restore_directory_time(entry, root, token)
    })
}

/// Calls `f` for every entry of `archive` before the trailer, until one fails.
///
/// # Errors
///
/// `EINVAL` if an entry is malformed or the trailer is missing, otherwise the
/// first error of `f`.
fn for_each_entry<T: VfsToken>(
    archive: &[u8],
    token: T,
    mut f: impl FnMut(&Entry<'_>, T) -> FsResult<(), T>,
) -> FsResult<(), T> {
    let mut rest = archive;
    let mut token = token;

    loop {
        let (entry, next) = match Entry::parse(rest) {
            Ok(result) => result,
            Err(_) => return TResult::Err((Errno::EINVAL, token)),
        };
        if entry.is_trailer() {
            return TResult::Ok(((), token));
        }

        ((), token) = f(&entry, token)?;
        rest = next;
    }
}

/// Creates the file of one entry in `root`, with its contents and attributes,
/// but for the modification time of a directory, see
/// [`restore_directory_time`].
///
/// # Errors
///
/// As the operations of the VFS. `ENOENT` if the directory of an entry does
/// not precede it, `EINVAL` for an unknown file type.
fn unpack_entry<T: VfsToken>(
    entry: &Entry<'_>,
    root: &Path,
    links: &mut HardLinks,
    token: T,
) -> FsResult<(), T> {
    let path = entry.path().to_bytes();

    // The root exists already, and has no name to create it by.
    if names_root(path) {
        return match entry.mode().file_type() {
            FileType::Dir => set_attributes(entry, root, token),
            _ => TResult::Err((Errno::EINVAL, token)),
        };
    }

    let ((dir, name), token) = vfs::resolve_parent(root, root, path, &Credentials::ROOT, token)?;
    let (file, token) = create_file(entry, root, &dir, name, links, token).into_parts();
    let token = dir.release(token);

    let file = match file {
        Ok(file) => file,
        Err(error) => return TResult::Err((error, token)),
    };

    let (result, token) = write_contents(entry, &file, token)
        .and_then(|(), token| set_attributes(entry, &file, token))
        .into_parts();
    let token = file.release(token);

    TResult::from_parts(result, token)
}

/// Creates the file of `entry` as `name` in `dir`, still without contents, and
/// returns it.
///
/// A directory that exists already is returned as it is. A regular file with
/// more than one link is created once and kept in `links`, where the other
/// entries with its inode number find it.
fn create_file<T: VfsToken>(
    entry: &Entry<'_>,
    root: &Path,
    dir: &Path,
    name: &[u8],
    links: &mut HardLinks,
    token: T,
) -> FsResult<Path, T> {
    let cred = &Credentials::ROOT;
    let mode = entry.mode();

    match mode.file_type() {
        FileType::Dir => match vfs::mkdir(dir, name, mode, cred, token) {
            TResult::Err((Errno::EEXISTS, token)) => existing_directory(root, dir, name, token),
            result => result,
        },
        FileType::Regular if entry.links().raw() > 1 => {
            if let Some(file) = links.get(&entry.ino()) {
                let ((), token) = vfs::link(file, dir, name, cred, token)?;
                return TResult::Ok((file.clone(), token));
            }

            let (file, token) = vfs::create(dir, name, mode, cred, token)?;
            match links.try_insert(entry.ino(), file.clone(), token) {
                TResult::Ok((_, token)) => TResult::Ok((file, token)),
                TResult::Err((error, token)) => {
                    let token = file.release(token);
                    TResult::Err((error.into(), token))
                }
            }
        }
        FileType::Regular => vfs::create(dir, name, mode, cred, token),
        FileType::Symlink => vfs::symlink(dir, name, entry.data(), cred, token),
        FileType::Char | FileType::Block | FileType::Fifo | FileType::Socket => {
            vfs::mknod(dir, name, mode, entry.rdev(), cred, token)
        }
        FileType::Invalid => TResult::Err((Errno::EINVAL, token)),
    }
}

/// The directory `name` in `dir`, which `mkdir` has found to exist.
///
/// # Errors
///
/// `EEXIST` if it is something else.
fn existing_directory<T: VfsToken>(
    root: &Path,
    dir: &Path,
    name: &[u8],
    token: T,
) -> FsResult<Path, T> {
    let (path, token) = vfs::resolve(
        root,
        dir,
        name,
        LastSymlink::Keep,
        &Credentials::ROOT,
        token,
    )?;

    let (attr, token) = vfs::getattr(&path, token);
    if attr.mode.file_type() == FileType::Dir {
        return TResult::Ok((path, token));
    }

    let token = path.release(token);
    TResult::Err((Errno::EEXISTS, token))
}

/// Writes the data of `entry` to `file`, if it is a regular file.
///
/// Of several links to a file, only the last entry carries the data, and the
/// others leave it alone.
fn write_contents<T: VfsToken>(entry: &Entry<'_>, file: &Path, token: T) -> FsResult<(), T> {
    if entry.mode().file_type() != FileType::Regular {
        return TResult::Ok(((), token));
    }

    let data = entry.data();
    let mut token = token;
    let mut written = 0;

    while written < data.len() {
        let (count, t) = vfs::write(file, written as u64, &data[written..], token)?;
        if count == 0 {
            // No progress and no error: do not try forever.
            return TResult::Err((Errno::EIO, t));
        }
        written += count;
        token = t;
    }

    TResult::Ok(((), token))
}

/// Sets owner, mode and modification time of `file` as in `entry`.
///
/// Not the time of a directory, as it changes with every file created in it,
/// and not the mode of a symbolic link, which has none of its own.
fn set_attributes<T: VfsToken>(entry: &Entry<'_>, file: &Path, token: T) -> FsResult<(), T> {
    let file_type = entry.mode().file_type();
    let change = AttrChange {
        mode: (file_type != FileType::Symlink).then_some(entry.mode()),
        uid: Some(entry.uid()),
        gid: Some(entry.gid()),
        size: None,
        mtime: (file_type != FileType::Dir).then_some(entry.mtime()),
    };

    vfs::setattr(file, &change, &Credentials::ROOT, token)
}

/// Sets the modification time if `entry` is a directory, once everything is
/// unpacked.
fn restore_directory_time<T: VfsToken>(
    entry: &Entry<'_>,
    root: &Path,
    token: T,
) -> FsResult<(), T> {
    if entry.mode().file_type() != FileType::Dir {
        return TResult::Ok(((), token));
    }

    let cred = &Credentials::ROOT;
    let path = entry.path().to_bytes();
    let change = AttrChange {
        mtime: Some(entry.mtime()),
        ..AttrChange::default()
    };

    if names_root(path) {
        return vfs::setattr(root, &change, cred, token);
    }

    let (dir, token) = vfs::resolve(root, root, path, LastSymlink::Keep, cred, token)?;
    let (result, token) = vfs::setattr(&dir, &change, cred, token).into_parts();
    let token = dir.release(token);

    TResult::from_parts(result, token)
}

/// Whether `path` is the directory the archive is unpacked into, e.g. `.`.
fn names_root(path: &[u8]) -> bool {
    path.split(|&byte| byte == b'/')
        .all(|component| component.is_empty() || component == b".")
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::{
        cpio::tests::{push_entry, push_trailer, set_field},
        *,
    };
    use crate::{
        fs::{
            Inode, PAGE_SIZE,
            inode::{Filesize, GID, InodeAttr, LinkCount, Time, UID},
            page_cache::tests::assert_contents,
        },
        kernel::locking::RootToken,
    };

    /// The file `path`, not followed if it is a symbolic link, and its
    /// attributes.
    fn find(root: &Path, path: &[u8], token: RootToken) -> (Path, InodeAttr, RootToken) {
        let cred = &Credentials::ROOT;
        let (file, token) = vfs::resolve(root, root, path, LastSymlink::Keep, cred, token).unwrap();

        let (inode, token) = file.inode(token);
        let (guard, token) = inode.attr(token);
        let attr = *guard;
        let token = guard.release(token);

        (file, attr, Inode::put(inode, token))
    }

    /// Checks size and contents of the file `path`.
    fn assert_file(root: &Path, path: &[u8], expected: &[u8], token: RootToken) -> RootToken {
        let (file, attr, token) = find(root, path, token);
        assert_eq!(attr.size, Filesize::new(expected.len() as i64));

        let (inode, token) = file.inode(token);
        let token = assert_contents(&inode, expected, token);
        let token = Inode::put(inode, token);

        file.release(token)
    }

    #[test]
    fn root_without_an_archive_is_empty() {
        let (root, token) = create_root(None, unsafe { RootToken::forge() }).unwrap();

        let (found, attr, token) = find(&root, b"/", token);
        assert_eq!(attr.mode.into_bits(), 0o040755);
        assert_eq!(attr.links, LinkCount::new(2));

        let token = found.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn unpack_creates_the_files() {
        let binary: Vec<u8> = (0..2 * PAGE_SIZE + 5).map(|i| (i % 251) as u8).collect();

        let mut archive = Vec::new();
        push_entry(&mut archive, ".", 0o040700, 3, b"");
        push_entry(&mut archive, "bin", 0o040755, 4, b"");
        push_entry(&mut archive, "bin/sh", 0o120777, 5, b"../sbin/busybox");
        push_entry(&mut archive, "empty", 0o100600, 6, b"");
        push_entry(&mut archive, "sbin", 0o041777, 7, b"");
        let busybox = archive.len();
        push_entry(&mut archive, "./sbin/busybox", 0o104755, 8, &binary);
        // Owner and group
        set_field(&mut archive, busybox, 2, 1000);
        set_field(&mut archive, busybox, 3, 100);
        push_trailer(&mut archive);
        archive.resize(archive.len().next_multiple_of(512), 0);

        let token = unsafe { RootToken::forge() };
        let (root, mut token) = create_root(Some(&archive), token).unwrap();

        // Path, mode, links and time. That of a directory is the one in the
        // archive, although files were created in it later
        let expected: [(&[u8], u16, u32, i64); 6] = [
            (b"/", 0o040700, 4, 3),
            (b"/bin", 0o040755, 2, 4),
            (b"/bin/sh", 0o120777, 1, 5),
            (b"/empty", 0o100600, 1, 6),
            (b"/sbin", 0o041777, 2, 7),
            (b"/sbin/busybox", 0o104755, 1, 8),
        ];
        for (path, mode, links, mtime) in expected {
            let (file, attr, t) = find(&root, path, token);
            let found = (attr.mode.into_bits(), attr.links, attr.mtime);
            assert_eq!(
                found,
                (mode, LinkCount::new(links), Time::seconds(mtime)),
                "{}",
                path.escape_ascii()
            );
            token = file.release(t);
        }

        let (file, attr, token) = find(&root, b"sbin/busybox", token);
        assert_eq!((attr.uid, attr.gid), (UID::new(1000), GID::new(100)));
        let token = file.release(token);

        let token = assert_file(&root, b"sbin/busybox", &binary, token);
        let token = assert_file(&root, b"bin/sh", b"../sbin/busybox", token);
        let token = assert_file(&root, b"empty", b"", token);

        // No path was kept
        assert_eq!(root.mount().strong_count(), 1);
        let _token = root.release(token);
    }

    #[test]
    fn unpack_refuses_a_broken_archive() {
        /// An archive with one entry before the trailer.
        fn single(path: &str, mode: u32) -> Vec<u8> {
            let mut archive = Vec::new();
            push_entry(&mut archive, path, mode, 0, b"");
            push_trailer(&mut archive);
            archive
        }

        let mut no_trailer = Vec::new();
        push_entry(&mut no_trailer, "file", 0o100644, 0, b"data");
        let mut garbage = no_trailer.clone();
        garbage.resize(garbage.len() + 200, b'x');
        let mut twice = no_trailer.clone();
        push_entry(&mut twice, "file", 0o100644, 0, b"");
        push_trailer(&mut twice);

        let cases = [
            (Vec::new(), Errno::EINVAL),
            (no_trailer, Errno::EINVAL),
            (garbage, Errno::EINVAL),
            (twice, Errno::EEXISTS),
            // The directory has to come first
            (single("dir/file", 0o100644), Errno::ENOENT),
            (single("dir/..", 0o040755), Errno::EINVAL),
            // The root is a directory
            (single(".", 0o100644), Errno::EINVAL),
            // No file type
            (single("file", 0o000644), Errno::EINVAL),
        ];

        let mut token = unsafe { RootToken::forge() };
        for (i, (archive, expected)) in cases.into_iter().enumerate() {
            let (result, t) = create_root(Some(&archive), token).into_parts();
            assert_eq!(result.err(), Some(expected), "Case {i}");
            token = t;
        }
    }

    /// What was unpacked before an error stays, and no path is kept.
    #[test]
    fn unpack_keeps_files_after_an_error() {
        let mut archive = Vec::new();
        push_entry(&mut archive, "file", 0o100644, 0, b"data");

        let (root, token) = create_root(None, unsafe { RootToken::forge() }).unwrap();
        let (error, token) = unpack(&archive, &root, token).unwrap_err();
        assert_eq!(error, Errno::EINVAL);

        let token = assert_file(&root, b"file", b"data", token);
        assert_eq!(root.mount().strong_count(), 1);
        let _token = root.release(token);
    }

    #[test]
    fn root_has_several_names() {
        for path in [&b""[..], b".", b"/", b"./", b"/.", b"././/"] {
            assert!(names_root(path), "{}", path.escape_ascii());
        }
        for path in [&b".."[..], b"a", b"./a", b"...", b"a/."] {
            assert!(!names_root(path), "{}", path.escape_ascii());
        }
    }
}
