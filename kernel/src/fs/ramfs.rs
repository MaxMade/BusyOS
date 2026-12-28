//! ramfs: a filesystem that lives in the caches of the VFS.
//!
//! The dentry cache is the directory tree ([`FileSystem::pins_dentries`]) and
//! the page cache is the storage. What is left for ramfs is to number inodes,
//! to create them, and to keep their link counts and times.
//!
//! The methods of the traits that are not listed here keep their default, which
//! already suits a filesystem in memory.

// TODO: remove once the methods below are implemented.
#![allow(unused_variables)]

use core::sync::atomic::{AtomicU64, Ordering};

use crate::{
    fs::{
        AddressSpaceOps, DirLocked, FileSystem, FileSystemType, Folio, FolioToken, FsArc, FsKind,
        FsResult, FsToken, Inode, InodeKind, InodeOps, MountFlags, MountSource, RenameFlags,
        SuperBlock, check_name, current_time,
        inode::{
            Device, FileType, Filesize, GID, InodeAttr, InodeNumber, LinkCount, Mode, Time, UID,
        },
        page_cache::generic_write,
    },
    kernel::tresult::TResult,
    user::errno::Errno,
};

// ============================================================================
// Filesystem type
// ============================================================================

/// Inode number of the root directory. Not zero, which some programs take for a
/// deleted directory entry.
const ROOT_INO: u64 = 1;

/// The filesystem type, which `mount` is called on.
pub struct RamfsType;

impl FileSystemType for RamfsType {
    const NAME: &'static str = "ramfs";

    fn mount<T: FsToken>(
        source: MountSource,
        flags: MountFlags,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        // Early Out: Only plain `MountSource` is supported.
        if source != MountSource::None {
            return TResult::Err((Errno::EINVAL, token));
        }

        // Try to allocate superblock
        let ramfs = Ramfs {
            next_ino: AtomicU64::new(ROOT_INO + 1),
        };
        let (sb, token) = SuperBlock::try_new(FsKind::Ramfs(ramfs), flags, token)?;

        let (now, token) = current_time(token);
        let now = now.unwrap_or(Time::seconds(0));

        // Try to create root directory: rwxr-xr-x, and two links, as both its
        // `.` and its `..` are the root itself.
        let attr = InodeAttr {
            mode: Mode::from_bits(0o040755),
            uid: UID::new(0),
            gid: GID::new(0),
            links: LinkCount::new(2),
            mtime: now,
            ctime: now,
            size: Filesize::new(0),
            rdev: Device::new(),
        };

        match SuperBlock::add_inode(
            &sb,
            InodeNumber::new(ROOT_INO),
            attr,
            InodeKind::Ramfs(RamfsInode::Dir),
            token,
        ) {
            // The root holds a handle on the super block, so `sb` is not the
            // last one.
            TResult::Ok((root, token)) => TResult::Ok((root, token)),
            TResult::Err((error, token)) => {
                let token = sb.release(token);
                TResult::Err((error, token))
            }
        }
    }
}

// ============================================================================
// Instance
// ============================================================================

/// One mounted ramfs.
pub struct Ramfs {
    /// The next free inode number. Numbers are never reused.
    next_ino: AtomicU64,
}

impl FileSystem for Ramfs {
    type InodeData = RamfsInode;

    fn read_inode<T: FsToken>(
        &self,
        sb: &FsArc<SuperBlock>,
        ino: InodeNumber,
        token: T,
    ) -> FsResult<(InodeAttr, RamfsInode), T> {
        // Never called, as every inode stays cached while it exists: EIO.
        todo!("ramfs: read_inode")
    }

    fn may_evict(&self, attr: &InodeAttr) -> bool {
        // Only without links: anything else would lose the file.
        attr.links.raw() == 0
    }

    fn pins_dentries(&self) -> bool {
        // `true`: the dentry cache is the directory tree.
        todo!("ramfs: pins_dentries")
    }

    fn release<T: FsToken>(self, token: T) -> T {
        // Free what the instance owns, if anything.
        todo!("ramfs: release instance")
    }
}

// ============================================================================
// Inodes
// ============================================================================

/// The private part of a ramfs inode.
///
/// Holds no entries and no contents, those are in the dentry cache and the
/// page cache.
pub enum RamfsInode {
    /// A directory.
    Dir,
    /// Everything else. The attributes tell which type of file.
    File,
}

impl InodeOps for RamfsInode {
    fn lookup<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> FsResult<Option<InodeNumber>, T> {
        // What exists is in the dentry cache already, see `pins_dentries`.
        FsResult::Ok((None, token))
    }

    fn create<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        mode: Mode,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        debug_assert!(check_name(name).is_ok(), "The VFS checks every name");

        // The one link is `name`, which the VFS enters
        let mode = mode.with_file_type(FileType::Regular);
        new_inode(dir, mode, LinkCount::new(1), RamfsInode::File, token)
    }

    fn mkdir<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        mode: Mode,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        debug_assert!(check_name(name).is_ok(), "The VFS checks every name");

        // Two links: `name`, and its own `.`
        let mode = mode.with_file_type(FileType::Dir);
        let (inode, token) = new_inode(dir, mode, LinkCount::new(2), RamfsInode::Dir, token)?;

        // The `..` of the new directory is a link to `dir`
        let (mut attr, token) = dir.attr(token);
        attr.links = LinkCount::new(attr.links.raw() + 1);
        let token = attr.release(token);

        FsResult::Ok((inode, token))
    }

    fn mknod<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        mode: Mode,
        rdev: Device,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        // As `create`, and store `rdev` in the attributes.
        todo!("ramfs: mknod")
    }

    fn symlink<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        target: &[u8],
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        debug_assert!(check_name(name).is_ok(), "The VFS checks every name");

        // Everyone may read a link: what counts is the mode of its target
        let mode = Mode::from_bits(0o777).with_file_type(FileType::Symlink);
        let (inode, token) = new_inode(dir, mode, LinkCount::new(1), RamfsInode::File, token)?;

        // The target is the contents, where the default `get_link` makes the VFS
        // read it from
        let (result, token) = generic_write(&inode, 0, target, token).into_parts();
        let error = match result {
            Ok(written) if written == target.len() => return FsResult::Ok((inode, token)),
            Ok(_) => Errno::ENOMEM,
            Err(error) => error,
        };

        // Without a link, the inode leaves the cache again
        let (mut attr, token) = inode.attr(token);
        attr.links = LinkCount::new(0);
        let token = attr.release(token);
        let token = Inode::put(inode, token);

        FsResult::Err((error, token))
    }

    fn link<T: FsToken>(
        &self,
        inode: &FsArc<Inode>,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> FsResult<(), T> {
        // One more link for `inode`, update its ctime and the times of `dir`.
        todo!("ramfs: link")
    }

    fn unlink<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        victim: &Inode,
        token: T,
    ) -> FsResult<(), T> {
        // One link less for `victim`, update its ctime and the times of
        // `dir`. Do not free it, it may still be open.
        todo!("ramfs: unlink")
    }

    fn rmdir<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        victim: &Inode,
        victim_locked: &mut DirLocked<'_>,
        token: T,
    ) -> FsResult<(), T> {
        // Drop the links of `victim` to zero and take one from `dir`. The VFS
        // has checked that `victim` is empty, as dentries are pinned.
        todo!("ramfs: rmdir")
    }

    fn rename<T: FsToken>(
        &self,
        old_dir: &Inode,
        old_locked: &mut DirLocked<'_>,
        old_name: &[u8],
        new_dir: &Inode,
        new_locked: Option<&mut DirLocked<'_>>,
        new_name: &[u8],
        flags: RenameFlags,
        token: T,
    ) -> FsResult<(), T> {
        // `new_locked` is `None` if both directories are the same.
        //
        // The VFS moves the dentry. Left to do: move one link from `old_dir`
        // to `new_dir` if a directory changes its parent, take the link of a
        // replaced target, update the times.
        //
        // TODO: neither the moved inode nor the replaced one is passed in,
        // and ramfs has no entries of its own to find them by.
        todo!("ramfs: rename")
    }

    fn release<T: FsToken>(self, token: T) -> T {
        // Owns nothing: the contents are in the page cache
        token
    }
}

/// Creates an inode for a new entry of `dir`, whose times change with it. The
/// VFS enters the name.
fn new_inode<T: FsToken>(
    dir: &Inode,
    mode: Mode,
    links: LinkCount,
    kind: RamfsInode,
    token: T,
) -> FsResult<FsArc<Inode>, T> {
    let sb = dir.super_block();
    let ramfs = sb.kind().as_ramfs().expect("The inode is one of ramfs");

    // A number is only lost if there is no memory for the inode.
    let ino = ramfs.next_ino.fetch_add(1, Ordering::Relaxed);

    let (now, token) = current_time(token);
    let created = now.unwrap_or(Time::seconds(0));

    // The VFS sets the owner
    let attr = InodeAttr {
        mode,
        uid: UID::new(0),
        gid: GID::new(0),
        links,
        mtime: created,
        ctime: created,
        size: Filesize::new(0),
        rdev: Device::new(),
    };
    let (inode, token) = SuperBlock::add_inode(
        sb,
        InodeNumber::new(ino),
        attr,
        InodeKind::Ramfs(kind),
        token,
    )?;

    // The directory has changed with its new entry
    let (mut attr, token) = dir.attr(token);
    if let Some(now) = now {
        attr.mtime = now;
        attr.ctime = now;
    }
    let token = attr.release(token);

    FsResult::Ok((inode, token))
}

// ============================================================================
// Page cache
// ============================================================================

impl AddressSpaceOps for RamfsInode {
    fn read_folio<T: FolioToken>(
        &self,
        inode: &Inode,
        folio: &mut Folio,
        token: T,
    ) -> FsResult<(), T> {
        // Nothing to read: `folio` is all zeros already
        TResult::Ok(((), token))
    }

    fn dirty_folio(&self, inode: &Inode, folio: &Folio) -> bool {
        // There is no storage to write back to
        false
    }

    fn write_folio<T: FolioToken>(
        &self,
        inode: &Inode,
        folio: &Folio,
        token: T,
    ) -> FsResult<(), T> {
        unreachable!("No folio is ever dirty");
    }

    fn release_folio(&self, inode: &Inode, folio: &Folio) -> bool {
        // The folio is the only copy
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::locking::RootToken;

    #[test]
    fn mount_creates_an_empty_root() {
        let token = unsafe { RootToken::forge() };

        let (root, token) = RamfsType::mount(MountSource::None, MountFlags::NOEXEC, token).unwrap();
        assert_eq!(root.ino(), InodeNumber::new(ROOT_INO));
        assert_eq!(root.file_type(), FileType::Dir);
        assert_eq!(root.super_block().flags(), MountFlags::NOEXEC);

        let (attr, token) = root.attr(token);
        assert_eq!(attr.mode.into_bits(), 0o040755);
        assert_eq!(attr.links, LinkCount::new(2));
        let token = attr.release(token);

        // The cache keeps the root, as it has links
        let sb = root.super_block().clone();
        let _token = Inode::put(root, token);
        assert_eq!(sb.strong_count(), 2);
    }

    #[test]
    fn mount_refuses_a_device() {
        let token = unsafe { RootToken::forge() };
        let device = MountSource::Device(Device::new());

        let (error, _token) = RamfsType::mount(device, MountFlags::NONE, token).unwrap_err();
        assert_eq!(error, Errno::EINVAL);
    }

    #[test]
    fn inode_numbers_are_unique() {
        let token = unsafe { RootToken::forge() };
        let (root, token) = RamfsType::mount(MountSource::None, MountFlags::NONE, token).unwrap();

        let mode = Mode::from_bits(0o644);
        let (mut locked, token) = root.lock_dir(token);
        let (first, token) = root
            .kind()
            .create(&root, &mut locked.locked(), b"first", mode, token)
            .unwrap();
        let (second, token) = root
            .kind()
            .mkdir(&root, &mut locked.locked(), b"second", mode, token)
            .unwrap();
        let token = locked.release(token);

        assert_eq!(first.ino(), InodeNumber::new(ROOT_INO + 1));
        assert_eq!(second.ino(), InodeNumber::new(ROOT_INO + 2));

        let token = Inode::put(first, token);
        let token = Inode::put(second, token);
        let _token = Inode::put(root, token);
    }
}
