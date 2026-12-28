//! The virtual filesystem (VFS): the interface between the kernel and every
//! filesystem.
//!
//! This module holds the traits a filesystem implements and the types they
//! exchange with the VFS. The operations on top of them are in [`vfs`].
//!
//! # Layers
//!
//! ```text
//!  system calls  ──►  VFS: paths, dentries, open files, permission checks
//!                      │
//!                      ├─ FileOps         per open file, chosen by file type
//!                      ├─ InodeOps        names in directories, attributes
//!                      ├─ AddressSpaceOps folios of file contents
//!                      └─ FileSystem      one mounted instance
//!                      │
//!  filesystem    ──►  ramfs, ext2, …   (and drivers, for device files)
//! ```
//!
//! The VFS does everything that is the same for every filesystem: it resolves
//! paths, caches names ([`Dentry`]) and inodes, checks names and permissions,
//! keeps file contents in the page cache and tracks open files. A filesystem
//! only says how its own objects are found, changed and stored.
//!
//! # Objects
//!
//! | Object           | Lives                          | Operations          |
//! |------------------|--------------------------------|---------------------|
//! | [`SuperBlock`]   | from mount to unmount          | [`FileSystem`]      |
//! | [`Mount`]        | while a [`Path`] leads to it   | (VFS)               |
//! | [`Dentry`]       | while in the dentry cache      | (VFS)               |
//! | [`Path`]         | while held                     | (VFS)               |
//! | [`Inode`]        | while in the inode cache       | [`InodeOps`]        |
//! | [`AddressSpace`] | with its inode                 | [`AddressSpaceOps`] |
//! | [`File`]         | from open to the last close    | [`FileOps`]         |
//!
//! [`File`] is still empty, and declared only so that the traits can name it.
//! Its documentation says what it will hold.
//!
//! # Who implements what
//!
//! - [`FileSystemType`] and [`FileSystem`]: every filesystem, once.
//! - [`InodeOps`] and [`AddressSpaceOps`]: every filesystem, on its private
//!   part of an inode ([`FileSystem::InodeData`]).
//! - [`FileOps`]: not the filesystem. Regular files and directories use the
//!   generic implementation of the VFS, on top of the two traits above.
//!   Device files get theirs from the driver, pipes and sockets from their
//!   subsystem.
//!
//! # Implementing a filesystem
//!
//! 1. A type for the filesystem, usually a unit struct, implementing
//!    [`FileSystemType`]. Its `mount` creates the instance and the root
//!    inode.
//! 2. The instance, implementing [`FileSystem`]: what the super block of the
//!    filesystem holds (allocation state, block device, inode number
//!    counter) and how an inode is read in and written back.
//! 3. The private part of an inode, [`FileSystem::InodeData`], implementing
//!    [`InodeOps`] (the namespace: lookup, create, unlink, …) and
//!    [`AddressSpaceOps`] (the contents: how a folio is read and written).
//!    Usually an enum with a variant for directories and one for everything
//!    else, as directories hold entries and other files hold data.
//! 4. One line in the `filesystems!` list in this file. It adds a variant to
//!    [`FsKind`] and [`InodeKind`], which forward a call to the right
//!    filesystem with one `match`. The operations are generic over their
//!    token, so they cannot be called through a trait object, as with the
//!    drivers.
//!
//! Two shapes are typical:
//!
//! - **In memory** (ramfs, tmpfs): the caches are the storage. Dentries are
//!   pinned ([`FileSystem::pins_dentries`]), so [`InodeOps::lookup`] never
//!   finds anything the dentry cache does not already have, folios are never
//!   written back and never evicted, and an inode lives until its last link
//!   and handle are gone.
//! - **On a block device** (ext2): `lookup` reads directory blocks,
//!   [`FileSystem::read_inode`] reads the inode table,
//!   [`AddressSpaceOps::read_folio`] maps a folio to its blocks and reads
//!   them, and dirty folios and inodes are written back by `sync`, `fsync`
//!   and eviction.
//!
//! # Conventions
//!
//! - **Tokens.** Every operation consumes a token and returns it in both
//!   arms of a [`TResult`], see [`FsResult`]. Operations that cannot fail
//!   return the bare token.
//! - **Checked arguments.** The VFS checks what it can before it calls a
//!   filesystem: the file type (a directory operation is only called on a
//!   directory), names ([`check_name`]), permissions ([`InodeOps::permission`]),
//!   and that two inodes of a link or rename belong to the same filesystem.
//! - **Directories are locked by the VFS.** An operation that changes or
//!   reads a directory gets a [`DirLocked`] for it: proof that the VFS holds
//!   the directory's lock. A filesystem takes no directory lock of its own.
//!   Two directories are locked with
//!   [`Mutex::lock_double`](crate::kernel::locking::mutex::Mutex::lock_double),
//!   in the order of their addresses, so two operations on the same pair
//!   cannot deadlock.
//! - **Defaults refuse.** Default methods return the error Linux returns for
//!   an operation a filesystem does not support, which suits a read-only
//!   filesystem.
//! - **Nothing is dropped implicitly.** Freeing needs a token, so whatever
//!   owns memory has a `release` that takes one.

pub mod dentry;
pub mod initrd;
pub mod inode;
pub mod page_cache;
pub mod ramfs;
pub mod vfs;

pub use dentry::Dentry;
pub use page_cache::AddressSpace;
pub use vfs::{Mount, Path};

use core::{
    cmp::Ordering,
    mem::ManuallyDrop,
    ops::{BitOr, Range},
    ptr, slice,
};

use crate::{
    arch::{
        Paging, REGULAR_PAGE_SHIFT, REGULAR_PAGE_SIZE,
        generic::paging::{Paging as GenericPaging, VirtualAddress},
    },
    fs::inode::{Device, FileType, Filesize, GID, InodeAttr, InodeNumber, Mode, Perm, Time, UID},
    kernel::{
        arc::Arc,
        btreemap::BTreeMap,
        locking::{
            CanAcquire, Exclusive, LockId, MemoryManagementLevelID, PreviousToken, Token, level,
            mutex::{
                DirOpMutex, InodeAttrMutex, InodeCacheMutex, InodeIoMutex, MutexDirOpID,
                MutexDoubleGuard, MutexGuard, MutexInodeAttrID,
            },
        },
        tresult::TResult,
    },
    mem::{allocator::Error as AllocError, page_frames::PageFrames},
    user::errno::Errno,
};

#[cfg(not(test))]
use crate::driver::wallclock::{WallClock as _, WallClocks};
#[cfg(test)]
use crate::kernel::time::NanoSeconds;
#[cfg(test)]
use crate::{
    arch::generic::paging::PageSize, mem::allocator::Allocator as _, utils::testing::HeapAllocator,
};
#[cfg(not(test))]
use crate::{
    arch::generic::paging::{PageSize, PhysicalAddress, ReversePaging as _},
    mem::{
        heap::Heap,
        page_frames::{PAGE_FRAMES, PhysicalPageFrames},
    },
};
#[cfg(test)]
use core::{alloc::Layout, ptr::NonNull};

// ============================================================================
// Conventions
// ============================================================================

/// Allocator for every VFS object: the kernel heap, or the host's heap in
/// unit tests, where the kernel heap does not exist.
#[cfg(not(test))]
pub type FsAlloc = Heap;
/// Allocator for every VFS object: the kernel heap, or the host's heap in
/// unit tests, where the kernel heap does not exist.
#[cfg(test)]
pub type FsAlloc = HeapAllocator;

/// The one instance of [`FsAlloc`].
#[cfg(not(test))]
pub const FS_ALLOC: FsAlloc = Heap;
/// The one instance of [`FsAlloc`].
#[cfg(test)]
pub const FS_ALLOC: FsAlloc = HeapAllocator::new();

/// A shared handle on a VFS object.
pub type FsArc<T> = Arc<T, FsAlloc>;

/// The result of a filesystem operation: the value or an [`Errno`], and the
/// token in both arms.
pub type FsResult<O, T> = TResult<T, O, Errno>;

/// A token that may run an operation of the VFS, see [`vfs`]: no lock of the
/// VFS is held.
///
/// The tokens below are for code that runs with some of them held, and each
/// allows less than the one before:
///
/// | token            | highest lock it may take | held above it, at most    |
/// |------------------|--------------------------|---------------------------|
/// | [`VfsToken`]     | directory                | nothing                   |
/// | [`DentryToken`]  | dentry                   | a directory               |
/// | [`FsToken`]      | inode cache              | a directory               |
/// | [`IoToken`]      | writers of a file        | a directory               |
/// | [`MappingToken`] | folio map                | the writers' lock         |
/// | [`FolioToken`]   | attributes               | a folio                   |
pub trait VfsToken: CanAcquire<level::DirOp> + PreviousToken {}

impl<T> VfsToken for T where T: CanAcquire<level::DirOp> + PreviousToken {}

/// A token that may use the dentry cache, also with a directory locked.
pub trait DentryToken: CanAcquire<level::Dentry> + PreviousToken {}

impl<T> DentryToken for T where T: CanAcquire<level::Dentry> + PreviousToken {}

/// A token that may run a filesystem operation.
///
/// It may take the locks of the VFS from the inode cache down, and call into
/// drivers. The levels above, directories and dentries, are the VFS' own: it
/// holds the directory's lock during a namespace operation.
pub trait FsToken: CanAcquire<level::InodeCache> + PreviousToken {}

impl<T> FsToken for T where T: CanAcquire<level::InodeCache> + PreviousToken {}

/// A token that may write to a file, or truncate it.
pub trait IoToken: CanAcquire<level::InodeIo> + PreviousToken {}

impl<T> IoToken for T where T: CanAcquire<level::InodeIo> + PreviousToken {}

/// A token that may use the folios of a file, also with its writers locked out.
pub trait MappingToken: CanAcquire<level::PageCache> + PreviousToken {}

impl<T> MappingToken for T where T: CanAcquire<level::PageCache> + PreviousToken {}

/// A token that may read or write a folio: [`AddressSpaceOps`] run with the
/// folio locked, and may still look at the attributes of the inode and call
/// into a driver.
pub trait FolioToken: CanAcquire<level::InodeAttr> + PreviousToken {}

impl<T> FolioToken for T where T: CanAcquire<level::InodeAttr> + PreviousToken {}

/// The current time, for the times of an inode, or `None` if there is no wall
/// clock. Then, times that are already set are better left as they are.
///
/// Takes the lock of a driver, so it may sleep.
#[cfg(not(test))]
pub fn current_time<T: FolioToken>(token: T) -> (Option<Time>, T) {
    let (clock, token) = WallClocks::get(token);
    let Some(clock) = clock else {
        return (None, token);
    };

    let (now, token) = clock.current(token).into_parts();
    (now.ok().map(Time::from), token)
}
/// The current time of the host, as unit tests have no wall clock.
#[cfg(test)]
pub fn current_time<T: FolioToken>(token: T) -> (Option<Time>, T) {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let nanos = now.expect("The clock is before 1970").as_nanos() as usize;

    (Some(Time::from(NanoSeconds::from(nanos))), token)
}

/// Size of a page of the page cache, which a [`Folio`] has one or more of.
pub const PAGE_SIZE: usize = REGULAR_PAGE_SIZE;

/// Longest name of a directory entry, in bytes.
pub const NAME_MAX: usize = 255;

// ============================================================================
// Objects
// ============================================================================

/// One mounted instance of a filesystem.
///
/// Holds the filesystem's instance and the inode cache. Created by
/// [`FileSystemType::mount`], freed after unmount with
/// [`FileSystem::release`].
///
/// Every inode holds a handle on its super block, and the cache one on every
/// inode. Unmounting breaks that cycle by emptying the cache.
// TODO: remove `dead_code` once the functions below are implemented.
#[allow(dead_code)]
pub struct SuperBlock {
    kind: FsKind,
    flags: MountFlags,
    inodes: InodeCacheMutex<BTreeMap<InodeNumber, FsArc<Inode>, FsAlloc>>,
}

#[allow(unused_variables)]
impl SuperBlock {
    /// Creates the super block of a filesystem that is being mounted, with an
    /// empty inode cache. Takes over `kind`, on failure, too.
    ///
    /// # Errors
    ///
    /// [`Errno::ENOMEM`].
    pub fn try_new<T: FsToken>(
        kind: FsKind,
        flags: MountFlags,
        token: T,
    ) -> FsResult<FsArc<Self>, T> {
        let result = Arc::try_new_in(
            Self {
                kind,
                flags,
                inodes: InodeCacheMutex::new(BTreeMap::new_in(FS_ALLOC)),
            },
            FS_ALLOC,
            token,
        )?;
        TResult::Ok(result)
    }

    /// The filesystem's instance.
    pub fn kind(&self) -> &FsKind {
        &self.kind
    }

    /// The flags it was mounted with.
    pub fn flags(&self) -> MountFlags {
        self.flags
    }

    /// The inode `ino`, from the cache, or read in with
    /// [`FileSystem::read_inode`].
    ///
    /// Give the handle up with [`Inode::put`].
    ///
    /// # Implementing
    ///
    /// Do not hold the cache's lock while reading: it would block every other
    /// lookup, and `read_inode` may want it itself. Look again before adding
    /// the inode, as another thread may have been faster, and give up the one
    /// just read if so.
    ///
    /// # Errors
    ///
    /// As [`FileSystem::read_inode`], and [`Errno::ENOMEM`].
    pub fn inode<T: FsToken>(
        this: &FsArc<Self>,
        ino: InodeNumber,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        todo!("SuperBlock::inode")
    }

    /// Adds a new inode to the cache, one that a filesystem has just created.
    /// Takes over `kind`, on failure, too.
    ///
    /// # Errors
    ///
    /// [`Errno::ENOMEM`].
    ///
    /// # Panics
    ///
    /// If the cache has an inode `ino`.
    pub fn add_inode<T: FsToken>(
        this: &FsArc<Self>,
        ino: InodeNumber,
        attr: InodeAttr,
        kind: InodeKind,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        // Try to create a new Inode
        let (inode, token) = FsArc::try_new_in(
            Inode {
                ino,
                file_type: attr.mode.file_type(),
                sb: this.clone(),
                kind,
                dir_op: DirOpMutex::new(()),
                io: InodeIoMutex::new(()),
                attr: InodeAttrMutex::new(attr),
                mapping: AddressSpace::new(),
            },
            FS_ALLOC,
            token,
        )?;

        // Try to insert inode into cache
        let (mut cache, token) = this.inodes.acquire(token);
        let token = match cache.try_insert(ino, inode.clone(), token) {
            TResult::Ok((prev, token)) => {
                if prev.is_some() {
                    panic!("Found duplicate inode number: {}!", ino);
                }
                cache.release(token)
            }
            TResult::Err((error, token)) => {
                let token = cache.release(token);
                let token = inode.release(token);
                return FsResult::Err((error.into(), token));
            }
        };

        TResult::Ok((inode, token))
    }
}

/// One file, directory, symbolic link or special file, in memory.
///
/// Inodes live in the inode cache of their super block, so there is one per
/// inode number.
///
/// # Locks
///
/// There is no single lock of an inode, but one for each use:
///
/// - `dir_op`: a directory, while its entries are read or changed.
/// - `io`: a file, while it is written or truncated.
/// - `attr`: the attributes, briefly. So `stat` never waits for a write.
// TODO: remove `dead_code` once the functions below are implemented.
#[allow(dead_code)]
pub struct Inode {
    ino: InodeNumber,
    /// As in the mode. Never changes, so it is here without a lock.
    file_type: FileType,
    sb: FsArc<SuperBlock>,
    kind: InodeKind,
    /// Used for directories only.
    dir_op: DirOpMutex<()>,
    /// Used for anything but directories.
    io: InodeIoMutex<()>,
    attr: InodeAttrMutex<InodeAttr>,
    mapping: AddressSpace,
}

#[allow(unused_variables)]
impl Inode {
    /// The number, unique within the super block.
    pub fn ino(&self) -> InodeNumber {
        self.ino
    }

    /// The type of the file.
    pub fn file_type(&self) -> FileType {
        self.file_type
    }

    /// The super block it belongs to.
    pub fn super_block(&self) -> &FsArc<SuperBlock> {
        &self.sb
    }

    /// The filesystem's private part.
    ///
    /// An operation gets the private part of one inode as `self`. For the
    /// others it is handed, such as the victim of an `unlink`, it comes here
    /// and picks its own variant, e.g. with `inode.kind().as_ramfs()`.
    pub fn kind(&self) -> &InodeKind {
        &self.kind
    }

    /// The cached contents.
    pub fn mapping(&self) -> &AddressSpace {
        &self.mapping
    }

    /// Locks the attributes, to read or change them. Hold them briefly.
    ///
    /// ```ignore
    /// let (mut attr, token) = inode.attr(token);
    /// attr.ctime = now;
    /// let token = attr.release(token);
    /// ```
    pub fn attr<T: FolioToken>(
        &self,
        token: T,
    ) -> (
        MutexGuard<'_, InodeAttr, MutexInodeAttrID>,
        Token<MutexInodeAttrID, T, Exclusive>,
    ) {
        let (guard, token) = self.attr.acquire(token);

        (guard, token)
    }

    /// Locks the directory, for an operation on its entries.
    ///
    /// # Panics
    ///
    /// In a debug build, if the inode is no directory.
    pub fn lock_dir<T: VfsToken>(
        &self,
        token: T,
    ) -> (DirGuard<'_>, Token<MutexDirOpID, T, Exclusive>) {
        debug_assert_eq!(
            self.file_type,
            FileType::Dir,
            "Only directories have entries to lock"
        );

        let (guard, token) = self.dir_op.acquire(token);

        (DirGuard { dir: self, guard }, token)
    }

    /// Locks two directories, which may be the same, with
    /// [`Mutex::lock_double`](crate::kernel::locking::mutex::Mutex::lock_double).
    pub fn lock_dirs<'a, T: VfsToken>(
        first: &'a Self,
        second: &'a Self,
        token: T,
    ) -> (DirPairGuard<'a>, Token<MutexDirOpID, T, Exclusive>) {
        todo!("Inode::lock_dirs")
    }

    /// Gives a handle up, and drops the inode from memory if only the cache
    /// still holds it and [`FileSystem::may_evict`] allows that.
    ///
    /// Every handle has to end here: dropping the last one implicitly panics.
    pub fn put<T: FsToken>(this: FsArc<Self>, token: T) -> T {
        // A handle of its own, as `this` goes before the cache is unlocked
        let sb = this.sb.clone();
        let (mut inode_cache, token) = sb.inodes.acquire(token);

        let (guard, token) = this.attr(token);
        let attr = *guard;
        let token = guard.release(token);

        // Early out: Someone else needs the inode (there are more references
        // than this one and the entry in the cache), or it should not be evicted
        if this.strong_count() != 2 || !sb.kind().may_evict(&attr) {
            // Under the cache's lock: otherwise, two threads could each leave
            // the inode to the other one. Not the last one, as the cache has one.
            drop(this);
            let token = inode_cache.release(token);
            return sb.release(token);
        }

        // Remove from inode cache, so that nobody finds it any more
        let (cached, token) = inode_cache.remove(&this.ino, token);
        drop(cached.expect("Every inode is in the cache"));

        // Release inode cache's lock
        let token = inode_cache.release(token);

        let token = Self::free(this, token);
        sb.release(token)
    }

    /// Frees an inode that was taken out of the cache. `this` is the last
    /// handle on it, but not the last one on its super block.
    fn free<T: FsToken>(this: FsArc<Self>, token: T) -> T {
        let mut this = this;
        let inode = FsArc::get_mut(&mut this).expect("The inode is not in the cache any more");

        // While it is still in place: an inode is large, and moves take stack
        let token = inode.clear(token);
        let attr = *inode.attr.get_mut();

        let TResult::Ok((inode, token)) = FsArc::try_unwrap(this, token) else {
            unreachable!("Checked just above");
        };
        let Inode { ino, sb, kind, .. } = inode;

        // Release the private part, and the storage of an unlinked file
        sb.kind().evict(ino, &attr, kind, token)
    }

    /// Frees the folios, and what the locks have allocated, see
    /// [`Mutex::free_nodes`](crate::kernel::locking::mutex::Mutex::free_nodes).
    /// The inode can be dropped then.
    fn clear<T: FsToken>(&mut self, token: T) -> T {
        let token = core::mem::take(&mut self.mapping).release(token);

        let token = self.dir_op.free_nodes(token);
        let token = self.io.free_nodes(token);
        self.attr.free_nodes(token)
    }
}

/// A locked directory, see [`Inode::lock_dir`].
#[allow(dead_code)]
pub struct DirGuard<'a> {
    dir: &'a Inode,
    guard: MutexGuard<'a, (), MutexDirOpID>,
}

#[allow(unused_variables)]
impl DirGuard<'_> {
    /// The proof to hand to an operation.
    pub fn locked(&mut self) -> DirLocked<'_> {
        debug_assert_eq!(
            self.dir.file_type,
            FileType::Dir,
            "Only directories have entries to lock"
        );
        DirLocked { dir: self.dir }
    }

    /// Unlocks the directory.
    pub fn release<T: VfsToken>(self, token: Token<MutexDirOpID, T, Exclusive>) -> T {
        self.guard.release(token)
    }
}

/// Two locked directories, see [`Inode::lock_dirs`].
#[allow(dead_code)]
pub struct DirPairGuard<'a> {
    first: &'a Inode,
    second: &'a Inode,
    guard: MutexDoubleGuard<'a, (), MutexDirOpID>,
}

#[allow(unused_variables)]
impl DirPairGuard<'_> {
    /// The proofs to hand to an operation, in the order of the arguments. No
    /// second one if both are the same directory.
    pub fn both(&mut self) -> (DirLocked<'_>, Option<DirLocked<'_>>) {
        todo!("DirPairGuard::both")
    }

    /// Unlocks both directories.
    pub fn release<T: VfsToken>(self, token: Token<MutexDirOpID, T, Exclusive>) -> T {
        todo!("DirPairGuard::release")
    }
}

/// An open file.
///
/// Will hold: the [`Path`] it was opened at (and through it the inode), the
/// [`OpenFlags`], the position under a lock of its own, and which
/// [`FileOps`] serve it, with whatever state they keep per open. Shared
/// between file descriptors through a handle, so the position is shared,
/// too.
pub struct File {
    _private: (),
}

/// Proof that the VFS holds the lock of a directory.
///
/// Handed to every [`InodeOps`] method that reads or changes a directory, so a
/// filesystem needs no lock of its own for it, and never locks two directories
/// itself, even for a rename between two.
///
/// Comes only from a [`DirGuard`] or a [`DirPairGuard`]. The latter has just
/// one if both are the same directory: a second one would prove exclusive
/// access to the same directory twice.
///
/// Will give access to the data a filesystem keeps per directory, once one
/// does. ramfs keeps none, as its entries are in the dentry cache.
pub struct DirLocked<'a> {
    dir: &'a Inode,
}

impl DirLocked<'_> {
    /// The directory that is locked.
    pub fn dir(&self) -> &Inode {
        self.dir
    }
}

// ============================================================================
// Values exchanged with filesystems
// ============================================================================

/// The size of a [`Folio`]: 2^order pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FolioOrder(u8);

impl FolioOrder {
    /// A single page.
    pub const SINGLE: Self = Self(0);
    /// The largest folio: one huge page of the architecture, or a single page
    /// if it has none.
    pub const MAX: Self = match <Paging<PageFrames> as GenericPaging<PageFrames>>::HUGE_PAGE_SHIFT {
        Some(shift) => Self((shift - REGULAR_PAGE_SHIFT) as u8),
        None => Self::SINGLE,
    };

    /// 2^`order` pages, or `None` if that is more than [`MAX`](Self::MAX).
    pub const fn new(order: u8) -> Option<Self> {
        match order <= Self::MAX.0 {
            true => Some(Self(order)),
            false => None,
        }
    }

    /// The next smaller size, or `None` for a single page.
    pub const fn smaller(self) -> Option<Self> {
        match self.0 {
            0 => None,
            order => Some(Self(order - 1)),
        }
    }

    /// The number of pages.
    pub const fn pages(self) -> u64 {
        1 << self.0
    }

    /// The size in bytes.
    pub const fn size(self) -> usize {
        PAGE_SIZE << self.0
    }
}

/// The pages of a file that a [`Folio`] covers.
///
/// Starts at a multiple of its length, so two ranges are either apart, or one
/// lies within the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FolioRange {
    start: u64,
    order: FolioOrder,
}

impl FolioRange {
    /// The range of 2^`order` pages that page `index` lies in.
    pub const fn containing(index: u64, order: FolioOrder) -> Self {
        Self {
            start: index & !(order.pages() - 1),
            order,
        }
    }

    /// The first page.
    pub const fn start(self) -> u64 {
        self.start
    }

    /// The size.
    pub const fn order(self) -> FolioOrder {
        self.order
    }

    /// Where page `index` lies: before the range, in it (`Equal`), or after it.
    ///
    /// What [`BTreeMap::find`](crate::kernel::btreemap::BTreeMap::find) needs
    /// to search a page in a map with ranges as keys.
    pub const fn locate(self, index: u64) -> Ordering {
        if index < self.start {
            Ordering::Less
        } else if index - self.start < self.order.pages() {
            Ordering::Equal
        } else {
            Ordering::Greater
        }
    }
}

/// A run of pages of a file, which the page cache treats as one: allocated,
/// locked, read, written back and dropped as a whole.
///
/// Its memory is contiguous, and aligned to its size, so that it can later be
/// mapped with a page as large as itself. It knows which pages of the file it
/// holds, but not of which file.
pub struct Folio {
    memory: FolioMemory,
    range: FolioRange,
}

// SAFETY: a folio owns its memory exclusively, as a `Box` would.
unsafe impl Send for Folio {}
// SAFETY: as above; shared access only reads.
unsafe impl Sync for Folio {}

impl Folio {
    /// Allocates a folio for the pages `range`, filled with zeros.
    pub fn try_new_zeroed<T>(range: FolioRange, token: T) -> TResult<T, Self, AllocError>
    where
        T: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        let (memory, token) = FolioMemory::allocate(range.order, token)?;

        // SAFETY: freshly allocated with room for this many bytes.
        unsafe { memory.virt_addr.as_ptr().write_bytes(0, range.order.size()) };

        TResult::Ok((Self { memory, range }, token))
    }

    /// The pages of the file it holds.
    pub fn range(&self) -> FolioRange {
        self.range
    }

    /// The position of its first byte in the file.
    pub fn pos(&self) -> u64 {
        self.range.start * PAGE_SIZE as u64
    }

    /// The contents, as long as [`FolioOrder::size`].
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: allocated with this size and initialised in
        // `try_new_zeroed`, owned by `self`.
        unsafe { slice::from_raw_parts(self.memory.virt_addr.as_ptr(), self.range.order.size()) }
    }

    /// The contents, for changing them.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `bytes`, and `&mut self` makes the access unique.
        unsafe {
            slice::from_raw_parts_mut(self.memory.virt_addr.as_ptr(), self.range.order.size())
        }
    }

    /// The physical address of the contents, to map them or for DMA. Not in
    /// unit tests, which have no physical memory.
    #[cfg(not(test))]
    pub fn phys_addr(&self) -> PhysicalAddress<u8> {
        self.memory.frames.start().cast()
    }

    /// Frees the folio.
    pub fn release<T>(self, token: T) -> T
    where
        T: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        let this = ManuallyDrop::new(self);

        // SAFETY: `this` is never used again, so the memory is moved out of it
        // once.
        let memory = unsafe { ptr::read(&this.memory) };

        // SAFETY: allocated with this order, and nothing refers to it any
        // more, as the folio is gone.
        unsafe { memory.deallocate(this.range.order, token) }
    }
}

impl Drop for Folio {
    fn drop(&mut self) {
        panic!("A Folio must never be dropped. Use Folio::release(...) instead!");
    }
}

/// The memory of a [`Folio`]: page frames, reached through the direct map.
///
/// Not from the heap, which never gives a frame back once it has grown: the
/// page cache is what takes up most of the memory, and has to make room for
/// others again.
#[cfg(not(test))]
struct FolioMemory {
    /// Where the kernel reads and writes the memory, in the direct map.
    virt_addr: VirtualAddress<u8>,
    /// The memory itself, with its physical address. Needed to free it.
    frames: PhysicalPageFrames,
}

#[cfg(not(test))]
impl FolioMemory {
    /// Allocates 2^`order` pages, aligned to their size. Not initialised.
    fn allocate<T>(order: FolioOrder, token: T) -> TResult<T, Self, AllocError>
    where
        T: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        // Regular pages come in runs shorter than a huge page only.
        let huge = Paging::<PageFrames>::page_size(PageSize::Huge);
        let (page_size, num) = match huge == Some(order.size()) {
            true => (PageSize::Huge, 1),
            false => (PageSize::Regular, order.pages() as usize),
        };

        let (mut page_frames, token) = PAGE_FRAMES.acquire(token);
        let frames = page_frames.allocate(page_size, num);
        let token = page_frames.release(token);

        let Ok(frames) = frames else {
            return TResult::Err((AllocError::OutOfMemory, token));
        };

        // SAFETY: the frames have just been allocated, out of the direct map,
        // which the kernel's page tables map.
        let virt_addr = unsafe { Paging::<PageFrames>::phys_to_virt(frames.start().cast()) };

        TResult::Ok((Self { virt_addr, frames }, token))
    }

    /// Frees the memory.
    ///
    /// # Safety
    ///
    /// Nothing may refer to it any more, and `order` must be the one it was
    /// allocated with.
    unsafe fn deallocate<T>(self, _order: FolioOrder, token: T) -> T
    where
        T: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        let (mut page_frames, token) = PAGE_FRAMES.acquire(token);

        // SAFETY: the frames came from this allocator, `self` is consumed, so
        // they are freed once, and the caller vouches that they are unused.
        unsafe { page_frames.deallocate(self.frames) };

        page_frames.release(token)
    }
}

/// The memory of a [`Folio`] in unit tests, where there are no page frames:
/// from the host's heap.
#[cfg(test)]
struct FolioMemory {
    virt_addr: VirtualAddress<u8>,
}

#[cfg(test)]
impl FolioMemory {
    fn layout(order: FolioOrder) -> Layout {
        Layout::from_size_align(order.size(), order.size()).expect("Invalid folio layout")
    }

    fn allocate<T>(order: FolioOrder, token: T) -> TResult<T, Self, AllocError>
    where
        T: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        FS_ALLOC
            .allocate(Self::layout(order), token)
            .map(|ptr| Self {
                virt_addr: VirtualAddress::new(ptr.as_ptr()),
            })
    }

    unsafe fn deallocate<T>(self, order: FolioOrder, token: T) -> T
    where
        T: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        let ptr = NonNull::new(self.virt_addr.as_ptr()).expect("Allocated at null");

        // SAFETY: allocated by `FS_ALLOC` with this layout, and the caller
        // vouches that it is unused.
        unsafe { FS_ALLOC.deallocate(ptr, Self::layout(order), token) }
    }
}

/// One entry of a directory, as [`InodeOps::readdir`] hands them out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirEntry<'a> {
    /// Name within the directory.
    pub name: &'a [u8],
    /// The inode it names.
    pub ino: InodeNumber,
    /// The inode's type, so that `getdents` need not read the inode.
    pub file_type: FileType,
}

/// Who asks for access: the subject of a permission check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Credentials {
    /// Effective user.
    pub uid: UID,
    /// Effective group. Supplementary groups come with processes.
    pub gid: GID,
}

impl Credentials {
    /// The superuser.
    pub const ROOT: Self = Self {
        uid: UID::new(0),
        gid: GID::new(0),
    };
}

/// Where [`FileOps::llseek`] counts from (`SEEK_SET`, `SEEK_CUR`, `SEEK_END`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekFrom {
    /// From the start of the file.
    Start(u64),
    /// From the current position.
    Current(i64),
    /// From the end of the file.
    End(i64),
}

/// What an open file may be used for (`O_ACCMODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    /// `O_RDONLY`.
    ReadOnly,
    /// `O_WRONLY`.
    WriteOnly,
    /// `O_RDWR`.
    ReadWrite,
}

impl AccessMode {
    /// Whether the file may be read.
    pub const fn can_read(self) -> bool {
        matches!(self, AccessMode::ReadOnly | AccessMode::ReadWrite)
    }

    /// Whether the file may be written.
    pub const fn can_write(self) -> bool {
        matches!(self, AccessMode::WriteOnly | AccessMode::ReadWrite)
    }
}

/// Flags of `open`, in the Linux encoding (`O_*`).
///
/// Some only steer `open` itself (`CREAT`, `EXCL`, `TRUNC`, `DIRECTORY`,
/// `NOFOLLOW`), the others stay with the [`File`] (the access mode,
/// `APPEND`, `NONBLOCK`) or the file descriptor (`CLOEXEC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenFlags(u32);

impl OpenFlags {
    /// Open for reading only. The access mode is zero, so this is the empty
    /// set of flags.
    pub const RDONLY: Self = Self(0);
    /// Open for writing only.
    pub const WRONLY: Self = Self(0o1);
    /// Open for reading and writing.
    pub const RDWR: Self = Self(0o2);
    /// Create the file if it does not exist.
    pub const CREAT: Self = Self(0o100);
    /// With `CREAT`: fail with `EEXIST` if the file exists.
    pub const EXCL: Self = Self(0o200);
    /// Truncate a regular file to length zero.
    pub const TRUNC: Self = Self(0o1000);
    /// Write at the end of the file, whatever the position.
    pub const APPEND: Self = Self(0o2000);
    /// Do not block on reads and writes that would.
    pub const NONBLOCK: Self = Self(0o4000);
    /// Fail with `ENOTDIR` unless the path names a directory.
    pub const DIRECTORY: Self = Self(0o200000);
    /// Fail with `ELOOP` if the last component is a symbolic link.
    pub const NOFOLLOW: Self = Self(0o400000);
    /// Close the file descriptor on `exec`.
    pub const CLOEXEC: Self = Self(0o2000000);

    const ACCMODE: u32 = 0o3;
    const ALL: u32 =
        0o3 | 0o100 | 0o200 | 0o1000 | 0o2000 | 0o4000 | 0o200000 | 0o400000 | 0o2000000;

    /// Takes flags from user space.
    ///
    /// # Errors
    ///
    /// [`Errno::EINVAL`] for an unknown flag or the access mode `3`.
    pub const fn from_bits(bits: u32) -> Result<Self, Errno> {
        if bits & !Self::ALL != 0 || bits & Self::ACCMODE == Self::ACCMODE {
            return Err(Errno::EINVAL);
        }

        Ok(Self(bits))
    }

    /// The flags in the Linux encoding.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The access mode.
    pub const fn access_mode(self) -> AccessMode {
        match self.0 & Self::ACCMODE {
            0 => AccessMode::ReadOnly,
            1 => AccessMode::WriteOnly,
            _ => AccessMode::ReadWrite,
        }
    }

    /// Whether every flag of `other` but the access mode is set.
    pub const fn contains(self, other: Self) -> bool {
        let other = other.0 & !Self::ACCMODE;
        self.0 & other == other
    }
}

impl BitOr for OpenFlags {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Flags of `renameat2` (`RENAME_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenameFlags(u32);

impl RenameFlags {
    /// A plain rename: an existing target is replaced.
    pub const NONE: Self = Self(0);
    /// Fail with `EEXIST` instead of replacing the target.
    pub const NOREPLACE: Self = Self(1);
    /// Swap source and target, which must both exist.
    pub const EXCHANGE: Self = Self(2);

    /// Takes flags from user space.
    ///
    /// # Errors
    ///
    /// [`Errno::EINVAL`] for an unknown flag, or `NOREPLACE` and `EXCHANGE`
    /// together.
    pub const fn from_bits(bits: u32) -> Result<Self, Errno> {
        match bits {
            0..=2 => Ok(Self(bits)),
            _ => Err(Errno::EINVAL),
        }
    }

    /// Whether `other` is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

/// Flags of `mount` (`MS_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MountFlags(u32);

impl MountFlags {
    /// No flags.
    pub const NONE: Self = Self(0);
    /// Mount read-only.
    pub const RDONLY: Self = Self(1);
    /// Ignore set-user-ID and set-group-ID bits.
    pub const NOSUID: Self = Self(2);
    /// Do not interpret device files.
    pub const NODEV: Self = Self(4);
    /// Do not execute programs.
    pub const NOEXEC: Self = Self(8);

    /// Whether `other` is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for MountFlags {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// What a filesystem is mounted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MountSource {
    /// Nothing: the filesystem lives in memory (ramfs).
    None,
    /// A block device.
    Device(Device),
}

/// A change of attributes, as `chmod`, `chown`, `truncate` and `utimes`
/// request it. `None` leaves an attribute as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AttrChange {
    /// New permission and set-id/sticky bits. The file type is kept.
    pub mode: Option<Mode>,
    /// New owner.
    pub uid: Option<UID>,
    /// New group.
    pub gid: Option<GID>,
    /// New size: shrinking drops the contents past it, growing reads as
    /// zeros.
    pub size: Option<Filesize>,
    /// New modification time.
    pub mtime: Option<Time>,
}

impl AttrChange {
    /// Applies the change to `attr`, keeping the file type, and sets the
    /// status change time to `now`.
    pub fn apply(&self, attr: &mut InodeAttr, now: Time) {
        if let Some(mode) = self.mode {
            attr.mode = mode.with_file_type(attr.mode.file_type());
        }
        if let Some(uid) = self.uid {
            attr.uid = uid;
        }
        if let Some(gid) = self.gid {
            attr.gid = gid;
        }
        if let Some(size) = self.size {
            attr.size = size;
        }
        if let Some(mtime) = self.mtime {
            attr.mtime = mtime;
        }
        attr.ctime = now;
    }
}

/// Usage of a filesystem, as `statfs` reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StatFs {
    /// Size of a block, in bytes.
    pub block_size: u32,
    /// Blocks in total.
    pub blocks: u64,
    /// Blocks free.
    pub blocks_free: u64,
    /// Inodes in total.
    pub files: u64,
    /// Inodes free.
    pub files_free: u64,
    /// Longest name of a directory entry.
    pub name_max: u32,
}

// ============================================================================
// Generic helpers
// ============================================================================

/// Checks a name for a directory entry: not empty, not `.` or `..`, no `/`
/// and no NUL, at most [`NAME_MAX`] bytes.
///
/// The VFS checks every name before it hands it to [`InodeOps`].
///
/// # Errors
///
/// [`Errno::EINVAL`] for an invalid name, [`Errno::ENAMETOOLONG`] for one
/// that is too long.
pub fn check_name(name: &[u8]) -> Result<(), Errno> {
    if name.is_empty() || name == b"." || name == b".." || name.contains(&b'/') || name.contains(&0)
    {
        return Err(Errno::EINVAL);
    }

    if name.len() > NAME_MAX {
        return Err(Errno::ENAMETOOLONG);
    }

    Ok(())
}

/// The permission check of POSIX: owner, group or other bits of the mode,
/// whichever class `cred` falls into, must grant everything in `mask`.
///
/// The superuser may read and write anything, and execute a file if any of
/// its execute bits is set. Searching a directory is executing it.
///
/// # Errors
///
/// [`Errno::EACCES`] if access is denied.
pub fn generic_permission(attr: &InodeAttr, cred: &Credentials, mask: Perm) -> Result<(), Errno> {
    let mode = attr.mode;

    if cred.uid == Credentials::ROOT.uid {
        let executable = mode.file_type() == FileType::Dir
            || mode.user().x()
            || mode.group().x()
            || mode.other().x();
        return match !mask.x() || executable {
            true => Ok(()),
            false => Err(Errno::EACCES),
        };
    }

    let granted = if cred.uid == attr.uid {
        mode.user()
    } else if cred.gid == attr.gid {
        mode.group()
    } else {
        mode.other()
    };

    match mask.into_bits() & !granted.into_bits() {
        0 => Ok(()),
        _ => Err(Errno::EACCES),
    }
}

/// Moves `pos` as `lseek` does, for a file of size `size`, and returns the
/// new position. A position past the end is fine: writing there leaves a
/// hole.
///
/// # Errors
///
/// [`Errno::EINVAL`] if the position would be negative or beyond
/// `i64::MAX`; `pos` is left as it is.
pub fn generic_llseek(pos: &mut u64, to: SeekFrom, size: Filesize) -> Result<u64, Errno> {
    let new = match to {
        SeekFrom::Start(offset) => offset as i128,
        SeekFrom::Current(offset) => *pos as i128 + offset as i128,
        SeekFrom::End(offset) => size.raw() as i128 + offset as i128,
    };

    if !(0..=i64::MAX as i128).contains(&new) {
        return Err(Errno::EINVAL);
    }

    *pos = new as u64;
    Ok(*pos)
}

// ============================================================================
// Filesystem types and instances
// ============================================================================

/// A kind of filesystem, such as ramfs or ext2: what `mount` is called on.
///
/// Mounting has no instance yet, so this is a trait of its own, without
/// `self`. It is usually implemented by a unit struct named after the
/// filesystem.
///
/// # Implementing
///
/// `mount` creates the filesystem's [`FileSystem`] instance, wraps it in a
/// [`SuperBlock`] ([`SuperBlock::try_new`]) and returns the root inode, which
/// holds the super block:
///
/// - In memory: start an inode number counter, create an empty root
///   directory, done.
/// - On a block device: read and check the on-disk super block, refuse
///   `RDONLY`-less mounts of what cannot be written (`EROFS`), read the root
///   inode through [`FileSystem::read_inode`].
pub trait FileSystemType {
    /// The name `mount` knows the filesystem by, e.g. `"ramfs"`.
    const NAME: &'static str;

    /// Mounts an instance of the filesystem from `source`, and returns its
    /// root directory. Dentry and [`Mount`] are added by the VFS.
    ///
    /// # Errors
    ///
    /// Typically [`Errno::EINVAL`] for a source that holds no such
    /// filesystem, [`Errno::EIO`] if it cannot be read, [`Errno::ENOMEM`].
    fn mount<T: FsToken>(
        source: MountSource,
        flags: MountFlags,
        token: T,
    ) -> FsResult<FsArc<Inode>, T>;
}

/// One mounted instance of a filesystem (Linux' `super_operations`).
///
/// Implemented by what the super block holds for the filesystem: allocation
/// state, the block device, an inode number counter.
///
/// Unmounting is done by the VFS: it refuses with `EBUSY` while the mount is
/// in use, then calls [`sync_fs`](Self::sync_fs), empties the dentry and
/// inode caches (calling [`evict`](Self::evict) for each inode), and finally
/// [`release`](Self::release). The root is held by the super block and needs
/// no operation.
pub trait FileSystem {
    /// The filesystem's private part of an inode, which implements the
    /// operations on it. Typically an enum: directories hold entries (or
    /// nothing, for a filesystem whose dentries are pinned), other files
    /// hold block maps (or nothing, if the page cache is the storage).
    type InodeData: InodeOps + AddressSpaceOps;

    /// Reads inode `ino` in, when the inode cache does not have it.
    ///
    /// Called by the VFS for an inode number that [`InodeOps::lookup`]
    /// returned, and by `mount` for the root. No lock of the inode cache is
    /// held, see [`SuperBlock::inode`].
    ///
    /// # Implementing
    ///
    /// - In memory: never called, as every inode stays cached while it
    ///   exists. Return [`Errno::EIO`].
    /// - On a block device: read the inode from the inode table and convert
    ///   it into [`InodeAttr`] and the private part (block map, inline
    ///   symlink target).
    fn read_inode<T: FsToken>(
        &self,
        sb: &FsArc<SuperBlock>,
        ino: InodeNumber,
        token: T,
    ) -> FsResult<(InodeAttr, Self::InodeData), T>;

    /// Writes the attributes of `inode` back, after they changed.
    ///
    /// The default does nothing, which suits a filesystem in memory: the
    /// inode in the cache is the inode. A filesystem on a block device
    /// writes the inode table entry.
    fn write_inode<T: FsToken>(&self, inode: &Inode, token: T) -> FsResult<(), T> {
        let _ = inode;
        TResult::Ok(((), token))
    }

    /// Whether an inode that only the inode cache still holds may be dropped
    /// from memory.
    ///
    /// The default allows it, which suits a filesystem that can read the
    /// inode in again. A filesystem in memory allows it only for an inode
    /// without links: anything else would lose the file.
    fn may_evict(&self, attr: &InodeAttr) -> bool {
        let _ = attr;
        true
    }

    /// Drops an inode from memory: frees its private part, and its storage
    /// if it has no links left.
    ///
    /// Called once the inode cache has given the inode up, after its folios
    /// were written back. The default frees the private part with
    /// [`InodeOps::release`]. A filesystem on a block device frees the
    /// inode's blocks and its inode table entry first if `attr.links` is
    /// zero: this is where an unlinked file that was still open finally
    /// goes.
    fn evict<T: FsToken>(
        &self,
        ino: InodeNumber,
        attr: &InodeAttr,
        data: Self::InodeData,
        token: T,
    ) -> T {
        let _ = (ino, attr);
        data.release(token)
    }

    /// Whether every positive dentry stays in the dentry cache until it is
    /// unlinked.
    ///
    /// `true` makes the dentry cache the directory tree of the filesystem,
    /// so that it keeps no directory entries of its own: then
    /// [`InodeOps::lookup`] finds nothing the cache does not already have,
    /// and `readdir` lists the cache. The default is `false`. A filesystem
    /// in memory returns `true`.
    fn pins_dentries(&self) -> bool {
        false
    }

    /// Reports usage, for `statfs`.
    ///
    /// The default refuses with [`Errno::ENOSYS`].
    fn statfs<T: FsToken>(&self, token: T) -> FsResult<StatFs, T> {
        TResult::Err((Errno::ENOSYS, token))
    }

    /// Writes everything the filesystem keeps back that is not part of an
    /// inode or a folio (allocation bitmaps, the on-disk super block), for
    /// `sync` and unmount. With `wait`, returns only once it is written.
    ///
    /// The default does nothing, which suits a filesystem in memory.
    fn sync_fs<T: FsToken>(&self, wait: bool, token: T) -> FsResult<(), T> {
        let _ = wait;
        TResult::Ok(((), token))
    }

    /// Frees the instance, after unmount, once every inode is gone.
    fn release<T: FsToken>(self, token: T) -> T
    where
        Self: Sized;
}

// ============================================================================
// Inodes
// ============================================================================

/// Operations on an inode (Linux' `inode_operations`), implemented by the
/// filesystem's private part of it ([`FileSystem::InodeData`]).
///
/// Every method gets both halves of the inode: `self`, the private part, and
/// the [`Inode`] around it. Before a call the VFS has checked:
///
/// - the file type: a directory operation is only called on a directory;
/// - every name with [`check_name`];
/// - the caller's permission ([`permission`](Self::permission));
/// - that the inodes of a link or rename are of the same filesystem
///   (`EXDEV` otherwise);
/// - for `unlink` and `rmdir`, that the victim is no directory or is one.
///
/// It holds the lock of every directory involved, and passes a
/// [`DirLocked`] for each, one only if two are the same.
///
/// # The namespace
///
/// A filesystem changes only its own state and the link counts. The dentry
/// cache is kept in step by the VFS: after `create`, the VFS makes the
/// negative dentry positive, after `unlink` it drops the name, after
/// `rename` it moves the dentry.
///
/// Link counts follow POSIX: a new directory has two links (its entry and
/// its own `.`), and adds one to its parent (its `..`); every other new
/// inode has one link.
///
/// # Defaults
///
/// The namespace operations refuse with [`Errno::EPERM`], and `lookup` and
/// `readdir` with [`Errno::ENOTDIR`], which suits a read-only filesystem and
/// whatever is no directory.
pub trait InodeOps {
    /// Looks `name` up in the directory `dir`, returning the number of the
    /// inode it names, or `None` if there is no such entry.
    ///
    /// Called when the dentry cache does not know the name. The VFS reads
    /// the inode through the inode cache, and caches the result either way:
    /// `None` becomes a negative dentry, so a second lookup of a missing name
    /// does not come here again.
    ///
    /// # Implementing
    ///
    /// - Dentries pinned: return `None`, as everything that exists is in the
    ///   dentry cache already.
    /// - On a block device: search the directory's blocks, through its
    ///   address space.
    fn lookup<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> FsResult<Option<InodeNumber>, T> {
        let _ = (dir, dir_locked, name);
        TResult::Err((Errno::ENOTDIR, token))
    }

    /// Creates a regular file `name` in `dir`, with the permissions of `mode`.
    ///
    /// # Implementing
    ///
    /// Allocate an inode number and the private part, create the inode with
    /// [`SuperBlock::add_inode`], add the entry to `dir` (unless dentries are
    /// pinned) and update the times of `dir`.
    ///
    /// # Errors
    ///
    /// Typically [`Errno::ENOSPC`] if no inode or block is left. The VFS has
    /// ruled out an existing entry.
    fn create<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        mode: Mode,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        let _ = (dir, dir_locked, name, mode);
        TResult::Err((Errno::EPERM, token))
    }

    /// Creates a directory `name` in `dir`.
    ///
    /// As [`create`](Self::create), and the new directory has two links and
    /// adds one to `dir`.
    fn mkdir<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        mode: Mode,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        let _ = (dir, dir_locked, name, mode);
        TResult::Err((Errno::EPERM, token))
    }

    /// Creates a special file `name` in `dir`: a character or block device
    /// `rdev`, a FIFO or a socket, as the file type of `mode` says.
    ///
    /// The filesystem only stores the inode; what opening it does is up to
    /// the driver or subsystem behind it.
    fn mknod<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        mode: Mode,
        rdev: Device,
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        let _ = (dir, dir_locked, name, mode, rdev);
        TResult::Err((Errno::EPERM, token))
    }

    /// Creates a symbolic link `name` in `dir`, pointing to `target`.
    ///
    /// `target` is a path, stored as it is; it need not exist.
    ///
    /// # Implementing
    ///
    /// Store the target in the page cache, as the contents of the link (it
    /// is read back with [`get_link`](Self::get_link) returning `None`), or,
    /// if it is short, in the inode itself ("fast" symlink).
    fn symlink<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        target: &[u8],
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        let _ = (dir, dir_locked, name, target);
        TResult::Err((Errno::EPERM, token))
    }

    /// Adds `name` in `dir` as another link to `inode`, which is no
    /// directory.
    ///
    /// # Implementing
    ///
    /// Add the entry, increase the link count of `inode`, update its status
    /// change time and the times of `dir`.
    fn link<T: FsToken>(
        &self,
        inode: &FsArc<Inode>,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> FsResult<(), T> {
        let _ = (inode, dir, dir_locked, name);
        TResult::Err((Errno::EPERM, token))
    }

    /// Removes the entry `name`, which names `victim`, no directory, from
    /// `dir`.
    ///
    /// # Implementing
    ///
    /// Remove the entry and decrease the link count of `victim`. Do not free
    /// it: it may still be open. It goes with [`FileSystem::evict`], once the
    /// last handle is gone.
    fn unlink<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        victim: &Inode,
        token: T,
    ) -> FsResult<(), T> {
        let _ = (dir, dir_locked, name, victim);
        TResult::Err((Errno::EPERM, token))
    }

    /// Removes the entry `name`, which names the directory `victim`, from
    /// `dir`.
    ///
    /// The VFS holds the locks of both, so nothing is added to `victim`
    /// meanwhile. As it has to look `victim` up before it can lock the two
    /// together, it checks under the locks that `name` still names it, and
    /// starts over if not. The two are never the same directory.
    ///
    /// # Implementing
    ///
    /// Check that `victim` is empty, remove the entry, drop the links of
    /// `victim` to zero and the one it gave `dir`. With dentries pinned, the
    /// VFS has checked that it is empty.
    ///
    /// # Errors
    ///
    /// [`Errno::ENOTEMPTY`] if `victim` has entries.
    fn rmdir<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        victim: &Inode,
        victim_locked: &mut DirLocked<'_>,
        token: T,
    ) -> FsResult<(), T> {
        let _ = (dir, dir_locked, name, victim, victim_locked);
        TResult::Err((Errno::EPERM, token))
    }

    /// Moves the entry `old_name` of `old_dir` to `new_name` in `new_dir`.
    ///
    /// `self` is the part of `old_dir`. Both directories are locked by the
    /// VFS, and the VFS has made sure a directory is not moved into itself.
    /// Without flags an existing target is replaced (a directory only by an
    /// empty one); see [`RenameFlags`].
    ///
    /// `new_locked` is `None` for a rename within one directory: `old_dir` and
    /// `new_dir` are the same then, and `old_locked` serves both names.
    ///
    /// # Implementing
    ///
    /// Move the entry. If a directory moves to another parent, update its
    /// `..` and move one link from `old_dir` to `new_dir`. A replaced target
    /// loses its link, as with [`unlink`](Self::unlink).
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
        let _ = (
            old_dir, old_locked, old_name, new_dir, new_locked, new_name, flags,
        );
        TResult::Err((Errno::EPERM, token))
    }

    /// Hands the entries of `dir` to `emit`, starting at `cookie`, until
    /// `emit` returns `false` or there are no more. Returns the cookie to
    /// continue at.
    ///
    /// A cookie is opaque to the VFS, and must stay valid while entries are
    /// added or removed. `.` and `..` are added by the VFS. `emit` is called
    /// with the directory locked, so it must not call into the filesystem.
    ///
    /// # Implementing
    ///
    /// - Dentries pinned: never called, the VFS lists the dentry cache.
    /// - On a block device: walk the directory's blocks; the byte offset of
    ///   an entry makes a good cookie.
    fn readdir<T: FsToken>(
        &self,
        dir: &Inode,
        dir_locked: &DirLocked<'_>,
        cookie: u64,
        emit: &mut dyn FnMut(DirEntry<'_>) -> bool,
        token: T,
    ) -> FsResult<u64, T> {
        let _ = (dir, dir_locked, cookie, emit);
        TResult::Err((Errno::ENOTDIR, token))
    }

    /// Checks whether `cred` may access `inode`, whose attributes are
    /// `attr`, as `mask` says: read, write or execute (search, for a
    /// directory).
    ///
    /// The default is [`generic_permission`], which is what nearly every
    /// filesystem wants. A network filesystem, or one with access control
    /// lists, overrides it.
    fn permission<T: FsToken>(
        &self,
        inode: &Inode,
        attr: &InodeAttr,
        cred: &Credentials,
        mask: Perm,
        token: T,
    ) -> FsResult<(), T> {
        let _ = inode;
        TResult::from_parts(generic_permission(attr, cred, mask), token)
    }

    /// Stores a change of attributes, for `chmod`, `chown`, `truncate` and
    /// `utimes`.
    ///
    /// Called before the VFS applies the change to its copy of the
    /// attributes ([`AttrChange::apply`]), so the filesystem can refuse it.
    /// For a change of size, the VFS holds the writers' lock of the inode,
    /// and drops the cached folios past the new size afterwards.
    ///
    /// The default accepts every change and stores nothing, which suits a
    /// filesystem in memory. A filesystem on a block device frees the blocks
    /// past a smaller size here, and marks the inode for
    /// [`FileSystem::write_inode`].
    fn setattr<T: MappingToken>(
        &self,
        inode: &Inode,
        change: &AttrChange,
        token: T,
    ) -> FsResult<(), T> {
        let _ = (inode, change);
        TResult::Ok(((), token))
    }

    /// Reads the target of the symbolic link `inode` into `buf`, returning
    /// its length, or `None` if the target is the contents of the link.
    ///
    /// The default returns `None`: the VFS then reads the target from the
    /// page cache, as from a regular file. A filesystem that keeps short
    /// targets in the inode ("fast" symlinks) copies them here.
    fn get_link<T: FsToken>(
        &self,
        inode: &Inode,
        buf: &mut [u8],
        token: T,
    ) -> FsResult<Option<usize>, T> {
        let _ = (inode, buf);
        TResult::Ok((None, token))
    }

    /// Frees the private part, when the inode is dropped from memory.
    ///
    /// Frees memory only: storage is freed by [`FileSystem::evict`].
    fn release<T: FsToken>(self, token: T) -> T
    where
        Self: Sized;
}

// ============================================================================
// Page cache
// ============================================================================

/// How the folios of an inode get from and to its storage (Linux'
/// `address_space_operations`), implemented by the filesystem's private part
/// of the inode.
///
/// These operations work on folios, not on files: there is no position and no
/// [`File`], as write-back, `mmap` and read-ahead move folios that nobody has
/// opened. Reading, writing and truncating files is generic and done by the
/// VFS on top of them; an operation only moves one folio.
///
/// A folio has one or more pages, and says itself which ones they are, see
/// [`Folio::range`]. Its size is chosen by the VFS, so a filesystem has to
/// handle every [`FolioOrder`].
///
/// Every method that gets a [`Folio`] runs with it locked, and may call into a
/// driver. The state of a folio (up to date, dirty, under write-back) is kept
/// by the VFS.
pub trait AddressSpaceOps {
    /// Fills `folio` of `inode` from storage. It is all zeros when this is
    /// called, unless an earlier call for it has failed halfway.
    ///
    /// # Implementing
    ///
    /// - In memory: nothing to do, what was never written is zeros.
    /// - On a block device: map each page to its blocks and read them, with one
    ///   request for blocks that follow each other. Leave a hole (no block) as
    ///   zeros.
    fn read_folio<T: FolioToken>(
        &self,
        inode: &Inode,
        folio: &mut Folio,
        token: T,
    ) -> FsResult<(), T>;

    /// Starts reading the pages `range` of `inode` ahead, as the VFS expects
    /// them to be read soon.
    ///
    /// The default does nothing, and the folios are read one by one with
    /// [`read_folio`](Self::read_folio) when they are needed. A filesystem
    /// on a block device issues one request for the blocks of all of them.
    fn readahead<T: FolioToken>(&self, inode: &Inode, range: Range<u64>, token: T) -> T {
        let _ = (inode, range);
        token
    }

    /// Prepares writing the bytes `range` of `folio`, counted from its start.
    ///
    /// The VFS has read the folio already if only part of it is overwritten,
    /// so it holds the current contents.
    ///
    /// The default does nothing. A filesystem on a block device allocates
    /// the blocks the range lies in, so that write-back cannot run out of
    /// space later.
    ///
    /// # Errors
    ///
    /// Typically [`Errno::ENOSPC`].
    fn write_begin<T: FolioToken>(
        &self,
        inode: &Inode,
        range: Range<usize>,
        folio: &mut Folio,
        token: T,
    ) -> FsResult<(), T> {
        let _ = (inode, range, folio);
        TResult::Ok(((), token))
    }

    /// Finishes writing the bytes `range` of `folio`, which were copied into
    /// it.
    ///
    /// The default does nothing; the VFS marks the folio up to date and,
    /// see [`dirty_folio`](Self::dirty_folio), dirty. A journaling
    /// filesystem records the change here.
    fn write_end<T: FolioToken>(
        &self,
        inode: &Inode,
        range: Range<usize>,
        folio: &mut Folio,
        token: T,
    ) -> FsResult<(), T> {
        let _ = (inode, range, folio);
        TResult::Ok(((), token))
    }

    /// Whether `folio` of `inode`, just written, has to be written back to
    /// storage.
    ///
    /// The default is `true`. A filesystem in memory returns `false`: the
    /// page cache is its storage, so its folios are never dirty and
    /// [`write_folio`](Self::write_folio) is never called.
    fn dirty_folio(&self, inode: &Inode, folio: &Folio) -> bool {
        let _ = (inode, folio);
        true
    }

    /// Writes the dirty `folio` of `inode` back to storage.
    ///
    /// Called by write-back: `fsync`, `sync`, unmount, and before an inode
    /// or folio is dropped from memory. No default: a filesystem that loses
    /// writes silently is worse than one that does not compile.
    ///
    /// # Implementing
    ///
    /// - In memory: nothing to do (and never called, see
    ///   [`dirty_folio`](Self::dirty_folio)).
    /// - On a block device: write the blocks the folio maps to. Only the part
    ///   before the end of the file matters.
    fn write_folio<T: FolioToken>(&self, inode: &Inode, folio: &Folio, token: T)
    -> FsResult<(), T>;

    /// `folio` of `inode` is dropped by a truncate, from its byte `from` on
    /// (zero: the whole folio).
    ///
    /// The default does nothing. A filesystem that keeps state per folio (a
    /// journal entry, a buffer for each block) drops it here.
    fn invalidate_folio<T: FolioToken>(
        &self,
        inode: &Inode,
        folio: &Folio,
        from: usize,
        token: T,
    ) -> T {
        let _ = (inode, folio, from);
        token
    }

    /// Whether the clean `folio` of `inode` may be dropped from memory to make
    /// room.
    ///
    /// The default is `true`, as a clean folio can be read again. A
    /// filesystem in memory returns `false`: the folio is its only copy.
    fn release_folio(&self, inode: &Inode, folio: &Folio) -> bool {
        let _ = (inode, folio);
        true
    }
}

// ============================================================================
// Dispatch
// ============================================================================

/// Builds [`FsKind`] and [`InodeKind`] from the list of filesystems, and
/// forwards every operation to the variant's own implementation.
///
/// Every method of [`FileSystem`], [`InodeOps`] and [`AddressSpaceOps`] has to
/// be forwarded here, those with a default, too: one that is missing would
/// silently run the default instead of what the filesystem implements.
macro_rules! filesystems {
    ($($name:ident($fs:ty) => $as_name:ident),* $(,)?) => {
        /// The instance of a mounted filesystem, one variant per filesystem.
        pub enum FsKind {
            $(
                #[allow(missing_docs)]
                $name($fs),
            )*
        }

        /// The filesystem's private part of an inode, one variant per
        /// filesystem.
        pub enum InodeKind {
            $(
                #[allow(missing_docs)]
                $name(<$fs as FileSystem>::InodeData),
            )*
        }

        #[allow(unreachable_patterns)]
        impl FsKind {
            $(
                /// The instance, if it is of this filesystem.
                pub fn $as_name(&self) -> Option<&$fs> {
                    match self {
                        Self::$name(inner) => Some(inner),
                        _ => None,
                    }
                }
            )*
        }

        #[allow(unreachable_patterns)]
        impl InodeKind {
            $(
                /// The private part, if the inode belongs to this filesystem.
                pub fn $as_name(&self) -> Option<&<$fs as FileSystem>::InodeData> {
                    match self {
                        Self::$name(inner) => Some(inner),
                        _ => None,
                    }
                }
            )*
        }

        // Without any filesystem the enums are empty, and nothing is used.
        #[allow(unused_variables, unreachable_code, unreachable_patterns)]
        impl FileSystem for FsKind {
            type InodeData = InodeKind;

            fn read_inode<T: FsToken>(
                &self,
                sb: &FsArc<SuperBlock>,
                ino: InodeNumber,
                token: T,
            ) -> FsResult<(InodeAttr, InodeKind), T> {
                match *self {
                    $(Self::$name(ref inner) => inner
                        .read_inode(sb, ino, token)
                        .map(|(attr, data)| (attr, InodeKind::$name(data))),)*
                }
            }

            fn evict<T: FsToken>(
                &self,
                ino: InodeNumber,
                attr: &InodeAttr,
                data: InodeKind,
                token: T,
            ) -> T {
                match (self, data) {
                    $((Self::$name(inner), InodeKind::$name(data)) => {
                        inner.evict(ino, attr, data, token)
                    })*
                    _ => panic!("Inode {} evicted by a foreign filesystem", ino),
                }
            }

            fn write_inode<T: FsToken>(
                &self,
                inode: &Inode,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.write_inode(inode, token),)*
                }
            }

            fn may_evict(&self, attr: &InodeAttr) -> bool {
                match *self {
                    $(Self::$name(ref inner) => inner.may_evict(attr),)*
                }
            }

            fn pins_dentries(&self) -> bool {
                match *self {
                    $(Self::$name(ref inner) => inner.pins_dentries(),)*
                }
            }

            fn statfs<T: FsToken>(&self, token: T) -> FsResult<StatFs, T> {
                match *self {
                    $(Self::$name(ref inner) => inner.statfs(token),)*
                }
            }

            fn sync_fs<T: FsToken>(&self, wait: bool, token: T) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.sync_fs(wait, token),)*
                }
            }

            fn release<T: FsToken>(self, token: T) -> T {
                match self {
                    $(Self::$name(inner) => inner.release(token),)*
                }
            }
        }

        #[allow(unused_variables, unreachable_code)]
        impl InodeOps for InodeKind {
            fn lookup<T: FsToken>(
                &self,
                dir: &Inode,
                dir_locked: &DirLocked<'_>,
                name: &[u8],
                token: T,
            ) -> FsResult<Option<InodeNumber>, T> {
                match *self {
                    $(Self::$name(ref inner) => inner.lookup(dir, dir_locked, name, token),)*
                }
            }

            fn create<T: FsToken>(
                &self,
                dir: &Inode,
                dir_locked: &mut DirLocked<'_>,
                name: &[u8],
                mode: Mode,
                token: T,
            ) -> FsResult<FsArc<Inode>, T> {
                match *self {
                    $(Self::$name(ref inner) => inner.create(dir, dir_locked, name, mode, token),)*
                }
            }

            fn mkdir<T: FsToken>(
                &self,
                dir: &Inode,
                dir_locked: &mut DirLocked<'_>,
                name: &[u8],
                mode: Mode,
                token: T,
            ) -> FsResult<FsArc<Inode>, T> {
                match *self {
                    $(Self::$name(ref inner) => inner.mkdir(dir, dir_locked, name, mode, token),)*
                }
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
                match *self {
                    $(Self::$name(ref inner) => inner.mknod(
                        dir, dir_locked, name, mode, rdev, token,
                    ),)*
                }
            }

            fn symlink<T: FsToken>(
                &self,
                dir: &Inode,
                dir_locked: &mut DirLocked<'_>,
                name: &[u8],
                target: &[u8],
                token: T,
            ) -> FsResult<FsArc<Inode>, T> {
                match *self {
                    $(Self::$name(ref inner) => inner.symlink(
                        dir, dir_locked, name, target, token,
                    ),)*
                }
            }

            fn link<T: FsToken>(
                &self,
                inode: &FsArc<Inode>,
                dir: &Inode,
                dir_locked: &mut DirLocked<'_>,
                name: &[u8],
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.link(inode, dir, dir_locked, name, token),)*
                }
            }

            fn unlink<T: FsToken>(
                &self,
                dir: &Inode,
                dir_locked: &mut DirLocked<'_>,
                name: &[u8],
                victim: &Inode,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.unlink(
                        dir, dir_locked, name, victim, token,
                    ),)*
                }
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
                match *self {
                    $(Self::$name(ref inner) => inner.rmdir(
                        dir, dir_locked, name, victim, victim_locked, token,
                    ),)*
                }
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
                match *self {
                    $(Self::$name(ref inner) => inner.rename(
                        old_dir, old_locked, old_name, new_dir, new_locked, new_name, flags, token,
                    ),)*
                }
            }

            fn readdir<T: FsToken>(
                &self,
                dir: &Inode,
                dir_locked: &DirLocked<'_>,
                cookie: u64,
                emit: &mut dyn FnMut(DirEntry<'_>) -> bool,
                token: T,
            ) -> FsResult<u64, T> {
                match *self {
                    $(Self::$name(ref inner) => inner.readdir(
                        dir, dir_locked, cookie, emit, token,
                    ),)*
                }
            }

            fn permission<T: FsToken>(
                &self,
                inode: &Inode,
                attr: &InodeAttr,
                cred: &Credentials,
                mask: Perm,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.permission(inode, attr, cred, mask, token),)*
                }
            }

            fn setattr<T: MappingToken>(
                &self,
                inode: &Inode,
                change: &AttrChange,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.setattr(inode, change, token),)*
                }
            }

            fn get_link<T: FsToken>(
                &self,
                inode: &Inode,
                buf: &mut [u8],
                token: T,
            ) -> FsResult<Option<usize>, T> {
                match *self {
                    $(Self::$name(ref inner) => inner.get_link(inode, buf, token),)*
                }
            }

            fn release<T: FsToken>(self, token: T) -> T {
                match self {
                    $(Self::$name(inner) => inner.release(token),)*
                }
            }
        }

        #[allow(unused_variables, unreachable_code)]
        impl AddressSpaceOps for InodeKind {
            fn read_folio<T: FolioToken>(
                &self,
                inode: &Inode,
                folio: &mut Folio,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.read_folio(inode, folio, token),)*
                }
            }

            fn readahead<T: FolioToken>(
                &self,
                inode: &Inode,
                range: Range<u64>,
                token: T,
            ) -> T {
                match *self {
                    $(Self::$name(ref inner) => inner.readahead(inode, range, token),)*
                }
            }

            fn write_begin<T: FolioToken>(
                &self,
                inode: &Inode,
                range: Range<usize>,
                folio: &mut Folio,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.write_begin(
                        inode, range, folio, token,
                    ),)*
                }
            }

            fn write_end<T: FolioToken>(
                &self,
                inode: &Inode,
                range: Range<usize>,
                folio: &mut Folio,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.write_end(
                        inode, range, folio, token,
                    ),)*
                }
            }

            fn dirty_folio(&self, inode: &Inode, folio: &Folio) -> bool {
                match *self {
                    $(Self::$name(ref inner) => inner.dirty_folio(inode, folio),)*
                }
            }

            fn write_folio<T: FolioToken>(
                &self,
                inode: &Inode,
                folio: &Folio,
                token: T,
            ) -> FsResult<(), T> {
                match *self {
                    $(Self::$name(ref inner) => inner.write_folio(inode, folio, token),)*
                }
            }

            fn invalidate_folio<T: FolioToken>(
                &self,
                inode: &Inode,
                folio: &Folio,
                from: usize,
                token: T,
            ) -> T {
                match *self {
                    $(Self::$name(ref inner) => inner.invalidate_folio(inode, folio, from, token),)*
                }
            }

            fn release_folio(&self, inode: &Inode, folio: &Folio) -> bool {
                match *self {
                    $(Self::$name(ref inner) => inner.release_folio(inode, folio),)*
                }
            }
        }
    };
}

// Every filesystem of the kernel, as `Variant(Instance) => accessor`, where
// `Instance` implements `FileSystem`.
filesystems! {
    Ramfs(ramfs::Ramfs) => as_ramfs,
}

// ============================================================================
// Open files
// ============================================================================

/// Operations on an open file (Linux' `file_operations`).
///
/// Chosen when a file is opened, by its file type, not by its filesystem:
///
/// - regular files and directories: the generic implementation of the VFS,
///   which reads and writes through the page cache ([`AddressSpaceOps`]) and
///   lists directories through [`InodeOps::readdir`] or the dentry cache;
/// - character and block devices: the driver's;
/// - pipes and sockets: their subsystem's.
///
/// A filesystem implements none of them. `self` is whatever serves the file,
/// a unit struct for the generic implementation, a driver handle for a
/// device.
///
/// # Position
///
/// A [`File`] is shared between file descriptors, and with it its position.
/// The VFS locks the position and passes it as `pos`; an operation moves it
/// past what it read or wrote. `pread` and `pwrite` pass a position of their
/// own and leave the file's alone, so the same operation serves both.
///
/// # Buffers
///
/// Buffers are slices for now. Once system calls come, they will be slices
/// of user memory, which may fault, and get a type of their own.
///
/// # Later
///
/// - `poll(&self, file, &mut PollTable) -> FsResult<PollMask>`: which events
///   are ready, and register for those that are not.
/// - `ioctl(&self, file, cmd: u32, arg: usize) -> FsResult<usize>`:
///   requests specific to the device; default [`Errno::ENOTTY`].
/// - `mmap(&self, file, &mut Vma) -> FsResult<()>`: maps the file; the
///   generic one maps pages of the page cache.
/// - `lock(&self, file, cmd, &mut FileLock) -> FsResult<()>`: `fcntl` and
///   `flock` locks.
/// - `fadvise(&self, file, range, advice) -> FsResult<()>`: hints on access
///   patterns; default ignores them.
pub trait FileOps {
    /// Called when `inode` has been opened as `file`, after the VFS
    /// resolved the path, checked permissions and handled `CREAT` and
    /// `TRUNC`.
    ///
    /// The default does nothing. A driver sets up state for this open here,
    /// or refuses: [`Errno::EBUSY`] for a device that can be opened once.
    fn open<T: VfsToken>(&self, inode: &Inode, file: &mut File, token: T) -> FsResult<(), T> {
        let _ = (inode, file);
        TResult::Ok(((), token))
    }

    /// Called when the last handle on `file` is given up, before the VFS
    /// frees it.
    ///
    /// Cannot fail: there is nobody left to report to. The default does
    /// nothing. A driver frees the state set up by [`open`](Self::open).
    fn release<T: VfsToken>(&self, file: &File, token: T) -> T {
        let _ = file;
        token
    }

    /// Moves the position, for `lseek`, and returns the new one.
    ///
    /// The default refuses with [`Errno::ESPIPE`], which suits pipes and
    /// most devices. The generic implementation for regular files is
    /// [`generic_llseek`] with the size of the file; for directories, it
    /// only allows going back to the start, as positions are cookies.
    fn llseek<T: VfsToken>(
        &self,
        file: &File,
        pos: &mut u64,
        to: SeekFrom,
        token: T,
    ) -> FsResult<u64, T> {
        let _ = (file, pos, to);
        TResult::Err((Errno::ESPIPE, token))
    }

    /// Reads from `pos` into `buf`, returning how many bytes were read, and
    /// moves `pos` past them. Zero means the end of the file.
    ///
    /// The VFS has checked that the file is open for reading. The default
    /// refuses with [`Errno::EINVAL`]. The generic implementation copies from
    /// the page cache, reading missing folios with
    /// [`AddressSpaceOps::read_folio`]. A driver copies what the device has;
    /// with `NONBLOCK` it fails rather than wait for more (`EAGAIN`, once
    /// that errno exists).
    fn read<T: VfsToken>(
        &self,
        file: &File,
        pos: &mut u64,
        buf: &mut [u8],
        token: T,
    ) -> FsResult<usize, T> {
        let _ = (file, pos, buf);
        TResult::Err((Errno::EINVAL, token))
    }

    /// Writes `buf` at `pos`, returning how many bytes were written, and
    /// moves `pos` past them.
    ///
    /// The VFS has checked that the file is open for writing. With `APPEND`,
    /// the generic implementation writes at the end of the file, under the
    /// inode's lock, so that appends of several writers do not overlap. The
    /// default refuses with [`Errno::EINVAL`].
    fn write<T: VfsToken>(
        &self,
        file: &File,
        pos: &mut u64,
        buf: &[u8],
        token: T,
    ) -> FsResult<usize, T> {
        let _ = (file, pos, buf);
        TResult::Err((Errno::EINVAL, token))
    }

    /// Hands directory entries to `emit` from `pos` on, for `getdents`, and
    /// moves `pos` past them.
    ///
    /// `pos` is a cookie, see [`InodeOps::readdir`]. The default refuses with
    /// [`Errno::ENOTDIR`]. The generic implementation for directories emits
    /// `.` and `..` itself, then the filesystem's entries or, with pinned
    /// dentries, the dentry cache.
    fn iterate<T: VfsToken>(
        &self,
        file: &File,
        pos: &mut u64,
        emit: &mut dyn FnMut(DirEntry<'_>) -> bool,
        token: T,
    ) -> FsResult<(), T> {
        let _ = (file, pos, emit);
        TResult::Err((Errno::ENOTDIR, token))
    }

    /// Writes the file back to storage, for `fsync` (`datasync`: the data
    /// and only what is needed to read it back, for `fdatasync`).
    ///
    /// The default does nothing, which suits whatever has no storage. The
    /// generic implementation writes the dirty folios back with
    /// [`AddressSpaceOps::write_folio`] and, unless `datasync`, the inode with
    /// [`FileSystem::write_inode`].
    fn fsync<T: VfsToken>(&self, file: &File, datasync: bool, token: T) -> FsResult<(), T> {
        let _ = (file, datasync);
        TResult::Ok(((), token))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::inode::LinkCount;
    use crate::kernel::locking::{EpilogueLevel, RootToken};

    fn attr(mode: u16, uid: u32, gid: u32) -> InodeAttr {
        InodeAttr {
            mode: Mode::from_bits(mode),
            uid: UID::new(uid),
            gid: GID::new(gid),
            links: LinkCount::new(1),
            mtime: Time::seconds(0),
            ctime: Time::seconds(0),
            size: Filesize::new(0),
            rdev: Device::new(),
        }
    }

    fn cred(uid: u32, gid: u32) -> Credentials {
        Credentials {
            uid: UID::new(uid),
            gid: GID::new(gid),
        }
    }

    const R: Perm = Perm::new().with_r(true);
    const W: Perm = Perm::new().with_w(true);
    const X: Perm = Perm::new().with_x(true);
    const RW: Perm = Perm::new().with_r(true).with_w(true);

    #[test]
    fn permission_picks_the_class() {
        // rw- r-- ---
        let file = attr(0o100640, 1000, 100);

        assert_eq!(generic_permission(&file, &cred(1000, 1), RW), Ok(()));
        assert_eq!(
            generic_permission(&file, &cred(1000, 1), X),
            Err(Errno::EACCES)
        );
        assert_eq!(generic_permission(&file, &cred(2000, 100), R), Ok(()));
        assert_eq!(
            generic_permission(&file, &cred(2000, 100), W),
            Err(Errno::EACCES)
        );
        assert_eq!(
            generic_permission(&file, &cred(2000, 200), R),
            Err(Errno::EACCES)
        );
        // The owner class wins, even where the group class would grant more.
        let odd = attr(0o100070, 1000, 100);
        assert_eq!(
            generic_permission(&odd, &cred(1000, 100), R),
            Err(Errno::EACCES)
        );
    }

    #[test]
    fn permission_of_root() {
        let file = attr(0o100000, 1000, 100);
        assert_eq!(generic_permission(&file, &Credentials::ROOT, RW), Ok(()));
        assert_eq!(
            generic_permission(&file, &Credentials::ROOT, X),
            Err(Errno::EACCES)
        );

        let script = attr(0o100001, 1000, 100);
        assert_eq!(generic_permission(&script, &Credentials::ROOT, X), Ok(()));

        let dir = attr(0o040000, 1000, 100);
        assert_eq!(generic_permission(&dir, &Credentials::ROOT, X), Ok(()));
    }

    #[test]
    fn llseek() {
        let size = Filesize::new(10);
        let mut pos = 5;
        assert_eq!(generic_llseek(&mut pos, SeekFrom::Current(-3), size), Ok(2));
        assert_eq!(generic_llseek(&mut pos, SeekFrom::End(-1), size), Ok(9));
        assert_eq!(generic_llseek(&mut pos, SeekFrom::End(5), size), Ok(15));
        assert_eq!(generic_llseek(&mut pos, SeekFrom::Start(3), size), Ok(3));

        assert_eq!(
            generic_llseek(&mut pos, SeekFrom::Current(-4), size),
            Err(Errno::EINVAL)
        );
        assert_eq!(pos, 3);
        assert_eq!(
            generic_llseek(&mut pos, SeekFrom::Start(u64::MAX), size),
            Err(Errno::EINVAL)
        );
        assert_eq!(pos, 3);
    }

    #[test]
    fn names() {
        for name in [&b""[..], b".", b"..", b"a/b", b"a\0b"] {
            assert_eq!(check_name(name), Err(Errno::EINVAL), "{name:?}");
        }
        assert_eq!(check_name(&[b'x'; NAME_MAX]), Ok(()));
        assert_eq!(check_name(&[b'x'; NAME_MAX + 1]), Err(Errno::ENAMETOOLONG));
        assert_eq!(check_name(b"..."), Ok(()));
    }

    #[test]
    fn open_flags() {
        let flags = OpenFlags::from_bits(0o1101).unwrap();
        assert_eq!(
            flags,
            OpenFlags::WRONLY | OpenFlags::CREAT | OpenFlags::TRUNC
        );
        assert_eq!(flags.access_mode(), AccessMode::WriteOnly);
        assert!(flags.contains(OpenFlags::CREAT | OpenFlags::TRUNC));
        assert!(!flags.contains(OpenFlags::APPEND));
        assert!(!flags.access_mode().can_read());

        assert_eq!(OpenFlags::from_bits(0o3), Err(Errno::EINVAL));
        assert_eq!(OpenFlags::from_bits(0o10), Err(Errno::EINVAL));
        assert_eq!(OpenFlags::RDONLY.access_mode(), AccessMode::ReadOnly);
    }

    #[test]
    fn rename_flags() {
        assert_eq!(RenameFlags::from_bits(1), Ok(RenameFlags::NOREPLACE));
        assert_eq!(RenameFlags::from_bits(3), Err(Errno::EINVAL));
        assert!(
            RenameFlags::from_bits(2)
                .unwrap()
                .contains(RenameFlags::EXCHANGE)
        );
    }

    #[test]
    fn attr_change_keeps_the_file_type() {
        let mut dir = attr(0o040755, 1000, 100);
        let change = AttrChange {
            mode: Some(Mode::from_bits(0o100700)),
            uid: Some(UID::new(0)),
            ..AttrChange::default()
        };
        change.apply(&mut dir, Time::seconds(7));

        assert_eq!(dir.mode.into_bits(), 0o040700);
        assert_eq!(dir.uid, UID::new(0));
        assert_eq!(dir.gid, GID::new(100));
        assert_eq!(dir.ctime, Time::seconds(7));
    }

    #[test]
    fn folio_is_zeroed_and_released() {
        let (level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });

        let range = FolioRange::containing(3, FolioOrder::SINGLE);
        let (mut folio, token) = Folio::try_new_zeroed(range, token).unwrap();
        assert_eq!(folio.bytes().len(), PAGE_SIZE);
        assert_eq!(folio.pos(), 3 * PAGE_SIZE as u64);
        assert!(folio.bytes().iter().all(|&byte| byte == 0));
        assert_eq!(folio.bytes().as_ptr() as usize % PAGE_SIZE, 0);
        folio.bytes_mut()[PAGE_SIZE - 1] = 1;
        assert_eq!(folio.bytes()[PAGE_SIZE - 1], 1);

        let token = folio.release(token);
        level.leave(token);
    }

    #[test]
    fn folio_of_several_pages() {
        let (level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });

        // Page 6 lies in the folio of the pages 4 to 7.
        let order = FolioOrder::new(2).unwrap();
        let range = FolioRange::containing(6, order);
        let (mut folio, token) = Folio::try_new_zeroed(range, token).unwrap();

        assert_eq!(folio.range().start(), 4);
        assert_eq!(folio.pos(), 4 * PAGE_SIZE as u64);
        assert_eq!(folio.bytes().len(), 4 * PAGE_SIZE);
        assert_eq!(folio.bytes().as_ptr() as usize % (4 * PAGE_SIZE), 0);
        assert!(folio.bytes().iter().all(|&byte| byte == 0));
        folio.bytes_mut()[4 * PAGE_SIZE - 1] = 1;
        assert_eq!(folio.bytes()[4 * PAGE_SIZE - 1], 1);

        let token = folio.release(token);
        level.leave(token);
    }

    #[test]
    fn folio_order_limits() {
        let max = FolioOrder::MAX.0;

        assert_eq!(FolioOrder::new(0), Some(FolioOrder::SINGLE));
        assert_eq!(FolioOrder::new(max), Some(FolioOrder::MAX));
        assert_eq!(FolioOrder::new(max + 1), None);
        assert_eq!(FolioOrder::SINGLE.smaller(), None);
        assert_eq!(FolioOrder::MAX.smaller(), FolioOrder::new(max - 1));

        let huge = Paging::<PageFrames>::page_size(PageSize::Huge);
        assert_eq!(Some(FolioOrder::MAX.size()), huge);
    }

    /// The search of the page cache: which folio holds a page.
    #[test]
    fn folio_range_finds_a_page() {
        let (level, mut token) = EpilogueLevel::enter(unsafe { RootToken::forge() });

        // Page 0, a gap, the pages 4 to 7, and page 8.
        let mut map = BTreeMap::new_in(FS_ALLOC);
        for (index, order) in [(8, 0), (0, 0), (5, 2)] {
            let range = FolioRange::containing(index, FolioOrder::new(order).unwrap());
            (_, token) = map.try_insert(range, (), token).unwrap();
        }

        let find = |index: u64| {
            map.find(|range: &FolioRange| range.locate(index))
                .map(|(range, _)| range.start())
        };
        assert_eq!(find(0), Some(0));
        assert_eq!(find(1), None);
        assert_eq!(find(3), None);
        assert_eq!(find(4), Some(4));
        assert_eq!(find(7), Some(4));
        assert_eq!(find(8), Some(8));
        assert_eq!(find(9), None);

        let token = map.clear(token);
        level.leave(token);
    }
}
