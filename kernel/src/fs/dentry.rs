//! The dentry cache: which name in which directory is which inode.
//!
//! Every directory's [`Dentry`] holds its children by name. For a filesystem
//! that pins its dentries ([`FileSystem::pins_dentries`]), such as ramfs, the
//! cache is the directory tree itself.
//!
//! # Locking
//!
//! - Whoever *changes* the children of a directory holds the directory's
//!   lock, proven by a [`DirLocked`], so that check and change are one step.
//! - The dentry's own lock only protects its fields, and is held for a few
//!   instructions: a lookup of a cached name needs no more than that, and does
//!   not wait for an operation that waits for a device.
//! - Never two dentries at once: clone a handle on the next one, let go of the
//!   first, and lock the next.
//!
//! [`FileSystem::pins_dentries`]: super::FileSystem::pins_dentries

// TODO: remove once the functions below are implemented.
#![allow(unused_variables, dead_code)]

use core::{borrow::Borrow, ptr};

use crate::{
    fs::{
        DentryToken, DirLocked, FS_ALLOC, FsAlloc, FsArc, FsResult, FsToken, Inode, InodeOps,
        SuperBlock, VfsToken, inode::FileType,
    },
    kernel::{btreemap::BTreeMap, locking::mutex::DentryMutex, tresult::TResult, vec::Vec},
    user::errno::Errno,
};

/// The name of a directory entry: bytes that passed
/// [`check_name`](super::check_name). Empty only for a root.
///
/// Compares as its bytes, so a map with `Name` keys is searched with a
/// `&[u8]`.
#[derive(Debug)]
pub struct Name(Vec<u8, FsAlloc>);

impl Name {
    /// Copies `name`.
    ///
    /// # Errors
    ///
    /// [`Errno::ENOMEM`].
    pub fn try_new<T: DentryToken>(name: &[u8], token: T) -> FsResult<Self, T> {
        let (mut buffer, token) = Vec::try_with_capacity_in(name.len(), FS_ALLOC, token)?;
        let (_, token) = buffer.try_extend_from_slice(name, token)?;
        TResult::Ok((Name(buffer), token))
    }

    /// The bytes.
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_slice()
    }

    /// Frees the name.
    pub fn release<T: DentryToken>(self, token: T) -> T {
        let Name(mut buffer) = self;
        buffer.clear(token)
    }
}

impl Borrow<[u8]> for Name {
    fn borrow(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl PartialEq for Name {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for Name {}

impl PartialOrd for Name {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Name {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

/// A name in a directory, cached.
///
/// *Positive* if it names an [`Inode`], *negative* if it caches that the name
/// does not exist. Dentries are what `..`, `getcwd` and mount points are built
/// on. Filesystems never see them: [`InodeOps`] work with names and inodes, and
/// the VFS keeps the cache in step.
///
/// # Ownership
///
/// A parent holds its children, and a child its parent. The cycle is broken
/// only by [`remove`](Dentry::remove) and unmount, never by a count reaching
/// zero on its own.
pub struct Dentry {
    state: DentryMutex<DentryState>,
}

/// What the lock of a [`Dentry`] protects.
struct DentryState {
    name: Name,
    /// `None` for the root of a filesystem. Kept after a removal, so that `..`
    /// works in a removed directory.
    parent: Option<FsArc<Dentry>>,
    /// `None` if negative.
    inode: Option<FsArc<Inode>>,
    /// Empty unless `inode` is a directory.
    children: BTreeMap<Name, FsArc<Dentry>, FsAlloc>,
}

impl Dentry {
    /// Creates the root of a filesystem, for its root directory `inode`: no
    /// name and no parent. Takes over the handle, on failure, too.
    pub fn new_root<T: FsToken>(inode: FsArc<Inode>, token: T) -> FsResult<FsArc<Self>, T> {
        // Dropped with the dentry if that cannot be allocated, so keep a handle
        // to give the inode up properly.
        let handle = inode.clone();

        match FsArc::try_new_in(
            Dentry {
                state: DentryMutex::new(DentryState {
                    name: Name(Vec::new_in(FS_ALLOC)),
                    parent: None,
                    inode: Some(inode),
                    children: BTreeMap::new_in(FS_ALLOC),
                }),
            },
            FS_ALLOC,
            token,
        ) {
            TResult::Ok((dentry, token)) => TResult::Ok((dentry, token)),
            TResult::Err((error, token)) => {
                let token = Inode::put(handle, token);
                TResult::Err((error.into(), token))
            }
        }
    }

    /// A handle on the inode, or `None` if the dentry is negative.
    ///
    /// Give the handle up with [`Inode::put`].
    pub fn inode<T: DentryToken>(&self, token: T) -> (Option<FsArc<Inode>>, T) {
        let (guard, token) = self.state.acquire(token);
        let inode = guard.inode.clone();
        let token = guard.release(token);

        (inode, token)
    }

    /// A handle on the parent, or `None` for the root of a filesystem.
    pub fn parent<T: DentryToken>(&self, token: T) -> (Option<FsArc<Dentry>>, T) {
        todo!("Dentry::parent")
    }

    /// Looks `name` up in the directory `this`, in the cache first, then in
    /// the filesystem. The result may be negative.
    ///
    /// A cached name takes no lock of the directory, so it does not wait for an
    /// operation in it.
    ///
    /// # Errors
    ///
    /// `ENOTDIR` if `this` is no directory, otherwise as
    /// [`InodeOps::lookup`], and [`Errno::ENOMEM`].
    pub fn lookup<T: VfsToken>(
        this: &FsArc<Self>,
        name: &[u8],
        token: T,
    ) -> FsResult<FsArc<Dentry>, T> {
        // Fast path: Search the cached children
        let (guard, token) = this.state.acquire(token);
        let child = guard.children.get(name).cloned();
        let dir = guard.inode.clone();
        let token = guard.release(token);

        // The handle on `dir` is given up properly in every case
        let Some(dir) = dir else {
            debug_assert!(child.is_none(), "A negative dentry has children");
            return TResult::Err((Errno::ENOTDIR, token));
        };
        if let Some(child) = child {
            let token = Inode::put(dir, token);
            return TResult::Ok((child, token));
        }
        if dir.file_type() != FileType::Dir {
            let token = Inode::put(dir, token);
            return TResult::Err((Errno::ENOTDIR, token));
        }

        // Slow path: Ask the filesystem, with the directory locked
        let (mut locked, token) = dir.lock_dir(token);
        let (result, token) = Self::lookup_locked(this, &locked.locked(), name, token).into_parts();
        let token = locked.release(token);
        let token = Inode::put(dir, token);

        TResult::from_parts(result, token)
    }

    /// As [`lookup`](Self::lookup), for a caller that holds the directory's
    /// lock already. The result stays true for as long as it does.
    ///
    /// # Panics
    ///
    /// In a debug build, if `dir_locked` is not the directory of `this`.
    pub fn lookup_locked<T: DentryToken>(
        this: &FsArc<Self>,
        dir_locked: &DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> FsResult<FsArc<Dentry>, T> {
        let dir = dir_locked.dir();

        // Search the children again: another thread may have been faster
        let (guard, token) = this.state.acquire(token);
        debug_assert!(
            guard
                .inode
                .as_ref()
                .is_some_and(|inode| ptr::eq(&**inode, dir)),
            "Another directory is locked"
        );
        let child = guard.children.get(name).cloned();
        let token = guard.release(token);

        if let Some(child) = child {
            return TResult::Ok((child, token));
        }

        // Add a child, positive or negative
        let (child, token) = Self::new_child(this, name, token)?;
        let (result, token) =
            Self::fill_and_insert(this, &child, dir_locked, name, token).into_parts();

        match result {
            Ok(()) => TResult::Ok((child, token)),
            Err(error) => {
                let token = Dentry::put(child, token);
                TResult::Err((error, token))
            }
        }
    }

    /// Creates a negative dentry `name` with the parent `parent`, which does
    /// not know it as a child yet.
    fn new_child<T: DentryToken>(
        parent: &FsArc<Self>,
        name: &[u8],
        token: T,
    ) -> FsResult<FsArc<Self>, T> {
        // The name follows once there is an allocation: without one, the
        // dentry is dropped, which a name does not allow.
        let child = Dentry {
            state: DentryMutex::new(DentryState {
                name: Name(Vec::new_in(FS_ALLOC)),
                parent: Some(parent.clone()),
                inode: None,
                children: BTreeMap::new_in(FS_ALLOC),
            }),
        };
        let (child, token) = FsArc::try_new_in(child, FS_ALLOC, token)?;

        match Name::try_new(name, token) {
            TResult::Ok((name, token)) => {
                let (mut guard, token) = child.state.acquire(token);
                guard.name = name;
                let token = guard.release(token);

                TResult::Ok((child, token))
            }
            TResult::Err((error, token)) => {
                let token = Dentry::put(child, token);
                TResult::Err((error, token))
            }
        }
    }

    /// Gives `child` the inode that the filesystem has for `name`, if any, and
    /// adds it to the children of `this`.
    ///
    /// In this order, as [`lookup`](Self::lookup) searches the children without
    /// the directory's lock: it must not find a dentry that is negative only
    /// for now.
    ///
    /// After an error, `child` is not among the children, and still the
    /// caller's to give up.
    fn fill_and_insert<T: DentryToken>(
        this: &FsArc<Self>,
        child: &FsArc<Self>,
        dir_locked: &DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> FsResult<(), T> {
        // Without the lock of a dentry, as this may wait for a device
        let dir = dir_locked.dir();
        let (ino, mut token) = dir.kind().lookup(dir, dir_locked, name, token)?;

        if let Some(ino) = ino {
            let (inode, t) = SuperBlock::inode(dir.super_block(), ino, token)?;
            let (mut guard, t) = child.state.acquire(t);
            guard.inode = Some(inode);
            token = guard.release(t);
        }

        // TODO: `try_insert` drops the key if it runs out of memory, which
        // panics for a name.
        let (key, token) = Name::try_new(name, token)?;
        let (mut guard, token) = this.state.acquire(token);
        let (result, token) = guard
            .children
            .try_insert(key, child.clone(), token)
            .into_parts();
        let token = guard.release(token);

        match result {
            Ok(previous) => {
                assert!(previous.is_none(), "The directory was not locked");
                TResult::Ok(((), token))
            }
            Err(error) => TResult::Err((error.into(), token)),
        }
    }

    /// Makes a negative dentry positive, after its file has been created.
    /// `dir_locked` is the directory the dentry is in.
    ///
    /// Cannot fail: everything was allocated by the lookup that led here, so a
    /// file that exists in the filesystem always gets its name.
    ///
    /// # Panics
    ///
    /// If the dentry is positive.
    pub fn instantiate<T: DentryToken>(
        &self,
        dir_locked: &mut DirLocked<'_>,
        inode: FsArc<Inode>,
        token: T,
    ) -> T {
        let (mut guard, token) = self.state.acquire(token);
        assert!(guard.inode.is_none());
        guard.inode = Some(inode);
        guard.release(token)
    }

    /// Takes the child `name` out of the directory, after the filesystem has
    /// removed the entry.
    ///
    /// Whoever still holds the child keeps a positive dentry that is no longer
    /// found.
    pub fn remove<T: DentryToken>(
        &self,
        dir_locked: &mut DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> T {
        todo!("Dentry::remove")
    }

    /// Whether the directory has a positive child. Says something about the
    /// directory itself only if dentries are pinned.
    pub fn has_entries<T: DentryToken>(&self, dir_locked: &DirLocked<'_>, token: T) -> (bool, T) {
        todo!("Dentry::has_entries")
    }

    /// Gives a handle up, and frees the dentry if it was the last: its name,
    /// its inode ([`Inode::put`]) and its handle on the parent.
    pub fn put<T: DentryToken>(this: FsArc<Self>, token: T) -> T {
        let mut next = Some(this);
        let mut token = token;

        // The parent may be next to go. A loop instead of a recursion, as the
        // kernel stack is small
        while let Some(dentry) = next {
            // Of several threads that give up a handle at once, exactly one gets
            // the dentry
            let (dentry, t) = FsArc::into_inner(dentry, token);
            let Some(mut dentry) = dentry else {
                return t;
            };

            let t = dentry.state.free_nodes(t);
            let DentryState {
                name,
                parent,
                inode,
                children,
            } = dentry.state.into_inner();

            // Every child holds a handle on its parent
            debug_assert!(children.is_empty(), "A child lost its parent");

            let t = name.release(t);
            token = match inode {
                Some(inode) => Inode::put(inode, t),
                None => t,
            };
            next = parent;
        }

        token
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        fs::{FileSystemType, MountFlags, MountSource, ramfs::RamfsType},
        kernel::locking::RootToken,
    };

    fn unwrap<O, T>(result: FsResult<O, T>) -> (O, T) {
        match result {
            TResult::Ok(result) => result,
            TResult::Err((error, _)) => panic!("{}", error),
        }
    }

    /// The root dentry of an empty ramfs, and a handle on its super block.
    fn root(token: RootToken) -> (FsArc<Dentry>, FsArc<SuperBlock>, RootToken) {
        let (inode, token) = unwrap(RamfsType::mount(MountSource::None, MountFlags::NONE, token));
        let sb = inode.super_block().clone();
        let (root, token) = unwrap(Dentry::new_root(inode, token));
        (root, sb, token)
    }

    #[test]
    fn put_frees_the_last_handle_only() {
        let (root, sb, token) = root(unsafe { RootToken::forge() });
        let (inode, token) = root.inode(token);
        let inode = inode.unwrap();

        let (child, token) = unwrap(Dentry::new_child(&root, b"child", token));
        assert_eq!(root.strong_count(), 2);

        let token = Dentry::put(child.clone(), token);
        assert_eq!((child.strong_count(), root.strong_count()), (1, 2));

        let token = Dentry::put(child, token);
        assert_eq!(root.strong_count(), 1);

        // Held by the cache, the dentry and `inode`
        assert_eq!(inode.strong_count(), 3);
        let token = Dentry::put(root, token);
        assert_eq!(inode.strong_count(), 2);

        let _token = Inode::put(inode, token);

        // There is no unmount yet: the super block keeps its root inode
        core::mem::forget(sb);
    }

    /// The last handle on the lowest dentry frees the whole path, without
    /// recursion.
    #[test]
    fn put_frees_a_deep_path() {
        const DEPTH: usize = 50_000;

        let (root, sb, mut token) = root(unsafe { RootToken::forge() });

        let mut current = root.clone();
        for _ in 0..DEPTH {
            let (child, t) = unwrap(Dentry::new_child(&current, b"d", token));
            token = Dentry::put(current, t);
            current = child;
        }
        assert_eq!(root.strong_count(), 2);

        let token = Dentry::put(current, token);
        assert_eq!(root.strong_count(), 1);

        let _token = Dentry::put(root, token);
        core::mem::forget(sb);
    }

    /// A name that does not exist is looked up once, and then found as a
    /// negative dentry.
    #[test]
    fn lookup_caches_a_miss() {
        let (root, sb, token) = root(unsafe { RootToken::forge() });

        let (first, token) = unwrap(Dentry::lookup(&root, b"missing", token));
        let (inode, token) = first.inode(token);
        assert!(inode.is_none());

        let (second, token) = unwrap(Dentry::lookup(&root, b"missing", token));
        assert!(FsArc::ptr_eq(&first, &second));
        // Held by `first`, `second` and the root
        assert_eq!(first.strong_count(), 3);

        // Nothing can be below a name that does not exist
        let (result, token) = Dentry::lookup(&first, b"child", token).into_parts();
        assert!(matches!(result, Err(Errno::ENOTDIR)));

        let token = Dentry::put(second, token);
        let token = Dentry::put(first, token);
        let _token = Dentry::put(root, token);
        core::mem::forget(sb);
    }
}
