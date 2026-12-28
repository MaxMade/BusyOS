//! The operations of the VFS: what system calls and the kernel itself call.
//!
//! Each works on a [`Path`], checks names and permissions, takes the locks,
//! calls the filesystem, and brings the dentry cache in step. Those that change
//! a directory follow the same pattern, here [`create`]:
//!
//! 1. [`check_name`], and that the parent is a directory.
//! 2. Lock the directory ([`Inode::lock_dir`]).
//! 3. Under the lock, check that the directory has not been removed, and the
//!    permission to write and search it.
//! 4. [`Dentry::lookup_locked`]: a positive result is `EEXIST`.
//! 5. [`InodeOps::create`], then set the owner.
//! 6. [`Dentry::instantiate`], and unlock.
//!
//! Not here yet, as they need lock levels of their own: `rename` (a lock that
//! keeps the tree in shape), mounting on a directory (the mount table), and
//! open files.

// TODO: remove once the functions below are implemented.
#![allow(unused_variables, dead_code)]

use core::{
    cell::UnsafeCell,
    mem::MaybeUninit,
    sync::atomic::{AtomicU8, Ordering as AtomicOrdering},
};

use crate::{
    fs::{
        AttrChange, Credentials, Dentry, DentryToken, DirLocked, FS_ALLOC, FileSystemType, FsArc,
        FsResult, Inode, InodeOps, MappingToken, MountFlags, MountSource, SuperBlock, VfsToken,
        check_name, current_time,
        inode::{Device, FileType, InodeAttr, Mode, Perm},
        page_cache,
    },
    kernel::tresult::TResult,
    user::errno::Errno,
};

/// Most symbolic links followed while resolving one path, as in Linux. One
/// more is [`Errno::ELOOP`].
pub const MAX_SYMLINKS: usize = 40;

/// Longest path, in bytes, with the NUL a system call passes at its end.
pub const PATH_MAX: usize = 4096;

/// A super block in the mount tree.
///
/// Every [`Path`] holds a handle, which is how unmount sees that a mount is
/// busy. Will also hold the [`Path`] it is mounted on, once there is a mount
/// table.
pub struct Mount {
    sb: FsArc<SuperBlock>,
    root: FsArc<Dentry>,
}

impl Mount {
    /// The mounted filesystem.
    pub fn super_block(&self) -> &FsArc<SuperBlock> {
        &self.sb
    }

    /// Its root directory.
    pub fn root(&self) -> &FsArc<Dentry> {
        &self.root
    }
}

/// A location in the mount tree: a [`Mount`] and a positive [`Dentry`] in it.
///
/// What path resolution returns, and what a process' root and working
/// directory are. Holds a handle on both, so it is given up with
/// [`release`](Path::release).
#[derive(Clone)]
pub struct Path {
    mount: FsArc<Mount>,
    dentry: FsArc<Dentry>,
}

impl Path {
    /// The mount.
    pub fn mount(&self) -> &FsArc<Mount> {
        &self.mount
    }

    /// The dentry.
    pub fn dentry(&self) -> &FsArc<Dentry> {
        &self.dentry
    }

    /// A handle on the inode. Give it up with [`Inode::put`].
    ///
    /// # Panics
    ///
    /// If the dentry is negative, which that of a path never is.
    pub fn inode<T: VfsToken>(&self, token: T) -> (FsArc<Inode>, T) {
        let (Some(inode), token) = self.dentry.inode(token) else {
            panic!("Unable to get inode from negative Dentry");
        };

        (inode, token)
    }

    /// Gives the location up.
    pub fn release<T: VfsToken>(self, token: T) -> T {
        let Path { mount, dentry } = self;

        // Release Dentry
        let token = Dentry::put(dentry, token);

        let (mount, token) = FsArc::into_inner(mount, token);
        let Some(Mount { sb, root }) = mount else {
            // someone else still uses the mount
            return token;
        };

        let token = Dentry::put(root, token);
        sb.release(token)
    }
}

/// What to do if the last component of a path is a symbolic link. One in the
/// middle is always followed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LastSymlink {
    /// Continue at its target, as `stat` does.
    Follow,
    /// Return the link itself, as `lstat` does.
    Keep,
}

/// Mounts a filesystem as the root of a mount tree, and returns its root
/// directory.
///
/// The caller keeps the path, or hands it to [`set_root`]. Mounting on a
/// directory comes with the mount table.
///
/// # Errors
///
/// As [`FileSystemType::mount`].
pub fn mount_root<F: FileSystemType, T: VfsToken>(
    source: MountSource,
    flags: MountFlags,
    token: T,
) -> FsResult<Path, T> {
    let (root, token) = F::mount(source, flags, token)?;
    let sb = root.super_block().clone();
    let (dentry, token) = Dentry::new_root(root, token)?;

    let mount = Mount {
        sb,
        root: dentry.clone(),
    };
    let (mount, token) = match FsArc::try_new_in(mount, FS_ALLOC, token) {
        TResult::Ok(result) => result,
        TResult::Err((error, token)) => {
            // `mount` was dropped with its handle, so this one is the last.
            let token = Dentry::put(dentry, token);
            return TResult::Err((error.into(), token));
        }
    };

    TResult::Ok((Path { mount, dentry }, token))
}

// ============================================================================
// Root directory
// ============================================================================

/// The root directory of the system.
static ROOT: RootCell = RootCell::new();

/// A [`Path`] that is written once and only read from then on, so reading it
/// takes no lock and no token.
struct RootCell {
    /// [`EMPTY`](Self::EMPTY), then [`WRITING`](Self::WRITING), then
    /// [`READY`](Self::READY). Never goes back.
    state: AtomicU8,
    /// Initialised once `state` is `READY`, and never changed after that.
    path: UnsafeCell<MaybeUninit<Path>>,
}

// SAFETY: `path` is written by the one caller that moves `state` from `EMPTY`
// to `WRITING`, and only shared once it is `READY`. `Path` itself may be sent
// and shared, see the check below.
unsafe impl Sync for RootCell {}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Path>();
};

impl RootCell {
    const EMPTY: u8 = 0;
    const WRITING: u8 = 1;
    const READY: u8 = 2;

    const fn new() -> Self {
        Self {
            state: AtomicU8::new(Self::EMPTY),
            path: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }
}

/// Makes `path` the root directory of the system, for good.
///
/// Called once at boot, with what
/// [`create_root`](crate::fs::initrd::create_root) returns, before the other
/// cores start. The handle is never given up, so this mount stays busy and
/// cannot be unmounted.
///
/// # Panics
///
/// If there is a root directory already.
pub fn set_root(path: Path) {
    if ROOT
        .state
        .compare_exchange(
            RootCell::EMPTY,
            RootCell::WRITING,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        )
        .is_err()
    {
        panic!("There is a root directory already");
    }

    // SAFETY: only the one caller that moved the state to `WRITING` gets here,
    // and nobody reads the path before it is `READY`.
    unsafe { (*ROOT.path.get()).write(path) };

    // Pairs with the `Acquire` in `root`: who sees `READY` sees the path, too
    ROOT.state.store(RootCell::READY, AtomicOrdering::Release);
}

/// A handle on the root directory of the system: where a path that starts with
/// `/` begins, unless a process has a root of its own.
///
/// Give it up with [`Path::release`].
///
/// # Implementing
///
/// Load `ROOT.state` with `Acquire`, which pairs with the `Release` in
/// [`set_root`], and clone the path.
///
/// # Panics
///
/// If [`set_root`] has not been called yet.
pub fn root() -> Path {
    todo!("vfs::root")
}

// ============================================================================
// Paths
// ============================================================================

/// Resolves `path`: from `root` if it starts with `/`, from `start` otherwise.
///
/// Empty components and `.` are skipped, and `..` does not lead out of `root`.
/// An empty path is `start` itself.
///
/// # Errors
///
/// - `ENOENT`: a component does not exist.
/// - `ENOTDIR`: a component in the middle, or one followed by `/`, is no
///   directory.
/// - `EACCES`: `cred` may not search a directory.
/// - `ELOOP`: more than [`MAX_SYMLINKS`] links.
pub fn resolve<T: VfsToken>(
    root: &Path,
    start: &Path,
    path: &[u8],
    last: LastSymlink,
    cred: &Credentials,
    mut token: T,
) -> FsResult<Path, T> {
    // Find entry point
    let mut current = match path.first() {
        Some(b'/') => root.clone(),
        _ => start.clone(),
    };

    // Iterate over components. Every way out leads past the end of the loop,
    // where `current` is given up after an error.
    let mut rest = path;
    let result = loop {
        if rest.is_empty() {
            break Ok(());
        }

        while let Some(stripped) = rest.strip_prefix(b"/") {
            rest = stripped;
        }
        let end = rest
            .iter()
            .position(|&byte| byte == b'/')
            .unwrap_or(rest.len());
        let (name, tail) = rest.split_at(end);

        // Acquire inode
        let (inode, t) = current.inode(token);

        // Check file type of current component
        if inode.file_type() != FileType::Dir {
            token = Inode::put(inode, t);
            break Err(Errno::ENOTDIR);
        }

        // Check file permission
        let (guard, t) = inode.attr(t);
        let attr = *guard;
        let t = guard.release(t);

        let search = Perm::new().with_x(true);
        let (result, t) = inode
            .kind()
            .permission(&inode, &attr, cred, search, t)
            .into_parts();

        // Release inode
        token = Inode::put(inode, t);
        if let Err(error) = result {
            break Err(error);
        }

        // Find entry
        let (dentry, t) = match name {
            // Also after a slash at the end, which only asks for a directory
            b"" | b"." => (current.dentry.clone(), token),
            b".." if FsArc::ptr_eq(&current.dentry, &root.dentry) => {
                (current.dentry.clone(), token)
            }
            b".." => {
                // Without a parent, it is the root of its filesystem. Continues
                // at the mount point, once there is a mount table.
                let (parent, t) = current.dentry.parent(token);
                (parent.unwrap_or_else(|| current.dentry.clone()), t)
            }
            _ => {
                if let Err(error) = check_name(name) {
                    break Err(error);
                }
                match Dentry::lookup(&current.dentry, name, token) {
                    TResult::Ok(result) => result,
                    TResult::Err((error, t)) => {
                        token = t;
                        break Err(error);
                    }
                }
            }
        };

        // Check that the entry exists
        let (entry, t) = dentry.inode(t);
        let Some(entry) = entry else {
            token = Dentry::put(dentry, t);
            break Err(Errno::ENOENT);
        };
        let file_type = entry.file_type();
        token = Inode::put(entry, t);

        if file_type == FileType::Symlink && (!tail.is_empty() || last == LastSymlink::Follow) {
            todo!("vfs::resolve: follow a symbolic link");
        }

        // Continue there, still in the same mount
        let next = Path {
            mount: current.mount.clone(),
            dentry,
        };
        token = core::mem::replace(&mut current, next).release(token);
        rest = tail;
    };

    match result {
        Ok(()) => TResult::Ok((current, token)),
        Err(error) => {
            token = current.release(token);
            TResult::Err((error, token))
        }
    }
}

/// Resolves all of `path` but its last component, for an operation that
/// creates or removes it: returns the directory, and the name in it. Slashes
/// at the end are ignored.
///
/// # Errors
///
/// As [`resolve`], and `EINVAL` if there is no name: `path` is empty, or ends
/// in `.` or `..`.
pub fn resolve_parent<'p, T: VfsToken>(
    root: &Path,
    start: &Path,
    path: &'p [u8],
    cred: &Credentials,
    token: T,
) -> FsResult<(Path, &'p [u8]), T> {
    // Ignore trailing "/"
    let mut path = path;
    while let Some(sanitised) = path.strip_suffix(b"/") {
        path = sanitised;
    }

    // Split behind the last "/", which stays with the directory
    let name_start = path
        .iter()
        .rposition(|&byte| byte == b'/')
        .map_or(0, |i| i + 1);
    let (dir, name) = path.split_at(name_start);

    if matches!(name, b"" | b"." | b"..") {
        return FsResult::Err((Errno::EINVAL, token));
    }

    let (dir, token) = resolve(root, start, dir, LastSymlink::Follow, cred, token)?;
    FsResult::Ok(((dir, name), token))
}

// ============================================================================
// Creating
// ============================================================================

/// Creates a regular file `name` in the directory `dir`, owned by `cred`, and
/// returns it.
///
/// # Errors
///
/// - `EEXIST`: the name exists.
/// - `ENOENT`: `dir` has been removed.
/// - `ENOTDIR`: `dir` is no directory.
/// - `EACCES`: `cred` may not write to `dir`, or not search it.
/// - As [`check_name`] and [`InodeOps::create`].
pub fn create<T: VfsToken>(
    dir: &Path,
    name: &[u8],
    mode: Mode,
    cred: &Credentials,
    token: T,
) -> FsResult<Path, T> {
    create_entry(dir, name, NewFile::Regular(mode), cred, token)
}

/// What [`create_entry`] creates.
enum NewFile<'a> {
    /// A regular file.
    Regular(Mode),
    /// A directory.
    Dir(Mode),
    /// A symbolic link to this path.
    Symlink(&'a [u8]),
}

impl NewFile<'_> {
    /// Has the filesystem create the file as `name` in `parent`.
    fn create<T: DentryToken>(
        self,
        parent: &Inode,
        parent_locked: &mut DirLocked<'_>,
        name: &[u8],
        token: T,
    ) -> FsResult<FsArc<Inode>, T> {
        let kind = parent.kind();

        match self {
            Self::Regular(mode) => {
                let mode = mode.with_file_type(FileType::Regular);
                kind.create(parent, parent_locked, name, mode, token)
            }
            Self::Dir(mode) => {
                let mode = mode.with_file_type(FileType::Dir);
                kind.mkdir(parent, parent_locked, name, mode, token)
            }
            Self::Symlink(target) => kind.symlink(parent, parent_locked, name, target, token),
        }
    }
}

/// Creates `file` as `name` in `dir`, owned by `cred`: what [`create`],
/// [`mkdir`] and [`symlink`] have in common. Errors as [`create`].
fn create_entry<T: VfsToken>(
    dir: &Path,
    name: &[u8],
    file: NewFile<'_>,
    cred: &Credentials,
    token: T,
) -> FsResult<Path, T> {
    // Sanity check: Is name valid?
    if let Err(error) = check_name(name) {
        return FsResult::Err((error, token));
    }

    // Check that the parent is a directory
    let (parent, token) = dir.inode(token);
    if parent.file_type() != FileType::Dir {
        let token = Inode::put(parent, token);
        return FsResult::Err((Errno::ENOTDIR, token));
    }

    // Lock parent directory for operation
    let (mut locked_parent, token) = parent.lock_dir(token);

    // Check that the parent has not been removed in the meantime
    let (guard, token) = parent.attr(token);
    let attr = *guard;
    let token = guard.release(token);

    if attr.links.raw() == 0 {
        let token = locked_parent.release(token);
        let token = Inode::put(parent, token);
        return FsResult::Err((Errno::ENOENT, token));
    }

    // Check permission
    let change = Perm::new().with_w(true).with_x(true);
    let token = match parent
        .kind()
        .permission(&parent, &attr, cred, change, token)
    {
        TResult::Ok((_, token)) => token,
        TResult::Err((error, token)) => {
            let token = locked_parent.release(token);
            let token = Inode::put(parent, token);
            return FsResult::Err((error, token));
        }
    };

    // Look the name up. The result stays true until the parent is unlocked.
    let (result, token) =
        Dentry::lookup_locked(&dir.dentry, &locked_parent.locked(), name, token).into_parts();
    let dentry = match result {
        Ok(dentry) => dentry,
        Err(error) => {
            let token = locked_parent.release(token);
            let token = Inode::put(parent, token);
            return FsResult::Err((error, token));
        }
    };

    // Check that the name is free: only then, the dentry is negative
    let (existing, token) = dentry.inode(token);
    if let Some(existing) = existing {
        let token = Inode::put(existing, token);
        let token = Dentry::put(dentry, token);
        let token = locked_parent.release(token);
        let token = Inode::put(parent, token);
        return FsResult::Err((Errno::EEXISTS, token));
    }

    // Create the file. After an error, the dentry stays cached as negative,
    // which is still true.
    let (result, token) = file
        .create(&parent, &mut locked_parent.locked(), name, token)
        .into_parts();
    let inode = match result {
        Ok(inode) => inode,
        Err(error) => {
            let token = Dentry::put(dentry, token);
            let token = locked_parent.release(token);
            let token = Inode::put(parent, token);
            return FsResult::Err((error, token));
        }
    };

    // Set the owner, before the file can be found by its name
    let (mut attr, token) = inode.attr(token);
    attr.uid = cred.uid;
    attr.gid = cred.gid;
    let token = attr.release(token);

    // Enter the name, which takes over the handle on the inode
    let token = dentry.instantiate(&mut locked_parent.locked(), inode, token);

    // Unlock parent
    let token = locked_parent.release(token);
    let token = Inode::put(parent, token);

    let mount = dir.mount.clone();
    FsResult::Ok((Path { mount, dentry }, token))
}

/// Creates a directory, otherwise as [`create`].
pub fn mkdir<T: VfsToken>(
    dir: &Path,
    name: &[u8],
    mode: Mode,
    cred: &Credentials,
    token: T,
) -> FsResult<Path, T> {
    create_entry(dir, name, NewFile::Dir(mode), cred, token)
}

/// Creates a special file of the type in `mode`: a device `rdev`, a FIFO or a
/// socket. Otherwise as [`create`].
///
/// # Errors
///
/// Also `EINVAL` for any other file type.
pub fn mknod<T: VfsToken>(
    dir: &Path,
    name: &[u8],
    mode: Mode,
    rdev: Device,
    cred: &Credentials,
    token: T,
) -> FsResult<Path, T> {
    todo!("vfs::mknod")
}

/// Creates a symbolic link to `target`, which need not exist. Otherwise as
/// [`create`].
///
/// # Errors
///
/// Also `ENOENT` for an empty target, and `ENAMETOOLONG` for one that does not
/// fit in [`PATH_MAX`].
pub fn symlink<T: VfsToken>(
    dir: &Path,
    name: &[u8],
    target: &[u8],
    cred: &Credentials,
    token: T,
) -> FsResult<Path, T> {
    if target.is_empty() {
        return FsResult::Err((Errno::ENOENT, token));
    }
    if target.len() >= PATH_MAX {
        return FsResult::Err((Errno::ENAMETOOLONG, token));
    }

    create_entry(dir, name, NewFile::Symlink(target), cred, token)
}

/// Adds `name` in `dir` as another link to `file`.
///
/// # Errors
///
/// As [`create`], and `EPERM` for a directory, `EXDEV` across mounts.
pub fn link<T: VfsToken>(
    file: &Path,
    dir: &Path,
    name: &[u8],
    cred: &Credentials,
    token: T,
) -> FsResult<(), T> {
    todo!("vfs::link")
}

// ============================================================================
// Removing
// ============================================================================

/// Removes the file `name`, no directory, from `dir`. It lives on for as long
/// as it is in use.
///
/// # Errors
///
/// - `ENOENT`: the name does not exist.
/// - `EISDIR`: it is a directory.
/// - `EACCES`: `cred` may not write to `dir`.
pub fn unlink<T: VfsToken>(
    dir: &Path,
    name: &[u8],
    cred: &Credentials,
    token: T,
) -> FsResult<(), T> {
    todo!("vfs::unlink")
}

/// Removes the empty directory `name` from `dir`.
///
/// # Implementing
///
/// Look the victim up, lock both ([`Inode::lock_dirs`]), and check that the
/// name still leads to it; start over if not. With pinned dentries, check
/// [`Dentry::has_entries`]: the filesystem cannot.
///
/// # Errors
///
/// - `ENOENT`: the name does not exist.
/// - `ENOTDIR`: it is no directory.
/// - `ENOTEMPTY`: it has entries.
/// - `EACCES`: `cred` may not write to `dir`.
pub fn rmdir<T: VfsToken>(
    dir: &Path,
    name: &[u8],
    cred: &Credentials,
    token: T,
) -> FsResult<(), T> {
    todo!("vfs::rmdir")
}

// ============================================================================
// Attributes and contents
// ============================================================================

/// The attributes of a file, for `stat`.
pub fn getattr<T: VfsToken>(file: &Path, token: T) -> (InodeAttr, T) {
    todo!("vfs::getattr")
}

/// Changes attributes, for `chmod`, `chown`, `truncate` and `utimes`.
///
/// A size is changed last, by
/// [`generic_truncate`](super::page_cache::generic_truncate). If that fails, the
/// other attributes stay changed.
///
/// # Errors
///
/// - `EPERM`: `cred` neither owns the file nor is the superuser, or the owner
///   gives the file away, or to a group that is not their own.
/// - For a size: `EACCES` if `cred` may not write to the file, `EISDIR` for a
///   directory, `EINVAL` for other types or a negative size.
/// - As [`InodeOps::setattr`].
pub fn setattr<T: VfsToken>(
    file: &Path,
    change: &AttrChange,
    cred: &Credentials,
    token: T,
) -> FsResult<(), T> {
    let (inode, token) = file.inode(token);
    let (result, token) = change_inode(&inode, change, cred, token).into_parts();
    let token = Inode::put(inode, token);

    TResult::from_parts(result, token)
}

/// The part of [`setattr`] with a handle on the inode.
fn change_inode<T: VfsToken>(
    inode: &Inode,
    change: &AttrChange,
    cred: &Credentials,
    token: T,
) -> FsResult<(), T> {
    let mut token = token;

    // Check the size first, so that nothing has changed if it is refused
    if let Some(size) = change.size {
        match inode.file_type() {
            FileType::Regular if size.raw() >= 0 => (),
            FileType::Dir => return FsResult::Err((Errno::EISDIR, token)),
            _ => return FsResult::Err((Errno::EINVAL, token)),
        }

        let (guard, t) = inode.attr(token);
        let attr = *guard;
        let t = guard.release(t);

        let write = Perm::new().with_w(true);
        ((), token) = inode.kind().permission(inode, &attr, cred, write, t)?;
    }

    // Change the others. Locked, so that the owner stays the same between the
    // check and the change
    let others = AttrChange {
        size: None,
        ..*change
    };
    if others != AttrChange::default() {
        let (result, t) = match inode.file_type() {
            FileType::Dir => {
                let (guard, t) = inode.lock_dir(token);
                let (result, t) = change_locked(inode, &others, cred, t).into_parts();
                (result, guard.release(t))
            }
            _ => {
                let (guard, t) = inode.io.acquire(token);
                let (result, t) = change_locked(inode, &others, cred, t).into_parts();
                (result, guard.release(t))
            }
        };
        ((), token) = TResult::from_parts(result, t)?;
    }

    match change.size {
        Some(size) => page_cache::generic_truncate(inode, size, token),
        None => FsResult::Ok(((), token)),
    }
}

/// The part of [`setattr`] with the inode locked, for anything but the size.
fn change_locked<T: MappingToken>(
    inode: &Inode,
    change: &AttrChange,
    cred: &Credentials,
    token: T,
) -> FsResult<(), T> {
    let (guard, token) = inode.attr(token);
    let attr = *guard;
    let token = guard.release(token);

    let change = match check_change(change, &attr, cred) {
        Ok(change) => change,
        Err(error) => return FsResult::Err((error, token)),
    };

    // Without the lock of the attributes, as this may wait for a device
    let ((), token) = inode.kind().setattr(inode, &change, token)?;

    let (now, token) = current_time(token);
    let (mut guard, token) = inode.attr(token);
    let now = now.unwrap_or(guard.ctime);
    change.apply(&mut guard, now);
    let token = guard.release(token);

    FsResult::Ok(((), token))
}

/// Checks whether `cred` may change a file with the attributes `attr` as in
/// `change`, and returns what to change: a set-id bit is dropped where it would
/// lend someone rights they were not meant to have.
///
/// # Errors
///
/// `EPERM`, see [`setattr`].
fn check_change(
    change: &AttrChange,
    attr: &InodeAttr,
    cred: &Credentials,
) -> Result<AttrChange, Errno> {
    let mut change = *change;
    let uid = change.uid.unwrap_or(attr.uid);
    let gid = change.gid.unwrap_or(attr.gid);

    let is_root = cred.uid == Credentials::ROOT.uid;
    if !is_root {
        let is_owner = cred.uid == attr.uid;
        let keeps_owner = uid == attr.uid;
        let may_set_group = gid == attr.gid || gid == cred.gid;

        if !(is_owner && keeps_owner && may_set_group) {
            return Err(Errno::EPERM);
        }
    }

    let is_chown = change.uid.is_some() || change.gid.is_some();
    match change.mode {
        // Nobody may lend the rights of a group they are not in
        Some(mode) if !is_root && gid != cred.gid => {
            change.mode = Some(mode.with_setgid(false));
        }
        Some(_) => (),
        // A new owner has not agreed to lend their rights. Without the right to
        // execute, set-group-ID has another meaning
        None if is_chown && attr.mode.file_type() != FileType::Dir => {
            let mode = attr.mode;
            let setgid = mode.setgid() && !mode.group().x();
            change.mode = Some(mode.with_setuid(false).with_setgid(setgid));
        }
        None => (),
    }

    Ok(change)
}

/// Reads the target of a symbolic link into `buf`, and returns its length, cut
/// off at that of `buf`.
///
/// # Implementing
///
/// [`InodeOps::get_link`], and if that returns `None`,
/// [`generic_read`](super::page_cache::generic_read).
///
/// # Errors
///
/// `EINVAL` if `link` is no symbolic link.
pub fn readlink<T: VfsToken>(link: &Path, buf: &mut [u8], token: T) -> FsResult<usize, T> {
    todo!("vfs::readlink")
}

/// Reads from a regular file, see
/// [`generic_read`](super::page_cache::generic_read).
///
/// Checks no permission: that is done once, when a file is opened. The same
/// goes for [`write()`].
///
/// # Errors
///
/// Also `EISDIR` for a directory, `EINVAL` for other types.
pub fn read<T: VfsToken>(file: &Path, pos: u64, buf: &mut [u8], token: T) -> FsResult<usize, T> {
    todo!("vfs::read")
}

/// Writes to a regular file, see
/// [`generic_write`](super::page_cache::generic_write).
///
/// # Errors
///
/// As [`read`].
pub fn write<T: VfsToken>(file: &Path, pos: u64, buf: &[u8], token: T) -> FsResult<usize, T> {
    let (inode, token) = file.inode(token);

    let (result, token) = match inode.file_type() {
        FileType::Regular => page_cache::generic_write(&inode, pos, buf, token).into_parts(),
        FileType::Dir => (Err(Errno::EISDIR), token),
        _ => (Err(Errno::EINVAL), token),
    };

    let token = Inode::put(inode, token);
    TResult::from_parts(result, token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        fs::{
            inode::{Filesize, GID, Time, UID},
            ramfs::RamfsType,
        },
        kernel::locking::RootToken,
    };

    const OWNER: Credentials = Credentials {
        uid: UID::new(1000),
        gid: GID::new(100),
    };
    const OTHER: Credentials = Credentials {
        uid: UID::new(2000),
        gid: GID::new(200),
    };

    fn unwrap<O, T>(result: FsResult<O, T>) -> (O, T) {
        match result {
            TResult::Ok(result) => result,
            TResult::Err((error, _)) => panic!("{}", error),
        }
    }

    fn mode(bits: u16) -> AttrChange {
        AttrChange {
            mode: Some(Mode::from_bits(bits)),
            ..AttrChange::default()
        }
    }

    /// Changes `file`, and returns the result with the attributes afterwards.
    fn change(
        file: &Path,
        change: AttrChange,
        cred: &Credentials,
        token: RootToken,
    ) -> (Result<(), Errno>, InodeAttr, RootToken) {
        let (result, token) = setattr(file, &change, cred, token).into_parts();

        let (inode, token) = file.inode(token);
        let (guard, token) = inode.attr(token);
        let attr = *guard;
        let token = guard.release(token);
        let token = Inode::put(inode, token);

        (result, attr, token)
    }

    /// The root of an empty ramfs, and a file in it with mode 6755 of `OWNER`.
    fn files(token: RootToken) -> (Path, Path, RootToken) {
        let (root, token) = unwrap(mount_root::<RamfsType, _>(
            MountSource::None,
            MountFlags::NONE,
            token,
        ));
        let (file, token) = unwrap(create(
            &root,
            b"file",
            Mode::from_bits(0),
            &Credentials::ROOT,
            token,
        ));
        let all = AttrChange {
            uid: Some(OWNER.uid),
            gid: Some(OWNER.gid),
            mtime: Some(Time::seconds(7)),
            ..mode(0o6755)
        };
        let (result, attr, token) = change(&file, all, &Credentials::ROOT, token);

        // The set-id bits stay if the mode is given, too, as in an initrd
        assert_eq!(result, Ok(()));
        assert_eq!(attr.mode.into_bits(), 0o106755);
        assert_eq!((attr.uid, attr.gid), (OWNER.uid, OWNER.gid));
        assert_eq!(attr.mtime, Time::seconds(7));

        (root, file, token)
    }

    #[test]
    fn setattr_checks_the_owner() {
        let (root, file, token) = files(unsafe { RootToken::forge() });

        let (result, attr, token) = change(&file, mode(0o777), &OTHER, token);
        assert_eq!(result, Err(Errno::EPERM));
        assert_eq!(attr.mode.into_bits(), 0o106755);

        // The owner may not give the file away, nor to a foreign group
        let uid = AttrChange {
            uid: Some(OTHER.uid),
            ..AttrChange::default()
        };
        let gid = AttrChange {
            gid: Some(OTHER.gid),
            ..AttrChange::default()
        };
        let (result, _, token) = change(&file, uid, &OWNER, token);
        assert_eq!(result, Err(Errno::EPERM));
        let (result, _, token) = change(&file, gid, &OWNER, token);
        assert_eq!(result, Err(Errno::EPERM));

        let (result, attr, token) = change(&file, mode(0o600), &OWNER, token);
        assert_eq!(result, Ok(()));
        assert_eq!(attr.mode.into_bits(), 0o100600);

        // A directory, which has another lock
        let (result, attr, token) = change(&root, mode(0o700), &Credentials::ROOT, token);
        assert_eq!(result, Ok(()));
        assert_eq!(attr.mode.into_bits(), 0o040700);

        let token = file.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn setattr_drops_set_id_bits() {
        let (root, file, token) = files(unsafe { RootToken::forge() });

        // A new owner
        let uid = AttrChange {
            uid: Some(OTHER.uid),
            ..AttrChange::default()
        };
        let (result, attr, token) = change(&file, uid, &Credentials::ROOT, token);
        assert_eq!(result, Ok(()));
        assert_eq!(attr.mode.into_bits(), 0o100755);

        // An owner outside of the group
        let (result, attr, token) = change(&file, mode(0o6755), &OTHER, token);
        assert_eq!(result, Ok(()));
        assert_eq!(attr.mode.into_bits(), 0o104755);

        let token = file.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn setattr_checks_a_size() {
        let (root, file, token) = files(unsafe { RootToken::forge() });
        let size = |size| AttrChange {
            size: Some(Filesize::new(size)),
            ..mode(0)
        };

        // Nothing else changes, either
        let (result, attr, token) = change(&file, size(1), &OTHER, token);
        assert_eq!(result, Err(Errno::EACCES));
        assert_eq!(attr.mode.into_bits(), 0o106755);
        let (result, _, token) = change(&file, size(-1), &OWNER, token);
        assert_eq!(result, Err(Errno::EINVAL));
        let (result, _, token) = change(&root, size(1), &Credentials::ROOT, token);
        assert_eq!(result, Err(Errno::EISDIR));

        let token = file.release(token);
        let _token = root.release(token);
    }

    /// Mode and number of links of `file`.
    fn mode_and_links(file: &Path, token: RootToken) -> ((u16, u32), RootToken) {
        let (inode, token) = file.inode(token);
        let (guard, token) = inode.attr(token);
        let result = (guard.mode.into_bits(), guard.links.raw());
        let token = guard.release(token);

        (result, Inode::put(inode, token))
    }

    #[test]
    fn mkdir_counts_links() {
        let cred = &Credentials::ROOT;
        let mode = Mode::from_bits(0o755);
        let (root, token) = unwrap(mount_root::<RamfsType, _>(
            MountSource::None,
            MountFlags::NONE,
            unsafe { RootToken::forge() },
        ));

        // `name` and `.`, and the `..` of the new directory for its parent
        let (dir, token) = unwrap(mkdir(&root, b"sbin", mode, cred, token));
        let (attr, token) = mode_and_links(&dir, token);
        assert_eq!(attr, (0o040755, 2));
        let (attr, token) = mode_and_links(&root, token);
        assert_eq!(attr, (0o040755, 3));

        // The name is taken
        let (result, token) = mkdir(&root, b"sbin", mode, cred, token).into_parts();
        assert!(matches!(result, Err(Errno::EEXISTS)));
        let (attr, token) = mode_and_links(&root, token);
        assert_eq!(attr, (0o040755, 3));

        // A file adds no link to its directory, and has no entries
        let (file, token) = unwrap(create(&dir, b"busybox", mode, cred, token));
        let (attr, token) = mode_and_links(&file, token);
        assert_eq!(attr, (0o100755, 1));
        let (attr, token) = mode_and_links(&dir, token);
        assert_eq!(attr, (0o040755, 2));
        let (result, token) = mkdir(&file, b"dir", mode, cred, token).into_parts();
        assert!(matches!(result, Err(Errno::ENOTDIR)));

        let token = file.release(token);
        let token = dir.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn symlink_stores_its_target() {
        let cred = &Credentials::ROOT;
        let target = b"../sbin/busybox";
        let (root, token) = unwrap(mount_root::<RamfsType, _>(
            MountSource::None,
            MountFlags::NONE,
            unsafe { RootToken::forge() },
        ));

        let (link, token) = unwrap(symlink(&root, b"sh", target, cred, token));
        let (attr, token) = mode_and_links(&link, token);
        assert_eq!(attr, (0o120777, 1));

        let (inode, token) = link.inode(token);
        let (guard, token) = inode.attr(token);
        assert_eq!(guard.size, Filesize::new(target.len() as i64));
        let token = guard.release(token);
        let token = page_cache::tests::assert_contents(&inode, target, token);
        let token = Inode::put(inode, token);

        // Only the contents of a regular file can be written
        let (result, token) = write(&link, 0, b"x", token).into_parts();
        assert_eq!(result, Err(Errno::EINVAL));

        let (result, token) = symlink(&root, b"empty", b"", cred, token).into_parts();
        assert!(matches!(result, Err(Errno::ENOENT)));
        let (result, token) = symlink(&root, b"long", &[b'x'; PATH_MAX], cred, token).into_parts();
        assert!(matches!(result, Err(Errno::ENAMETOOLONG)));

        let token = link.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn resolve_finds_a_file() {
        let cred = &Credentials::ROOT;
        let mode = Mode::from_bits(0o755);
        let (root, token) = unwrap(mount_root::<RamfsType, _>(
            MountSource::None,
            MountFlags::NONE,
            unsafe { RootToken::forge() },
        ));
        let (dir, token) = unwrap(mkdir(&root, b"sbin", mode, cred, token));
        let (file, token) = unwrap(create(&dir, b"busybox", mode, cred, token));

        let find = |path: &[u8], token| {
            resolve(&root, &root, path, LastSymlink::Follow, cred, token).into_parts()
        };

        let (found, token) = find(b"/sbin/busybox", token);
        let found = found.unwrap_or_else(|error| panic!("{}", error));
        assert!(FsArc::ptr_eq(found.dentry(), file.dentry()));
        let token = found.release(token);

        // Twice, as the first time caches a negative dentry
        let (missing, token) = find(b"sbin/sh", token);
        assert!(matches!(missing, Err(Errno::ENOENT)));
        let (missing, token) = find(b"sbin/sh", token);
        assert!(matches!(missing, Err(Errno::ENOENT)));
        let (below, token) = find(b"sbin/busybox/sh", token);
        assert!(matches!(below, Err(Errno::ENOTDIR)));

        // A cached miss does not stand in the way of a new file
        let (link, token) = unwrap(symlink(&dir, b"sh", b"busybox", cred, token));
        let (found, token) =
            resolve(&root, &dir, b"sh", LastSymlink::Keep, cred, token).into_parts();
        let found = found.unwrap_or_else(|error| panic!("{}", error));
        assert!(FsArc::ptr_eq(found.dentry(), link.dentry()));

        // No handle got lost: `dir` is held here, by its parent and by its
        // children `busybox` and `sh`
        let token = found.release(token);
        assert_eq!(dir.dentry().strong_count(), 4);

        let token = link.release(token);
        let token = file.release(token);
        let token = dir.release(token);
        let _token = root.release(token);
    }

    /// The last handle on a file without a name frees its contents, too.
    #[test]
    fn unlinked_file_is_freed() {
        let (root, token) = unwrap(mount_root::<RamfsType, _>(
            MountSource::None,
            MountFlags::NONE,
            unsafe { RootToken::forge() },
        ));
        let (dir, token) = root.inode(token);
        let (mut locked, token) = dir.lock_dir(token);
        let (inode, token) = unwrap(dir.kind().create(
            &dir,
            &mut locked.locked(),
            b"file",
            Mode::from_bits(0o644),
            token,
        ));
        let token = locked.release(token);

        let data = [7; 3 * crate::fs::PAGE_SIZE];
        let (written, token) = unwrap(page_cache::generic_write(&inode, 0, &data, token));
        assert_eq!(written, data.len());

        let (mut attr, token) = inode.attr(token);
        attr.links = crate::fs::inode::LinkCount::new(0);
        let token = attr.release(token);

        let handles = dir.super_block().strong_count();
        let token = Inode::put(inode, token);
        assert_eq!(dir.super_block().strong_count(), handles - 1);

        let token = Inode::put(dir, token);
        let _token = root.release(token);
    }

    fn mount() -> (Path, RootToken) {
        let token = unsafe { RootToken::forge() };
        unwrap(mount_root::<RamfsType, _>(
            MountSource::None,
            MountFlags::NONE,
            token,
        ))
    }

    /// `mtime` and `ctime` of `file`.
    fn times(file: &Path, token: RootToken) -> ((Time, Time), RootToken) {
        let (inode, token) = file.inode(token);
        let (attr, token) = inode.attr(token);
        let times = (attr.mtime, attr.ctime);
        let token = attr.release(token);
        (times, Inode::put(inode, token))
    }

    /// Sets both times of `file` to [`OLD`], past the VFS.
    fn make_old(file: &Path, token: RootToken) -> RootToken {
        let (inode, token) = file.inode(token);
        let (mut attr, token) = inode.attr(token);
        (attr.mtime, attr.ctime) = (OLD, OLD);
        let token = attr.release(token);
        Inode::put(inode, token)
    }

    const OLD: Time = Time::seconds(7);

    #[test]
    fn create_sets_the_times() {
        let cred = &Credentials::ROOT;
        let mode = Mode::from_bits(0o755);
        let (start, _) = current_time(unsafe { RootToken::forge() });
        let start = start.unwrap();

        let (root, token) = mount();
        let ((mtime, ctime), token) = times(&root, token);
        assert!(mtime >= start && ctime >= start);

        // The new entry and its directory get the same time
        let token = make_old(&root, token);
        let (file, token) = unwrap(create(&root, b"file", mode, cred, token));
        let (new, token) = times(&file, token);
        assert!(new.0 >= start && new.0 == new.1);
        let (parent, token) = times(&root, token);
        assert_eq!(parent, new);

        let token = make_old(&root, token);
        let (dir, token) = unwrap(mkdir(&root, b"dir", mode, cred, token));
        let (new, token) = times(&dir, token);
        assert!(new.0 >= start && new.0 == new.1);
        let (parent, token) = times(&root, token);
        assert_eq!(parent, new);

        // The name is taken, so the directory does not change
        let token = make_old(&root, token);
        let (result, token) = mkdir(&root, b"dir", mode, cred, token).into_parts();
        assert!(matches!(result, Err(Errno::EEXISTS)));
        let (parent, token) = times(&root, token);
        assert_eq!(parent, (OLD, OLD));

        let token = dir.release(token);
        let token = file.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn write_sets_the_times() {
        let mode = Mode::from_bits(0o644);
        let (root, token) = mount();
        let (file, token) = unwrap(create(&root, b"file", mode, &Credentials::ROOT, token));
        let token = make_old(&root, token);
        let token = make_old(&file, token);

        // Nothing written
        let (_, token) = unwrap(write(&file, 0, b"", token));
        let (result, token) = write(&file, u64::MAX, b"x", token).into_parts();
        assert_eq!(result, Err(Errno::EFBIG));
        let (found, token) = times(&file, token);
        assert_eq!(found, (OLD, OLD));

        let (start, token) = current_time(token);
        let (_, token) = unwrap(write(&file, 0, b"data", token));
        let ((mtime, ctime), token) = times(&file, token);
        assert!(mtime >= start.unwrap() && mtime == ctime);

        // Without a change of size, too
        let token = make_old(&file, token);
        let (_, token) = unwrap(write(&file, 0, b"over", token));
        let ((mtime, ctime), token) = times(&file, token);
        assert!(mtime >= start.unwrap() && mtime == ctime);

        // The directory only holds the name
        let (found, token) = times(&root, token);
        assert_eq!(found, (OLD, OLD));

        let token = file.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn setattr_sets_the_status_time_only() {
        let (root, file, token) = files(unsafe { RootToken::forge() });
        let (start, token) = current_time(token);
        let token = make_old(&file, token);

        // Refused, and nothing to change
        let (result, attr, token) = change(&file, mode(0o777), &OTHER, token);
        assert_eq!(result, Err(Errno::EPERM));
        assert_eq!((attr.mtime, attr.ctime), (OLD, OLD));
        let (_, attr, token) = change(&file, AttrChange::default(), &OWNER, token);
        assert_eq!((attr.mtime, attr.ctime), (OLD, OLD));

        let (result, attr, token) = change(&file, mode(0o600), &OWNER, token);
        assert_eq!(result, Ok(()));
        assert_eq!(attr.mtime, OLD);
        assert!(attr.ctime >= start.unwrap());

        // A given `mtime` does not become the `ctime`
        let past = AttrChange {
            mtime: Some(Time::seconds(1)),
            ..AttrChange::default()
        };
        let (_, attr, token) = change(&file, past, &OWNER, token);
        assert_eq!(attr.mtime, Time::seconds(1));
        assert!(attr.ctime >= start.unwrap());

        let token = file.release(token);
        let _token = root.release(token);
    }

    /// Checks size and contents of `file`.
    fn assert_file(file: &Path, expected: &[u8], token: RootToken) -> RootToken {
        let (inode, token) = file.inode(token);
        let (attr, token) = inode.attr(token);
        assert_eq!(attr.size, Filesize::new(expected.len() as i64));
        let token = attr.release(token);
        let token = page_cache::tests::assert_contents(&inode, expected, token);

        Inode::put(inode, token)
    }

    #[test]
    fn paths_hold_their_mount() {
        let (root, token) = mount();
        let sb = root.mount().super_block().clone();
        assert_eq!(root.mount().strong_count(), 1);
        // Held by `root` and its mount
        assert_eq!(root.dentry().strong_count(), 2);

        let mode = Mode::from_bits(0o644);
        let (file, token) = unwrap(create(&root, b"file", mode, &Credentials::ROOT, token));
        assert!(FsArc::ptr_eq(file.mount(), root.mount()));
        assert_eq!(root.mount().strong_count(), 2);

        let token = file.release(token);
        assert_eq!(root.mount().strong_count(), 1);

        // The mount goes with the last path. Left are `sb`, and the inodes of
        // the root and the file, as there is no unmount yet
        assert_eq!(sb.strong_count(), 4);
        let _token = root.release(token);
        assert_eq!(sb.strong_count(), 3);
    }

    #[test]
    fn create_sets_owner_and_type() {
        let (root, token) = mount();
        let all = mode(0o777);
        let (result, _, token) = change(&root, all, &Credentials::ROOT, token);
        assert_eq!(result, Ok(()));

        // The type is that of the operation, whatever the mode says
        let mode = Mode::from_bits(0o040640);
        let (file, token) = unwrap(create(&root, b"file", mode, &OWNER, token));
        let (result, attr, token) = change(&file, AttrChange::default(), &OTHER, token);
        assert_eq!(result, Ok(()));
        assert_eq!(attr.mode.into_bits(), 0o100640);
        assert_eq!((attr.uid, attr.gid), (OWNER.uid, OWNER.gid));

        let token = file.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn create_refuses() {
        let cred = &Credentials::ROOT;
        let mode = Mode::from_bits(0o755);
        let (root, token) = mount();
        let (file, token) = unwrap(create(&root, b"file", mode, cred, token));
        let (dir, mut token) = unwrap(mkdir(&root, b"dir", mode, cred, token));

        let long = [b'x'; crate::fs::NAME_MAX + 1];
        let cases: [(&Path, &[u8], &Credentials, Errno); 8] = [
            (&root, b"file", cred, Errno::EEXISTS),
            (&root, b"dir", cred, Errno::EEXISTS),
            (&root, b"new", &OTHER, Errno::EACCES),
            (&file, b"new", cred, Errno::ENOTDIR),
            (&root, b"", cred, Errno::EINVAL),
            (&root, b"..", cred, Errno::EINVAL),
            (&root, b"dir/new", cred, Errno::EINVAL),
            (&root, &long, cred, Errno::ENAMETOOLONG),
        ];
        for (dir, name, cred, expected) in cases {
            let (result, t) = create(dir, name, mode, cred, token).into_parts();
            assert_eq!(result.err(), Some(expected), "{}", name.escape_ascii());
            token = t;
        }

        // As `rmdir` leaves a directory that is still in use
        let (inode, token) = dir.inode(token);
        let (mut attr, token) = inode.attr(token);
        let links = core::mem::replace(&mut attr.links, crate::fs::inode::LinkCount::new(0));
        let token = attr.release(token);
        let (result, token) = create(&dir, b"new", mode, cred, token).into_parts();
        assert_eq!(result.err(), Some(Errno::ENOENT));
        let (mut attr, token) = inode.attr(token);
        attr.links = links;
        let token = attr.release(token);
        let token = Inode::put(inode, token);

        // Every handle was given up on the way out
        assert_eq!(file.dentry().strong_count(), 2);
        assert_eq!(dir.dentry().strong_count(), 2);
        assert_eq!(root.mount().strong_count(), 3);

        let token = dir.release(token);
        let token = file.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn resolve_walks_a_path() {
        let cred = &Credentials::ROOT;
        let (root, token) = mount();
        let private = Mode::from_bits(0o700);
        let (dir, token) = unwrap(mkdir(&root, b"sbin", private, cred, token));
        let (file, mut token) = unwrap(create(&dir, b"busybox", private, cred, token));

        // From where, path, and where it leads
        let found: [(&Path, &[u8], &Path); 10] = [
            (&dir, b"", &dir),
            (&dir, b".", &dir),
            (&dir, b"busybox", &file),
            (&dir, b"/", &root),
            (&dir, b"/sbin", &dir),
            (&root, b"sbin/", &dir),
            (&root, b"//sbin//.//busybox", &file),
            // Not out of the root
            (&root, b"..", &root),
            (&dir, b"/../..", &root),
            (&dir, b"/../sbin/busybox", &file),
        ];
        for (start, path, expected) in found {
            let (result, t) =
                resolve(&root, start, path, LastSymlink::Follow, cred, token).into_parts();
            let result = result.unwrap_or_else(|error| panic!("{}: {error}", path.escape_ascii()));
            assert!(
                FsArc::ptr_eq(result.dentry(), expected.dentry()),
                "{}",
                path.escape_ascii()
            );
            token = result.release(t);
        }

        let long = [b'x'; crate::fs::NAME_MAX + 1];
        let refused: [(&[u8], &Credentials, Errno); 5] = [
            (b"missing/busybox", cred, Errno::ENOENT),
            (b"sbin/busybox/", cred, Errno::ENOTDIR),
            (b"sbin/busybox/.", cred, Errno::ENOTDIR),
            (b"sbin/busybox", &OTHER, Errno::EACCES),
            (&long, cred, Errno::ENAMETOOLONG),
        ];
        for (path, cred, expected) in refused {
            let (result, t) =
                resolve(&root, &root, path, LastSymlink::Follow, cred, token).into_parts();
            assert_eq!(result.err(), Some(expected), "{}", path.escape_ascii());
            token = t;
        }

        // No search permission is needed for the directory found itself
        let (result, token) =
            resolve(&root, &root, b"sbin", LastSymlink::Follow, &OTHER, token).into_parts();
        let token = result.expect("Only `/` is searched").release(token);

        assert_eq!(root.mount().strong_count(), 3);
        let token = file.release(token);
        let token = dir.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn resolve_parent_splits_off_the_name() {
        let cred = &Credentials::ROOT;
        let mode = Mode::from_bits(0o755);
        let (root, token) = mount();
        let (dir, token) = unwrap(mkdir(&root, b"sbin", mode, cred, token));
        let (file, mut token) = unwrap(create(&dir, b"busybox", mode, cred, token));

        // From where, path, directory and name. The name need not exist
        let found: [(&Path, &[u8], &Path, &[u8]); 5] = [
            (&dir, b"new", &dir, b"new"),
            (&dir, b"/new", &root, b"new"),
            (&root, b"sbin/new", &dir, b"new"),
            (&root, b"/sbin//new//", &dir, b"new"),
            (&root, b"sbin/busybox", &dir, b"busybox"),
        ];
        for (start, path, parent, name) in found {
            let ((result, found), t) = unwrap(resolve_parent(&root, start, path, cred, token));
            assert!(FsArc::ptr_eq(result.dentry(), parent.dentry()));
            assert_eq!(found, name);
            token = result.release(t);
        }

        let refused: [(&[u8], Errno); 7] = [
            (b"", Errno::EINVAL),
            (b"/", Errno::EINVAL),
            (b".", Errno::EINVAL),
            (b"sbin/..", Errno::EINVAL),
            (b"sbin/./", Errno::EINVAL),
            (b"missing/new", Errno::ENOENT),
            (b"sbin/busybox/new", Errno::ENOTDIR),
        ];
        for (path, expected) in refused {
            let (result, t) = resolve_parent(&root, &root, path, cred, token).into_parts();
            assert_eq!(result.err(), Some(expected), "{}", path.escape_ascii());
            token = t;
        }

        let token = file.release(token);
        let token = dir.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn write_spans_pages() {
        const PAGE: usize = crate::fs::PAGE_SIZE;

        let (root, token) = mount();
        let mode = Mode::from_bits(0o644);
        let (file, token) = unwrap(create(&root, b"file", mode, &Credentials::ROOT, token));

        // A gap at the start, a page as a whole, and a part of the last one
        let start = PAGE - 10;
        let data: std::vec::Vec<u8> = (0..2 * PAGE).map(|i| (i % 251) as u8 + 1).collect();
        let (written, token) = unwrap(write(&file, start as u64, &data, token));
        assert_eq!(written, data.len());

        let mut expected = std::vec![0; start];
        expected.extend_from_slice(&data);
        let token = assert_file(&file, &expected, token);

        // Within the file: keeps the rest, and the size
        let (written, token) = unwrap(write(&file, PAGE as u64 - 2, b"over", token));
        assert_eq!(written, 4);
        expected[PAGE - 2..PAGE + 2].copy_from_slice(b"over");
        let token = assert_file(&file, &expected, token);

        // Behind the end, with a whole page nobody has written
        let end = 5 * PAGE;
        let (written, token) = unwrap(write(&file, end as u64, b"end", token));
        assert_eq!(written, 3);
        expected.resize(end, 0);
        expected.extend_from_slice(b"end");
        let token = assert_file(&file, &expected, token);

        // Nothing to write does not grow the file
        let (written, token) = unwrap(write(&file, 10 * PAGE as u64, b"", token));
        assert_eq!(written, 0);
        let token = assert_file(&file, &expected, token);

        let token = file.release(token);
        let _token = root.release(token);
    }

    #[test]
    fn write_stops_at_the_largest_size() {
        let (root, token) = mount();
        let mode = Mode::from_bits(0o644);
        let (file, mut token) = unwrap(create(&root, b"file", mode, &Credentials::ROOT, token));
        let limit = i64::MAX as u64;

        for pos in [limit, u64::MAX] {
            let (result, t) = write(&file, pos, b"x", token).into_parts();
            assert_eq!(result, Err(Errno::EFBIG));
            let (result, t) = write(&file, pos, b"", t).into_parts();
            assert_eq!(result, Ok(0));
            token = t;
        }
        let token = assert_file(&file, b"", token);

        // As much as fits
        let (written, token) = unwrap(write(&file, limit - 1, b"xyz", token));
        assert_eq!(written, 1);
        let (_, attr, token) = change(&file, AttrChange::default(), &OWNER, token);
        assert_eq!(attr.size, Filesize::new(i64::MAX));

        let (result, token) = write(&root, 0, b"x", token).into_parts();
        assert_eq!(result, Err(Errno::EISDIR));

        let token = file.release(token);
        let _token = root.release(token);
    }

    /// What a new group does to the set-group-ID bit, where it does not lend
    /// the rights of the group.
    #[test]
    fn new_group_keeps_other_set_id_bits() {
        let (root, token) = mount();
        let (inode, token) = root.inode(token);
        let (guard, token) = inode.attr(token);
        let attr = *guard;
        let token = guard.release(token);
        let token = Inode::put(inode, token);
        let _token = root.release(token);

        let group = AttrChange {
            gid: Some(OTHER.gid),
            ..AttrChange::default()
        };
        let new_mode = |bits| {
            let attr = InodeAttr {
                mode: Mode::from_bits(bits),
                ..attr
            };
            let change = check_change(&group, &attr, &Credentials::ROOT).unwrap();
            change.mode.map(Mode::into_bits)
        };

        assert_eq!(new_mode(0o106755), Some(0o100755));
        // Not executable by the group: the bit asks for mandatory locks
        assert_eq!(new_mode(0o102644), Some(0o102644));
        // On a directory, it hands its group on
        assert_eq!(new_mode(0o042755), None);
    }
}
