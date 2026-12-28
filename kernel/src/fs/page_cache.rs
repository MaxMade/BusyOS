//! The page cache: the contents of files, and reading and writing them.
//!
//! Every inode has an [`AddressSpace`] with its cached folios, each of one or
//! more pages. The functions here read, write and truncate a file on top of it,
//! for every filesystem alike: a filesystem only fills and stores single
//! folios, see [`AddressSpaceOps`]. For a filesystem in memory the cache is the
//! storage.
//!
//! # Folios
//!
//! A folio is the unit of the cache: there is one lock, one set of flags and
//! one entry in the map for all of its pages. Large folios save memory and
//! time for large files, and single pages suit small ones, so both may occur
//! in the same file. The folios of a file never overlap, and a page without
//! one is not cached. Writing asks for single pages so far.
//!
//! # Locking
//!
//! From the top: the writers' lock of the inode, the folio map (briefly, to
//! find or add a folio), a folio, the attributes (briefly). A reader takes no
//! writers' lock, and sees the new size only once the data is in the folios.
//!
//! [`AddressSpaceOps`]: super::AddressSpaceOps

// TODO: remove once the functions below are implemented.
#![allow(unused_variables, dead_code)]

use core::{
    cmp::min,
    sync::atomic::{AtomicU8, Ordering},
};

use crate::{
    fs::{
        AddressSpaceOps, FS_ALLOC, Folio, FolioOrder, FolioRange, FolioToken, FsAlloc, FsArc,
        FsResult, Inode, IoToken, MappingToken, PAGE_SIZE, current_time, inode::Filesize,
    },
    kernel::{
        btreemap::BTreeMap,
        locking::mutex::{FolioMutex, PageCacheMutex},
        tresult::TResult,
    },
    user::errno::Errno,
};

/// The cached contents of an inode: its folios, by the pages they cover.
///
/// Will also hold, once there is something to write back to: the count of
/// dirty folios and the last write-back error.
pub struct AddressSpace {
    /// The ranges never overlap. Search a page with [`FolioRange::locate`].
    folios: PageCacheMutex<BTreeMap<FolioRange, FsArc<CachedFolio>, FsAlloc>>,
}

/// One folio of an [`AddressSpace`], with its state.
pub struct CachedFolio {
    /// [`UPTODATE`](Self::UPTODATE) and [`DIRTY`](Self::DIRTY), for all of its
    /// pages. Changed with the folio locked.
    flags: AtomicU8,
    /// The contents. The lock is the folio lock, held during I/O.
    folio: FolioMutex<Folio>,
}

impl CachedFolio {
    /// The contents are valid. Without it, the folio is still to be read.
    pub const UPTODATE: u8 = 1 << 0;
    /// The contents are newer than the storage.
    pub const DIRTY: u8 = 1 << 1;

    /// Frees the folio.
    fn release<T: FolioToken>(self, token: T) -> T {
        let CachedFolio { mut folio, .. } = self;

        let token = folio.free_nodes(token);
        folio.into_inner().release(token)
    }

    /// Copies the start of `buf` to `pos` in the file, as much as fits in the
    /// folio, and returns how much that was. `folio` is its locked contents.
    fn fill<T: FolioToken>(
        &self,
        inode: &Inode,
        folio: &mut Folio,
        pos: u64,
        buf: &[u8],
        token: T,
    ) -> FsResult<usize, T> {
        let size = folio.range().order().size();
        let start = (pos - folio.pos()) as usize;
        let count = min(buf.len(), size - start);
        let range = start..start + count;
        let mut token = token;

        // Keep what is not overwritten. `Relaxed`, as the folio is locked
        let uptodate = self.flags.load(Ordering::Relaxed) & Self::UPTODATE != 0;
        if !uptodate && count < size {
            ((), token) = inode.kind.read_folio(inode, folio, token)?;
            self.flags.fetch_or(Self::UPTODATE, Ordering::Relaxed);
        }

        let ((), token) = inode.kind.write_begin(inode, range.clone(), folio, token)?;
        folio.bytes_mut()[range.clone()].copy_from_slice(&buf[..count]);

        // The contents are valid now, whatever `write_end` says
        let mut flags = Self::UPTODATE;
        if inode.kind.dirty_folio(inode, folio) {
            flags |= Self::DIRTY;
        }
        self.flags.fetch_or(flags, Ordering::Relaxed);

        let ((), token) = inode.kind.write_end(inode, range, folio, token)?;
        TResult::Ok((count, token))
    }
}

impl AddressSpace {
    /// An address space without folios. Allocates nothing.
    pub const fn new() -> Self {
        Self {
            folios: PageCacheMutex::new(BTreeMap::new_in(super::FS_ALLOC)),
        }
    }

    /// The folio that holds page `index`, of whatever size, added to the cache
    /// if there is none yet. A new one is all zeros and not up to date.
    ///
    /// `order` is a wish for the size of a new folio, which may turn out
    /// smaller. So look at [`Folio::range`] for the pages it has.
    ///
    /// Give the handle up with [`put_folio`](Self::put_folio).
    ///
    /// # Errors
    ///
    /// [`Errno::ENOMEM`], if there is no memory for a single page either.
    pub fn folio<T: MappingToken>(
        &self,
        index: u64,
        order: FolioOrder,
        token: T,
    ) -> FsResult<FsArc<CachedFolio>, T> {
        let (mut cache, token) = self.folios.acquire(token);

        // Cache hit: Found cached entry
        if let Some((_, cached_folio)) = cache.find(|range| range.locate(index)) {
            let cached_folio = cached_folio.clone();
            let token = cache.release(token);
            return FsResult::Ok((cached_folio, token));
        }

        // Cache miss: Allocate the entry first, as a folio must not be dropped if
        // there is no memory for it
        let (result, mut token) = FsArc::try_new_uninit_in(FS_ALLOC, token).into_parts();
        let entry = match result {
            Ok(entry) => entry,
            Err(error) => {
                let token = cache.release(token);
                return FsResult::Err((error.into(), token));
            }
        };

        // Allocate fresh folio, the largest that fits between the cached ones
        // and that there is memory for
        let mut order = order;
        let folio = loop {
            let range = FolioRange::containing(index, order);

            // No folio holds page `index`, so one that overlaps starts in `range`
            let is_free = cache
                .find(|cached| range.locate(cached.start()).reverse())
                .is_none();
            if is_free {
                let (result, t) = Folio::try_new_zeroed(range, token).into_parts();
                token = t;
                if let Ok(folio) = result {
                    break folio;
                }
            }

            let Some(smaller) = order.smaller() else {
                // No smaller size left: abort...
                let token = entry.release(token);
                let token = cache.release(token);
                return FsResult::Err((Errno::ENOMEM, token));
            };
            order = smaller;
        };

        // Create a new cached folio
        let range = folio.range();
        let cached_folio = entry.init(CachedFolio {
            flags: AtomicU8::new(0),
            folio: FolioMutex::new(folio),
        });

        // Add it to the cache. After an error, only the clone is dropped
        let (result, token) = cache
            .try_insert(range, cached_folio.clone(), token)
            .into_parts();
        let token = cache.release(token);

        match result {
            Ok(previous) => {
                assert!(previous.is_none());
                FsResult::Ok((cached_folio, token))
            }
            Err(error) => {
                let token = Self::put_folio(cached_folio, token);
                FsResult::Err((error.into(), token))
            }
        }
    }

    /// Gives a handle on a folio up, and frees the folio if it was the last,
    /// which happens only once it is out of the cache: the cache holds one, too.
    pub fn put_folio<T: MappingToken>(folio: FsArc<CachedFolio>, token: T) -> T {
        // Of several threads that give up a handle at once, exactly one gets
        // the folio
        let (folio, token) = FsArc::into_inner(folio, token);

        match folio {
            Some(folio) => folio.release(token),
            None => token,
        }
    }

    /// Drops every folio, when the inode is dropped from memory. Dirty folios
    /// have been written back before.
    pub fn release<T: MappingToken>(self, token: T) -> T {
        let Self { mut folios } = self;
        let mut token = folios.free_nodes(token);
        let mut folios = folios.into_inner();

        loop {
            let Some(range) = folios.keys().next().copied() else {
                return token;
            };
            let (folio, t) = folios.remove(&range, token);
            token = Self::put_folio(folio.expect("The key was just found"), t);
        }
    }
}

impl Default for AddressSpace {
    fn default() -> Self {
        Self::new()
    }
}

/// Reads from `inode` at `pos` into `buf`, and returns how much was read: less
/// than asked for at the end of the file, zero past it.
///
/// # Implementing
///
/// Take the size from the attributes. Until all is read: find or add the folio
/// at the position, lock it, fill it with
/// [`read_folio`](super::AddressSpaceOps::read_folio) if it is not up to date,
/// copy, and continue behind the folio.
///
/// # Errors
///
/// As `read_folio`, if nothing was read before the error.
pub fn generic_read<T: MappingToken>(
    inode: &Inode,
    pos: u64,
    buf: &mut [u8],
    token: T,
) -> FsResult<usize, T> {
    todo!("generic_read")
}

/// Writes `buf` to `inode` at `pos`, and returns how much was written. Grows
/// the file if needed; a gap before `pos` reads as zeros. Sets `mtime` and
/// `ctime`, unless nothing was written.
///
/// # Errors
///
/// If nothing was written before the error: [`Errno::EFBIG`] beyond the largest
/// file size, [`Errno::ENOMEM`] without memory for a folio, or as
/// [`read_folio`](super::AddressSpaceOps::read_folio),
/// [`write_begin`](super::AddressSpaceOps::write_begin) and
/// [`write_end`](super::AddressSpaceOps::write_end).
pub fn generic_write<T: IoToken>(
    inode: &Inode,
    pos: u64,
    buf: &[u8],
    token: T,
) -> FsResult<usize, T> {
    // The largest file size is that of a signed offset
    let limit = i64::MAX as u64;
    if pos >= limit && !buf.is_empty() {
        return TResult::Err((Errno::EFBIG, token));
    }
    let len = min(buf.len() as u64, limit.saturating_sub(pos)) as usize;
    let buf = &buf[..len];

    // Lock out other writers
    let (writers, token) = inode.io.acquire(token);

    let mut token = token;
    let mut written = 0;
    let mut error = None;

    while written < buf.len() {
        let (result, t) =
            write_to_folio(inode, pos + written as u64, &buf[written..], token).into_parts();
        token = t;

        match result {
            Ok(count) => written += count,
            Err(e) => {
                error = Some(e);
                break;
            }
        }
    }

    // Only now, as a reader must not see the new size before the data
    if written > 0 {
        let end = (pos + written as u64) as i64;
        let (now, t) = current_time(token);
        let (mut attr, t) = inode.attr(t);
        if end > attr.size.raw() {
            attr.size = Filesize::new(end);
        }
        if let Some(now) = now {
            attr.mtime = now;
            attr.ctime = now;
        }
        token = attr.release(t);
    }

    let token = writers.release(token);

    match error {
        Some(error) if written == 0 => TResult::Err((error, token)),
        _ => TResult::Ok((written, token)),
    }
}

/// Writes the start of `buf` to the folio at `pos`, as much as fits in it, and
/// returns how much that was. The caller holds the writers' lock.
fn write_to_folio<T: MappingToken>(
    inode: &Inode,
    pos: u64,
    buf: &[u8],
    token: T,
) -> FsResult<usize, T> {
    let index = pos / PAGE_SIZE as u64;
    let (cached, token) = inode.mapping.folio(index, FolioOrder::SINGLE, token)?;

    let (mut folio, token) = cached.folio.acquire(token);
    let (result, token) = cached.fill(inode, &mut folio, pos, buf, token).into_parts();
    let token = folio.release(token);

    let token = AddressSpace::put_folio(cached, token);
    TResult::from_parts(result, token)
}

/// Changes the size of `inode`: drops the contents past a smaller one, and
/// reads as zeros up to a larger one.
///
/// # Implementing
///
/// 1. Take the writers' lock of the inode.
/// 2. Ask [`InodeOps::setattr`](super::InodeOps::setattr), then set the size,
///    `mtime` and `ctime`.
/// 3. Take the folios past the end out of the cache, after
///    [`invalidate_folio`](super::AddressSpaceOps::invalidate_folio), and zero
///    the rest of a folio the end lies in. That one stays as large as it is.
pub fn generic_truncate<T: IoToken>(inode: &Inode, size: Filesize, token: T) -> FsResult<(), T> {
    todo!("generic_truncate")
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::kernel::locking::RootToken;

    fn order(order: u8) -> FolioOrder {
        FolioOrder::new(order).unwrap()
    }

    /// The folio that holds page `index`, as its first page and its number of
    /// pages, and a handle on it.
    fn folio(
        mapping: &AddressSpace,
        index: u64,
        order: FolioOrder,
        token: RootToken,
    ) -> ((u64, u64), FsArc<CachedFolio>, RootToken) {
        let TResult::Ok((cached, token)) = mapping.folio(index, order, token) else {
            panic!("Out of memory");
        };
        let (folio, token) = cached.folio.acquire(token);
        let range = folio.range();
        let token = folio.release(token);

        ((range.start(), range.order().pages()), cached, token)
    }

    #[test]
    fn folio_is_cached() {
        let token = unsafe { RootToken::forge() };
        let mapping = AddressSpace::new();

        let (range, first, token) = folio(&mapping, 6, order(2), token);
        assert_eq!(range, (4, 4));
        assert_eq!(first.flags.load(Ordering::Relaxed), 0);
        assert_eq!(first.strong_count(), 2);

        // Another page of the same folio, whatever the order
        let (_, second, token) = folio(&mapping, 5, FolioOrder::SINGLE, token);
        assert!(FsArc::ptr_eq(&first, &second));

        let token = AddressSpace::put_folio(second, token);
        assert_eq!(first.strong_count(), 2);

        // Freed with the last handle, after it has left the cache
        let token = mapping.release(token);
        assert_eq!(first.strong_count(), 1);
        let _token = AddressSpace::put_folio(first, token);
    }

    #[test]
    fn folios_do_not_overlap() {
        let mut token = unsafe { RootToken::forge() };
        let mapping = AddressSpace::new();

        // Page, order asked for, and the folio expected
        let steps = [
            (5, 0, (5, 1)),
            // Pages 0 to 7 would hold page 5
            (1, 3, (0, 4)),
            // Pages 4 to 7 and 4 to 5 would, too
            (4, 3, (4, 1)),
            (7, 3, (6, 2)),
            // Apart from the others
            (8, 3, (8, 8)),
            (31, 4, (16, 16)),
        ];
        for (index, wish, expected) in steps {
            let (range, cached, t) = folio(&mapping, index, order(wish), token);
            assert_eq!(range, expected, "Page {index}");
            token = AddressSpace::put_folio(cached, t);
        }

        let _token = mapping.release(token);
    }

    /// Checks the start of `inode`, for files of single pages. Without its size,
    /// and a page that is not cached counts as zeros.
    pub fn assert_contents(inode: &Inode, expected: &[u8], token: RootToken) -> RootToken {
        let mut token = token;

        for (index, expected) in expected.chunks(PAGE_SIZE).enumerate() {
            let (_, cached, t) = folio(&inode.mapping, index as u64, FolioOrder::SINGLE, token);
            let (guard, t) = cached.folio.acquire(t);
            // Not `assert_eq`, which would print the whole page
            assert!(
                &guard.bytes()[..expected.len()] == expected,
                "Page {index} differs"
            );
            let t = guard.release(t);
            token = AddressSpace::put_folio(cached, t);
        }

        token
    }
}
