//! A fair mutex whose waiters block rather than spin, with a level in the
//! locking hierarchy.
//!
//! Lives below [`locking`](super), as it mints its level tokens itself rather
//! than through [`Lock`](super::Lock): taking it may sleep, which acquires the
//! scheduler's lock, so acquiring and releasing it take a token that also
//! reaches [`level::Scheduler`].

use crate::kernel::tresult::TResult;
use core::{
    cell::UnsafeCell,
    marker::PhantomData,
    ops::{Deref, DerefMut},
    sync::atomic::{AtomicIsize, Ordering as AtomicOrdering},
};

use kernel_derive::lock_id;

use super::{
    Above, CanAcquire, Exclusive, LockId, MemoryManagementLevelID, PreviousToken, SchedulerLevelID,
    Token, level, lock_order,
};
use crate::{
    kernel::{
        arc::Arc,
        compiler::likely::{likely, unlikely},
        linked_list::{LinkedList, Node},
        ticketlock::{ThreadTicketlock, Ticketlock},
    },
    mem::{cache::Cache, heap::Heap},
    sched::{
        scheduler::{CURRENT, Scheduler, SchedulerDriver},
        thread::Thread,
    },
};

/// How often [`Mutex::acquire`] tries to take the mutex before it blocks.
const SPIN_ITERATIONS: usize = 1024;

/// The threads blocked in [`Mutex::acquire`], in the order they blocked.
///
/// The nodes come from a [`Cache`], as in the run queue, so that blocking and
/// waking reuse the node just freed instead of going to the heap.
type WaitQueue = LinkedList<Arc<Thread>, Cache<Node<Arc<Thread>>, Heap>>;

/// What the slow path of [`Mutex::lock`] found under the scheduler's lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    /// The mutex was free after all and is taken.
    Acquired,
    /// The thread is queued and blocks, until a [`Mutex::unlock`] hands the
    /// mutex over.
    Blocked,
    /// The thread could not be queued for lack of memory, and tries again.
    OutOfMemory,
}

#[lock_id(DirOp)]
pub struct MutexDirOpID;

#[lock_id(Dentry)]
pub struct MutexDentryID;

#[lock_id(InodeCache)]
pub struct MutexInodeCacheID;

#[lock_id(InodeIo)]
pub struct MutexInodeIoID;

#[lock_id(PageCache)]
pub struct MutexPageCacheID;

#[lock_id(Folio)]
pub struct MutexFolioID;

#[lock_id(InodeAttr)]
pub struct MutexInodeAttrID;

#[lock_id(Driver)]
pub struct MutexDriverID;

/// A fair mutex around a `T`, as a blocking lock at the level of `Id`.
///
/// [`acquire`](Mutex::acquire) returns a `(guard, token)` pair, as
/// [`Lock::acquire`](super::Lock::acquire) does, and the guard's `release`
/// consumes both. A thread that finds the mutex taken spins for a while, and
/// then blocks until the holder hands the mutex over.
///
/// Only the levels above [`level::Scheduler`] may sleep. Of those, all but
/// `Epilogue` have a lock identity here: the top of the hierarchy could only
/// be taken with a bare root token.
///
/// # Fairness
///
/// A semaphore with a single unit: the counter is one while the mutex is
/// free, and minus the threads committed to block while it is taken. A
/// blocking thread takes the mutex from the counter in advance, and a release
/// that finds the counter negative hands the mutex straight to the thread
/// that has waited longest, instead of freeing it. The mutex thus never shows
/// as free while threads wait, and a thread that comes later, spinning or
/// not, cannot take it from them.
///
/// The decrement of a blocking thread and its queueing are one step under
/// the queue's lock, so a release that saw the decrement finds the thread
/// queued once it has the lock, and the scheduler's lock waits for the thread
/// to have stopped running, see [`Scheduler::try_block`].
///
/// # Two mutexes of one level
///
/// A thread holds at most one lock per level, as acquiring one consumes the
/// token for the level. [`lock_double`](Mutex::lock_double) is the one
/// exception: it takes two mutexes of the same identity in one step, always
/// the one at the lower address first. Nobody ever waits for a mutex while
/// holding one of the same level at a higher address, so no cycle of waiting
/// threads can form.
pub struct Mutex<T, Id: LockId> {
    /// One while free, minus the threads committed to block while taken.
    counter: AtomicIsize,
    /// The blocked threads, each holding a handle on itself until a release
    /// takes it out to wake it.
    waiting: ThreadTicketlock<WaitQueue>,
    /// The value the mutex protects.
    data: UnsafeCell<T>,
    _id: PhantomData<Id>,
}

// SAFETY: sending the mutex sends the T inside it.
unsafe impl<T: Send, Id: LockId> Send for Mutex<T, Id> {}

// SAFETY: only exclusive guards exist, which allow moving values out via
// `&mut T` (T: Send). Identical bounds to std's Mutex.
unsafe impl<T: Send, Id: LockId> Sync for Mutex<T, Id> {}

impl<T, Id> Mutex<T, Id>
where
    Id: LockId,
    Id::Level: Above<level::Scheduler>,
{
    /// Creates an unlocked mutex around `value`.
    ///
    /// Allocates nothing.
    pub const fn new(value: T) -> Self {
        Self {
            counter: AtomicIsize::new(1),
            waiting: ThreadTicketlock::new(Ticketlock::new(), LinkedList::new_in(Cache::new())),
            data: UnsafeCell::new(value),
            _id: PhantomData,
        }
    }

    /// Frees the memory that blocking on the mutex has allocated.
    ///
    /// The mutex keeps the nodes of its queue for reuse, and cannot free them
    /// when dropped. So call this before dropping a mutex that threads may have
    /// waited for. It stays usable.
    ///
    /// `&mut self` proves no guards exist, and that nobody waits.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned.
    pub fn free_nodes<Token>(&mut self, token: Token) -> Token
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        let waiting = core::mem::replace(self.waiting.get_mut(), LinkedList::new_in(Cache::new()));

        waiting.into_allocator().clear(token)
    }

    /// Consumes the mutex, returning the inner value.
    ///
    /// Safe without a token: `self` by value proves no guards exist.
    ///
    /// # Panics
    ///
    /// If a thread has ever waited for the mutex. Call
    /// [`free_nodes`](Self::free_nodes) first, unless that is ruled out.
    pub fn into_inner(self) -> T {
        self.data.into_inner()
    }

    /// Returns a raw pointer to the underlying data, without locking, see
    /// [`Lock::data_ptr`](super::Lock::data_ptr).
    pub const fn data_ptr(&self) -> *mut T {
        self.data.get()
    }

    /// Returns a mutable reference to the underlying data.
    ///
    /// The mutable borrow statically guarantees no guard exists, so no
    /// locking needs to take place.
    pub const fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }

    /// Exclusive access, blocking until the mutex is free.
    ///
    /// Returns the data guard and the target-level token as a pair. Release
    /// them together via [`MutexGuard::release`].
    ///
    /// Must be called on the epilogue level, as all kernel code, see
    /// [`Epilogue`](crate::kernel::handler::Epilogue).
    ///
    /// # Panics
    ///
    /// If no scheduler has registered.
    pub fn acquire<From>(&self, token: From) -> (MutexGuard<'_, T, Id>, Token<Id, From, Exclusive>)
    where
        From:
            CanAcquire<Id::Level> + CanAcquire<<SchedulerLevelID as LockId>::Level> + PreviousToken,
    {
        // The token is embedded in the type of the forged one from here on.
        core::mem::forget(self.lock(token));

        // SAFETY: the mutex has just been taken.
        let token = unsafe { Token::forge() };

        (MutexGuard { mutex: self }, token)
    }

    /// Exclusive access to two mutexes at once, blocking until both are held.
    ///
    /// Locks in the order of their addresses, whichever way round they are
    /// passed, so two threads that take the same two cannot deadlock.
    /// [`MutexDoubleGuard::first`] and [`MutexDoubleGuard::second`] follow the
    /// arguments, not that order.
    ///
    /// `first` and `second` may be the same mutex. It is then locked once,
    /// and there is no second value.
    ///
    /// Returns one token for both: only [`MutexDoubleGuard::release`] gives them
    /// up, together. As with [`acquire`](Mutex::acquire), must be called on
    /// the epilogue level.
    ///
    /// # Panics
    ///
    /// If no scheduler has registered.
    pub fn lock_double<'a, From>(
        first: &'a Self,
        second: &'a Self,
        token: From,
    ) -> (MutexDoubleGuard<'a, T, Id>, Token<Id, From, Exclusive>)
    where
        From:
            CanAcquire<Id::Level> + CanAcquire<<SchedulerLevelID as LockId>::Level> + PreviousToken,
    {
        let second = (!core::ptr::eq(first, second)).then_some(second);

        let (low, high) = lock_order(first, second);
        let mut token = low.lock(token);
        if let Some(high) = high {
            token = high.lock(token);
        }

        // The token is embedded in the type of the forged one from here on.
        core::mem::forget(token);

        // SAFETY: the mutexes, both of identity `Id`, have just been taken.
        let token = unsafe { Token::forge() };

        (MutexDoubleGuard { first, second }, token)
    }

    /// Takes the mutex, blocking until it is free.
    ///
    /// Tries to take it for [`SPIN_ITERATIONS`] rounds first, with nothing
    /// but the counter. Then decides under the scheduler's lock, see
    /// [`Scheduler::try_block`]: takes it if it has come free by now, and
    /// blocks otherwise, behind every thread already blocked, until an
    /// [`unlock`](Mutex::unlock) hands it over. If the thread cannot be
    /// queued for lack of memory, it starts over.
    ///
    /// A caller with an [`Init`](super::Init) token, from start-up, and an
    /// idle thread never block, but spin until the mutex is free, as on a
    /// spinlock.
    fn lock<From>(&self, token: From) -> From
    where
        From: CanAcquire<<SchedulerLevelID as LockId>::Level> + PreviousToken,
    {
        let mut token = token;

        loop {
            // Fast path: spin trying to take the mutex. The counter is not
            // positive while threads wait, so this never overtakes them.
            for _ in 0..SPIN_ITERATIONS {
                if self.counter.load(AtomicOrdering::Relaxed) <= 0 {
                    core::hint::spin_loop();
                    continue;
                }

                if likely(
                    self.counter
                        .compare_exchange_weak(
                            1,
                            0,
                            AtomicOrdering::Acquire,
                            AtomicOrdering::Relaxed,
                        )
                        .is_ok(),
                ) {
                    return token;
                }
            }

            // Only a thread that may stop running can block: not start-up,
            // which holds an init token, as the core does not run threads
            // yet, and not an idle thread, which must always stay runnable.
            // Those keep spinning, as on a spinlock, until the holder,
            // running on another core or scheduled there, releases the mutex.
            if From::INIT || unlikely(CURRENT.with(|current| current.is_idle())) {
                continue;
            }

            // Slow path: block until the mutex is handed over.
            let (scheduler, t) = match SchedulerDriver::get(token) {
                (Some(scheduler), t) => (scheduler, t),
                (None, _) => panic!("Trying to acquire mutex without a scheduler"),
            };

            // Decide under the scheduler's lock whether the mutex came free
            // after all, or the thread blocks.
            let mut wait = Wait::OutOfMemory;
            token = scheduler.try_block(t, |current, token| {
                let (mut waiting, token) = self.waiting.acquire(token);

                // Take the mutex in advance: either while free, or the
                // hand-over of a release to come, see `Mutex`.
                if self.counter.fetch_sub(1, AtomicOrdering::Acquire) > 0 {
                    wait = Wait::Acquired;
                    return (false, waiting.release(token));
                }

                match waiting.try_push_back(current.clone(), token) {
                    TResult::Ok(((), token)) => {
                        wait = Wait::Blocked;
                        (true, waiting.release(token))
                    }
                    TResult::Err((_, token)) => {
                        // The handle is dropped with the failed push.
                        // `CURRENT` holds another, so it was not the last one.
                        //
                        // Undo the decrement. A release that saw it and waits
                        // for the lock finds either another thread to hand
                        // over to, or, with the queue empty, the mutex freed
                        // by this.
                        self.counter.fetch_add(1, AtomicOrdering::Relaxed);
                        wait = Wait::OutOfMemory;
                        (false, waiting.release(token))
                    }
                }
            });

            // The registered scheduler keeps a handle of its own.
            drop(scheduler);

            match wait {
                // A blocked thread is woken with the mutex handed over, see
                // `unlock`.
                Wait::Acquired | Wait::Blocked => return token,
                Wait::OutOfMemory => continue,
            }
        }
    }

    /// Releases the mutex, handing it straight to the thread that has been
    /// blocked in [`lock`](Mutex::lock) for longest, if any, and waking it.
    ///
    /// # Panics
    ///
    /// If a thread is to be woken without a scheduler, or cannot be queued to
    /// run for lack of memory.
    fn unlock<From>(&self, token: From) -> From
    where
        From: CanAcquire<<SchedulerLevelID as LockId>::Level> + PreviousToken,
    {
        // Not negative: nobody waits, and the mutex is free now.
        if likely(self.counter.fetch_add(1, AtomicOrdering::Release) >= 0) {
            return token;
        }

        // Negative: a thread has taken the mutex in advance, and is queued by
        // the time the lock is free, see `Mutex`.
        let (mut waiting, token) = self.waiting.acquire(token);
        let (thread, token) = waiting.pop_front(token);
        let token = waiting.release(token);

        // Empty only if the thread that took the mutex in advance could not
        // be queued: it undid that, and with it, the mutex is free.
        let Some(thread) = thread else {
            return token;
        };

        let (scheduler, token) = match SchedulerDriver::get(token) {
            (Some(scheduler), token) => (scheduler, token),
            (None, _) => panic!("Trying to wake thread blocked on mutex without a scheduler"),
        };

        match scheduler.enqueue(thread, token) {
            TResult::Ok(((), token)) => token,
            TResult::Err((error, _)) => panic!("Unable to wake thread blocked on mutex: {}", error),
        }
    }
}

/// Exclusive data guard of a [`Mutex`]. Dereferences to `T` (mutably).
///
/// Release explicitly via [`MutexGuard::release`], together with the level
/// token.
pub struct MutexGuard<'a, T, Id>
where
    Id: LockId,
    Id::Level: Above<level::Scheduler>,
{
    mutex: &'a Mutex<T, Id>,
}

impl<'a, T, Id> MutexGuard<'a, T, Id>
where
    Id: LockId,
    Id::Level: Above<level::Scheduler>,
{
    /// Unlocks, consuming the guard and the level token, recovering the
    /// previous-level token, and waking the thread that has waited longest,
    /// if any.
    ///
    /// # Panics
    ///
    /// If a thread is to be woken without a scheduler, or cannot be queued to
    /// run for lack of memory.
    pub fn release<P>(self, token: Token<Id, P, Exclusive>) -> P
    where
        P: CanAcquire<<SchedulerLevelID as LockId>::Level> + PreviousToken,
    {
        core::mem::forget(token);

        // SAFETY: the consumed token proves the mutex is held and that
        // nothing below it is any more; `P` was embedded at acquire time and
        // is still held by this thread.
        let previous = unsafe { P::forge_previous() };

        self.mutex.unlock(previous)
    }
}

impl<'a, T, Id> Deref for MutexGuard<'a, T, Id>
where
    Id: LockId,
    Id::Level: Above<level::Scheduler>,
{
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: exclusive hold for the guard's lifetime.
        unsafe { &*self.mutex.data.get() }
    }
}

impl<'a, T, Id> DerefMut for MutexGuard<'a, T, Id>
where
    Id: LockId,
    Id::Level: Above<level::Scheduler>,
{
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: exclusive hold; `&mut self` ensures uniqueness.
        unsafe { &mut *self.mutex.data.get() }
    }
}

/// Exclusive data guard of two mutexes, see [`Mutex::lock_double`].
///
/// Release explicitly via [`MutexDoubleGuard::release`], together with the level
/// token.
pub struct MutexDoubleGuard<'a, T, Id>
where
    Id: LockId,
    Id::Level: Above<level::Scheduler>,
{
    first: &'a Mutex<T, Id>,
    /// `None` if it is the same mutex as `first`, which is then held once.
    second: Option<&'a Mutex<T, Id>>,
}

impl<'a, T, Id> MutexDoubleGuard<'a, T, Id>
where
    Id: LockId,
    Id::Level: Above<level::Scheduler>,
{
    /// The value of the mutex passed first.
    pub fn first(&mut self) -> &mut T {
        self.both().0
    }

    /// The value of the mutex passed second, or `None` if it is the same
    /// mutex as the first.
    pub fn second(&mut self) -> Option<&mut T> {
        self.both().1
    }

    /// Both values at once, as [`first`](Self::first) and
    /// [`second`](Self::second) return them.
    pub fn both(&mut self) -> (&mut T, Option<&mut T>) {
        // SAFETY: exclusive hold of both; `&mut self` ensures uniqueness, and
        // `second` is never the same mutex as `first`.
        unsafe {
            (
                &mut *self.first.data.get(),
                self.second.map(|second| &mut *second.data.get()),
            )
        }
    }

    /// Unlocks both, consuming the guard and the level token, recovering the
    /// previous-level token, and waking the thread that has waited longest
    /// for each, if any.
    ///
    /// # Panics
    ///
    /// As [`MutexGuard::release`].
    pub fn release<P>(self, token: Token<Id, P, Exclusive>) -> P
    where
        P: CanAcquire<<SchedulerLevelID as LockId>::Level> + PreviousToken,
    {
        core::mem::forget(token);

        // SAFETY: the consumed token proves both mutexes are held and that
        // nothing below them is any more; `P` was embedded at acquire time
        // and is still held by this thread.
        let mut previous = unsafe { P::forge_previous() };

        let (low, high) = lock_order(self.first, self.second);
        if let Some(high) = high {
            previous = high.unlock(previous);
        }
        low.unlock(previous)
    }
}

/// Mutex at [`level::DirOp`]: a directory while its entries are read or changed.
pub type DirOpMutex<T> = Mutex<T, MutexDirOpID>;

/// Mutex at [`level::Dentry`]: name, parent, inode and children of a dentry.
pub type DentryMutex<T> = Mutex<T, MutexDentryID>;

/// Mutex at [`level::InodeCache`]: the inodes of a super block.
pub type InodeCacheMutex<T> = Mutex<T, MutexInodeCacheID>;

/// Mutex at [`level::InodeIo`]: excludes the writers of a file from each other.
pub type InodeIoMutex<T> = Mutex<T, MutexInodeIoID>;

/// Mutex at [`level::PageCache`]: the folios of a file.
pub type PageCacheMutex<T> = Mutex<T, MutexPageCacheID>;

/// Mutex at [`level::Folio`]: the contents of one folio.
pub type FolioMutex<T> = Mutex<T, MutexFolioID>;

/// Mutex at [`level::InodeAttr`]: the attributes of an inode.
pub type InodeAttrMutex<T> = Mutex<T, MutexInodeAttrID>;

/// Driver-level mutex: the blocking lock a driver holds while it waits for
/// its device.
pub type DriverMutex<T> = Mutex<T, MutexDriverID>;

#[cfg(test)]
mod tests {
    use std::{
        sync::Barrier,
        thread,
        time::{Duration, Instant},
        vec::Vec,
    };

    use super::*;
    use crate::kernel::{
        locking::{EpilogueLevel, EpilogueLevelID, Init, RootToken, Shared},
        spinlock::{MemoryManagementSpinlock, Spinlock},
    };

    fn is_init<T: PreviousToken>(_: &T) -> bool {
        T::INIT
    }

    /// A second identity, at another blocking level.
    #[lock_id(Epilogue)]
    struct MutexEpilogueID;

    fn is_free<T, Id: LockId>(mutex: &Mutex<T, Id>) -> bool {
        mutex.counter.load(AtomicOrdering::Relaxed) == 1
    }

    /// Runs `f` with an init token of the epilogue level, on which a
    /// contended mutex spins, as there is no scheduler in unit tests.
    fn with_init_token<R>(
        f: impl FnOnce(
            Init<Token<EpilogueLevelID, RootToken, Shared>>,
        ) -> (R, Init<Token<EpilogueLevelID, RootToken, Shared>>),
    ) -> R {
        let root_token = unsafe { RootToken::forge() };
        let (epilogue_level, token) = EpilogueLevel::enter(root_token);

        let (result, Init(token)) = f(Init(token));

        epilogue_level.leave(token);
        result
    }

    /// The `Driver` level sits between `Epilogue` and `MemoryManagement`: an
    /// epilogue may take a driver mutex, and a driver mutex may be held while
    /// descending to the memory levels below.
    #[test]
    fn usage_driver_level() {
        let root_token = unsafe { RootToken::forge() };

        let (epilogue_level, token) = EpilogueLevel::enter(root_token);

        let driver = DriverMutex::new(0);
        let memory_management = MemoryManagementSpinlock::new(Spinlock::new(), 0);

        let (mut driver_guard, token) = driver.acquire(token);
        let (memory_management_guard, token) = memory_management.acquire(token);
        *driver_guard += 1;

        let token = memory_management_guard.release(token);
        let token = driver_guard.release(token);

        assert_eq!(driver.into_inner(), 1);

        epilogue_level.leave(token);
    }

    /// The levels of the VFS nest in their order, between `Epilogue` and
    /// `Driver`.
    #[test]
    fn usage_vfs_levels() {
        let (epilogue_level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });

        let dir_op = DirOpMutex::new(());
        let dentry = DentryMutex::new(());
        let inode_cache = InodeCacheMutex::new(());
        let inode_io = InodeIoMutex::new(());
        let page_cache = PageCacheMutex::new(());
        let folio = FolioMutex::new(());
        let inode_attr = InodeAttrMutex::new(());
        let driver = DriverMutex::new(());

        let (dir_op_guard, token) = dir_op.acquire(token);
        let (dentry_guard, token) = dentry.acquire(token);
        let (inode_cache_guard, token) = inode_cache.acquire(token);
        let (inode_io_guard, token) = inode_io.acquire(token);
        let (page_cache_guard, token) = page_cache.acquire(token);
        let (folio_guard, token) = folio.acquire(token);
        let (inode_attr_guard, token) = inode_attr.acquire(token);
        let (driver_guard, token) = driver.acquire(token);

        let token = driver_guard.release(token);
        let token = inode_attr_guard.release(token);
        let token = folio_guard.release(token);
        let token = page_cache_guard.release(token);
        let token = inode_io_guard.release(token);
        let token = inode_cache_guard.release(token);
        let token = dentry_guard.release(token);
        let token = dir_op_guard.release(token);

        epilogue_level.leave(token);
    }

    /// Every token acquired on top of an init token is one too, whichever
    /// lock it comes from, and an init token takes spinlocks and ticketlocks
    /// as any other.
    #[test]
    fn usage_init_token() {
        let root_token = unsafe { RootToken::forge() };

        let (epilogue_level, token) = EpilogueLevel::enter(root_token);
        assert!(!is_init(&token));

        let token = Init(token);
        assert!(is_init(&token));

        let driver = DriverMutex::new(0);
        let thread = ThreadTicketlock::new(Ticketlock::new(), 0);
        let memory_management = MemoryManagementSpinlock::new(Spinlock::new(), 0);

        let (mut driver_guard, token) = driver.acquire(token);
        let (thread_guard, token) = thread.acquire(token);
        let (memory_management_guard, token) = memory_management.acquire(token);
        assert!(is_init(&token));
        *driver_guard += 1;

        let token = memory_management_guard.release(token);
        let token = thread_guard.release(token);
        let token = driver_guard.release(token);
        assert!(is_init(&token));

        let Init(token) = token;
        assert!(!is_init(&token));

        assert_eq!(driver.into_inner(), 1);

        epilogue_level.leave(token);
    }

    /// Contended by init tokens, a mutex spins as a spinlock does, and still
    /// excludes: nothing ever reaches the scheduler, of which there is none.
    #[test]
    fn stress_init_token() {
        const NUM_THREADS: usize = 8;
        const ITERATIONS: usize = 100_000;

        let counter = std::sync::Arc::new(DriverMutex::new(0));
        let barrier = std::sync::Arc::new(Barrier::new(NUM_THREADS));

        let mut threads = Vec::new();
        for _ in 0..NUM_THREADS {
            let counter = counter.clone();
            let barrier = barrier.clone();

            let handle = thread::spawn(move || {
                let root_token = unsafe { RootToken::forge() };
                let (epilogue_level, base_token) = EpilogueLevel::enter(root_token);
                let mut base_token = Init(base_token);

                barrier.wait();
                for _ in 0..ITERATIONS {
                    let (mut counter, token) = counter.acquire(base_token);
                    *counter += 1;
                    base_token = counter.release(token);
                }

                let Init(base_token) = base_token;
                epilogue_level.leave(base_token);
            });
            threads.push(handle);
        }

        for handle in threads {
            handle.join().unwrap();
        }

        let counter = std::sync::Arc::into_inner(counter).unwrap();
        assert_eq!(counter.into_inner(), NUM_THREADS * ITERATIONS);
    }

    /// `first` and `second` follow the arguments, whichever mutex has the
    /// lower address, both are held until the release, and free after it.
    #[test]
    fn double_follows_arguments() {
        let mutexes = [DriverMutex::new(10), DriverMutex::new(20)];

        with_init_token(|mut token| {
            for (a, b) in [(0, 1), (1, 0)] {
                let (mut guard, inner) = Mutex::lock_double(&mutexes[a], &mutexes[b], token);
                assert!(mutexes.iter().all(|mutex| !is_free(mutex)));

                assert_eq!(*guard.first(), (a + 1) * 10);
                assert_eq!(guard.second().copied(), Some((b + 1) * 10));

                token = guard.release(inner);
                assert!(mutexes.iter().all(is_free));
            }
            ((), token)
        });
    }

    /// Both values can be changed at once, and the changes stay.
    #[test]
    fn double_both() {
        let (a, b) = (DriverMutex::new(1), DriverMutex::new(2));

        with_init_token(|token| {
            let (mut guard, token) = Mutex::lock_double(&a, &b, token);
            let (first, second) = guard.both();
            core::mem::swap(first, second.unwrap());
            *guard.first() += 10;
            ((), guard.release(token))
        });

        assert_eq!((a.into_inner(), b.into_inner()), (12, 1));
    }

    /// The same mutex twice is locked and released once, instead of waiting
    /// for itself, and never hands out its value twice.
    #[test]
    fn double_same_mutex() {
        let mutex = DriverMutex::new(0);

        with_init_token(|token| {
            let (mut guard, token) = Mutex::lock_double(&mutex, &mutex, token);
            assert_eq!(mutex.counter.load(AtomicOrdering::Relaxed), 0);
            assert!(guard.second().is_none());
            assert!(guard.both().1.is_none());
            *guard.first() += 1;

            let token = guard.release(token);
            assert!(is_free(&mutex));

            // Still excludes, and can be taken again.
            let (mut guard, token) = mutex.acquire(token);
            assert!(!is_free(&mutex));
            *guard += 1;
            ((), guard.release(token))
        });

        assert_eq!(mutex.into_inner(), 2);
    }

    /// The mutex at the lower address is taken first, whichever way round
    /// they are passed: with the higher one held elsewhere, a waiting
    /// `lock_double` holds the lower one.
    #[test]
    fn double_locks_by_address() {
        for swap in [false, true] {
            let mutexes = [DriverMutex::new(()), DriverMutex::new(())];
            let [low, high] = &mutexes;

            // Checked at the end: a panic while a level is entered aborts.
            let (low_taken, waiting) = thread::scope(|scope| {
                with_init_token(|token| {
                    let (high_guard, token) = high.acquire(token);

                    let waiter = scope.spawn(move || {
                        let (a, b) = if swap { (high, low) } else { (low, high) };
                        with_init_token(|token| {
                            let (guard, token) = Mutex::lock_double(a, b, token);
                            ((), guard.release(token))
                        })
                    });

                    let deadline = Instant::now() + Duration::from_secs(10);
                    while is_free(low) && Instant::now() < deadline {
                        thread::yield_now();
                    }
                    let low_taken = !is_free(low);
                    let waiting = !waiter.is_finished();

                    let token = high_guard.release(token);
                    waiter.join().unwrap();

                    ((low_taken, waiting), token)
                })
            });

            assert!(low_taken, "Lower address not locked first");
            assert!(waiting, "Returned without the higher mutex");
            assert!(mutexes.iter().all(is_free));
        }
    }

    /// Works at every blocking level, not only `Driver`, and lower levels
    /// can still be acquired under it, another pair included.
    #[test]
    fn double_nests_with_other_levels() {
        let upper = [(); 2].map(|()| Mutex::<_, MutexEpilogueID>::new(0));
        let lower = [(); 2].map(|()| DriverMutex::new(0));
        let memory_management = MemoryManagementSpinlock::new(Spinlock::new(), 0);

        let token = unsafe { RootToken::forge() };
        let (mut upper_guard, token) = Mutex::lock_double(&upper[1], &upper[0], token);
        let (mut lower_guard, token) = Mutex::lock_double(&lower[0], &lower[1], token);
        let (mut memory_guard, token) = memory_management.acquire(token);

        *upper_guard.first() += 1;
        *lower_guard.first() += 2;
        *memory_guard += 3;

        let token = memory_guard.release(token);
        let token = lower_guard.release(token);
        let _: RootToken = upper_guard.release(token);

        assert_eq!(upper.map(Mutex::into_inner), [0, 1]);
        assert_eq!(lower.map(Mutex::into_inner), [2, 0]);
    }

    /// The token of a pair taken with an init token is one, too.
    #[test]
    fn double_keeps_init_token() {
        let (a, b) = (DriverMutex::new(()), DriverMutex::new(()));

        with_init_token(|token| {
            let (guard, token) = Mutex::lock_double(&a, &b, token);
            assert!(is_init(&token));
            ((), guard.release(token))
        });
    }

    /// Threads take pairs in every order, the same mutex twice and single
    /// mutexes, all at once: nothing deadlocks, and no update is lost.
    #[test]
    fn stress_double() {
        const NUM_THREADS: usize = 4;
        const ITERATIONS: usize = 20_000;
        const NUM_MUTEXES: usize = 3;
        const INITIAL: isize = 1_000;

        let mutexes = [(); NUM_MUTEXES].map(|()| DriverMutex::new(INITIAL));
        let barrier = Barrier::new(NUM_THREADS);

        thread::scope(|scope| {
            for id in 0..NUM_THREADS {
                let (mutexes, barrier) = (&mutexes, &barrier);
                scope.spawn(move || {
                    with_init_token(|mut token| {
                        barrier.wait();
                        for i in 0..ITERATIONS {
                            // Every pair in both orders, those of a mutex with
                            // itself included.
                            let pair = (i + id) % (NUM_MUTEXES * NUM_MUTEXES);
                            let (from, to) = (pair / NUM_MUTEXES, pair % NUM_MUTEXES);

                            let (mut guard, inner) =
                                Mutex::lock_double(&mutexes[from], &mutexes[to], token);
                            let (from_value, to_value) = guard.both();
                            assert_eq!(to_value.is_none(), from == to);
                            if let Some(to_value) = to_value {
                                *from_value -= 1;
                                *to_value += 1;
                            }
                            token = guard.release(inner);

                            let (mut guard, inner) = mutexes[to].acquire(token);
                            *guard += 1;
                            token = guard.release(inner);
                        }
                        ((), token)
                    })
                });
            }
        });

        assert!(mutexes.iter().all(is_free));
        let sum: isize = mutexes.map(Mutex::into_inner).iter().sum();
        assert_eq!(
            sum,
            INITIAL * NUM_MUTEXES as isize + (NUM_THREADS * ITERATIONS) as isize
        );
    }

    #[test]
    fn free_nodes_keeps_the_value() {
        let (epilogue_level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });

        let mut mutex = DriverMutex::new(1);
        let token = mutex.free_nodes(token);

        let (mut guard, token) = mutex.acquire(token);
        *guard += 1;
        let token = guard.release(token);
        assert_eq!(mutex.into_inner(), 2);

        epilogue_level.leave(token);
    }
}
