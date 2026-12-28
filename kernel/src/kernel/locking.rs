//! Relevant traits to enforce strict locking rules (mostly) at compile time.

use kernel_derive::{Locking, lock_id};

pub mod mutex;

/// Base lock level hierarchy
#[derive(Locking)]
pub enum Level {
    // Top half of interrupt handling, and the top of the hierarchy: kernel
    // code runs on it, see `Epilogue`, and only a `RootToken` enters it.
    Epilogue,
    // The levels of the VFS, from here to `InodeAttr`. All are above `Driver`,
    // as a filesystem calls into block drivers, and so are blocking locks. The
    // locks are the mutexes of the same names, see `locking::mutex`.
    //
    // A directory while an operation looks up, creates or removes entries in
    // it. An operation on two directories takes both with `lock_double`.
    DirOp,
    // A dentry: its name, parent, inode and children. Held briefly, and never
    // two at once: whoever goes from one dentry to the next clones a handle
    // on it and lets go of the first.
    //
    // Below `DirOp`, so an operation can bring the dentry cache in step before
    // it lets go of the directory. Apart from it, so a lookup of a cached name
    // does not wait for an operation that waits for a device.
    Dentry,
    // The inodes of a super block, by number.
    //
    // Below `Dentry`, as a dentry given up gives up its inode, too.
    InodeCache,
    // Writers of a file: write, append and truncate exclude each other.
    InodeIo,
    // The folios of a file, by the pages they cover. Held briefly, to find or
    // add a folio.
    PageCache,
    // The contents of one folio, also while it is read from or written to a
    // device.
    Folio,
    // The attributes of an inode, e.g. size, links and times. Held briefly.
    //
    // At the bottom of the VFS, so a filesystem can look up the size while it
    // reads or writes a folio.
    InodeAttr,
    // Device drivers, e.g. a driver's own state or the device it talks to.
    //
    // Below `Epilogue`, so the top half of an interrupt may take a driver's
    // lock to hand a completed transfer over, and above `Scheduler`, so a
    // driver may sleep while it holds one — waiting for a device is the
    // ordinary case. Per the note below, that makes a lock at this level a
    // blocking one.
    //
    // The lock at this level is `DriverMutex`, see `locking::mutex`.
    Driver,
    // The scheduler's own lock, and the boundary between blocking and
    // spinning locks.
    //
    // Sleeping *is* acquiring this lock, so a blocking operation is written
    // `fn sleep<T: CanAcquire<level::Scheduler>>(token: T) -> T`. Everything
    // strictly above may therefore sleep and is a blocking lock (Mutex); this
    // level and everything below may not and is a spinning lock (Spinlock,
    // Ticketlock).
    Scheduler,
    // Thread state, e.g. a thread's control block or the table they live in.
    //
    // Below `Scheduler`, so the scheduler may take a thread's lock while it
    // holds its own — picking the next thread reads and writes the thread it
    // picks — and above `MemoryManagement`, so a control block may be
    // allocated or freed under one. Per the note above, a lock at this level
    // is a spinning one: a hold may not sleep, which is what keeps a thread
    // from being descheduled while holding the state its waker needs. Code
    // that has to block therefore takes the scheduler's lock first.
    Thread,
    // Memory Management, e.g. creating/removing page mappings or
    // allocating/freeing heap memory.
    MemoryManagement,
    /// Raw memory, e.g. allocating physical memory ranges for paging or
    /// using the heap. Sits below `MemoryManagement`, which builds on it.
    Memory,
    // Bottom half of interrupt handling.
    Prologue,
}

#[lock_id(Epilogue)]
pub struct EpilogueLevelID;

pub struct EpilogueLevel;

impl EpilogueLevel {
    pub fn enter(root_token: RootToken) -> (Self, Token<EpilogueLevelID, RootToken, Shared>) {
        core::mem::forget(root_token);

        let token = unsafe { Token::forge() };
        (Self, token)
    }

    pub fn leave(self, token: Token<EpilogueLevelID, RootToken, Shared>) {
        core::mem::forget(self);
        core::mem::forget(token);
    }
}

impl Drop for EpilogueLevel {
    fn drop(&mut self) {
        panic!(
            "Epilogue level must never be left implicitly! Use EpilogueLevel::leave(...) instead!"
        );
    }
}

#[lock_id(Driver)]
pub struct DriverLevelID;

pub struct DriverLevel;

impl DriverLevel {
    pub fn enter(root_token: RootToken) -> (Self, Token<DriverLevelID, RootToken, Shared>) {
        core::mem::forget(root_token);

        let token = unsafe { Token::forge() };
        (Self, token)
    }

    pub fn leave(self, token: Token<DriverLevelID, RootToken, Shared>) {
        core::mem::forget(self);
        core::mem::forget(token);
    }
}

impl Drop for DriverLevel {
    fn drop(&mut self) {
        panic!("Driver level must never be left implicitly! Use DriverLevel::leave(...) instead!");
    }
}

#[lock_id(Scheduler)]
pub struct SchedulerLevelID;

pub struct SchedulerLevel;

impl SchedulerLevel {
    pub fn enter(root_token: RootToken) -> (Self, Token<SchedulerLevelID, RootToken, Shared>) {
        core::mem::forget(root_token);

        let token = unsafe { Token::forge() };
        (Self, token)
    }

    pub fn leave(self, token: Token<SchedulerLevelID, RootToken, Shared>) {
        core::mem::forget(self);
        core::mem::forget(token);
    }
}

impl Drop for SchedulerLevel {
    fn drop(&mut self) {
        panic!(
            "Scheduler level must never be left implicitly! Use SchedulerLevel::leave(...) instead!"
        );
    }
}

#[lock_id(Thread)]
pub struct ThreadLevelID;

pub struct ThreadLevel;

impl ThreadLevel {
    pub fn enter(root_token: RootToken) -> (Self, Token<ThreadLevelID, RootToken, Shared>) {
        core::mem::forget(root_token);

        let token = unsafe { Token::forge() };
        (Self, token)
    }

    pub fn leave(self, token: Token<ThreadLevelID, RootToken, Shared>) {
        core::mem::forget(self);
        core::mem::forget(token);
    }
}

impl Drop for ThreadLevel {
    fn drop(&mut self) {
        panic!("Thread level must never be left implicitly! Use ThreadLevel::leave(...) instead!");
    }
}

#[lock_id(MemoryManagement)]
pub struct MemoryManagementLevelID;

pub struct MemoryManagementLevel;

impl MemoryManagementLevel {
    pub fn enter(
        root_token: RootToken,
    ) -> (Self, Token<MemoryManagementLevelID, RootToken, Shared>) {
        core::mem::forget(root_token);

        let token = unsafe { Token::forge() };
        (Self, token)
    }

    pub fn leave(self, token: Token<MemoryManagementLevelID, RootToken, Shared>) {
        core::mem::forget(self);
        core::mem::forget(token);
    }
}

impl Drop for MemoryManagementLevel {
    fn drop(&mut self) {
        panic!(
            "MemoryManagement level must never be left implicitly! Use MemoryManagementLevel::leave(...) instead!"
        );
    }
}

#[lock_id(Memory)]
pub struct MemoryLevelID;

pub struct MemoryLevel;

impl MemoryLevel {
    pub fn enter(root_token: RootToken) -> (Self, Token<MemoryLevelID, RootToken, Shared>) {
        core::mem::forget(root_token);

        let token = unsafe { Token::forge() };
        (Self, token)
    }

    pub fn leave(self, token: Token<MemoryLevelID, RootToken, Shared>) {
        core::mem::forget(self);
        core::mem::forget(token);
    }
}

impl Drop for MemoryLevel {
    fn drop(&mut self) {
        panic!("Memory level must never be left implicitly! Use MemoryLevel::leave(...) instead!");
    }
}

#[lock_id(Prologue)]
pub struct PrologueLevelID;

pub struct PrologueLevel;

impl PrologueLevel {
    pub fn enter(root_token: RootToken) -> (Self, Token<PrologueLevelID, RootToken, Shared>) {
        core::mem::forget(root_token);

        let token = unsafe { Token::forge() };
        (Self, token)
    }

    pub fn leave(self, token: Token<PrologueLevelID, RootToken, Shared>) {
        core::mem::forget(self);
        core::mem::forget(token);
    }
}

impl Drop for PrologueLevel {
    fn drop(&mut self) {
        panic!(
            "Prologue level must never be left implicitly! Use PrologueLevel::leave(...) instead!"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::Barrier,
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::kernel::{
        spinlock::{MemorySpinlock, RWSpinlock, Spinlock},
        ticketlock::{RWTicketlock, Ticketlock},
    };

    /// The identity all locks under test share.
    #[lock_id(MemoryManagement)]
    struct TestID;

    /// Instantiates each generic test for every kind of spinning lock.
    macro_rules! for_every_lock {
        ($($test:ident),* $(,)?) => {
            for_every_lock!(@kind spinlock, Spinlock, $($test),*);
            for_every_lock!(@kind rw_spinlock, RWSpinlock, $($test),*);
            for_every_lock!(@kind ticketlock, Ticketlock, $($test),*);
            for_every_lock!(@kind rw_ticketlock, RWTicketlock, $($test),*);
        };
        (@kind $module:ident, $lock:ident, $($test:ident),*) => {
            mod $module {
                use super::*;

                $(
                    #[test]
                    fn $test() {
                        super::$test($lock::<TestID>::new);
                    }
                )*
            }
        };
    }

    for_every_lock!(
        double_follows_arguments,
        double_same_lock,
        double_locks_by_address,
        double_nests_with_lower_level,
        stress_double,
    );

    /// Whether nobody holds `lock`, neither exclusively nor shared.
    fn is_free<T, L: HierarchicalLock>(lock: &Lock<T, L>) -> bool {
        // SAFETY: released right away if taken, and the data is not touched.
        unsafe {
            let free = lock.raw.raw_try_lock();
            if free {
                lock.raw.raw_unlock();
            }
            free
        }
    }

    #[test]
    fn lock_order_is_by_address() {
        let values = [0u8; 2];
        let [low, high] = &values;

        for (first, second) in [(low, high), (high, low)] {
            let (a, b) = lock_order(first, Some(second));
            assert!(core::ptr::eq(a, low));
            assert!(core::ptr::eq(b.unwrap(), high));
        }

        let (a, b) = lock_order(high, None);
        assert!(core::ptr::eq(a, high));
        assert!(b.is_none());
    }

    /// `first`, `second` and `both` follow the arguments, whichever lock has
    /// the lower address; both are held until the release, and free after it.
    fn double_follows_arguments<L: HierarchicalLock<Id = TestID>>(new: fn() -> L) {
        let locks = [Lock::new(new(), 10), Lock::new(new(), 20)];
        let mut token = unsafe { RootToken::forge() };

        for (a, b) in [(0, 1), (1, 0)] {
            let (mut guard, inner) = Lock::lock_double(&locks[a], &locks[b], token);
            assert!(locks.iter().all(|lock| !is_free(lock)));

            assert_eq!(*guard.first(), (a + 1) * 10);
            assert_eq!(guard.second().copied(), Some((b + 1) * 10));

            // Swapped and back, with both borrowed at once.
            for _ in 0..2 {
                let (first, second) = guard.both();
                core::mem::swap(first, second.unwrap());
            }
            *guard.first() += 1;
            *guard.first() -= 1;

            token = guard.release(inner);
            assert!(locks.iter().all(is_free));
        }

        assert_eq!(locks.map(Lock::into_inner), [10, 20]);
    }

    /// The same lock twice is locked and released once, instead of waiting
    /// for itself, and never hands out its value twice.
    fn double_same_lock<L: HierarchicalLock<Id = TestID>>(new: fn() -> L) {
        let lock = Lock::new(new(), 0);
        let token = unsafe { RootToken::forge() };

        let (mut guard, token) = Lock::lock_double(&lock, &lock, token);
        assert!(!is_free(&lock));
        assert!(guard.second().is_none());
        assert!(guard.both().1.is_none());
        *guard.first() += 1;

        let token = guard.release(token);
        assert!(is_free(&lock));

        // Still excludes, and can be taken again.
        let (mut guard, token) = lock.acquire(token);
        assert!(!is_free(&lock));
        *guard += 1;
        let _: RootToken = guard.release(token);

        assert_eq!(lock.into_inner(), 2);
    }

    /// The lock at the lower address is taken first, whichever way round they
    /// are passed: with the higher one held elsewhere, a waiting
    /// `lock_double` holds the lower one.
    fn double_locks_by_address<L>(new: fn() -> L)
    where
        L: HierarchicalLock<Id = TestID> + Sync,
    {
        for swap in [false, true] {
            let locks = [Lock::new(new(), ()), Lock::new(new(), ())];
            let [low, high] = &locks;

            thread::scope(|scope| {
                let token = unsafe { RootToken::forge() };
                let (high_guard, token) = high.acquire(token);

                let waiter = scope.spawn(move || {
                    let (a, b) = if swap { (high, low) } else { (low, high) };
                    let token = unsafe { RootToken::forge() };
                    let (guard, token) = Lock::lock_double(a, b, token);
                    let _: RootToken = guard.release(token);
                });

                let deadline = Instant::now() + Duration::from_secs(10);
                while is_free(low) && Instant::now() < deadline {
                    thread::yield_now();
                }
                let low_taken = !is_free(low);
                let waiting = !waiter.is_finished();

                // Released before the checks, so that a failure does not
                // leave the waiter spinning.
                let _: RootToken = high_guard.release(token);
                waiter.join().unwrap();

                assert!(low_taken, "Lower address not locked first");
                assert!(waiting, "Returned without the higher lock");
            });

            assert!(locks.iter().all(is_free));
        }
    }

    /// Lower levels can still be acquired while a pair is held, another pair
    /// included, and the token leads back up.
    fn double_nests_with_lower_level<L: HierarchicalLock<Id = TestID>>(new: fn() -> L) {
        let upper = [Lock::new(new(), 0), Lock::new(new(), 0)];
        let lower = [(); 2].map(|()| MemorySpinlock::new(Spinlock::new(), 0));

        let (epilogue_level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });
        let (mut upper_guard, token) = Lock::lock_double(&upper[1], &upper[0], token);
        let (mut lower_guard, token) = Lock::lock_double(&lower[0], &lower[1], token);
        *upper_guard.first() += 1;
        *lower_guard.first() += 2;
        let token = lower_guard.release(token);
        let token = upper_guard.release(token);
        epilogue_level.leave(token);

        assert_eq!(upper.map(Lock::into_inner), [0, 1]);
        assert_eq!(lower.map(Lock::into_inner), [2, 0]);
    }

    /// Threads take pairs in every order, the same lock twice and single
    /// locks, all at once: nothing deadlocks, and no update is lost.
    ///
    /// Few threads and rounds, as a ticketlock waits for a descheduled thread
    /// whose turn it is.
    fn stress_double<L>(new: fn() -> L)
    where
        L: HierarchicalLock<Id = TestID> + Sync,
    {
        const NUM_THREADS: usize = 3;
        const ITERATIONS: usize = 1_000;
        const NUM_LOCKS: usize = 3;
        const INITIAL: isize = 1_000;

        let locks = [(); NUM_LOCKS].map(|()| Lock::new(new(), INITIAL));
        let barrier = Barrier::new(NUM_THREADS);

        thread::scope(|scope| {
            for id in 0..NUM_THREADS {
                let (locks, barrier) = (&locks, &barrier);
                scope.spawn(move || {
                    let mut token = unsafe { RootToken::forge() };

                    barrier.wait();
                    for i in 0..ITERATIONS {
                        // Every pair in both orders, those of a lock with
                        // itself included.
                        let pair = (i + id) % (NUM_LOCKS * NUM_LOCKS);
                        let (from, to) = (pair / NUM_LOCKS, pair % NUM_LOCKS);

                        let (mut guard, inner) = Lock::lock_double(&locks[from], &locks[to], token);
                        let (from_value, to_value) = guard.both();
                        assert_eq!(to_value.is_none(), from == to);
                        if let Some(to_value) = to_value {
                            *from_value -= 1;
                            *to_value += 1;
                        }
                        token = guard.release(inner);

                        let (mut guard, inner) = locks[to].acquire(token);
                        *guard += 1;
                        token = guard.release(inner);
                    }
                });
            }
        });

        assert!(locks.iter().all(is_free));
        let sum: isize = locks.map(Lock::into_inner).iter().sum();
        assert_eq!(
            sum,
            INITIAL * NUM_LOCKS as isize + (NUM_THREADS * ITERATIONS) as isize
        );
    }
}
