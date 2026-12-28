//! Wall clocks: the sources of the current date and time.
//!
//! A wall clock says what time it is, in nanoseconds since the Unix epoch
//! (1970-01-01 00:00:00 UTC, leap seconds not counted). [`WallClock`] is what
//! every one of them offers, and [`WallClocks`] is the list of those that
//! registered themselves.
//!
//! This is not what a [`Timer`](crate::driver::timer::Timer) does, which
//! interrupts a core after an interval. A wall clock is only ever read.

use crate::kernel::tresult::TResult;

#[cfg(target_arch = "x86_64")]
use crate::{driver::x86_64::tsc::TSC, kernel::arc::Arc};

use crate::{
    driver::module::Module,
    kernel::{
        linked_list::LinkedList,
        locking::{
            CanAcquire, DriverLevelID, Exclusive, LockId, PreviousToken, Token,
            mutex::{DriverMutex, MutexDriverID, MutexGuard},
        },
        time::NanoSeconds,
    },
    user::errno::{Errno, ToErrno},
};

/// A device that knows the current date and time.
///
/// [`current`](Self::current) is generic over its token, so [`WallClocks`] is a
/// list of [`WallClockDriver`] rather than of trait objects, for the reason
/// [`IRQCapable`](crate::driver::irq::IRQCapable) gives.
pub trait WallClock: Module {
    /// The current time, in nanoseconds since the Unix epoch.
    ///
    /// The unit says nothing about the precision, which is that of the device.
    ///
    /// # Errors
    ///
    /// [`Errno::EIO`] if the device does not work.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    fn current<Token>(&self, token: Token) -> TResult<Token, NanoSeconds, Errno>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken;

    /// As [`current`](Self::current), for a caller that cannot wait, such as an
    /// interrupt handler. Takes no lock, and so needs no token.
    ///
    /// # Errors
    ///
    /// As [`current`](Self::current), and [`Errno::EBUSY`] if the device cannot
    /// be read without waiting, now or ever.
    fn non_blocking_current(&self) -> Result<NanoSeconds, Errno>;
}

/// A handle on a registered wall clock driver.
///
/// One variant per clock, for the reason [`WallClock`] gives. Cloning a handle
/// is the [`Arc`] clone of the driver it names.
#[derive(Clone)]
pub enum WallClockDriver {
    #[cfg(target_arch = "x86_64")]
    /// The time stamp counter, see [`TSC`].
    TSC(Arc<TSC>),
}

// The enum is a `Module` so that it can be a `WallClock`, which requires one.
// Only `name` means anything on a handle, since the driver it names has long
// been initialised by the time a handle exists.
impl Module for WallClockDriver {
    /// Never called.
    ///
    /// Each concrete driver is brought up through its own [`Module::init`],
    /// which is what creates the handle in the first place.
    ///
    /// # Panics
    ///
    /// Always.
    fn init<Token>(_: Token) -> TResult<Token, (), Errno>
    where
        Self: Sized,
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        panic!("WallClockDriver::init(...) must never be invoked directly.")
    }

    /// The name of the driver this handle names, see [`Module::name`].
    fn name(&self) -> &'static str {
        match self {
            #[cfg(target_arch = "x86_64")]
            WallClockDriver::TSC(tsc) => tsc.name(),
        }
    }
}

impl WallClock for WallClockDriver {
    /// Forwards to the concrete clock, see [`WallClock::current`].
    fn current<Token>(&self, token: Token) -> TResult<Token, NanoSeconds, Errno>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        match self {
            #[cfg(target_arch = "x86_64")]
            WallClockDriver::TSC(tsc) => tsc.current(token),
        }
    }

    /// Forwards to the concrete clock, see [`WallClock::non_blocking_current`].
    fn non_blocking_current(&self) -> Result<NanoSeconds, Errno> {
        match self {
            #[cfg(target_arch = "x86_64")]
            WallClockDriver::TSC(tsc) => tsc.non_blocking_current(),
        }
    }
}

/// Every wall clock that has registered itself, in the order they did.
pub struct WallClocks(LinkedList<WallClockDriver>);

impl WallClocks {
    /// Adds `driver` to the list of wall clocks the kernel may use.
    ///
    /// # Errors
    ///
    /// [`Errno::ENOMEM`] if the list could not grow. The list is unchanged in
    /// that case.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    pub fn register<Token>(driver: WallClockDriver, token: Token) -> TResult<Token, (), Errno>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        let (mut clocks, token) = WALL_CLOCKS.acquire(token);
        let (result, token) = clocks.0.try_push_back(driver, token).into_parts();
        let token = clocks.release(token);

        TResult::from_parts(result.map_err(|error| error.to_errno()), token)
    }

    /// Walks every registered wall clock, in the order they registered.
    ///
    /// The returned [`WallClocksIter`] holds [`WALL_CLOCKS`] for as long as it
    /// lives, so no clock can register in the meantime, and yields a clone of
    /// each handle rather than a reference into the list.
    ///
    /// # Token
    ///
    /// The `token` is consumed and stored in the iterator. Hand the iterator to
    /// [`WallClocksIter::release`] to unlock the list and get it back; merely
    /// dropping the iterator leaves the list locked for good.
    pub fn iter<Token>(token: Token) -> WallClocksIter<Token>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        let (clocks, token) = WALL_CLOCKS.acquire(token);

        WallClocksIter {
            clocks,
            token,
            next: 0,
        }
    }

    /// Returns a handle on the wall clock the kernel is configured to use, or
    /// [`None`] if none registered.
    ///
    /// That is the first one to register for now. Whoever reads the time where
    /// it cannot wait gets a handle beforehand and keeps it, as this takes a
    /// lock.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned.
    pub fn get<Token>(token: Token) -> (Option<WallClockDriver>, Token)
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        let (clocks, token) = WALL_CLOCKS.acquire(token);
        let driver = clocks.0.front().cloned();

        (driver, clocks.release(token))
    }
}

/// An iterator over every registered wall clock, see [`WallClocks::iter`].
///
/// Yields a clone of each [`WallClockDriver`], which the caller may keep or
/// drop as it likes, since [`WallClocks`] still holds a handle of its own.
pub struct WallClocksIter<From>
where
    From: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
{
    clocks: MutexGuard<'static, WallClocks, MutexDriverID>,
    token: Token<MutexDriverID, From, Exclusive>,
    next: usize,
}

impl<From> WallClocksIter<From>
where
    From: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
{
    /// Unlocks [`WALL_CLOCKS`] and returns the token given to
    /// [`WallClocks::iter`].
    pub fn release(self) -> From {
        self.clocks.release(self.token)
    }
}

impl<From> Iterator for WallClocksIter<From>
where
    From: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
{
    type Item = WallClockDriver;

    fn next(&mut self) -> Option<Self::Item> {
        // The guard cannot lend the list for longer than a call, so the
        // position is kept as an index. There is a handful of clocks at most.
        let driver = self.clocks.0.iter().nth(self.next).cloned();
        self.next += 1;
        driver
    }
}

/// The one list of registered wall clocks.
pub static WALL_CLOCKS: DriverMutex<WallClocks> = DriverMutex::new(WallClocks(LinkedList::new()));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::locking::RootToken;

    /// Registering a clock needs the kernel heap, which unit tests do not have,
    /// so the list is always empty here.
    #[test]
    fn empty_list_has_no_clock() {
        let token = unsafe { RootToken::forge() };

        let (clock, token) = WallClocks::get(token);
        assert!(clock.is_none());

        let mut clocks = WallClocks::iter(token);
        assert!(clocks.next().is_none());
        let token = clocks.release();

        // The list is unlocked again
        let (guard, token) = WALL_CLOCKS.acquire(token);
        let _token = guard.release(token);
    }
}
