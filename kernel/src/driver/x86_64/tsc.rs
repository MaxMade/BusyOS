//! The *Time Stamp Counter* as a wall clock.
//!
//! Every core has a 64-bit counter that only ever counts up, and that is read
//! with a single instruction. It knows neither the date nor how fast it counts,
//! so [`TSC::init`](Module::init) finds out both, once: the date from the
//! [`RTC`], and the rate by counting while the [`PIT`] waits out a known
//! interval. From then on, the time is calculated from the counter alone. This
//! takes no lock and no interrupt, so it works in every context.
//!
//! # Assumptions
//!
//! - The counter is invariant, that is, it runs at a constant rate whatever the
//!   core does. The bootloader does not start the kernel without, see
//!   [`invariant_tsc`](crate::arch::x86_64::cpuid::AdvancedPowerManagementEDX::invariant_tsc).
//!   The same goes for the `RDTSCP` instruction.
//! - The counters of all cores agree. They are reset together, and nothing here
//!   checks that firmware or a hypervisor has left them alone.
//!
//! # Precision
//!
//! The steps are as fine as the counter, below a nanosecond. The time as a
//! whole is up to a second behind, as the [`RTC`] only has whole seconds, and
//! drifts by the error of the measured rate, as nothing corrects it later.

use driver_macro::module;

use crate::{
    arch::x86_64::{pit::PIT, rtc::RTC},
    driver::{
        module::{Module, ModuleDriver, Modules},
        wallclock::{WallClock, WallClockDriver, WallClocks},
    },
    kernel::{
        arc::Arc,
        locking::{CanAcquire, DriverLevelID, LockId, PreviousToken},
        time::{MilliSeconds, NanoSeconds, TimeUnit},
        tresult::TResult,
    },
    user::errno::Errno,
};

/// Nanoseconds in a second.
const NANOS_PER_SEC: u128 = 1_000_000_000;

/// The time stamp counter, with what turns its ticks into the time.
///
/// Never changes once it is registered, so every core reads it without a lock.
pub struct TSC {
    /// The time at which the counter was at [`base`](Self::base), since the
    /// Unix epoch.
    epoch: NanoSeconds,

    /// The counter when [`epoch`](Self::epoch) was read.
    base: u64,

    /// Ticks per second. Never zero.
    frequency: u64,
}

module! {
    name: "tsc",
    priority: 10,
    driver: crate::driver::x86_64::tsc::TSC,
}

impl TSC {
    /// The shorter of the two intervals the rate is measured with, in
    /// milliseconds.
    ///
    /// Both fit into one countdown of the [`PIT`], so both cost the same to set
    /// up, and that cost cancels out in the difference.
    const SHORT_WAIT: usize = 10;

    /// The longer interval, see [`SHORT_WAIT`](Self::SHORT_WAIT).
    const LONG_WAIT: usize = 50;

    /// How often each interval is measured. The shortest one counts: whatever
    /// disturbs a measurement, such as a hypervisor or the firmware taking the
    /// core away, only ever makes it longer.
    const ROUNDS: usize = 3;

    /// Reads the counter of the calling core.
    ///
    /// Not before the instructions in front of it have been executed, which
    /// `RDTSCP` waits for, unlike `RDTSC`. Those behind it may start early.
    fn read() -> u64 {
        let (low, high, aux): (u32, u32, u32);

        // SAFETY: the bootloader checks that the CPU has `RDTSCP`, and the
        // kernel does not restrict it. Its third result, `IA32_TSC_AUX` in
        // `ecx`, is not needed. Not `nomem`, so that the compiler moves no
        // memory access across it, either.
        unsafe {
            core::arch::asm!(
                "rdtscp",
                out("eax") low,
                out("ecx") aux,
                out("edx") high,
                options(nostack, preserves_flags),
            )
        };
        let _ = aux;

        (high as u64) << 32 | low as u64
    }

    /// Counts the ticks while the [`PIT`] waits for `ms`: the least of
    /// [`ROUNDS`](Self::ROUNDS) measurements.
    fn count<Token>(ms: usize, token: Token) -> TResult<Token, u64, Errno>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        let mut token = token;
        let mut least = u64::MAX;

        for _ in 0..Self::ROUNDS {
            let start = Self::read();
            ((), token) = PIT::try_wait(MilliSeconds::from(ms), token)?;
            least = least.min(Self::read().saturating_sub(start));
        }

        TResult::Ok((least, token))
    }

    /// Measures the rate of the counter, in ticks per second.
    ///
    /// # Errors
    ///
    /// [`Errno::EIO`] if the counter does not count.
    fn measure_frequency<Token>(token: Token) -> TResult<Token, u64, Errno>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        let (short, token) = Self::count(Self::SHORT_WAIT, token)?;
        let (long, token) = Self::count(Self::LONG_WAIT, token)?;

        TResult::from_parts(Self::frequency(short, long).ok_or(Errno::EIO), token)
    }

    /// The rate, in ticks per second, from the ticks counted during the short
    /// and the long interval. `None` if it would be zero.
    fn frequency(short: u64, long: u64) -> Option<u64> {
        let ticks = long.checked_sub(short)?;
        let ms = (Self::LONG_WAIT - Self::SHORT_WAIT) as u64;

        match ticks.checked_mul(1_000)? / ms {
            0 => None,
            frequency => Some(frequency),
        }
    }

    /// The time at which the counter is at `ticks`.
    ///
    /// Not before [`epoch`](Self::epoch), even if the counter of this core is
    /// slightly behind that of the core which has set it.
    fn time_at(&self, ticks: u64) -> NanoSeconds {
        let ticks = ticks.saturating_sub(self.base);

        // In 64 bits, the product would overflow after a few seconds. The
        // result fits for centuries
        let elapsed = ticks as u128 * NANOS_PER_SEC / self.frequency as u128;

        self.epoch + elapsed as usize
    }
}

impl Module for TSC {
    /// Measures the rate, reads the date, and registers the driver.
    ///
    /// Takes about 200 ms, nearly all of it for the rate.
    ///
    /// # Errors
    ///
    /// The clock is not registered as a wall clock then:
    ///
    /// - [`Errno::EIO`] if the rate cannot be measured, or the [`RTC`] has no
    ///   valid date.
    /// - [`Errno::ENOMEM`].
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    fn init<Token>(token: Token) -> TResult<Token, (), Errno>
    where
        Self: Sized,
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        let (frequency, token) = Self::measure_frequency(token)?;

        // One right after the other, as they stand for the same moment
        let (now, token) = RTC::try_now(token)?;
        let base = Self::read();

        let driver = Self {
            epoch: now.to_nanoseconds_lossy(),
            base,
            frequency,
        };
        let (driver, token) = Arc::try_new(driver, token)?;

        // First as a module: after an error, it is no wall clock
        let (result, token) =
            Modules::register(ModuleDriver::TSC(driver.clone()), token).into_parts();
        if let Err(error) = result {
            let token = driver.release(token);
            return TResult::Err((error, token));
        }

        // From here on, the list of modules has a handle, so the one here is
        // not the last
        WallClocks::register(WallClockDriver::TSC(driver), token)
    }

    /// See [`Module::name`].
    fn name(&self) -> &'static str {
        "tsc"
    }
}

impl WallClock for TSC {
    /// See [`WallClock::current`]. Never fails, and never waits.
    fn current<Token>(&self, token: Token) -> TResult<Token, NanoSeconds, Errno>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        TResult::Ok((self.time_at(Self::read()), token))
    }

    /// See [`WallClock::non_blocking_current`]. Never fails.
    fn non_blocking_current(&self) -> Result<NanoSeconds, Errno> {
        Ok(self.time_at(Self::read()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::locking::RootToken;

    /// 2026-12-28 13:45:59 UTC.
    const EPOCH: usize = 1_798_465_559_000_000_000;
    const FREQUENCY: u64 = 3_000_000_000;

    fn clock() -> TSC {
        TSC {
            epoch: NanoSeconds::from(EPOCH),
            base: 1_000,
            frequency: FREQUENCY,
        }
    }

    #[test]
    fn ticks_convert_to_time() {
        let since = |ticks| usize::from(clock().time_at(1_000 + ticks)) - EPOCH;

        assert_eq!(since(0), 0);
        assert_eq!(since(3), 1);
        assert_eq!(since(FREQUENCY), 1_000_000_000);

        // Where the product no longer fits into 64 bits: a minute and a century
        assert_eq!(since(60 * FREQUENCY), 60_000_000_000);
        let century = 100 * 365 * 24 * 60 * 60;
        assert_eq!(since(century * FREQUENCY), century as usize * 1_000_000_000);
    }

    /// The counter of another core may be slightly behind.
    #[test]
    fn time_does_not_start_before_the_epoch() {
        assert_eq!(usize::from(clock().time_at(0)), EPOCH);
    }

    #[test]
    fn frequency_ignores_the_cost_of_a_wait() {
        let ticks = |ms| ms as u64 * FREQUENCY / 1_000;
        let cost = 123_456;

        let short = ticks(TSC::SHORT_WAIT) + cost;
        let long = ticks(TSC::LONG_WAIT) + cost;
        assert_eq!(TSC::frequency(short, long), Some(FREQUENCY));

        // A counter that stands still, or jumps
        assert_eq!(TSC::frequency(0, 0), None);
        assert_eq!(TSC::frequency(long, short), None);
        assert_eq!(TSC::frequency(0, u64::MAX), None);
    }

    #[test]
    fn time_is_rounded_down() {
        let clock = TSC {
            frequency: 3,
            ..clock()
        };
        let since = |ticks: u64| usize::from(clock.time_at(1_000 + ticks)) - EPOCH;

        assert_eq!(since(1), 333_333_333);
        assert_eq!(since(2), 666_666_666);
        assert_eq!(since(3), 1_000_000_000);
    }

    /// Both ways to read the time agree.
    #[test]
    fn current_matches_non_blocking_current() {
        let clock = TSC {
            base: TSC::read(),
            ..clock()
        };

        let before = clock.non_blocking_current().unwrap();
        let (now, _token) = clock.current(unsafe { RootToken::forge() }).unwrap();
        let after = clock.non_blocking_current().unwrap();
        assert!(before <= now && now <= after);
    }

    /// Both halves of the counter arrive, and in the right order.
    #[test]
    fn read_matches_core() {
        let mut aux = 0;

        // SAFETY: `TSC::read` needs the same instruction
        let before = unsafe { core::arch::x86_64::__rdtscp(&mut aux) };
        let ticks = TSC::read();
        let after = unsafe { core::arch::x86_64::__rdtscp(&mut aux) };

        assert!((before..=after).contains(&ticks));
    }

    /// With the counter of the CPU the test runs on.
    #[test]
    fn clock_moves_forward() {
        let clock = TSC {
            base: TSC::read(),
            ..clock()
        };

        let first = clock.non_blocking_current().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let second = clock.non_blocking_current().unwrap();
        assert!(usize::from(first) >= EPOCH);
        assert!(second > first);
    }
}
