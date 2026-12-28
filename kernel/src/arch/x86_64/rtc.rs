//! The *Real-Time Clock*, an MC146818 or the chipset's equivalent.
//!
//! The chip keeps date and time on a battery while the machine is off, in the
//! first registers of the CMOS memory. They are reached through two ports: the
//! number of a register goes to port `0x70`, and its contents are then found
//! at port `0x71`.
//!
//! The RTC is where the wall clock comes from, not the clock itself: it only
//! counts whole seconds, and reading it is slow. [`RTC::try_now`] is meant to
//! be called once at boot, and a timer to count on from there.
//!
//! # Assumptions
//!
//! The chip does not say either of these:
//!
//! - It runs in UTC, as Linux and QEMU set it up by default. Windows sets it to
//!   the local time.
//! - The year, of which it only has two digits, is one from 2000 to 2099. Some
//!   chips have a register for the century, but only the ACPI table FADT tells
//!   which one.

use bitfield_struct::bitfield;

use crate::{
    arch::x86_64::io::IOB,
    kernel::{
        locking::{CanAcquire, DriverLevelID, LockId, PreviousToken, mutex::DriverMutex},
        time::Seconds,
        tresult::TResult,
    },
    user::errno::Errno,
};

/// The registers of the CMOS memory that belong to the clock, by number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Register {
    Second = 0x00,
    Minute = 0x02,
    Hour = 0x04,
    Day = 0x07,
    Month = 0x08,
    Year = 0x09,
    StatusA = 0x0a,
    StatusB = 0x0b,
}

/// Status register A, as far as it concerns reading the time.
#[bitfield(u8)]
struct StatusA {
    /// Bits 6-0: divider and rate of the periodic interrupt.
    #[bits(7)]
    __: u8,

    /// Bit 7: an update is in progress or about to start, so the time may
    /// change between reading two registers.
    update_in_progress: bool,
}

/// Status register B, as far as it concerns the format of the time.
#[bitfield(u8)]
#[derive(PartialEq, Eq)]
struct StatusB {
    /// Bit 0: daylight saving time.
    __: bool,

    /// Bit 1: hours count from 0 to 23, rather than from 1 to 12 with bit 7
    /// for the afternoon.
    hours_24: bool,

    /// Bit 2: the registers are binary, rather than BCD.
    binary: bool,

    /// Bits 7-3: interrupts, square wave, and halting updates.
    #[bits(5)]
    __: u8,
}

/// Port `0x70`: selects the register that port `0x71` accesses.
///
/// Bit 7 masks non-maskable interrupts. It is always written as zero here, so
/// they stay enabled.
type IndexPort = IOB<0x70, u8>;

/// Port `0x71`: the contents of the selected register.
type DataPort = IOB<0x71, u8>;

/// The chip, with both of its ports behind one lock: selecting a register and
/// reading it must not be torn apart.
static CHIP: DriverMutex<RTC> = DriverMutex::new(RTC);

/// The RTC, as the value its one lock guards.
///
/// It holds no data, since the chip's state is all in its registers. Only a
/// reference obtained through the lock may reach them.
pub struct RTC;

impl RTC {
    /// The current time, in seconds since the Unix epoch.
    ///
    /// Takes up to a few milliseconds, as an update of the chip has to be
    /// waited for.
    ///
    /// # Errors
    ///
    /// [`Errno::EIO`] if there is no working clock: it never finishes an
    /// update, or holds no valid date.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    pub fn try_now<Token>(token: Token) -> TResult<Token, Seconds, Errno>
    where
        Token: CanAcquire<<DriverLevelID as LockId>::Level> + PreviousToken,
    {
        let (mut rtc, token) = CHIP.acquire(token);
        let snapshot = Snapshot::read(|register| rtc.read(register));
        let token = rtc.release(token);

        let now = snapshot.and_then(Snapshot::to_unix);
        TResult::from_parts(now.ok_or(Errno::EIO), token)
    }

    /// Reads one register.
    fn read(&mut self, register: Register) -> u8 {
        // SAFETY: `&mut self` comes from the guard of `CHIP`, which is what
        // makes access to the ports exclusive. Selecting a register changes
        // nothing else.
        unsafe { IndexPort::write(register as u8) };

        // SAFETY: as above, and reading these registers has no side effect.
        unsafe { DataPort::read() }
    }
}

/// The registers of the clock at one moment, in the format of the chip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Snapshot {
    second: u8,
    minute: u8,
    hour: u8,
    day: u8,
    month: u8,
    year: u8,
    format: StatusB,
}

impl Snapshot {
    /// How often to look for the end of an update before giving up.
    ///
    /// An update takes about 2 ms, and reading a register about 1 µs, so this
    /// is far more than a working clock needs. Without a chip, every register
    /// reads as `0xff`, an update that never ends.
    const MAX_POLLS: usize = 100_000;

    /// How many snapshots to take before giving up on two equal ones. Only an
    /// update in between makes them differ, and there is one per second.
    const MAX_ATTEMPTS: usize = 10;

    /// Reads all registers with `read`, or returns `None` if the clock does not
    /// work.
    ///
    /// Reads until two snapshots in a row are the same: an update may start
    /// after the check for one, if the reads are delayed.
    fn read(mut read: impl FnMut(Register) -> u8) -> Option<Self> {
        let mut previous = Self::read_once(&mut read)?;

        for _ in 0..Self::MAX_ATTEMPTS {
            let current = Self::read_once(&mut read)?;
            if current == previous {
                return Some(current);
            }
            previous = current;
        }

        None
    }

    /// Waits until no update is in progress, and reads every register once.
    fn read_once(read: &mut impl FnMut(Register) -> u8) -> Option<Self> {
        let mut polls = 0;
        while StatusA::from_bits(read(Register::StatusA)).update_in_progress() {
            polls += 1;
            if polls == Self::MAX_POLLS {
                return None;
            }
            core::hint::spin_loop();
        }

        Some(Self {
            second: read(Register::Second),
            minute: read(Register::Minute),
            hour: read(Register::Hour),
            day: read(Register::Day),
            month: read(Register::Month),
            year: read(Register::Year),
            format: StatusB::from_bits(read(Register::StatusB)),
        })
    }

    /// The seconds since the Unix epoch, or `None` if this is no valid date.
    fn to_unix(self) -> Option<Seconds> {
        let second = self.number(self.second)?;
        let minute = self.number(self.minute)?;
        let hour = self.hour()?;
        let day = self.number(self.day)?;
        let month = self.number(self.month)?;
        let year = self.number(self.year)?;

        if second > 59 || minute > 59 || year > 99 {
            return None;
        }

        // From 2000 to 2099, every fourth year is a leap year
        let february = if year.is_multiple_of(4) { 29 } else { 28 };
        let months = [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        let month = month.checked_sub(1)?;
        if day == 0 || day > *months.get(month)? {
            return None;
        }

        /// Days from 1970-01-01 to 2000-01-01.
        const DAYS_TO_2000: usize = 10_957;

        let leap_days = year.div_ceil(4);
        let days_before_month: usize = months[..month].iter().sum();
        let days = DAYS_TO_2000 + year * 365 + leap_days + days_before_month + day - 1;

        Some(Seconds::from(
            ((days * 24 + hour) * 60 + minute) * 60 + second,
        ))
    }

    /// The hour from 0 to 23, or `None` if it is invalid.
    fn hour(self) -> Option<usize> {
        /// Set for the afternoon if hours count to 12, in BCD, too.
        const PM: u8 = 1 << 7;

        if self.format.hours_24() {
            return self.number(self.hour).filter(|&hour| hour < 24);
        }

        // 12 comes before 1, both at midnight and at noon
        match self.number(self.hour & !PM)? {
            hour @ 1..=12 if self.hour & PM != 0 => Some(hour % 12 + 12),
            hour @ 1..=12 => Some(hour % 12),
            _ => None,
        }
    }

    /// The number a register holds, or `None` if it is no valid BCD.
    fn number(self, value: u8) -> Option<usize> {
        if self.format.binary() {
            return Some(value.into());
        }

        let (tens, ones) = (value >> 4, value & 0xf);
        (tens < 10 && ones < 10).then_some((tens * 10 + ones).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BCD_24: StatusB = StatusB::from_bits(0b010);
    const BCD_12: StatusB = StatusB::from_bits(0b000);
    const BINARY_24: StatusB = StatusB::from_bits(0b110);
    const BINARY_12: StatusB = StatusB::from_bits(0b100);

    /// 2026-12-28 13:45:59 in BCD, `1798465559` in Unix time.
    const DATE: Snapshot = Snapshot {
        second: 0x59,
        minute: 0x45,
        hour: 0x13,
        day: 0x28,
        month: 0x12,
        year: 0x26,
        format: BCD_24,
    };

    /// Midnight of a day given in BCD, in Unix time.
    fn midnight(year: u8, month: u8, day: u8) -> Option<usize> {
        let snapshot = Snapshot {
            second: 0,
            minute: 0,
            hour: 0,
            day,
            month,
            year,
            format: BCD_24,
        };
        snapshot.to_unix().map(usize::from)
    }

    /// The contents of `register` in a chip that shows `snapshot`.
    fn register(snapshot: &Snapshot, register: Register) -> u8 {
        match register {
            Register::Second => snapshot.second,
            Register::Minute => snapshot.minute,
            Register::Hour => snapshot.hour,
            Register::Day => snapshot.day,
            Register::Month => snapshot.month,
            Register::Year => snapshot.year,
            Register::StatusA => 0x26,
            Register::StatusB => snapshot.format.into_bits(),
        }
    }

    #[test]
    fn status_bits_match_the_hardware_layout() {
        assert!(StatusA::from_bits(0b1000_0000).update_in_progress());
        assert!(!StatusA::from_bits(0b0111_1111).update_in_progress());

        assert!(StatusB::from_bits(0b0000_0010).hours_24());
        assert!(!StatusB::from_bits(0b1111_1101).hours_24());
        assert!(StatusB::from_bits(0b0000_0100).binary());
        assert!(!StatusB::from_bits(0b1111_1011).binary());
    }

    /// Expected values as printed by `date -u -d <date> +%s`.
    #[test]
    fn dates_convert_to_unix_time() {
        assert_eq!(DATE.to_unix().map(usize::from), Some(1_798_465_559));

        assert_eq!(midnight(0x00, 0x01, 0x01), Some(946_684_800));
        // Around the leap day of a leap year, and without one
        assert_eq!(midnight(0x24, 0x02, 0x29), Some(1_709_164_800));
        assert_eq!(midnight(0x24, 0x03, 0x01), Some(1_709_251_200));
        assert_eq!(midnight(0x25, 0x03, 0x01), Some(1_740_787_200));
        assert_eq!(midnight(0x99, 0x12, 0x31), Some(4_102_358_400));
    }

    /// Every day from 2000 to 2099 comes 24 hours after the one before.
    #[test]
    fn days_follow_each_other() {
        let bcd = |value: u8| (value / 10) << 4 | value % 10;
        let mut expected = 946_684_800;
        let mut days = 0;

        for year in 0..100 {
            for month in 1..=12 {
                for day in 1..=31 {
                    if let Some(time) = midnight(bcd(year), bcd(month), bcd(day)) {
                        assert_eq!(time, expected, "{year}-{month}-{day}");
                        expected += 24 * 60 * 60;
                        days += 1;
                    }
                }
            }
        }

        assert_eq!(days, 100 * 365 + 25);
    }

    #[test]
    fn every_format_is_understood() {
        let binary = Snapshot {
            second: 59,
            minute: 45,
            hour: 13,
            day: 28,
            month: 12,
            year: 26,
            format: BINARY_24,
        };
        assert_eq!(binary.to_unix(), DATE.to_unix());

        let hour = |hour, format| {
            Snapshot {
                hour,
                format,
                ..DATE
            }
            .hour()
        };
        for (format, twelve) in [(BCD_12, 0x12), (BINARY_12, 12)] {
            assert_eq!(hour(twelve, format), Some(0));
            assert_eq!(hour(0x01, format), Some(1));
            assert_eq!(hour(twelve | 0x80, format), Some(12));
            assert_eq!(hour(0x01 | 0x80, format), Some(13));
            assert_eq!(hour(0x00, format), None);
            assert_eq!(hour(twelve + 1, format), None);
        }
        assert_eq!(hour(0x23, BCD_24), Some(23));
        assert_eq!(hour(0x24, BCD_24), None);
    }

    #[test]
    fn invalid_dates_are_refused() {
        let invalid = [
            Snapshot {
                second: 0x60,
                ..DATE
            },
            Snapshot {
                minute: 0x60,
                ..DATE
            },
            // No BCD
            Snapshot {
                minute: 0x1a,
                ..DATE
            },
            Snapshot { year: 0xa0, ..DATE },
            Snapshot { day: 0x00, ..DATE },
            Snapshot { day: 0x32, ..DATE },
            Snapshot {
                month: 0x00,
                ..DATE
            },
            Snapshot {
                month: 0x13,
                ..DATE
            },
            // As a binary number, valid but for the range
            Snapshot {
                second: 59,
                minute: 45,
                hour: 13,
                day: 28,
                month: 12,
                year: 100,
                format: BINARY_24,
            },
            // 2026 is no leap year
            Snapshot {
                month: 0x02,
                day: 0x29,
                ..DATE
            },
        ];
        for snapshot in invalid {
            assert_eq!(snapshot.to_unix(), None, "{snapshot:?}");
        }
    }

    /// An update waited for, and one in the middle of a snapshot, which mixes
    /// the old time with the new one.
    #[test]
    fn a_torn_snapshot_is_read_again() {
        let new = Snapshot {
            second: 0x00,
            minute: 0x46,
            ..DATE
        };
        let mut polls = 0;
        let mut seconds = 0;

        let snapshot = Snapshot::read(|wanted| {
            // Once the second is read for the first time, the minute changes
            let current = if seconds == 0 { DATE } else { new };
            match wanted {
                Register::StatusA if polls < 3 => {
                    polls += 1;
                    0x80
                }
                Register::Second => {
                    seconds += 1;
                    current.second
                }
                _ => register(&current, wanted),
            }
        });

        assert_eq!(snapshot, Some(new));
        assert_eq!((polls, seconds), (3, 3));
    }

    #[test]
    fn a_broken_clock_is_given_up() {
        // No chip
        assert_eq!(Snapshot::read(|_| 0xff), None);

        // Never the same twice
        let mut count = 0u8;
        let snapshot = Snapshot::read(|wanted| match wanted {
            Register::Second => {
                count = count.wrapping_add(1);
                count
            }
            _ => register(&DATE, wanted),
        });
        assert_eq!(snapshot, None);
    }
}
