//! Atomically reference-counted shared ownership.
//!
//! # Overview
//!
//! [`Arc`] hands the same value to several owners and keeps it alive until the
//! last of them is gone. The value and the reference count live in one
//! allocation taken from an [`Allocator`] at the `MemoryManagement` level —
//! the kernel [`Heap`] unless another one is named, which is what
//! `Arc<T>` resolves to.
//!
//! # Tokens and dropping
//!
//! Allocating and freeing go through the kernel's lock-level token system (see
//! [`crate::kernel::locking`]), so both ends of an `Arc`'s life need a token:
//! [`try_new`](Arc::try_new) takes one, and so does
//! [`release`](Arc::release), which is how a handle is given up.
//!
//! [`Drop::drop`] cannot be handed a token, so it cannot free anything. A
//! handle that is *not* the last one only has to decrement the count, which
//! needs no token — dropping such a handle implicitly is therefore fine. The
//! last handle, though, would have to free the allocation, so dropping it
//! implicitly panics instead of leaking, in the same way a non-empty
//! [`RbTree`](crate::kernel::rbtree::RbTree) does. Give up every handle with
//! [`release`](Arc::release) and this never comes up.
//!
//! # Weak handles
//!
//! A [`Weak`], made by [`Arc::downgrade`], refers to the value without keeping
//! it alive; [`Weak::upgrade`] turns it back into an [`Arc`] for as long as the
//! value exists. That is what a cache or a pointer back to a parent needs,
//! where a second `Arc` would keep the value alive forever.
//!
//! The value is dropped with the last `Arc`, but the block it lived in is only
//! freed once the last `Weak` is gone, too. A `Weak` that outlives the value
//! may therefore be the one to free the block, so the rule for dropping is the
//! same: give it up with [`Weak::release`], as dropping the last one implicitly
//! panics.
//!
//! Both counts share one atomic word, so [`Arc::get_mut`] can check in a single
//! load that there is no other handle of either kind. With two words it would
//! have to lock one of them for a moment, and an interrupt handler waiting for
//! that lock on the same core would wait forever.
//!
//! # Unsized values
//!
//! Only a sized value can be put into an `Arc`, but the handle then coerces: an
//! `Arc<T>` to an `Arc<dyn Trait>`, an `Arc<[T; N]>` to an `Arc<[T]>`, and a
//! [`Weak`] likewise.

use crate::kernel::tresult::TResult;
use core::alloc::Layout;
use core::borrow::Borrow;
use core::fmt;
use core::marker::{PhantomData, Unsize};
use core::mem::{self, ManuallyDrop, MaybeUninit, offset_of};
use core::ops::{CoerceUnsized, Deref};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering, fence};

use crate::{
    kernel::locking::{CanAcquire, LockId, MemoryManagementLevelID, PreviousToken},
    mem::allocator::{Allocator, Error},
    mem::heap::Heap,
};

/// Upper bound on either count.
///
/// Reaching it means handles were leaked by the billion, and continuing would
/// eventually carry one count into the other and free the value while it is
/// still in use. It is half of what a count can hold, so that the check may
/// come after the increment: the other cores cannot use up the other half in
/// between.
const MAX_REFCOUNT: usize = i32::MAX as usize;

/// One strong handle, in [`Counts`].
const STRONG: u64 = 1;
/// One weak handle, in [`Counts`].
const WEAK: u64 = 1 << 32;

/// Both reference counts at one moment.
#[derive(Clone, Copy)]
struct Snapshot(u64);

impl Snapshot {
    /// Number of [`Arc`]s.
    const fn strong(self) -> usize {
        self.0 as u32 as usize
    }

    /// Number of [`Weak`]s, plus one that all [`Arc`]s hold together.
    const fn weak(self) -> usize {
        (self.0 >> 32) as usize
    }

    /// Number of [`Weak`]s alone.
    const fn weak_handles(self) -> usize {
        match self.strong() {
            0 => self.weak(),
            _ => self.weak() - 1,
        }
    }
}

/// The reference counts of an allocation: strong in the lower half of the
/// word, weak in the upper half.
///
/// The strong count keeps the value alive, the weak count keeps the block
/// alive. All [`Arc`]s together hold one weak count, given up after the value
/// was dropped, so that the block cannot be freed while that is going on.
///
/// Every change is a read-modify-write of the one word, so an `Acquire` read
/// of it synchronises with every `Release` decrement of either count before.
struct Counts(AtomicU64);

impl Counts {
    /// The counts of a new allocation: one [`Arc`], and the weak count it
    /// holds.
    const fn new() -> Self {
        Self(AtomicU64::new(STRONG + WEAK))
    }

    fn load(&self, order: AtomicOrdering) -> Snapshot {
        Snapshot(self.0.load(order))
    }

    /// Adds a strong count, for a caller that holds one already.
    fn add_strong(&self) {
        // `Relaxed` is enough: the caller's handle already proves the value is
        // alive, and the count is only ever *read* for ordering when it drops
        // to zero, which the release path orders.
        let old = Snapshot(self.0.fetch_add(STRONG, AtomicOrdering::Relaxed));

        if old.strong() > MAX_REFCOUNT {
            panic!("Arc strong count overflow");
        }
    }

    /// Adds a weak count, for a caller that holds a count of either kind.
    fn add_weak(&self) {
        // `Relaxed`, as in `add_strong`.
        let old = Snapshot(self.0.fetch_add(WEAK, AtomicOrdering::Relaxed));

        if old.weak() > MAX_REFCOUNT {
            panic!("Arc weak count overflow");
        }
    }

    /// Adds a strong count unless there is none left, i.e. unless the value is
    /// gone. Returns whether it did.
    fn try_add_strong(&self) -> bool {
        // `Acquire` on success, so that the value is seen as it was when the
        // handle that is being joined was made.
        let result =
            self.0
                .try_update(AtomicOrdering::Acquire, AtomicOrdering::Relaxed, |counts| {
                    match Snapshot(counts).strong() {
                        0 => None,
                        _ => Some(counts + STRONG),
                    }
                });

        match result {
            Ok(old) if Snapshot(old).strong() > MAX_REFCOUNT => {
                panic!("Arc strong count overflow")
            }
            Ok(_) => true,
            Err(_) => false,
        }
    }

    /// Takes the strong count from one to zero. Returns `false`, changing
    /// nothing, if there are other strong handles.
    fn try_take_last_strong(&self) -> bool {
        // `Acquire` on success pairs with the `Release` of the handles released
        // before, so their writes to the value are visible to the caller.
        self.0
            .try_update(
                AtomicOrdering::Acquire,
                AtomicOrdering::Relaxed,
                |counts| match Snapshot(counts).strong() {
                    1 => Some(counts - STRONG),
                    _ => None,
                },
            )
            .is_ok()
    }

    /// Gives up a strong count. Returns `true` if it was the last one: the
    /// caller then owns the value, and the weak count of all [`Arc`]s.
    fn sub_strong(&self) -> bool {
        // `Release`, so that everything this owner wrote to the value is
        // visible to whoever ends up dropping it.
        let old = Snapshot(self.0.fetch_sub(STRONG, AtomicOrdering::Release));

        if old.strong() != 1 {
            return false;
        }

        // The fence pairs with the `Release` above of every other handle.
        fence(AtomicOrdering::Acquire);
        true
    }

    /// Gives up a weak count. Returns `true` if it was the last one: the
    /// caller then owns the block.
    fn sub_weak(&self) -> bool {
        // As in `sub_strong`, with the block in place of the value.
        let old = Snapshot(self.0.fetch_sub(WEAK, AtomicOrdering::Release));

        if old.weak() != 1 {
            return false;
        }

        fence(AtomicOrdering::Acquire);
        true
    }
}

/// The shared allocation: the counts, the allocator that owns the block, and
/// the value itself.
///
/// The allocator is kept here rather than in each handle, so that a handle
/// stays a single pointer, cloning one needs nothing from the allocator, and
/// the block is always freed by the very allocator it came from. `data` comes
/// last, which is what allows `T` to be unsized.
///
/// `repr(C)` pins the field order, so that the offset of `data` depends only
/// on `A` and the alignment of the value — [`Arc::from_raw`] relies on that to
/// find its way back from the value to the block.
#[repr(C)]
struct ArcInner<T: ?Sized, A: Allocator<MemoryManagementLevelID>> {
    /// Number of live handles on this allocation.
    counts: Counts,
    /// The allocator the block came from, and will go back to.
    alloc: A,
    /// The shared value.
    data: T,
}

/// A shared, reference-counted handle on a value of type `T`.
///
/// Cloning a handle is an atomic increment and hands out another owner of the
/// same value; [`release`](Arc::release) gives one up. The value is dropped
/// when the last handle is released, and its memory returned to `A` unless a
/// [`Weak`] still refers to it.
///
/// # Type parameters
///
/// - `T` — the shared value.
/// - `A` — allocator for the one block holding count, allocator and value.
///   Defaults to the kernel [`Heap`].
///
/// # Dropping
///
/// Dropping the last handle implicitly panics; see the
/// [module documentation](self).
pub struct Arc<T: ?Sized, A: Allocator<MemoryManagementLevelID> = Heap> {
    ptr: NonNull<ArcInner<T, A>>,
    /// Marks the inner as owned, so that drop checking sees `T` and `A` as
    /// values this handle may drop.
    phantom: PhantomData<ArcInner<T, A>>,
}

// SAFETY: the handle shares `T` and `A` across threads, so both have to be
// `Sync` to be reachable from several of them and `Send` because the last
// thread to release is the one that drops them. The count itself is atomic.
unsafe impl<T, A> Send for Arc<T, A>
where
    T: ?Sized + Send + Sync,
    A: Allocator<MemoryManagementLevelID> + Send + Sync,
{
}

// SAFETY: as above.
unsafe impl<T, A> Sync for Arc<T, A>
where
    T: ?Sized + Send + Sync,
    A: Allocator<MemoryManagementLevelID> + Send + Sync,
{
}

impl<T, U, A> CoerceUnsized<Arc<U, A>> for Arc<T, A>
where
    T: ?Sized + Unsize<U>,
    U: ?Sized,
    A: Allocator<MemoryManagementLevelID>,
{
}

impl<T, A: Allocator<MemoryManagementLevelID>> Arc<MaybeUninit<T>, A> {
    /// Allocates the memory for a value that follows with
    /// [`init`](Self::init).
    ///
    /// For a value that must not be dropped, as [`try_new_in`](Self::try_new_in)
    /// does without memory: with this, it is created once there is some.
    /// [`release`](Self::release) gives the memory up again.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `alloc` cannot serve the request; `alloc` is
    /// dropped in that case.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    pub fn try_new_uninit_in<Token>(alloc: A, token: Token) -> TResult<Token, Self, Error>
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        Self::try_new_in(MaybeUninit::uninit(), alloc, token)
    }

    /// Moves `value` into the memory. Cannot fail.
    ///
    /// # Panics
    ///
    /// If this is not the only handle.
    pub fn init(self, value: T) -> Arc<T, A> {
        let mut this = self;
        this.get_mut().expect("The memory is shared").write(value);

        // The count of `this` passes on to the handle returned.
        let this = ManuallyDrop::new(this);

        // `ArcInner` is `repr(C)` and `MaybeUninit<T>` has the layout of `T`, so
        // both types of the block have the same layout. The value was
        // initialised above.
        Arc {
            ptr: this.ptr.cast(),
            phantom: PhantomData,
        }
    }
}

impl<T, A: Allocator<MemoryManagementLevelID>> Arc<T, A> {
    /// Puts `value` into a new allocation from `alloc` and returns the first
    /// handle on it.
    ///
    /// The allocator is moved into the allocation, so it is also the one that
    /// will free it. Pass a shared reference (`&A`, which [`Allocator`] is
    /// implemented for) or a handle like [`Heap`] to share one allocator
    /// between several `Arc`s.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if `alloc` cannot serve the request; `value` and
    /// `alloc` are dropped in that case.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    pub fn try_new_in<Token>(value: T, alloc: A, token: Token) -> TResult<Token, Self, Error>
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        let layout = Layout::new::<ArcInner<T, A>>();

        let (ptr, token) = alloc
            .allocate(layout, token)
            .map(|ptr| ptr.cast::<ArcInner<T, A>>())?;

        // Field by field rather than as a whole `ArcInner`, which would be put
        // together on the stack first, with one more copy of a large value.
        //
        // SAFETY: `ptr` is freshly allocated with the layout of an
        // `ArcInner<T, A>` and owned by this call alone, and this initialises
        // every field exactly once.
        unsafe {
            let inner = ptr.as_ptr();
            (&raw mut (*inner).counts).write(Counts::new());
            (&raw mut (*inner).alloc).write(alloc);
            (&raw mut (*inner).data).write(value);
        }

        TResult::Ok((
            Self {
                ptr,
                phantom: PhantomData,
            },
            token,
        ))
    }

    /// Takes the value back out if this is the only handle on it.
    ///
    /// On success the value is returned, and the allocation freed unless a
    /// [`Weak`] still refers to it; no `Weak` can be upgraded any more. If
    /// other `Arc`s exist, this handle comes back untouched as
    /// `Err((self, token))`.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    pub fn try_unwrap<Token>(self, token: Token) -> TResult<Token, T, Self>
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        // The handle must not be dropped along the success path: its `Drop`
        // would decrement a count this call has already taken to zero.
        let this = ManuallyDrop::new(self);

        // Claiming the count means going straight from one to zero: any other
        // handle would either be counted here, or be a clone of this one,
        // which cannot happen while this call owns it.
        if !this.counts().try_take_last_strong() {
            return TResult::Err((ManuallyDrop::into_inner(this), token));
        }

        // SAFETY: this call took the strong count to zero.
        TResult::Ok(unsafe { this.take_value(token) })
    }

    /// Gives up this handle, handing the value back if it was the last one.
    ///
    /// Like [`release`](Arc::release), except that the last handle gets the
    /// value instead of having it dropped. Unlike
    /// [`try_unwrap`](Arc::try_unwrap), the handle is always given up, so of
    /// all the handles given up this way, however many at once, exactly one
    /// gets the value.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned.
    pub fn into_inner<Token>(this: Self, token: Token) -> (Option<T>, Token)
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        // The count is decremented right here, so `Drop` must not run and do
        // it a second time.
        let this = ManuallyDrop::new(this);

        if !this.counts().sub_strong() {
            return (None, token);
        }

        // SAFETY: this call took the strong count to zero.
        let (value, token) = unsafe { this.take_value(token) };

        (Some(value), token)
    }

    /// Moves the value out and gives up the weak count of all `Arc`s.
    ///
    /// # Safety
    ///
    /// The caller must have taken the strong count to zero, and must not use
    /// `self` afterwards.
    unsafe fn take_value<Token>(&self, token: Token) -> (T, Token)
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        // SAFETY: the strong count is zero, so nobody else reaches the value,
        // and it is moved out for good. The block is still there, kept by the
        // weak count given up below.
        let value = unsafe { ptr::read(&raw const (*self.ptr.as_ptr()).data) };

        // SAFETY: the `Arc`s are gone, so their weak count is this call's to
        // give up, and the value was moved out above.
        let token = unsafe { release_weak(self.ptr, token) };

        (value, token)
    }
}

impl<T> Arc<T, Heap> {
    /// Puts `value` on the kernel [`Heap`] and returns the first handle on it.
    ///
    /// Shorthand for [`try_new_in`](Arc::try_new_in) with the default
    /// allocator.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the heap cannot serve the request; `value` is
    /// dropped in that case.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned in both arms.
    pub fn try_new<Token>(value: T, token: Token) -> TResult<Token, Self, Error>
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        Self::try_new_in(value, Heap, token)
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Arc<T, A> {
    /// Borrows the shared allocation.
    #[inline]
    fn inner(&self) -> &ArcInner<T, A> {
        // SAFETY: this handle is live, so it holds one strong count and the
        // allocation cannot have been freed.
        unsafe { self.ptr.as_ref() }
    }

    /// Borrows the reference counts.
    #[inline]
    fn counts(&self) -> &Counts {
        &self.inner().counts
    }

    /// Makes a [`Weak`] handle on the same value, which does not keep it
    /// alive.
    ///
    /// Needs no token, as nothing is allocated.
    ///
    /// # Panics
    ///
    /// If the weak count has run away past [`MAX_REFCOUNT`].
    pub fn downgrade(this: &Self) -> Weak<T, A> {
        this.counts().add_weak();

        Weak {
            ptr: this.ptr,
            phantom: PhantomData,
        }
    }

    /// Gives up this handle, dropping the value once it was the last one.
    ///
    /// This is the counterpart to [`try_new`](Arc::try_new) and the only way
    /// to hand a handle back: `Drop` cannot free anything, because it cannot
    /// be given a token.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned.
    pub fn release<Token>(self, token: Token) -> Token
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        // The count is decremented right here, so `Drop` must not run and do
        // it a second time.
        let this = ManuallyDrop::new(self);

        if !this.counts().sub_strong() {
            return token;
        }

        // SAFETY: this handle took the strong count to zero, so nobody else
        // reaches the value, and it has not been dropped before. The block is
        // still there, kept by the weak count given up below.
        unsafe { ptr::drop_in_place(&raw mut (*this.ptr.as_ptr()).data) };

        // SAFETY: the `Arc`s are gone, so their weak count is this call's to
        // give up, and the value was dropped above.
        unsafe { release_weak(this.ptr, token) }
    }

    /// Returns the number of live `Arc`s on the shared value.
    ///
    /// A snapshot: another core may add or drop handles right after the read,
    /// so this is only reliable where the caller knows no one else can hold
    /// one — for the rest, [`get_mut`](Arc::get_mut) and
    /// [`try_unwrap`](Arc::try_unwrap) do the check without the race.
    #[inline]
    pub fn strong_count(&self) -> usize {
        self.counts().load(AtomicOrdering::Acquire).strong()
    }

    /// Returns the number of live [`Weak`]s on the shared value.
    ///
    /// A snapshot, as [`strong_count`](Arc::strong_count) is.
    #[inline]
    pub fn weak_count(&self) -> usize {
        self.counts().load(AtomicOrdering::Acquire).weak_handles()
    }

    /// Returns `true` if both handles refer to the same allocation.
    #[inline]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        ptr::addr_eq(this.ptr.as_ptr(), other.ptr.as_ptr())
    }

    /// Borrows the allocator the shared allocation came from.
    #[inline]
    pub fn allocator(&self) -> &A {
        &self.inner().alloc
    }

    /// Turns this handle into a raw pointer to the value.
    ///
    /// The handle's strong count is not given up: it travels with the pointer
    /// until [`from_raw`](Arc::from_raw) turns it back into a handle, so the
    /// value stays alive and the pointer valid in between. Never calling
    /// `from_raw` leaks the value.
    #[inline]
    pub fn into_raw(this: Self) -> *const T {
        // The count moves into the pointer, so `Drop` must not decrement it.
        let this = ManuallyDrop::new(this);

        // SAFETY: the handle is live, so the allocation is too. No reference
        // is created, only a pointer to the field.
        unsafe { &raw const (*this.ptr.as_ptr()).data }
    }

    /// Turns a pointer from [`into_raw`](Arc::into_raw) back into a handle.
    ///
    /// # Safety
    ///
    /// `ptr` must have been returned by [`Arc::into_raw`] on an `Arc<U, A>`
    /// with the same allocator type `A`, where `U` is `T` or a sized type that
    /// `T` was coerced from (e.g. `[u8; 3]` for `[u8]`). Each such pointer
    /// carries exactly one strong count and must be turned back into a handle
    /// at most once.
    #[inline]
    pub unsafe fn from_raw(ptr: *const T) -> Self {
        // SAFETY: per the caller's promise the pointer still carries a strong
        // count, so the value behind it is live and may be borrowed to read
        // its alignment.
        let align = mem::align_of_val(unsafe { &*ptr });

        // `repr(C)` lays the fields out one after the other, so `data` starts
        // at the end of `alloc`, rounded up to the alignment of the value. The
        // header is identical for every `T`, so `ArcInner<(), A>` has it too.
        let offset =
            (offset_of!(ArcInner<(), A>, alloc) + mem::size_of::<A>()).next_multiple_of(align);

        // SAFETY: `ptr` points `offset` bytes into the block it came from, so
        // stepping back stays inside it and lands on the start of the inner.
        // The cast keeps the pointer metadata, which `ArcInner<T, A>` shares
        // with `T`.
        let inner = unsafe { ptr.byte_sub(offset) } as *mut ArcInner<T, A>;

        Self {
            // SAFETY: the start of a live allocation is never null.
            ptr: unsafe { NonNull::new_unchecked(inner) },
            phantom: PhantomData,
        }
    }

    /// Returns a mutable borrow of the value if this is the only handle on it,
    /// and `None` otherwise.
    ///
    /// A [`Weak`] counts as a handle here: it could be upgraded while the
    /// borrow lives.
    #[inline]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        // One strong count and only the weak count that goes with it mean this
        // handle is the only one: no other handle exists to be cloned,
        // downgraded or upgraded, and this one cannot be while it is borrowed
        // exclusively. Both counts come from one load, so neither can have
        // moved into the other in between. `Acquire` pairs with the `Release`
        // of the handles released before, so their writes are visible through
        // the borrow.
        let counts = self.counts().load(AtomicOrdering::Acquire);
        if counts.strong() != 1 || counts.weak() != 1 {
            return None;
        }

        // SAFETY: the allocation is live and, per the check above, reachable
        // through this handle alone, which is borrowed exclusively for as long
        // as the returned borrow lives.
        Some(unsafe { &mut (*self.ptr.as_ptr()).data })
    }
}

/// Gives up one weak count of the block at `inner`, and frees the block if it
/// was the last one.
///
/// # Safety
///
/// The caller must own the weak count it gives up, and must not use `inner`
/// afterwards. If it is the last one, the value must have been dropped or moved
/// out already, which holds whenever the `Arc`s give theirs up after that.
unsafe fn release_weak<T, A, Token>(inner: NonNull<ArcInner<T, A>>, token: Token) -> Token
where
    T: ?Sized,
    A: Allocator<MemoryManagementLevelID>,
    Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
{
    // SAFETY: the caller's weak count keeps the block alive. Only the counts
    // are borrowed, as another core may be dropping the value.
    if !unsafe { &(*inner.as_ptr()).counts }.sub_weak() {
        return token;
    }

    // SAFETY: the last count is gone, so nobody else reaches the block, and it
    // has not been freed yet. Only the size and alignment are taken from the
    // borrow: they come from the type or the pointer's metadata, not from the
    // value, which is gone.
    let layout = Layout::for_value(unsafe { inner.as_ref() });

    // SAFETY: as above. This moves the allocator out of the block before the
    // block is handed back to it; nothing reads the field again.
    let alloc = unsafe { ptr::read(&raw const (*inner.as_ptr()).alloc) };

    // SAFETY: the block came from `alloc` with this very layout, has not been
    // freed before, and nothing touches it after this call.
    unsafe { alloc.deallocate(inner.cast::<u8>(), layout, token) }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Clone for Arc<T, A> {
    /// Hands out another handle on the same value.
    ///
    /// # Panics
    ///
    /// If the strong count has run away past [`MAX_REFCOUNT`], which no
    /// legitimate number of handles can reach.
    fn clone(&self) -> Self {
        self.counts().add_strong();

        Self {
            ptr: self.ptr,
            phantom: PhantomData,
        }
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Drop for Arc<T, A> {
    /// Gives up a handle that is not the last one.
    ///
    /// # Panics
    ///
    /// If this was the last handle: freeing the allocation needs a token,
    /// which `Drop` cannot be given, so the alternative would be to leak the
    /// value silently. Use [`Arc::release`] instead.
    fn drop(&mut self) {
        if self.counts().sub_strong() {
            panic!("The last Arc must never be dropped. Use Arc::release(...) instead!");
        }
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Deref for Arc<T, A> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.inner().data
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> AsRef<T> for Arc<T, A> {
    #[inline]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Borrow<T> for Arc<T, A> {
    #[inline]
    fn borrow(&self) -> &T {
        self
    }
}

impl<T: ?Sized + fmt::Debug, A: Allocator<MemoryManagementLevelID>> fmt::Debug for Arc<T, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: ?Sized + fmt::Display, A: Allocator<MemoryManagementLevelID>> fmt::Display for Arc<T, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

/// A handle on the value of an [`Arc`] that does not keep it alive.
///
/// Made by [`Arc::downgrade`]. The value is only reached through
/// [`upgrade`](Weak::upgrade), which fails once the last `Arc` is gone.
///
/// # Dropping
///
/// A `Weak` keeps the block the value lived in, so the last one may have to
/// free it and is given up with [`release`](Weak::release). Dropping one
/// implicitly is fine while an `Arc` or another `Weak` exists, and panics
/// otherwise; see the [module documentation](self).
pub struct Weak<T: ?Sized, A: Allocator<MemoryManagementLevelID> = Heap> {
    /// The block is live, but the value in it may be gone or being dropped by
    /// another core, so this must never be borrowed as a whole.
    ptr: NonNull<ArcInner<T, A>>,
    phantom: PhantomData<ArcInner<T, A>>,
}

// SAFETY: a `Weak` can be upgraded to an `Arc` wherever it is, so it needs what
// the `Arc` needs.
unsafe impl<T, A> Send for Weak<T, A>
where
    T: ?Sized + Send + Sync,
    A: Allocator<MemoryManagementLevelID> + Send + Sync,
{
}

// SAFETY: as above.
unsafe impl<T, A> Sync for Weak<T, A>
where
    T: ?Sized + Send + Sync,
    A: Allocator<MemoryManagementLevelID> + Send + Sync,
{
}

impl<T, U, A> CoerceUnsized<Weak<U, A>> for Weak<T, A>
where
    T: ?Sized + Unsize<U>,
    U: ?Sized,
    A: Allocator<MemoryManagementLevelID>,
{
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Weak<T, A> {
    /// Borrows the reference counts.
    #[inline]
    fn counts(&self) -> &Counts {
        // SAFETY: this handle holds a weak count, so the block is live. Only
        // the counts are borrowed, see `ptr`.
        unsafe { &(*self.ptr.as_ptr()).counts }
    }

    /// Returns an [`Arc`] on the value, or `None` if the value is gone.
    ///
    /// Needs no token, but the `Arc` is a handle like any other: it may turn
    /// out to be the last one, so give it up with [`Arc::release`].
    ///
    /// # Panics
    ///
    /// If the strong count has run away past [`MAX_REFCOUNT`].
    pub fn upgrade(&self) -> Option<Arc<T, A>> {
        if !self.counts().try_add_strong() {
            return None;
        }

        // The strong count added above belongs to this handle.
        Some(Arc {
            ptr: self.ptr,
            phantom: PhantomData,
        })
    }

    /// Gives up this handle, freeing the block if the value is gone and this
    /// was the last `Weak`.
    ///
    /// # Token
    ///
    /// The `token` is consumed and returned.
    pub fn release<Token>(self, token: Token) -> Token
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        // The count is decremented right here, so `Drop` must not run and do
        // it a second time.
        let this = ManuallyDrop::new(self);

        // SAFETY: the weak count is this handle's own, which is not used again.
        unsafe { release_weak(this.ptr, token) }
    }

    /// Returns the number of live [`Arc`]s on the value; zero if it is gone.
    ///
    /// A snapshot, see [`Arc::strong_count`]. To use the value,
    /// [`upgrade`](Weak::upgrade) without asking first.
    #[inline]
    pub fn strong_count(&self) -> usize {
        self.counts().load(AtomicOrdering::Acquire).strong()
    }

    /// Returns the number of live `Weak`s, this one included.
    ///
    /// A snapshot, and one too high while another core is dropping the value.
    #[inline]
    pub fn weak_count(&self) -> usize {
        self.counts().load(AtomicOrdering::Acquire).weak_handles()
    }

    /// Returns `true` if both handles refer to the same allocation.
    #[inline]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        ptr::addr_eq(this.ptr.as_ptr(), other.ptr.as_ptr())
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Clone for Weak<T, A> {
    /// Hands out another weak handle, whether or not the value is still there.
    ///
    /// # Panics
    ///
    /// If the weak count has run away past [`MAX_REFCOUNT`].
    fn clone(&self) -> Self {
        self.counts().add_weak();

        Self {
            ptr: self.ptr,
            phantom: PhantomData,
        }
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> Drop for Weak<T, A> {
    /// Gives up a handle that is not the last one of either kind.
    ///
    /// # Panics
    ///
    /// If the block would have to be freed, which needs a token. Use
    /// [`Weak::release`] instead.
    fn drop(&mut self) {
        if self.counts().sub_weak() {
            panic!("The last Weak must never be dropped. Use Weak::release(...) instead!");
        }
    }
}

impl<T: ?Sized, A: Allocator<MemoryManagementLevelID>> fmt::Debug for Weak<T, A> {
    /// Does not show the value: that would take an upgrade, and with it an
    /// [`Arc`] that could not be released.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(Weak)")
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::AtomicUsize;

    use crate::{
        kernel::locking::{EpilogueLevel, RootToken},
        utils::testing::HeapAllocator,
    };

    use super::*;

    /// `Arc<T>` has to resolve to the kernel heap without naming it. Never
    /// called — this only has to compile.
    #[allow(dead_code)]
    fn default_allocator_is_the_heap<Token>(token: Token) -> TResult<Token, Arc<u32>, Error>
    where
        Token: CanAcquire<<MemoryManagementLevelID as LockId>::Level> + PreviousToken,
    {
        Arc::try_new(0u32, token)
    }

    /// Creates an [`Arc`] on the test allocator, panicking if the allocation
    /// fails. A macro rather than a function because the error arm cannot be
    /// unwrapped: a token is not [`Debug`], so `expect` is unavailable.
    macro_rules! new_arc {
        ($value:expr, $token:expr) => {
            match Arc::try_new_in($value, HeapAllocator, $token) {
                TResult::Ok(result) => result,
                TResult::Err(_) => panic!("try_new_in() returned an allocation error"),
            }
        };
    }

    /// A handle on a fresh allocation reads the value back and counts once.
    #[test]
    fn new_deref_and_release() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (arc, token) = new_arc!(42u32, token);

        assert_eq!(*arc, 42);
        assert_eq!(arc.strong_count(), 1);

        let token = arc.release(token);
        level.leave(token);
    }

    /// A clone is another handle on the very same allocation.
    #[test]
    fn clone_shares_the_value() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (first, token) = new_arc!(7u64, token);
        let second = first.clone();

        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(*second, 7);
        assert_eq!(first.strong_count(), 2);
        assert_eq!(second.strong_count(), 2);

        let token = second.release(token);
        assert_eq!(first.strong_count(), 1);

        let token = first.release(token);
        level.leave(token);
    }

    /// Two allocations holding equal values are still distinct.
    #[test]
    fn separate_allocations_are_not_ptr_eq() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (first, token) = new_arc!(1u8, token);
        let (second, token) = new_arc!(1u8, token);

        assert!(!Arc::ptr_eq(&first, &second));

        let token = first.release(token);
        let token = second.release(token);
        level.leave(token);
    }

    /// Dropping a handle that is not the last one needs no token, so it may
    /// happen implicitly.
    #[test]
    fn implicit_drop_of_a_clone_is_fine() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (arc, token) = new_arc!(3u32, token);

        drop(arc.clone());

        assert_eq!(arc.strong_count(), 1);

        let token = arc.release(token);
        level.leave(token);
    }

    /// The value is mutable through the only handle, and through none while it
    /// is shared.
    #[test]
    fn get_mut_only_when_unique() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (mut arc, token) = new_arc!(1u32, token);

        *arc.get_mut().expect("unique") = 2;
        assert_eq!(*arc, 2);

        let mut second = arc.clone();
        assert!(arc.get_mut().is_none());
        assert!(second.get_mut().is_none());

        let token = second.release(token);

        // Unique again, so the value may be changed once more.
        *arc.get_mut().expect("unique again") = 3;
        assert_eq!(*arc, 3);

        let token = arc.release(token);
        level.leave(token);
    }

    /// The only handle hands the value back and frees the allocation.
    #[test]
    fn try_unwrap_returns_the_value_when_unique() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (arc, token) = new_arc!(99u32, token);

        let (value, token) = match arc.try_unwrap(token) {
            TResult::Ok(result) => result,
            TResult::Err(_) => panic!("try_unwrap() refused the only handle"),
        };

        assert_eq!(value, 99);
        level.leave(token);
    }

    /// A shared handle comes back untouched instead.
    #[test]
    fn try_unwrap_gives_the_handle_back_when_shared() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (first, token) = new_arc!(5u32, token);
        let second = first.clone();

        let (first, token) = match first.try_unwrap(token) {
            TResult::Ok(_) => panic!("try_unwrap() unwrapped a shared handle"),
            TResult::Err(result) => result,
        };

        assert_eq!(*first, 5);
        assert_eq!(first.strong_count(), 2);
        assert!(Arc::ptr_eq(&first, &second));

        let token = second.release(token);
        let token = first.release(token);
        level.leave(token);
    }

    /// A handle survives the trip through a raw pointer with its count intact.
    #[test]
    fn into_raw_and_from_raw_round_trip() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (arc, token) = new_arc!(0x1234_5678u32, token);
        let second = arc.clone();

        let ptr = Arc::into_raw(arc);
        assert_eq!(unsafe { *ptr }, 0x1234_5678);
        assert_eq!(second.strong_count(), 2);

        let arc = unsafe { Arc::<u32, HeapAllocator>::from_raw(ptr) };
        assert!(Arc::ptr_eq(&arc, &second));
        assert_eq!(arc.strong_count(), 2);

        let token = second.release(token);
        let token = arc.release(token);
        level.leave(token);
    }

    /// The way back from the value to the block also works for an unsized
    /// value, whose offset is only known at runtime.
    #[test]
    fn from_raw_finds_the_block_of_an_unsized_value() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (arc, token) = new_arc!([1u64, 2, 3], token);
        let arc: Arc<[u64], HeapAllocator> = arc;
        let second = arc.clone();

        let ptr = Arc::into_raw(arc);
        let arc = unsafe { Arc::<[u64], HeapAllocator>::from_raw(ptr) };

        assert!(Arc::ptr_eq(&arc, &second));
        assert_eq!(*arc, [1, 2, 3]);
        assert_eq!(arc.strong_count(), 2);

        let token = second.release(token);
        let token = arc.release(token);
        level.leave(token);
    }

    /// Only the last handle given up gets the value back.
    #[test]
    fn into_inner_returns_the_value_to_the_last_handle() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (first, token) = new_arc!(11u32, token);
        let second = first.clone();

        let (value, token) = Arc::into_inner(first, token);
        assert_eq!(value, None);
        assert_eq!(second.strong_count(), 1);

        let (value, token) = Arc::into_inner(second, token);
        assert_eq!(value, Some(11));

        level.leave(token);
    }

    /// The value is dropped exactly once, when the last handle goes.
    #[test]
    fn value_is_dropped_once_on_last_release() {
        static DROPS: AtomicUsize = AtomicUsize::new(0);

        struct CountingDrop;

        impl Drop for CountingDrop {
            fn drop(&mut self) {
                DROPS.fetch_add(1, AtomicOrdering::Relaxed);
            }
        }

        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (arc, token) = new_arc!(CountingDrop, token);
        let second = arc.clone();

        let token = second.release(token);
        assert_eq!(DROPS.load(AtomicOrdering::Relaxed), 0);

        let token = arc.release(token);
        assert_eq!(DROPS.load(AtomicOrdering::Relaxed), 1);

        level.leave(token);
    }

    /// Dropping the last handle cannot free anything, so it panics rather than
    /// leaking the value.
    #[test]
    #[should_panic(expected = "The last Arc must never be dropped")]
    fn implicit_drop_of_the_last_handle_panics() {
        let root = unsafe { RootToken::forge() };
        let (level, token) = EpilogueLevel::enter(root);

        let (arc, token) = new_arc!(1u32, token);

        // The level guard panics when it is dropped as well, which would turn
        // the panic below into a double panic and abort the test process.
        core::mem::forget(level);
        core::mem::forget(token);

        drop(arc);
    }

    /// Enters the epilogue level, runs the body with the token, and leaves.
    macro_rules! with_token {
        (|$token:ident| $body:block) => {
            let (level, $token) = EpilogueLevel::enter(unsafe { RootToken::forge() });
            let token = $body;
            level.leave(token);
        };
    }

    /// Counts its drops, and holds a string to have something to free.
    struct Tracked<'a>(&'a AtomicUsize, #[allow(dead_code)] std::string::String);

    impl Drop for Tracked<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }

    /// A weak handle reaches the value while an `Arc` exists, and does not keep
    /// it alive.
    #[test]
    fn weak_upgrades_until_the_value_is_gone() {
        let drops = AtomicUsize::new(0);
        with_token!(|token| {
            let (arc, token) = new_arc!(Tracked(&drops, "value".into()), token);
            let weak = Arc::downgrade(&arc);
            assert_eq!((arc.strong_count(), arc.weak_count()), (1, 1));

            let upgraded = weak.upgrade().expect("value is alive");
            assert!(Arc::ptr_eq(&arc, &upgraded));
            assert_eq!(weak.strong_count(), 2);

            let token = arc.release(token);
            assert_eq!(drops.load(AtomicOrdering::Relaxed), 0);
            let token = upgraded.release(token);
            assert_eq!(drops.load(AtomicOrdering::Relaxed), 1);

            assert!(weak.upgrade().is_none());
            assert_eq!((weak.strong_count(), weak.weak_count()), (0, 1));

            let token = weak.release(token);
            assert_eq!(drops.load(AtomicOrdering::Relaxed), 1);
            token
        });
    }

    /// Weak handles can be cloned and dropped without a token, as long as
    /// another handle is left.
    #[test]
    fn weak_clone_and_implicit_drop() {
        with_token!(|token| {
            let (arc, token) = new_arc!(1u32, token);
            let weak = Arc::downgrade(&arc);
            let second = weak.clone();
            assert!(Weak::ptr_eq(&weak, &second));
            assert_eq!(arc.weak_count(), 2);

            drop(second);
            drop(weak);
            assert_eq!(arc.weak_count(), 0);

            let weak = Arc::downgrade(&arc);
            let token = arc.release(token);
            drop(weak.clone());
            weak.release(token)
        });
    }

    /// A weak handle rules out a mutable borrow, as it could be upgraded.
    #[test]
    fn get_mut_refuses_with_a_weak_handle() {
        with_token!(|token| {
            let (mut arc, token) = new_arc!(1u32, token);
            let weak = Arc::downgrade(&arc);
            assert!(arc.get_mut().is_none());

            let token = weak.release(token);
            assert!(arc.get_mut().is_some());
            arc.release(token)
        });
    }

    /// The value can be taken out from under a weak handle.
    #[test]
    fn taking_the_value_leaves_weak_handles_empty() {
        with_token!(|token| {
            let (arc, token) = new_arc!(std::string::String::from("a"), token);
            let weak = Arc::downgrade(&arc);
            let TResult::Ok((value, token)) = arc.try_unwrap(token) else {
                panic!("try_unwrap() refused the only Arc");
            };
            assert_eq!(value, "a");
            assert!(weak.upgrade().is_none());
            let token = weak.release(token);

            let (arc, token) = new_arc!(std::string::String::from("b"), token);
            let weak = Arc::downgrade(&arc);
            let (value, token) = Arc::into_inner(arc, token);
            assert_eq!(value.as_deref(), Some("b"));
            assert!(weak.upgrade().is_none());
            weak.release(token)
        });
    }

    /// The block of an unsized value is freed with the right layout after the
    /// value is gone.
    #[test]
    fn weak_on_unsized_values() {
        with_token!(|token| {
            let (arc, token) = new_arc!([1u64, 2, 3], token);
            let weak = Arc::downgrade(&arc);
            let weak: Weak<[u64], HeapAllocator> = weak;
            let upgraded = weak.upgrade().expect("value is alive");
            assert_eq!(*upgraded, [1, 2, 3]);
            let token = upgraded.release(token);
            let token = arc.release(token);
            let token = weak.release(token);

            let (arc, token) = new_arc!(5u128, token);
            let weak = Arc::downgrade(&arc);
            let weak: Weak<dyn fmt::Debug, HeapAllocator> = weak;
            let token = arc.release(token);
            assert!(weak.upgrade().is_none());
            weak.release(token)
        });
    }

    /// The last weak handle would have to free the block, so dropping it
    /// panics.
    #[test]
    #[should_panic(expected = "The last Weak must never be dropped")]
    fn implicit_drop_of_the_last_weak_panics() {
        let (level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });
        let (arc, token) = new_arc!(1u32, token);
        let weak = Arc::downgrade(&arc);
        let token = arc.release(token);

        // As in `implicit_drop_of_the_last_handle_panics`.
        core::mem::forget(level);
        core::mem::forget(token);

        drop(weak);
    }

    /// Upgrades race with the release of the last `Arc`: each one either gets
    /// the live value or nothing, and the value is dropped once.
    #[test]
    fn upgrade_races_with_release() {
        const ROUNDS: usize = 500;

        for _ in 0..ROUNDS {
            let drops = AtomicUsize::new(0);
            with_token!(|token| {
                let (arc, token) = new_arc!(Tracked(&drops, "value".into()), token);
                let weak = Arc::downgrade(&arc);
                let start = std::sync::Barrier::new(3);

                let token = std::thread::scope(|scope| {
                    for _ in 0..2 {
                        let weak = weak.clone();
                        let start = &start;
                        scope.spawn(move || {
                            with_token!(|token| {
                                start.wait();
                                let token = match weak.upgrade() {
                                    Some(arc) => {
                                        assert_eq!(arc.1, "value");
                                        arc.release(token)
                                    }
                                    None => token,
                                };
                                weak.release(token)
                            });
                        });
                    }

                    start.wait();
                    let token = arc.release(token);
                    weak.release(token)
                });
                token
            });
            assert_eq!(drops.load(AtomicOrdering::Relaxed), 1);
        }
    }

    /// Whenever `get_mut` succeeds, no other handle of either kind may exist,
    /// while another thread turns its handle from one kind into the other.
    #[test]
    fn get_mut_races_with_downgrade_and_upgrade() {
        const ROUNDS: usize = 500;

        for _ in 0..ROUNDS {
            with_token!(|token| {
                let (mut arc, token) = new_arc!(0usize, token);
                let other = arc.clone();

                std::thread::scope(|scope| {
                    scope.spawn(move || {
                        with_token!(|token| {
                            let mut other = other;
                            let mut token = token;
                            for _ in 0..20 {
                                let weak = Arc::downgrade(&other);
                                token = other.release(token);
                                other = weak.upgrade().expect("the main handle is alive");
                                token = weak.release(token);
                                // Would be a data race with a wrong `get_mut`.
                                assert_eq!(*other, 0);
                            }
                            other.release(token)
                        });
                    });

                    while arc.get_mut().map(|value| *value = 1).is_none() {
                        std::thread::yield_now();
                    }
                });

                assert_eq!(*arc, 1);
                arc.release(token)
            });
        }
    }

    #[test]
    fn uninit_is_initialised_later() {
        let (level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });

        // Given up without a value
        let TResult::Ok((arc, token)) =
            Arc::<MaybeUninit<String>, _>::try_new_uninit_in(HeapAllocator, token)
        else {
            panic!("Out of memory");
        };
        let token = arc.release(token);

        let TResult::Ok((arc, token)) = Arc::try_new_uninit_in(HeapAllocator, token) else {
            panic!("Out of memory");
        };
        let arc = arc.init(String::from("value"));
        assert_eq!((arc.as_str(), arc.strong_count()), ("value", 1));

        let token = arc.release(token);
        level.leave(token);
    }

    #[test]
    #[should_panic(expected = "The memory is shared")]
    fn init_refuses_shared_memory() {
        let (level, token) = EpilogueLevel::enter(unsafe { RootToken::forge() });

        let TResult::Ok((arc, token)) = Arc::try_new_uninit_in(HeapAllocator, token) else {
            panic!("Out of memory");
        };
        // Neither the level guard nor the last handle may be dropped by the
        // panic below, which would abort the test process.
        core::mem::forget(arc.clone());
        core::mem::forget(level);
        core::mem::forget(token);

        let _ = ManuallyDrop::new(arc.init(1));
    }
}
