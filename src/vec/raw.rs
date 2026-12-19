use core::alloc::Layout;
use core::marker::PhantomData;
use core::mem;
use core::ptr::{self, NonNull};

use crate::sync::atomic::{
    self, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

/// The internal implementation of [`crate::vec::UniqueEcoVec`] and
/// [`crate::EcoVec`].
///
/// There is no `Drop` logic for this type, so use [`Self::decrement_ref_count`]
/// and [`Self::destroy`] as needed.
#[repr(C)]
pub(crate) struct RawEcoVec<T> {
    /// Is `Self::dangling()` when the vector is unallocated.
    ///
    /// Otherwise, points `Self::offset()` bytes after a valid allocation and
    /// header, to the start of the vector's elements. It is then aligned to the
    /// maximum of the header's alignment and T's alignment. The pointer is
    /// valid for `len` reads and `capacity` writes of T. The elements may only
    /// be accessed mutably if the reference-count is `1`.
    ptr: NonNull<T>,
    /// The number of elements in the vector.
    ///
    /// Invariant: `len <= capacity`.
    len: usize,
    /// See Vec's impl for more details.
    phantom: PhantomData<T>,
}

impl<T> RawEcoVec<T> {
    /// Creates a new, empty vector.
    ///
    /// This does not allocate.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            ptr: Self::dangling(),
            len: 0,
            phantom: PhantomData,
        }
    }

    /// Creates a new, empty vector with at least the specified capacity.
    #[inline]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        let mut vec = Self::new();
        if capacity > 0 {
            unsafe {
                // Safety:
                // - The reference count starts at 1.
                // - The capacity starts at 0 and the target capacity is checked
                //   to be `> 0`.
                vec.grow(capacity);
            }
        }
        vec
    }

    /// The number of elements in the vector.
    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Extracts a slice containing the entire vector.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        // Safety:
        // - The pointer returned by `data()` is non-null, well-aligned, and
        //   valid for `len` reads of `T`.
        // - We have the invariant `len <= capacity <= isize::MAX`.
        // - The memory referenced by the slice isn't mutated for the returned
        //   slice's lifetime, because `self` becomes borrowed and even if there
        //   are other vectors referencing the same backing allocation, they are
        //   now allowed to mutate the slice since then the ref-count is larger
        //   than one.
        unsafe { core::slice::from_raw_parts(self.data(), self.len) }
    }

    /// Extracts a mutable slice containing the entire vector.
    ///
    /// # Safety
    ///
    /// - The reference count must be `1`.
    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // Safety:
        // - The pointer returned by `data()` is non-null, well-aligned, and
        //   valid for `len` reads of `T`.
        // - We have the invariant `len <= capacity <= isize::MAX`.
        // - This reference is guaranteed unique because the reference count
        //   is `1`.
        unsafe { core::slice::from_raw_parts_mut(self.data_mut(), self.len) }
    }

    /// How many elements the vector's backing allocation can hold.
    ///
    /// Even if `len < capacity`, pushing into the vector may still
    /// allocate if the reference count is larger than one.
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.header().map_or(0, |header| header.capacity)
    }

    /// Whether this vector has a backing allocation.
    #[inline]
    pub(crate) fn is_allocated(&self) -> bool {
        !ptr::eq(self.ptr.as_ptr(), Self::dangling().as_ptr())
    }

    /// Whether no other vector is pointing to the same backing allocation.
    #[inline]
    pub(crate) fn is_unique(&self) -> bool {
        // See Arc's is_unique() method.
        self.header().map_or(true, |header| header.refs.load(Acquire) == 1)
    }

    /// An immutable pointer to the backing allocation.
    ///
    /// May only be called if `is_allocated` returns `true`.
    #[inline]
    pub(crate) unsafe fn allocation(&self) -> *const u8 {
        debug_assert!(self.is_allocated());
        self.ptr.as_ptr().cast::<u8>().sub(Self::offset())
    }

    /// A mutable pointer to the backing allocation.
    ///
    /// May only be called if `is_allocated` returns `true`.
    #[inline]
    unsafe fn allocation_mut(&mut self) -> *mut u8 {
        debug_assert!(self.is_allocated());
        self.ptr.as_ptr().cast::<u8>().sub(Self::offset())
    }

    /// A reference to the header.
    #[inline]
    fn header(&self) -> Option<&Header<T>> {
        // Safety:
        // If the vector is allocated, there is always a valid header.
        self.is_allocated()
            .then(|| unsafe { &*self.allocation().cast::<Header<T>>() })
    }

    /// The data pointer.
    ///
    /// Returns a pointer that is non-null, well-aligned, and valid for `len`
    /// reads of `T`.
    #[inline]
    pub(crate) fn data(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// The data pointer, mutably.
    ///
    /// Returns a pointer that is non-null, well-aligned, and valid for
    /// `capacity` writes of `T`.
    ///
    /// May only be called if the reference count is 1.
    #[inline]
    pub(crate) unsafe fn data_mut(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// If allocated, increases the reference count and returns a `RawEcoVec`
    /// that points to the same allocation.
    ///
    /// Otherwise, returns an unallocated `RawEcoVec`.
    #[inline]
    pub(crate) fn clone_ref(&self) -> Self {
        // If the vector has a backing allocation, bump the ref-count.
        if let Some(header) = self.header() {
            // See Arc's clone impl for details about memory ordering.
            let prev = header.refs.fetch_add(1, Relaxed);

            // See Arc's clone impl details about guarding against incredibly degenerate programs
            if prev > isize::MAX as usize {
                super::ref_count_overflow(Self {
                    ptr: self.ptr,
                    len: self.len,
                    phantom: PhantomData,
                });
            }
        }

        Self { ptr: self.ptr, len: self.len, phantom: PhantomData }
    }

    /// If allocated, decreases the reference count, returning `true` if there
    /// are no other references and the reference count is now 0.
    ///
    /// Otherwise, does nothing and returns `false`.
    ///
    /// # Safety
    /// - If this method returns `false`, the backing allocation must not be
    ///   deallocated, reallocated, or accessed in any way afterward through
    ///   this instance.
    /// - No method may be called on this instance that may change the reference
    ///   count afterward.
    #[inline]
    pub(crate) unsafe fn decrement_ref_count(&mut self) -> bool {
        // Drop our ref-count. If there was more than one vector before
        // (including this one), we shouldn't deallocate. Nothing to do if there
        // is no header and thus no backing allocation. See Arc's drop impl for
        // details about memory ordering.
        if self
            .header()
            .map_or(true, |header| header.refs.fetch_sub(1, Release) != 1)
        {
            return false;
        }

        // See Arc's drop impl for details.
        atomic::fence(Acquire);

        true
    }
}

// Mutation
impl<T> RawEcoVec<T> {
    /// Sets the length of the vector.
    ///
    /// # Safety
    ///
    /// - `len` mut be less than or equal to `self.capacity()`
    /// - The first `len` elements in the backing allocation must be initialized
    ///   and valid.
    pub(crate) unsafe fn set_len(&mut self, len: usize) {
        debug_assert!(len <= self.capacity());
        self.len = len;
    }

    /// Adds a value at the end of the vector, without reallocating.
    ///
    /// You must ensure that `self.is_unique()` and `self.len < self.capacity()`
    /// hold, by calling `EcoVec::with_capacity()` or `EcoVec::reserve()`.
    #[inline]
    pub(crate) unsafe fn push(&mut self, value: T) {
        debug_assert!(self.is_unique());
        debug_assert!(self.len < self.capacity());

        unsafe {
            // Safety:
            // - The caller must ensure that the reference count is `1`.
            // - The pointer returned by `data_mut()` is valid for `capacity`
            //   writes.
            // - The caller must ensure that `len < capacity`.
            // - Thus, `data_mut() + len` is valid for one write.
            ptr::write(self.data_mut().add(self.len), value);

            // Safety:
            // Since we reserved space, we maintain `len <= capacity`.
            self.len += 1;
        }
    }

    /// Removes the last element from a vector and returns it.
    ///
    /// # Safety
    ///
    /// - The reference count must be `1`.
    /// - This vector must not be empty.
    #[inline]
    pub(crate) unsafe fn pop(&mut self) -> T {
        unsafe {
            // Safety:
            // Cannot underflow because `self` is known to not be empty as a
            // safety invariant.
            self.len -= 1;

            // Safety:
            // - The reference count is known to be `1` as a safety invariant.
            // - The pointer returned by `data()` is valid for `len` reads and
            //   thus `data() + new_len` is valid for one read.
            ptr::read(self.data().add(self.len))
        }
    }

    /// Inserts an element at an `index` within the vector, shifting all
    /// elements after it to the right.
    ///
    /// # Safety
    ///
    /// - `index <= self.len` must be true.
    /// - The capacity must be greater than `self.len`.
    /// - The reference count must be `1`.
    #[inline]
    pub(crate) unsafe fn insert(&mut self, index: usize, value: T) {
        unsafe {
            // Safety:
            // - The reference count is known to be `1` as a safety invariant.
            // - The pointer returned by `data_mut()` is valid for `len`
            //   reads and `capacity` writes of `T`.
            // - Thus, `at` is valid for `len - index` reads of `T`
            // - And `at` is valid for `capacity - index` writes of `T`. we know
            //   `len < capacity` as a safety invariant and thus `at + 1` is
            //   valid for `len - index` writes of `T`.
            let at = self.data_mut().add(index);
            ptr::copy(at, at.add(1), self.len - index);

            // Safety:
            // - The pointer returned by `data_mut()` is valid for `capacity`
            //   writes.
            // - As a safety invariant, `index <= len`
            // - As a safety invariant, `len < capacity`.
            // - Thus, `data() + index` is valid for one write.
            ptr::write(at, value);

            // Safety:
            // Since we reserved space, we maintain `len <= capacity`.
            self.len += 1;
        }
    }

    /// Removes and returns the element at position `index` within the vector,
    /// shifting all elements after it to the left.
    ///
    /// # Safety
    ///
    /// - `index` must be less than `self.len`.
    /// - The reference count must be `1`.
    pub(crate) unsafe fn remove(&mut self, index: usize) -> T {
        unsafe {
            // Safety:
            // - The reference count is known to be `1` as a safety invariant.
            // - The pointer returned by `data()` is valid for `len` reads.
            // - As a safety invariant `index < len`.
            // - Thus, `at` is valid for one read.
            let at = self.data_mut().add(index);
            let value = ptr::read(at);

            // Safety:
            // - The pointer returned by `data()` is valid for `len` reads and
            //   `capacity` writes.
            // - Thus, `at + 1` is valid for `len - index - 1` reads.
            // - Thus, `at` is valid for `capacity - index` writes.
            // - Due to the invariant `len <= capacity`, `at` is also valid
            //   for `len - index - 1` writes.
            ptr::copy(at.add(1), at, self.len - index - 1);

            // Safety:
            // Cannot underflow because `index < len` and thus `len > 0`.
            self.len -= 1;

            value
        }
    }

    /// Removes all values from the vector.
    ///
    /// # Safety
    /// - The reference count must be `1`.
    #[inline]
    pub(crate) unsafe fn clear(&mut self) {
        unsafe {
            let prev = self.len;
            self.len = 0;

            // Safety:
            // - We set the length to zero first in case a drop panics, so we
            //   leak rather than double dropping.
            // - We have unique ownership of the backing allocation, so we can
            //   keep it and clear it. In particular, no other vector can have
            //   gained shared ownership in the meantime since `is_unique()`,
            //   as this is the only live vector available for cloning and we
            //   hold a mutable reference to it.
            // - The pointer returned by `data_mut()` is valid for `capacity`
            //   writes, we have the invariant `prev <= capacity` and thus,
            //   `data_mut()` is valid for `prev` writes.
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(self.data_mut(), prev));
        }
    }

    /// Drops all elements and deallocates the backing allocation.
    ///
    /// This is only intended to be called in a `Drop` implementation.
    ///
    /// # Safety
    /// - The reference count must be less than or equal to 1.
    /// - The vector must not be used in any way after calling this method.
    /// - The vector must be allocated.
    pub(crate) unsafe fn destroy(&mut self) {
        // Ensures that the backing storage is deallocated even if one of the
        // element drops panics.
        struct Dealloc(*mut u8, Layout);

        impl Drop for Dealloc {
            fn drop(&mut self) {
                // Safety: See below.
                unsafe {
                    alloc::alloc::dealloc(self.0, self.1);
                }
            }
        }

        // Safety:
        // The vector has a header, so `self.allocation()` points to an
        // allocation with the layout of current capacity.
        let _dealloc =
            unsafe { Dealloc(self.allocation_mut(), Self::layout(self.capacity())) };

        unsafe {
            // Safety:
            // No other vector references the backing allocation (just checked).
            // For more details, see `Self::as_slice()`.
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(self.data_mut(), self.len));
        }
    }
}

/// Layout
impl<T> RawEcoVec<T> {
    /// The layout of a backing allocation for the given capacity.
    #[inline]
    fn layout(capacity: usize) -> Layout {
        // Safety:
        // - `Self::size(capacity)` guarantees that it rounded up the alignment
        //   does not overflow `isize::MAX`.
        // - Since `Self::align()` is the header's alignment or T's alignment,
        //   it fulfills the requirements of a valid alignment.
        unsafe { Layout::from_size_align_unchecked(Self::size(capacity), Self::align()) }
    }

    /// The size of a backing allocation for the given capacity.
    ///
    /// Always `> 0`. When rounded up to the next multiple of `Self::align()` is
    /// guaranteed to be `<= isize::MAX`.
    #[inline]
    fn size(capacity: usize) -> usize {
        mem::size_of::<T>()
            .checked_mul(capacity)
            .and_then(|size| Self::offset().checked_add(size))
            .filter(|&size| {
                // See `Layout::max_size_for_align` for details.
                size < isize::MAX as usize - Self::align()
            })
            .unwrap_or_else(|| super::capacity_overflow())
    }

    /// The alignment of the backing allocation.
    #[inline]
    const fn align() -> usize {
        mem::align_of::<Header<T>>()
    }

    /// The offset of the data in the backing allocation.
    ///
    /// Always `> 0`. `self.ptr` points to the data and `self.ptr - offset` to
    /// the header.
    #[inline]
    const fn offset() -> usize {
        mem::size_of::<Header<T>>()
    }

    /// The sentinel value of `self.ptr`, used to indicate an uninitialized,
    /// unallocated vector. It is dangling (does not point to valid memory) and
    /// has no provenance. As such, it must not be used to read/write/offset.
    /// However, it is well-aligned, so it can be used to create 0-length
    /// slices.
    ///
    /// All pointers to allocated vector elements will be distinct from this
    /// value, because allocated vector elements start `Self::offset()` bytes
    /// into a heap allocation and heap allocations cannot start at 0 (null).
    #[inline]
    const fn dangling() -> NonNull<T> {
        unsafe {
            // Safety: This is the stable equivalent of `core::ptr::invalid_mut`.
            // The pointer we create has no provenance and may not be
            // read/write/offset.
            #[allow(clippy::useless_transmute)]
            let ptr = mem::transmute::<usize, *mut T>(Self::offset());

            // Safety: `Self::offset()` is never 0.
            NonNull::new_unchecked(ptr)
        }
    }

    /// The minimum non-zero capacity.
    #[inline]
    const fn min_cap() -> usize {
        // In the spirit of the `EcoVec`, we choose the cutoff size of T from
        // which 1 is the minimum capacity a bit lower than a standard `Vec`.
        if mem::size_of::<T>() == 1 {
            8
        } else if mem::size_of::<T>() <= 32 {
            4
        } else {
            1
        }
    }

    /// Compute the new amortized capacity when growing the allocation.
    ///
    /// Reserves at least the `additional` capacity, but also at least double
    /// the capacity to ensure exponential growth and finally jumps directly to
    /// a minimum capacity to prevent frequent reallocation for small vectors.
    #[inline]
    pub(crate) fn amortized_cap(len: usize, additional: usize, capacity: usize) -> usize {
        len.checked_add(additional)
            .unwrap_or_else(|| super::capacity_overflow())
            .max(2 * capacity)
            .max(Self::min_cap())
    }
}

/// Allocation
impl<T> RawEcoVec<T> {
    /// Grow the capacity to at least the `target` size.
    ///
    /// May only be called if:
    /// - the reference count is `1`, and
    /// - `target > capacity` (i.e., this methods grows, it doesn't shrink).
    pub(crate) unsafe fn grow(&mut self, mut target: usize) {
        let capacity = self.capacity();
        debug_assert!(target > capacity);

        // Maintain the `capacity <= isize::MAX` invariant.
        if target > isize::MAX as usize {
            super::capacity_overflow();
        }

        // Directly go to maximum capacity for ZSTs.
        if mem::size_of::<T>() == 0 {
            target = isize::MAX as usize;
        }

        let layout = Self::layout(target);
        let allocation = if !self.is_allocated() {
            // Safety:
            // The layout has non-zero size because `target > 0`.
            alloc::alloc::alloc(layout)
        } else {
            // Safety:
            // - `self.ptr` was allocated before (just checked)
            // - the old block was allocated with the current capacity
            // - `Self::size()` guarantees to return a value that is `> 0`
            //   and rounded up to the nearest multiple of `Self::align()`
            //   does not overflow `isize::MAX`.
            alloc::alloc::realloc(
                self.allocation_mut(),
                Self::layout(capacity),
                Self::size(target),
            )
        };

        if allocation.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }

        // Construct data pointer by offsetting.
        //
        // Safety:
        // Just checked for null and adding only increases the size. Can't
        // overflow because the `allocation` is a valid pointer to
        // `Self::size(target)` bytes and `Self::offset() < Self::size(target)`.
        self.ptr = NonNull::new_unchecked(allocation.add(Self::offset()).cast());
        debug_assert_ne!(self.ptr, Self::dangling());

        // Safety:
        // The freshly allocated pointer is valid for a write of the header.
        ptr::write(
            allocation.cast::<Header<T>>(),
            Header {
                refs: AtomicUsize::new(1),
                capacity: target,
                data_start: [],
            },
        );
    }
}

/// The start of the backing allocation.
///
/// This includes padding to align with `T` if necessary.
#[derive(Debug)]
#[repr(C)]
struct Header<T> {
    /// The vector's reference count. Starts at 1 and only drops to zero
    /// when the last vector is dropped.
    ///
    /// Invariant: `refs <= isize::MAX`.
    refs: AtomicUsize,
    /// The number of elements the backing allocation can hold. Zero if there
    /// is no backing allocation.
    ///
    /// May only be mutated if `refs == 1`.
    ///
    /// Invariant: `capacity <= isize::MAX`.
    capacity: usize,
    /// Forces the alignment to be compatible with `T` and pads the end of the
    /// header to `T`'s alignment.
    data_start: [T; 0],
}

// Safety: Works like `Arc`.
unsafe impl<T: Sync + Send> Sync for RawEcoVec<T> {}
unsafe impl<T: Sync + Send> Send for RawEcoVec<T> {}
