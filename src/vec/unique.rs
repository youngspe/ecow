use core::borrow::{Borrow, BorrowMut};
use core::cmp::Ordering;
use core::fmt::{self, Debug, Formatter};
use core::hash::{Hash, Hasher};
use core::mem::{self, ManuallyDrop};
use core::ops::{Deref, DerefMut, Range, RangeBounds};
use core::ptr::{self, NonNull};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::vec::raw::RawEcoVec;
use crate::vec::{Drain, Splice};
use crate::vendor::slice;
use crate::{vec::out_of_bounds, EcoVec};

/// Create a new [`EcoVec`] with the given elements.
/// ```
/// # use ecow::eco_vec;
/// assert_eq!(eco_vec![1; 4], [1; 4]);
/// assert_eq!(eco_vec![1, 2, 3], [1, 2, 3]);
/// ```
#[macro_export]
macro_rules! unique_eco_vec {
    () => { $crate::vec::UniqueEcoVec::new() };
    ($elem:expr; $n:expr) => { $crate::vec::UniqueEcoVec::from_elem($elem, $n) };
    ($($value:expr),+ $(,)?) => { $crate::vec::UniqueEcoVec::from([$($value),+]) };
}

/// An [`EcoVec`] variant that is guaranteed to be the only reference to the
/// allocation.
///
/// It can be mutated more efficiently than `EcoVec` because mutations do not
/// perform atomic operations.
#[repr(transparent)]
pub struct UniqueEcoVec<T> {
    /// This `RawEcoVec` must always have a reference count of `1`.
    raw: RawEcoVec<T>,
}

impl<T> UniqueEcoVec<T> {
    /// Creates a new, empty vector.
    ///
    /// This does not allocate.
    #[inline]
    pub const fn new() -> Self {
        let raw = RawEcoVec::new();
        // Safety:
        // `raw` must be unique because it was just created.
        unsafe { Self::from_raw(raw) }
    }

    /// Creates a `UniqueEcoVec<T>` from a [`RawEcoVec<T>`].
    ///
    /// # Safety
    ///
    /// - The reference count must be `1`.
    #[inline]
    pub(crate) const unsafe fn from_raw(raw: RawEcoVec<T>) -> Self {
        // Safety: the reference count is `1` as a safety invariant.
        Self { raw }
    }

    /// # Safety
    ///
    /// - The reference count must be `1`.
    #[inline]
    pub(crate) const unsafe fn from_raw_ref_mut(raw: &mut RawEcoVec<T>) -> &mut Self {
        // Safety:
        // - `UniqueEcoVec` is `repr(transparent)`, so the pointer cast is
        //   valid.
        // - The reference count is 1 as a safety invariant.
        unsafe { &mut *(raw as *mut RawEcoVec<T> as *mut UniqueEcoVec<T>) }
    }

    // Returns a mutable reference to the underlying [`RawEcoVec<T>`].
    #[inline]
    pub(crate) const fn into_raw(self) -> RawEcoVec<T> {
        // We can't take `raw` directly because of the `Drop` impl, so transmute
        unsafe {
            // Safety:
            // - This type is `repr(transparent)`, so layout is the same as
            //   `self.raw`.
            mem::transmute::<Self, RawEcoVec<T>>(self)
        }
    }

    /// Creates a new, empty vector with at least the specified capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        let raw = RawEcoVec::with_capacity(capacity);
        // Safety:
        // `raw` must be unique because it was just created.
        unsafe { Self::from_raw(raw) }
    }

    /// Creates a new vector with `n` copies of `value`.
    pub fn from_elem(value: T, n: usize) -> Self
    where
        T: Clone,
    {
        let mut vec = Self::with_capacity(n);
        for _ in 0..n {
            // Safety: we just called `EcoVec::with_capacity()`
            unsafe { vec.raw.push(value.clone()) }
        }
        vec
    }

    /// Reserves space for at least `additional` more elements.
    ///
    /// Guarantees that the resulting vector has space for `additional`
    /// more elements.
    pub fn reserve(&mut self, additional: usize) {
        let len = self.raw.len();
        let capacity = self.raw.capacity();
        let target = if additional > capacity - len {
            RawEcoVec::<T>::amortized_cap(len, additional, capacity)
        } else {
            capacity
        };

        if target > capacity {
            unsafe {
                // Safety:
                // - The reference count is `1` because of `make_unique`.
                // - The `target` capacity is greater than the current capacity
                //   because `additional > 0`.
                self.raw.grow(target);
            }
        }
    }

    /// Adds a value at the end of the vector.
    #[inline]
    pub fn push(&mut self, value: T) {
        self.reserve((self.raw.len() == self.raw.capacity()) as usize);

        unsafe {
            // Safety:
            // - The `reserve` call ensures that the length is less than the
            //   capacity.
            // - The reference count is `1` as an invariant of this type.
            self.raw.push(value);
        }
    }

    /// Removes the last element from a vector and returns it, or `None` if the
    /// vector is empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.raw.len() == 0 {
            return None;
        }

        unsafe {
            // Safety:
            // - This is not empty because `is_empty` returned `false`.
            // - The reference count is `1` as an invariant of this type.
            Some(self.raw.pop())
        }
    }

    /// Inserts an element at an `index` within the vector, shifting all
    /// elements after it to the right.
    ///
    /// Panics if `index > len`.
    #[inline]
    pub fn insert(&mut self, index: usize, value: T) {
        if index > self.raw.len() {
            out_of_bounds(index, self.raw.len());
        }

        self.reserve((self.raw.len() == self.raw.capacity()) as usize);

        unsafe {
            // Safety:
            // - Due to the bounds check above, `index <= len`
            // - Due to the reserve check, `len < capacity`.
            // - The reference count is `1` as an invariant of this type.
            self.raw.insert(index, value);
        }
    }

    /// Removes and returns the element at position `index` within the vector,
    /// shifting all elements after it to the left.
    ///
    /// Clones the vector if its reference count is larger than 1.
    ///
    /// Panics if `index >= len`.
    pub fn remove(&mut self, index: usize) -> T {
        if index >= self.raw.len() {
            out_of_bounds(index, self.raw.len());
        }

        // Safety:
        // - The reference count is `1` as an invariant of this type.
        unsafe { self.raw.remove(index) }
    }

    /// Retains only the elements specified by the predicate.
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut T) -> bool,
    {
        // Modified from: https://github.com/servo/rust-smallvec
        // Copyright (c) 2018 The Servo Project Developers
        let len = self.raw.len();
        let values = self.as_mut_slice();

        let mut del = 0;
        for i in 0..len {
            if !f(&mut values[i]) {
                del += 1;
            } else if del > 0 {
                values.swap(i - del, i);
            }
        }

        if del > 0 {
            self.truncate(len - del);
        }
    }

    /// Converts this vector into a reference-counted [`EcoVec<T>`].
    #[inline]
    pub fn share(self) -> EcoVec<T> {
        EcoVec::from_raw(self.into_raw())
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.raw.len() == 0
    }

    /// The number of elements in the vector.
    #[inline]
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// How many elements the vector's backing allocation can hold.
    ///
    /// Even if `len < capacity`, pushing into the vector may still
    /// allocate if the reference count is larger than one.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.raw.capacity()
    }

    /// Extracts a slice containing the entire vector.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.raw.as_slice()
    }

    /// Extracts a mutable slice containing the entire vector.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // Safety:
        // - The reference count is `1` as an invariant of this type.
        self.raw.as_mut_slice()
    }

    /// Removes all values from the vector.
    pub fn clear(&mut self) {
        unsafe {
            // Safety:
            // - The reference count is `1` as an invariant of this type.
            self.raw.clear();
        }
    }

    /// Clones and pushes all elements in a slice to the vector.
    pub fn extend_from_slice(&mut self, slice: &[T])
    where
        T: Clone,
    {
        unsafe {
            // Safety: Slice's Iter implements `TrustedLen`.
            self.extend_from_trusted(slice.iter().cloned());
        }
    }

    /// Pushes all elements in an array to the vector.
    pub fn extend_from_array<const N: usize>(&mut self, array: [T; N]) {
        if array.is_empty() {
            return;
        }

        let array_len = array.len();
        let len = self.raw.len();

        self.reserve(array_len);

        let mut array = ManuallyDrop::new(array);

        unsafe {
            // Safety:
            // - The pointer returned by `data()` is valid for `capacity` writes
            //   and len < capacity
            let dst = self.raw.data_mut().add(len);

            // Safety:
            // - We'll never access `array` again, and it's in a ManuallyDrop,
            //   so the elements won't get dropped.
            // - The allocation is valid for at least `array_len` more elements
            //   due to `reserve()`.
            ptr::copy_nonoverlapping(array.as_mut_ptr(), dst, array_len);

            self.raw.set_len(len + array_len);
        }
    }

    /// Pushes all elements in a trusted-len iterator to the vector.
    ///
    /// # Safety
    /// We can't use `TrustedLen` because it is unstable. Still, the
    /// `ExactSizeIterator::len` must return the exact length of the iterator
    /// for this to be safe.
    pub unsafe fn extend_from_trusted<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = T>,
        I::IntoIter: ExactSizeIterator,
    {
        let iter = iter.into_iter();
        let count = iter.len();

        if count == 0 {
            return;
        }

        self.reserve(count);

        for value in iter {
            // Safety:
            // - The reference count is `1` because of `reserve`.
            // - `self.len < self.capacity()` because we reserved space for
            //   `iter.len()` more elements.
            unsafe {
                self.raw.push(value);
            }
        }
    }

    /// Removes the subslice indicated by the given range from the vector,
    /// returning a double-ended iterator over the removed subslice.
    pub fn drain<R>(&mut self, range: R) -> Drain<'_, T>
    where
        R: RangeBounds<usize>,
    {
        // Adapted from Rust's `Vec::drain` function (MIT).
        // Copyright (c) The Rust Project Contributors
        // See NOTICE for full attribution.

        // Memory safety
        //
        // When the Drain is first created, it shortens the length of
        // the source vector to make sure no uninitialized or moved-from elements
        // are accessible at all if the Drain's destructor never gets to run.
        //
        // Drain will ptr::read out the values to remove.
        // When finished, remaining tail of the vec is copied back to cover
        // the hole, and the vector length is restored to the new length.
        //
        let len = self.len();
        let Range { start, end } = slice::range(range, ..len);

        unsafe {
            // set self.vec length's to start, to be safe in case Drain is leaked
            // Safety:
            // - `start` is less than `len` (due to `slice::range`), which is
            //   always less than or equal to the capacity.
            self.raw.set_len(start);

            let range_slice =
                core::slice::from_raw_parts(self.raw.data().add(start), end - start);
            Drain {
                tail_start: end,
                tail_len: len - end,
                iter: range_slice.iter(),
                vec: NonNull::from(self),
            }
        }
    }

    /// Creates a splicing iterator that replaces the specified range in the
    /// vector with the given `replace_with` iterator and yields the removed
    /// items.
    #[inline]
    pub fn splice<R, I>(&mut self, range: R, replace_with: I) -> Splice<'_, I::IntoIter>
    where
        R: RangeBounds<usize>,
        I: IntoIterator<Item = T>,
    {
        // Adapted from Rust's `Vec::splice` function (MIT).
        // Copyright (c) The Rust Project Contributors
        // See NOTICE for full attribution.

        Splice {
            drain: self.drain(range),
            replace_with: replace_with.into_iter(),
        }
    }

    /// Forces the length of the vector to `new_len`.
    ///
    /// # Safety
    /// - `new_len` must be less than or equal to [`Self::capacity()`].
    /// - The elements at `old_len..new_len` must be initialized.
    pub(crate) unsafe fn set_len(&mut self, new_len: usize) {
        // Safety:
        // - `new_len <= capacity` as a safety invariant
        // - elements at `old_len..new_len` are initialized as a safety
        //   invariant
        self.raw.set_len(new_len)
    }

    /// Returns a raw pointer to the vector's buffer, or a dangling raw pointer
    /// valid for zero sized reads if the vector didn't allocate.
    pub(crate) fn as_ptr(&self) -> *const T {
        self.raw.data()
    }

    /// Returns a raw mutable pointer to the vector's buffer, or a dangling
    /// raw pointer valid for zero sized reads if the vector didn't allocate.
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        unsafe {
            // Safety:
            // - The reference count is `1` as an invariant of this type.
            self.raw.data_mut()
        }
    }

    /// Shortens the vector, keeping the first `target` elements and dropping
    /// the rest.
    pub fn truncate(&mut self, target: usize) {
        if target >= self.raw.len() {
            return;
        }

        unsafe {
            // Safety:
            // - `target < len` because we checked this above.
            self.truncate_unchecked(target);
        }
    }

    /// # Safety
    ///
    /// May only be called if:
    /// - `target < len` (i.e., this methods shrinks, it doesn't grow).
    pub(crate) unsafe fn truncate_unchecked(&mut self, target: usize) {
        let rest = self.raw.len() - target;
        unsafe {
            // Safety:
            // - Since `target < len`, we maintain `len <= capacity`.
            self.raw.set_len(target);

            // Safety:
            // - The reference count is `1` as an invariant of this type.
            // - The pointer returned by `data_mut()` is valid for `capacity`
            //   writes.
            // - We have the invariant `len <= capacity`.
            // - Thus, `data_mut() + target` is valid for `len - target` writes.
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.raw.data_mut().add(target),
                rest,
            ));
        }
    }

    /// Grow the capacity to at least the `target` size.
    ///
    /// May only be called if:
    /// - `target > capacity` (i.e., this methods grows, it doesn't shrink).
    #[inline]
    pub(crate) unsafe fn grow(&mut self, target: usize) {
        // Safety:
        // - `target > capacity` as a safety invariant
        // - The reference count is `1` as an invariant of this type.
        unsafe { self.raw.grow(target) }
    }
}

impl UniqueEcoVec<u8> {
    /// Copies from a byte slice.
    #[inline]
    pub(crate) fn extend_from_byte_slice(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }

        self.reserve(bytes.len());

        unsafe {
            // Safety:
            // - The source slice is valid for `bytes.len()` reads.
            // - The destination is valid for `bytes.len()` more writes due to
            //   the `reserve` call.
            // - The two ranges are non-overlapping because we hold a mutable
            //   reference to `self` and an immutable one to `bytes`.
            ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.raw.data_mut().add(self.raw.len()),
                bytes.len(),
            );
            self.raw.set_len(self.raw.len() + bytes.len());
        }
    }
}

impl<T> Drop for UniqueEcoVec<T> {
    #[inline]
    fn drop(&mut self) {
        if !self.raw.is_allocated() {
            return;
        }

        unsafe {
            // Safety:
            // - The reference count is zero as an invariant of the type.
            // - This is the last usage of the vector in the drop impl.
            // - It's undefined behavior to reference this after dropping.
            self.raw.destroy();
        }
    }
}

impl<T> Borrow<[T]> for UniqueEcoVec<T> {
    #[inline]
    fn borrow(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> BorrowMut<[T]> for UniqueEcoVec<T> {
    #[inline]
    fn borrow_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> AsRef<[T]> for UniqueEcoVec<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> AsMut<[T]> for UniqueEcoVec<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> Default for UniqueEcoVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Debug> Debug for UniqueEcoVec<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<T> Deref for UniqueEcoVec<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.raw.as_slice()
    }
}

impl<T> DerefMut for UniqueEcoVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T> FromIterator<T> for UniqueEcoVec<T> {
    fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let iter = iter.into_iter();
        let hint = iter.size_hint().0;
        let mut vec = Self::with_capacity(hint);

        for item in iter {
            vec.push(item);
        }

        vec
    }
}

impl<'a, T> IntoIterator for &'a UniqueEcoVec<T> {
    type IntoIter = core::slice::Iter<'a, T>;
    type Item = &'a T;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T> IntoIterator for &'a mut UniqueEcoVec<T> {
    type IntoIter = core::slice::IterMut<'a, T>;
    type Item = &'a mut T;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

impl<T> IntoIterator for UniqueEcoVec<T> {
    type IntoIter = UniqueIntoIter<T>;
    type Item = T;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        UniqueIntoIter { front: 0, back: self.raw.len(), vec: self }
    }
}

impl<T> Extend<T> for UniqueEcoVec<T> {
    fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = T>,
    {
        let iter = iter.into_iter();
        let hint = iter.size_hint().0;

        if hint > 0 {
            self.reserve(hint);
        }

        for value in iter {
            self.push(value);
        }
    }
}

impl<T: Clone> Clone for UniqueEcoVec<T> {
    /// Unlike [`EcoVec`], cloning copies all elements into a new allocation.
    #[inline]
    fn clone(&self) -> Self {
        self.as_slice().into()
    }
}

/// An owned iterator over a [`UniqueEcoVec`].
pub struct UniqueIntoIter<T> {
    /// The underlying vector.
    vec: UniqueEcoVec<T>,
    /// How many elements we have already read from the front.
    /// If `unique` is true, these must not be dropped in our drop impl!
    ///
    /// Invariant: `0 <= front <= back`.
    front: usize,
    /// How many elements we have already read from the back.
    /// If `unique` is true, these must not be dropped in our drop impl!
    ///
    /// Invariant: `0 <= back <= len`.
    back: usize,
}

impl<T> UniqueIntoIter<T> {
    /// Returns the remaining items of this iterator as a slice.
    pub fn as_slice(&self) -> &[T] {
        unsafe {
            // Safety:
            // - The pointer returned by `data()` is valid for `len` reads.
            // - Since `front <= back <= len`, `data() + front` is valid for
            //   `back - front` reads.
            // - For more details, see `EcoVec::as_slice`.
            core::slice::from_raw_parts(
                self.vec.raw.data().add(self.front),
                self.back - self.front,
            )
        }
    }
}

impl<T> Iterator for UniqueIntoIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        (self.front < self.back).then(|| {
            let prev = self.front;
            self.front += 1;
            // Safety:
            // - We have unique ownership over the underlying allocation.
            // - The pointer returned by `data()` is valid for `len` reads.
            // - We know that `prev < self.back <= len`.
            // - We take ownership of the value and don't drop it again
            //   in our drop impl.
            unsafe { ptr::read(self.vec.raw.data().add(prev)) }
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }

    #[inline]
    fn count(self) -> usize {
        self.len()
    }
}

impl<T: Clone> DoubleEndedIterator for UniqueIntoIter<T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        (self.back > self.front).then(|| {
            self.back -= 1;
            // Safety:
            // - We have unique ownership over the underlying allocation.
            // - The pointer returned by `data()` is valid for `len` reads.
            // - We know that `self.back < len` at this point.
            // - We take ownership of the value and don't drop it again
            //   in our drop impl.
            unsafe { ptr::read(self.vec.raw.data().add(self.back)) }
        })
    }
}

impl<T> ExactSizeIterator for UniqueIntoIter<T> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl<T> Drop for UniqueIntoIter<T> {
    fn drop(&mut self) {
        if !self.vec.raw.is_allocated() {
            return;
        }

        // Safety:
        // We have unique ownership over the underlying allocation.
        unsafe {
            // Set len to zero before dropping to prevent double dropping in
            // EcoVec's drop impl in case of panic.
            // Safety: 0 is less than or equal to capacity.
            self.vec.raw.set_len(0);

            // Safety:
            // - The elements in `..self.front` and `self.back..` have
            //   already been moved out of the vector. Thus, we only drop
            //   the elements that remain in the middle.
            // - For details about the slicing, see `Self::as_slice()`.
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.vec.raw.data_mut().add(self.front),
                self.back - self.front,
            ));
        }
    }
}

impl<T: Debug> Debug for UniqueIntoIter<T> {
    #[inline]
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.debug_tuple("UniqueIntoIter").field(&self.as_slice()).finish()
    }
}

impl<T> TryFrom<EcoVec<T>> for UniqueEcoVec<T> {
    type Error = EcoVec<T>;

    fn try_from(value: EcoVec<T>) -> Result<Self, Self::Error> {
        value.try_into_unique()
    }
}

impl<T> From<UniqueEcoVec<T>> for EcoVec<T> {
    fn from(value: UniqueEcoVec<T>) -> Self {
        value.share()
    }
}

impl<T: Clone> From<&[T]> for UniqueEcoVec<T> {
    fn from(value: &[T]) -> Self {
        let mut vec = Self::new();
        vec.extend_from_slice(value);
        vec
    }
}

impl<T, const N: usize> From<[T; N]> for UniqueEcoVec<T> {
    fn from(value: [T; N]) -> Self {
        let mut vec = Self::new();
        vec.extend_from_array(value);
        vec
    }
}

impl<T> From<Vec<T>> for UniqueEcoVec<T> {
    fn from(mut other: Vec<T>) -> Self {
        let len = other.len();
        let mut vec = Self::with_capacity(len);

        unsafe {
            // Disables dropping of individual `Vec` items that will be moved
            // into the `EcoVec`.
            //
            // Safety: 0 is less than or equal to capacity.
            other.set_len(0);

            // Safety:
            // - The source vector is valid for `len` reads.
            // - The destination is valid for `len` writes due to the
            //   `Self::with_capacity(len)` call.
            // - The source and destination are non-overlapping because we just
            //   allocated the destination.
            ptr::copy_nonoverlapping(other.as_ptr(), vec.raw.data_mut(), len);

            // Sets the correct length, and thereby also enables dropping of the
            // individual items that have been moved into the `EcoVec`.
            // There is no possiblity of double dropping because we've already
            // set the length of the original `Vec` to 0 before copying.
            // Safety:
            // - `len <= capacity` thanks to `with_capacity`.
            // - The first `len` elements are valid because they were just moved
            //   from the Vec.
            vec.raw.set_len(len);
        }
        vec
    }
}

impl<T, const N: usize> TryFrom<UniqueEcoVec<T>> for [T; N] {
    type Error = UniqueEcoVec<T>;

    fn try_from(mut vec: UniqueEcoVec<T>) -> Result<Self, Self::Error> {
        if vec.len() != N {
            return Err(vec);
        }

        unsafe {
            // Set the length to zero to prevent double drop.
            // Safety:
            // - `0 <= capacity` because it's zero.
            // - The first zero elements are obviously valid.
            vec.raw.set_len(0);

            // Safety:
            // - We have unique ownership over the underlying allocation.
            // - The pointer returned by `data()` is valid for `N` reads.
            // - We take ownership of the value and don't drop it again
            //   in our drop impl.
            Ok(ptr::read(vec.raw.data() as *const [T; N]))
        }
    }
}

impl<T: Eq> Eq for UniqueEcoVec<T> {}

impl<T: PartialEq> PartialEq for UniqueEcoVec<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<EcoVec<T>> for UniqueEcoVec<T> {
    #[inline]
    fn eq(&self, other: &EcoVec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<RawEcoVec<T>> for EcoVec<T> {
    #[inline]
    fn eq(&self, other: &RawEcoVec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<[T]> for UniqueEcoVec<T> {
    #[inline]
    fn eq(&self, other: &[T]) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq> PartialEq<&[T]> for UniqueEcoVec<T> {
    #[inline]
    fn eq(&self, other: &&[T]) -> bool {
        self.as_slice() == *other
    }
}

impl<T: PartialEq, const N: usize> PartialEq<[T; N]> for UniqueEcoVec<T> {
    #[inline]
    fn eq(&self, other: &[T; N]) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq, const N: usize> PartialEq<&[T; N]> for UniqueEcoVec<T> {
    #[inline]
    fn eq(&self, other: &&[T; N]) -> bool {
        self.as_slice() == *other
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for UniqueEcoVec<T> {
    #[inline]
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq> PartialEq<UniqueEcoVec<T>> for [T] {
    #[inline]
    fn eq(&self, other: &UniqueEcoVec<T>) -> bool {
        self == other.as_slice()
    }
}

impl<T: PartialEq, const N: usize> PartialEq<UniqueEcoVec<T>> for [T; N] {
    #[inline]
    fn eq(&self, other: &UniqueEcoVec<T>) -> bool {
        self == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<UniqueEcoVec<T>> for Vec<T> {
    #[inline]
    fn eq(&self, other: &UniqueEcoVec<T>) -> bool {
        self == other.as_slice()
    }
}

impl<T: Ord> Ord for UniqueEcoVec<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl<T: PartialOrd> PartialOrd for UniqueEcoVec<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.as_slice().partial_cmp(other.as_slice())
    }
}

impl<T: Hash> Hash for UniqueEcoVec<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

#[cfg(feature = "serde")]
mod serde {
    use super::UniqueEcoVec;
    use core::{fmt, marker::PhantomData};
    use serde::de::{Deserializer, Visitor};

    impl<T: serde::Serialize> serde::Serialize for UniqueEcoVec<T> {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            self.as_slice().serialize(serializer)
        }
    }

    impl<'de, T: serde::Deserialize<'de>> serde::Deserialize<'de> for UniqueEcoVec<T> {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_seq(EcoVecVisitor(PhantomData))
        }
    }

    struct EcoVecVisitor<T>(PhantomData<T>);

    impl<'a, T: serde::Deserialize<'a>> Visitor<'a> for EcoVecVisitor<T> {
        type Value = UniqueEcoVec<T>;

        fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
            formatter.write_str("a sequence")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'a>,
        {
            let len = seq.size_hint().unwrap_or(0);
            let mut values = UniqueEcoVec::with_capacity(len);
            while let Some(value) = seq.next_element()? {
                values.push(value)
            }
            Ok(values)
        }
    }
}
