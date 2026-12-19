//! A clone-on-write alternative to [`Vec`].

use crate::vec::raw::RawEcoVec;
pub use crate::vec::unique::{UniqueEcoVec, UniqueIntoIter};
pub use crate::vendor::vec::{Drain, Splice};

use core::array;
use core::borrow::Borrow;
use core::cmp::Ordering;
use core::fmt::{self, Debug, Formatter};
use core::hash::{Hash, Hasher};
use core::mem;
use core::ops::Deref;
use core::ops::RangeBounds;
use core::ptr;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

pub(crate) mod raw;
mod unique;

/// Create a new [`EcoVec`] with the given elements.
/// ```
/// # use ecow::eco_vec;
/// assert_eq!(eco_vec![1; 4], [1; 4]);
/// assert_eq!(eco_vec![1, 2, 3], [1, 2, 3]);
/// ```
#[macro_export]
macro_rules! eco_vec {
    () => { $crate::EcoVec::new() };
    ($elem:expr; $n:expr) => { $crate::EcoVec::from_elem($elem, $n) };
    ($($value:expr),+ $(,)?) => { $crate::EcoVec::from([$($value),+]) };
}

/// An economical vector with clone-on-write semantics.
///
/// This type has the same layout as a slice `&[T]`: It consists of a pointer
/// and a length. The pointer is null-pointer optimized (meaning that
///  [`Option<EcoVec<T>>`] has the same size as `EcoVec<T>`). Dereferencing an
/// `EcoVec` to a slice is a no-op.
///
/// Within its allocation, an `EcoVec` stores a reference count and its
/// capacity. In contrast to an [`Arc<Vec<T>>`](alloc::sync::Arc), it only
/// requires a single allocation for both the reference count and the elements.
/// The internal reference counter is atomic, making this type [`Sync`] and
/// [`Send`].
///
/// Note that most mutating methods require [`T: Clone`](Clone) due to
/// clone-on-write semantics.
///
/// # Example
/// ```
/// use ecow::EcoVec;
///
/// // Empty vector does not allocate, but first push does.
/// let mut first = EcoVec::new();
/// first.push(1);
/// first.push(2);
/// assert_eq!(first, [1, 2]);
///
/// // This clone is cheap, it references the same allocation.
/// let mut second = first.clone();
///
/// // This makes a real copy (clone-on-write).
/// second.push(3);
/// assert_eq!(second, [1, 2, 3]);
///
/// // As `second` was cloned upon mutation, this iterator can
/// // move the elements. If the allocation was still shared with
/// // `first`, this would clone lazily.
/// assert_eq!(second.into_iter().collect::<Vec<_>>(), vec![1, 2, 3]);
/// ```
#[repr(transparent)]
pub struct EcoVec<T> {
    raw: RawEcoVec<T>,
}

impl<T> EcoVec<T> {
    /// Creates a new, empty vector.
    ///
    /// This does not allocate.
    #[inline]
    pub const fn new() -> Self {
        Self { raw: RawEcoVec::new() }
    }

    /// Creates a new, empty vector with at least the specified capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        UniqueEcoVec::with_capacity(capacity).share()
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.raw.len() == 0
    }

    /// The number of elements in the vector.
    #[inline]
    pub const fn len(&self) -> usize {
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

    /// Removes all values from the vector.
    pub fn clear(&mut self) {
        // Nothing to do if it's empty.
        if self.is_empty() {
            return;
        }

        if let Ok(vec) = self.try_as_unique() {
            vec.clear();
        } else {
            // If there are other vectors that reference the same backing
            // allocation, we just create a new, empty vector.
            *self = Self::new();
        }
    }

    /// If the reference count is `1`, returns a mutable reference to
    /// a [`UniqueEcoVec<T>`]. Otherwise, returns `Err(self)`.
    #[inline]
    pub fn try_as_unique(&mut self) -> Result<&mut UniqueEcoVec<T>, &mut EcoVec<T>> {
        if !self.is_unique() {
            return Err(self);
        }

        // Safety: reference count must be `1` because `is_unique` returned true
        unsafe { Ok(self.as_unique_unchecked()) }
    }

    /// If the reference count is `1`, converts `self` to a [`UniqueEcoVec<T>`].
    /// Otherwise, returns `Err(self)`.
    #[inline]
    pub fn try_into_unique(mut self) -> Result<UniqueEcoVec<T>, Self> {
        if !self.is_unique() {
            return Err(self);
        }

        // Safety: reference count must be `1` because `is_unique` returned true
        unsafe { Ok(self.into_unique_unchecked()) }
    }
}

impl<T: Clone> EcoVec<T> {
    /// Creates a new vector with `n` copies of `value`.
    #[inline]
    pub fn from_elem(value: T, n: usize) -> Self {
        UniqueEcoVec::from_elem(value, n).share()
    }

    /// Produces a mutable slice containing the entire vector.
    ///
    /// Clones the vector if its reference count is larger than 1.
    pub fn make_mut(&mut self) -> &mut [T] {
        self.as_unique().as_mut_slice()
    }

    /// Adds a value at the end of the vector.
    ///
    /// Clones the vector if its reference count is larger than 1.
    #[inline]
    pub fn push(&mut self, value: T) {
        self.as_unique().push(value);
    }

    /// Removes the last element from a vector and returns it, or `None` if the
    /// vector is empty.
    ///
    /// Clones the vector if its reference count is larger than 1.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.is_empty() {
            return None;
        }

        self.as_unique().pop()
    }

    /// Inserts an element at an `index` within the vector, shifting all
    /// elements after it to the right.
    ///
    /// Clones the vector if its reference count is larger than 1.
    ///
    /// Panics if `index > len`.
    pub fn insert(&mut self, index: usize, value: T) {
        self.as_unique().insert(index, value);
    }

    /// Removes and returns the element at position `index` within the vector,
    /// shifting all elements after it to the left.
    ///
    /// Clones the vector if its reference count is larger than 1.
    ///
    /// Panics if `index >= len`.
    pub fn remove(&mut self, index: usize) -> T {
        self.as_unique().remove(index)
    }

    /// Retains only the elements specified by the predicate.
    ///
    /// Clones the vector if its reference count is larger than 1.
    ///
    /// Note that this clones the vector even if `f` always returns `true`. To
    /// prevent that, you can first iterate over the vector yourself and then
    /// only call `retain` if your condition is `false` for some element.
    #[inline]
    pub fn retain<F>(&mut self, f: F)
    where
        F: FnMut(&mut T) -> bool,
    {
        self.as_unique().retain(f)
    }

    /// Removes the subslice indicated by the given range from the vector,
    /// returning a double-ended iterator over the removed subslice.
    ///
    /// Clones the vector if its reference count is larger than 1.
    pub fn drain<R>(&mut self, range: R) -> Drain<'_, T>
    where
        R: RangeBounds<usize>,
    {
        self.as_unique().drain(range)
    }

    /// Creates a splicing iterator that replaces the specified range in the
    /// vector with the given `replace_with` iterator and yields the removed
    /// items.
    ///
    /// Clones the vector if its reference count is larger than 1.
    #[inline]
    pub fn splice<R, I>(&mut self, range: R, replace_with: I) -> Splice<'_, I::IntoIter>
    where
        R: RangeBounds<usize>,
        I: IntoIterator<Item = T>,
    {
        self.as_unique().splice(range, replace_with)
    }

    /// Shortens the vector, keeping the first `target` elements and dropping
    /// the rest.
    ///
    /// Clones the vector if its reference count is larger than 1 and
    /// `target < len`.
    pub fn truncate(&mut self, target: usize) {
        if target >= self.raw.len() {
            return;
        }

        let Ok(vec) = self.try_as_unique() else {
            // Safety: Just checked bounds.
            *self = Self::from(unsafe { self.get_unchecked(..target) });
            return;
        };

        unsafe {
            // Safety:
            // - The reference count is `1` because of `is_unique`.
            // - `target < len` because we checked this above.
            vec.truncate_unchecked(target);
        }
    }

    /// Reserves space for at least `additional` more elements.
    ///
    /// Guarantees that the resulting vector has reference count `1` and space
    /// for `additional` more elements.
    pub fn reserve(&mut self, additional: usize) {
        if let Ok(vec) = self.try_as_unique() {
            vec.reserve(additional);
            return;
        }

        let len = self.raw.len();
        let capacity = self.raw.capacity();
        let target = if additional > capacity - len {
            RawEcoVec::<T>::amortized_cap(len, additional, capacity)
        } else {
            capacity
        };

        let mut vec = UniqueEcoVec::with_capacity(target);
        vec.extend_from_slice(self.as_slice());
        *self = vec.share();
    }

    /// Clones and pushes all elements in a slice to the vector.
    pub fn extend_from_slice(&mut self, slice: &[T]) {
        if slice.is_empty() {
            return;
        }

        self.as_unique().extend_from_slice(slice);
    }

    /// Pushes all elements in an array to the vector.
    pub fn extend_from_array<const N: usize>(&mut self, array: [T; N]) {
        if array.is_empty() {
            return;
        }

        self.as_unique().extend_from_array(array);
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

        self.as_unique().extend_from_trusted(iter);
    }

    /// Returns a mutable reference to this vector as a [`UniqueEcoVec<T>`].
    ///
    /// Clones the vector if its reference count is larger than 1.
    #[inline]
    pub fn as_unique(&mut self) -> &mut UniqueEcoVec<T> {
        match self.try_as_unique() {
            Ok(vec) => vec,
            Err(vec) => {
                *vec = vec.as_slice().into();

                unsafe {
                    // Safety:
                    // - The reference count is 1 because `*vec` is a newly-
                    //   created vector.
                    vec.as_unique_unchecked()
                }
            }
        }
    }

    /// Returns a this vector as a [`UniqueEcoVec<T>`].
    ///
    /// Clones the vector if its reference count is larger than 1.
    #[inline]
    pub fn into_unique(self) -> UniqueEcoVec<T> {
        self.try_into_unique()
            .unwrap_or_else(|vec| UniqueEcoVec::from(vec.as_slice()))
    }
}

impl<T> EcoVec<T> {
    /// Creates an `EcoVec<T>` from a [`RawEcoVec<T>`].
    #[inline]
    pub(crate) const fn from_raw(raw: RawEcoVec<T>) -> Self {
        Self { raw }
    }

    /// Converts a mutable reference to `self` to a `&mut UniqueEcoVec<T>`.
    ///
    /// # Safety
    ///
    /// - The reference count must be `1`.
    #[inline]
    pub(crate) unsafe fn as_unique_unchecked(&mut self) -> &mut UniqueEcoVec<T> {
        unsafe {
            // Safety:
            // - `self` is known to be unique as a safety invariant of this
            //   function.
            UniqueEcoVec::from_raw_ref_mut(self.as_raw_mut())
        }
    }

    /// Converts `self` to a `UniqueEcoVec<T>`.
    ///
    /// # Safety
    ///
    /// - The reference count must be `1`.
    #[inline]
    pub(crate) const unsafe fn into_unique_unchecked(self) -> UniqueEcoVec<T> {
        // Safety:
        // - The reference count is `1` as a safety invariant.
        unsafe { UniqueEcoVec::from_raw(self.into_raw()) }
    }

    /// Returns the underlying [`RawEcoVec<T>`].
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

    /// Returns a mutable reference to the underlying [`RawEcoVec<T>`].
    #[inline]
    pub(crate) const fn as_raw_mut(&mut self) -> &mut RawEcoVec<T> {
        &mut self.raw
    }
}

impl EcoVec<u8> {
    /// Copies from a byte slice.
    #[inline]
    pub(crate) fn extend_from_byte_slice(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }

        self.as_unique().extend_from_byte_slice(bytes);
    }
}

impl<T> EcoVec<T> {
    /// Whether no other vector is pointing to the same backing allocation.
    ///
    /// This takes a mutable reference because only callers with ownership or a
    /// mutable reference can ensure that the result stays relevant. Potential
    /// callers with a shared reference could read `true` while another shared
    /// reference is cloned on a different thread, bumping the ref-count. By
    /// restricting this callers with mutable access, we ensure that no
    /// uncontrolled cloning is happening in the time between the `is_unique`
    /// call and any subsequent mutation.
    #[inline]
    pub fn is_unique(&mut self) -> bool {
        self.raw.is_unique()
    }
}

impl<T: Clone> Clone for EcoVec<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self::from_raw(self.raw.clone_ref())
    }
}

impl<T> Drop for EcoVec<T> {
    fn drop(&mut self) {
        unsafe {
            // Safety:
            // - If this returns false, this is the last usage of the vector in the
            //   drop impl.
            // - If this returns true, the subsequent usage does not change
            //   reference count.
            if !self.raw.decrement_ref_count() {
                return;
            }

            // Safety:
            // - The reference count is zero because `decrement_ref_count()`
            //   returned `true`.
            // - This is the last usage of the vector in the drop impl.
            // - It's undefined behavior to reference this after dropping.
            self.raw.destroy();
        }
    }
}

impl<T> Deref for EcoVec<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T> Borrow<[T]> for EcoVec<T> {
    #[inline]
    fn borrow(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> AsRef<[T]> for EcoVec<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> Default for EcoVec<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Debug> Debug for EcoVec<T> {
    #[inline]
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<T: Hash> Hash for EcoVec<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl<T: Eq> Eq for EcoVec<T> {}

impl<T: PartialEq> PartialEq for EcoVec<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<[T]> for EcoVec<T> {
    #[inline]
    fn eq(&self, other: &[T]) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq> PartialEq<&[T]> for EcoVec<T> {
    #[inline]
    fn eq(&self, other: &&[T]) -> bool {
        self.as_slice() == *other
    }
}

impl<T: PartialEq, const N: usize> PartialEq<[T; N]> for EcoVec<T> {
    #[inline]
    fn eq(&self, other: &[T; N]) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq, const N: usize> PartialEq<&[T; N]> for EcoVec<T> {
    #[inline]
    fn eq(&self, other: &&[T; N]) -> bool {
        self.as_slice() == *other
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for EcoVec<T> {
    #[inline]
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq> PartialEq<EcoVec<T>> for [T] {
    #[inline]
    fn eq(&self, other: &EcoVec<T>) -> bool {
        self == other.as_slice()
    }
}

impl<T: PartialEq, const N: usize> PartialEq<EcoVec<T>> for [T; N] {
    #[inline]
    fn eq(&self, other: &EcoVec<T>) -> bool {
        self == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<EcoVec<T>> for Vec<T> {
    #[inline]
    fn eq(&self, other: &EcoVec<T>) -> bool {
        self == other.as_slice()
    }
}

impl<T: Ord> Ord for EcoVec<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl<T: PartialOrd> PartialOrd for EcoVec<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.as_slice().partial_cmp(other.as_slice())
    }
}

impl<T: Clone> From<&[T]> for EcoVec<T> {
    fn from(slice: &[T]) -> Self {
        UniqueEcoVec::from(slice).share()
    }
}

impl<T, const N: usize> From<[T; N]> for EcoVec<T> {
    #[inline]
    fn from(array: [T; N]) -> Self {
        UniqueEcoVec::from(array).share()
    }
}

impl<T> From<Vec<T>> for EcoVec<T> {
    /// Allocates a new EcoVec, and moves other's items into it.
    fn from(other: Vec<T>) -> Self {
        UniqueEcoVec::from(other).share()
    }
}

impl<T: Clone, const N: usize> TryFrom<EcoVec<T>> for [T; N] {
    type Error = EcoVec<T>;

    fn try_from(vec: EcoVec<T>) -> Result<Self, Self::Error> {
        if vec.len() != N {
            return Err(vec);
        }

        match vec.try_into_unique() {
            Ok(vec) => vec.try_into().map_err(UniqueEcoVec::share),
            Err(vec) => {
                // Safety: We know that the length is correct.
                Ok(unsafe { array::from_fn(|i| vec.get_unchecked(i).clone()) })
            }
        }
    }
}

impl<T> FromIterator<T> for EcoVec<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        UniqueEcoVec::from_iter(iter).share()
    }
}

impl<T: Clone> Extend<T> for EcoVec<T> {
    fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = T>,
    {
        let mut iter = iter.into_iter();

        // Don't clone the vector if there are no items
        let Some(first) = iter.next() else {
            return;
        };

        let vec = self.as_unique();
        vec.push(first);
        vec.extend(iter);
    }
}

impl<'a, T> IntoIterator for &'a EcoVec<T> {
    type IntoIter = core::slice::Iter<'a, T>;
    type Item = &'a T;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<T: Clone> IntoIterator for EcoVec<T> {
    type IntoIter = IntoIter<T>;
    type Item = T;

    #[inline]
    fn into_iter(mut self) -> Self::IntoIter {
        IntoIter {
            unique: self.is_unique(),
            front: 0,
            back: self.raw.len(),
            vec: self,
        }
    }
}

/// An owned iterator over an [`EcoVec`].
///
/// If the vector had a reference count of 1, this moves out of the vector,
/// otherwise it lazily clones.
pub struct IntoIter<T> {
    /// The underlying vector.
    vec: EcoVec<T>,
    /// Whether we have unique ownership over the underlying allocation.
    unique: bool,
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

impl<T> IntoIter<T> {
    /// Returns the remaining items of this iterator as a slice.
    #[inline]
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

impl<T: Clone> Iterator for IntoIter<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        (self.front < self.back).then(|| {
            let prev = self.front;
            self.front += 1;
            if self.unique {
                // Safety:
                // - We have unique ownership over the underlying allocation.
                // - The pointer returned by `data()` is valid for `len` reads.
                // - We know that `prev < self.back <= len`.
                // - We take ownership of the value and don't drop it again
                //   in our drop impl.
                unsafe { ptr::read(self.vec.raw.data().add(prev)) }
            } else {
                // Safety:
                // - We know that `prev < self.back <= len`.
                unsafe { self.vec.get_unchecked(prev).clone() }
            }
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }

    #[inline]
    fn count(self) -> usize {
        self.len()
    }
}

impl<T: Clone> DoubleEndedIterator for IntoIter<T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        (self.back > self.front).then(|| {
            self.back -= 1;
            if self.unique {
                // Safety:
                // - We have unique ownership over the underlying allocation.
                // - The pointer returned by `data()` is valid for `len` reads.
                // - We know that `self.back < len` at this point.
                // - We take ownership of the value and don't drop it again
                //   in our drop impl.
                unsafe { ptr::read(self.vec.raw.data().add(self.back)) }
            } else {
                // Safety:
                // - Due to the subtraction, `self.back < len` at this point.
                unsafe { self.vec.get_unchecked(self.back).clone() }
            }
        })
    }
}

impl<T: Clone> ExactSizeIterator for IntoIter<T> {}

impl<T> Drop for IntoIter<T> {
    fn drop(&mut self) {
        if !self.unique || !self.vec.raw.is_allocated() {
            return;
        }

        // Safety:
        // We have unique ownership over the underlying allocation.
        unsafe {
            // Safety:
            // Set len to zero before dropping to prevent double dropping in
            // EcoVec's drop impl in case of panic.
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

impl<T: Debug> Debug for IntoIter<T> {
    #[inline]
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.debug_tuple("IntoIter").field(&self.as_slice()).finish()
    }
}

#[cold]
fn capacity_overflow() -> ! {
    panic!("capacity overflow");
}

#[cold]
fn ref_count_overflow<T>(mut raw: RawEcoVec<T>) -> ! {
    // Drop to decrement the ref count to counter the increment in `clone()`

    unsafe {
        // Safety:
        // - `raw` is not used after this
        raw.decrement_ref_count();
    }
    panic!("reference count overflow");
}

#[cold]
fn out_of_bounds(index: usize, len: usize) -> ! {
    panic!("index is out bounds (index: {index}, len: {len})");
}

#[cfg(feature = "std")]
impl std::io::Write for EcoVec<u8> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.extend_from_byte_slice(buf);
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(feature = "serde")]
mod serde {
    use crate::{vec::UniqueEcoVec, EcoVec};
    use serde::de::Deserializer;

    impl<T: serde::Serialize> serde::Serialize for EcoVec<T> {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            self.as_slice().serialize(serializer)
        }
    }

    impl<'de, T: serde::Deserialize<'de>> serde::Deserialize<'de> for EcoVec<T> {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            UniqueEcoVec::deserialize(deserializer).map(UniqueEcoVec::share)
        }
    }
}
