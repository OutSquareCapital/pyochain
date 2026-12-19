use derive_more::Constructor;

#[derive(Constructor)]
pub(crate) struct ExactLen<I> {
    iter: I,
    len: usize,
}
impl<I: Iterator> Iterator for ExactLen<I> {
    type Item = I::Item;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(item) = self.iter.next() {
            debug_assert!(self.len > 0, "ExactLen: more items than announced");
            self.len = self.len.saturating_sub(1);
            Some(item)
        } else {
            debug_assert_eq!(self.len, 0, "ExactLen: fewer items than announced");
            None
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}
impl<I: Iterator> ExactSizeIterator for ExactLen<I> {}
pub(crate) trait IntoExactLen: Iterator + Sized {
    #[inline(always)]
    fn exact_len(self, len: usize) -> ExactLen<Self> {
        ExactLen::new(self, len)
    }
}
impl<I: Iterator> IntoExactLen for I {}
