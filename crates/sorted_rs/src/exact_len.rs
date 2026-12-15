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
        self.iter
            .next()
            .inspect(|_| self.len = self.len.saturating_sub(1))
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}
impl<I: Iterator> ExactSizeIterator for ExactLen<I> {}
