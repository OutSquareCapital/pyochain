# Sorted containers benchmarks

Most benchmarks are a direct port of the original `sortedcontainers` benchmarks.

Everything in `test_new` is, well, new, however.

Also to note, a few cases from the original benchmarks have been removed, since they repeated the same measurement across classes.

For example, `__iter__`, `irange`, `islice`, `index` and `bisect_right` are the same across all classes, thus measuring it only on the `SortedList` is sufficient.

The same goes for `__getitem__` on `SortedSet`, with an index or a slice.
