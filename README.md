<!-- --8<-- [start:content] -->

# pyochain

**Iterators, collections, a fast equivalent to `sortedcontainers`, `Option`, `Result`, and more. Written in Rust, with a fully typed, fluent API.**

```python
from pyochain.builtins import Dict
from pyochain.option import Some

prices = Dict(apple=3, bread=2, cheese=12)

# Packs of 4 that cost less than 20
packs = (
    prices
    .items()
    .iter()
    .map_star(lambda name, price: (name, price * 4))
    .filter_star(lambda _, total: total < 20)
    .collect(Dict)
)
assert packs == {"apple": 12, "bread": 8}

# Price of 4 items, if the item exists
assert prices.get_item("apple").map(lambda price: price * 4) == Some(12)
assert prices.get_item("wine").map(lambda price: price * 4).is_none()
```

## Installation

```bash
uv add pyochain # or pip install pyochain
```

The most used names (`Seq`, `Dict`, `Some`, `Ok`...) can be imported from [`pyochain.prelude`](https://outsquarecapital.github.io/pyochain/autoapi/pyochain/prelude/).

With the `prelude` extra, they are available everywhere without any import, like the Python builtins:

```bash
uv add "pyochain[prelude]" # or pip install "pyochain[prelude]"
```

It affects the whole environment, and is meant for applications, scripts and notebooks.

For libraries, prefer to avoid this extra, as this affect the builtins of your end-users.

### Notice on API stability

`pyochain` is pre-1.0, and as such, **the API is not stable yet.**

Breaking changes between releases are listed in the [changelogs](https://github.com/OutSquareCapital/pyochain/tree/master/docs/changelogs).

Until 1.0, **it is recommended to pin the version in your `pyproject.toml`**.

## Links

- [📚 Documentation](https://outsquarecapital.github.io/pyochain/)
- [🗂️ API overview](https://outsquarecapital.github.io/pyochain/api/)
- [🔀 Migration guide from `sortedcontainers`](https://outsquarecapital.github.io/pyochain/sortedcontainers-migration/)
- [🤖 Documentation for agents](https://outsquarecapital.github.io/pyochain/llms.txt), or [all in one file](https://outsquarecapital.github.io/pyochain/llms-full.txt)
- [🐍 PyPI package](https://pypi.org/project/pyochain/)
- [🐙 GitHub repository](https://github.com/OutSquareCapital/pyochain)

## What's inside

### Sorted collections

[`SortedList`][pyochain.collections.sorted._list.SortedList], [`SortedSet`][pyochain.collections.sorted._set.SortedSet] and [`SortedDict`][pyochain.collections.sorted._dict.SortedDict] stay sorted whatever you add or remove.

```python
from pyochain.builtins import Seq
from pyochain.collections.sorted import SortedDict, SortedList, SortedSet

latencies = SortedList([120, 35, 80])
latencies.append(50)
assert latencies == [35, 50, 80, 120]

# How many requests took less than 100 ms?
assert latencies.bisect_left(100) == 3

# The two slowest
assert latencies[-2:] == [80, 120]

tags = SortedSet(["rust", "python", "go"])

# Already present: nothing changes
tags.add("python")
assert tags.len() == 3

# Unlike a `set`, it is sorted and can be indexed
assert tags[0] == "go"
assert tags[:2] == ["go", "python"]

releases = SortedDict({2023: "3.12", 2019: "3.8", 2021: "3.10"})

# Keys between 2020 and 2023
assert releases.irange(2020, 2023).collect(Seq) == (2021, 2023)

# Item with the largest key
assert releases.peekitem() == (2023, "3.12")
```

They are a [thread-safe](https://outsquarecapital.github.io/pyochain/sortedcontainers-migration/#thread-safety) port of [`sortedcontainers`](https://github.com/grantjenks/python-sortedcontainers).

### Missing values and errors

A value that may be missing is an [`Option`][pyochain.option.OptionType], and an operation that may fail returns a [`Result`][pyochain.result.ResultType].

Exhaustive pattern matching is fully supported by type checkers.

```python
from pyochain.abc import PyoMapping
from pyochain.builtins import Dict
from pyochain.option import Some
from pyochain.result import Err, Ok, Result


def read_port(config: PyoMapping[str, str]) -> Result[int, str | ValueError]:
    return config.get_item("port").ok_or("missing port").and_then_try(int, ValueError)


config = Dict(host="localhost", port="8080")
assert config.get_item("host") == Some("localhost")
assert config.get_item("user").is_none()

assert read_port(config) == Ok(8080)
assert read_port(Dict(host="localhost")) == Err("missing port")
assert read_port(Dict(port="80a")).is_err()


def handle_port(config: PyoMapping[str, str]) -> Option[int]:
    match read_port(config):
        case Ok(port):
            return Some(port)
        case Err(ValueError() as error):
            return NONE
        case Err(_):
            return Some(80)


assert handle_port(config) == Some(8080)
assert Dict(host="localhost").pipe(handle_port) == Some(80)
assert Dict(port="80a").pipe(handle_port).is_none()
```

### Decorators

[`Catch`][pyochain.decorators.Catch] converts the exceptions of a function, [`From`][pyochain.decorators.From] its first argument, and [`Into`][pyochain.decorators.Into] its return value.

```python
from ipaddress import ip_address
from pathlib import Path

from pyochain.decorators import Catch, From
from pyochain.result import Ok


# Returns an `Err` instead of raising a `ValueError`
@Catch(ValueError)
def is_private(address: str) -> bool:
    return ip_address(address).is_private


assert is_private("192.168.1.1") == Ok(True)
assert is_private("not an address").is_err()


# Accepts a `str`, and converts it to a `Path`
@From(Path)
def is_image(path: Path) -> bool:
    return path.suffix in {".png", ".jpg"}


assert is_image("holidays/beach.jpg")
assert not is_image("notes.txt")
```

They also work on existing functions, for example to make the standard library return an `Option` or a `Result`:

```python
import re
from datetime import date

from pyochain.decorators import Catch, Into
from pyochain.option import Some, option
from pyochain.result import Ok

# `re.search` returns `None` if nothing matches
search = Into(option)(re.search)
assert search(r"\d+", "room 42").map(lambda found: found.group()) == Some("42")
assert search(r"\d+", "lobby").is_none()

# `date.fromisoformat` raises a `ValueError` if the date is invalid
parse_date = Catch(ValueError)(date.fromisoformat)
assert parse_date("2026-12-28") == Ok(date(2026, 12, 28))
assert parse_date("28/12/2026").is_err()
```

### Iterators

Call [`iter`][pyochain.abc._iterable.PyoIterable.iter] on any `pyochain` collection, or wrap any other iterable with [`iterator.from_iter`][pyochain.iterator.from_iter].

You then get [`itertools`](https://docs.python.org/3/library/itertools.html), many functions of [`more-itertools`](https://github.com/more-itertools/more-itertools) and [`toolz`](https://github.com/pytoolz/toolz), and most of Rust's [`Iterator`](https://doc.rust-lang.org/std/iter/trait.Iterator.html) as [methods][pyochain.abc._iterator.PyoIterator].

They are lazy: no intermediate collection is created between two steps.

```python
from pyochain.builtins import Seq
from pyochain import iterator

week = [4000, 8000, 12000, 10000]

# Difference between each day and the previous one
progress = (
    iterator
    .from_iter(week)
    .pairwise()
    .map_star(lambda before, after: after - before)
    .collect(Seq)
)
assert progress == (4000, 4000, -2000)

# Index of the best day
assert iterator.from_iter(week).arg_max() == 2

# The first 3 odd squares, from an infinite iterator
assert (
    iterator
    .from_count(1)
    .map(lambda x: x**2)
    .filter(lambda x: x % 2 == 1)
    .take(3)
    .eq((1, 9, 25))
)
```

### Built-in Collections

Each built-in collection has an [equivalent](https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/) with more methods, which works with the rest of the library.

```python
from pyochain.builtins import Dict, Vec
from pyochain.option import Some

ages = Dict(alice=32, bob=15)

# `insert` returns the previous value, if any
assert ages.insert("bob", 16) == Some(15)
assert ages.insert("carol", 27).is_none()

scores = Vec(12, 0, 8)
scores.retain(lambda score: score > 0)
assert scores == [12, 8]

# `then` returns `NONE` if the collection is empty
assert scores.then(lambda data: data.iter().max()) == Some(12)
scores.clear()
assert scores.then(lambda data: data.iter().max()).is_none()
```

### ABCs

[`pyochain.abc`](https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/) has an equivalent for each [collection ABC](https://docs.python.org/3/library/collections.abc.html#collections-abstract-base-classes) of the standard library: [`PyoSequence`][pyochain.abc._sequences.PyoSequence] for `Sequence`, [`PyoMutableMapping`][pyochain.abc._mappings.PyoMutableMapping] for `MutableMapping`, etc.

They require the same methods, and provide more of them: [`first`][pyochain.abc._sequences.PyoSequence.first], [`last`][pyochain.abc._sequences.PyoSequence.last] and [`get`][pyochain.abc._sequences.PyoSequence.get] on sequences, [`try_insert`][pyochain.abc._mappings.PyoMutableMapping.try_insert] on mutable mappings, and all the [iterator methods][pyochain.abc._iterator.PyoIterator] with [`iter`][pyochain.abc._iterable.PyoIterable.iter].

All `pyochain` collections implement them.

A function that takes a `PyoIterable` accepts any `pyochain` collection, or your own class:

```python
from collections.abc import Iterator
from dataclasses import dataclass
from typing import override

from pyochain.builtins import Seq
from pyochain.collections.sorted import SortedList
from pyochain.option import Some
from pyochain.abc import PyoIterable


@dataclass(slots=True)
class Zoo(PyoIterable[str]):
    animals: Seq[str]

    @override
    def __iter__(self) -> Iterator[str]:
        return self.animals.iter()


def longest(names: PyoIterable[str]) -> str:
    return names.iter().max_by(len)


zoo = Zoo(Seq("lion", "panda", "penguin"))
assert longest(zoo) == "penguin"
assert longest(SortedList(["fig", "banana"])) == "banana"
assert zoo.iter().find(lambda animal: animal.startswith("p")) == Some("panda")
```

### And much more

[Heaps][pyochain.collections._heap.Heap], a [deque][pyochain.collections._deque.Deque], a [counter][pyochain.collections._counter.PyoCounter], a [set that remembers its insertion order][pyochain.collections._stableset.StableSet], [slices without copy][pyochain.collections._sliceview.SliceView]...

See the [API overview](https://outsquarecapital.github.io/pyochain/api/) for the full list.

## Why pyochain?

### 🔥 Fast

Being fully implemented in Rust, `pyochain` is by construction much faster than equivalent pure Python libraries.

A few examples:

#### SortedList operations

[`SortedList`][pyochain.collections.sorted._list.SortedList] is [**5x to 18x** faster](https://outsquarecapital.github.io/pyochain/sortedcontainers-migration/#performance) than [`sortedcontainers`](https://github.com/grantjenks/python-sortedcontainers) for indexing, and up to **336x** faster for deleting small slices.

#### Iterator methods

On 10k items, [`arg_max`][pyochain.abc._iterator.PyoIterator.arg_max] and [`arg_min`][pyochain.abc._iterator.PyoIterator.arg_min] are **4.2x** faster than the algorithm of their [`more-itertools` equivalents](https://more-itertools.readthedocs.io/en/stable/api.html#more_itertools.argmax).

#### Cheap operations

When an operation does very little work, most of its cost is the method call and the creation of the returned object.

Both are cheaper in Rust. Compared to the previous version, written in Python:

- Wrapping an iterable with [`Iter`][pyochain.iterator.Iter] is **1.9x** faster.
- Going from a `Result` to an iterator with [`iter`][pyochain.result.ResultType.iter] is more than **5x** faster.

---

`pyochain` was also ranked first in [a comparison of fluent iterator libraries](https://www.reddit.com/r/Python/comments/1rj3ct7/a_comparison_of_rustlike_fluent_iterator_libraries/), when its iterators were still mostly written in Python.

### 🛡️ Fully typed

`pyochain` is part of [`mypy_primer`](https://github.com/hauntsaninja/mypy_primer), the set of projects that type checkers test their own changes against.

It also has [its own typing tests](https://github.com/OutSquareCapital/pyochain/tree/master/tests/test_typing).

Some methods are more precisely typed than their standard library equivalent: [`map_star`][pyochain.abc._iterator.PyoIterator.map_star] checks the arguments of the function, unlike [`itertools.starmap`](https://docs.python.org/3/library/itertools.html#itertools.starmap).

### 🧩 Fluent API

The design of the `pyochain` API is inspired by Rust's [`Iterator`](https://doc.rust-lang.org/std/iter/trait.Iterator.html) and [`Option`](https://doc.rust-lang.org/std/option/enum.Option.html) types.

Method chaining lets you read your code from top to bottom, left to right, without the noise of intermediate variables.

Coming back to your code 6 months later is much easier when it reads like English.

### 🧪 Exhaustively tested

`pyochain` maintains a test suite with **more than 3200 unit tests**, either "crafted in-house", or directly ported from [the test suites of CPython and the reference libraries](https://github.com/OutSquareCapital/pyochain/tree/master/tests/test_extern).

Even the examples on this page are part of the tests, thanks to a [dedicated pytest plugin](https://github.com/OutSquareCapital/pytest-docflex).

## Contributing

Contributors are welcome!

The [contributing guide](https://github.com/OutSquareCapital/pyochain/blob/master/CONTRIBUTING.md) explains how to set up the project.

## Credits

- The sorted collections are adapted from [`sortedcontainers`](https://github.com/grantjenks/python-sortedcontainers), by Grant Jenks.
- Many iterator methods come from [`itertools`](https://docs.python.org/3/library/itertools.html), [`more-itertools`](https://github.com/more-itertools/more-itertools), [`cytoolz`](https://github.com/pytoolz/cytoolz) and Rust's [`Iterator`](https://doc.rust-lang.org/std/iter/trait.Iterator.html).
- [PyO3](https://pyo3.rs/) makes the Rust implementation possible.
- [Polars](https://www.pola.rs/) and Rust language design inspired the method chaining (fluent API) design choices.

## Star History

<a href="https://www.star-history.com/?repos=outsquarecapital%2Fpyochain&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=outsquarecapital/pyochain&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=outsquarecapital/pyochain&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=outsquarecapital/pyochain&type=date&legend=top-left" />
 </picture>
</a>
<!-- --8<-- [end:content] -->

[pyochain.abc._iterable.PyoIterable.iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterable/#pyochain.abc._iterable.PyoIterable.iter
[pyochain.abc._iterator.PyoIterator]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator
[pyochain.abc._iterator.PyoIterator.arg_max]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator.arg_max
[pyochain.abc._iterator.PyoIterator.arg_min]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator.arg_min
[pyochain.abc._iterator.PyoIterator.map_star]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator.map_star
[pyochain.abc._mappings.PyoMutableMapping]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/#pyochain.abc._mappings.PyoMutableMapping
[pyochain.abc._mappings.PyoMutableMapping.try_insert]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/#pyochain.abc._mappings.PyoMutableMapping.try_insert
[pyochain.abc._sequences.PyoSequence]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence
[pyochain.abc._sequences.PyoSequence.first]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence.first
[pyochain.abc._sequences.PyoSequence.get]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence.get
[pyochain.abc._sequences.PyoSequence.last]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence.last
[pyochain.collections._counter.PyoCounter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_counter/#pyochain.collections._counter.PyoCounter
[pyochain.collections._deque.Deque]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_deque/#pyochain.collections._deque.Deque
[pyochain.collections._heap.Heap]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_heap/#pyochain.collections._heap.Heap
[pyochain.collections.sorted._dict.SortedDict]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/#pyochain.collections.sorted._dict.SortedDict
[pyochain.collections.sorted._list.SortedList]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/#pyochain.collections.sorted._list.SortedList
[pyochain.collections.sorted._set.SortedSet]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_set/#pyochain.collections.sorted._set.SortedSet
[pyochain.collections._stableset.StableSet]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_stableset/#pyochain.collections._stableset.StableSet
[pyochain.decorators.Catch]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/decorators/#pyochain.decorators.Catch
[pyochain.decorators.From]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/decorators/#pyochain.decorators.From
[pyochain.decorators.Into]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/decorators/#pyochain.decorators.Into
[pyochain.iterator.Iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/#pyochain.iterator.Iter
[pyochain.iterator.from_iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/#pyochain.iterator.from_iter
[pyochain.collections._sliceview.SliceView]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sliceview/#pyochain.collections._sliceview.SliceView
[pyochain.option.OptionType]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/#pyochain.option.OptionType
[pyochain.result.ResultType]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/#pyochain.result.ResultType
[pyochain.result.ResultType.iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/#pyochain.result.ResultType.iter
