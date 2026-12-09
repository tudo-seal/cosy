"""The cost table over a VECTOR of costs: branch counts per cost vector of an additive cost algebra over tuples.

:mod:`cosy.search.cost_tables` counts a program's terms per value of ONE whole-number cost. A tuple of
additive cost algebras is an additive cost algebra over the tuples, with the componentwise sum
(:class:`~cosy.search.costs.ComponentwiseTuples`), and the table's recursion reads the same there:

    N_A(a) = sum over clauses A <- F(B_1..B_k) of  sum over a_1 + .. + a_k = a - c(F)  prod_i N_{B_i}(a_i),

with ``a``, ``a_i`` and ``c(F)`` vectors of whole numbers. This module is that table: a distribution
``pi`` on the cost VECTOR, a number of components of several kinds and a number of parameters say, is
drawn from as the scalar table draws from a distribution on one cost: every realized vector inside the
caps carries the probability ``pi`` gives it, normalized over those vectors, and the terms of one vector
are equally likely.

**A cap per coordinate.** The scalar table is cut at one cap. Here every coordinate has its own, and
the table holds the vectors inside that box. No coordinate comes back down, so a partial term past a
cap in one coordinate has no completion inside the box, in whatever the other coordinates stand. A row
is therefore as wide as the box allows and no wider: a coordinate with a narrow cap multiplies the rows
by at most its cap plus one, however far the others run.

**Three ways to hold a row**, which give the same counts:

* ``"tuples"``: a dictionary from vector to count, multiplied pair by pair. Exact, in pure Python, and
  the reference the others are held against.
* ``"packed"``: the vector written into ONE whole number inside the box (:class:`_PackedRows`), so that
  the scalar table's own products run on it, the multiplication of two integers included
  (:func:`cosy.search.cost_tables._packed_product`). Exact, in pure Python.
* ``"arrays"``, ``"floats"``, ``"long-floats"``: a dense array over the row's bounding box, multiplied
  by shifted additions in compiled code. They need ``numpy``, which is optional: without it the two
  ways above run. ``"arrays"`` holds whole numbers and is exact. ``"floats"`` (64 bit) and
  ``"long-floats"`` (the platform's long double) hold floating-point counts: every count is a sum of
  products of positive numbers, so nothing cancels and the relative error grows only with the number
  of operations behind a count, and a weight needs a count only as its logarithm. A count past the
  float range is refused, never rounded to infinity.

**Two ways to draw.** :meth:`WeightedVectorCostTable.keyed_stream` is the scalar table's random search:
a stream without repetition in decreasing key order, which weighs every child of a node by the split row
of ALL its open holes, a product of rows per child. :meth:`WeightedVectorCostTable.sample` is the recursive
method on the same table: it draws the cost vector of the term first, from ``pi``, and then walks down,
choosing at every hole a clause and a split of the hole's vector over the clause's holes in proportion to
the counts. It reads one coefficient of a product where the stream multiplies the product out, so a draw
costs a pass over a row per clause instead of a product of rows. Each call is one independent draw from
the same distribution, ``pi(a) / N_r(a)`` per term.

**Rows cut to what a start can use.** A table filled for ONE start non-terminal (``start``) need not hold a
row up to the caps: every term of the start that passes through a non-terminal carries, around that
non-terminal's subterm, at least a cost the program fixes, coordinate by coordinate, and a vector that
would pass a cap together with it is part of no term inside the caps. Each row is cut at the caps less
that least cost of its surroundings. The start's own row and every weight and every draw of a query from
that start are unchanged; in a program that chains many parts, each part's row shrinks by what the others
cost at least, and so does every product.

**A fill in several processes.** No row of an acyclic component reads a row of its own level, the level
being one more than the highest level a clause of it reads, so the rows of one level are filled side by
side (``workers``), in forked processes that read the finished rows without copying them. Forking has
its price, and a level whose products are small is filled in this process (:data:`WORKERS_FROM_PAIRS`).

**A component with a cycle** is filled vector by vector in a linear extension of the componentwise
order (the lexicographic one), as the scalar table fills it value by value, in exact dictionaries
whatever way holds the rows. A loop of clauses of cost zero, the zero VECTOR here, that pumps without
paying is refused and named as there. With counts of a few kinds as coordinates most symbols cost the
zero vector, so a cyclic program needs a coordinate that charges every loop.
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
from collections import OrderedDict
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic

from cosy.core.solution_space import (
    NT,
    ConstantArgument,
    G,
    Goal,
    NonTerminalArgument,
    T,
)
from cosy.search.cost_tables import (
    ROW_CACHE_ENTRIES,
    _components,
    _named,
    _product,
    _zero_cost_order,
    _zero_realizable,
)
from cosy.search.counting import _admitted, decomposable_or_raise
from cosy.search.partial import Hole, holes, partial_inhabitant
from cosy.search.rules import deepest_first_subgoal
from cosy.search.sampling import _built, _spread, keyed_stream, log_sum_exp

try:  # the array rows are optional: without numpy the exact pure-Python rows run
    import numpy as np
except ImportError:  # pragma: no cover - exercised only where numpy is absent
    np = None

if TYPE_CHECKING:
    import random
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from cosy.core.solution_space import RHSRule, SolutionSpace
    from cosy.core.tree import Path, Tree
    from cosy.search.costs import AdditiveCostAlgebra
    from cosy.search.queries import ResolutionQuery

__all__ = [
    "BACKENDS",
    "VectorCostTable",
    "WeightedVectorCostTable",
    "vector_cost_table",
    "weighted_vector_cost_table",
]

#: A cost vector: one whole number per coordinate.
Vector = tuple[int, ...]

#: The ways to hold a row, by name.
BACKENDS = ("tuples", "packed", "arrays", "floats", "long-floats")

#: The codes a box may span under the packed rows, which keep a byte per code to tell the vectors of the box from
#: the sums that left it.
PACKED_CODES_AT_MOST = 2**31

#: A level is filled by the workers only where its products multiply at least this many pairs of cells (or entries)
#: together; below it the forks cost more than they save, and the level is filled in this process. Rough: a
#: linear-algebra library multiplies about this many pairs in a few seconds.
WORKERS_FROM_PAIRS = 20_000_000_000

#: From this many cells in the product of two operands' last coordinates on, floating-point array rows are multiplied
#: row by row through a matrix product; below it, entry by entry. Both give the same sums of the same products.
ROWS_FROM_CELLS = 64


def _whole_vector(value: Any, arity: int, what: str) -> Vector:
    """Return a cost as a vector of whole numbers, or refuse it.

    Args:
        value (Any): The cost, an element of the algebra's domain.
        arity (int): The number of coordinates.
        what (str): What produced it, for the message.

    Returns:
        Vector: The cost.

    Raises:
        ValueError: If the cost is not a tuple of ``arity`` nonnegative whole numbers. Rounding a
            coordinate would change the algebra, and which coarser algebra to use is the caller's choice.
    """
    parts: list[int] = []
    fits = isinstance(value, tuple) and len(value) == arity
    if fits:
        for part in value:
            if isinstance(part, bool):
                fits = False
            elif isinstance(part, int):
                parts.append(part)
            elif isinstance(part, float) and math.isfinite(part) and part.is_integer():
                parts.append(int(part))
            else:
                fits = False
            if not fits or parts[-1] < 0:
                fits = False
                break
    if not fits:
        msg = (
            f"the vector cost table is indexed by cost vectors and takes tuples of {arity} nonnegative whole "
            f"numbers, but {what} is {value!r}; an algebra with other costs has to be coarsened to whole numbers "
            f"first, which is a different algebra and the caller's choice"
        )
        raise ValueError(msg)
    return tuple(parts)


def _whole_caps(caps: Any) -> Vector:
    """Return the caps as a vector of whole numbers, or refuse them.

    Args:
        caps (Any): One cap per coordinate.

    Returns:
        Vector: The caps.

    Raises:
        ValueError: If the caps are not a nonempty sequence of nonnegative whole numbers.
    """
    if isinstance(caps, (str, bytes)) or not hasattr(caps, "__iter__"):
        msg = f"the caps are one nonnegative whole number per coordinate, not {caps!r}"
        raise ValueError(msg)
    listed = tuple(caps)
    if not listed:
        msg = "the caps are one nonnegative whole number per coordinate, and a cost of no coordinates has no table"
        raise ValueError(msg)
    try:
        return _whole_vector(listed, len(listed), "a cap")
    except ValueError:
        msg = f"the caps are one nonnegative whole number per coordinate, not {caps!r}"
        raise ValueError(msg) from None


def _plus(left: Vector, right: Vector) -> Vector:
    """Add two vectors.

    Args:
        left (Vector): One vector.
        right (Vector): The other.

    Returns:
        Vector: Their componentwise sum.
    """
    return tuple(a + b for a, b in zip(left, right, strict=True))


def _within(vector: Vector, caps: Vector) -> bool:
    """Decide whether a vector lies inside the box.

    Args:
        vector (Vector): The vector.
        caps (Vector): The caps.

    Returns:
        bool: True if no coordinate passes its cap.
    """
    return all(a <= c for a, c in zip(vector, caps, strict=True))


def _symbol_vector(
    algebra: AdditiveCostAlgebra[Any], symbol: Any, arity: int
) -> Vector:
    """Return the cost the algebra charges one symbol, as a vector of whole numbers, or refuse it.

    Args:
        algebra (AdditiveCostAlgebra[Any]): The algebra.
        symbol (Any): A ``Tree`` root: a combinator, or the value of a literal.
        arity (int): The number of coordinates.

    Returns:
        Vector: Its cost.
    """
    return _whole_vector(
        algebra.cost_of_symbol(symbol),
        arity,
        f"the cost of the symbol {_named(symbol)}",
    )


def _rule_vector(
    rule: RHSRule[Any, Any, Any], algebra: AdditiveCostAlgebra[Any], arity: int
) -> Vector:
    """Return :func:`~cosy.search.counting.rule_cost` as a vector of whole numbers, summed exactly.

    Args:
        rule (RHSRule): The clause.
        algebra (AdditiveCostAlgebra[Any]): The algebra.
        arity (int): The number of coordinates.

    Returns:
        Vector: The cost of the terminal plus the cost of each constant argument.
    """
    total = _symbol_vector(algebra, rule.terminal, arity)
    for argument in rule.arguments:
        if isinstance(argument, ConstantArgument):
            total = _plus(total, _symbol_vector(algebra, argument.value, arity))
    return total


def _term_vector(
    term: Tree[Any], algebra: AdditiveCostAlgebra[Any], arity: int
) -> Vector:
    """Return the cost of the symbols a (partial) term carries, as a vector; holes cost nothing.

    Args:
        term (Tree[Any]): The term; its leaves may be holes.
        algebra (AdditiveCostAlgebra[Any]): The algebra.
        arity (int): The number of coordinates.

    Returns:
        Vector: The sum of its symbols' costs.
    """
    total = [0] * arity
    pending = [term]
    while pending:
        node = pending.pop()
        if not isinstance(node.root, Hole):
            for position, part in enumerate(_symbol_vector(algebra, node.root, arity)):
                total[position] += part
        pending.extend(node.children)
    return tuple(total)


class _TupleRows:
    """Rows as dictionaries from vector to count, multiplied pair by pair: exact, and the reference.

    Attributes:
        caps (Vector): The caps.
    """

    name = "tuples"
    exact = True

    def __init__(self, caps: Vector) -> None:
        """Build the rows of one box.

        Args:
            caps (Vector): The caps.
        """
        self.caps = caps

    def empty(self) -> dict[Vector, int]:
        """Return a row without an entry.

        Returns:
            dict[Vector, int]: The empty row.
        """
        return {}

    def add(
        self,
        target: dict[Vector, int],
        row: Mapping[Vector, int],
        shift: Vector,
        times: int = 1,
    ) -> dict:
        """Add a row, shifted by a cost and repeated, into a row being built, inside the box.

        Args:
            target (dict[Vector, int]): The row being built; changed in place.
            row (Mapping[Vector, int]): The row to add.
            shift (Vector): The cost to add to each of its vectors.
            times (int): How often to add it. (Default value = 1)

        Returns:
            dict: The row being built.
        """
        caps = self.caps
        for vector, count in row.items():
            total = _plus(vector, shift)
            if _within(total, caps):
                target[total] = target.get(total, 0) + count * times
        return target

    def product(
        self,
        left: Mapping[Vector, int],
        right: Mapping[Vector, int],
        room: Vector | None = None,
    ) -> dict:
        """Multiply two rows as polynomials in the costs, keeping the vectors inside the box.

        Args:
            left (Mapping[Vector, int]): One row.
            right (Mapping[Vector, int]): The other row.
            room (Vector | None): A tighter box to cut at; None cuts at the caps. (Default value = None)

        Returns:
            dict: The product.
        """
        caps = (
            self.caps
            if room is None
            else tuple(min(a, c) for a, c in zip(room, self.caps, strict=True))
        )
        if len(left) > len(right):
            left, right = right, left
        out: dict[Vector, int] = {}
        for first, first_count in left.items():
            if not _within(first, caps):
                continue
            rest = tuple(c - a for c, a in zip(caps, first, strict=True))
            for second, second_count in right.items():
                if _within(second, rest):
                    total = _plus(first, second)
                    out[total] = out.get(total, 0) + first_count * second_count
        return out

    def cut(self, row: Mapping[Vector, int], caps: Vector) -> dict[Vector, int]:
        """Return a row without the vectors outside a tighter box.

        Args:
            row (Mapping[Vector, int]): The row.
            caps (Vector): The tighter caps.

        Returns:
            dict[Vector, int]: The row inside them.
        """
        return {vector: count for vector, count in row.items() if _within(vector, caps)}

    def least(self, row: Mapping[Vector, int]) -> Vector | None:
        """Return, per coordinate, the least value a row's vectors take.

        Args:
            row (Mapping[Vector, int]): The row.

        Returns:
            Vector | None: The coordinatewise least; None for a row without an entry.
        """
        return tuple(map(min, zip(*row, strict=True))) if row else None

    def finished(self, row: dict[Vector, int]) -> dict[Vector, int]:
        """Return a built row in the form it is kept in.

        Args:
            row (dict[Vector, int]): The row.

        Returns:
            dict[Vector, int]: The same row.
        """
        return row

    def size(self, row: Mapping[Vector, int]) -> int:
        """Return the number of vectors a row realizes.

        Args:
            row (Mapping[Vector, int]): The row.

        Returns:
            int: Its entries.
        """
        return len(row)

    def cells(self, row: Mapping[Vector, int]) -> int:
        """Return what a kept row counts against a bound on kept rows.

        Args:
            row (Mapping[Vector, int]): The row.

        Returns:
            int: Its entries.
        """
        return len(row)

    def items(self, row: Mapping[Vector, int]) -> Iterator[tuple[Vector, int]]:
        """Iterate a row's realized vectors with their counts.

        Args:
            row (Mapping[Vector, int]): The row.

        Returns:
            Iterator[tuple[Vector, int]]: The entries.
        """
        return iter(row.items())

    def from_items(self, items: Iterable[tuple[Vector, Any]]) -> dict[Vector, int]:
        """Build a row from vectors and counts.

        Args:
            items (Iterable[tuple[Vector, Any]]): The entries, each vector once.

        Returns:
            dict[Vector, int]: The row.
        """
        return {vector: count for vector, count in items if count}

    def at(self, row: Mapping[Vector, int], vector: Vector) -> int:
        """Return a row's count at one vector.

        Args:
            row (Mapping[Vector, int]): The row.
            vector (Vector): The vector.

        Returns:
            int: The count, 0 where the row has none.
        """
        return row.get(vector, 0)

    def split(
        self, first: Mapping[Vector, int], rest: Mapping[Vector, int], total: Vector
    ) -> tuple[Any, Callable[[int], Vector]]:
        """Return the ways to split a total over two rows: per vector of the first row, the product of the two counts.

        Args:
            first (Mapping[Vector, int]): The row that takes a part.
            rest (Mapping[Vector, int]): The row that takes what is left.
            total (Vector): The vector to split.

        Returns:
            tuple[Any, Callable[[int], Vector]]: The numbers of ways, one per candidate part, and what names
                the part at a place among them.
        """
        parts: list[Vector] = []
        ways: list[int] = []
        for part, count in first.items():
            if _within(part, total):
                other = rest.get(tuple(a - b for a, b in zip(total, part, strict=True)))
                if other:
                    parts.append(part)
                    ways.append(count * other)
        return ways, parts.__getitem__

    def log_row(self, row: Mapping[Vector, int]) -> tuple[list[Vector], list[float]]:
        """Return a row as its vectors and the logarithms of their counts.

        Args:
            row (Mapping[Vector, int]): The row.

        Returns:
            tuple[list[Vector], list[float]]: The vectors and the logarithms, in one order.
        """
        return list(row), [math.log(count) for count in row.values()]

    def units(self, log_unit_weights: Mapping[Vector, float]) -> Mapping[Vector, float]:
        """Return the log unit weights in the form :meth:`log_weight` reads.

        Args:
            log_unit_weights (Mapping[Vector, float]): ``log pi(a) / N_r(a)`` per realized root vector.

        Returns:
            Mapping[Vector, float]: The same mapping.
        """
        return log_unit_weights

    def log_weight(
        self,
        log_row: tuple[list[Vector], list[float]],
        cost: Vector,
        units: Mapping[Vector, float],
    ) -> float:
        """Return ``log sum_a B(a) pi(a) / N_r(a)`` of a node whose holes split as a row and that costs ``cost`` so far.

        Args:
            log_row (tuple): The holes' split row, from :meth:`log_row`.
            cost (Vector): The cost of the partial inhabitant.
            units (Mapping[Vector, float]): The log unit weights, from :meth:`units`.

        Returns:
            float: The log weight, ``-inf`` without a completion inside the box.
        """
        vectors, logs = log_row
        terms: list[float] = []
        for vector, log_count in zip(vectors, logs, strict=True):
            log_unit = units.get(_plus(cost, vector))
            if log_unit is not None:
                terms.append(log_count + log_unit)
        return log_sum_exp(terms)


class _PackedRows:
    """Rows keyed by ONE whole number that is the vector, inside the box: the scalar table's products run on them.

    The vector is written in a mixed radix, the first coordinate on top. Every coordinate but the first
    has a radix of twice its cap plus one, so the sum of two vectors of the box never carries: it is the
    code of their sum, which either lies in the box or has a digit above its cap and is dropped. The
    first coordinate needs no such room, since a sum past its cap is past the largest code. A product is
    therefore the scalar product of the two rows of codes (:func:`cosy.search.cost_tables._product`, the
    walk over the pairs or one multiplication of two integers), with the codes outside the box left out.

    Attributes:
        caps (Vector): The caps.
        places (Vector): The place value of each coordinate.
        cap_code (int): The code of the caps, the largest code of the box.
        mask (bytearray): Per code up to ``cap_code``, whether it is a vector of the box.
    """

    name = "packed"
    exact = True

    def __init__(self, caps: Vector) -> None:
        """Build the packing of one box.

        Args:
            caps (Vector): The caps.
        """
        self.caps = caps
        places = [1] * len(caps)
        for position in range(len(caps) - 2, -1, -1):
            places[position] = places[position + 1] * (2 * caps[position + 1] + 1)
        self.places = tuple(places)
        self.cap_code = self.encode(caps)
        if self.cap_code >= PACKED_CODES_AT_MOST:
            msg = (
                f"the caps {caps} span {self.cap_code + 1} codes, and the packed rows keep a byte per code; the array "
                f'rows and the rows "tuples" hold only the vectors a row realizes'
            )
            raise ValueError(msg)
        self.mask = bytearray(self.cap_code + 1)
        for vector in itertools.product(*(range(cap + 1) for cap in caps)):
            self.mask[self.encode(vector)] = 1

    def encode(self, vector: Vector) -> int:
        """Return the code of a vector whose coordinates below the first lie under twice their caps.

        Args:
            vector (Vector): The vector.

        Returns:
            int: Its code.
        """
        return sum(
            part * place for part, place in zip(vector, self.places, strict=True)
        )

    def decode(self, code: int) -> Vector:
        """Return the vector a code stands for.

        Args:
            code (int): The code.

        Returns:
            Vector: The vector.
        """
        parts = []
        for place in self.places:
            part, code = divmod(code, place)
            parts.append(part)
        return tuple(parts)

    def empty(self) -> dict[int, int]:
        """Return a row without an entry.

        Returns:
            dict[int, int]: The empty row.
        """
        return {}

    def add(
        self,
        target: dict[int, int],
        row: Mapping[int, int],
        shift: Vector,
        times: int = 1,
    ) -> dict:
        """Add a row, shifted by a cost and repeated, into a row being built, inside the box.

        Args:
            target (dict[int, int]): The row being built; changed in place.
            row (Mapping[int, int]): The row to add.
            shift (Vector): The cost to add to each of its vectors, itself inside the box.
            times (int): How often to add it. (Default value = 1)

        Returns:
            dict: The row being built.
        """
        if not _within(shift, self.caps):
            return target
        step, cap_code, mask = self.encode(shift), self.cap_code, self.mask
        for code, count in row.items():
            total = code + step
            if total <= cap_code and mask[total]:
                target[total] = target.get(total, 0) + count * times
        return target

    def product(
        self,
        left: Mapping[int, int],
        right: Mapping[int, int],
        room: Vector | None = None,
    ) -> dict:
        """Multiply two rows by the scalar table's product on their codes, keeping the vectors inside the box.

        Args:
            left (Mapping[int, int]): One row.
            right (Mapping[int, int]): The other row.
            room (Vector | None): A tighter box to cut at; None cuts at the caps. (Default value = None)

        Returns:
            dict: The product.
        """
        mask = self.mask
        if room is None:
            return {
                code: count
                for code, count in _product(left, right, self.cap_code).items()
                if mask[code]
            }
        if not _within(room, self.caps):
            room = tuple(min(a, c) for a, c in zip(room, self.caps, strict=True))
        raw = _product(left, right, self.encode(room))
        return {
            code: count
            for code, count in raw.items()
            if mask[code] and _within(self.decode(code), room)
        }

    def cut(self, row: Mapping[int, int], caps: Vector) -> dict[int, int]:
        """Return a row without the vectors outside a tighter box.

        Args:
            row (Mapping[int, int]): The row.
            caps (Vector): The tighter caps.

        Returns:
            dict[int, int]: The row inside them.
        """
        return {
            code: count
            for code, count in row.items()
            if _within(self.decode(code), caps)
        }

    def least(self, row: Mapping[int, int]) -> Vector | None:
        """Return, per coordinate, the least value a row's vectors take.

        Args:
            row (Mapping[int, int]): The row.

        Returns:
            Vector | None: The coordinatewise least; None for a row without an entry.
        """
        return (
            tuple(map(min, zip(*map(self.decode, row), strict=True))) if row else None
        )

    def finished(self, row: dict[int, int]) -> dict[int, int]:
        """Return a built row in the form it is kept in.

        Args:
            row (dict[int, int]): The row.

        Returns:
            dict[int, int]: The same row.
        """
        return row

    def size(self, row: Mapping[int, int]) -> int:
        """Return the number of vectors a row realizes.

        Args:
            row (Mapping[int, int]): The row.

        Returns:
            int: Its entries.
        """
        return len(row)

    def cells(self, row: Mapping[int, int]) -> int:
        """Return what a kept row counts against a bound on kept rows.

        Args:
            row (Mapping[int, int]): The row.

        Returns:
            int: Its entries.
        """
        return len(row)

    def items(self, row: Mapping[int, int]) -> Iterator[tuple[Vector, int]]:
        """Iterate a row's realized vectors with their counts.

        Args:
            row (Mapping[int, int]): The row.

        Returns:
            Iterator[tuple[Vector, int]]: The entries.
        """
        return ((self.decode(code), count) for code, count in row.items())

    def from_items(self, items: Iterable[tuple[Vector, Any]]) -> dict[int, int]:
        """Build a row from vectors and counts.

        Args:
            items (Iterable[tuple[Vector, Any]]): The entries, each vector once.

        Returns:
            dict[int, int]: The row.
        """
        return {self.encode(vector): count for vector, count in items if count}

    def at(self, row: Mapping[int, int], vector: Vector) -> int:
        """Return a row's count at one vector.

        Args:
            row (Mapping[int, int]): The row.
            vector (Vector): The vector.

        Returns:
            int: The count, 0 where the row has none or the vector lies outside the box.
        """
        return row.get(self.encode(vector), 0) if _within(vector, self.caps) else 0

    def split(
        self, first: Mapping[int, int], rest: Mapping[int, int], total: Vector
    ) -> tuple[Any, Callable[[int], Vector]]:
        """Return the ways to split a total over two rows: per vector of the first row, the product of the two counts.

        The codes are subtracted as they are. Where a part passes the total in a coordinate, the lowest
        such coordinate borrows without a borrow from below, so its digit of the difference lies above its
        cap, and the difference is the code of no vector a row holds.

        Args:
            first (Mapping[int, int]): The row that takes a part.
            rest (Mapping[int, int]): The row that takes what is left.
            total (Vector): The vector to split, inside the box.

        Returns:
            tuple[Any, Callable[[int], Vector]]: The numbers of ways, one per candidate part, and what names
                the part at a place among them.
        """
        codes: list[int] = []
        ways: list[int] = []
        if _within(total, self.caps):
            whole = self.encode(total)
            for code, count in first.items():
                if code <= whole:
                    other = rest.get(whole - code)
                    if other:
                        codes.append(code)
                        ways.append(count * other)
        return ways, lambda place: self.decode(codes[place])

    def log_row(self, row: Mapping[int, int]) -> tuple[list[int], list[float]]:
        """Return a row as its codes and the logarithms of their counts.

        Args:
            row (Mapping[int, int]): The row.

        Returns:
            tuple[list[int], list[float]]: The codes and the logarithms, in one order.
        """
        return list(row), [math.log(count) for count in row.values()]

    def units(self, log_unit_weights: Mapping[Vector, float]) -> dict[int, float]:
        """Return the log unit weights keyed by code.

        Args:
            log_unit_weights (Mapping[Vector, float]): ``log pi(a) / N_r(a)`` per realized root vector.

        Returns:
            dict[int, float]: The same weights per code.
        """
        return {
            self.encode(vector): weight for vector, weight in log_unit_weights.items()
        }

    def log_weight(
        self,
        log_row: tuple[list[int], list[float]],
        cost: Vector,
        units: Mapping[int, float],
    ) -> float:
        """Return ``log sum_a B(a) pi(a) / N_r(a)`` of a node whose holes split as a row and that costs ``cost`` so far.

        The cost so far lies in the box and so does every vector of the row, so their codes add without
        a carry, and a sum outside the box is the code of no realized root vector.

        Args:
            log_row (tuple): The holes' split row, from :meth:`log_row`.
            cost (Vector): The cost of the partial inhabitant, inside the box.
            units (Mapping[int, float]): The log unit weights, from :meth:`units`.

        Returns:
            float: The log weight, ``-inf`` without a completion inside the box.
        """
        codes, logs = log_row
        step = self.encode(cost)
        terms: list[float] = []
        for code, log_count in zip(codes, logs, strict=True):
            log_unit = units.get(step + code)
            if log_unit is not None:
                terms.append(log_count + log_unit)
        return log_sum_exp(terms)


class _ArrayRows:
    """Rows as dense arrays over their bounding boxes, multiplied by shifted additions in compiled code.

    A row is None where it realizes nothing, and otherwise its lowest corner and an array over the
    box from there to its highest corner, a count per vector. A product adds, per entry of the operand
    with fewer entries, the other operand shifted by that entry's vector and scaled by its count, cut
    where the box ends, which is a slice.

    Attributes:
        caps (Vector): The caps.
        dtype (Any): ``object`` for whole numbers, or a floating-point type.
    """

    def __init__(self, caps: Vector, name: str) -> None:
        """Build the rows of one box.

        Args:
            caps (Vector): The caps.
            name (str): ``"arrays"``, ``"floats"`` or ``"long-floats"``.

        Raises:
            ValueError: If numpy is not installed.
        """
        if np is None:
            msg = f'the rows "{name}" need numpy, which is not installed; the rows "packed" and "tuples" run without it'
            raise ValueError(msg)
        self.caps = caps
        self.name = name
        self.exact = name == "arrays"
        self.dtype = {
            "arrays": object,
            "floats": np.float64,
            "long-floats": np.longdouble,
        }[name]

    def empty(self) -> None:
        """Return a row without an entry.

        Returns:
            None: The empty row.
        """
        return

    def _checked(self, data: Any) -> Any:
        """Refuse a floating-point row that left the float range.

        Args:
            data (Any): The array.

        Returns:
            Any: The array.

        Raises:
            OverflowError: If a count is not finite.
        """
        if not self.exact and not np.isfinite(data).all():
            msg = (
                f'a count passed the range of the rows "{self.name}"; "long-floats" reaches further, and the rows '
                f'"arrays" and "packed" count in whole numbers without a bound'
            )
            raise OverflowError(msg)
        return data

    def add(self, target: Any, row: Any, shift: Vector, times: int = 1) -> Any:
        """Add a row, shifted by a cost and repeated, into a row being built, inside the box.

        Args:
            target (Any): The row being built; its array is changed in place where it is wide enough.
            row (Any): The row to add; never changed.
            shift (Vector): The cost to add to each of its vectors.
            times (int): How often to add it. (Default value = 1)

        Returns:
            Any: The row being built.
        """
        if row is None:
            return target
        low, data = row
        low = _plus(low, shift)
        keep = tuple(
            min(size, cap - start + 1)
            for size, cap, start in zip(data.shape, self.caps, low, strict=True)
        )
        if min(keep) <= 0:
            return target
        part = data[tuple(slice(0, size) for size in keep)]
        if target is None:
            with np.errstate(over="ignore", invalid="ignore"):
                return low, self._checked(part * times)
        target_low, target_data = target
        if _within(target_low, low) and all(
            start + size <= target_start + target_size
            for start, size, target_start, target_size in zip(
                low, keep, target_low, target_data.shape, strict=True
            )
        ):
            where = tuple(
                slice(start - target_start, start - target_start + size)
                for start, size, target_start in zip(low, keep, target_low, strict=True)
            )
            with np.errstate(over="ignore", invalid="ignore"):
                target_data[where] += part if times == 1 else part * times
            self._checked(target_data[where])
            return target
        new_low = tuple(min(a, b) for a, b in zip(low, target_low, strict=True))
        new_high = tuple(
            max(start + size, target_start + target_size)
            for start, size, target_start, target_size in zip(
                low, keep, target_low, target_data.shape, strict=True
            )
        )
        grown = np.zeros(
            tuple(high - start for high, start in zip(new_high, new_low, strict=True)),
            dtype=self.dtype,
        )
        grown[
            tuple(
                slice(start - new_start, start - new_start + size)
                for start, size, new_start in zip(
                    target_low, target_data.shape, new_low, strict=True
                )
            )
        ] = target_data
        where = tuple(
            slice(start - new_start, start - new_start + size)
            for start, size, new_start in zip(low, keep, new_low, strict=True)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            grown[where] += part if times == 1 else part * times
        self._checked(grown[where])
        return new_low, grown

    def product(self, left: Any, right: Any, room: Vector | None = None) -> Any:
        """Multiply two rows as polynomials in the costs, keeping the vectors inside the box.

        Args:
            left (Any): One row.
            right (Any): The other row.
            room (Vector | None): A tighter box to cut at; None cuts at the caps. (Default value = None)

        Returns:
            Any: The product, trimmed to its bounding box.
        """
        if left is None or right is None:
            return None
        caps = (
            self.caps
            if room is None
            else tuple(min(a, c) for a, c in zip(room, self.caps, strict=True))
        )
        if np.count_nonzero(left[1]) > np.count_nonzero(right[1]):
            left, right = right, left
        (small_low, small), (big_low, big) = left, right
        low = _plus(small_low, big_low)
        shape = tuple(
            min(a + b - 1, cap - start + 1)
            for a, b, cap, start in zip(small.shape, big.shape, caps, low, strict=True)
        )
        if min(shape) <= 0:
            return None
        out = np.zeros(shape, dtype=self.dtype)
        # A count past the float range is refused by `_checked` below, so numpy need not warn of it first.
        with np.errstate(over="ignore", invalid="ignore"):
            if not self.exact and small.shape[-1] * big.shape[-1] >= ROWS_FROM_CELLS:
                self._multiply_by_rows(out, small, big)
            else:
                self._multiply_by_entries(out, small, big)
        return self.finished((low, self._checked(out)))

    @staticmethod
    def _multiply_by_entries(out: Any, small: Any, big: Any) -> None:
        """Add, per entry of the smaller operand, the other operand shifted by its vector and scaled by its count.

        Args:
            out (Any): The product's array, zero on entry; cut where the box ends.
            small (Any): The operand with fewer entries.
            big (Any): The other operand.
        """
        shape, big_shape = out.shape, big.shape
        for index in zip(*np.nonzero(small), strict=True):
            keep = tuple(
                min(size, limit - start)
                for size, limit, start in zip(big_shape, shape, index, strict=True)
            )
            if min(keep) <= 0:
                continue
            out[
                tuple(
                    slice(start, start + size)
                    for start, size in zip(index, keep, strict=True)
                )
            ] += small[index] * big[tuple(slice(0, size) for size in keep)]

    @staticmethod
    def _multiply_by_rows(out: Any, small: Any, big: Any) -> None:
        """Multiply along the last coordinate by ONE matrix product per row of the smaller operand.

        A row is what an operand holds at one value of every coordinate but the last. Convolving a row
        ``x`` of the smaller operand with every row of the other one, cut at the box, is the product of
        those rows, stacked as a matrix, with the banded matrix whose entry ``(r, l)`` is ``x[l - r]``.
        The same sums of the same products as :meth:`_multiply_by_entries`, in an order a linear-algebra
        library runs many times faster where the last coordinate is long, a parameter count say.

        Args:
            out (Any): The product's array, zero on entry; cut where the box ends.
            small (Any): The operand with fewer entries.
            big (Any): The other operand.
        """
        length, width = out.shape[-1], big.shape[-1]
        lead_out, lead_big = out.shape[:-1], big.shape[:-1]
        flat_small = small.reshape(-1, small.shape[-1])
        for position in np.flatnonzero(flat_small.any(axis=1)):
            index = (
                tuple(
                    int(part) for part in np.unravel_index(position, small.shape[:-1])
                )
                if lead_out
                else ()
            )
            keep = tuple(
                min(size, limit - start)
                for size, limit, start in zip(lead_big, lead_out, index, strict=True)
            )
            if keep and min(keep) <= 0:
                continue
            row = flat_small[position]
            filled = np.flatnonzero(row)
            first, last = int(filled[0]), int(filled[-1])
            span = length - first
            if span <= 0:
                continue
            row = row[first : last + 1]
            columns = min(width, span)
            padded = np.zeros(columns - 1 + row.size + span, dtype=out.dtype)
            padded[columns - 1 : columns - 1 + row.size] = row
            band = np.ascontiguousarray(
                np.lib.stride_tricks.sliding_window_view(padded, span)[:columns][::-1]
            )
            block = big[(*(slice(0, size) for size in keep), slice(0, columns))]
            out[
                (
                    *(
                        slice(start, start + size)
                        for start, size in zip(index, keep, strict=True)
                    ),
                    slice(first, None),
                )
            ] += (block.reshape(-1, columns) @ band).reshape(*keep, span)

    def cut(self, row: Any, caps: Vector) -> Any:
        """Return a row without the vectors outside a tighter box.

        Args:
            row (Any): The row.
            caps (Vector): The tighter caps.

        Returns:
            Any: The row inside them.
        """
        if row is None:
            return None
        low, data = row
        keep = tuple(
            min(size, cap - start + 1)
            for size, cap, start in zip(data.shape, caps, low, strict=True)
        )
        if min(keep) <= 0:
            return None
        if keep == data.shape:
            return row
        return low, data[tuple(slice(0, size) for size in keep)].copy()

    def least(self, row: Any) -> Vector | None:
        """Return, per coordinate, the least value a row's vectors take: a lower bound, the row's lowest corner.

        Args:
            row (Any): The row.

        Returns:
            Vector | None: The lowest corner of the row's box; None for a row without an entry.
        """
        return None if row is None else row[0]

    def finished(self, row: Any) -> Any:
        """Return a built row trimmed to the bounding box of its entries, None where it has none.

        Args:
            row (Any): The row.

        Returns:
            Any: The trimmed row.
        """
        if row is None:
            return None
        low, data = row
        filled = np.nonzero(data)
        if filled[0].size == 0:
            return None
        starts = tuple(int(axis.min()) for axis in filled)
        stops = tuple(int(axis.max()) + 1 for axis in filled)
        if starts == (0,) * len(starts) and stops == data.shape:
            return row
        trimmed = data[
            tuple(slice(start, stop) for start, stop in zip(starts, stops, strict=True))
        ].copy()
        return _plus(low, starts), trimmed

    def size(self, row: Any) -> int:
        """Return the number of vectors a row realizes.

        Args:
            row (Any): The row.

        Returns:
            int: Its entries.
        """
        return 0 if row is None else int(np.count_nonzero(row[1]))

    def cells(self, row: Any) -> int:
        """Return what a kept row counts against a bound on kept rows: the cells of its array.

        Args:
            row (Any): The row.

        Returns:
            int: Its cells.
        """
        return 0 if row is None else int(row[1].size)

    def items(self, row: Any) -> Iterator[tuple[Vector, Any]]:
        """Iterate a row's realized vectors with their counts.

        Args:
            row (Any): The row.

        Yields:
            tuple[Vector, Any]: A vector and its count, a whole number or a float.
        """
        if row is None:
            return
        low, data = row
        for index in zip(*np.nonzero(data), strict=True):
            count = data[index]
            yield (
                tuple(
                    start + int(part) for start, part in zip(low, index, strict=True)
                ),
                float(count) if self.name == "floats" else count,
            )

    def from_items(self, items: Iterable[tuple[Vector, Any]]) -> Any:
        """Build a row from vectors and counts.

        Args:
            items (Iterable[tuple[Vector, Any]]): The entries, each vector once.

        Returns:
            Any: The row.
        """
        listed = [(vector, count) for vector, count in items if count]
        if not listed:
            return None
        low = tuple(
            min(vector[position] for vector, _count in listed)
            for position in range(len(self.caps))
        )
        high = tuple(
            max(vector[position] for vector, _count in listed)
            for position in range(len(self.caps))
        )
        data = np.zeros(
            tuple(b - a + 1 for a, b in zip(low, high, strict=True)), dtype=self.dtype
        )
        for vector, count in listed:
            data[
                tuple(part - start for part, start in zip(vector, low, strict=True))
            ] = count
        return low, self._checked(data)

    def at(self, row: Any, vector: Vector) -> Any:
        """Return a row's count at one vector.

        Args:
            row (Any): The row.
            vector (Vector): The vector.

        Returns:
            Any: The count, 0 where the row has none.
        """
        if row is None:
            return 0
        low, data = row
        index = tuple(part - start for part, start in zip(vector, low, strict=True))
        if any(
            part < 0 or part >= size
            for part, size in zip(index, data.shape, strict=True)
        ):
            return 0
        count = data[index]
        return float(count) if self.name == "floats" else count

    def split(
        self, first: Any, rest: Any, total: Vector
    ) -> tuple[Any, Callable[[int], Vector]]:
        """Return the ways to split a total over two rows: per vector of the first row, the product of the two counts.

        One elementwise product of a slice of the first row with the mirrored slice of the other.

        Args:
            first (Any): The row that takes a part.
            rest (Any): The row that takes what is left.
            total (Vector): The vector to split.

        Returns:
            tuple[Any, Callable[[int], Vector]]: The numbers of ways, one per candidate part, and what names
                the part at a place among them.
        """
        nothing: tuple[Any, Callable[[int], Vector]] = ([], lambda _place: total)
        if first is None or rest is None:
            return nothing
        (first_low, first_data), (rest_low, rest_data) = first, rest
        starts = tuple(
            max(a, t - (b + size - 1))
            for a, t, b, size in zip(
                first_low, total, rest_low, rest_data.shape, strict=True
            )
        )
        stops = tuple(
            min(a + size - 1, t - b)
            for a, size, t, b in zip(
                first_low, first_data.shape, total, rest_low, strict=True
            )
        )
        if any(start > stop for start, stop in zip(starts, stops, strict=True)):
            return nothing
        taken = first_data[
            tuple(
                slice(start - a, stop - a + 1)
                for start, stop, a in zip(starts, stops, first_low, strict=True)
            )
        ]
        left = rest_data[
            tuple(
                slice(t - stop - b, t - start - b + 1)
                for start, stop, t, b in zip(
                    starts, stops, total, rest_low, strict=True
                )
            )
        ][(slice(None, None, -1),) * len(total)]
        with np.errstate(over="ignore", invalid="ignore"):
            ways = self._checked(taken * left)
        shape = ways.shape

        def part(place: int) -> Vector:
            return tuple(
                start + int(index)
                for start, index in zip(
                    starts, np.unravel_index(place, shape), strict=True
                )
            )

        flat = ways.reshape(-1)
        return (list(flat) if self.exact else flat), part

    def log_row(self, row: Any) -> Any:
        """Return a row as its lowest corner and the logarithms of its counts, ``-inf`` where it has none.

        Args:
            row (Any): The row.

        Returns:
            Any: None for the empty row, else the corner and an array of 64-bit floats.
        """
        if row is None:
            return None
        low, data = row
        if self.exact:
            logs = np.full(data.shape, -math.inf)
            for index in zip(*np.nonzero(data), strict=True):
                logs[index] = math.log(data[index])
            return low, logs
        with np.errstate(divide="ignore"):
            return low, np.log(data).astype(np.float64)

    def units(self, log_unit_weights: Mapping[Vector, float]) -> Any:
        """Return the log unit weights as an array over the whole box, ``-inf`` where no root vector is realized.

        Args:
            log_unit_weights (Mapping[Vector, float]): ``log pi(a) / N_r(a)`` per realized root vector.

        Returns:
            Any: The array.
        """
        units = np.full(tuple(cap + 1 for cap in self.caps), -math.inf)
        for vector, weight in log_unit_weights.items():
            units[vector] = weight
        return units

    def log_weight(self, log_row: Any, cost: Vector, units: Any) -> float:
        """Return ``log sum_a B(a) pi(a) / N_r(a)`` of a node whose holes split as a row and that costs ``cost`` so far.

        Args:
            log_row (Any): The holes' split row, from :meth:`log_row`.
            cost (Vector): The cost of the partial inhabitant.
            units (Any): The log unit weights, from :meth:`units`.

        Returns:
            float: The log weight, ``-inf`` without a completion inside the box.
        """
        if log_row is None:
            return -math.inf
        low, logs = log_row
        base = _plus(cost, low)
        keep = tuple(
            min(size, cap - start + 1)
            for size, cap, start in zip(logs.shape, self.caps, base, strict=True)
        )
        if min(keep) <= 0:
            return -math.inf
        terms = (
            logs[tuple(slice(0, size) for size in keep)]
            + units[
                tuple(
                    slice(start, start + size)
                    for start, size in zip(base, keep, strict=True)
                )
            ]
        )
        top = float(terms.max())
        if top == -math.inf:
            return -math.inf
        return top + math.log(float(np.exp(terms - top).sum()))


def _backend(name: str, caps: Vector) -> Any:
    """Return the row arithmetic of one way to hold a row.

    Args:
        name (str): One of :data:`BACKENDS`.
        caps (Vector): The caps.

    Returns:
        Any: The rows.

    Raises:
        ValueError: If the name is none of :data:`BACKENDS`, or names array rows without numpy.
    """
    if name == "tuples":
        return _TupleRows(caps)
    if name == "packed":
        return _PackedRows(caps)
    if name in ("arrays", "floats", "long-floats"):
        return _ArrayRows(caps, name)
    msg = f"the rows are held as one of {list(BACKENDS)}, not {name!r}"
    raise ValueError(msg)


# A clause as the fill reads it: its cost, the non-terminals of its holes, and the clause itself.
_Clause = tuple[Vector, tuple[Any, ...], Any]


def _acyclic_row(
    rows: Any,
    head_clauses: Sequence[_Clause],
    held: Mapping[NT, Any],
    tuple_row: Callable[[tuple[NT, ...]], Any],
    caps: Vector,
) -> Any:
    """Return the row of a non-terminal whose holes all have finished rows.

    The clauses that share their cost and their first hole are multiplied once: their tails are summed
    first, and the product distributes over the sum.

    Args:
        rows (Any): The row arithmetic.
        head_clauses (Sequence[_Clause]): The non-terminal's clauses.
        held (Mapping[NT, Any]): The finished rows.
        tuple_row (Callable): The product of the rows of a tuple of holes.
        caps (Vector): The caps.

    Returns:
        Any: The row.
    """
    origin = (0,) * len(caps)
    row = rows.empty()
    grouped: dict[tuple[Vector, NT], dict[tuple[NT, ...], int]] = {}
    for cost, hole_types, _rule in head_clauses:
        if not hole_types:
            row = rows.add(row, rows.from_items([(origin, 1)]), cost)
        elif len(hole_types) == 1:
            row = rows.add(row, held[hole_types[0]], cost)
        else:
            tails = grouped.setdefault((cost, hole_types[0]), {})
            tails[hole_types[1:]] = tails.get(hole_types[1:], 0) + 1
    for (cost, first), tails in grouped.items():
        room = tuple(cap - part for cap, part in zip(caps, cost, strict=True))
        # What a tail of several holes may cost at most: the room less the least the first hole costs. A product
        # of such a tail is multiplied out no further, so no count is computed that no term of the head uses.
        least = rows.least(held[first])
        if least is None:
            continue
        tail_room = tuple(part - low for part, low in zip(room, least, strict=True))
        if min(tail_room) < 0:
            continue
        if len(tails) == 1 and next(iter(tails.values())) == 1:
            tail_sum = tuple_row(next(iter(tails)), tail_room)
        else:
            tail_sum = rows.empty()
            for tail, times in tails.items():
                tail_sum = rows.add(tail_sum, tuple_row(tail, tail_room), origin, times)
        row = rows.add(row, rows.product(held[first], tail_sum, room), cost)
    return rows.finished(row)


def _rooms_under(
    start: NT,
    components: Sequence[Sequence[NT]],
    clauses: Mapping[NT, Sequence[_Clause]],
    caps: Vector,
) -> dict[NT, Vector | None]:
    """Return, per non-terminal, the caps less the least cost of its surroundings in a term of the start.

    Two passes, each coordinate on its own. Children first: the least cost of a term of each
    non-terminal, a lower bound that need not be one term's in every coordinate at once. Then the start
    first: the least cost around a hole of a clause is the least cost around the clause's head, the
    clause's cost and the least costs of the clause's other holes; around a non-terminal, the least over
    every clause that opens it. A component with a cycle is iterated until nothing changes.

    Args:
        start (NT): The non-terminal the terms are rooted at.
        components (Sequence[Sequence[NT]]): The strongly connected components, children first.
        clauses (Mapping[NT, Sequence[_Clause]]): Each non-terminal's clauses.
        caps (Vector): The caps.

    Returns:
        dict[NT, Vector | None]: Per non-terminal the room its row may use; None where no term of the start
            inside the caps passes through it.
    """
    least: dict[NT, Vector | None] = {}
    for component in components:
        for member in component:
            least[member] = None
        changed = True
        while changed:
            changed = False
            for member in component:
                best = least[member]
                for cost, hole_types, _rule in clauses[member]:
                    total: Vector | None = cost
                    for hole in hole_types:
                        part = least.get(hole)
                        total = (
                            None
                            if total is None or part is None
                            else _plus(total, part)
                        )
                    if total is None:
                        continue
                    lower = (
                        total
                        if best is None
                        else tuple(min(a, b) for a, b in zip(best, total, strict=True))
                    )
                    if lower != best:
                        best = lower
                        changed = True
                least[member] = best
    around: dict[NT, Vector] = {start: (0,) * len(caps)}
    for component in reversed(components):
        inside = set(component)
        changed = True
        while changed:
            changed = False
            for member in component:
                if member not in around:
                    continue
                for cost, hole_types, _rule in clauses[member]:
                    parts = [least.get(hole) for hole in hole_types]
                    if any(part is None for part in parts):
                        continue
                    base = _plus(around[member], cost)
                    for position, hole in enumerate(hole_types):
                        total = base
                        for other, part in enumerate(parts):
                            if other != position:
                                total = _plus(total, part)  # type: ignore[arg-type]
                        known = around.get(hole)
                        lower = (
                            total
                            if known is None
                            else tuple(
                                min(a, b) for a, b in zip(known, total, strict=True)
                            )
                        )
                        if lower != known:
                            around[hole] = lower
                            changed = changed or hole in inside
    rooms: dict[NT, Vector | None] = {}
    for component in components:
        for member in component:
            if member not in around or least[member] is None:
                rooms[member] = None
                continue
            room = tuple(
                cap - part for cap, part in zip(caps, around[member], strict=True)
            )
            rooms[member] = room if min(room) >= 0 else None
    return rooms


# What the workers of a fill in several processes read: set before they are forked, so that they see the finished
# rows without a copy, and never sent to them.
_FILL: tuple[Any, Any, Any, Any, Any, Any] | None = None


def _fill_heads(indices: Sequence[int]) -> list[tuple[int, Any]]:
    """Fill the rows of some non-terminals of one level, in a forked worker.

    Args:
        indices (Sequence[int]): The non-terminals, by their place in the program's order.

    Returns:
        list[tuple[int, Any]]: Each with its row.
    """
    rows, nonterminals, clauses, held, caps, rooms = _FILL  # type: ignore[misc]
    tuple_rows: dict[tuple[Any, ...], Any] = {}

    def tuple_row(hole_types: tuple[Any, ...], room: Vector) -> Any:
        if len(hole_types) == 1:
            return held[hole_types[0]]
        key = (hole_types, room)
        if key not in tuple_rows:
            tuple_rows[key] = rows.product(
                held[hole_types[0]], tuple_row(hole_types[1:], room), room
            )
        return tuple_rows[key]

    return [
        (
            index,
            _row_in_its_room(
                rows, nonterminals[index], clauses, held, tuple_row, caps, rooms
            ),
        )
        for index in indices
    ]


def _row_in_its_room(
    rows: Any,
    head: NT,
    clauses: Mapping[NT, Sequence[_Clause]],
    held: Mapping[NT, Any],
    tuple_row: Callable[[tuple[NT, ...]], Any],
    caps: Vector,
    rooms: Mapping[NT, Vector | None] | None,
) -> Any:
    """Return an acyclic non-terminal's row, cut to its room where the table is filled for one start.

    Args:
        rows (Any): The row arithmetic.
        head (NT): The non-terminal.
        clauses (Mapping[NT, Sequence[_Clause]]): Each non-terminal's clauses.
        held (Mapping[NT, Any]): The finished rows.
        tuple_row (Callable): The product of the rows of a tuple of holes.
        caps (Vector): The caps.
        rooms (Mapping[NT, Vector | None] | None): Per non-terminal its room; None fills every row to the caps.

    Returns:
        Any: The row.
    """
    if rooms is None:
        return _acyclic_row(rows, clauses[head], held, tuple_row, caps)
    room = rooms[head]
    if room is None:
        return rows.finished(rows.empty())
    return rows.finished(
        rows.cut(_acyclic_row(rows, clauses[head], held, tuple_row, room), room)
    )


def _pairs_of(
    rows: Any,
    heads: Sequence[NT],
    clauses: Mapping[NT, Sequence[_Clause]],
    held: Mapping[NT, Any],
) -> int:
    """Return how many pairs of cells the products of some non-terminals' clauses multiply, at most.

    Args:
        rows (Any): The row arithmetic.
        heads (Sequence[NT]): The non-terminals of one level.
        clauses (Mapping[NT, Sequence[_Clause]]): Each non-terminal's clauses.
        held (Mapping[NT, Any]): The finished rows.

    Returns:
        int: The cells of the first hole's row times the cells of the second's, summed over the clauses of two
            holes or more.
    """
    pairs = 0
    for head in heads:
        for _cost, hole_types, _rule in clauses[head]:
            if len(hole_types) > 1:
                pairs += rows.cells(held[hole_types[0]]) * rows.cells(
                    held[hole_types[1]]
                )
    return pairs


def _one_thread() -> None:
    """Keep a forked worker's linear algebra to one thread: the workers are the parallelism."""
    try:
        import threadpoolctl
    except (
        ImportError
    ):  # pragma: no cover - without it the library's own setting stands
        return
    threadpoolctl.threadpool_limits(1)


def _cyclic_rows(
    members: Sequence[NT],
    clauses: Mapping[NT, Sequence[_Clause]],
    rows: dict[NT, dict[Vector, Any]],
    caps: Vector,
    zero: set[NT],
    scalar_clauses: Mapping[NT, Sequence[tuple[int, tuple[Any, ...], Any]]],
) -> None:
    """Fill the rows of a cyclic component vector by vector, in the lexicographic order.

    The lexicographic order extends the componentwise one: a clause of positive cost reads its holes at
    vectors that come before the one it fills, and a clause of cost zero reads a hole at that vector
    only where the others can be filled at cost zero, from members the order puts first.

    Args:
        members (Sequence[NT]): The component.
        clauses (Mapping[NT, Sequence[_Clause]]): Each non-terminal's clauses.
        rows (dict[NT, dict[Vector, Any]]): The rows as dictionaries, finished outside the component;
            filled here for its members.
        caps (Vector): The caps.
        zero (set[NT]): The non-terminals that have a term of cost zero.
        scalar_clauses (Mapping): The clauses with the sum of each cost's coordinates as its cost, which
            is zero exactly for the zero vector: what orders the members.
    """
    order = _zero_cost_order(members, scalar_clauses, zero)
    for nonterminal in members:
        rows[nonterminal] = {}
    splits: dict[tuple[tuple[NT, ...], Vector], Any] = {}

    def split(hole_types: tuple[NT, ...], total: Vector) -> Any:
        """Return the number of ways to fill the holes at exactly the total cost.

        Args:
            hole_types (tuple[NT, ...]): The non-terminals of the holes.
            total (Vector): The cost to distribute.

        Returns:
            Any: The count.
        """
        if not hole_types:
            return 1 if not any(total) else 0
        first_row = rows.get(hole_types[0], {})
        if len(hole_types) == 1:
            return first_row.get(total, 0)
        key = (hole_types, total)
        known = splits.get(key)
        if known is not None:
            return known
        rest = hole_types[1:]
        value = 0
        for cost, count in list(first_row.items()):
            if _within(cost, total):
                value += count * split(
                    rest, tuple(a - b for a, b in zip(total, cost, strict=True))
                )
        splits[key] = value
        return value

    for level in itertools.product(*(range(cap + 1) for cap in caps)):
        for nonterminal in order:
            value = 0
            for cost, hole_types, _rule in clauses[nonterminal]:
                if _within(cost, level):
                    value += split(
                        hole_types,
                        tuple(a - b for a, b in zip(level, cost, strict=True)),
                    )
            if value:
                rows[nonterminal][level] = value


def _number(ways: Any) -> Any:
    """Return how many ways a list or array of ways holds together.

    Args:
        ways (Any): Whole numbers in a list, or floating-point numbers in a list or an array.

    Returns:
        Any: Their sum, a whole number where they are whole numbers.
    """
    if isinstance(ways, list):
        if all(type(count) is int for count in ways):
            return sum(ways)
        if all(isinstance(count, float) for count in ways):
            return math.fsum(ways)
        ways = np.asarray(ways, dtype=np.longdouble)
    return ways.sum()


def _log(count: Any) -> float:
    """Return the logarithm of a count, whichever way it is held.

    Args:
        count (Any): A whole number of any length, a float, or a numpy floating-point number, whose
            logarithm fits a float even where the number itself does not.

    Returns:
        float: Its natural logarithm.
    """
    return math.log(count) if isinstance(count, (int, float)) else float(np.log(count))


def _pick(ways: Any, rng: random.Random) -> int:
    """Draw a place among ways, each in proportion to its number.

    Whole numbers are drawn from exactly, by one whole random number below their sum. Floating-point
    numbers are drawn from by one random float against their running sum.

    Args:
        ways (Any): Whole numbers in a list, or floating-point numbers in a list or an array; their sum positive.
        rng (random.Random): The source of randomness.

    Returns:
        int: The place drawn.
    """
    if isinstance(ways, list) and all(type(count) is int for count in ways):
        point = rng.randrange(sum(ways))
        for place, count in enumerate(ways):
            point -= count
            if point < 0:
                return place
    if isinstance(ways, list) and all(isinstance(count, float) for count in ways):
        point = rng.random() * math.fsum(ways)
        running = 0.0
        last = 0
        for place, count in enumerate(ways):
            if count > 0:
                running += count
                last = place
                if point < running:
                    return place
        return last
    if isinstance(ways, list):
        # counts of the long floats, which no 64-bit float need hold
        ways = np.asarray(ways, dtype=np.longdouble)
    running = np.cumsum(ways)
    place = int(np.searchsorted(running, rng.random() * running[-1], side="right"))
    if place >= len(ways) or ways[place] <= 0:
        place = int(np.flatnonzero(ways)[-1])
    return place


class VectorCostTable(Generic[NT]):
    """``N_A(a)``: the branches rooted at a non-terminal whose term costs exactly the vector ``a``, inside the caps.

    Attributes:
        space (SolutionSpace[NT, Any, Any]): The program the table was filled for.
        algebra (AdditiveCostAlgebra[Any]): The algebra the table was filled under.
        caps (Vector): The largest value of each coordinate the table counts.
        backend (str): How the rows are held, one of :data:`BACKENDS`.
        exact (bool): Whether the counts are whole numbers; floating-point counts otherwise.
        row_cache_entries (int | None): The cells the split rows this table keeps may hold together; None
            reads :data:`cosy.search.cost_tables.ROW_CACHE_ENTRIES` when a row is kept.
        start (NT | None): The non-terminal whose terms the rows were cut for, or None where every row is
            filled to the caps.
    """

    def __init__(
        self,
        space: SolutionSpace[NT, Any, Any],
        algebra: AdditiveCostAlgebra[Any],
        caps: Vector,
        rows: Any,
        held: Mapping[NT, Any],
        row_cache_entries: int | None = None,
        start: NT | None = None,
    ) -> None:
        """Keep a filled table.

        Args:
            space (SolutionSpace[NT, Any, Any]): The program.
            algebra (AdditiveCostAlgebra[Any]): The algebra.
            caps (Vector): The caps.
            rows (Any): The row arithmetic the table was filled with.
            held (Mapping[NT, Any]): Per non-terminal its row, as that arithmetic holds it.
            row_cache_entries (int | None): The bound on kept split rows. (Default value = None)
            start (NT | None): The start the rows were cut for; None for rows up to the caps. (Default value = None)
        """
        self.start = start
        self.space = space
        self.algebra = algebra
        self.caps = caps
        self.rows = rows
        self.held = held
        self.row_cache_entries = row_cache_entries
        self._split_rows: OrderedDict[tuple[NT, ...], Any] = OrderedDict()
        self._split_cells = 0

    @property
    def backend(self) -> str:
        """Return how the rows are held.

        Returns:
            str: One of :data:`BACKENDS`.
        """
        return self.rows.name

    @property
    def exact(self) -> bool:
        """Return whether the counts are whole numbers.

        Returns:
            bool: False for floating-point counts.
        """
        return self.rows.exact

    def row(self, nonterminal: NT) -> dict[Vector, Any]:
        """Return a non-terminal's row as a dictionary from vector to count.

        Args:
            nonterminal (NT): The non-terminal.

        Returns:
            dict[Vector, Any]: Its realized vectors inside the caps with their counts; empty for a
                non-terminal without a term inside them or one the program never mentions.
        """
        if nonterminal not in self.held:
            return {}
        return dict(self.rows.items(self.held[nonterminal]))

    def of(self, nonterminal: NT, cost: Vector) -> Any:
        """Return ``N_A(a)``.

        Args:
            nonterminal (NT): The non-terminal ``A``.
            cost (Vector): The cost vector ``a``.

        Returns:
            Any: The number of branches, 0 outside the table.
        """
        return self.row(nonterminal).get(tuple(cost), 0)

    def widest_row(self) -> int:
        """Return the number of vectors the widest row realizes.

        Returns:
            int: The largest number of entries of a row.
        """
        return max((self.rows.size(row) for row in self.held.values()), default=0)

    def split_row(self, nonterminals: Sequence[NT]) -> Any:
        """Return the ways to fill a tuple of holes per total cost vector, as the table's arithmetic holds a row.

        The row of one hole is the table's own. The rows of two or more holes are kept within a bound on
        their cells, the least recently used evicted first, and a tuple is built from the longest suffix
        still kept.

        Args:
            nonterminals (Sequence[NT]): The non-terminals of the holes.

        Returns:
            Any: The split row; the row of the zero vector alone on an empty tuple.
        """
        hole_types = tuple(nonterminals)
        rows = self.rows
        if not hole_types:
            return rows.from_items([((0,) * len(self.caps), 1)])
        if len(hole_types) == 1:
            return self.held.get(hole_types[0], rows.empty())
        cache = self._split_rows
        if hole_types in cache:
            cache.move_to_end(hole_types)
            return cache[hole_types]
        start = next(
            (
                position
                for position in range(1, len(hole_types))
                if hole_types[position:] in cache
            ),
            len(hole_types) - 1,
        )
        suffix = hole_types[start:]
        if suffix in cache:
            cache.move_to_end(suffix)
            row = cache[suffix]
        else:
            row = self.held.get(suffix[0], rows.empty())
        for position in range(start - 1, -1, -1):
            suffix = hole_types[position:]
            row = rows.product(self.held.get(suffix[0], rows.empty()), row)
            self._keep(suffix, row)
        return row

    def _keep(self, key: tuple[NT, ...], row: Any) -> None:
        """Keep a split row as the most recently used, and evict the least recently used past the bound.

        Args:
            key (tuple[NT, ...]): The tuple of holes.
            row (Any): Its split row.
        """
        bound = (
            ROW_CACHE_ENTRIES
            if self.row_cache_entries is None
            else self.row_cache_entries
        )
        cells = self.rows.cells(row)
        if cells > bound:
            return
        cache = self._split_rows
        if key in cache:
            self._split_cells -= self.rows.cells(cache.pop(key))
        cache[key] = row
        self._split_cells += cells
        while self._split_cells > bound and cache:
            _, evicted = cache.popitem(last=False)
            self._split_cells -= self.rows.cells(evicted)


def vector_cost_table(
    space: SolutionSpace[NT, T, G],
    algebra: AdditiveCostAlgebra[Any],
    caps: Sequence[int],
    *,
    backend: str = "packed",
    check: bool = True,
    row_cache_entries: int | None = None,
    workers: int = 1,
    start: NT | None = None,
) -> VectorCostTable[NT]:
    """Fill ``N_A(a)`` for every non-terminal of a program and every cost vector inside the caps.

    Args:
        space (SolutionSpace[NT, T, G]): The synthesized program.
        algebra (AdditiveCostAlgebra[Any]): The additive cost algebra; its costs are tuples of whole
            numbers, one coordinate per cap.
        caps (Sequence[int]): The largest value counted, per coordinate.
        backend (str): How the rows are held, one of :data:`BACKENDS`. (Default value = "packed")
        check (bool): Whether to decide the decomposition hypothesis first. (Default value = True)
        row_cache_entries (int | None): The bound on the cells of the split rows the table keeps.
            (Default value = None)
        workers (int): How many processes fill the rows of one level side by side; 1 fills in this
            process. More need a platform that forks. (Default value = 1)
        start (NT | None): The non-terminal the table is filled for: every row is cut to what a term of
            this start inside the caps can use, and the table then serves queries from this start
            alone. None fills every row to the caps, for any query over the program. (Default value = None)

    Returns:
        VectorCostTable[NT]: The filled table.

    Raises:
        ValueError: If the caps are not nonnegative whole numbers; under ``check``, if a predicate of
            the program reads a hole; if a clause's cost is not a tuple of whole numbers of the caps'
            length; if clauses of the zero vector close a loop that pumps without paying; or if the
            rows named need numpy and it is not installed.
        OverflowError: If a floating-point count passes its range.
    """
    global _FILL
    caps = _whole_caps(caps)
    arity = len(caps)
    rows = _backend(backend, caps)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        msg = f"the workers are a number of processes, at least 1, not {workers!r}"
        raise ValueError(msg)
    if check:
        decomposable_or_raise(space)

    nonterminals = list(space.nonterminals())
    known = set(nonterminals)
    clauses: dict[NT, list[_Clause]] = {}
    for nonterminal in nonterminals:
        kept: list[_Clause] = []
        for rule in space.get(nonterminal) or ():
            if not _admitted(rule):
                continue
            cost = _rule_vector(rule, algebra, arity)
            hole_types = tuple(
                argument.origin
                for argument in rule.arguments
                if isinstance(argument, NonTerminalArgument)
            )
            if not _within(cost, caps) or any(hole not in known for hole in hole_types):
                continue
            kept.append((cost, hole_types, rule))
        clauses[nonterminal] = kept

    successors = {
        nonterminal: list(
            dict.fromkeys(
                hole
                for _cost, hole_types, _rule in clauses[nonterminal]
                for hole in hole_types
            )
        )
        for nonterminal in nonterminals
    }
    held: dict[NT, Any] = {}
    tuple_rows: dict[tuple[tuple[NT, ...], Vector], Any] = {}

    def tuple_row(hole_types: tuple[NT, ...], room: Vector) -> Any:
        """Return the product of the finished rows of a tuple of holes inside a room, kept once computed.

        Args:
            hole_types (tuple[NT, ...]): The non-terminals of the holes, at least one.
            room (Vector): The box a product of several rows is cut at; one hole's row is handed back as it is.

        Returns:
            Any: The product.
        """
        if len(hole_types) == 1:
            return held[hole_types[0]]
        key = (hole_types, room)
        if key not in tuple_rows:
            tuple_rows[key] = rows.product(
                held[hole_types[0]], tuple_row(hole_types[1:], room), room
            )
        return tuple_rows[key]

    # A component's level: one more than the highest level a clause of it reads outside itself. The components
    # arrive children first, and no row of a level reads a row of its own level.
    components = _components(nonterminals, successors)
    rooms = None if start is None else _rooms_under(start, components, clauses, caps)
    level_of: dict[NT, int] = {}
    levels: dict[int, list[list[NT]]] = {}
    for component in components:
        inside = set(component)
        level = 1 + max(
            (
                level_of[hole]
                for member in component
                for hole in successors[member]
                if hole not in inside
            ),
            default=0,
        )
        for member in component:
            level_of[member] = level
        levels.setdefault(level, []).append(component)

    place = {nonterminal: index for index, nonterminal in enumerate(nonterminals)}
    scalar_clauses: dict[NT, list[tuple[int, tuple[Any, ...], Any]]] | None = None
    zero: set[NT] | None = None
    for level in sorted(levels):
        acyclic = [
            c[0] for c in levels[level] if len(c) == 1 and c[0] not in successors[c[0]]
        ]
        cyclic = [
            c
            for c in levels[level]
            if not (len(c) == 1 and c[0] not in successors[c[0]])
        ]
        if (
            workers > 1
            and len(acyclic) > 1
            and _pairs_of(rows, acyclic, clauses, held) >= WORKERS_FROM_PAIRS
        ):
            _FILL = (rows, nonterminals, clauses, held, caps, rooms)
            share = max(1, len(acyclic) // (workers * 8))
            chunks = [
                [place[head] for head in acyclic[at : at + share]]
                for at in range(0, len(acyclic), share)
            ]
            try:
                with multiprocessing.get_context("fork").Pool(
                    min(workers, len(chunks)), initializer=_one_thread
                ) as pool:
                    for filled in pool.imap_unordered(_fill_heads, chunks):
                        for index, row in filled:
                            held[nonterminals[index]] = row
            finally:
                _FILL = None
        else:
            for head in acyclic:
                held[head] = _row_in_its_room(
                    rows, head, clauses, held, tuple_row, caps, rooms
                )
        for component in cyclic:
            if scalar_clauses is None:
                scalar_clauses = {
                    nonterminal: [
                        (sum(cost), hole_types, rule)
                        for cost, hole_types, rule in head_clauses
                    ]
                    for nonterminal, head_clauses in clauses.items()
                }
                zero = _zero_realizable(scalar_clauses)
            as_dicts: dict[NT, dict[Vector, Any]] = {}
            inside = set(component)
            for member in component:
                for _cost, hole_types, _rule in clauses[member]:
                    for hole in hole_types:
                        if hole not in inside and hole not in as_dicts:
                            as_dicts[hole] = dict(rows.items(held[hole]))
            _cyclic_rows(component, clauses, as_dicts, caps, zero, scalar_clauses)
            for member in component:
                row = rows.from_items(as_dicts[member].items())
                if rooms is not None:
                    # Filled to the caps from rows cut to their rooms, a member's row is right inside its own room
                    # and too small beyond it: beyond it, it is cut like every other row.
                    room = rooms[member]
                    row = rows.empty() if room is None else rows.cut(row, room)
                held[member] = rows.finished(row)

    # The rows are kept in the program's order of non-terminals, whatever order the levels filled them in.
    held = {nonterminal: held[nonterminal] for nonterminal in nonterminals}
    return VectorCostTable(
        space, algebra, caps, rows, MappingProxyType(held), row_cache_entries, start
    )


@dataclass(frozen=True)
class WeightedVectorCostTable(Generic[NT, T, G]):
    """Random search weighted from a vector cost table: a prescribed distribution on a vector of additive costs.

    :class:`~cosy.search.cost_tables.WeightedCostTable` with a cost vector in the place of the cost: a
    node's branch counts depend on it only through the cost vector of its partial inhabitant and the
    multiset of its holes, and the weight per inhabitant, the Gumbel keys and the search are unchanged.

    Attributes:
        query (ResolutionQuery[NT, T, G]): The query being sampled from.
        algebra (AdditiveCostAlgebra[Any]): The algebra the table was filled under.
        caps (Vector): The largest cost vector a streamed term may have, per coordinate.
        table (VectorCostTable[NT]): ``N_A(a)`` over the program.
        root_counts (Mapping[Vector, Any]): ``N_r(a)``, summed over the query's initial nodes.
        unit_weights (Mapping[Vector, float]): ``pi(a) / N_r(a)`` per realized cost vector.
        log_unit_weights (Mapping[Vector, float]): The same in log space, and what the search uses.
        subgoal_selection (Callable | None): The computation rule; None selects the engine's
            deepest-first rule. It must select an open hole.
    """

    query: ResolutionQuery[NT, T, G]
    algebra: AdditiveCostAlgebra[Any]
    caps: Vector
    table: VectorCostTable[NT]
    root_counts: Mapping[Vector, Any]
    unit_weights: Mapping[Vector, float]
    log_unit_weights: Mapping[Vector, float]
    subgoal_selection: (
        Callable[[Goal[NT, T, G]], tuple[Path, NonTerminalArgument[NT]]] | None
    ) = None

    def _cache(self, name: str) -> Any:
        """Return one of the derived caches over this frozen construction, created on first use.

        Args:
            name (str): The cache's attribute name.

        Returns:
            Any: The cache.
        """
        cache = self.__dict__.get(name)
        if cache is None:
            cache = OrderedDict() if name == "_log_rows" else {}
            object.__setattr__(self, name, cache)
        return cache

    def _canonical(self, hole_types: Iterable[NT]) -> tuple[NT, ...]:
        """Return hole types in a canonical order, so that equal multisets give equal tuples.

        Args:
            hole_types (Iterable[NT]): The non-terminals of a node's holes.

        Returns:
            tuple[NT, ...]: The same, sorted.
        """
        rank = self._cache("_rank_cache")
        if not rank:
            rank.update(
                {
                    nonterminal: index
                    for index, nonterminal in enumerate(self.table.held)
                }
            )
        return tuple(sorted(hole_types, key=lambda nt: (rank.get(nt, -1), id(nt))))

    def rule_cost_of(self, rule: RHSRule[NT, T, G]) -> Vector:
        """Return the cost vector a clause adds, computed once per clause.

        Args:
            rule (RHSRule[NT, T, G]): The clause.

        Returns:
            Vector: Its cost.
        """
        costs = self._cache("_rule_costs")
        cost = costs.get(id(rule))
        if cost is None:
            cost = _rule_vector(rule, self.algebra, len(self.caps))
            costs[id(rule)] = cost
        return cost

    def _log_row(self, hole_types: tuple[NT, ...]) -> Any:
        """Return a tuple of holes' split row as the logarithms of its counts, kept within the table's bound.

        Args:
            hole_types (tuple[NT, ...]): The holes, in canonical order, at least one.

        Returns:
            Any: The row, as the table's arithmetic reads it in :meth:`log_weight_of_holes`.
        """
        cache = self._cache("_log_rows")
        if hole_types in cache:
            cache.move_to_end(hole_types)
            return cache[hole_types]
        rows = self.table.rows
        exact_row = self.table.split_row(hole_types)
        log_row = rows.log_row(exact_row)
        bound = (
            ROW_CACHE_ENTRIES
            if self.table.row_cache_entries is None
            else self.table.row_cache_entries
        )
        cells = rows.cells(exact_row)
        if cells <= bound:
            held = self.__dict__.get("_log_cells", 0) + cells
            cache[hole_types] = (log_row, cells)
            while held > bound and len(cache) > 1:
                _, (_evicted, evicted_cells) = cache.popitem(last=False)
                held -= evicted_cells
            object.__setattr__(self, "_log_cells", held)
            return cache[hole_types]
        return (log_row, cells)

    def log_weight_of_holes(self, hole_types: tuple[NT, ...], cost: Vector) -> float:
        """Return a node's ``log w`` from the multiset of its holes and its cost so far.

        Args:
            hole_types (tuple[NT, ...]): The node's holes, in canonical order; empty on a success node.
            cost (Vector): The cost vector of its partial inhabitant.

        Returns:
            float: ``log sum_a B_n(a) pi(a) / N_r(a)``, ``-inf`` without a completion inside the caps.
        """
        weights = self._cache("_weight_cache")
        key = (hole_types, cost)
        known = weights.get(key)
        if known is not None:
            return known
        if not hole_types:
            weight = self.log_unit_weights.get(cost, -math.inf)
        else:
            units = self.__dict__.get("_units")
            if units is None:
                units = self.table.rows.units(self.log_unit_weights)
                object.__setattr__(self, "_units", units)
            weight = self.table.rows.log_weight(
                self._log_row(hole_types)[0], cost, units
            )
        weights[key] = weight
        return weight

    def expansion(
        self,
    ) -> tuple[
        Any, float, Callable[[Any], tuple[Tree[T] | None, Sequence[tuple[Any, float]]]]
    ]:
        """Return the search tree this construction's random search walks: its root, the root's log weight, the expansion.

        Returns:
            tuple: The root node, its log weight (``-inf`` without a term), and the expansion.
        """
        select = (
            deepest_first_subgoal
            if self.subgoal_selection is None
            else self.subgoal_selection
        )
        space = self.query.solution_space
        caps = self.caps

        def expand(node: Any) -> tuple[Tree[T] | None, Sequence[tuple[Any, float]]]:
            """Expand one node on demand, and weigh its children from the table without building them.

            Args:
                node (Any): The goal (None at the root or while unbuilt), the cost vector of its partial
                    inhabitant, and, while unbuilt, the parent, position and clause that build it.

            Returns:
                tuple: The inhabitant (None on an inner node) and the retained children with their
                    ``log w``, in clause order.

            Raises:
                ValueError: If the computation rule selects a position that is not an open hole.
            """
            goal, cost, pending = node
            if pending is not None:
                goal = _built(pending)
            if goal is not None and goal.success:
                return goal.grounded[()][1], ()
            kept: list[tuple[Any, float]] = []
            if goal is None:
                for child, child_cost in _initial_vector_nodes(
                    self.query, self.algebra, len(caps)
                ):
                    if not _within(child_cost, caps):
                        continue
                    log_weight = self.log_weight_of_holes(
                        () if child.success else self._canonical(holes(child).values()),
                        child_cost,
                    )
                    if log_weight > -math.inf:
                        kept.append(((child, child_cost, None), log_weight))
                return None, kept
            position, argument = select(goal)
            open_holes = holes(goal)
            if position not in open_holes:
                msg = (
                    f"the computation rule selected position {position}, which is not an open hole: a table "
                    "weighs a node by its open holes, so the rule must select one, as deepest_first_subgoal does"
                )
                raise ValueError(msg)
            others = [
                hole_type
                for hole_position, hole_type in open_holes.items()
                if hole_position != position
            ]
            for rule in space.get(argument.origin) or ():
                if not _admitted(rule):
                    continue
                child_cost = _plus(cost, self.rule_cost_of(rule))
                if not _within(child_cost, caps):
                    continue
                opened = [
                    arg.origin
                    for arg in rule.arguments
                    if isinstance(arg, NonTerminalArgument)
                ]
                log_weight = self.log_weight_of_holes(
                    self._canonical(others + opened), child_cost
                )
                if log_weight > -math.inf:
                    kept.append(
                        ((None, child_cost, (goal, position, rule)), log_weight)
                    )
            return None, kept

        root_weight = log_sum_exp(
            [
                _log(count) + self.log_unit_weights[vector]
                for vector, count in self.root_counts.items()
                if vector in self.log_unit_weights
            ]
        )
        return (None, (0,) * len(caps), None), root_weight, expand

    def _ways(self, hole_types: tuple[NT, ...], total: Vector) -> Any:
        """Return the number of ways to fill a tuple of holes at exactly a total cost vector.

        One coefficient of the holes' split row, read without multiplying the row out: the count of one
        hole's row, or one pass over the first hole's row against the row of the others.

        Args:
            hole_types (tuple[NT, ...]): The non-terminals of the holes.
            total (Vector): The cost vector to distribute.

        Returns:
            Any: The number of ways.
        """
        if not hole_types:
            return 0 if any(total) else 1
        rows, held = self.table.rows, self.table.held
        first = held.get(hole_types[0], rows.empty())
        if len(hole_types) == 1:
            return rows.at(first, total)
        ways, _part = rows.split(first, self.table.split_row(hole_types[1:]), total)
        return _number(ways) if len(ways) else 0

    def _split_over(
        self, hole_types: tuple[NT, ...], total: Vector, rng: random.Random
    ) -> list[Vector]:
        """Draw how a total cost vector is split over a tuple of holes, each split in proportion to its fillings.

        Args:
            hole_types (tuple[NT, ...]): The non-terminals of the holes.
            total (Vector): The cost vector to distribute; the holes can be filled at it.
            rng (random.Random): The source of randomness.

        Returns:
            list[Vector]: One cost vector per hole, summing to the total.
        """
        if not hole_types:
            return []
        rows, held = self.table.rows, self.table.held
        parts: list[Vector] = []
        left = total
        for position in range(len(hole_types) - 1):
            first = held.get(hole_types[position], rows.empty())
            ways, part_at = rows.split(
                first, self.table.split_row(hole_types[position + 1 :]), left
            )
            part = part_at(_pick(ways, rng))
            parts.append(part)
            left = tuple(a - b for a, b in zip(left, part, strict=True))
        parts.append(left)
        return parts

    def sample(self, rng: random.Random) -> Tree[T]:
        """Draw ONE term from the distribution, independently of every other call: the recursive method.

        The cost vector is drawn first, from ``pi`` over the realized vectors. Then the term is built from
        the root down: at a hole that must cost a vector ``a``, a clause is drawn in proportion to the
        number of terms it roots at ``a``, and ``a`` less the clause's cost is split over the clause's
        holes in proportion to the fillings of each split. Every term of the drawn vector is as likely as
        every other, so a term has the probability ``pi(a) / N_r(a)`` the keyed stream gives it. The
        stream never repeats a term and this may; it reads single coefficients where the stream
        multiplies split rows out.

        Args:
            rng (random.Random): The source of randomness.

        Returns:
            Tree[T]: The term drawn.

        Raises:
            ValueError: If the query has no term inside the caps; if the computation rule selects a
                position that is not an open hole; or if the engine refuses a clause the table counted.
        """
        if not self.root_counts:
            msg = "the query has no term inside the caps, so there is nothing to draw"
            raise ValueError(msg)
        select = (
            deepest_first_subgoal
            if self.subgoal_selection is None
            else self.subgoal_selection
        )
        space, caps = self.query.solution_space, self.caps
        drawn = self._cache("_targets")
        if not drawn:
            drawn["vectors"] = sorted(self.root_counts)
            drawn["masses"] = [
                math.exp(self.log_unit_weights[vector] + _log(self.root_counts[vector]))
                for vector in drawn["vectors"]
            ]
        target = drawn["vectors"][_pick(drawn["masses"], rng)]

        starts: list[tuple[Goal[NT, T, G], list[Path], Vector]] = []
        ways: list[Any] = []
        for goal, cost in _initial_vector_nodes(self.query, self.algebra, len(caps)):
            if not _within(cost, target):
                continue
            left = tuple(a - b for a, b in zip(target, cost, strict=True))
            open_holes = holes(goal)
            positions = sorted(open_holes)
            count = self._ways(
                tuple(open_holes[position] for position in positions), left
            )
            if count:
                starts.append((goal, positions, left))
                ways.append(count)
        goal, positions, left = starts[_pick(ways, rng)]
        open_holes = holes(goal)
        budgets = dict(
            zip(
                positions,
                self._split_over(
                    tuple(open_holes[position] for position in positions), left, rng
                ),
                strict=True,
            )
        )
        while not goal.success:
            position, argument = select(goal)
            if position not in budgets:
                msg = (
                    f"the computation rule selected position {position}, which is not an open hole: a table "
                    "weighs a node by its open holes, so the rule must select one, as deepest_first_subgoal does"
                )
                raise ValueError(msg)
            budget = budgets.pop(position)
            clauses: list[tuple[RHSRule[NT, T, G], Vector]] = []
            ways = []
            for rule in space.get(argument.origin) or ():
                if not _admitted(rule):
                    continue
                cost = self.rule_cost_of(rule)
                if not _within(cost, budget):
                    continue
                left = tuple(a - b for a, b in zip(budget, cost, strict=True))
                opened = tuple(
                    arg.origin
                    for arg in rule.arguments
                    if isinstance(arg, NonTerminalArgument)
                )
                count = self._ways(opened, left)
                if count:
                    clauses.append((rule, left))
                    ways.append(count)
            if not clauses:
                msg = f"the table counts a term of cost {budget} at {argument.origin}, but no clause roots one"
                raise ValueError(msg)
            rule, left = clauses[_pick(ways, rng)]
            child = goal.update(rule, position)
            if child is None:
                msg = (
                    f"the engine refused a clause the table had counted ({_named(rule.terminal)} at {position}); "
                    "the table and the engine disagree about which clauses apply"
                )
                raise ValueError(msg)
            open_holes = holes(child)
            fresh = sorted(place for place in open_holes if place not in budgets)
            budgets.update(
                zip(
                    fresh,
                    self._split_over(
                        tuple(open_holes[place] for place in fresh), left, rng
                    ),
                    strict=True,
                )
            )
            goal = child
        return goal.grounded[()][1]

    def log_target_of(self, term: Tree[T]) -> float:
        """Return the log of the weight random search gives one of the query's terms: ``pi(c) / N_r(c)`` for its cost.

        Args:
            term (Tree[T]): A term of the query.

        Returns:
            float: The log unit weight of the term's cost vector; ``-inf`` for one the table holds no weight for.
        """
        return self.log_unit_weights.get(
            _term_vector(term, self.algebra, len(self.caps)), -math.inf
        )

    def keyed_stream(self, rng: random.Random) -> Iterator[tuple[float, Tree[T]]]:
        """Draw one stream, keeping the key each inhabitant was streamed under.

        Args:
            rng (random.Random): The source of randomness.

        Yields:
            tuple[float, Tree[T]]: The key and the inhabitant, in decreasing key order.
        """
        yield from keyed_stream(*self.expansion(), rng)

    def stream(self, rng: random.Random) -> Iterator[Tree[T]]:
        """Draw one stream from this weighted table.

        Args:
            rng (random.Random): The source of randomness.

        Yields:
            Tree[T]: The inhabitants inside the caps, in decreasing key order.
        """
        for _, inhabitant in self.keyed_stream(rng):
            yield inhabitant


def _initial_vector_nodes(
    query: ResolutionQuery[NT, T, G], algebra: AdditiveCostAlgebra[Any], arity: int
) -> list[tuple[Goal[NT, T, G], Vector]]:
    """Return the children of the query's root with the cost vectors of their partial inhabitants.

    Args:
        query (ResolutionQuery[NT, T, G]): The query.
        algebra (AdditiveCostAlgebra[Any]): The algebra.
        arity (int): The number of coordinates.

    Returns:
        list[tuple[Goal[NT, T, G], Vector]]: The initial goals with their costs.
    """
    space = query.solution_space
    tree, pos = query.tree, query.pos
    if tree is not None and pos is not None:
        goals = space.goal_from_tree(query.start, tree, pos)
        return [
            (goal, _term_vector(partial_inhabitant(goal), algebra, arity))
            for goal in goals
        ]
    initial: list[tuple[Goal[NT, T, G], Vector]] = []
    for rule in space.get(query.start) or ():
        goal = Goal.from_rhs_rule(rule)
        if goal is not None:
            initial.append((goal, _rule_vector(rule, algebra, arity)))
    return initial


def _spread_over(
    distribution: Callable[[Vector], float],
    counts: Mapping[Vector, Any],
    *,
    exact: bool,
) -> tuple[dict[Vector, float], dict[Vector, float]]:
    """Spread a distribution over the realized cost vectors and return the unit weights and their logarithms.

    Whole-number counts go through :func:`cosy.search.sampling._spread`, as the scalar table's do. That
    function reads a count's bit length, which a floating-point count has not, so those are spread here
    by the same normalization.

    Args:
        distribution (Callable[[Vector], float]): ``pi``, evaluated on each realized cost vector.
        counts (Mapping[Vector, Any]): ``N_r``, the root's branch counts.
        exact (bool): Whether the counts are whole numbers.

    Returns:
        tuple[dict[Vector, float], dict[Vector, float]]: The unit weights and their logarithms.

    Raises:
        ValueError: If ``distribution`` is not positive and finite on some realized cost vector.
    """
    if exact or not counts:
        return _spread(distribution, counts)
    probabilities: dict[Vector, float] = {}
    for value in counts:
        probability = distribution(value)
        if probability <= 0.0 or not math.isfinite(probability):
            msg = f"the distribution must be positive on every realized cost value, but gives {probability} at {value!r}"
            raise ValueError(msg)
        probabilities[value] = probability
    log_total = math.log(math.fsum(probabilities.values()))
    log_unit_weights = {
        value: math.log(probability) - log_total - _log(counts[value])
        for value, probability in probabilities.items()
    }
    return {
        value: math.exp(weight) for value, weight in log_unit_weights.items()
    }, log_unit_weights


def weighted_vector_cost_table(
    query: ResolutionQuery[NT, T, G],
    algebra: AdditiveCostAlgebra[Any],
    distribution: Callable[[Vector], float],
    caps: Sequence[int],
    *,
    backend: str = "packed",
    subgoal_selection: Callable[[Goal[NT, T, G]], tuple[Path, NonTerminalArgument[NT]]]
    | None = None,
    table: VectorCostTable[NT] | None = None,
    row_cache_entries: int | None = None,
) -> WeightedVectorCostTable[NT, T, G]:
    """Build random search under a vector of additive costs and a prescribed distribution on the vectors.

    Args:
        query (ResolutionQuery[NT, T, G]): The query to sample from, generator or partial-term.
        algebra (AdditiveCostAlgebra[Any]): The additive cost algebra, with tuples of whole numbers as costs.
        distribution (Callable[[Vector], float]): ``pi``, evaluated on each cost vector the query
            realizes inside the caps. It need not be normalized, but it must be positive on every one.
        caps (Sequence[int]): The largest cost vector a streamed term may have, per coordinate.
        backend (str): How a table filled here holds its rows, one of :data:`BACKENDS`.
            (Default value = "packed")
        subgoal_selection (Callable | None): The computation rule, which must select an open hole.
            (Default value = None)
        table (VectorCostTable[NT] | None): A table already filled for this program under this algebra
            to these caps; its own rows are read, whatever ``backend`` names. (Default value = None)
        row_cache_entries (int | None): The bound on kept split rows of a table filled here.
            (Default value = None)

    Returns:
        WeightedVectorCostTable[NT, T, G]: The construction, ready to stream from.

    Raises:
        ValueError: As :func:`vector_cost_table`; if a table handed in was filled for another program,
            under another algebra or to other caps; or if ``distribution`` is not positive on some
            realized cost vector inside the caps.
    """
    caps = _whole_caps(caps)
    decomposable_or_raise(query.solution_space)
    if table is None:
        filled = vector_cost_table(
            query.solution_space,
            algebra,
            caps,
            backend=backend,
            check=False,
            row_cache_entries=row_cache_entries,
            start=query.start,
        )
    else:
        filled = table
    if filled.space is not query.solution_space:
        msg = (
            "the table was filled for another program than the one the query asks; its rows are indexed "
            "by that program's non-terminals and would count something else here"
        )
        raise ValueError(msg)
    if filled.algebra is not algebra:
        msg = (
            "the table was filled under another algebra than the one the search charges clauses by; "
            "its counts would weigh the nodes by one cost and the search would bound them by another"
        )
        raise ValueError(msg)
    if filled.caps != caps:
        msg = (
            f"the table was filled to the caps {filled.caps} but the search asks for {caps}; a row cut at "
            f"other caps holds other vectors"
        )
        raise ValueError(msg)
    if filled.start is not None and filled.start != query.start:
        msg = (
            f"the table's rows were cut for terms of {filled.start}, but the query starts at {query.start}; "
            f"a table filled without a start serves every query over the program"
        )
        raise ValueError(msg)

    rows = filled.rows
    root_counts: dict[Vector, Any] = {}
    for goal, cost in _initial_vector_nodes(query, algebra, len(caps)):
        if not _within(cost, caps):
            continue
        if goal.success:
            root_counts[cost] = root_counts.get(cost, 0) + 1
            continue
        hole_types = tuple(holes(goal).values())
        for vector, count in rows.items(filled.split_row(hole_types)):
            total = _plus(cost, vector)
            if _within(total, caps):
                root_counts[total] = root_counts.get(total, 0) + count

    unit_weights, log_unit_weights = _spread_over(
        distribution, root_counts, exact=filled.exact
    )
    return WeightedVectorCostTable(
        query=query,
        algebra=algebra,
        caps=caps,
        table=filled,
        root_counts=root_counts,
        unit_weights=unit_weights,
        log_unit_weights=log_unit_weights,
        subgoal_selection=subgoal_selection,
    )
