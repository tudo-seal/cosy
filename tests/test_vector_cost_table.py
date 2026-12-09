"""The cost table over a vector of costs (:mod:`cosy.search.vector_cost_tables`), held to oracles that share none of its counting.

Every row is what the engine's own expansion counts when it is cut where a coordinate passes its cap. A
vector of one coordinate is the scalar table, row for row. On a finite space the table streams what the
tree form streams under the same vector cost, key for key, and what the scalar table streams under the
cost packed into one number by hand. The first draw of a stream follows the prescribed distribution on
the vectors. Every way to hold a row gives the same rows, the floating-point ones up to rounding. What
the table refuses is pinned beside that.
"""

import itertools
import math
import random

import pytest

import cosy.search.vector_cost_tables as vector_module
from cosy.core import Constructor, SpecificationBuilder, Synthesizer
from cosy.core.solution_space import Goal
from cosy.search import generator_query
from cosy.search.cost_tables import cost_table, weighted_cost_table
from cosy.search.costs import AdditiveCostAlgebra, ComponentwiseTuples, NonNegativeReals
from cosy.search.rules import deepest_first_subgoal
from cosy.search.sampling import weighted_tree
from cosy.search.vector_cost_tables import (
    BACKENDS,
    _acyclic_row,
    _ArrayRows,
    _PackedRows,
    _TupleRows,
    vector_cost_table,
    weighted_vector_cost_table,
)
from tests.search_fixtures import EXPR, LIST, expression_space, list_space, loop_space
from tests.test_cost_table import (
    EVERY_ROW,
    FINITE_SPACES,
    SIZE_OF_EVERYTHING,
    UNIT,
    WEIGHTED,
    assert_streams_agree,
    by_name,
)

HAS_NUMPY = vector_module.np is not None
EXACT = [
    "tuples",
    "packed",
    pytest.param(
        "arrays",
        marks=pytest.mark.skipif(not HAS_NUMPY, reason="the array rows need numpy"),
    ),
]
FLOATING = [
    pytest.param(
        name,
        marks=pytest.mark.skipif(not HAS_NUMPY, reason="the array rows need numpy"),
    )
    for name in ("floats", "long-floats")
]
EVERY_BACKEND = [*EXACT, *FLOATING]
# The largest term size the second coordinate, one per symbol, admits in the cases below.
SIZE_CAP = 7


def test_the_backends_listed_are_the_backends_tested():
    """A way to hold a row that the module names is a way these tests reach."""
    reached = {
        value.values[0] if hasattr(value, "values") else value
        for value in EVERY_BACKEND
    }
    assert reached == set(BACKENDS)


def vector_of(*algebras):
    """Build the algebra over tuples whose coordinates are the given scalar algebras.

    Args:
        *algebras (AdditiveCostAlgebra): The coordinates.

    Returns:
        AdditiveCostAlgebra: The algebra that charges a symbol the tuple of their charges.
    """
    return AdditiveCostAlgebra(
        ComponentwiseTuples(len(algebras)),
        lambda symbol: tuple(algebra.cost_of_symbol(symbol) for algebra in algebras),
    )


def cut_expansion_vectors(space, start, algebra, caps):
    """Count the terms inside a box of caps by expanding the engine's goals and cutting where a coordinate passes its cap.

    The oracle that shares nothing with the table's arithmetic. It terminates where one coordinate
    charges every symbol.

    Args:
        space (SolutionSpace): The program.
        start: The queried non-terminal.
        algebra (AdditiveCostAlgebra): The algebra over tuples.
        caps (tuple[int, ...]): The caps.

    Returns:
        dict[tuple[int, ...], int]: The number of success branches per fold vector inside the box.
    """
    counts = {}
    pending = [
        goal
        for rule in space.get(start) or ()
        if (goal := Goal.from_rhs_rule(rule)) is not None
    ]
    while pending:
        goal = pending.pop()
        if any(
            part > cap
            for part, cap in zip(algebra.cost_so_far(goal), caps, strict=True)
        ):
            continue
        if goal.success:
            value = tuple(int(part) for part in algebra.fold(goal.grounded[()][1]))
            counts[value] = counts.get(value, 0) + 1
            continue
        position, argument = deepest_first_subgoal(goal)
        for rule in space.get(argument.origin) or ():
            child = goal.update(rule, position)
            if child is not None:
                pending.append(child)
    return counts


def assert_rows_equal(actual, expected, exact, where):
    """Assert that a row is the expected one: equal counts, or equal up to rounding for floating-point counts.

    Args:
        actual (dict): The table's row.
        expected (dict): The oracle's row.
        exact (bool): Whether the counts are whole numbers.
        where: What to name in a failure.
    """
    assert set(actual) == set(expected), where
    for vector, count in expected.items():
        if exact:
            assert actual[vector] == count, (where, vector)
            assert isinstance(actual[vector], int), (where, vector)
        else:
            assert math.isclose(actual[vector], count, rel_tol=1e-12), (where, vector)


CASES = [
    (name, build, vector_of(algebra, UNIT), (cap, SIZE_CAP), at_least)
    for name, build, algebra, cap, at_least in EVERY_ROW
]


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize(("name", "build", "algebra", "caps", "at_least"), CASES)
def test_every_row_is_what_the_cut_expansion_counts_from_its_sort(
    name, build, algebra, caps, at_least, backend
):
    """Every non-terminal's row, against the engine's own expansion from it, acyclic and cyclic components alike.

    Args:
        name (str): The case's name, for the test id.
        build (Callable): Builds the space.
        algebra (AdditiveCostAlgebra): The case's algebra beside the term size.
        caps (tuple[int, int]): The caps.
        at_least (int): How many realized vectors the case must have for the comparison to say anything.
        backend (str): How the rows are held.
    """
    space = build()
    table = vector_cost_table(space, algebra, caps, backend=backend)
    assert table.backend == backend
    realized = 0
    for nonterminal in space.nonterminals():
        expected = cut_expansion_vectors(space, nonterminal, algebra, caps)
        assert_rows_equal(
            table.row(nonterminal), expected, table.exact, (name, nonterminal)
        )
        for vector, count in expected.items():
            assert table.of(nonterminal, vector) == pytest.approx(count, rel=1e-12)
        realized += len(expected)
    assert realized >= at_least, (name, "too few realized vectors to say anything")
    assert table.widest_row() >= 1


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize(("name", "build", "algebra", "cap", "at_least"), EVERY_ROW)
def test_a_vector_of_one_coordinate_is_the_scalar_table_row_for_row(
    name, build, algebra, cap, at_least, backend
):
    """One coordinate: the scalar table's rows, with each value as a vector of one entry.

    Args:
        name (str): The case's name, for the test id.
        build (Callable): Builds the space.
        algebra (AdditiveCostAlgebra): The scalar algebra.
        cap (int): The cost cap.
        at_least (int): How many realized values the case must have.
        backend (str): How the rows are held.
    """
    space = build()
    scalar = cost_table(space, algebra, cap)
    table = vector_cost_table(space, vector_of(algebra), (cap,), backend=backend)
    realized = 0
    for nonterminal in space.nonterminals():
        expected = {
            (value,): count for value, count in scalar.counts[nonterminal].items()
        }
        assert_rows_equal(
            table.row(nonterminal), expected, table.exact, (name, nonterminal)
        )
        realized += len(expected)
    assert realized >= at_least, name


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_a_cap_cuts_its_own_coordinate_and_no_other(backend):
    """A low cap on the second coordinate keeps exactly the vectors under it, whatever the first coordinate holds.

    Args:
        backend (str): How the rows are held.
    """
    space = list_space()
    algebra = vector_of(WEIGHTED, UNIT)
    wide = vector_cost_table(space, algebra, (9, 9), backend=backend)
    low = vector_cost_table(space, algebra, (9, 3), backend=backend)
    cut = 0
    for nonterminal in space.nonterminals():
        full = wide.row(nonterminal)
        expected = {vector: count for vector, count in full.items() if vector[1] <= 3}
        cut += len(full) - len(expected)
        assert_rows_equal(low.row(nonterminal), expected, low.exact, nonterminal)
        assert any(vector[0] > 3 for vector in expected), (
            "the first coordinate must pass the second one's cap"
        )
    assert cut >= 3, "the low cap must cut something"


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize(("name", "build", "start"), FINITE_SPACES)
@pytest.mark.parametrize("seed", [0, 1, 7, 23])
def test_on_a_finite_space_the_vector_table_streams_what_the_tree_form_streams(
    name, build, start, seed, backend
):
    """Caps above the dearest term: the tree form's question under the vector cost, and its stream.

    Args:
        name (str): The space's name, for the test id.
        build (Callable): Builds the space.
        start: The queried non-terminal.
        seed (int): The seed under test.
        backend (str): How the rows are held.
    """
    query = generator_query(build(), start)
    algebra = vector_of(WEIGHTED, UNIT)

    def tilted(vector):
        return (1.0 + vector[1]) / (1.0 + vector[0])

    eager = weighted_tree(
        query,
        SIZE_OF_EVERYTHING,
        lambda term: tuple(int(part) for part in algebra.fold(term)),
        tilted,
    )
    assert len(eager.root.counts) >= 3, (name, "too few cost vectors to say anything")
    caps = tuple(
        max(vector[position] for vector in eager.root.counts) for position in range(2)
    )
    lazy = weighted_vector_cost_table(query, algebra, tilted, caps, backend=backend)
    assert_rows_equal(
        dict(lazy.root_counts), dict(eager.root.counts), lazy.table.exact, name
    )
    assert_streams_agree(
        list(eager.keyed_stream(random.Random(seed))),
        list(lazy.keyed_stream(random.Random(seed))),
    )


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize(
    "cut", ["the first coordinate", "the second coordinate", "both", "everything"]
)
def test_a_box_below_the_dearest_term_streams_exactly_the_terms_inside_it_once_each(
    cut, backend
):
    """A stream under caps holds each term inside the box once and none outside, whichever coordinate cuts.

    The caps are read off the space's own vectors, so that each case cuts what its name says.

    Args:
        cut (str): Which coordinate's cap lies below the dearest term.
        backend (str): How the rows are held.
    """
    name, build, start = FINITE_SPACES[0]
    query = generator_query(build(), start)
    algebra = vector_of(WEIGHTED, UNIT)
    eager = weighted_tree(
        query,
        SIZE_OF_EVERYTHING,
        lambda term: tuple(int(part) for part in algebra.fold(term)),
        lambda _v: 1.0,
    )
    everything = [term for _key, term in eager.keyed_stream(random.Random(0))]
    firsts = sorted({vector[0] for vector in eager.root.counts})
    seconds = sorted({vector[1] for vector in eager.root.counts})
    assert len(firsts) >= 3, (
        "too few values of the first coordinate to cut between them"
    )
    assert len(seconds) >= 3, (
        "too few values of the second coordinate to cut between them"
    )
    caps = {
        "the first coordinate": (firsts[len(firsts) // 2], seconds[-1]),
        "the second coordinate": (firsts[-1], seconds[len(seconds) // 2]),
        "both": (firsts[-2], seconds[-2]),
        "everything": (firsts[0] - 1 if firsts[0] else 0, 0),
    }[cut]
    inside = [
        term
        for term in everything
        if all(part <= cap for part, cap in zip(algebra.fold(term), caps, strict=True))
    ]
    lazy = weighted_vector_cost_table(
        query, algebra, lambda _v: 1.0, caps, backend=backend
    )
    streamed = list(lazy.stream(random.Random(3)))
    assert len(streamed) == len(inside), (name, caps)
    assert sorted(map(str, streamed)) == sorted(map(str, inside)), (name, caps)
    if cut == "everything":
        assert not inside
    else:
        assert 0 < len(inside) < len(everything), (
            "the box must cut something and keep something",
            caps,
        )
    assert all(lazy.log_target_of(term) > -math.inf for term in streamed)


@pytest.mark.parametrize("backend", EXACT)
@pytest.mark.parametrize(("name", "build", "start"), FINITE_SPACES)
@pytest.mark.parametrize("seed", [0, 5])
def test_the_stream_is_the_scalar_tables_under_the_cost_packed_by_hand(
    name, build, start, seed, backend
):
    """Two costs written into one number by hand, 100 times the first plus the second: the scalar table's stream.

    The scalar table over the packed cost and the vector table weigh every node by the same sum of the
    same summands, so the two streams agree to the last bit of every key where the rows are held in
    pure Python.

    Args:
        name (str): The space's name, for the test id.
        build (Callable): Builds the space.
        start: The queried non-terminal.
        seed (int): The seed under test.
        backend (str): How the rows are held.
    """
    query = generator_query(build(), start)
    packed = AdditiveCostAlgebra(
        NonNegativeReals(),
        lambda symbol: (
            100 * WEIGHTED.cost_of_symbol(symbol) + UNIT.cost_of_symbol(symbol)
        ),
    )

    def tilted(vector):
        return (1.0 + vector[1]) / (1.0 + vector[0])

    scalar = weighted_cost_table(
        query, packed, lambda code: tilted(divmod(int(code), 100)), 99 * 100 + 99
    )
    lazy = weighted_vector_cost_table(
        query, vector_of(WEIGHTED, UNIT), tilted, (99, 99), backend=backend
    )
    assert {
        divmod(code, 100): count for code, count in scalar.root_counts.items()
    } == dict(lazy.root_counts)
    expected = list(scalar.keyed_stream(random.Random(seed)))
    actual = list(lazy.keyed_stream(random.Random(seed)))
    assert len(expected) >= 3, name
    assert [term for _key, term in expected] == [term for _key, term in actual]
    if backend == "arrays":
        # whole-number counts, but numpy takes the logarithms and exponentials of a weight: equal up to rounding
        assert_streams_agree(expected, actual)
    else:
        assert [key for key, _term in expected] == [key for key, _term in actual]


@pytest.mark.parametrize("backend", ["packed", *FLOATING])
def test_the_first_draw_follows_the_distribution_on_the_vectors(backend):
    """Over many seeds the first term of a stream has each realized vector as often as the distribution says.

    Args:
        backend (str): How the rows are held.
    """
    query = generator_query(list_space(), LIST)
    algebra = vector_of(WEIGHTED, UNIT)
    caps = (5, 6)

    def tilted(vector):
        return (1.0 + vector[1]) ** 2 / (1.0 + vector[0])

    lazy = weighted_vector_cost_table(query, algebra, tilted, caps, backend=backend)
    realized = sorted(lazy.root_counts)
    assert len(realized) >= 8, "too few vectors to say anything"
    assert max(lazy.root_counts.values()) >= 4, "a vector must hold several terms"
    total = sum(tilted(vector) for vector in realized)
    draws = 3000
    seen = dict.fromkeys(realized, 0)
    for seed in range(draws):
        term = next(lazy.stream(random.Random(seed)))
        seen[tuple(int(part) for part in algebra.fold(term))] += 1
    chi_square = sum(
        (seen[vector] - draws * tilted(vector) / total) ** 2
        / (draws * tilted(vector) / total)
        for vector in realized
    )
    freedom = len(realized) - 1
    assert chi_square < freedom + 4 * math.sqrt(2 * freedom), (
        chi_square,
        freedom,
        seen,
    )
    uniform = sum(
        (seen[vector] - draws / len(realized)) ** 2 / (draws / len(realized))
        for vector in realized
    )
    assert uniform > freedom + 8 * math.sqrt(2 * freedom), (
        "the distribution must differ from the flat one for this to say anything"
    )


def product_by_definition(left, right, caps):
    """Multiply two rows of vectors by the definition of the product, inside a box.

    Args:
        left (dict): One row.
        right (dict): The other row.
        caps (tuple[int, ...]): The caps.

    Returns:
        dict: The product.
    """
    out = {}
    for (first, first_count), (second, second_count) in itertools.product(
        left.items(), right.items()
    ):
        total = tuple(a + b for a, b in zip(first, second, strict=True))
        if all(part <= cap for part, cap in zip(total, caps, strict=True)):
            out[total] = out.get(total, 0) + first_count * second_count
    return out


def rows_of(name, caps):
    """Build the row arithmetic of one way to hold a row.

    Args:
        name (str): The way.
        caps (tuple[int, ...]): The caps.

    Returns:
        The rows.
    """
    if name == "tuples":
        return _TupleRows(caps)
    if name == "packed":
        return _PackedRows(caps)
    return _ArrayRows(caps, name)


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize("seed", range(12))
def test_every_product_and_every_shifted_sum_is_the_one_by_definition(seed, backend):
    """Random rows in a box of three coordinates: the product, the product in a tighter box, and a shifted, repeated sum.

    Args:
        seed (int): The seed of the rows.
        backend (str): How the rows are held.
    """
    check_products_and_sums(seed, backend)


@pytest.mark.parametrize("backend", FLOATING)
@pytest.mark.parametrize("from_cells", [0, 10**9])
@pytest.mark.parametrize("seed", range(12))
def test_the_array_rows_multiply_alike_row_by_row_and_entry_by_entry(
    monkeypatch, seed, backend, from_cells
):
    """Both ways the floating-point array rows multiply, each forced on every pair of rows, give the product.

    Args:
        monkeypatch (pytest.MonkeyPatch): Moves the bound between the two ways.
        seed (int): The seed of the rows.
        backend (str): How the rows are held.
        from_cells (int): The bound: 0 multiplies everything row by row, a large one entry by entry.
    """
    taken = []
    for name in ("_multiply_by_rows", "_multiply_by_entries"):
        real = getattr(_ArrayRows, name)
        monkeypatch.setattr(
            _ArrayRows,
            name,
            staticmethod(
                lambda *args, _real=real, _name=name: (
                    taken.append(_name),
                    _real(*args),
                )[1]
            ),
        )
    monkeypatch.setattr(vector_module, "ROWS_FROM_CELLS", from_cells)
    check_products_and_sums(seed, backend)
    assert set(taken) == {
        "_multiply_by_rows" if from_cells == 0 else "_multiply_by_entries"
    }


def check_products_and_sums(seed, backend):
    """Hold a product, a product in a tighter box and a shifted, repeated sum of random rows against their definitions.

    Args:
        seed (int): The seed of the rows.
        backend (str): How the rows are held.
    """
    rng = random.Random(seed)
    caps = (rng.randint(2, 6), rng.randint(0, 4), rng.randint(3, 9))
    rows = rows_of(backend, caps)

    def random_row(entries):
        vectors = {tuple(rng.randint(0, cap) for cap in caps) for _ in range(entries)}
        return {vector: rng.randint(1, 10 ** rng.randint(0, 12)) for vector in vectors}

    left, right = random_row(rng.randint(1, 30)), random_row(rng.randint(1, 30))
    held_left, held_right = (
        rows.from_items(left.items()),
        rows.from_items(right.items()),
    )
    assert_rows_equal(dict(rows.items(held_left)), left, rows.exact, "from_items")
    product = rows.finished(rows.product(held_left, held_right))
    assert_rows_equal(
        dict(rows.items(product)),
        product_by_definition(left, right, caps),
        rows.exact,
        "product",
    )
    beyond = rows.finished(
        rows.product(held_left, held_right, tuple(cap + 3 for cap in caps))
    )
    assert_rows_equal(
        dict(rows.items(beyond)),
        product_by_definition(left, right, caps),
        rows.exact,
        "a room past the caps",
    )
    room = tuple(rng.randint(0, cap) for cap in caps)
    tighter = rows.finished(rows.product(held_left, held_right, room))
    assert_rows_equal(
        dict(rows.items(tighter)),
        product_by_definition(left, right, room),
        rows.exact,
        ("room", room),
    )
    shift = tuple(rng.randint(0, 2) for _ in caps)
    summed = rows.add(rows.add(rows.empty(), held_left, (0,) * 3), held_right, shift, 3)
    expected = dict(left)
    for vector, count in right.items():
        total = tuple(a + b for a, b in zip(vector, shift, strict=True))
        if all(part <= cap for part, cap in zip(total, caps, strict=True)):
            expected[total] = expected.get(total, 0) + 3 * count
    assert_rows_equal(
        dict(rows.items(rows.finished(summed))), expected, rows.exact, ("sum", shift)
    )
    assert_rows_equal(
        dict(rows.items(held_left)),
        left,
        rows.exact,
        "a sum must not change the row it adds",
    )
    assert rows.size(held_left) == len(left)


def test_a_packed_sum_outside_the_box_is_dropped_and_never_another_vector():
    """Two vectors of the box whose sum passes a cap below the first coordinate: no entry, not the entry of a carry."""
    rows = _PackedRows((3, 2, 2))
    left = rows.from_items([((1, 2, 2), 5)])
    right = rows.from_items([((1, 1, 1), 7), ((0, 0, 0), 1)])
    assert dict(rows.items(rows.product(left, right))) == {(1, 2, 2): 5}
    assert dict(rows.items(rows.add(rows.empty(), left, (0, 1, 0)))) == {}
    assert dict(rows.items(rows.add(rows.empty(), left, (2, 0, 0)))) == {(3, 2, 2): 5}
    assert dict(rows.items(rows.add(rows.empty(), left, (9, 0, 0)))) == {}


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_a_bound_on_the_kept_split_rows_changes_no_draw(backend):
    """A table that may keep next to nothing streams what one that keeps everything streams.

    Args:
        backend (str): How the rows are held.
    """
    name, build, start = FINITE_SPACES[1]
    query = generator_query(build(), start)
    algebra = vector_of(WEIGHTED, UNIT)
    free = weighted_vector_cost_table(
        query, algebra, lambda _v: 1.0, (40, 40), backend=backend
    )
    tight = weighted_vector_cost_table(
        query, algebra, lambda _v: 1.0, (40, 40), backend=backend, row_cache_entries=1
    )
    expected = list(free.keyed_stream(random.Random(2)))
    assert len(expected) >= 3, name
    assert expected == list(tight.keyed_stream(random.Random(2)))


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize(
    ("costs", "named"),
    [
        (
            {
                "loop_leaf": 1,
                "loop_fold": 0,
                "loop_side": 0,
                "loop_there": 1,
                "loop_back": 1,
            },
            ["loop_fold"],
        ),
        (
            {
                "loop_leaf": 1,
                "loop_fold": 1,
                "loop_side": 0,
                "loop_there": 0,
                "loop_back": 0,
            },
            ["loop_there", "loop_back"],
        ),
    ],
)
def test_a_loop_that_pumps_at_the_zero_vector_is_refused_and_named(
    costs, named, backend
):
    """A loop free in EVERY coordinate is refused; the same loop is counted once one coordinate charges it.

    Args:
        costs (dict): The combinators' costs, which close a loop at no cost.
        named (list[str]): The clauses the message must name.
        backend (str): How the rows are held.
    """
    free = by_name(costs, literal=lambda _value: 0)
    with pytest.raises(
        ValueError, match="close a cycle whose other holes can be filled at cost zero"
    ) as refused:
        vector_cost_table(loop_space(), vector_of(free, free), (4, 4), backend=backend)
    for clause in named:
        assert clause in str(refused.value), clause
    charged = vector_cost_table(
        loop_space(), vector_of(free, UNIT), (4, 6), backend=backend
    )
    assert (
        sum(
            len(charged.row(nonterminal)) for nonterminal in loop_space().nonterminals()
        )
        >= 3
    )


def test_what_is_no_vector_of_whole_numbers_is_refused():
    """A cost that is no tuple of whole numbers of the caps' length, and caps that are none."""
    space = list_space()
    halves = AdditiveCostAlgebra(ComponentwiseTuples(2), lambda _symbol: (1, 0.5))
    with pytest.raises(ValueError, match="tuples of 2 nonnegative whole numbers"):
        vector_cost_table(space, halves, (3, 3))
    with pytest.raises(ValueError, match="tuples of 3 nonnegative whole numbers"):
        vector_cost_table(space, vector_of(UNIT, UNIT), (3, 3, 3))
    with pytest.raises(ValueError, match="tuples of 1 nonnegative whole numbers"):
        vector_cost_table(space, UNIT, (3,))
    for caps in [(), (3, -1), (3, 0.5), 3, "33", (True, 2)]:
        with pytest.raises(
            ValueError, match="one nonnegative whole number per coordinate"
        ):
            vector_cost_table(space, vector_of(UNIT, UNIT), caps)
    with pytest.raises(ValueError, match="held as one of"):
        vector_cost_table(space, vector_of(UNIT, UNIT), (3, 3), backend="dense")
    assert vector_cost_table(space, vector_of(UNIT, UNIT), (3.0, 3)).caps == (3, 3)


def test_a_table_handed_in_must_be_this_programs_under_this_algebra_to_these_caps():
    """A table filled for another program, under another algebra or to other caps is refused, not read."""
    space = list_space()
    query = generator_query(space, LIST)
    algebra = vector_of(WEIGHTED, UNIT)
    table = vector_cost_table(space, algebra, (5, 6))
    kept = weighted_vector_cost_table(
        query, algebra, lambda _v: 1.0, (5, 6), table=table
    )
    assert kept.table is table
    with pytest.raises(ValueError, match="filled for another program"):
        weighted_vector_cost_table(
            generator_query(list_space(), LIST),
            algebra,
            lambda _v: 1.0,
            (5, 6),
            table=table,
        )
    with pytest.raises(ValueError, match="filled under another algebra"):
        weighted_vector_cost_table(
            query, vector_of(WEIGHTED, UNIT), lambda _v: 1.0, (5, 6), table=table
        )
    with pytest.raises(ValueError, match="filled to the caps"):
        weighted_vector_cost_table(query, algebra, lambda _v: 1.0, (5, 5), table=table)
    with pytest.raises(
        ValueError, match="must be positive on every realized cost value"
    ):
        weighted_vector_cost_table(
            query, algebra, lambda vector: float(vector[0] < 3), (5, 6), table=table
        )


def test_a_box_below_the_cheapest_term_gives_an_empty_stream():
    """Nothing inside the box: no root vector, and a stream without a term."""
    query = generator_query(list_space(), LIST)
    lazy = weighted_vector_cost_table(
        query, vector_of(WEIGHTED, UNIT), lambda _v: 1.0, (9, 0)
    )
    assert dict(lazy.root_counts) == {}
    assert list(lazy.stream(random.Random(0))) == []


@pytest.mark.skipif(not HAS_NUMPY, reason="the array rows need numpy")
def test_a_floating_point_count_past_its_range_is_refused_not_rounded():
    """A product that leaves the 64-bit range raises; the long floats and the whole numbers hold it."""
    floats = _ArrayRows((4,), "floats")
    huge = floats.from_items([((1,), 1e200)])
    with pytest.raises(OverflowError, match="passed the range"):
        floats.product(huge, huge)
    with pytest.raises(OverflowError, match="passed the range"):
        floats.add(
            floats.from_items([((1,), 1.7e308)]),
            floats.from_items([((1,), 1.7e308)]),
            (0,),
        )
    whole = _ArrayRows((4,), "arrays")
    exact = whole.from_items([((1,), 10**200)])
    assert dict(whole.items(whole.product(exact, exact))) == {(2,): 10**400}
    if vector_module.np.finfo(vector_module.np.longdouble).max > 1e400:
        longer = _ArrayRows((4,), "long-floats")
        wide = longer.from_items([((1,), vector_module.np.longdouble(10) ** 200)])
        ((vector, count),) = list(longer.items(longer.product(wide, wide)))
        assert vector == (2,)
        assert count > 1e300


def test_without_numpy_the_array_rows_are_refused_by_name(monkeypatch):
    """The rows that need numpy say so, and the pure-Python rows run without it.

    Args:
        monkeypatch (pytest.MonkeyPatch): Takes numpy away.
    """
    monkeypatch.setattr(vector_module, "np", None)
    space = list_space()
    for name in ("arrays", "floats", "long-floats"):
        with pytest.raises(ValueError, match="need numpy"):
            vector_cost_table(space, vector_of(UNIT, UNIT), (3, 3), backend=name)
    for name in ("tuples", "packed"):
        assert (
            vector_cost_table(
                space, vector_of(UNIT, UNIT), (3, 3), backend=name
            ).widest_row()
            >= 1
        )


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_a_sample_follows_the_distribution_on_the_vectors_and_is_uniform_inside_one(
    backend,
):
    """The recursive method: each realized vector as often as the distribution says, and its terms equally often.

    Args:
        backend (str): How the rows are held.
    """
    query = generator_query(list_space(), LIST)
    algebra = vector_of(WEIGHTED, UNIT)

    def tilted(vector):
        return (1.0 + vector[1]) ** 2 / (1.0 + vector[0])

    lazy = weighted_vector_cost_table(query, algebra, tilted, (5, 6), backend=backend)
    realized = sorted(lazy.root_counts)
    total = sum(tilted(vector) for vector in realized)
    rng = random.Random(11)
    draws = 4000
    by_vector = dict.fromkeys(realized, 0)
    by_term = {}
    for _ in range(draws):
        term = lazy.sample(rng)
        vector = tuple(int(part) for part in algebra.fold(term))
        by_vector[vector] += 1
        by_term.setdefault(vector, {}).setdefault(str(term), 0)
        by_term[vector][str(term)] += 1
    chi_square = sum(
        (by_vector[vector] - draws * tilted(vector) / total) ** 2
        / (draws * tilted(vector) / total)
        for vector in realized
    )
    freedom = len(realized) - 1
    assert freedom >= 7, "too few vectors to say anything"
    assert chi_square < freedom + 4 * math.sqrt(2 * freedom), (
        chi_square,
        freedom,
        by_vector,
    )
    flat = sum(
        (by_vector[vector] - draws / len(realized)) ** 2 / (draws / len(realized))
        for vector in realized
    )
    assert flat > freedom + 8 * math.sqrt(2 * freedom), (
        "the distribution must differ from the flat one"
    )
    widest = max(
        realized, key=lambda vector: (lazy.root_counts[vector], by_vector[vector])
    )
    terms, drawn = round(lazy.root_counts[widest]), by_vector[widest]
    assert terms >= 4, "a vector must hold several terms"
    assert drawn >= 20 * terms, (
        "too few draws of the vector to say anything about its terms"
    )
    assert len(by_term[widest]) == terms, (
        "every term of the vector is drawn, and no other"
    )
    inside = sum(
        (count - drawn / terms) ** 2 / (drawn / terms)
        for count in by_term[widest].values()
    )
    assert inside < (terms - 1) + 4 * math.sqrt(2 * (terms - 1)), (
        inside,
        by_term[widest],
    )


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize(("name", "build", "start"), FINITE_SPACES)
def test_on_a_finite_space_a_sample_has_the_probability_the_stream_weighs_its_term_by(
    name, build, start, backend
):
    """Term by term: the share of the samples that are a term is the weight ``pi(c) / N_r(c)`` of its cost vector.

    Args:
        name (str): The space's name, for the test id.
        build (Callable): Builds the space.
        start: The queried non-terminal.
        backend (str): How the rows are held.
    """
    query = generator_query(build(), start)
    algebra = vector_of(WEIGHTED, UNIT)

    def tilted(vector):
        return (1.0 + vector[1]) / (1.0 + vector[0])

    lazy = weighted_vector_cost_table(query, algebra, tilted, (40, 40), backend=backend)
    everything = {
        str(term): math.exp(lazy.log_target_of(term))
        for term in lazy.stream(random.Random(0))
    }
    assert len(everything) >= 3, name
    assert math.isclose(sum(everything.values()), 1.0, rel_tol=1e-9)
    assert max(everything.values()) > 1.5 * min(everything.values()), (
        "the weights must differ for this to say anything"
    )
    rng = random.Random(5)
    if len(everything) > 50:
        # too many terms to count each often enough: their cost vectors instead, each with its terms' share together
        cost_of = {
            str(term): tuple(int(part) for part in algebra.fold(term))
            for term in lazy.stream(random.Random(0))
        }
        shares = {}
        for term, share in everything.items():
            shares[cost_of[term]] = shares.get(cost_of[term], 0.0) + share
        label = cost_of.__getitem__
    else:
        shares = everything
        label = str
    draws = 150 * len(shares)
    seen = dict.fromkeys(shares, 0)
    for _ in range(draws):
        seen[label(str(lazy.sample(rng)))] += 1
    assert len(shares) >= 3, name
    chi_square = sum(
        (seen[key] - draws * share) ** 2 / (draws * share)
        for key, share in shares.items()
    )
    freedom = len(shares) - 1
    assert chi_square < freedom + 4 * math.sqrt(2 * freedom), (
        name,
        chi_square,
        freedom,
    )


def test_a_sample_from_an_empty_box_is_refused():
    """Nothing inside the box: a stream is empty, and a single draw has nothing to return."""
    query = generator_query(list_space(), LIST)
    lazy = weighted_vector_cost_table(
        query, vector_of(WEIGHTED, UNIT), lambda _v: 1.0, (9, 0)
    )
    with pytest.raises(ValueError, match="nothing to draw"):
        lazy.sample(random.Random(0))


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize("workers", [2, 5])
@pytest.mark.parametrize(("name", "build", "algebra", "caps", "at_least"), CASES)
def test_a_fill_in_several_processes_gives_the_rows_of_one(
    monkeypatch, name, build, algebra, caps, at_least, workers, backend
):
    """The rows of one level filled side by side are the rows filled one after the other, to the last bit.

    Args:
        monkeypatch (pytest.MonkeyPatch): Sends every level of several rows to the workers, however small.
        name (str): The case's name, for the test id.
        build (Callable): Builds the space.
        algebra (AdditiveCostAlgebra): The case's algebra beside the term size.
        caps (tuple[int, int]): The caps.
        at_least (int): How many realized vectors the case must have.
        workers (int): The processes.
        backend (str): How the rows are held.
    """
    monkeypatch.setattr(vector_module, "WORKERS_FROM_PAIRS", 0)
    space = build()
    alone = vector_cost_table(space, algebra, caps, backend=backend)
    together = vector_cost_table(space, algebra, caps, backend=backend, workers=workers)
    assert list(alone.held) == list(together.held), name
    realized = 0
    for nonterminal in space.nonterminals():
        assert alone.row(nonterminal) == together.row(nonterminal), (name, nonterminal)
        realized += len(alone.row(nonterminal))
    assert realized >= at_least, name


def test_several_processes_fill_a_level_of_several_rows(monkeypatch):
    """A level of the ternary tails' space holds more than one row, and those rows come back from the workers.

    Args:
        monkeypatch (pytest.MonkeyPatch): Counts the rows the fill computes in this process.
    """
    here = []
    real = vector_module._acyclic_row
    monkeypatch.setattr(
        vector_module, "_acyclic_row", lambda *args: (here.append(1), real(*args))[1]
    )
    ((name, build, algebra, caps, _at_least),) = [
        case for case in CASES if case[0] == "ternary tails"
    ]
    space = build()
    vector_cost_table(space, algebra, caps)
    alone = len(here)
    here.clear()
    vector_cost_table(space, algebra, caps, workers=3)
    assert alone >= 3, name
    assert len(here) == alone, (
        "a level of small products is filled in this process, workers or not"
    )
    here.clear()
    monkeypatch.setattr(vector_module, "WORKERS_FROM_PAIRS", 0)
    vector_cost_table(space, algebra, caps, workers=3)
    assert len(here) < alone, (
        "with workers, the rows of a level of several are not computed in this process"
    )
    for workers in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="number of processes"):
            vector_cost_table(space, algebra, caps, workers=workers)


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize("seed", range(12))
def test_every_split_and_every_count_is_the_one_by_definition(seed, backend):
    """Random rows in a box of three coordinates: the ways to split a total over two rows, and a row's count at a vector.

    Args:
        seed (int): The seed of the rows.
        backend (str): How the rows are held.
    """
    rng = random.Random(100 + seed)
    caps = (rng.randint(2, 5), rng.randint(1, 4), rng.randint(2, 6))
    rows = rows_of(backend, caps)

    def random_row(entries):
        vectors = {tuple(rng.randint(0, cap) for cap in caps) for _ in range(entries)}
        return {vector: rng.randint(1, 10 ** rng.randint(0, 9)) for vector in vectors}

    first, rest = random_row(rng.randint(5, 40)), random_row(rng.randint(5, 40))
    held_first, held_rest = (
        rows.from_items(first.items()),
        rows.from_items(rest.items()),
    )
    checked = 0
    for total in itertools.product(*(range(cap + 1) for cap in caps)):
        expected = {}
        for part, count in first.items():
            other = rest.get(tuple(a - b for a, b in zip(total, part, strict=True)))
            if other:
                expected[part] = count * other
        ways, part_at = rows.split(held_first, held_rest, total)
        actual = {part_at(place): count for place, count in enumerate(ways) if count}
        assert_rows_equal(actual, expected, rows.exact, ("split", total))
        checked += len(expected)
        assert rows.at(held_first, total) == pytest.approx(first.get(total, 0))
    assert checked >= 20, "too few splits to say anything"
    assert rows.at(held_first, tuple(cap + 1 for cap in caps)) == 0
    nothing, _part_at = rows.split(rows.empty(), held_rest, caps)
    assert len(nothing) == 0


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_a_clause_written_twice_is_counted_twice(backend):
    """Two clauses of one head with the same cost, first hole and tail: their product once, times two.

    Args:
        backend (str): How the rows are held.
    """
    caps = (6, 6)
    rows = rows_of(backend, caps)
    held = {
        "B": rows.from_items([((1, 0), 2), ((0, 2), 3)]),
        "C": rows.from_items([((1, 1), 5), ((2, 0), 7)]),
    }
    clause = ((1, 1), ("B", "C"), None)
    once = dict(
        rows.items(
            _acyclic_row(rows, [clause], held, lambda tail, _room: held[tail[0]], caps)
        )
    )
    twice = dict(
        rows.items(
            _acyclic_row(
                rows, [clause, clause], held, lambda tail, _room: held[tail[0]], caps
            )
        )
    )
    assert once == pytest.approx({(3, 2): 10, (4, 1): 14, (2, 4): 15, (3, 3): 21})
    assert twice == pytest.approx({vector: 2 * count for vector, count in once.items()})


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_where_the_clauses_of_a_hole_root_unequally_many_terms_a_sample_is_still_as_likely_as_its_weight(
    backend,
):
    """Expressions: a sum roots many more terms of a cost than a negation does, and every term is drawn as often as its weight says.

    Args:
        backend (str): How the rows are held.
    """
    query = generator_query(expression_space(), EXPR)
    algebra = vector_of(UNIT, UNIT)

    def tilted(vector):
        return 1.0 + vector[0]

    lazy = weighted_vector_cost_table(query, algebra, tilted, (7, 7), backend=backend)
    everything = {
        str(term): math.exp(lazy.log_target_of(term))
        for term in lazy.stream(random.Random(0))
    }
    assert 20 <= len(everything) <= 120, len(everything)
    assert math.isclose(sum(everything.values()), 1.0, rel_tol=1e-9)
    assert max(lazy.root_counts.values()) >= 5, "a cost must hold several terms"
    rng = random.Random(17)
    draws = 600 * len(everything)
    seen = dict.fromkeys(everything, 0)
    for _ in range(draws):
        seen[str(lazy.sample(rng))] += 1
    chi_square = sum(
        (seen[term] - draws * share) ** 2 / (draws * share)
        for term, share in everything.items()
    )
    freedom = len(everything) - 1
    assert chi_square < freedom + 4 * math.sqrt(2 * freedom), (chi_square, freedom)


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_a_table_filled_for_one_start_cuts_rows_and_changes_no_stream_from_that_start(
    backend,
):
    """Rows cut to what a start can use: each is the full row inside its room, something is cut, and every stream is the same.

    Over the nine cases and every non-terminal of each as the start.

    Args:
        backend (str): How the rows are held.
    """
    cut, compared, starts = 0, 0, 0
    for name, build, algebra, caps, _at_least in CASES:
        space = build()
        free = vector_cost_table(space, algebra, caps, backend=backend)
        for start in space.nonterminals():
            if not free.row(start):
                continue
            starts += 1
            tight = vector_cost_table(
                space, algebra, caps, backend=backend, start=start
            )
            assert tight.start == start
            assert tight.row(start) == free.row(start), (name, start)
            for nonterminal in space.nonterminals():
                full, kept = free.row(nonterminal), tight.row(nonterminal)
                assert set(kept) <= set(full), (name, start, nonterminal)
                assert all(kept[vector] == full[vector] for vector in kept), (
                    name,
                    start,
                    nonterminal,
                )
                cut += len(full) - len(kept)
            query = generator_query(space, start)
            expected = list(
                weighted_vector_cost_table(
                    query, algebra, lambda _v: 1.0, caps, table=free
                ).keyed_stream(random.Random(4))
            )
            actual = list(
                weighted_vector_cost_table(
                    query, algebra, lambda _v: 1.0, caps, table=tight
                ).keyed_stream(random.Random(4))
            )
            assert [term for _key, term in expected] == [
                term for _key, term in actual
            ], (name, start)
            if free.exact:
                assert [key for key, _term in expected] == [
                    key for key, _term in actual
                ], (name, start)
            else:
                assert_streams_agree(expected, actual)
            compared += len(expected)
    assert starts >= 12, "too few starts to say anything"
    assert compared >= 100, "too few streamed terms to say anything"
    assert cut >= 20, "the rooms must cut something"


def test_a_table_filled_for_one_start_serves_no_other():
    """A query from another non-terminal than the one the rows were cut for is refused; a sample reads the cut rows."""
    name, build, algebra, caps, _at_least = CASES[0]
    space = build()
    first, second = [nonterminal for nonterminal in space.nonterminals()][:2]
    table = vector_cost_table(space, algebra, caps, start=first)
    kept = weighted_vector_cost_table(
        generator_query(space, first), algebra, lambda _v: 1.0, caps, table=table
    )
    assert kept.table is table
    assert kept.sample(random.Random(0)) is not None
    with pytest.raises(ValueError, match="rows were cut for terms of"):
        weighted_vector_cost_table(
            generator_query(space, second), algebra, lambda _v: 1.0, caps, table=table
        )
    own = weighted_vector_cost_table(
        generator_query(space, second), algebra, lambda _v: 1.0, caps
    )
    assert own.table.start == second, name


PIECE = Constructor("Piece")
INNER = Constructor("Inner")
RESTS = [Constructor(f"Rest{index}") for index in range(4)]


def _symbol(name, arity):
    """Build a combinator of a name that renders as that name applied to its arguments.

    Args:
        name (str): The combinator's name, which a test algebra prices it by.
        arity (int): The number of its arguments.

    Returns:
        Callable: The combinator.
    """

    def render(*arguments):
        return f"{name}({','.join(arguments)})" if arguments else name

    render.__name__ = name
    return render


PIECE_COSTS = {
    "small": 1,
    "mid": 2,
    "big": 4,
    "wrap": 1,
    "tiny": 0,
    "huge": 3,
    "link0": 0,
    "link1": 0,
    "link2": 1,
    "end3": 0,
}


def chain_of_pieces_space():
    """Build a chain of four pieces, each a small term of its own: ``Rest_i -> link_i(Piece, Rest_{i+1})``, ``Rest_3 -> end(Piece)``.

    Acyclic, and every term carries four pieces, so the least cost around a piece is what three others
    cost at least: the shape in which a row cut to its room loses vectors.

    Returns:
        SolutionSpace: The space, started at ``Rest0``.
    """
    specs = {
        _symbol("small", 0): SpecificationBuilder().suffix(PIECE),
        _symbol("mid", 0): SpecificationBuilder().suffix(PIECE),
        _symbol("big", 0): SpecificationBuilder().suffix(PIECE),
        _symbol("wrap", 1): SpecificationBuilder()
        .argument("inner", INNER)
        .suffix(PIECE),
        _symbol("tiny", 0): SpecificationBuilder().suffix(INNER),
        _symbol("huge", 0): SpecificationBuilder().suffix(INNER),
        _symbol("end3", 1): SpecificationBuilder()
        .argument("piece", PIECE)
        .suffix(RESTS[3]),
    }
    for index in range(3):
        specs[_symbol(f"link{index}", 2)] = (
            SpecificationBuilder()
            .argument("piece", PIECE)
            .argument("rest", RESTS[index + 1])
            .suffix(RESTS[index])
        )
    return Synthesizer(specs).construct_solution_space(RESTS[0])


@pytest.mark.parametrize("backend", EVERY_BACKEND)
@pytest.mark.parametrize("workers", [1, 3])
def test_in_a_chain_a_row_cut_to_its_room_loses_what_no_term_can_use_and_keeps_what_one_does(
    monkeypatch, backend, workers
):
    """Four pieces under caps that three of them nearly fill: a piece's row loses its dear vectors, and none a term uses.

    The vectors a term of the start uses at a piece are read off every term inside the caps, which the
    stream of the table filled to the caps lists.

    Args:
        monkeypatch (pytest.MonkeyPatch): Sends every level of several rows to the workers, however small.
        backend (str): How the rows are held.
        workers (int): The processes of the fill.
    """
    monkeypatch.setattr(vector_module, "WORKERS_FROM_PAIRS", 0)
    space = chain_of_pieces_space()
    algebra = vector_of(by_name(PIECE_COSTS), UNIT)
    caps = (7, 12)
    query = generator_query(space, RESTS[0])
    free = vector_cost_table(space, algebra, caps, backend=backend)
    tight = vector_cost_table(
        space, algebra, caps, backend=backend, start=RESTS[0], workers=workers
    )
    everything = list(
        weighted_vector_cost_table(
            query, algebra, lambda _v: 1.0, caps, table=free
        ).keyed_stream(random.Random(1))
    )
    assert len(everything) >= 30, "too few terms to say anything"
    used = set()
    pending = [term for _key, term in everything]
    while pending:
        node = pending.pop()
        if getattr(node.root, "__name__", "").startswith(("link", "end")):
            used.add(tuple(int(part) for part in algebra.fold(node.children[0])))
        pending.extend(node.children)
    full, kept = free.row(PIECE), tight.row(PIECE)
    assert used <= set(kept) < set(full), (sorted(used), sorted(kept), sorted(full))
    assert all(kept[vector] == full[vector] for vector in kept)
    assert tight.row(RESTS[0]) == free.row(RESTS[0])
    again = list(
        weighted_vector_cost_table(
            query, algebra, lambda _v: 1.0, caps, table=tight
        ).keyed_stream(random.Random(1))
    )
    assert [term for _key, term in everything] == [term for _key, term in again]
    cut_rests = sum(len(free.row(rest)) - len(tight.row(rest)) for rest in RESTS[1:])
    assert cut_rests >= 3, "the rests of the chain must lose vectors too"


def priced_by_name(costs, arity):
    """Build the algebra over tuples that charges each combinator the vector under its name.

    Args:
        costs (dict): The combinators' cost vectors, by function name.
        arity (int): The number of coordinates.

    Returns:
        AdditiveCostAlgebra: The algebra.
    """
    return AdditiveCostAlgebra(
        ComponentwiseTuples(arity), lambda symbol: costs[symbol.__name__]
    )


def doubling_tower(levels):
    """Build sorts ``T0 -> a | b | c`` and ``Tk -> pair_k(T(k-1), T(k-1))``, so that ``Tk`` holds ``3 ** (2 ** k)`` terms.

    Args:
        levels (int): The highest ``k``.

    Returns:
        tuple: The sorts, the specifications, and the cost of every combinator as zero in three coordinates.
    """
    sorts = [Constructor(f"Tower{level}") for level in range(levels + 1)]
    specs, names = {}, []
    for name in ("tower_a", "tower_b", "tower_c"):
        specs[_symbol(name, 0)] = SpecificationBuilder().suffix(sorts[0])
        names.append(name)
    for level in range(1, levels + 1):
        specs[_symbol(f"tower_pair{level}", 2)] = (
            SpecificationBuilder()
            .argument("left", sorts[level - 1])
            .argument("right", sorts[level - 1])
            .suffix(sorts[level])
        )
        names.append(f"tower_pair{level}")
    return sorts, specs, names


@pytest.mark.skipif(not HAS_NUMPY, reason="the array rows need numpy")
def test_the_long_floats_hold_and_draw_from_a_count_past_the_64_bit_range():
    """A count of ``3 ** 1024``: refused by the 64-bit rows, and held, weighed and drawn from by the long ones.

    Two clauses of the start at two vectors, one rooting ``3 ** 1024`` terms and one five: under the flat
    distribution each vector is drawn half the time, however many terms it holds.
    """
    if vector_module.np.finfo(vector_module.np.longdouble).maxexp < 2000:
        pytest.skip("the platform's long double reaches no further than its double")
    sorts, specs, names = doubling_tower(10)
    start, few = Constructor("TowerStart"), Constructor("TowerFew")
    costs = dict.fromkeys(names, (0, 0))
    for index in range(5):
        specs[_symbol(f"few{index}", 0)] = SpecificationBuilder().suffix(few)
        costs[f"few{index}"] = (0, 0)
    specs[_symbol("tower_left", 1)] = (
        SpecificationBuilder().argument("inner", sorts[10]).suffix(start)
    )
    specs[_symbol("tower_right", 1)] = (
        SpecificationBuilder().argument("inner", few).suffix(start)
    )
    costs.update({"tower_left": (1, 0), "tower_right": (0, 1)})
    space = Synthesizer(specs).construct_solution_space(start)
    algebra = priced_by_name(costs, 2)
    with pytest.raises(OverflowError, match="passed the range"):
        vector_cost_table(space, algebra, (1, 1), backend="floats")
    exact = vector_cost_table(space, algebra, (1, 1), backend="packed")
    assert exact.row(start) == {(1, 0): 3**1024, (0, 1): 5}
    long = weighted_vector_cost_table(
        generator_query(space, start),
        algebra,
        lambda _v: 1.0,
        (1, 1),
        backend="long-floats",
    )
    held = long.table.row(start)
    assert set(held) == {(1, 0), (0, 1)}
    assert float(vector_module.np.log(held[(1, 0)])) == pytest.approx(
        1024 * math.log(3), rel=1e-12
    )
    assert float(
        vector_module.np.log(long.table.of(sorts[10], (0, 0)))
    ) == pytest.approx(1024 * math.log(3), rel=1e-12)
    assert long.unit_weights[(0, 1)] == pytest.approx(0.1)
    assert long.log_unit_weights[(1, 0)] == pytest.approx(
        math.log(0.5) - 1024 * math.log(3), rel=1e-12
    )
    rng = random.Random(3)
    sampled = [long.sample(rng).root.__name__ == "tower_left" for _ in range(60)]
    assert 15 < sum(sampled) < 45, sum(sampled)
    streamed = [
        next(long.stream(random.Random(seed))).root.__name__ == "tower_left"
        for seed in range(40)
    ]
    assert 8 < sum(streamed) < 32, sum(streamed)


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_on_a_cycle_too_a_row_cut_for_a_start_holds_true_counts_and_nothing_else(
    backend,
):
    """A non-terminal on a cycle, read by the start beside a part that costs something: its row is cut, and what stays is true.

    Args:
        backend (str): How the rows are held.
    """
    top, looping, inner, part = (
        Constructor(name) for name in ("CutTop", "CutLoop", "CutInner", "CutPart")
    )
    specs = {
        _symbol("cut_f", 2): SpecificationBuilder()
        .argument("a", looping)
        .argument("p", part)
        .suffix(top),
        _symbol("cut_g0", 1): SpecificationBuilder()
        .argument("a", looping)
        .suffix(looping),
        _symbol("cut_g1", 1): SpecificationBuilder()
        .argument("a", looping)
        .suffix(looping),
        _symbol("cut_h", 1): SpecificationBuilder()
        .argument("q", inner)
        .suffix(looping),
        _symbol("cut_q1", 0): SpecificationBuilder().suffix(inner),
        _symbol("cut_q2", 0): SpecificationBuilder().suffix(inner),
        _symbol("cut_p", 0): SpecificationBuilder().suffix(part),
    }
    costs = {
        "cut_f": (0, 1),
        "cut_g0": (0, 1),
        "cut_g1": (1, 1),
        "cut_h": (0, 1),
        "cut_q1": (1, 1),
        "cut_q2": (4, 1),
        "cut_p": (2, 1),
    }
    space = Synthesizer(specs).construct_solution_space(top)
    algebra = priced_by_name(costs, 2)
    caps = (5, 8)
    free = vector_cost_table(space, algebra, caps, backend=backend)
    tight = vector_cost_table(space, algebra, caps, backend=backend, start=top)
    assert_rows_equal(
        free.row(looping),
        cut_expansion_vectors(space, looping, algebra, caps),
        free.exact,
        "the full row",
    )
    cut = 0
    for nonterminal in space.nonterminals():
        full, kept = free.row(nonterminal), tight.row(nonterminal)
        assert set(kept) <= set(full), nonterminal
        assert all(kept[vector] == full[vector] for vector in kept), (
            nonterminal,
            kept,
            full,
        )
        cut += len(full) - len(kept)
    assert tight.row(top) == free.row(top)
    assert len(tight.row(looping)) < len(free.row(looping)), (
        "the row on the cycle must lose vectors"
    )
    assert cut >= 5
    assert tight.of(looping, (5, 7)) == 0, "a vector no term of the start can use"


@pytest.mark.parametrize("backend", EVERY_BACKEND)
def test_a_tail_of_two_holes_is_multiplied_inside_the_room_its_clause_leaves(backend):
    """A clause of three holes that passes a cap: its tail's product, far past the 64-bit range at the caps, is never needed.

    Args:
        backend (str): How the rows are held.
    """
    sorts, specs, names = doubling_tower(9)
    head, first, second, third = (
        Constructor(name) for name in ("TailHead", "TailB", "TailC", "TailD")
    )
    costs = dict.fromkeys(names, (0, 0, 0))
    specs[_symbol("tail_f", 3)] = (
        SpecificationBuilder()
        .argument("b", first)
        .argument("c", second)
        .argument("d", third)
        .suffix(head)
    )
    specs[_symbol("tail_stop", 0)] = SpecificationBuilder().suffix(head)
    specs[_symbol("tail_b", 0)] = SpecificationBuilder().suffix(first)
    specs[_symbol("tail_c", 1)] = (
        SpecificationBuilder().argument("t", sorts[9]).suffix(second)
    )
    specs[_symbol("tail_d", 1)] = (
        SpecificationBuilder().argument("t", sorts[9]).suffix(third)
    )
    costs.update(
        {
            "tail_f": (0, 0, 1),
            "tail_stop": (0, 0, 1),
            "tail_b": (1, 0, 0),
            "tail_c": (3, 0, 0),
            "tail_d": (0, 3, 0),
        }
    )
    space = Synthesizer(specs).construct_solution_space(head)
    algebra = priced_by_name(costs, 3)
    table = vector_cost_table(space, algebra, (3, 3, 1), backend=backend)
    assert table.row(head) == pytest.approx({(0, 0, 1): 1})
    assert float(math.log(table.of(second, (3, 0, 0)))) == pytest.approx(
        512 * math.log(3), rel=1e-12
    )


def test_a_box_too_large_for_the_packed_rows_is_refused_by_name():
    """The packed rows keep a byte per code of the box, and say so where the box is past that."""
    with pytest.raises(ValueError, match="a byte per code"):
        _PackedRows((30, 12, 10**9))
    assert _PackedRows((30, 12, 1200)).cap_code == 30 * 25 * 2401 + 12 * 2401 + 1200
