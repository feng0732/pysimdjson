"""Regression tests for O(1) Array subscript access.

The DOM ``array::at()`` walk restarts from the first child on every call, so
repeated indexing used to be quadratic (and negative indices, normalized to a
large positive position, were the worst case). The Array proxy now keeps a
lazily built tape-position table. These tests lock in the observable behavior
of that fast path, including negative indices, nested arrays, and proxy
lifetime. Performance thresholds are checked by the benchmark harness, not
here, to keep the suite deterministic.
"""
import gc
import json
import weakref

import pytest

import simdjson


def _range_array(parser, n):
    return parser.parse(json.dumps(list(range(n))))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 63, 64, 65, 1000, 20000])
def test_repeated_positive_and_negative_index_matches_list(parser, n):
    values = list(range(n))
    doc = _range_array(parser, n)
    # The first access lazily builds the position table.
    assert doc[0] == values[0] if n else True
    for i in range(n):
        assert doc[i] == values[i]
        assert doc[-n + i] == values[i]
    # Repeated access after the table is warm must keep agreeing.
    for i in (0, n // 2, n - 1, n // 3, 2 * n // 3):
        if n:
            assert doc[i] == values[i]
            assert doc[-i - 1] == values[n - i - 1]


def _as_python(value, expected):
    # Container subscripts return fresh proxies on every access (as before);
    # compare through the recursive conversion instead of proxy identity.
    if isinstance(expected, list):
        return value.as_list()
    if isinstance(expected, dict):
        return value.as_dict()
    return value


def test_index_cache_with_nested_and_mixed_elements(parser):
    values = [
        0, -1, 18446744073709551615, 1.25, "héllo", True, False, None,
        [1, 2, [3, 4]], {"a": [10, 20], "b": {"c": 30}},
    ] * 200
    doc = parser.parse(json.dumps(values))
    assert doc[0] == values[0]  # build table
    n = len(values)
    for i, expected in enumerate(values):
        assert _as_python(doc[i], expected) == expected
        assert _as_python(doc[-n + i], expected) == expected


def test_index_cache_random_order(parser):
    import random
    n = 5000
    values = list(range(n))
    doc = _range_array(parser, n)
    rng = random.Random(7)
    for _ in range(20000):
        idx = rng.randrange(-n, n)
        assert doc[idx] == values[idx if idx >= 0 else idx + n]


def test_index_cache_survives_parser_reuse_and_destruction():
    parser = simdjson.Parser()
    doc = parser.parse(json.dumps([{"value": i} for i in range(2000)]))
    assert doc[0]["value"] == 0  # build the root position table
    assert doc[-1]["value"] == 1999
    ref = weakref.ref(parser)
    parser.parse(b"[2, 3, 4]")
    parser.parse(b'{"replacement": true}')
    del parser
    gc.collect()
    assert ref() is None
    assert doc[1234]["value"] == 1234
    assert doc[-1234]["value"] == 2000 - 1234
    assert doc[-1]["value"] == 1999
    assert doc[-3:] == [{"value": 1997}, {"value": 1998}, {"value": 1999}]


def test_index_cache_independent_per_array_proxy(parser):
    root = parser.parse(json.dumps([list(range(50)) for _ in range(500)]))
    for i in range(500):
        child = root[i]
        assert child[0] == 0  # build this child's own table
        assert child[-1] == 49
        assert child[25] == 25
    # Root table still serves its own indices.
    assert root[499][-1] == 49


@pytest.mark.parametrize("key", [0.0, 1.5, "0", None, object()])
def test_index_cache_invalid_key_type_unchanged(parser, key):
    doc = parser.parse(b"[10, 20]")
    with pytest.raises(TypeError):
        doc[key]


@pytest.mark.parametrize("key", [2, -3, 2**40, -(2**40), 2**100, -(2**100)])
def test_index_cache_bounds_unchanged(parser, key):
    doc = parser.parse(b"[10, 20]")
    with pytest.raises(IndexError):
        doc[key]


def test_index_cache_does_not_change_iteration_or_slicing(parser):
    values = list(range(1000))
    doc = _range_array(parser, 1000)
    assert doc[500] == 500  # build cache
    assert list(doc) == values
    assert doc[:] == values
    assert doc[::2] == values[::2]
    assert doc[::-1] == values[::-1]
    assert doc[-200:] == values[-200:]
