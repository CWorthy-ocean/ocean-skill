"""Tests for :mod:`ocean_metrics.suites.pages`: expanding a suite into pages.

Pure and fast -- no catalog, no real data. ``extrema._native_time_index`` is
monkeypatched to a small, fixed index (Jan-Mar 2010), the same stub pattern
``tests/test_extrema.py`` uses, since resolving ``latest``/``month: run`` and the
injected time windows is the one place :func:`~ocean_metrics.suites.pages.expand`
reads anything at all -- and even that read is coordinate-only.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ocean_metrics.config import SuiteConfig
from ocean_metrics.suites import pages as P

INDEX = pd.date_range("2010-01-05", periods=10, freq="7D")  # Jan 5 .. Mar 9, 2010


@pytest.fixture(autouse=True)
def _time_index(monkeypatch):
    monkeypatch.setattr(
        "ocean_metrics.extrema._native_time_index", lambda source: INDEX
    )


def _suite(pages, **top):
    return SuiteConfig.model_validate({"name": "t", "pages": pages, **top})


# -- schema validation ----------------------------------------------------------------


def test_no_pages_is_a_schema_error():
    with pytest.raises(Exception):  # pydantic ValidationError
        SuiteConfig.model_validate({"name": "t", "pages": []})


def test_a_page_needs_exactly_one_kind():
    with pytest.raises(Exception):
        SuiteConfig.model_validate(
            {"name": "t", "pages": [{"title": "x", "field": {}, "compare": {}}]}
        )
    with pytest.raises(Exception):
        SuiteConfig.model_validate({"name": "t", "pages": [{"title": "x"}]})


def test_defaults_test_must_be_a_single_source():
    with pytest.raises(Exception):
        SuiteConfig.model_validate(
            {
                "name": "t",
                "defaults": {"test": ["a", "b"]},
                "pages": [{"title": "x", "field": {"variables": ["temperature"]}}],
            }
        )


def test_catalog_search_paths_defaults_to_empty_list():
    suite = _suite([{"title": "x", "field": {"variables": ["temperature"]}}])
    assert suite.catalog_search_paths == []


def test_catalog_search_paths_accepts_absolute_relative_and_home_paths():
    suite = _suite(
        [{"title": "x", "field": {"variables": ["temperature"]}}],
        catalog_search_paths=["/abs/dir", "rel/dir", "~/dir"],
    )
    assert suite.catalog_search_paths == ["/abs/dir", "rel/dir", "~/dir"]


def test_catalog_search_paths_rejects_blank_entries():
    with pytest.raises(Exception):
        _suite(
            [{"title": "x", "field": {"variables": ["temperature"]}}],
            catalog_search_paths=[""],
        )


def test_cache_dir_defaults_to_none():
    suite = _suite([{"title": "x", "field": {"variables": ["temperature"]}}])
    assert suite.cache_dir is None


def test_cache_dir_accepts_absolute_relative_and_home_paths():
    for entry in ("/abs/dir", "rel/dir", "~/dir"):
        suite = _suite(
            [{"title": "x", "field": {"variables": ["temperature"]}}],
            cache_dir=entry,
        )
        assert suite.cache_dir == entry


def test_cache_dir_rejects_blank():
    with pytest.raises(Exception):
        _suite(
            [{"title": "x", "field": {"variables": ["temperature"]}}],
            cache_dir="   ",
        )


# -- for_each --------------------------------------------------------------------------


def test_for_each_product_order_and_count():
    suite = _suite(
        [
            {
                "title": "{a}-{b}",
                "for_each": {"a": [1, 2], "b": ["x", "y"]},
                "field": {"variables": ["temperature"], "select": {"depth": "surface"}},
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert [p.title for p in out] == ["1-x", "1-y", "2-x", "2-y"]


def test_whole_object_placeholder_keeps_the_list_type():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"depth": "{depths}"},
                },
            }
        ],
        defaults={"test": "stub", "depths": ["surface", 100]},
    )
    out = P.expand(suite)
    assert out[0].kwargs["select"]["depth"] == ["surface", 100]
    assert isinstance(out[0].kwargs["select"]["depth"], list)


def test_for_each_defaults_collision_is_a_schema_error():
    suite = _suite(
        [
            {
                "title": "x",
                "for_each": {"depths": ["surface"]},
                "field": {"variables": ["temperature"], "select": {}},
            }
        ],
        defaults={"test": "stub", "depths": ["surface", 100]},
    )
    with pytest.raises(ValueError, match="collide"):
        P.expand(suite)


def test_unknown_placeholder_names_the_page():
    suite = _suite(
        [{"title": "{nope}", "field": {"variables": ["temperature"], "select": {}}}],
        defaults={"test": "stub"},
    )
    with pytest.raises(ValueError, match="nope"):
        P.expand(suite)


# -- month: run ------------------------------------------------------------------------


def test_month_run_lists_every_calendar_month():
    suite = _suite(
        [
            {
                "title": "{month.name} {month.year}",
                "for_each": {"month": "run"},
                "compare": {
                    "reference": ["woa23_nitrate_month{month.mm}"],
                    "variables": ["nitrate"],
                    "select": {
                        "test": {"time": "{month.window}"},
                        "reference": {},
                    },
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert [p.title for p in out] == ["January 2010", "February 2010", "March 2010"]
    assert out[0].kwargs["reference"] == ["woa23_nitrate_month01"]


def test_month_run_last_n_keeps_the_tail():
    suite = _suite(
        [
            {
                "title": "{month.name}",
                "for_each": {"month": {"run": {"last": 1}}},
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {"test": {"time": "{month.window}"}, "reference": {}},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert [p.title for p in out] == ["March"]


def test_month_window_end_is_inclusive_last_day():
    suite = _suite(
        [
            {
                "title": "{month.window}",
                "for_each": {"month": {"run": {"last": 1}}},
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {"test": {"time": "{month.window}"}, "reference": {}},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    window = out[0].kwargs["select"]["test"]["time"]
    assert window == {"min": "2010-03-01T00:00:00", "max": "2010-03-31T23:59:59"}


def test_depth_label_formats_with_units():
    suite = _suite(
        [
            {
                "title": "at {depth.label}",
                "for_each": {"depth": "{depths}"},
                "field": {"variables": ["temperature"], "select": {"depth": "{depth}"}},
            }
        ],
        defaults={"test": "stub", "depths": ["surface", 100]},
    )
    out = P.expand(suite)
    assert [p.title for p in out] == ["at surface", "at 100 m"]
    assert out[0].kwargs["select"]["depth"] == "surface"
    assert out[1].kwargs["select"]["depth"] == 100  # stays an int, not "100"


def test_literal_braces_survive():
    suite = _suite(
        [
            {
                "title": "{{literal}} {a}",
                "for_each": {"a": [1]},
                "field": {"variables": ["temperature"], "select": {}},
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].title == "{literal} 1"


# -- time: latest ----------------------------------------------------------------------


def test_latest_resolves_to_the_index_last_value_no_method_key():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"depth": "surface", "time": "latest"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].kwargs["select"]["time"] == INDEX[-1].isoformat()
    assert "method" not in out[0].kwargs["select"]


def test_latest_page_is_cached_pinned_to_the_resolved_step():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"depth": "surface", "time": "latest"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    # cache=True is safe here precisely because the resolved value above is baked
    # into the cache key: a rerun against an unchanged run's-end hits, and a
    # rerun once the run has moved recomputes under a different key.
    assert out[0].cache is True


# -- window injection & the cache flag -------------------------------------------------
#
# The cache flag follows one rule (see "Caching" in docs/guide/suites.md): cache whenever the
# test lane's time selection is *pinned* to the run's own last step -- so its key
# changes the moment that step does -- or *closed* against the run's current time axis:
# selects at least one step, none of them the run's current last step, and would select
# exactly the same steps with one more step appended or its own last step taken away.


def test_a_field_page_with_no_time_key_gets_the_whole_run_window():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {"variables": ["temperature"], "select": {"depth": "surface"}},
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].kwargs["select"]["time"] == {
        "min": INDEX[0].isoformat(),
        "max": INDEX[-1].isoformat(),
    }
    # pinned: the injected window's own "max" is the run's last step, so its key
    # changes the moment that step does.
    assert out[0].cache is True


def test_a_completed_woa_month_page_keeps_caching_and_the_open_month_now_does_too():
    suite = _suite(
        [
            {
                "title": "{month.name}",
                "for_each": {"month": "run"},
                "compare": {
                    "reference": ["woa23_nitrate_month{month.mm}"],
                    "variables": ["nitrate"],
                    "select": {"test": {"time": "{month.window}"}, "reference": {}},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    by_title = {p.title: p for p in out}
    assert by_title["January"].cache is True
    assert by_title["February"].cache is True
    # March's own window still only ever selects what the run actually has (Mar 2
    # and Mar 9) -- closed against a *contiguous* window would be wrong here, since
    # the window's nominal "max" (Mar 31) is well past the run's end, but the run's
    # last recorded step (Mar 9) is what is actually selected, so it stays uncached.
    assert by_title["March"].cache is False


def test_a_field_page_for_each_month_gets_the_same_open_month_treatment():
    suite = _suite(
        [
            {
                "title": "{month.name}",
                "for_each": {"month": "run"},
                "field": {
                    "variables": ["temperature"],
                    "select": {"time": "{month.window}"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    by_title = {p.title: p for p in out}
    assert by_title["January"].cache is True
    assert by_title["February"].cache is True
    assert by_title["March"].cache is False


def test_a_compare_page_with_no_select_gets_the_whole_run_window():
    suite = _suite(
        [
            {
                "title": "glodap",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "aggregate": {"time": "mean"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].kwargs["select"]["test"]["time"] == {
        "min": INDEX[0].isoformat(),
        "max": INDEX[-1].isoformat(),
    }
    assert out[0].cache is True


def test_a_pair_spec_test_lane_explicitly_null_is_treated_as_no_time_key():
    suite = _suite(
        [
            {
                "title": "x",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {"test": None, "reference": {}},
                    "aggregate": {"time": "mean"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)  # does not raise
    assert out[0].kwargs["select"]["test"]["time"] == {
        "min": INDEX[0].isoformat(),
        "max": INDEX[-1].isoformat(),
    }
    assert out[0].cache is True


def test_a_flat_compare_select_with_no_time_key_is_never_cached():
    # a flat (non-paired) select narrows both lanes at once, so it is never
    # rewritten the way a pair-spec's test lane is -- only checked.
    suite = _suite(
        [
            {
                "title": "x",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {"depth": "surface"},
                    "aggregate": {"time": "mean"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].kwargs["select"] == {"depth": "surface"}  # untouched
    assert out[0].cache is False


def test_a_flat_compare_window_inside_the_run_is_cached():
    suite = _suite(
        [
            {
                "title": "x",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {"time": {"min": "2010-01-05", "max": "2010-01-26"}},
                    "aggregate": {"time": "mean"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is True


def test_a_flat_compare_window_reaching_the_last_step_is_not_cached():
    suite = _suite(
        [
            {
                "title": "x",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {"time": {"min": "2010-03-01", "max": "2010-03-09"}},
                    "aggregate": {"time": "mean"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is False


def test_a_period_containing_the_last_step_is_not_cached():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {"variables": ["temperature"], "select": {"time": "2010-03"}},
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is False


def test_a_period_well_before_the_last_step_is_cached():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {"variables": ["temperature"], "select": {"time": "2010-01"}},
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is True


def test_an_instant_nearest_matching_the_last_step_is_not_cached():
    # "2010-03-16" names no real step -- the nearest one is the run's own last
    # step (Mar 9), so this is exactly as unsafe to cache as asking for it by name.
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"time": "2010-03-16"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is False


def test_an_instant_well_inside_the_run_is_cached():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"time": "2010-01-12"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is True


def test_a_negative_index_tracking_the_tail_is_not_cached():
    # index=-2 names a *position*, which shifts to a different actual step once
    # the run gains (or loses) a step at the end.
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"time": {"index": -2}},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is False


def test_a_positive_index_range_from_the_start_is_cached():
    # positions 0 and 1 name the same two steps regardless of what happens at the
    # tail.
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"time": {"index": {"min": 0, "max": 2}}},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is True


def test_a_window_entirely_past_the_run_is_not_cached():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": ["temperature"],
                    "select": {"time": {"min": "2010-03-16", "max": "2010-03-23"}},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is False


def test_detide_pushes_the_cutoff_back_by_its_own_cutoff_period():
    # the same window, only the detide period differs: T=200h reaches back far
    # enough to catch Mar 2 (a week before the run's last step, Mar 9); a window
    # ending three weeks earlier (Feb 23) clears it either way.
    close_to_the_end = _suite(
        [
            {
                "title": "x",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {
                        "test": {"time": {"min": "2010-01-01", "max": "2010-03-02"}},
                        "reference": {},
                    },
                    "detide": {"T": 200},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    assert P.expand(close_to_the_end)[0].cache is False

    well_clear = _suite(
        [
            {
                "title": "x",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "select": {
                        "test": {"time": {"min": "2010-01-01", "max": "2010-02-23"}},
                        "reference": {},
                    },
                    "detide": {"T": 200},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    assert P.expand(well_clear)[0].cache is True


def test_times_fan_is_never_cached_even_with_no_select():
    # times= replaces whatever time entry select carried with its own per-bin
    # value at draw time (comparison._fanned_time_select) -- what actually gets
    # keyed is not what expand() resolved above, so nothing here can vouch for it.
    suite = _suite(
        [
            {
                "title": "x",
                "compare": {
                    "reference": ["glodap"],
                    "variables": ["alkalinity"],
                    "times": {"resample": "1MS", "reduce": "mean"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].cache is False


def test_a_shared_select_placeholder_is_not_mutated_across_pages():
    suite = _suite(
        [
            {"title": "a", "field": {"variables": ["temperature"], "select": "{sel}"}},
            {"title": "b", "field": {"variables": ["salinity"], "select": "{sel}"}},
        ],
        defaults={"test": "stub", "sel": {"depth": "surface", "time": "latest"}},
    )
    out = P.expand(suite)
    assert out[0].kwargs["select"]["time"] == INDEX[-1].isoformat()
    assert out[1].kwargs["select"]["time"] == INDEX[-1].isoformat()
    # each page resolved its own copy, not fighting over one shared dict
    assert out[0].kwargs["select"] is not out[1].kwargs["select"]
    # and the suite's own stored default was never written through
    assert suite.defaults["sel"]["time"] == "latest"


def test_suite_level_cache_false_forces_every_page():
    suite = _suite(
        [
            {
                "title": "{month.name}",
                "for_each": {"month": "run"},
                "compare": {
                    "reference": ["woa23_nitrate_month{month.mm}"],
                    "variables": ["nitrate"],
                    "select": {"test": {"time": "{month.window}"}, "reference": {}},
                },
            }
        ],
        defaults={"test": "stub"},
        cache=False,
    )
    out = P.expand(suite)
    assert all(p.cache is False for p in out)


# -- semantic checks -------------------------------------------------------------------


def test_a_calculate_spec_cannot_sit_beside_a_real_depth():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": [{"calculate": "mld", "method": "density_threshold"}],
                    "select": {"depth": 100},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    with pytest.raises(ValueError, match="vertical axis"):
        P.expand(suite)


def test_a_calculate_spec_at_the_surface_is_fine():
    suite = _suite(
        [
            {
                "title": "x",
                "field": {
                    "variables": [{"calculate": "mld", "method": "density_threshold"}],
                    "select": {"depth": "surface"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    P.expand(suite)  # does not raise


# -- reproducibility -------------------------------------------------------------------


def test_expand_is_json_serializable_and_deterministic():
    suite = _suite(
        [
            {
                "title": "{month.name} {depth.label}",
                "for_each": {"month": "run", "depth": "{depths}"},
                "compare": {
                    "reference": ["woa23_nitrate_month{month.mm}"],
                    "variables": ["nitrate"],
                    "select": {
                        "test": {"depth": "{depth}", "time": "{month.window}"},
                        "reference": {"depth": "{depth}"},
                    },
                },
            }
        ],
        defaults={"test": "stub", "depths": ["surface", 100]},
    )
    out1 = P.expand(suite)
    out2 = P.expand(suite)
    dicts1 = [p.as_dict() for p in out1]
    dicts2 = [p.as_dict() for p in out2]
    assert json.dumps(dicts1, sort_keys=True) == json.dumps(dicts2, sort_keys=True)


# -- pinning size/zoom/figsize to the page when pdf: true ------------------------------


def test_zoom_is_pinned_to_page_and_warned_once_when_pdf_is_on():
    suite = _suite(
        [
            {"title": "a", "field": {"variable": "temperature"}},
            {"title": "b", "field": {"variable": "salinity"}},
        ],
        defaults={"test": "stub", "plot": {"zoom": 1.5}},
    )
    assert suite.pdf  # default
    with pytest.warns(UserWarning, match=r"zoom=1\.5.*ignored"):
        out = P.expand(suite)

    assert [p.plot for p in out] == [{"size": "page"}, {"size": "page"}]


def test_zoom_is_untouched_when_pdf_is_false():
    suite = _suite(
        [{"title": "a", "field": {"variable": "temperature"}}],
        defaults={"test": "stub", "plot": {"zoom": 1.5}},
        pdf=False,
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = P.expand(suite)  # no warning raised

    assert out[0].plot == {"zoom": 1.5}


def test_per_page_figsize_is_pinned_and_warned_independently_of_defaults_zoom():
    suite = _suite(
        [
            {
                "title": "a",
                "field": {"variable": "temperature"},
                "plot": {"figsize": [12, 3]},
            },
            {"title": "b", "field": {"variable": "salinity"}},
        ],
        defaults={"test": "stub", "plot": {"zoom": 1.5}},
    )
    with pytest.warns(UserWarning) as caught:
        out = P.expand(suite)

    messages = {str(w.message) for w in caught.list}
    assert any("figsize=[12, 3]" in m for m in messages)
    assert any("zoom=1.5" in m for m in messages)
    # each distinct kwarg warns once across the whole suite, not once per page
    assert sum("zoom=1.5" in m for m in messages) == 1
    assert sum("figsize=" in m for m in messages) == 1
    assert out[0].plot == {"size": "page"}
    assert out[1].plot == {"size": "page"}


# -- then: a field page's method chain -------------------------------------------------


def _then_suite(then, *, select=None, aggregate=None, variables=None):
    field = {
        "variables": variables or ["alkalinity"],
        "select": select or {"depth": "surface", "time": "2010-01-19"},
    }
    if aggregate is not None:
        field["aggregate"] = aggregate
    return _suite(
        [{"title": "x", "field": field, "then": then}],
        defaults={"test": "stub"},
    )


def test_normalize_step_accepts_bare_scalar_and_dict_forms():
    assert P._normalize_step("extremum", title="t") == {
        "name": "extremum",
        "kwargs": {"kind": "max"},
    }
    assert P._normalize_step({"extremum": "min"}, title="t") == {
        "name": "extremum",
        "kwargs": {"kind": "min"},
    }
    assert P._normalize_step({"extremum": {"kind": "min"}}, title="t") == {
        "name": "extremum",
        "kwargs": {"kind": "min"},
    }
    assert P._normalize_step({"series": {"variables": ["a", "b"]}}, title="t") == {
        "name": "series",
        "kwargs": {"variables": ["a", "b"]},
    }


def test_normalize_step_rejects_an_unknown_step():
    with pytest.raises(ValueError, match="not a known step"):
        P._normalize_step("bogus", title="t")


def test_normalize_step_rejects_an_unknown_kwarg():
    with pytest.raises(ValueError, match="extra"):
        P._normalize_step({"extremum": {"kinds": "min"}}, title="t")


def test_normalize_step_rejects_time_latest_inside_series():
    with pytest.raises(ValueError, match="then: step"):
        P._normalize_step({"series": {"time": "latest"}}, title="t")


def test_config_rejects_an_unknown_step_name():
    with pytest.raises(Exception):
        SuiteConfig.model_validate(
            {
                "name": "t",
                "defaults": {"test": "stub"},
                "pages": [
                    {"title": "x", "field": {"variables": ["a"]}, "then": ["bogus"]}
                ],
            }
        )


def test_config_rejects_then_on_a_compare_page():
    with pytest.raises(Exception, match="field: pages"):
        SuiteConfig.model_validate(
            {
                "name": "t",
                "pages": [
                    {
                        "title": "x",
                        "compare": {
                            "test": "stub",
                            "reference": ["ref"],
                            "variables": ["x"],
                        },
                        "then": ["extremum"],
                    }
                ],
            }
        )


def test_expand_applies_placeholders_inside_then():
    suite = _suite(
        [
            {
                "title": "{variable}",
                "for_each": {"variable": ["alkalinity"]},
                "field": {
                    "variables": ["{variable}"],
                    "select": {"depth": "surface", "time": "2010-01-19"},
                },
                "then": [
                    {"extremum": "min"},
                    {"series": {"variables": ["{variable}"]}},
                ],
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert out[0].steps[1]["kwargs"]["variables"] == ["alkalinity"]


def test_then_chain_out_of_order_is_refused():
    suite = _then_suite([{"series": {}}, {"extremum": "min"}])
    with pytest.raises(ValueError, match="check the step order"):
        P.expand(suite)


def test_then_refuses_a_multi_variable_page():
    suite = _then_suite(
        [{"extremum": "min"}], variables=["alkalinity", "dissolved_inorganic_carbon"]
    )
    with pytest.raises(ValueError, match="builds 2 members"):
        P.expand(suite)


def test_then_extremum_needs_an_explicit_time():
    suite = _then_suite([{"extremum": "min"}], select={"depth": "surface"})
    with pytest.raises(ValueError, match=r"explicit select\.time"):
        P.expand(suite)


def test_then_extremum_time_range_is_accepted_without_pad_resolution():
    suite = _then_suite(
        [{"extremum": "min"}, {"series": {}}],
        select={"depth": "surface", "time": {"min": "2010-01-01", "max": "2010-02-01"}},
    )
    out = P.expand(suite)
    assert out[0].steps[1]["kwargs"] == {}  # left for Extremum.series()'s own default


def test_then_extremum_needs_an_explicit_vertical_key():
    suite = _then_suite([{"extremum": "min"}], select={"time": "2010-01-19"})
    with pytest.raises(ValueError, match="explicit vertical key"):
        P.expand(suite)


def test_then_extremum_with_a_time_collapsing_aggregate_is_allowed():
    suite = _then_suite(
        [{"extremum": "min"}],
        select={"depth": "surface"},
        aggregate={"time": "mean"},
    )
    out = P.expand(suite)
    assert out[0].steps == [{"name": "extremum", "kwargs": {"kind": "min"}}]


def test_then_series_window_resolves_to_a_literal_for_a_fixed_snapshot():
    suite = _then_suite(
        [{"extremum": "min"}, {"series": {"pad": 1}}],
        select={"depth": "surface", "time": "2010-01-19"},
    )
    out = P.expand(suite)
    series_kwargs = out[0].steps[1]["kwargs"]
    assert series_kwargs["time"] == {
        "min": "2010-01-12 00:00:00",
        "max": "2010-01-26 00:00:00",
    }
    assert series_kwargs["cache"] is True  # well inside the record, not an open window


def test_then_series_window_reaching_latest_is_marked_uncached():
    suite = _then_suite(
        [{"extremum": "min"}, {"series": {}}],
        select={"depth": "surface", "time": "latest"},
    )
    out = P.expand(suite)
    # The locator field's own page-level flag caches: "latest" is pinned to the
    # resolved step (see "Caching" in docs/guide/suites.md), so its key changes the
    # moment that step does. The nested series step is a different question --
    # its own padded window reaches the run's current end, so *that* stays
    # uncached regardless of the outer page's own flag.
    assert out[0].cache is True
    assert out[0].steps[1]["kwargs"]["cache"] is False


def test_then_series_explicit_time_is_left_alone():
    suite = _then_suite(
        [{"extremum": "min"}, {"series": {"time": "2010-02-02"}}],
        select={"depth": "surface", "time": "2010-01-19"},
    )
    out = P.expand(suite)
    assert out[0].steps[1]["kwargs"] == {"time": "2010-02-02"}


def test_expand_with_then_steps_is_json_serializable_and_deterministic():
    suite = _then_suite(
        [{"extremum": "min"}, {"series": {"variables": ["dissolved_inorganic_carbon"]}}]
    )
    out1 = P.expand(suite)
    out2 = P.expand(suite)
    dicts1 = [p.as_dict() for p in out1]
    dicts2 = [p.as_dict() for p in out2]
    assert json.dumps(dicts1, sort_keys=True) == json.dumps(dicts2, sort_keys=True)
    assert dicts1[0]["steps"][0] == {"name": "extremum", "kwargs": {"kind": "min"}}


def test_summary_pages_own_kwargs_are_pinned_too():
    # a summary page's sizing kwargs live directly on `summary:`, not `plot:` -- see
    # ocean_metrics.suites.pages.build, which forwards page.kwargs (not page.plot)
    # to om.summary().
    suite = _suite(
        [
            {
                "title": "a",
                "compare": {"test": "stub", "reference": ["ref"], "variables": ["x"]},
            },
            {"title": "overview", "summary": {"zoom": 2.0}},
        ],
        defaults={"test": "stub"},
    )
    with pytest.warns(UserWarning, match=r"zoom=2\.0.*ignored"):
        out = P.expand(suite)

    summary_page = next(p for p in out if p.kind == "summary")
    assert summary_page.kwargs["size"] == "page"
    assert "zoom" not in summary_page.kwargs


# -- section: text-only divider pages -------------------------------------------------


def test_a_section_page_validates_with_text_or_an_empty_string():
    suite = _suite(
        [
            {"title": "Part one", "section": "Some notes."},
            {"title": "Title only", "section": ""},
        ]
    )
    assert [p.kind for p in suite.pages] == ["section", "section"]
    assert [p.section for p in suite.pages] == ["Some notes.", ""]


def test_a_section_page_accepts_a_yaml_block_scalar():
    import yaml

    raw = yaml.safe_load(
        """
name: t
pages:
  - title: Part one
    section: >-
      Folded notes that
      run over two lines.
  - title: Part two
    section: |
      Literal line one.
      Literal line two.
"""
    )
    suite = SuiteConfig.model_validate(raw)
    assert suite.pages[0].section == "Folded notes that run over two lines."
    assert suite.pages[1].section == "Literal line one.\nLiteral line two.\n"


@pytest.mark.parametrize(
    "extra",
    [
        {"field": {"variables": ["temperature"]}},
        {"compare": {"reference": ["x"]}},
        {"summary": {}},
    ],
)
def test_a_section_cannot_share_a_page_with_another_kind(extra):
    with pytest.raises(Exception, match=r"exactly one of.*section"):
        SuiteConfig.model_validate(
            {"name": "t", "pages": [{"title": "x", "section": "notes", **extra}]}
        )


def test_a_bare_null_section_is_refused_with_a_hint_to_write_an_empty_string():
    with pytest.raises(Exception, match=r'section: ""'):
        SuiteConfig.model_validate(
            {"name": "t", "pages": [{"title": "Part one", "section": None}]}
        )


@pytest.mark.parametrize(
    ("extra", "key"),
    [
        ({"for_each": {"variable": ["a", "b"]}}, "for_each"),
        ({"then": ["extremum"]}, "then"),
        ({"plot": {"title": "x"}}, "plot"),
    ],
)
def test_a_section_refuses_for_each_then_and_plot_naming_the_page(extra, key):
    with pytest.raises(Exception, match=rf"Part one.*no {key}:"):
        SuiteConfig.model_validate(
            {
                "name": "t",
                "pages": [{"title": "Part one", "section": "notes", **extra}],
            }
        )


def test_a_section_with_an_empty_plot_is_fine():
    suite = _suite([{"title": "Part one", "section": "", "plot": {}}])
    assert suite.pages[0].kind == "section"


def test_pdf_images_defaults_to_lossless_and_accepts_jpeg():
    page = [{"title": "x", "field": {"variables": ["temperature"]}}]
    assert _suite(page).pdf_images == "lossless"
    assert _suite(page, pdf_images="jpeg").pdf_images == "jpeg"


def test_pdf_images_refuses_any_other_value():
    page = [{"title": "x", "field": {"variables": ["temperature"]}}]
    for bad in ("png", "JPEG", True, ""):
        with pytest.raises(Exception, match="pdf_images"):
            _suite(page, pdf_images=bad)


def test_expand_turns_a_section_into_a_templated_text_page_without_a_source():
    # no defaults.test at all: a divider reads no time axis and needs no source
    suite = _suite(
        [
            {
                "title": "Part: {region}",
                "section": "Everything below is {region}.\n\nSecond paragraph.",
            }
        ],
        defaults={"region": "the Pacific"},
    )
    (page,) = P.expand(suite)

    assert page.kind == "section"
    assert page.title == "Part: the Pacific"
    assert page.kwargs == {
        "text": "Everything below is the Pacific.\n\nSecond paragraph."
    }
    assert page.plot == {}
    assert page.steps == []
    assert page.cache is False
    json.dumps(page.as_dict())  # still JSON-serializable for the manifest


def test_a_sections_literal_braces_follow_the_usual_doubling_rule():
    suite = _suite([{"title": "Part", "section": "Use {{depth}} here."}])
    (page,) = P.expand(suite)
    assert page.kwargs["text"] == "Use {depth} here."


def test_an_unresolvable_placeholder_in_section_text_names_the_page():
    suite = _suite([{"title": "Part one", "section": "About {nope}."}])
    with pytest.raises(ValueError, match=r"Part one.*nope"):
        P.expand(suite)


def test_section_text_that_resolves_to_a_non_string_is_refused():
    suite = _suite(
        [{"title": "Part one", "section": "{depths}"}],
        defaults={"depths": ["surface", 100]},
    )
    with pytest.raises(ValueError, match=r"Part one.*must resolve to text"):
        P.expand(suite)


def test_defaults_plot_is_never_merged_into_or_warned_about_for_a_section():
    """A divider has no plot: ``defaults.plot`` neither leaks in nor trips the pin."""
    import warnings

    suite = _suite(
        [
            {"title": "Part one", "section": "notes"},
            {"title": "a", "field": {"variable": "temperature"}},
        ],
        defaults={"test": "stub", "plot": {"zoom": 1.5}},
    )
    assert suite.pdf
    with pytest.warns(UserWarning, match=r"zoom=1\.5.*ignored") as caught:
        out = P.expand(suite)

    # exactly one pin warning, from the field page, not the section ahead of it
    assert sum("zoom=1.5" in str(w.message) for w in caught.list) == 1
    assert out[0].kind == "section" and out[0].plot == {}
    assert out[1].plot == {"size": "page"}

    only_section = _suite(
        [{"title": "Part one", "section": "notes"}],
        defaults={"test": "stub", "plot": {"zoom": 1.5}},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (page,) = P.expand(only_section)
    assert page.plot == {}


def test_sections_keep_their_place_among_the_expanded_pages():
    suite = _suite(
        [
            {"title": "Part one", "section": ""},
            {
                "title": "{v}",
                "for_each": {"v": ["temperature", "salinity"]},
                "field": {"variables": ["{v}"]},
            },
            {"title": "Part two", "section": "notes"},
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert [(p.kind, p.title) for p in out] == [
        ("section", "Part one"),
        ("field", "temperature"),
        ("field", "salinity"),
        ("section", "Part two"),
    ]


def test_build_refuses_a_section_page():
    suite = _suite([{"title": "Part one", "section": "notes"}])
    (page,) = P.expand(suite)
    with pytest.raises(ValueError, match=r"Part one.*divider"):
        P.build(page)


# -- XY: / TS: pages ------------------------------------------------------------------
#
# A property-property plot: ``members:`` maps a label to one ``field()`` call, and
# ``expand`` resolves each into a kwargs dict. Only the member that reads
# ``defaults.test`` is pinned to the run (and cached by the field-page rule); every
# other member is passed through as written, unless it says ``window: run``.
# ``regions:`` is validated by ``ocean_metrics.xy.normalize_regions`` (worker C's
# module) -- tests that only need *some* regions use ``lenient_regions``, which swaps
# that for a recorder, so they do not depend on its validation rules; the two that
# exercise those rules for real say so.

_NWP = {"lon": {"min": 155.24, "max": 156.33}, "lat": {"min": 20.51, "max": 21.60}}
_SG = {"lon": {"min": 184.59, "max": 185.73}, "lat": {"min": 47.76, "max": 48.59}}


@pytest.fixture
def lenient_regions(monkeypatch):
    """Replace ``normalize_regions`` with a recorder that accepts anything."""
    calls = []
    monkeypatch.setattr(
        "ocean_metrics.xy.normalize_regions",
        lambda regions: calls.append(regions) or {},
        raising=False,
    )
    return calls


def _ts_members(**extra):
    return {
        "ROMS": {},
        "WOA23": {"source": ["woa_temperature_annual", "woa_salinity_annual"]},
        "GLORYS12": {
            "source": "glorys_climatology",
            "aggregate": {"time": "mean", "lon": "mean", "lat": "mean"},
        },
        **extra,
    }


def _xy_suite(kind="TS", *, page=None, plot=None, defaults=None, **top):
    body = {"members": _ts_members(), **(page or {})}
    return _suite(
        [{"title": "xy", kind: body, "plot": plot or {}}],
        defaults={"test": "stub", **(defaults or {})},
        **top,
    )


def test_a_ts_page_gives_the_test_member_the_default_source_and_whole_run_window():
    (page,) = P.expand(_xy_suite())
    assert page.kind == "TS"
    roms = page.kwargs["members"]["ROMS"]
    assert roms["source"] == "stub"  # defaults.test
    assert roms["variable"] == ["temperature", "salinity"]  # [y, x]
    assert roms["select"] == {
        "time": {"min": INDEX[0].isoformat(), "max": INDEX[-1].isoformat()}
    }
    assert roms["cache"] is True  # pinned: the window's max is the run's last step
    # TS is XY with x=salinity, y=temperature; the manifest records both
    assert (page.kwargs["x"], page.kwargs["y"]) == ("salinity", "temperature")
    assert page.cache is True


def test_an_xy_page_defaults_variables_to_y_then_x_and_renames_variables():
    suite = _xy_suite(
        "XY",
        page={
            "x": "phosphate",
            "y": "nitrate",
            "members": {
                "ROMS": {},
                "other": {"source": "elsewhere", "variables": ["nitrate", "phosphate"]},
            },
        },
    )
    (page,) = P.expand(suite)
    assert page.kind == "XY"
    members = page.kwargs["members"]
    assert members["ROMS"]["variable"] == ["nitrate", "phosphate"]
    assert members["other"]["variable"] == ["nitrate", "phosphate"]
    assert "variables" not in members["other"]
    assert (page.kwargs["x"], page.kwargs["y"]) == ("phosphate", "nitrate")


def test_an_xy_page_keeps_member_order_and_the_rest_of_each_members_kwargs():
    members = {
        "ROMS": {"select": {"depth": 100}, "qc": {"range": [-2, 40]}},
        "WOA23": {"source": "woa"},
    }
    (page,) = P.expand(_xy_suite(page={"members": members}))
    got = page.kwargs["members"]
    assert list(got) == ["ROMS", "WOA23"]
    assert got["ROMS"]["qc"] == {"range": [-2, 40]}
    assert got["ROMS"]["select"]["depth"] == 100  # kept beside the injected window
    assert "time" in got["ROMS"]["select"]


def test_time_latest_on_the_test_member_resolves_to_the_last_step():
    page_members = {"ROMS": {"select": {"depth": "surface", "time": "latest"}}}
    (page,) = P.expand(_xy_suite(page={"members": page_members}))
    roms = page.kwargs["members"]["ROMS"]
    assert roms["select"] == {"depth": "surface", "time": INDEX[-1].isoformat()}
    assert roms["cache"] is True  # pinned to the resolved step


def test_a_null_member_is_the_same_as_an_empty_one():
    (page,) = P.expand(_xy_suite(page={"members": {"ROMS": None}}))
    roms = page.kwargs["members"]["ROMS"]
    assert roms["source"] == "stub" and "time" in roms["select"]


def test_reference_members_are_passed_through_with_no_run_window():
    (page,) = P.expand(_xy_suite())
    woa = page.kwargs["members"]["WOA23"]
    glorys = page.kwargs["members"]["GLORYS12"]
    # a climatology's time axis is not the run's: nothing is injected, nothing renamed
    assert woa == {
        "source": ["woa_temperature_annual", "woa_salinity_annual"],
        "variable": ["temperature", "salinity"],
        "cache": True,
    }
    assert "select" not in glorys
    assert glorys["aggregate"] == {"time": "mean", "lon": "mean", "lat": "mean"}


def test_a_reference_member_keeps_its_own_time_selection_verbatim():
    ref = {"source": "woa", "select": {"time": "latest"}}
    (page,) = P.expand(_xy_suite(page={"members": {"ROMS": {}, "WOA23": ref}}))
    # "latest" means the run's last step, which is the test member's business only
    assert page.kwargs["members"]["WOA23"]["select"] == {"time": "latest"}


def test_window_run_gives_a_reference_member_the_runs_literal_span():
    members = {"ROMS": {}, "GLORYS": {"source": "glorys", "window": "run"}}
    (page,) = P.expand(_xy_suite(page={"members": members}))
    glorys = page.kwargs["members"]["GLORYS"]
    assert glorys["select"] == {
        "time": {"min": INDEX[0].isoformat(), "max": INDEX[-1].isoformat()}
    }
    assert "window" not in glorys  # a suite key, never a field() kwarg
    assert glorys["cache"] is True  # the literal window is part of the cache key


def test_window_run_keeps_the_members_other_select_keys():
    glorys = {"source": "glorys", "window": "run", "select": {"depth": 10}}
    (page,) = P.expand(_xy_suite(page={"members": {"G": glorys}}))
    assert page.kwargs["members"]["G"]["select"] == {
        "depth": 10,
        "time": {"min": INDEX[0].isoformat(), "max": INDEX[-1].isoformat()},
    }


def test_window_run_on_the_test_member_is_a_no_op():
    (plain,) = P.expand(_xy_suite(page={"members": {"ROMS": {}}}))
    (run,) = P.expand(_xy_suite(page={"members": {"ROMS": {"window": "run"}}}))
    assert run.kwargs["members"]["ROMS"] == plain.kwargs["members"]["ROMS"]


def test_window_run_with_a_time_select_is_refused():
    glorys = {"source": "glorys", "window": "run", "select": {"time": "latest"}}
    with pytest.raises(ValueError, match=r"member 'G'.*window: run.*one or the other"):
        P.expand(_xy_suite(page={"members": {"ROMS": {}, "G": glorys}}))


def test_window_run_without_defaults_test_is_refused():
    suite = _suite(
        [
            {
                "title": "xy",
                "TS": {"members": {"G": {"source": "glorys", "window": "run"}}},
            }
        ]
    )
    with pytest.raises(ValueError, match=r"member 'G'.*needs defaults.test"):
        P.expand(suite)


@pytest.mark.parametrize("bad", ["whole", "latest", True, {"min": "2010"}])
def test_window_accepts_only_run(bad):
    members = {"ROMS": {}, "G": {"source": "glorys", "window": bad}}
    with pytest.raises(ValueError, match=r"page 'xy': TS: member 'G': window:"):
        P.expand(_xy_suite(page={"members": members}))


def test_only_the_test_source_member_is_pinned_even_with_another_name():
    members = {"A": {"source": "stub"}, "B": {"source": "other"}}
    (page,) = P.expand(_xy_suite(page={"members": members}))
    assert "time" in page.kwargs["members"]["A"]["select"]
    assert "select" not in page.kwargs["members"]["B"]


def test_cache_flags_are_per_member_and_the_page_needs_all_of_them():
    closed = {"time": {"min": "2010-01-05", "max": "2010-01-26"}}
    (page,) = P.expand(
        _xy_suite(page={"members": _ts_members(ROMS={"select": closed})})
    )
    flags = {k: m["cache"] for k, m in page.kwargs["members"].items()}
    assert flags == {"ROMS": True, "WOA23": True, "GLORYS12": True}
    assert page.cache is True

    reaching_end = {"time": {"min": "2010-03-01", "max": "2010-03-09"}}
    members = _ts_members(ROMS={"select": reaching_end})
    (page,) = P.expand(_xy_suite(page={"members": members}))
    flags = {k: m["cache"] for k, m in page.kwargs["members"].items()}
    # the open window is the test member's alone; the climatologies still cache
    assert flags == {"ROMS": False, "WOA23": True, "GLORYS12": True}
    assert page.cache is False


def test_suite_level_cache_false_forces_every_member_off():
    (page,) = P.expand(_xy_suite(cache=False))
    assert [m["cache"] for m in page.kwargs["members"].values()] == [False] * 3
    assert page.cache is False


def test_detide_on_the_test_member_pushes_its_cutoff_back():
    window = {"time": {"min": "2010-01-01", "max": "2010-03-02"}}
    members = {"ROMS": {"select": window, "detide": {"T": 200}}}
    (page,) = P.expand(_xy_suite(page={"members": members}))
    assert page.kwargs["members"]["ROMS"]["cache"] is False


@pytest.mark.parametrize("key", ["cache", "label"])
def test_reserved_member_keys_are_refused(key):
    suite = _xy_suite(page={"members": {"ROMS": {key: "x"}}})
    with pytest.raises(ValueError, match=rf"member 'ROMS'.*{key}:"):
        P.expand(suite)


def test_an_unknown_page_key_is_refused_and_names_it():
    with pytest.raises(ValueError, match="bogus"):
        P.expand(_xy_suite(page={"bogus": 1}))


def test_a_member_without_a_source_and_no_defaults_test_is_refused():
    suite = _suite(
        [{"title": "xy", "TS": {"members": {"ROMS": {}}}}],
    )
    with pytest.raises(ValueError, match=r"member 'ROMS' has no source"):
        P.expand(suite)


def test_members_must_be_a_non_empty_mapping():
    for members in ({}, ["ROMS"], "ROMS"):
        with pytest.raises(ValueError, match="members"):
            P.expand(_xy_suite(page={"members": members}))
    with pytest.raises(ValueError, match="members"):
        P.expand(_suite([{"title": "xy", "TS": {}}], defaults={"test": "stub"}))


@pytest.mark.parametrize("extra", [{"x": "salinity"}, {"y": "temperature"}])
def test_x_and_y_are_refused_on_a_ts_page(extra):
    with pytest.raises(ValueError, match="TS: sets x=salinity and y=temperature"):
        P.expand(_xy_suite("TS", page=extra))


@pytest.mark.parametrize(
    ("given", "missing"),
    [({}, "['x', 'y']"), ({"x": "phosphate"}, "['y']"), ({"y": "nitrate"}, "['x']")],
)
def test_x_and_y_are_required_on_an_xy_page(given, missing):
    with pytest.raises(ValueError, match=rf"XY: needs x: and y:.*{missing}"):
        P.expand(_xy_suite("XY", page=given))


def test_an_xy_page_accepts_a_calculate_spec_for_x_or_y():
    y = {"calculate": "mld", "method": "density_threshold"}
    (page,) = P.expand(_xy_suite("XY", page={"x": "temperature", "y": y}))
    assert page.kwargs["y"] == y
    assert page.kwargs["members"]["ROMS"]["variable"] == [y, "temperature"]


def test_at_center_must_name_members():
    with pytest.raises(ValueError, match=r"at_center: \['WOA'\] not among"):
        P.expand(_xy_suite(page={"at_center": ["WOA"], "regions": {"a": _NWP}}))


def test_at_center_needs_regions():
    with pytest.raises(ValueError, match=r"at_center: needs regions"):
        P.expand(_xy_suite(page={"at_center": ["WOA23"]}))


def test_regions_are_validated_at_expand_and_stored_as_written(lenient_regions):
    regions = {"North West Pacific": _NWP, "Subpolar Gyre": _SG}
    suite = _xy_suite(page={"regions": regions, "at_center": ["WOA23"]})
    (page,) = P.expand(suite)
    assert lenient_regions == [regions]  # checked once, unexpanded
    assert page.kwargs["regions"] == regions
    assert list(page.kwargs["regions"]) == ["North West Pacific", "Subpolar Gyre"]
    assert page.kwargs["at_center"] == ["WOA23"]


def test_a_regions_error_is_reported_against_the_page(monkeypatch):
    def refuse(regions):
        raise ValueError("region 'a': no good")

    monkeypatch.setattr("ocean_metrics.xy.normalize_regions", refuse, raising=False)
    with pytest.raises(
        ValueError, match=r"page 'xy': TS: regions: region 'a': no good"
    ):
        P.expand(_xy_suite(page={"regions": {"a": _NWP}}))


def test_no_regions_leaves_the_key_none_and_never_calls_normalize(monkeypatch):
    def boom(regions):
        raise AssertionError("normalize_regions called without regions")

    monkeypatch.setattr("ocean_metrics.xy.normalize_regions", boom, raising=False)
    (page,) = P.expand(_xy_suite())
    assert page.kwargs["regions"] is None and page.kwargs["at_center"] == []


def test_valid_regions_pass_the_real_normalize_regions():
    # needs worker C's ocean_metrics.xy.normalize_regions (no stub)
    regions = {"North West Pacific": _NWP, "Subpolar Gyre": _SG}
    (page,) = P.expand(_xy_suite(page={"regions": regions}))
    assert list(page.kwargs["regions"]) == list(regions)


def test_a_bad_region_is_refused_at_expand_by_the_real_normalize_regions():
    # needs worker C's ocean_metrics.xy.normalize_regions (no stub): a region may only
    # constrain lon/lat, so a depth range is not a region
    bad = {"deep": {"depth": {"min": 0, "max": 100}}}
    with pytest.raises(ValueError, match=r"page 'xy': TS: regions:"):
        P.expand(_xy_suite(page={"regions": bad}))


def test_regions_and_annotations_can_be_shared_through_a_defaults_placeholder(
    lenient_regions,
):
    shared = {"North West Pacific": _NWP}
    notes = {"North West Pacific": {"STSW": [34.8, 28.0]}}
    suite = _suite(
        [
            {
                "title": "a",
                "TS": {"members": {"ROMS": {}}, "regions": "{pacific}"},
                "plot": {"annotations": "{notes}"},
            },
            {
                "title": "b",
                "XY": {
                    "members": {"ROMS": {}},
                    "x": "phosphate",
                    "y": "nitrate",
                    "regions": "{pacific}",
                },
            },
        ],
        defaults={"test": "stub", "pacific": shared, "notes": notes},
    )
    a, b = P.expand(suite)
    # an exact placeholder keeps the dict's type, and each page gets its own copy
    assert a.kwargs["regions"] == shared and isinstance(a.kwargs["regions"], dict)
    assert b.kwargs["regions"] == shared
    assert a.kwargs["regions"] is not b.kwargs["regions"]
    assert a.kwargs["regions"] is not suite.defaults["pacific"]
    assert a.plot["annotations"] == notes


def test_a_shared_member_select_placeholder_is_not_mutated_across_pages():
    suite = _suite(
        [
            {"title": "a", "TS": {"members": {"ROMS": {"select": "{sel}"}}}},
            {"title": "b", "TS": {"members": {"ROMS": {"select": "{sel}"}}}},
        ],
        defaults={"test": "stub", "sel": {"depth": "surface", "time": "latest"}},
    )
    a, b = P.expand(suite)
    assert a.kwargs["members"]["ROMS"]["select"]["time"] == INDEX[-1].isoformat()
    assert (
        a.kwargs["members"]["ROMS"]["select"]
        is not b.kwargs["members"]["ROMS"]["select"]
    )
    assert suite.defaults["sel"]["time"] == "latest"


def test_for_each_month_run_fans_an_xy_page_over_the_runs_months():
    suite = _suite(
        [
            {
                "title": "T-S {month.name}",
                "for_each": {"month": "run"},
                "TS": {
                    "members": {
                        "ROMS": {"select": {"time": "{month.window}"}},
                        "WOA23": {"source": "woa_month{month.mm}"},
                    }
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert [p.title for p in out] == ["T-S January", "T-S February", "T-S March"]
    assert [p.kind for p in out] == ["TS", "TS", "TS"]
    assert out[1].kwargs["members"]["ROMS"]["select"]["time"] == {
        "min": "2010-02-01T00:00:00",
        "max": "2010-02-28T23:59:59",
    }
    assert out[1].kwargs["members"]["WOA23"]["source"] == "woa_month02"
    # January and February are over; March holds the run's last step
    assert [p.kwargs["members"]["ROMS"]["cache"] for p in out] == [True, True, False]


def test_for_each_over_a_literal_list_templates_the_variables():
    suite = _suite(
        [
            {
                "title": "{v}",
                "for_each": {"v": ["nitrate", "oxygen"]},
                "XY": {
                    "members": {"ROMS": {}},
                    "x": "phosphate",
                    "y": "{v}",
                },
            }
        ],
        defaults={"test": "stub"},
    )
    out = P.expand(suite)
    assert [p.kwargs["y"] for p in out] == ["nitrate", "oxygen"]
    assert out[1].kwargs["members"]["ROMS"]["variable"] == ["oxygen", "phosphate"]


def test_then_is_refused_on_an_xy_or_ts_page():
    for kind in ("XY", "TS"):
        with pytest.raises(
            Exception, match=rf"then: is only supported on field.*{kind}"
        ):
            _suite(
                [
                    {
                        "title": "x",
                        kind: {"members": {"ROMS": {}}},
                        "then": ["extremum"],
                    }
                ]
            )


def test_a_page_cannot_be_both_xy_and_ts_or_either_beside_another_kind():
    members = {"members": {"ROMS": {}}}
    for pair in (("XY", "TS"), ("TS", "field"), ("XY", "compare")):
        page = {"title": "x", **{kind: members for kind in pair}}
        with pytest.raises(Exception, match=r"exactly one of .*XY:/TS:"):
            _suite([page])


def test_plot_defaults_are_merged_into_and_pinned_for_an_xy_page():
    suite = _xy_suite(
        plot={"colors": {"ROMS": "black"}},
        defaults={"plot": {"ncols": 3, "zoom": 1.5}},
    )
    with pytest.warns(UserWarning, match=r"zoom=1\.5.*ignored"):
        (page,) = P.expand(suite)
    assert page.plot == {"ncols": 3, "colors": {"ROMS": "black"}, "size": "page"}


def test_expand_of_an_xy_page_is_json_serializable_and_deterministic(lenient_regions):
    suite = _xy_suite(
        page={
            "regions": {"North West Pacific": _NWP, "Subpolar Gyre": _SG},
            "at_center": ["WOA23"],
        },
        plot={"annotations": {"North West Pacific": {"STSW": [34.8, 28.0]}}},
    )
    first = [p.as_dict() for p in P.expand(suite)]
    second = [p.as_dict() for p in P.expand(suite)]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_build_makes_one_field_per_member_then_hands_them_to_ts(monkeypatch):
    import ocean_metrics as om

    made, drawn = [], {}

    def fake_field(source, variable, **kwargs):
        made.append((source, variable, kwargs))
        return f"field:{source}"

    class FakeTS:
        def __init__(self, members, **kwargs):
            drawn["members"], drawn["kwargs"] = members, kwargs

        def plot(self, **opts):
            drawn["plot"] = opts
            return "figure"

    monkeypatch.setattr(om, "field", fake_field)
    monkeypatch.setattr(om, "TS", FakeTS, raising=False)
    suite = _xy_suite(
        page={"regions": {"a": _NWP}, "at_center": ["WOA23"]}, plot={"ncols": 3}
    )
    monkeypatch.setattr(
        "ocean_metrics.xy.normalize_regions", lambda r: {}, raising=False
    )
    (page,) = P.expand(suite)

    assert P.build(page) == [("", "figure")]
    assert [m[0] for m in made] == [
        "stub",
        ["woa_temperature_annual", "woa_salinity_annual"],
        "glorys_climatology",
    ]
    _, roms_variable, roms_kwargs = made[0]
    assert roms_variable == ["temperature", "salinity"]
    assert roms_kwargs["cache"] is True and "time" in roms_kwargs["select"]
    assert "source" not in roms_kwargs and "variable" not in roms_kwargs
    assert list(drawn["members"]) == ["ROMS", "WOA23", "GLORYS12"]
    assert drawn["kwargs"] == {"regions": {"a": _NWP}, "at_center": ["WOA23"]}
    assert drawn["plot"] == {"ncols": 3, "size": "page"}


def test_build_passes_x_and_y_to_xy(monkeypatch):
    import ocean_metrics as om

    drawn = {}

    class FakeXY:
        def __init__(self, members, **kwargs):
            drawn["kwargs"] = kwargs

        def plot(self, **opts):
            return "figure"

    monkeypatch.setattr(om, "field", lambda source, variable, **kw: object())
    monkeypatch.setattr(om, "XY", FakeXY, raising=False)
    suite = _xy_suite("XY", page={"x": "phosphate", "y": "nitrate"})
    (page,) = P.expand(suite)
    P.build(page)
    assert drawn["kwargs"] == {
        "x": "phosphate",
        "y": "nitrate",
        "regions": None,
        "at_center": [],
    }


# -- contours: -- a contour overlay on a field:/compare: page -------------------------


_CONTOUR_COMPARE = {
    "reference": ["cravatte"],
    "variables": ["east_velocity"],
    "select": {"test": {"depth": [0, 10]}, "reference": {}},
}


def _contour_page(contours, kind="compare", **extra):
    body = (
        _CONTOUR_COMPARE
        if kind == "compare"
        else {"variables": ["temperature"], "select": {"depth": "surface"}}
    )
    return {"title": "x", kind: dict(body), "contours": contours, **extra}


def test_expand_keeps_contours_true_and_defaults_to_false():
    (page,) = P.expand(_suite([_contour_page(True)], defaults={"test": "stub"}))
    assert page.contours is True and page.as_dict()["contours"] is True
    (plain,) = P.expand(
        _suite(
            [{"title": "x", "compare": dict(_CONTOUR_COMPARE)}],
            defaults={"test": "stub"},
        )
    )
    assert plain.contours is False


def test_expand_templates_and_resolves_a_compare_contours_mapping():
    suite = _suite(
        [
            _contour_page(
                {"reference": ["{ref}"], "variables": ["temperature"]},
                for_each={"ref": ["woa_a", "woa_b"]},
            )
        ],
        defaults={"test": "stub"},
    )
    a, b = P.expand(suite)
    assert a.contours["reference"] == ["woa_a"] and b.contours["reference"] == ["woa_b"]
    # merged over the page's own kwargs, then given the same run window and test source
    assert a.contours["variables"] == ["temperature"]
    assert a.contours["select"]["test"]["depth"] == [0, 10]
    assert a.contours["select"]["test"]["time"] == {
        "min": INDEX[0].isoformat(),
        "max": INDEX[-1].isoformat(),
    }
    assert a.contours["test"] == "stub"
    # the two builds never share a select dict with each other or with the page
    assert a.contours["select"] is not a.kwargs["select"]
    json.dumps(a.as_dict())


def test_a_contours_override_select_is_windowed_and_decides_the_cache_flag():
    page = _contour_page({"select": {"test": {"time": "2010-01-12"}, "reference": {}}})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    # the page's own select got the whole-run window (cacheable), the override's
    # closed instant is cacheable too
    assert p.cache is True
    page = _contour_page({"select": {"test": {"time": "2010-03-09"}, "reference": {}}})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    assert p.cache is False  # an instant on the run's last step may be replaced


def test_expand_resolves_a_field_contours_mapping_with_variable_spelling():
    suite = _suite(
        [_contour_page({"variable": "salinity"}, kind="field")],
        defaults={"test": "stub"},
    )
    (p,) = P.expand(suite)
    assert p.kwargs["variable"] == ["temperature"]
    assert p.contours["variable"] == "salinity" and "variables" not in p.contours
    assert p.contours["source"] == "stub"
    assert p.contours["select"]["time"] == {
        "min": INDEX[0].isoformat(),
        "max": INDEX[-1].isoformat(),
    }


@pytest.mark.parametrize("bad", ["yes", 3, [1], {}])
def test_a_bad_contours_value_is_refused_naming_the_page(bad):
    with pytest.raises(ValueError, match=r"page 'x': contours:"):
        P.expand(_suite([_contour_page(bad)], defaults={"test": "stub"}))


@pytest.mark.parametrize("kind", ["summary", "section", "XY", "TS"])
def test_contours_on_another_page_kind_is_a_schema_error(kind):
    body = {"summary": {}, "section": "text", "XY": {"members": {"a": None}}}.get(
        kind, {"members": {"a": None}}
    )
    with pytest.raises(Exception, match=rf"contours: is only supported.*{kind}"):
        _suite([{"title": "x", kind: body, "contours": True}])


def test_contours_on_a_field_page_with_then_is_refused():
    page = _contour_page(True, kind="field", then=["extremum"])
    page["field"]["select"] = {"depth": "surface", "time": "latest"}
    with pytest.raises(ValueError, match=r"page 'x': contours: is not supported"):
        P.expand(_suite([page], defaults={"test": "stub"}))


class _FakeComparison:
    def __init__(self, family, tag):
        self.family, self.tag = family, tag

    def metrics(self):
        return {"tag": self.tag}


def _fake_om(monkeypatch, *, test_families, contour_families=()):
    """Stub om.compare/ComparisonSet; returns the list of recorded calls."""
    import ocean_metrics as om

    calls = {"compare": [], "plot": []}

    class FakeSet(list):
        def plot(self, **opts):
            calls["plot"].append((self, opts))
            return "figure"

    def fake_compare(**kwargs):
        calls["compare"].append(kwargs)
        fams = test_families if len(calls["compare"]) == 1 else contour_families
        tag = "test" if len(calls["compare"]) == 1 else "contour"
        return FakeSet(_FakeComparison(f, tag) for f in fams)

    monkeypatch.setattr(om, "compare", fake_compare)
    monkeypatch.setattr(om, "ComparisonSet", FakeSet)
    return calls


def test_build_compare_contours_true_passes_each_bucket_to_itself(monkeypatch):
    calls = _fake_om(monkeypatch, test_families=["section", "map"])
    page = _contour_page(True, plot={"contour_levels": [0]})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    figs = P.build(p)
    assert [s for s, _ in figs] == ["_map", "_section"]
    assert len(calls["compare"]) == 1
    assert len(calls["plot"]) == 2
    for bucket, opts in calls["plot"]:
        assert opts["contours"] is bucket and opts["contour_levels"] == [0]


def test_build_compare_contours_mapping_builds_a_second_set_and_pairs_by_family(
    monkeypatch,
):
    calls = _fake_om(
        monkeypatch,
        test_families=["section", "map"],
        contour_families=["map", "section"],
    )
    page = _contour_page(
        {"reference": ["woa"], "variables": ["temperature"]},
        plot={"contour_levels": 8},
    )
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    P.build(p)
    first, second = calls["compare"]
    assert first["variables"] == ["east_velocity"] and first["reference"] == [
        "cravatte"
    ]
    assert second["variables"] == ["temperature"] and second["reference"] == ["woa"]
    # same test source, skip_missing and cache setting as the page itself
    for kw in (first, second):
        assert kw["test"] == "stub" and kw["skip_missing"] is True
        assert kw["cache"] == p.cache
    assert second["select"]["test"]["depth"] == [0, 10]
    for bucket, opts in calls["plot"]:
        (c,) = opts["contours"]
        assert c.tag == "contour" and c.family == bucket[0].family
        assert opts["contour_levels"] == 8


def test_build_compare_contours_with_a_missing_family_is_refused(monkeypatch):
    _fake_om(monkeypatch, test_families=["section"], contour_families=["map"])
    page = _contour_page({"variables": ["temperature"]})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    with pytest.raises(ValueError, match=r"page 'x': contours: built no 'section'"):
        P.build(p)


def test_build_compare_contours_with_a_count_mismatch_is_refused(monkeypatch):
    _fake_om(monkeypatch, test_families=["map"], contour_families=["map", "map"])
    page = _contour_page({"variables": ["temperature"]})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    with pytest.raises(ValueError, match=r"built 2 'map' comparison\(s\) for 1"):
        P.build(p)


def test_build_refuses_plot_contours_beside_the_page_key(monkeypatch):
    _fake_om(monkeypatch, test_families=["map"])
    page = _contour_page(True, plot={"contours": "x"})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    with pytest.raises(ValueError, match=r"plot: contours: clashes"):
        P.build(p)


def _fake_field(monkeypatch):
    import ocean_metrics as om

    calls = []

    class FakeObj:
        def __init__(self, kwargs):
            self.kwargs = kwargs

        def plot(self, **opts):
            self.opts = opts
            return "figure"

    def fake_field(source, variable, **kw):
        obj = FakeObj({"source": source, "variable": variable, **kw})
        calls.append(obj)
        return obj

    monkeypatch.setattr(om, "field", fake_field)
    return calls


def test_build_field_contours_true_contours_the_object_itself(monkeypatch):
    calls = _fake_field(monkeypatch)
    page = _contour_page(True, kind="field", plot={"contour_levels": [0]})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    P.build(p)
    (obj,) = calls
    assert obj.opts["contours"] is obj and obj.opts["contour_levels"] == [0]


def test_build_field_contours_mapping_builds_a_second_field(monkeypatch):
    calls = _fake_field(monkeypatch)
    page = _contour_page({"variable": "salinity"}, kind="field")
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    P.build(p)
    main, lines = calls
    assert main.kwargs["variable"] == ["temperature"]
    assert lines.kwargs["variable"] == "salinity" and lines.kwargs["source"] == "stub"
    assert lines.kwargs["cache"] == p.cache
    assert main.opts["contours"] is lines


# -- notes: -- display text carried to compare(notes=) ---------------------------------


def _notes_page(notes):
    return {
        "title": "x",
        "compare": {
            "reference": ["ref"],
            "variables": ["temperature"],
            "notes": notes,
        },
    }


def test_compare_page_notes_pass_through_to_compare(monkeypatch):
    calls = _fake_om(monkeypatch, test_families=["map"])
    (p,) = P.expand(
        _suite([_notes_page("ice-free months only")], defaults={"test": "stub"})
    )
    P.build(p)
    assert calls["compare"][0]["notes"] == "ice-free months only"


def test_compare_page_notes_must_be_a_string():
    with pytest.raises(ValueError, match=r"page 'x': compare: notes must be a string"):
        P.expand(_suite([_notes_page(["a", "b"])], defaults={"test": "stub"}))


# -- field: source: [a, b] -- a list of sources pins its window to one of them --------

_LATE = pd.date_range("2012-06-01", periods=5, freq="1D")  # a different run's axis


@pytest.fixture
def two_axes(monkeypatch):
    """``stub`` -> Jan-Mar 2010 (INDEX); ``other`` -> June 2012; records every read."""
    reads = []

    def fake(source):
        reads.append(source)
        return {"stub": INDEX, "other": _LATE}[source]

    monkeypatch.setattr("ocean_metrics.extrema._native_time_index", fake)
    return reads


def _list_source_page(source, **select):
    return {
        "title": "x",
        "field": {"source": source, "variables": ["temperature"], "select": select},
    }


def test_a_field_list_source_pins_the_window_to_defaults_test_when_listed(two_axes):
    suite = _suite(
        [_list_source_page(["other", "stub"], depth="surface")],
        defaults={"test": "stub"},
    )
    (page,) = P.expand(suite)
    assert set(two_axes) == {"stub"}  # only the pin source's axis is read
    assert page.kwargs["source"] == ["other", "stub"]  # handed on unchanged
    assert page.kwargs["select"]["time"] == {
        "min": INDEX[0].isoformat(),
        "max": INDEX[-1].isoformat(),
    }
    assert page.cache  # an injected whole-run window tracks the run


def test_a_field_list_source_falls_back_to_the_first_entry(two_axes):
    suite = _suite(
        [_list_source_page(["other", "stub"], depth="surface", time="latest")],
        defaults={"test": "somewhere_else"},
    )
    (page,) = P.expand(suite)
    assert set(two_axes) == {"other"}
    assert page.kwargs["select"]["time"] == _LATE[-1].isoformat()  # latest of `other`
    assert page.cache  # latest tracks the pinned source


def test_a_field_list_source_without_defaults_test_uses_the_first_entry(two_axes):
    (page,) = P.expand(_suite([_list_source_page(["other", "stub"])]))
    assert page.kwargs["select"]["time"]["max"] == _LATE[-1].isoformat()


def test_a_field_list_source_closed_window_is_checked_against_the_pinned_axis(
    two_axes,
):
    # Jun 2-3, 2012 lies strictly inside `other`'s axis and clear of its last step,
    # so it is closed there -- but would read as empty (not closed) on `stub`'s axis.
    closed = _suite(
        [
            _list_source_page(
                ["other", "stub"], time={"min": "2012-06-02", "max": "2012-06-03"}
            )
        ]
    )
    assert P.expand(closed)[0].cache
    # The same window on the test source's own axis is not closed (selects nothing).
    on_stub = _suite(
        [
            _list_source_page(
                ["stub", "other"], time={"min": "2012-06-02", "max": "2012-06-03"}
            )
        ]
    )
    assert not P.expand(on_stub)[0].cache


def test_a_field_list_source_feeds_for_each_month_run(two_axes):
    suite = _suite(
        [
            {
                "title": "m {month}",
                "for_each": {"month": "run"},
                "field": {
                    "source": ["other", "stub"],
                    "variables": ["temperature"],
                    "select": {"time": "{month.window}"},
                },
            }
        ],
        defaults={"test": "stub"},
    )
    assert [p.title for p in P.expand(suite)] == ["m 2010-01", "m 2010-02", "m 2010-03"]
    assert set(two_axes) == {"stub"}


def test_a_field_list_source_contours_override_pins_the_same_way(two_axes):
    page = _list_source_page(["other", "stub"], depth="surface")
    page["contours"] = {"variable": "salinity"}
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    assert p.contours["source"] == ["other", "stub"]
    assert p.contours["select"]["time"]["max"] == INDEX[-1].isoformat()


def test_a_field_list_source_counts_one_member_per_entry(two_axes):
    suite = _suite(
        [
            {
                **_list_source_page(["stub", "other"], depth="surface", time="latest"),
                "then": [{"extremum": "min"}],
            }
        ],
        defaults={"test": "stub"},
    )
    with pytest.raises(ValueError, match=r"builds 2 members"):
        P.expand(suite)


def test_an_empty_or_nonstring_field_source_list_is_refused(two_axes):
    with pytest.raises(ValueError, match=r"page 'x': field: source: is an empty list"):
        P.expand(_suite([_list_source_page([])], defaults={"test": "stub"}))
    with pytest.raises(ValueError, match=r"page 'x': field: source: must be"):
        P.expand(_suite([_list_source_page([{"a": 1}])], defaults={"test": "stub"}))


def test_expanded_list_source_page_is_json_serializable_and_deterministic(two_axes):
    suite = _suite([_list_source_page(["other", "stub"])], defaults={"test": "stub"})
    first = [p.as_dict() for p in P.expand(suite)]
    assert first == [p.as_dict() for p in P.expand(suite)]
    json.dumps(first)


# -- draw: -- which ComparisonSet method draws a compare: page -----------------------


def _draw_page(draw=None, **extra):
    page = {
        "title": "x",
        "compare": {"reference": ["ref"], "variables": ["temperature"]},
        **extra,
    }
    if draw is not None:
        page["draw"] = draw
    return page


def test_draw_defaults_to_plot_on_a_compare_page_and_is_none_elsewhere():
    (page,) = P.expand(_suite([_draw_page()], defaults={"test": "stub"}))
    assert page.draw == "plot" and page.as_dict()["draw"] == "plot"
    (fld,) = P.expand(
        _suite(
            [{"title": "f", "field": {"variables": ["temperature"]}}],
            defaults={"test": "stub"},
        )
    )
    assert fld.draw is None and fld.as_dict()["draw"] is None


@pytest.mark.parametrize("draw", ["plot", "metrics_series", "target", "taylor"])
def test_expand_keeps_each_known_draw(draw):
    (page,) = P.expand(_suite([_draw_page(draw)], defaults={"test": "stub"}))
    assert page.draw == draw
    json.dumps(page.as_dict())


def test_an_unknown_draw_is_a_schema_error():
    with pytest.raises(Exception, match=r"draw: 'bogus' is not a known drawing method"):
        _suite([_draw_page("bogus")])


def test_a_draw_placeholder_is_resolved_and_checked_at_expansion():
    page = _draw_page("{how}")
    (p,) = P.expand(_suite([page], defaults={"test": "stub", "how": "taylor"}))
    assert p.draw == "taylor"
    with pytest.raises(ValueError, match=r"page 'x': draw: 'nope' is not a known"):
        P.expand(_suite([page], defaults={"test": "stub", "how": "nope"}))


@pytest.mark.parametrize(
    "kind,body",
    [
        ("field", {"variables": ["temperature"]}),
        ("summary", {}),
        ("section", "text"),
        ("XY", {"members": {"a": {}}, "x": "salinity", "y": "temperature"}),
    ],
)
def test_draw_on_a_non_compare_page_is_a_schema_error(kind, body):
    with pytest.raises(Exception, match=rf"draw: is only supported on compare.*{kind}"):
        _suite([{"title": "x", kind: body, "draw": "target"}])


def test_contours_with_a_draw_other_than_plot_is_refused():
    with pytest.raises(Exception, match=r"contours: only applies to draw: plot"):
        _suite([_draw_page("target", contours=True)])
    # ... and is fine with the default drawing method, spelled out or not.
    _suite([_draw_page("plot", contours=True)])
    _suite([_draw_page(contours=True)])
    # A placeholder draw is judged once it resolves, at expansion.
    page = _draw_page("{how}", contours=True)
    with pytest.raises(ValueError, match=r"contours: only applies to draw: plot"):
        P.expand(_suite([page], defaults={"test": "stub", "how": "taylor"}))


def test_a_draw_page_still_pins_the_figure_to_the_page_canvas():
    page = _draw_page("target", plot={"arrows": True, "zoom": 2})
    with pytest.warns(UserWarning, match=r"zoom=2.*ignored"):
        (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    assert p.plot == {"arrows": True, "size": "page"}


def _fake_draw_om(monkeypatch, *, families=("map", "section")):
    """Stub om.compare returning a set whose draw methods record their kwargs."""
    import ocean_metrics as om

    calls = []

    class FakeSet(list):
        def plot(self, **opts):
            calls.append(("plot", opts))
            return "plot-figure"

        def target(self, **opts):
            calls.append(("target", opts))
            return "target-figure"

        def taylor(self, **opts):
            calls.append(("taylor", opts))
            return "taylor-figure"

        def metrics_series(self, **opts):
            calls.append(("metrics_series", opts))
            return "series-figure"

    monkeypatch.setattr(
        om,
        "compare",
        lambda **kw: FakeSet(_FakeComparison(f, "test") for f in families),
    )
    monkeypatch.setattr(om, "ComparisonSet", FakeSet)
    return calls


@pytest.mark.parametrize("draw", ["metrics_series", "target", "taylor"])
def test_build_draws_the_whole_set_with_the_named_method_and_one_figure(
    monkeypatch, draw
):
    calls = _fake_draw_om(monkeypatch)  # two families: .plot() would split in two
    page = _draw_page(draw, plot={"color_by": "variable"})
    (p,) = P.expand(_suite([page], defaults={"test": "stub"}))
    pairs = P.build(p)
    assert pairs == [("", f"{'series' if draw == 'metrics_series' else draw}-figure")]
    # the page's plot: kwargs (plus the pdf pin) go to that method, not .plot()
    assert calls == [(draw, {"color_by": "variable", "size": "page"})]
    assert len(p.metrics_records) == 2  # the summary page still sees the pairs


def test_build_without_draw_still_splits_by_family_and_calls_plot(monkeypatch):
    calls = _fake_draw_om(monkeypatch)
    (p,) = P.expand(_suite([_draw_page()], defaults={"test": "stub"}))
    assert [s for s, _ in P.build(p)] == ["_map", "_section"]
    assert [name for name, _ in calls] == ["plot", "plot"]


def test_build_metrics_series_forwards_its_own_kwargs(monkeypatch):
    calls = _fake_draw_om(monkeypatch)
    page = _draw_page("metrics_series", plot={"metrics": ["rmse", "bias"]})
    (p,) = P.expand(_suite([page], pdf=False, defaults={"test": "stub"}))
    P.build(p)
    assert calls == [("metrics_series", {"metrics": ["rmse", "bias"]})]


# -- sources with no time axis / sources that cannot be read ---------------------------
#
# ``clim`` is a monthly climatology (a ``month`` dimension, no ``time``); ``gone`` is a
# catalog entry that was never built. Neither may abort the whole expansion.


@pytest.fixture
def odd_sources(monkeypatch):
    import xarray as xr

    clim = xr.Dataset(
        {"temperature": (("month",), [1.0, 2.0, 3.0])},
        coords={"month": [1, 2, 3]},
    )

    def fake_index(source):
        if source == "clim":
            raise ValueError(f"{source!r} has no time axis, so a default time ...")
        if source == "gone":
            raise KeyError(source)
        if source == "odd":  # a ValueError that is NOT about a missing time axis
            raise ValueError("something else entirely")
        return INDEX

    def fake_read(source):
        if source == "clim":
            return clim
        raise KeyError(source)

    monkeypatch.setattr("ocean_metrics.extrema._native_time_index", fake_index)
    monkeypatch.setattr("ocean_metrics.sources.read", fake_read)


def test_a_time_axis_without_values_is_unreadable_not_timeless(monkeypatch):
    import xarray as xr

    undecoded = xr.Dataset({"temperature": (("time",), [1.0, 2.0])})

    def fake_index(source):
        raise ValueError(f"{source!r}'s time axis carries no coordinate values")

    monkeypatch.setattr("ocean_metrics.extrema._native_time_index", fake_index)
    monkeypatch.setattr("ocean_metrics.sources.read", lambda source: undecoded)
    page = {
        "title": "x",
        "compare": {"test": "run", "reference": "woa", "variables": ["temperature"]},
    }
    (p,) = P.expand(_suite([page]))
    assert p.problem is not None and "could not be read" in p.problem
    assert not p.cache


def test_a_compare_page_on_a_timeless_test_source_gets_no_window(odd_sources):
    page = {
        "title": "x",
        "compare": {
            "test": "clim",
            "reference": "woa",
            "variables": ["temperature"],
            "aggregate": {"month": "mean"},
        },
    }
    (p,) = P.expand(_suite([page]))
    assert "select" not in p.kwargs  # nothing injected into any lane
    assert p.cache and p.problem is None


def test_a_timeless_compare_with_times_is_still_uncacheable(odd_sources):
    page = {
        "title": "x",
        "compare": {"test": "clim", "reference": "woa", "times": "month"},
    }
    (p,) = P.expand(_suite([page]))
    assert not p.cache and p.problem is None


def test_a_field_page_on_a_timeless_source_gets_no_window(odd_sources):
    page = {"title": "x", "field": {"variables": ["temperature"]}}
    (p,) = P.expand(_suite([page], defaults={"test": "clim"}))
    assert "time" not in p.kwargs["select"]
    assert p.cache and p.problem is None


def test_a_field_list_source_on_a_timeless_pick_gets_no_window(odd_sources):
    page = _list_source_page(["clim", "stub"], depth="surface")
    (p,) = P.expand(_suite([page], defaults={"test": "clim"}))
    assert p.kwargs["select"] == {"depth": "surface"}
    assert p.cache and p.problem is None


def test_an_xy_test_member_on_a_timeless_source_gets_no_window(odd_sources):
    page = {"title": "x", "TS": {"members": {"clim": {}}}}
    (p,) = P.expand(_suite([page], defaults={"test": "clim"}))
    assert p.kwargs["members"]["clim"]["select"] == {}
    assert p.cache and p.problem is None


def test_a_timeless_source_is_told_apart_from_other_value_errors(odd_sources):
    # a ValueError whose source does not lack a time axis is a read failure
    page = {"title": "x", "compare": {"test": "odd", "reference": "woa"}}
    (p,) = P.expand(_suite([page]))
    assert p.problem is not None and "ValueError: something else" in p.problem


def test_an_unreadable_test_source_flags_the_page_and_spares_the_rest(odd_sources):
    pages = [
        {"title": "bad", "compare": {"test": "gone", "reference": "woa"}},
        {"title": "bad field", "field": {"source": "gone", "variables": ["a"]}},
        {"title": "good", "compare": {"test": "stub", "reference": "woa"}},
    ]
    bad, bad_field, good = P.expand(_suite(pages))
    assert (
        bad.problem
        == "source 'gone' could not be read at expand time: KeyError: 'gone'"
    )
    assert bad_field.problem == bad.problem
    for page in (bad, bad_field):
        assert not page.cache
        assert "time" not in (page.kwargs.get("select") or {})
        assert "time" not in ((page.kwargs.get("select") or {}).get("test") or {})
    assert bad.as_dict()["problem"] == bad.problem
    assert good.problem is None and "problem" not in good.as_dict()
    assert good.kwargs["select"]["test"]["time"]["max"] == INDEX[-1].isoformat()


def test_an_unreadable_xy_test_member_flags_the_page(odd_sources):
    page = {"title": "x", "TS": {"members": {"m": {}}}}
    (p,) = P.expand(_suite([page], defaults={"test": "gone"}))
    assert p.problem and "'gone'" in p.problem
    assert not p.cache and "time" not in p.kwargs["members"]["m"]["select"]


def test_for_each_month_run_on_a_timeless_source_is_a_clear_error(odd_sources):
    page = {
        "title": "{month.name}",
        "for_each": {"month": "run"},
        "compare": {"test": "clim", "reference": "woa"},
    }
    with pytest.raises(
        ValueError, match=r"for_each: month.*'clim'.*no time axis|'clim'"
    ):
        P.expand(_suite([page]))
    with pytest.raises(ValueError, match="has none"):
        P.expand(_suite([page]))


def test_for_each_without_month_still_expands_when_the_source_is_unreadable(
    odd_sources,
):
    page = {
        "title": "t{a}",
        "for_each": {"a": [10, 20]},
        "compare": {"test": "gone", "reference": "woa"},
    }
    pages = P.expand(_suite([page]))
    assert len(pages) == 2 and all(p.problem for p in pages)


def test_for_each_month_run_on_an_unreadable_source_leaves_one_flagged_page(
    odd_sources,
):
    page = {
        "title": "{month.name}",
        "for_each": {"month": "run"},
        "compare": {"test": "gone", "reference": "woa"},
    }
    ok = {"title": "ok", "compare": {"test": "stub", "reference": "woa"}}
    flagged, fine = P.expand(_suite([page, ok]))
    assert flagged.title == "{month.name}" and not flagged.cache
    assert "'gone'" in flagged.problem
    assert fine.problem is None


# -- section text placeholders; plot: {title: page} ------------------------------------


def test_section_text_fills_defaults_placeholders_and_dotted_mapping_keys():
    suite = _suite(
        [
            {
                "title": "Part {part}",
                "section": "From {period.min:.10} to {period.max:.10} "
                "({forcing_time}, month {forcing_month}).",
            }
        ],
        defaults={
            "part": "one",
            "period": {"min": "2013-01-02T00:00:00", "max": "2013-12-31T00:00:00"},
            "forcing_time": "2013-01",
            "forcing_month": 1,
        },
    )
    (page,) = P.expand(suite)
    assert page.title == "Part one"
    assert page.kwargs["text"] == "From 2013-01-02 to 2013-12-31 (2013-01, month 1)."


def test_plot_title_page_is_the_pages_own_filled_title():
    suite = _suite(
        [
            {
                "title": "{side} boundary -- temperature",
                "for_each": {"side": ["South", "West"]},
                "field": {"variables": ["temperature"]},
                "plot": {"title": "page"},
            },
            {
                "title": "own",
                "field": {"variables": ["temperature"]},
                "plot": {"title": "{forcing_time} custom"},
            },
        ],
        defaults={"test": "stub", "forcing_time": "2013-01"},
    )
    south, west, own = P.expand(suite)
    assert south.plot["title"] == "South boundary -- temperature"
    assert west.plot["title"] == "West boundary -- temperature"
    assert own.plot["title"] == "2013-01 custom"


def test_plot_title_must_be_text():
    suite = _suite(
        [{"title": "t", "field": {"variables": ["temperature"]}, "plot": {"title": 5}}],
        defaults={"test": "stub"},
    )
    with pytest.raises(ValueError, match="plot: title: must be text"):
        P.expand(suite)


# -- the final-report template's Fig. 21c page ----------------------------------------


def test_final_report_oxygen_gradient_page_interpolates_to_300_m(monkeypatch):
    """Fig. 21c: the run-mean O2 gradient at 300 m, interpolated rather than snapped."""
    from pathlib import Path

    import yaml

    monkeypatch.setattr(
        "ocean_metrics.extrema._native_time_index",
        lambda source: pd.DatetimeIndex(["2010-07-31 23:45", "2010-08-31 23:45"]),
    )
    template = (
        Path(__file__).resolve().parents[1]
        / "ocean_metrics/suites/templates/final-report.yaml"
    )
    suite = SuiteConfig.model_validate(yaml.safe_load(template.read_text()))
    titles = [p.title for p in P.expand(suite)]
    (page,) = [
        p for p in P.expand(suite) if p.title == "Horizontal oxygen gradient at 300 m"
    ]
    assert page.kind == "compare"
    assert page.kwargs["variables"] == [
        {"calculate": "horizontal_gradient", "variable": "oxygen"}
    ]
    assert page.kwargs["reference"] == ["woa23_oxygen_annual"]
    assert page.kwargs["select"]["depth"] == 300
    # a nearest-level pick jumps between s-levels column to column: interpolate
    assert page.kwargs["depth_method"] == "interp"
    assert (page.plot["vmin"], page.plot["vmax"]) == (0, 0.15)
    assert "Fig. 21c" in page.caption
    # sits between the thickness page and the section's metrics
    i = titles.index("Horizontal oxygen gradient at 300 m")
    assert titles[i - 1] == "Depth of the oxygen minimum and OMZ thickness"
    assert titles[i + 1] == "Oxygen minimum zone — metrics"
