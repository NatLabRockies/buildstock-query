"""Unit tests for the timeseries/baseline join condition.

Offline: the tables are built in memory, so nothing here needs Athena.
"""
from __future__ import annotations

import pytest
import sqlalchemy as sa

from buildstock_query.db_schema.db_schema_model import Structure
from buildstock_query.query_core import (
    QueryException,
    build_geography_clauses_between_aliases,
    build_geography_clauses_to_baseline,
    build_ts_baseline_join_condition,
    build_ts_sample_key,
    ts_geography_columns,
)


def _tables(bs_columns: list[str], ts_columns: list[str]) -> tuple[sa.Table, sa.Table]:
    metadata = sa.MetaData()
    bs = sa.Table("run_baseline", metadata, *[sa.Column(name, sa.String) for name in bs_columns])
    ts = sa.Table("run_timeseries", metadata, *[sa.Column(name, sa.String) for name in ts_columns])
    return bs, ts


class TestBuildTsBaselineJoinCondition:
    def test_joins_on_building_id_when_no_geography_partition(self) -> None:
        """The usual one-row-per-building publication keeps the plain building id join."""
        bs, ts = _tables(["bldg_id", "in.state"], ["bldg_id", "state"])

        condition = build_ts_baseline_join_condition(
            bs_table=bs, ts_table=ts, building_id_column="bldg_id", geography_partition=None
        )

        rendered = str(condition)
        assert "run_baseline.bldg_id = run_timeseries.bldg_id" in rendered
        assert "state" not in rendered

    def test_adds_geography_to_the_join_when_configured(self) -> None:
        """One row per (building, geography) needs geography in the join as well.

        Without it every geography's timeseries pairs with every geography's weight, so
        each geography's totals come out inflated.
        """
        bs, ts = _tables(["bldg_id", "in.state"], ["bldg_id", "state"])

        condition = build_ts_baseline_join_condition(
            bs_table=bs,
            ts_table=ts,
            building_id_column="bldg_id",
            geography_partition="state",
            characteristics_prefix="in.",
        )

        rendered = str(condition)
        assert "run_baseline.bldg_id = run_timeseries.bldg_id" in rendered
        assert '"in.state"' in rendered or "in.state" in rendered
        assert "run_timeseries.state" in rendered

    def test_respects_the_characteristics_prefix(self) -> None:
        """The baseline names the column behind its characteristics prefix."""
        bs, ts = _tables(["building_id", "build_existing_model.state"], ["building_id", "state"])

        condition = build_ts_baseline_join_condition(
            bs_table=bs,
            ts_table=ts,
            building_id_column="building_id",
            geography_partition="state",
            characteristics_prefix="build_existing_model.",
        )

        assert "build_existing_model.state" in str(condition)

    @pytest.mark.parametrize(
        "bs_columns, ts_columns",
        [
            (["bldg_id"], ["bldg_id", "state"]),  # missing from the baseline
            (["bldg_id", "in.state"], ["bldg_id"]),  # missing from the timeseries
        ],
    )
    def test_raises_when_the_geography_column_is_missing(self, bs_columns, ts_columns) -> None:
        """Refuse rather than fall back: a silent fallback would double count."""
        bs, ts = _tables(bs_columns, ts_columns)

        with pytest.raises(QueryException, match="geography_partition"):
            build_ts_baseline_join_condition(
                bs_table=bs,
                ts_table=ts,
                building_id_column="bldg_id",
                geography_partition="state",
                characteristics_prefix="in.",
            )


class TestStructureSchema:
    def test_geography_partition_defaults_to_empty(self) -> None:
        """Existing schemas keep the building-id-only join without any change."""
        assert Structure.model_validate({"inapplicables_have_ts": False}).geography_partition == []

    def test_a_bare_name_becomes_one_partition(self) -> None:
        """The terse spelling still works where the prefix rule gives the baseline column."""
        structure = Structure.model_validate({"inapplicables_have_ts": True, "geography_partition": "state"})

        assert [p.timeseries_column for p in structure.geography_partition] == ["state"]
        assert structure.geography_partition[0].baseline_name("in.") == "in.state"

    def test_a_list_of_names_becomes_several_partitions(self) -> None:
        structure = Structure.model_validate(
            {"inapplicables_have_ts": True, "geography_partition": ["state", "gea_region"]}
        )

        assert [p.timeseries_column for p in structure.geography_partition] == ["state", "gea_region"]

    def test_a_pair_keeps_an_explicit_baseline_column(self) -> None:
        """The baseline does not always spell a partition the way the timeseries does.

        The timeseries is partitioned on gea_region while the baseline calls the same thing
        in.cambium_grid_region, so deriving it from the prefix would look for a column that
        is not there.
        """
        structure = Structure.model_validate(
            {
                "inapplicables_have_ts": True,
                "geography_partition": [
                    "state",
                    {"timeseries_column": "gea_region", "baseline_column": "in.cambium_grid_region"},
                ],
            }
        )

        assert structure.geography_partition[1].baseline_name("in.") == "in.cambium_grid_region"


class TestBuildTsSampleKey:
    def test_is_the_building_id_when_no_geography_partition(self) -> None:
        """One timeseries per building, so the building id identifies a profile."""
        _, ts = _tables(["bldg_id", "in.state"], ["bldg_id", "state"])

        key = build_ts_sample_key(ts_table=ts, building_id_column="bldg_id", geography_partition=None)

        assert key is ts.c["bldg_id"]

    def test_combines_building_and_geography_when_configured(self) -> None:
        """An allocated run writes the timeseries once per geography, so a profile is a pair.

        Counting distinct building ids there would divide the row count by the geographies
        as well as by the timesteps, undercounting the units behind the aggregate.
        """
        _, ts = _tables(["bldg_id", "in.state"], ["bldg_id", "state"])

        key = build_ts_sample_key(ts_table=ts, building_id_column="bldg_id", geography_partition="state")

        rendered = str(key)
        assert "run_timeseries.bldg_id" in rendered
        assert "run_timeseries.state" in rendered
        assert "concat" in rendered.lower()

    def test_raises_when_the_geography_column_is_missing(self) -> None:
        """Same refusal as the join: silently counting buildings would undercount."""
        _, ts = _tables(["bldg_id", "in.state"], ["bldg_id"])

        with pytest.raises(QueryException, match="geography_partition"):
            build_ts_sample_key(ts_table=ts, building_id_column="bldg_id", geography_partition="state")


class TestSeveralGeographyPartitions:
    """A run partitioned on more than one column needs every one of them in the join.

    new_sampling_test_12_15_two_upgrades is the case that forced this. Its timeseries is
    partitioned by state and by GEA emissions region, and because the sampling regions are
    County x PUMA cells, every building falls in exactly one state while 22,947
    (upgrade, building, state) keys span two or three GEA regions. Matching on state alone
    there inflates every total by 1.1691x, exactly as much as matching on building id alone,
    while passing the missing-column check.
    """

    def test_every_partition_is_in_the_join(self) -> None:
        bs, ts = _tables(
            ["bldg_id", "in.state", "in.cambium_grid_region"],
            ["bldg_id", "state", "gea_region"],
        )

        condition = build_ts_baseline_join_condition(
            bs_table=bs,
            ts_table=ts,
            building_id_column="bldg_id",
            geography_partition=[
                "state",
                {"timeseries_column": "gea_region", "baseline_column": "in.cambium_grid_region"},
            ],
            characteristics_prefix="in.",
        )

        rendered = str(condition)
        assert "run_baseline.bldg_id = run_timeseries.bldg_id" in rendered
        assert "in.state" in rendered and "run_timeseries.state" in rendered
        assert "in.cambium_grid_region" in rendered and "run_timeseries.gea_region" in rendered

    def test_an_explicit_baseline_column_is_not_prefixed_again(self) -> None:
        """Deriving in.gea_region from the prefix would look for a column that is not there."""
        bs, ts = _tables(["bldg_id", "in.cambium_grid_region"], ["bldg_id", "gea_region"])

        condition = build_ts_baseline_join_condition(
            bs_table=bs,
            ts_table=ts,
            building_id_column="bldg_id",
            geography_partition=[{"timeseries_column": "gea_region", "baseline_column": "in.cambium_grid_region"}],
            characteristics_prefix="in.",
        )

        assert "in.gea_region" not in str(condition)
        assert "in.cambium_grid_region" in str(condition)

    def test_a_missing_second_partition_is_still_refused(self) -> None:
        """Half a geography join is no safer than none, so it is refused the same way."""
        bs, ts = _tables(["bldg_id", "in.state"], ["bldg_id", "state", "gea_region"])

        with pytest.raises(QueryException, match="gea_region"):
            build_ts_baseline_join_condition(
                bs_table=bs,
                ts_table=ts,
                building_id_column="bldg_id",
                geography_partition=["state", "gea_region"],
                characteristics_prefix="in.",
            )

    def test_the_sample_key_combines_every_partition(self) -> None:
        _, ts = _tables(["bldg_id"], ["bldg_id", "state", "gea_region"])

        key = build_ts_sample_key(
            ts_table=ts, building_id_column="bldg_id", geography_partition=["state", "gea_region"]
        )

        rendered = str(key)
        assert "run_timeseries.bldg_id" in rendered
        assert "run_timeseries.state" in rendered
        assert "run_timeseries.gea_region" in rendered


class TestUpgradePathHelpers:
    """The upgrade path joins timeseries subquery aliases, so it needs the same matching."""

    def test_geography_columns_lists_the_timeseries_names(self) -> None:
        """These are the columns the subquery has to select before it can join on them."""
        assert ts_geography_columns(["state", "gea_region"]) == ["state", "gea_region"]
        assert ts_geography_columns(None) == []
        assert ts_geography_columns(
            [{"timeseries_column": "gea_region", "baseline_column": "in.cambium_grid_region"}]
        ) == ["gea_region"]

    def test_aliases_are_matched_on_every_partition(self) -> None:
        """Otherwise a building's ercot baseline is differenced against its spp_south upgrade."""
        _, ts = _tables(["bldg_id"], ["bldg_id", "time", "state", "gea_region"])
        ts_b = sa.select(ts.c["bldg_id"], ts.c["state"], ts.c["gea_region"]).alias("ts_b")
        ts_u = sa.select(ts.c["bldg_id"], ts.c["state"], ts.c["gea_region"]).alias("ts_u")

        clauses = build_geography_clauses_between_aliases(ts_b, ts_u, ["state", "gea_region"])

        rendered = " ".join(str(c) for c in clauses)
        assert len(clauses) == 2
        assert "ts_b.state = ts_u.state" in rendered
        assert "ts_b.gea_region = ts_u.gea_region" in rendered

    def test_no_partition_means_no_extra_clauses(self) -> None:
        """A one-row-per-building run keeps exactly the joins it had before."""
        _, ts = _tables(["bldg_id"], ["bldg_id", "state"])
        ts_b = sa.select(ts.c["bldg_id"]).alias("ts_b")
        ts_u = sa.select(ts.c["bldg_id"]).alias("ts_u")

        assert build_geography_clauses_between_aliases(ts_b, ts_u, None) == []
        assert build_geography_clauses_to_baseline(ts_b, ts, None, "in.") == []

    def test_the_weight_join_uses_the_baseline_spelling(self) -> None:
        bs, ts = _tables(["bldg_id", "in.cambium_grid_region"], ["bldg_id", "gea_region"])
        ts_b = sa.select(ts.c["bldg_id"], ts.c["gea_region"]).alias("ts_b")

        clauses = build_geography_clauses_to_baseline(
            ts_b,
            bs,
            [{"timeseries_column": "gea_region", "baseline_column": "in.cambium_grid_region"}],
            "in.",
        )

        assert len(clauses) == 1
        assert "ts_b.gea_region" in str(clauses[0])
        assert "in.cambium_grid_region" in str(clauses[0])

    def test_the_weight_join_refuses_a_missing_baseline_column(self) -> None:
        bs, ts = _tables(["bldg_id"], ["bldg_id", "gea_region"])
        ts_b = sa.select(ts.c["bldg_id"], ts.c["gea_region"]).alias("ts_b")

        with pytest.raises(QueryException, match="gea_region"):
            build_geography_clauses_to_baseline(ts_b, bs, ["gea_region"], "in.")


class TestSluggedPartitionValues:
    """The published partition value is a slug of the baseline value, so raw equality fails.

    Measured on new_sampling_test_12_15_two_upgrades: for Wyoming the baseline says
    'Northern Grid East' and 'West Connect North' while the timeseries is partitioned on
    'northern_grid_east' and 'west_connect_north'. Joining the raw columns matched 0 of
    365,535 rows -- a silent zero, which is worse than a double count because it looks like
    an empty result rather than a wrong one.
    """

    def test_lower_snake_formats_the_baseline_side(self) -> None:
        bs, ts = _tables(["bldg_id", "in.cambium_grid_region"], ["bldg_id", "gea_region"])

        condition = build_ts_baseline_join_condition(
            bs_table=bs,
            ts_table=ts,
            building_id_column="bldg_id",
            geography_partition=[
                {
                    "timeseries_column": "gea_region",
                    "baseline_column": "in.cambium_grid_region",
                    "baseline_value_format": "lower_snake",
                }
            ],
            characteristics_prefix="in.",
        )

        rendered = str(condition).lower()
        assert "lower(" in rendered
        assert "replace(" in rendered
        assert "run_timeseries.gea_region" in rendered

    def test_no_format_compares_the_column_as_it_is(self) -> None:
        """State needs no formatting, so it must not be wrapped."""
        bs, ts = _tables(["bldg_id", "in.state"], ["bldg_id", "state"])

        condition = build_ts_baseline_join_condition(
            bs_table=bs,
            ts_table=ts,
            building_id_column="bldg_id",
            geography_partition=["state"],
            characteristics_prefix="in.",
        )

        assert "lower(" not in str(condition).lower()

    def test_the_format_carries_into_the_upgrade_path(self) -> None:
        """The upgrade path joins the same two sides, so it needs the same formatting."""
        bs, ts = _tables(["bldg_id", "in.cambium_grid_region"], ["bldg_id", "gea_region"])
        ts_b = sa.select(ts.c["bldg_id"], ts.c["gea_region"]).alias("ts_b")

        clauses = build_geography_clauses_to_baseline(
            ts_b,
            bs,
            [
                {
                    "timeseries_column": "gea_region",
                    "baseline_column": "in.cambium_grid_region",
                    "baseline_value_format": "lower_snake",
                }
            ],
            "in.",
        )

        assert len(clauses) == 1
        assert "lower(" in str(clauses[0]).lower()
