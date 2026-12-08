from pydantic import BaseModel, field_validator
from typing import Any, Literal, Optional


class TableSuffix(BaseModel):
    baseline: str
    timeseries: str
    upgrades: str


class ColumnPrefix(BaseModel):
    characteristics: str
    output: str


class ColumnNames(BaseModel):
    building_id: str
    sample_weight: str
    sqft: str
    timestamp: str
    completed_status: str
    unmet_hours_cooling_hr: str
    unmet_hours_heating_hr: str
    map_eiaid_column: Optional[str] = None  # Only for ResStock utility queries
    fuel_totals: list[str]


class CompletionValues(BaseModel):
    success: str
    fail: str
    inapplicable: str


class GeographyPartition(BaseModel):
    """One column the timeseries/baseline join has to match on besides building id."""

    # The column in the timeseries table. On a published run this is a Hive partition key,
    # such as "state" or "gea_region".
    timeseries_column: str
    # The matching column in the baseline. Left unset, it is the timeseries name behind the
    # characteristics prefix, which is right for "state" -> "in.state". It is not always
    # derivable: the timeseries is partitioned on "gea_region" while the baseline calls the
    # same thing "in.cambium_grid_region", so that pair has to be spelled out.
    baseline_column: Optional[str] = None
    # How the timeseries partition spells a value the baseline spells differently. The
    # published partition value is a slug of the baseline value -- the timeseries is
    # partitioned on "northern_grid_east" while the baseline says "Northern Grid East" --
    # because a partition value has to survive being a directory name. Set "lower_snake" to
    # have the join apply that same formatting to the baseline column before comparing;
    # leave unset where both sides already spell the value the same way.
    baseline_value_format: Optional[Literal["lower_snake"]] = None

    def baseline_name(self, characteristics_prefix: str = "") -> str:
        """The baseline's name for this column, derived from the prefix unless given."""
        return self.baseline_column or f"{characteristics_prefix}{self.timeseries_column}"


def as_geography_partitions(value: Any) -> list[GeographyPartition]:
    """Normalise the several ways a geography partition may be written.

    A bare column name, a list of names, or full pairs all end up as a list of
    GeographyPartition, so the config stays terse where the prefix rule holds and explicit
    where it does not.
    """
    if value is None:
        return []
    if isinstance(value, (str, dict, GeographyPartition)):
        value = [value]
    partitions = []
    for item in value:
        if isinstance(item, GeographyPartition):
            partitions.append(item)
        elif isinstance(item, str):
            partitions.append(GeographyPartition(timeseries_column=item))
        else:
            partitions.append(GeographyPartition.model_validate(item))
    return partitions


class Structure(BaseModel):
    # whether the baseline timeseries is copied for unapplicable buildings in an upgrade
    inapplicables_have_ts: bool
    # The columns, besides building id, that the timeseries/baseline join has to match on,
    # when the baseline metadata holds one row per (building, geography) rather than one row
    # per building. Runs whose dwelling units are allocated across geographies are published
    # that way: a building carries one weight per geography its units landed in, and its
    # timeseries is written once per geography as well. Joining such tables on building id
    # alone gives a cross product, so the join has to match on geography too.
    #
    # There can be more than one such column, and matching on a subset is no safer than
    # matching on none. A run partitioned by state and by GEA emissions region is the case
    # that forced the list: on new_sampling_test_12_15_two_upgrades every building falls in
    # exactly one state, because the sampling regions are County x PUMA cells and PUMAs do
    # not cross state lines, while 22,947 (upgrade, building, state) keys span two or three
    # GEA regions because those boundaries cut through states. Matching on state alone there
    # inflates every total by 1.1691x -- exactly what matching on building id alone does --
    # while passing the validation below, which is the worst way to be wrong.
    #
    # Write a bare name where the baseline column is the timeseries name behind the
    # characteristics prefix, and a pair where it is not. Leave unset for the usual
    # one-row-per-building publications, where building id alone is the right join.
    geography_partition: list[GeographyPartition] = []

    @field_validator("geography_partition", mode="before")
    @classmethod
    def _as_partition_list(cls, value: Any) -> list[GeographyPartition]:
        return as_geography_partitions(value)


class DBSchema(BaseModel):
    table_suffix: TableSuffix
    column_prefix: ColumnPrefix
    column_names: ColumnNames
    completion_values: CompletionValues
    structure: Structure
