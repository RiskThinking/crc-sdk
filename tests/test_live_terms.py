"""The live checks' terms assertion fails when a data resource lacks terms."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from crc_sdk import ResourceIdentity, SourceIdentity
from tests.test_live_sources import assert_terms

DIGEST = "sha256:" + "0" * 64
NOW = datetime.now(UTC)
CATALOGUE = ResourceIdentity(
    "https://cmip6-pds.s3.us-west-2.amazonaws.com/pangeo-cmip6.csv",
    DIGEST,
    retrieved_at=NOW,
)
LISTING = ResourceIdentity(
    "https://nex-gddp-cmip6.s3.us-west-2.amazonaws.com/?list-type=2&prefix=x",
    DIGEST,
    retrieved_at=NOW,
)
DATA = ResourceIdentity(
    "https://example.test/data.nc#crc-variable=pr",
    DIGEST,
    license="CC-BY-4.0",
    attribution="Publisher",
    retrieved_at=NOW,
)


def source(*resources: ResourceIdentity) -> list[SourceIdentity]:
    return [SourceIdentity("provider", "product", resources=resources)]


def test_discovery_resources_need_no_terms() -> None:
    assert_terms(source(CATALOGUE, LISTING, DATA))


HEADER = replace(DATA, uri="https://example.test/data.nc#crc-header=pr")


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (replace(HEADER, license=None), "no licence"),
        (replace(HEADER, attribution=None), "no attribution"),
        (replace(HEADER, retrieved_at=None), "no retrieval time"),
    ],
)
def test_every_data_resource_needs_terms(
    header: ResourceIdentity, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        assert_terms(source(DATA, header))


def test_terms_on_a_catalogue_alone_do_not_count() -> None:
    catalogue = replace(CATALOGUE, license="CC-BY-4.0", attribution="Publisher")
    bare = replace(DATA, license=None, attribution=None)
    with pytest.raises(AssertionError, match="no licence"):
        assert_terms(source(catalogue, bare))
