"""Annual loss persistence and pairing on known offline books."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import crc_framework as cf
import numpy
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

from crc_sdk._dataset_schema import (
    ExecutionCounts,
    ExecutionReport,
    ResourceIdentity,
    SourceIdentity,
    _dump,
)
from crc_sdk._declarations import ScientificValue
from crc_sdk._errors import ValidationError
from crc_sdk._loss_artifact import (
    _DOCUMENT,
    _DOCUMENT_DIGEST,
    LossArtifact,
    LossResult,
    _sha256,
    make_loss_result,
    write_loss_artifact,
)
from crc_sdk._loss_inputs import _LossInputs


def _digest(character: str) -> str:
    return "sha256:" + character * 64


def _sample(
    *,
    end: float = 0.25,
    stream: int = 0,
    include_components: bool = False,
    currency: str = "EUR",
    trials: int = 15,
    uncertainty: cf.SecondaryUncertainty = cf.SecondaryUncertainty.beta(0),
    vulnerability: str = "c",
    retrieved_day: int = 1,
    dependence: cf.PerilDependence | None = None,
    wind_deductible: float = 10,
) -> LossResult:
    curve = cf.QuantileCurve(
        [0, 0.5, 1], [0, 0, end] if dependence is None else [end, end, end]
    )
    interests = (
        cf.InsuredInterest(
            "dock",
            longitude=10,
            latitude=40,
            total_insured_value=100,
            damage_curve=curve,
        ),
        cf.InsuredInterest(
            "store",
            longitude=11,
            latitude=41,
            total_insured_value=200,
            damage_curve=curve,
        ),
    )
    source = SourceIdentity(
        "local",
        "flood",
        resources=(
            ResourceIdentity(
                "file:///hazard.parquet",
                _digest("d"),
                "CC0-1.0",
                "Provider",
                datetime(2026, 1, retrieved_day, tzinfo=UTC),
            ),
        ),
    )
    evidence: dict[str, ScientificValue] = {
        "damage_response": "damage",
        "response_model_sha256": _digest("b"),
        "vulnerability_sha256": _digest(vulnerability),
        "member_id": None,
        "variable_id": "flood-depth",
        "scenario_id": None,
        "period_id": None,
        "series": {
            "variable": {"id": "flood-depth"},
            "scenario": None,
            "period": None,
            "probability": {"kind": "annual", "tail": "upper"},
        },
        "probability_grid": [0, 0.5, 1],
        "tail_completion": None,
        "matched_support_count": 1,
        "matched_supports_sha256": _digest("e"),
        "resolved_impacts": [
            {
                "resolution_id": _digest("b"),
                "impact_sha256": _digest("b"),
                "asset_count": 2,
            }
        ],
        "input_resources": [
            {
                "member_id": None,
                "resource_id": None,
                "source": None,
                "transformations": [],
            }
        ],
    }
    spec = cf.AnnualLossSpec(trials=trials, secondary_uncertainty=uncertainty)
    book = _digest("a")
    flood = _LossInputs(
        interests=interests,
        book_sha256=book,
        terms_sha256=_digest("0"),
        input_sha256=_digest("1" if end == 0.25 else "2"),
        evidence=evidence,
        report=ExecutionReport(
            True,
            True,
            counts=ExecutionCounts(requested=6, produced=6, matched_assets=2),
            source_identities=(source,),
        ),
    )
    peril_inputs = {"flood": flood}
    report = flood.report
    if dependence is None:
        sample = cf.simulate_annual_losses(
            interests,
            spec=spec,
            secondary_stream=stream,
            include_components=include_components,
        )
    else:
        wind_interests = tuple(
            cf.InsuredInterest(
                interest.id,
                longitude=interest.longitude,
                latitude=interest.latitude,
                total_insured_value=interest.total_insured_value,
                damage_curve=curve,
                terms=cf.PolicyTerms(deductible=wind_deductible),
            )
            for interest in interests
        )
        peril_inputs["wind"] = replace(
            flood,
            interests=wind_interests,
            terms_sha256=_sha256(str(wind_deductible).encode()),
        )
        sample = cf.simulate_separate_peril_losses(
            {name: inputs.interests for name, inputs in peril_inputs.items()},
            dependence=dependence,
            spec=spec,
            secondary_stream=stream,
            include_components=include_components,
        )
        report = replace(
            report, counts=ExecutionCounts(requested=12, produced=12, matched_assets=2)
        )
    return make_loss_result(
        sample,
        peril_inputs=peril_inputs,
        dependence=dependence,
        currency=currency,
        valuation_basis="replacement cost",
        portfolio_sha256=book,
        report=report,
    )


def _assert_schema(document: dict[str, Any]) -> None:
    schema_resources: dict[str, Resource[Any]] = {}
    for package in ("crc_sdk", "crc_framework"):
        root = files(package).joinpath("contracts")
        schemas = list(root.iterdir())
        for entry in schemas:
            if entry.is_dir():
                for schema in entry.iterdir():
                    if schema.name.endswith(".schema.json"):
                        value = json.loads(schema.read_text(encoding="utf-8"))
                        schema_resources[value["$id"]] = Resource.from_contents(value)
    resource = schema_resources[
        "https://climateriskcommons.org/schemas/annual-loss/1.0"
    ]
    Draft202012Validator.check_schema(resource.contents)
    validator = Draft202012Validator(
        resource.contents,
        registry=Registry().with_resources(schema_resources.items()),
        format_checker=FormatChecker(),
    )
    validator.validate(document)


@pytest.mark.parametrize("components", (False, True))
def test_loss_parquet_roundtrip_and_json_schema(
    tmp_path: Path, *, components: bool
) -> None:
    expected = _sample(include_components=components, trials=4100)
    path = tmp_path / "loss.parquet"
    saved = write_loss_artifact(path, expected)
    assert saved.validate().valid is True
    reopened = LossArtifact.open(path)
    assert reopened.report == expected.report
    actual = reopened.read()
    assert actual.metadata == expected.metadata
    assert actual.metadata.perils["flood"].series.variable.id == "flood-depth"
    assert actual.metadata.perils["flood"].damage_response == "damage"
    assert actual.summary(levels=[0.95]) == expected.summary(levels=[0.95])
    assert actual.trial_ids == range(4100)
    numpy.testing.assert_array_equal(actual.totals, expected.totals)
    with pytest.raises(ValueError, match="WRITEABLE"):
        actual.totals.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        actual.metadata.run_id = "forged"  # type: ignore[misc]
    if components:
        assert expected.components is not None and actual.components is not None
        assert tuple(actual.components) == ("dock", "store")
        for identifier in actual.components:
            numpy.testing.assert_array_equal(
                actual.components[identifier], expected.components[identifier]
            )
            assert not actual.components[identifier].flags.writeable
    else:
        assert actual.components is None
    rows = pq.read_table(path).to_pylist()
    _assert_schema({"metadata": json.loads(reopened.metadata.to_json()), "rows": rows})


def test_lognormal_uncertainty_roundtrip_and_pairing(tmp_path: Path) -> None:
    model = cf.SecondaryUncertainty.lognormal(0.4, upper=0.8)
    result = _sample(uncertainty=model)
    path = tmp_path / "lognormal.parquet"
    write_loss_artifact(path, result)
    reopened = LossArtifact.open(path).read()
    assert reopened.metadata.spec.secondary_uncertainty == model
    metadata = json.loads(reopened.metadata.to_json())
    assert metadata["spec"]["secondary_uncertainty"] == {
        "kind": "lognormal",
        "sigma": 0.4,
        "upper": 0.8,
    }
    _assert_schema({"metadata": metadata, "rows": pq.read_table(path).to_pylist()})
    baseline = _sample(stream=1)
    with pytest.raises(ValueError, match="spec"):
        reopened.compare(baseline)


def test_fresh_loss_result_snapshots_mutable_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulate = cf.simulate_annual_losses
    buffers: list[numpy.typing.NDArray[numpy.float64]] = []

    def mutable_simulation(*args: Any, **kwargs: Any) -> cf.AnnualLossSimulation:
        sample = simulate(*args, **kwargs)
        assert sample.components is not None
        totals = sample.totals.copy()
        components = {key: values.copy() for key, values in sample.components.items()}
        buffers.extend([totals, *components.values()])
        object.__setattr__(sample, "totals", totals)
        object.__setattr__(sample, "components", components)
        return sample

    monkeypatch.setattr(cf, "simulate_annual_losses", mutable_simulation)
    result = _sample(include_components=True)
    assert result.components is not None
    for values in (result.totals, *result.components.values()):
        with pytest.raises(ValueError, match="WRITEABLE"):
            values.setflags(write=True)
    summary = result.summary()
    for buffer in buffers:
        buffer.fill(42)
    assert result.summary() == summary


def test_run_identity_and_paired_reopened_comparison(tmp_path: Path) -> None:
    baseline = _sample()
    augmented = _sample(include_components=True, retrieved_day=2)
    assert baseline.metadata.run_id == augmented.metadata.run_id
    assert baseline.metadata.totals_sha256 == augmented.metadata.totals_sha256
    assert augmented.metadata.components_sha256 is not None
    assert baseline.report != augmented.report
    future = _sample(end=0.5, stream=4)
    assert future.metadata.run_id != baseline.metadata.run_id
    path = tmp_path / "future.parquet"
    write_loss_artifact(path, future)
    loading = LossArtifact.open(path).read().compare(baseline)
    assert loading.baseline_run_id == baseline.metadata.run_id
    assert loading.future_run_id == future.metadata.run_id
    assert loading.trial_ids == baseline.trial_ids
    numpy.testing.assert_array_equal(
        loading.trial_differences, future.totals - baseline.totals
    )
    assert loading.average_annual_loss_change == pytest.approx(
        baseline.summary().average_annual_loss
    )
    with pytest.raises(ValueError, match="secondary_stream must differ"):
        future.compare(future)
    with pytest.raises(ValueError, match="currency"):
        future.compare(_sample(currency="USD"))
    with pytest.raises(ValueError, match="vulnerability_sha256"):
        future.compare(_sample(vulnerability="f"))
    with pytest.raises(ValueError, match="spec"):
        future.compare(_sample(trials=12))


@pytest.mark.parametrize("components", (False, True))
@pytest.mark.parametrize("model", ("independent", "declared", "calibrated"))
def test_separate_peril_artifact_counts_book_once_and_reopens(
    tmp_path: Path, *, components: bool, model: str
) -> None:
    declared = cf.PerilDependence.from_correlation(
        ["wind", "flood"], [[1, 0.25], [0.25, 1]], calibration_source="example"
    )
    independent = cf.PerilDependence.independent()
    calibrated = cf.PerilDependence.calibrate(
        ["wind", "flood"],
        [[0.2, 0.2], [0.75, 0.4], [0.5, 0.7], [0.8, 0.9]],
        calibration_source="synthetic same-year records",
    )
    dependence = {
        "independent": independent,
        "declared": declared,
        "calibrated": calibrated,
    }[model]
    expected = _sample(end=1, include_components=components, dependence=dependence)
    path = tmp_path / "portfolio.parquet"
    write_loss_artifact(path, expected)
    reopened = LossArtifact.open(path).read()

    assert tuple(reopened.metadata.perils) == ("flood", "wind")
    assert reopened.metadata.dependence == dependence
    assert reopened.metadata.total_insured_value == 300
    assert reopened.report.counts.matched_assets == 2
    numpy.testing.assert_array_equal(reopened.totals, [580.0] * len(reopened.trial_ids))
    assert reopened.summary() == expected.summary()
    if components:
        assert reopened.components is not None
        assert tuple(reopened.components) == ("flood", "wind")
        assert reopened.components["flood"][0] == 300
        assert reopened.components["wind"][0] == 280
    else:
        assert reopened.components is None
    _assert_schema(
        {
            "metadata": json.loads(reopened.metadata.to_json()),
            "rows": pq.read_table(path).to_pylist(),
        }
    )

    baseline = _sample(end=0.5, stream=1, dependence=dependence)
    assert reopened.compare(baseline).average_annual_loss_change == 300
    with pytest.raises(ValueError, match="terms_sha256 for 'wind'"):
        reopened.compare(
            _sample(end=0.5, stream=1, dependence=dependence, wind_deductible=20)
        )
    with pytest.raises(ValueError, match="dependence"):
        reopened.compare(
            _sample(
                stream=1,
                dependence=declared if dependence == independent else independent,
            )
        )


def test_loss_write_preserves_destination_until_verified(tmp_path: Path) -> None:
    original = _sample()
    path = tmp_path / "loss.parquet"
    write_loss_artifact(path, original)
    original_bytes = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_loss_artifact(path, _sample(end=0.5))

    def fail(completed: int, total: int) -> None:
        assert completed == total
        raise RuntimeError("callback stopped the write")

    with pytest.raises(RuntimeError, match="stopped"):
        write_loss_artifact(path, _sample(end=0.5), overwrite=True, progress=fail)
    assert path.read_bytes() == original_bytes
    assert tuple(tmp_path.iterdir()) == (path,)


def test_loss_artifact_detects_schema_footer_and_payload_corruption(
    tmp_path: Path,
) -> None:
    result = _sample()
    path = tmp_path / "loss.parquet"
    write_loss_artifact(path, result)
    with pq.ParquetFile(path) as artifact:
        footer = artifact.metadata.metadata
        assert footer is not None
        footer = {key: value for key, value in footer.items() if key != b"ARROW:schema"}
        table = artifact.read().replace_schema_metadata(footer)
    modified = table.set_column(0, table.schema.field(0), pa.array(range(1, 16)))
    pq.write_table(modified, path)
    opened = LossArtifact.open(path)
    with pytest.raises(ValidationError, match="trial IDs"):
        opened.read()
    assert opened.validate().valid is False
    modified = table.set_column(1, table.schema.field(1), pa.array([0.0] * 15))
    pq.write_table(modified, path)
    with pytest.raises(ValidationError, match="totals checksum"):
        opened.read()
    oversized = table.set_column(
        1,
        table.schema.field(1),
        pa.array([result.metadata.total_insured_value + 1] * 15),
    )
    pq.write_table(oversized, path)
    with pytest.raises(ValidationError, match="exceed total insured value"):
        opened.read()
    forged = json.loads(footer[_DOCUMENT])
    forged["perils"]["other-peril"] = forged["perils"].pop("flood")
    document = _dump(forged).encode()
    pq.write_table(table.replace_schema_metadata({**footer, _DOCUMENT: document}), path)
    with pytest.raises(ValidationError, match="metadata checksum"):
        opened.read()
    pq.write_table(
        table.replace_schema_metadata(
            {
                **footer,
                _DOCUMENT: document,
                _DOCUMENT_DIGEST: _sha256(document).encode(),
            }
        ),
        path,
    )
    with pytest.raises(ValidationError, match="run identity"):
        opened.read()

    forged = json.loads(footer[_DOCUMENT])
    forged["report"]["counts"]["produced"] -= 1
    document = _dump(forged).encode()
    pq.write_table(
        table.replace_schema_metadata(
            {
                **footer,
                _DOCUMENT: document,
                _DOCUMENT_DIGEST: _sha256(document).encode(),
            }
        ),
        path,
    )
    with pytest.raises(ValidationError, match="complete insured book"):
        opened.read()
