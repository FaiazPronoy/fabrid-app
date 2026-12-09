import json
from pathlib import Path

import pytest

from defects import card
from defects.registry import MODELS

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT.parent / "fabrid-benchmark"
BUNDLE = ROOT.parent / "hybrid_model"


def field(data, dotted):
    for part in dotted.split("."):
        data = data[part]
    return data


def test_card_has_entry_per_model_with_source():
    cards = card.read(ROOT / "model_card.json")
    for spec in (spec for spec in MODELS if spec.evaluated):
        entry = cards[spec.key]
        assert entry["metric"] == "mask AP50"
        assert entry["source"].startswith("fabrid-benchmark/results/")
        assert "not seen in training" in entry["split"]


def test_headline_wording():
    entry = card.read(ROOT / "model_card.json")["fabrimssa_net"]
    text = card.headline(entry)
    assert text.startswith("Test mask AP50: 0.336 (95% interval 0.232 to 0.433)")
    assert "not seen in training" in text
    assert "single seed" in text
    assert "without them the figure is 0.284 (95% interval 0.184 to 0.453)" in text
    assert card.short(entry) == "test mask AP50 0.336"


def test_unevaluated_model_card_says_not_comparable():
    cards = card.read(ROOT / "model_card.json")
    for spec in (spec for spec in MODELS if not spec.evaluated):
        entry = cards[spec.key]
        assert entry["source"].startswith("hybrid_model/")
        assert "not comparable" in card.headline(entry)
        assert "not seen in training" not in card.headline(entry)
        assert card.short(entry).endswith("not comparable")
        assert card.threshold(entry) == spec.default_threshold


def test_hybrid_headline_wording():
    text = card.headline(card.read(ROOT / "model_card.json")["fabrid_hybrid"])
    assert text.startswith("Author's test mask mAP50: 0.290, on 358 test images")
    assert "likely optimistic" in text


def test_missing_entry_says_not_evaluated():
    assert "not evaluated yet" in card.headline(None)
    assert "not evaluated yet" in card.headline({"value": None})


def test_missing_card_file_reads_empty(tmp_path):
    assert card.read(tmp_path / "none.json") == {}


@pytest.mark.skipif(not BENCHMARK.is_dir(), reason="benchmark repository not next to the app")
def test_card_values_match_benchmark_files():
    cards = card.read(ROOT / "model_card.json")
    for entry in cards.values():
        if not entry["source"].startswith("fabrid-benchmark/"):
            continue
        source = BENCHMARK / entry["source"].removeprefix("fabrid-benchmark/")
        data = json.loads(source.read_text(encoding="utf-8"))
        found = field(data, entry["field"])
        if isinstance(found, dict):
            assert found["value"] == entry["value"]
            assert [found["low"], found["high"]] == entry["interval"]
        else:
            assert found == entry["value"]
        if entry.get("sensitivity_field"):
            removed = field(data, entry["sensitivity_field"])
            assert f"without them the figure is {removed['value']:.3f}" in entry["note"]
            assert f"{removed['low']:.3f} to {removed['high']:.3f}" in entry["note"]


@pytest.mark.skipif(not BUNDLE.is_dir(), reason="hybrid model bundle not next to the app")
def test_hybrid_card_values_match_bundle_files():
    entry = card.read(ROOT / "model_card.json")["fabrid_hybrid"]
    metrics = json.loads((BUNDLE / "proposed_test_metrics.json").read_text(encoding="utf-8"))
    config = json.loads((BUNDLE / "deployment_config.json").read_text(encoding="utf-8"))
    assert metrics[entry["field"]] == entry["value"]
    assert metrics["test_images"] == 358
    assert config["confidence_threshold_default"] == entry["default_threshold"]["value"]
