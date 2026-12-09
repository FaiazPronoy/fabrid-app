from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

from defects import enhance, pack
from defects.checkpoint import CheckpointError, class_names, unpack
from defects.labels import CLASSES
from defects.models import BUILDERS
from defects.registry import find

SPEC = find("fabrid_hybrid")
KEYS = (Path(__file__).parent / "hybrid_keys.txt").read_text(encoding="utf-8").split()
NAMES = ["Needle Mark Defect", "hole Defect", "missing yarn Defect", "stain Defect"]
CONFIG = {"num_classes": 5, "include_p2": True, "use_mssa": True, "img_size": 640}


def bundle(**changes) -> dict:
    data = {
        "model_state_dict": OrderedDict(a=1),
        "class_names": NAMES,
        "preprocess": "clahe_gabor",
        "model_config": dict(CONFIG),
    }
    data.update(changes)
    return data


def textured(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)


def test_registry_entry_matches_training_bundle():
    assert SPEC.kind == "hybrid" and SPEC.kind in BUILDERS
    assert SPEC.class_offset == 1
    assert SPEC.default_threshold == 0.25
    assert not SPEC.evaluated
    assert SPEC.settings["preprocess"] == {
        "clahe_clip": 2.0,
        "clahe_tile": 8,
        "gabor_frequency": 0.18,
        "gabor_sigma": 3.0,
        "gabor_gamma": 0.5,
        "gabor_strength": 0.15,
    }
    angles = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
    assert angles == enhance.GABOR_ANGLES


def test_clahe_gabor_is_clahe_then_gabor():
    pytest.importorskip("cv2")
    settings = SPEC.settings["preprocess"]
    pixels = textured()
    out = enhance.clahe_gabor(pixels, settings)
    step = enhance.clahe(pixels, settings["clahe_clip"], settings["clahe_tile"])
    expected = enhance.gabor(
        step,
        settings["gabor_frequency"],
        settings["gabor_sigma"],
        settings["gabor_gamma"],
        settings["gabor_strength"],
    )
    assert out.dtype == np.uint8 and out.shape == pixels.shape
    assert np.array_equal(out, expected)
    assert not np.array_equal(out, pixels)
    assert np.array_equal(out, enhance.clahe_gabor(pixels, settings))


def test_class_names_are_normalised():
    assert class_names(NAMES) == list(CLASSES)


def test_unpack_returns_state_dict():
    assert unpack(bundle(), "x.pth", CLASSES, "clahe_gabor", 640) == OrderedDict(a=1)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"class_names": list(reversed(NAMES))}, "names classes"),
        ({"preprocess": "original"}, "preprocessing"),
        ({"model_config": {**CONFIG, "include_p2": False}}, "model settings"),
        ({"model_config": {**CONFIG, "img_size": 512}}, "model settings"),
    ],
)
def test_unpack_refuses_a_different_bundle(changes, message):
    with pytest.raises(CheckpointError, match=message):
        unpack(bundle(**changes), "x.pth", CLASSES, "clahe_gabor", 640)


def test_unpack_refuses_a_plain_state_dict():
    with pytest.raises(CheckpointError, match="model_state_dict"):
        unpack(OrderedDict(a=1), "x.pth", CLASSES, "clahe_gabor", 640)


def test_pack_entry_uses_app_labels():
    found = {
        "class_name": "missing yarn Defect",
        "confidence": 0.75,
        "box_xyxy": [1, 2, 3, 4],
        "area_pixels": 9,
    }
    assert pack.entry(found) == {
        "label": "missing yarn",
        "score": 0.75,
        "box": [1.0, 2.0, 3.0, 4.0],
        "mask_area": 9,
    }


def test_network_has_the_checkpoint_keys():
    pytest.importorskip("torchvision")
    from defects.hybrid import build

    model = build(SPEC.settings)
    assert sorted(model.state_dict()) == sorted(KEYS)
    assert len(KEYS) == 588
