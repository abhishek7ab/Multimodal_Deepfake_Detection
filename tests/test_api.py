"""Test all REST routes with detector stubs instead of model weights."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from media_validation import MAX_UPLOAD_BYTES

ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ("image", "audio", "video")


def load_module(path, name, stubs):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**stubs, name: module}):
        spec.loader.exec_module(module)
    return module


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.stubs = {}
        self.predictors = {}
        for modality in MODALITIES:
            package_name = f"{modality}_model"
            package = types.ModuleType(package_name)
            package.__path__ = [str(ROOT / package_name)]
            predictor = Mock(return_value={"modality": modality, "label": "REAL"})
            self.predictors[modality] = predictor
            submodule_name = f"{package_name}.{modality}_predict"
            submodule = types.ModuleType(submodule_name)
            setattr(submodule, f"predict_{modality}_bytes", predictor)
            self.stubs.update({package_name: package, submodule_name: submodule})
        app = load_module(ROOT / "main.py", "_test_unified_api", self.stubs)
        self.client = TestClient(app.app)
        self.addCleanup(self.client.close)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})

    def test_valid_upload_calls_each_detector(self):
        for modality in MODALITIES:
            with self.subTest(modality=modality):
                response = self.client.post(f"/{modality}/predict", files={"file": ("test.bin", b"abc")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["modality"], modality)
                self.predictors[modality].assert_called_once_with(b"abc", filename="test.bin")

    def test_empty_upload_is_rejected_before_inference(self):
        for modality in MODALITIES:
            with self.subTest(modality=modality):
                response = self.client.post(f"/{modality}/predict", files={"file": ("test.bin", b"")})
                self.assertEqual(response.status_code, 400)
                self.predictors[modality].assert_not_called()

    def test_oversized_upload_rejected_before_inference(self):
        for modality in MODALITIES:
            with self.subTest(modality=modality), patch.dict(MAX_UPLOAD_BYTES, {modality: 3}):
                response = self.client.post(f"/{modality}/predict", files={"file": ("test.bin", b"abcd")})
                self.assertEqual(response.status_code, 413)
                self.predictors[modality].assert_not_called()

    def test_inference_failure_returns_generic_error(self):
        self.predictors["image"].side_effect = RuntimeError("private internal path")
        with self.assertLogs("api_uploads", level="ERROR"):
            response = self.client.post("/image/predict", files={"file": ("test.bin", b"abc")})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private internal path", response.text)

    def test_standalone_services_use_same_limits(self):
        for modality in MODALITIES:
            with self.subTest(modality=modality):
                module = load_module(
                    ROOT / f"{modality}_model" / "app.py", f"{modality}_model.app", self.stubs
                )
                with TestClient(module.app) as client, patch.dict(MAX_UPLOAD_BYTES, {modality: 2}):
                    response = client.post("/predict", files={"file": ("sample.bin", b"abc")})
                    self.assertEqual(response.status_code, 413)
                    self.predictors[modality].assert_not_called()
