"""Lightweight regression tests: no TensorFlow, media files or network needed."""

import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from config import build_prediction_result, normalize_probabilities
from media_validation import MAX_UPLOAD_BYTES, result_matches_upload, validate_upload_size


class PredictionContractTests(unittest.TestCase):
    def test_binary_head_converts_to_real_fake_order(self):
        np.testing.assert_allclose(normalize_probabilities([0.8]), [0.2, 0.8], rtol=1e-6)

    def test_two_class_scores_are_normalized(self):
        np.testing.assert_allclose(normalize_probabilities([0.2, 0.4]), [1/3, 2/3], rtol=1e-6)

    def test_rejects_invalid_model_outputs(self):
        for raw in ([], [np.nan], [np.inf], [-0.1], [1.1], [0, 0], [0.5, np.nan], [0.1, 0.2, 0.7]):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    normalize_probabilities(raw)

    def test_rejects_invalid_threshold(self):
        for threshold in (-0.1, 1.1, np.nan, np.inf):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    build_prediction_result("image", [0.7, 0.3], threshold, "stub")

    def test_boundary_is_classified_as_fake(self):
        result = build_prediction_result("image", [0.5, 0.5], 0.5, "stub")
        self.assertEqual(result["label"], "FAKE")
        self.assertTrue(result["is_deepfake"])

    def test_below_threshold_is_real(self):
        result = build_prediction_result("audio", [0.8, 0.2], 0.5, "stub")
        self.assertEqual(result["label"], "REAL")
        self.assertFalse(result["is_deepfake"])


class UploadContractTests(unittest.TestCase):
    def test_limits_apply_per_modality(self):
        for modality, limit in MAX_UPLOAD_BYTES.items():
            with self.subTest(modality=modality):
                validate_upload_size(modality, limit)
                with self.assertRaises(ValueError):
                    validate_upload_size(modality, limit + 1)
                with self.assertRaises(ValueError):
                    validate_upload_size(modality, 0)

    def test_matching_upload_shows_result(self):
        digest = hashlib.sha256(b"first").hexdigest()
        self.assertTrue(result_matches_upload({"filename": "clip.mp4", "sha256": digest}, "clip.mp4", digest))

    def test_result_cannot_match_removed_or_replaced_upload(self):
        first = hashlib.sha256(b"first").hexdigest()
        second = hashlib.sha256(b"second").hexdigest()
        stored = {"filename": "clip.mp4", "sha256": first}
        self.assertFalse(result_matches_upload(stored, "clip.mp4", second))
        self.assertFalse(result_matches_upload(stored, "other.mp4", first))
        self.assertFalse(result_matches_upload(stored, "", None))
        self.assertFalse(result_matches_upload(None, "clip.mp4", first))
