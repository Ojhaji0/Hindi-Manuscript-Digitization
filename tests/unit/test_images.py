"""Image preprocessing and augmentation on synthetic pages."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from manuscript_digitizer import augmentation, preprocessing
from manuscript_digitizer.exceptions import ImageLoadError


@pytest.fixture
def page(page_factory):
    return page_factory(lines=["line one", "line two", "line three"])


class TestPreprocessing:
    def test_output_is_binary_and_cropped(self, page):
        out = preprocessing.preprocess_image(str(page))
        assert out.ndim == 2
        assert set(np.unique(out)) <= {0, 255}
        assert out.shape == (400 - 20, 600 - 20)  # default 10px border on each side

    def test_text_stays_dark_on_light(self, page):
        out = preprocessing.preprocess_image(str(page), {"use_otsu": True})
        assert (out == 255).mean() > 0.5  # mostly background
        assert (out == 0).any()  # some ink survived

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ImageLoadError):
            preprocessing.preprocess_image(str(tmp_path / "nope.png"))

    def test_even_kernel_and_block_sizes_are_made_odd(self):
        img = np.full((50, 50), 200, np.uint8)
        assert preprocessing.denoise(img, 4).shape == img.shape
        assert preprocessing.binarize(img, block_size=14).shape == img.shape

    def test_grayscale_passthrough(self):
        gray = np.zeros((10, 10), np.uint8)
        assert preprocessing.to_grayscale(gray) is gray

    def test_deskew_straightens_a_rotated_page(self, page_factory):
        skewed = page_factory("skewed.png", ["a long line of text here"] * 5, skew=4)
        gray = preprocessing.to_grayscale(cv2.imread(str(skewed)))
        binary = preprocessing.binarize(gray, use_otsu=True)
        before = abs(preprocessing._compute_skew_angle(binary))
        after = abs(preprocessing._compute_skew_angle(preprocessing.deskew(binary, 0.5)))
        assert after < before

    def test_blank_page_has_no_skew(self):
        blank = np.full((100, 100), 255, np.uint8)
        assert preprocessing._compute_skew_angle(blank) == 0.0
        assert preprocessing.deskew(blank) is blank

    def test_save_preprocessed(self, page, tmp_path):
        out = tmp_path / "out.png"
        assert preprocessing.save_preprocessed(str(page), str(out)) == str(out)
        assert cv2.imread(str(out)) is not None


class TestAugmentation:
    def test_identity_config_returns_same_pixels(self, page):
        img = cv2.imread(str(page))
        same = augmentation.augment_image(img, {"name": "none"}, np.random.default_rng(0))
        assert np.array_equal(same, img)

    def test_each_transform_changes_the_image(self, page):
        img = cv2.imread(str(page))
        for cfg in (
            {"rotation": 5},
            {"brightness": 40},
            {"contrast": 1.5},
            {"noise_sigma": 10},
            {"blur_k": 4},
        ):
            out = augmentation.augment_image(img, cfg, np.random.default_rng(0))
            assert out.shape == img.shape
            assert out.dtype == np.uint8
            assert not np.array_equal(out, img), cfg

    def test_same_seed_same_output(self, page, tmp_path):
        a = augmentation.augment_single(str(page), str(tmp_path / "a"), max_variants=8, seed=1)
        b = augmentation.augment_single(str(page), str(tmp_path / "b"), max_variants=8, seed=1)
        assert len(a) == 8
        for pa, pb in zip(a, b):
            assert np.array_equal(cv2.imread(pa), cv2.imread(pb))

    def test_augment_folder(self, image_dir, tmp_path):
        count = augmentation.augment_folder(str(image_dir), str(tmp_path / "aug"), max_variants=2)
        assert count == 3 * 2
        assert len(list((tmp_path / "aug").iterdir())) == 6

    def test_augment_empty_folder(self, tmp_path):
        (tmp_path / "empty").mkdir()
        assert augmentation.augment_folder(str(tmp_path / "empty"), str(tmp_path / "o")) == 0

    def test_augment_single_missing_file(self, tmp_path):
        with pytest.raises(ImageLoadError):
            augmentation.augment_single(str(tmp_path / "x.png"), str(tmp_path / "o"))

    def test_config_names_are_unique(self):
        names = [c["name"] for c in augmentation.AUG_CONFIGS]
        assert len(names) == len(set(names))
