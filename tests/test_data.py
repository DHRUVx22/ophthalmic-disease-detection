import numpy as np
import pandas as pd
import pytest

from retina.config import CLASSES, SPLIT_FILE
from retina.data import describe, grouped_split, merge_groups, random_split


def test_augmented_copies_share_a_group():
    assert describe("cataract", "_12_111.jpg") == describe("cataract", "_12_999.jpg")
    assert describe("cataract", "_12_111.jpg") != describe("glaucoma", "_12_111.jpg")


def test_both_eyes_share_a_group_across_odir_folders():
    assert describe("normal", "55_left.jpg") == describe("glaucoma", "55_right.jpg")
    assert describe("normal", "55_left.jpg") != describe("diabetic_retinopathy", "55_left.jpeg")


def test_merge_groups_follows_chains():
    ids = merge_groups(["a", "b", "b", "c", "d"], [(0, 1), (2, 3)])
    assert len(set(ids[:4])) == 1
    assert ids[4] != ids[0]


def test_grouped_split_keeps_groups_whole():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(400), 3)
    labels = np.array(CLASSES)[rng.integers(0, 4, 400)][groups]
    split = grouped_split(labels, groups)
    frame = pd.DataFrame({"g": groups, "s": split})
    assert frame.groupby("g").s.nunique().max() == 1
    assert (split == "train").mean() == pytest.approx(0.7, abs=0.05)


def test_random_split_proportions():
    split = random_split(np.repeat(np.arange(4), 100))
    assert (split == "test").sum() == 60


def test_committed_split_has_no_leakage():
    df = pd.read_csv(SPLIT_FILE)
    assert df.groupby("group").split.nunique().max() == 1
    assert df.file.is_unique
    # the file name rules must agree with the stored groups
    keys = [describe(*f.split("/"))[1] for f in df.file]
    assert df.groupby(keys).split.nunique().max() == 1
