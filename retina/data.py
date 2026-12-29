"""Dataset index, duplicate grouping, splitting, caching.

    python -m retina.data

The public "eye diseases classification" dataset is not a set of independent
images. About 1,240 cataract and glaucoma files are saved augmentations
(`_<index>_<random>.jpg`), left and right eyes of a patient sit side by side,
and some photos are repeated under unrelated names. A random split puts copies
of training images in the test set, so everything here is split by group.
"""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .config import CACHE_DIR, CLASSES, DATA_DIR, SEED, SPLIT_FILE
from .preprocess import preprocess, read_rgb

EXTENSIONS = {".jpg", ".jpeg", ".png"}
# Every known augmentation pair scores at least 0.98 (cosine, ResNet18 features).
DUPLICATE_SIMILARITY = 0.98


def describe(cls, name):
    """Return (source, group key) worked out from the file name."""
    if m := re.match(r"_(\d+)_\d+\.", name):
        return "augmented", f"{cls}-aug-{m[1]}"
    if m := re.match(r"(\d+)_(left|right)\.", name):
        # DR images are EyePACS, the rest are ODIR, and ODIR patient numbers are
        # shared between the cataract, glaucoma and normal folders.
        source = "eyepacs" if cls == "diabetic_retinopathy" else "odir"
        return source, f"{source}-{m[1]}"
    return "hospital", f"{cls}-{name}"


def scan(data_dir=DATA_DIR):
    rows = []
    for cls in CLASSES:
        for path in sorted((data_dir / cls).glob("*")):
            if path.suffix.lower() in EXTENSIONS:
                source, group = describe(cls, path.name)
                rows.append((f"{cls}/{path.name}", cls, source, group))
    if not rows:
        raise SystemExit(f"No images in {data_dir}. See the Dataset section of the README.")
    return pd.DataFrame(rows, columns=["file", "label", "source", "group"])


def _load(args):
    path, clahe = args
    return preprocess(read_rgb(path), clahe=clahe)


def load_images(files, data_dir=DATA_DIR, clahe=True):
    jobs = [(data_dir / f, clahe) for f in files]
    with ProcessPoolExecutor() as pool:
        return np.stack(list(pool.map(_load, jobs, chunksize=32)))


def similarity_matrix(images):
    """Best cosine similarity of each pair over the four flips."""
    from torchvision.models import ResNet18_Weights, resnet18

    from .models import get_device, normalise

    device = get_device()
    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    views = []
    with torch.inference_mode():
        for flips in ([], [2], [3], [2, 3]):
            feats = []
            for i in range(0, len(images), 128):
                x = normalise(torch.from_numpy(images[i:i + 128]).to(device))
                feats.append(torch.nn.functional.normalize(net(x.flip(flips)), dim=1).cpu())
            views.append(torch.cat(feats))
    sim = torch.stack([views[0] @ v.T for v in views]).amax(0)
    return torch.maximum(sim, sim.T).numpy()


def merge_groups(keys, pairs):
    """Union-find: rows sharing a key or linked by a pair get the same group id."""
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, key in enumerate(keys):
        parent[find(i)] = find(first.setdefault(key, i))
    for a, b in pairs:
        parent[find(a)] = find(b)
    _, ids = np.unique([find(i) for i in range(len(keys))], return_inverse=True)
    return ids


def grouped_split(labels, groups, seed=SEED):
    """70/15/15 split that never divides a group."""
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    split = np.full(len(labels), "train", dtype=object)
    for k, (_, idx) in enumerate(folds.split(labels, labels, groups)):
        if k < 6:
            split[idx] = "test" if k < 3 else "val"
    return split


def random_split(labels, seed=SEED):
    """The usual leaky split. Kept only to measure how much it flatters a model."""
    idx = np.arange(len(labels))
    train, rest = train_test_split(idx, test_size=0.3, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=np.asarray(labels)[rest],
                                 random_state=seed)
    split = np.full(len(labels), "train", dtype=object)
    split[val], split[test] = "val", "test"
    return split


def build_split(data_dir=DATA_DIR):
    df = scan(data_dir)
    # The same ODIR photo filed under two diseases has no single right answer.
    name = df.file.str.split("/").str[1]
    clash = (df.source == "odir") & name.duplicated(keep=False)
    df = df[~clash].reset_index(drop=True)

    sim = similarity_matrix(load_images(df.file, data_dir, clahe=False))
    pairs = np.argwhere(np.triu(sim, 1) >= DUPLICATE_SIMILARITY)
    df["group"] = merge_groups(df.group.tolist(), pairs)
    df["split"] = grouped_split(df.label.to_numpy(), df.group.to_numpy())
    print(f"dropped {clash.sum()} files with two different labels")
    print(f"{len(df)} images in {df.group.nunique()} groups, "
          f"largest group {df.group.value_counts().iloc[0]}")
    return df


def load_split():
    if not SPLIT_FILE.exists():
        raise SystemExit("No split file. Run: python -m retina.data")
    return pd.read_csv(SPLIT_FILE)


def load_cached(df, data_dir=DATA_DIR):
    """Preprocessed images for df, computed once and stored on disk."""
    path = CACHE_DIR / "images.npz"
    files = df.file.to_numpy(dtype=str)
    if path.exists():
        with np.load(path) as z:
            if np.array_equal(z["files"], files):
                return z["images"]
    images = load_images(files, data_dir)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, images=images, files=files)
    return images


def main():
    parser = argparse.ArgumentParser(description="Build the split file and image cache")
    parser.add_argument("--rebuild", action="store_true", help="recompute an existing split")
    args = parser.parse_args()
    if args.rebuild or not SPLIT_FILE.exists():
        df = build_split()
        SPLIT_FILE.parent.mkdir(exist_ok=True)
        df.to_csv(SPLIT_FILE, index=False)
    df = load_split()
    load_cached(df)
    print(pd.crosstab(df.label, df.split, margins=True))
    print(pd.crosstab(df.label, df.source))


if __name__ == "__main__":
    main()
