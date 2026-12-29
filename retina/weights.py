"""Download the trained weights from the GitHub release.

    python -m retina.weights
"""
import argparse
import hashlib
import urllib.request

from .config import MODEL_DIR

URL = "https://github.com/DHRUVx22/ophthalmic-disease-detection/releases/download/v1.0.0/"
SHA256 = {
    "web.onnx": "096dbc1d7d30630457332183e69bf68d678c45e0b77cf7ea1d5a017047445455",
    "resnet18.pt": "f3d87b4c242f92efca540d8256614e20fd457428dd81487cb3b920add1dc8b72",
    "resnet50.pt": "8eb26c9aa419aaf0519fd994b12cb5c11ce06ae862a7166bccc9faa737c63b49",
    "efficientnet_b0.pt": "e4d1f79a87657c35481fe8cde1fbbf62d04fc067328203d99fec51f0cef4878e",
    "small_cnn.pt": "71527c2f562ab9b641bbc0d6313a2d254ec54d7c4db5fa7ef019ef23df7340c4",
    "resnet18.onnx": "7bce45a43d96255b090fcb5d63a2e68040bbde0ec437fa8021466c1a644e220a",
    "resnet18_int8.onnx": "ac5eda5c78fb5d2f468bb7f5c83a8936d604db26478fbd1a5b835b06b43e3fad",
}


def download(name):
    target = MODEL_DIR / name
    if target.exists():
        print(f"{target} already exists")
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    print(f"downloading {name}")
    urllib.request.urlretrieve(URL + name, part)
    if hashlib.sha256(part.read_bytes()).hexdigest() != SHA256[name]:
        part.unlink()
        raise SystemExit("Checksum does not match, download discarded. Try again.")
    part.rename(target)


def main():
    p = argparse.ArgumentParser(description="Download trained weights")
    p.add_argument("names", nargs="*", default=["resnet18.pt"], help=", ".join(SHA256))
    for name in p.parse_args().names:
        if name not in SHA256:
            raise SystemExit(f"Unknown file {name}. Available: {', '.join(SHA256)}")
        download(name)


if __name__ == "__main__":
    main()
