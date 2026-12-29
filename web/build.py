"""Build the static site into _site/.

    python -m web.build

Needs models/web.onnx (python -m retina.weights web.onnx) and downloads the
ONNX runtime from the npm registry.
"""
import base64
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from jinja2 import Template

from app.server import MAX_UPLOAD_MB, SAMPLES, load_metrics
from retina.config import CLASSES, LABELS, MODEL_DIR, ROOT

VERSION = "1.31.1"
SHA512 = "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
RUNTIME = ["dist/ort.wasm.min.mjs", "dist/ort-wasm-simd-threaded.mjs",
           "dist/ort-wasm-simd-threaded.wasm"]


def fetch_runtime(folder):
    url = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{VERSION}.tgz"
    data = urllib.request.urlopen(url).read()
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != SHA512:
        raise SystemExit("onnxruntime-web checksum does not match")
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for name in RUNTIME:
            (folder / Path(name).name).write_bytes(tar.extractfile(f"package/{name}").read())


def main():
    here, out = Path(__file__).parent, ROOT / "_site"
    cache = ROOT / "models" / f"ort-{VERSION}"
    if not cache.exists():
        fetch_runtime(cache)
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "app" / "static", out)
    shutil.copytree(cache, out / "ort")
    for name in ("backend.js", "pipeline.js"):
        shutil.copy(here / name, out / name)
    model = MODEL_DIR / "web.onnx"
    shutil.copy(model, out / "model.onnx")
    config = {**json.loads((here / "model.json").read_text()), "classes": CLASSES,
              "labels": LABELS, "bytes": model.stat().st_size}
    (out / "model.json").write_text(json.dumps(config))
    page = Template((ROOT / "app" / "templates" / "index.html").read_text(), autoescape=True)
    (out / "index.html").write_text(page.render(
        labels=LABELS, assets="./", samples=SAMPLES, in_browser=True,
        metrics=load_metrics(config["model"]), max_mb=MAX_UPLOAD_MB))
    print(f"built {out}")


if __name__ == "__main__":
    main()
