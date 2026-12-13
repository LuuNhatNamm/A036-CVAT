"""Local, single-GPU demo. Reuse the exact inference function from the Phu kit."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from time import perf_counter
import base64
import io
import json
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "dist" / "A036_Phu"
sys.path.insert(0, str(KIT))
import run
from src.constants import PALETTE

HOST = "127.0.0.1:8766"
DATA = ROOT.parent / "Fine-tune-Semantic-Segmentation-Model"
BDD = DATA / "bdd100k_seg/bdd100k/seg"
SAMPLES = [
    ("Phố đông", "a91b7555-00001180"),
    ("Ban ngày", "7f121a33-526f912b"),
    ("Chạng tối", "7ed0f644-ac730001"),
    ("Đêm · ACDC", "acdc_night_GOPR0351_frame_000039"),
]


def paths(stem):
    name = stem + "_train_id.png"
    if stem.startswith("acdc"):
        folder = DATA / "data_bonus/toi"
        return folder / "images" / (stem + ".jpg"), folder / "label" / name
    return BDD / "images/val" / (stem + ".jpg"), BDD / "labels/val" / name


def png(mask, color=True):
    image = Image.fromarray(mask)
    if color:
        image.putpalette([v for rgb in PALETTE for v in rgb] + [0] * (3 * (256 - len(PALETTE))))
        image.info["transparency"] = 255
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def analyze(raw, truth=None):
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
        w, h = im.size
        if w*h > 8_500_000 or max(w,h) > 4*min(w,h) or min(w,h) < 32:
            raise ValueError("Ảnh cần từ 32 px mỗi cạnh, tối đa 8,5 MP và tỉ lệ tối đa 4:1.")
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    with gpu:
        start = perf_counter()
        mask = predict(rgb)
        ms = round((perf_counter() - start)*1000)
    counts = np.bincount(mask.ravel(), minlength=19)
    result = dict(mask=png(mask), ids=png(mask, False), counts=counts.tolist(), ms=ms)
    if truth:
        with Image.open(truth) as im:
            gt = np.asarray(im)
        if gt.shape != mask.shape or not np.all((gt < 19) | (gt == 255)):
            raise ValueError("Nhãn gốc không khớp.")
        valid = gt != 255
        cm = np.bincount(gt[valid].astype(int)*19 + mask[valid], minlength=361).reshape(19,19)
        union = cm.sum(0) + cm.sum(1) - cm.diagonal()
        result.update(gt=png(gt), iou=[float(x/y) if y else None for x,y in zip(cm.diagonal(),union)])
    return result


class Demo(BaseHTTPRequestHandler):
    def send(self, body, mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != HOST:
            return self.send_error(403)
        if self.path == "/":
            return self.send((ROOT/"demo_phu.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/info":
            return self.send(json.dumps(dict(samples=SAMPLES, labels=run.NAMES, colors=PALETTE,
                                             gpu=torch.cuda.get_device_name(0))).encode())
        for i, (_, stem) in enumerate(SAMPLES):
            if self.path == f"/sample/{i}":
                return self.send(paths(stem)[0].read_bytes(), "image/jpeg")
        self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != HOST or self.headers.get("Origin") != "http://" + HOST:
            return self.send_error(403)
        try:
            if self.path == "/predict":
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 16*1024*1024:
                    raise ValueError("Chọn ảnh tối đa 16 MB.")
                result = analyze(self.rfile.read(n))
            elif self.path in [f"/predict/{i}" for i in range(len(SAMPLES))]:
                src, gt = paths(SAMPLES[int(self.path.split("/")[-1])][1])
                result = analyze(src.read_bytes(), gt)
            else:
                return self.send_error(404)
        except (ValueError, OSError, Image.DecompressionBombError, RuntimeError) as exc:
            print(exc, flush=True)
            msg = str(exc) if isinstance(exc, ValueError) else "Không xử lý được ảnh. Hãy thử ảnh khác."
            return self.send(json.dumps(dict(error=msg)).encode(), code=400)
        self.send(json.dumps(result).encode())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8766), Demo)
    gpu = Lock()
    predict = run.load_model(run.read_state(KIT/"best.pt"), "cuda", False)
    for _, stem in SAMPLES:
        for path in paths(stem):
            if not path.is_file():
                raise FileNotFoundError(path)
    predict(Image.new("RGB", (1280,720)))
    print("http://" + HOST, flush=True)
    if "--open" in sys.argv:
        import webbrowser
        webbrowser.open("http://" + HOST)
    server.serve_forever()
