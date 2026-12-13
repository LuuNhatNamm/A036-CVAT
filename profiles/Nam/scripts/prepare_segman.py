"""Stage the pinned upstream SegMAN architecture and configure its Oflex CUDA build."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://github.com/yunxiangfu2001/SegMAN.git"
REVISION = "33c9c261a26d80853f4e50930877ca2863016ae4"
COMMON_IMPORTS = '''import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import einsum, rearrange, repeat
from mmcv.cnn import ConvModule
from natten.functional import na2d, na2d_av, na2d_qk
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import DropPath, to_2tuple, trunc_normal_
import selective_scan_cuda_oflex

from src.segman_runtime import SegMANDecodeHead, cross_merge, cross_scan
'''


def adapt(source, encoder):
    # Only the two upstream model modules run in M33. Keep the original notice on the decoder.
    preamble = "" if encoder else source[:source.index("import numpy as np")]
    data = preamble + COMMON_IMPORTS + "\n\n" + source[source.index("def get_continuous_paths"):]
    if encoder:
        start = data.index("    def init_weights(self, pretrained=None):")
        stop = data.index("    @torch.jit.ignore", start)
        data = data[:start] + data[stop:]
        start = data.index("    def flops(self, shape=")
        stop = data.index("def _cfg(", start)
        data = data[:start] + "\n\n" + data[stop:]
        data = data.replace("@BACKBONES.register_module()\n", "")
    else:
        data = data.replace("@HEADS.register_module()\n", "")
        data = data.replace("class SegMANDecoder(BaseDecodeHead):", "class SegMANDecoder(SegMANDecodeHead):")
        data = data.replace("resize(", "F.interpolate(")

    data = data.replace("CrossScanTriton.apply(", "cross_scan(").replace("CrossMergeTriton.apply(", "cross_merge(")
    data = data.replace("@torch.cuda.amp.custom_fwd", '@torch.amp.custom_fwd(device_type="cuda")')
    data = data.replace("@torch.cuda.amp.custom_bwd", '@torch.amp.custom_bwd(device_type="cuda")')
    data = data.replace("sin, cos = pos_enc", "sin, cos = (angle.to(q.dtype) for angle in pos_enc)")
    data = data.replace("rpb = self.rpb[0]", "rpb = self.rpb[0].to(q.dtype)")
    data = data.replace("na2d_av(attn, v,", "na2d_av(attn.to(v.dtype), v,")
    data = data.replace("self._selective_scan(xs, dts,", "self._selective_scan(xs.to(dts.dtype), dts,")
    return data


def prepare(source, arch):
    if not (source / ".git").is_dir():
        source.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(source)], check=True)
    if subprocess.run(["git", "-C", str(source), "cat-file", "-e", REVISION],
                      capture_output=True).returncode:
        subprocess.run(["git", "-C", str(source), "fetch", "--depth", "1", UPSTREAM, REVISION], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", REVISION], check=True)

    def read_tracked(path):
        return subprocess.check_output(["git", "-C", str(source), "show", f"{REVISION}:{path}"],
                                       encoding="utf-8")

    out = ROOT / "src" / "_segman_upstream"
    out.mkdir(exist_ok=True)
    for target, path in (("encoder", "backbones/segman_encoder.py"), ("decoder", "decode_heads/segman_decoder.py")):
        original = read_tracked(f"segmentation/mmseg/models/{path}")
        updated = adapt(original, encoder=target == "encoder")
        compile(updated, target + ".py", "exec")
        (out / (target + ".py")).write_text(updated, encoding="utf-8")
    (out / "__init__.py").write_text(f'"""SegMAN model code adapted from upstream {REVISION}."""\n', encoding="utf-8")
    (out / "LICENSE").write_text(read_tracked("LICENSE"), encoding="utf-8")

    setup = read_tracked("kernels/selective_scan/setup.py")
    setup = setup.replace('MODES = ["core", "ndstate", "oflex"]', 'MODES = ["oflex"]')
    start = setup.index('    cc_flag.append("-gencode")')
    stop = setup.index("    # HACK:", start)
    setup = setup[:start] + f'    cc_flag = ["-gencode", "arch=compute_{arch},code=sm_{arch}"]\n\n' + setup[stop:]
    setup = setup.replace('+ ["--threads", "4"]', '+ ["--threads", "1"]')
    kernel = source.parent / "segman_oflex"
    shutil.copytree(source / "kernels/selective_scan/csrc", kernel / "csrc", dirs_exist_ok=True)
    (kernel / "setup.py").write_text(setup, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--arch", default=os.environ.get("SEGMENTATION_CUDA_ARCH", "75"))
    args = parser.parse_args()
    if not re.fullmatch(r"\d{2,3}", args.arch):
        parser.error("--arch must be a CUDA compute capability such as 75 for T4")
    prepare(args.source.resolve(), args.arch)


if __name__ == "__main__":
    main()
