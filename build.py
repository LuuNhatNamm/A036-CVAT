"""Build the three A-036 kits, or compare existing kits with the source files."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
SHARED = ("run.py", "src/models.py", "src/constants.py", "src/__init__.py")
DOCS = ("LICENSE", "labels.json", "PHAN_CONG.md")
SETTINGS = ("machine.json", "HUONG_DAN.txt")
SEGFORMER = ("architecture.json", "MODEL_SOURCE.txt")
PROFILES = {
    "Phu": (*SEGFORMER, "compose.a036.yaml"),
    "VietAnh": SEGFORMER,
    "Nam": (
        "inference.json",
        "src/segman_runtime.py",
        "scripts/prepare_segman.py",
        "scripts/smoke_segman_cuda.py",
        "scripts/prepare_nam.sh",
    ),
}


def manifest(person):
    # Package only reviewed files, even if the workspace has local model weights.
    paths = {name: ROOT / "common" / name for name in SHARED}
    paths.update({name: ROOT / name for name in DOCS})
    profile = ROOT / "profiles" / person
    paths.update({name: profile / name for name in (*SETTINGS, *PROFILES[person])})
    entries = {}
    for name, path in paths.items():
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Unexpected path: {path}")
        data = path.read_bytes()
        if name.endswith(".py"):
            compile(data, name, "exec")
        elif name.endswith(".json"):
            json.loads(data)
        entries[f"A036_{person}/{name}"] = data
    return entries


def verify(path, entries):
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(entries):
            raise ValueError(f"Unexpected, missing or duplicate files in {path}")
        for name, data in entries.items():
            if archive.read(name) != data:
                raise ValueError(f"Content mismatch: {path} / {name}")
    print(f"OK {path.name} ({len(entries)} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without writing files")
    parser.add_argument("--out-dir", type=Path, help="Directory to build in or verify")
    args = parser.parse_args()
    folder = args.out_dir or (ROOT if args.check else ROOT / "dist")
    if not args.check:
        folder.mkdir(parents=True, exist_ok=True)
    for person in PROFILES:
        entries = manifest(person)
        path = folder / f"A036_{person}.zip"
        if not args.check:
            with ZipFile(path, "w") as archive:
                for name, data in entries.items():
                    archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
        verify(path, entries)


if __name__ == "__main__":
    main()
