from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build an exposure-pair manifest for inference and evaluation.")
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input1-dir", type=Path)
    sources.add_argument("--mefb-input", type=Path, help="Official MEFB input directory with one A/B pair per scene.")
    p.add_argument("--input2-dir", type=Path)
    p.add_argument("--ref-dir", type=Path, default=None, help="Optional. Use for SICE/reference datasets.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scene-regex", type=str, default=None, help="Optional regex with one group extracting scene_id from filename stem.")
    args = p.parse_args(argv)
    if args.input1_dir and not args.input2_dir:
        p.error("--input1-dir requires --input2-dir")
    if args.mefb_input and (args.input2_dir or args.ref_dir or args.scene_regex):
        p.error("--mefb-input uses the official A/B names and has no reference image")
    return args


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def mefb_pairs(folder: Path):
    dark, bright = {}, {}
    for scene in sorted(p for p in folder.iterdir() if p.is_dir()):
        images = list_images(scene)
        for suffix, records in (("_a", dark), ("_b", bright)):
            matches = [p for p in images if p.stem.lower().endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"{scene.name}: expected one {suffix.upper()} image, found {len(matches)}.")
            records[scene.name] = matches[0]
    return dark, bright


def scene_id(path: Path, regex: str | None) -> str:
    if regex is None:
        return path.stem
    m = re.search(regex, path.stem)
    if not m:
        raise ValueError(f"Cannot extract scene_id from {path.name} using {regex}")
    return m.group(1)


def index_images(directory: Path, regex: str | None) -> dict[str, Path]:
    images = {}
    for path in list_images(directory):
        key = scene_id(path, regex)
        if key in images:
            raise ValueError(f"Duplicate scene ID {key!r} in {directory}")
        images[key] = path
    return images


def rel(path: Path, base: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)


def main(argv=None):
    args = parse_args(argv)
    base = args.out.parent

    if args.mefb_input:
        dark, bright = mefb_pairs(args.mefb_input)
    else:
        dark = index_images(args.input1_dir, args.scene_regex)
        bright = index_images(args.input2_dir, args.scene_regex)
    if not dark or dark.keys() != bright.keys():
        raise ValueError(f"Expected one exposure pair per scene. Unpaired IDs: {sorted(dark.keys() ^ bright.keys())}")
    refs = index_images(args.ref_dir, args.scene_regex) if args.ref_dir else None
    if refs is not None and dark.keys() - refs.keys():
        raise ValueError(f"Missing references for scene IDs: {sorted(dark.keys() - refs.keys())}")

    samples = []
    for sid in sorted(dark, key=str.casefold):
        item = {
            "scene_id": sid,
            "input1": rel(dark[sid], base),
            "input2": rel(bright[sid], base),
        }
        if refs is not None:
            item["ref"] = rel(refs[sid], base)
        samples.append(item)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(samples)} samples to {args.out}")


if __name__ == "__main__":
    main()
