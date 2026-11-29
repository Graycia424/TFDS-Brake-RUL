"""Preview TFDS cleanup targets. Run with --apply to remove the listed outputs."""

import argparse
import os
import shutil
import stat
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIRS = ("labels", "runs", "vit_data")


def is_link(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def cleanup_targets(root):
    root = root.resolve(strict=True)
    targets = []
    for directory, folders, files in os.walk(root, topdown=True):
        parent = Path(directory)
        descend = []
        for name in sorted(folders):
            path = parent / name
            if name == ".git" or is_link(path):
                continue
            if parent == root and name in OUTPUT_DIRS:
                targets.append(path)
            else:
                descend.append(name)
        folders[:] = descend
        for name in sorted(files):
            path = parent / name
            if name.endswith(".cache") and not is_link(path) and path.is_file():
                targets.append(path)
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="delete the listed outputs")
    args = parser.parse_args()
    root = ROOT_DIR.resolve(strict=True)
    targets = cleanup_targets(root)
    for path in targets:
        print(path.relative_to(root))
    if not targets:
        print("No matching outputs.")
        return
    if not args.apply:
        print("Preview only. Run with --apply to delete these outputs.")
        return
    for path in targets:
        if is_link(path) or path.resolve(strict=True) != path or not path.is_relative_to(root):
            raise ValueError(f"Cleanup target changed: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


if __name__ == "__main__":
    main()
