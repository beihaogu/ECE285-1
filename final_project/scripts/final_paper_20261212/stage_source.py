"""Verify the archived source and optionally assemble an isolated fit package."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def verify(path, expected):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Source digest differs from the executed version: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Create a fresh directory containing src/cathode_cvae")
    args = parser.parse_args()
    manifest = json.loads((HERE / "source_manifest.json").read_text())
    archive = HERE / "archive"
    package = {}
    for filename, entry in manifest["files"].items():
        path = archive / filename
        verify(path, entry["sha256"])
        if filename.startswith("source_project/src/"):
            package[Path(filename).relative_to("source_project")] = path
    for filename, expected in manifest["reused_package_files"].items():
        path = PROJECT / filename
        verify(path, expected)
        package[Path(filename)] = path
    print(f"Verified {len(manifest['files'])} archived and {len(manifest['reused_package_files'])} shared source files")
    if args.output is not None:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        for relative, source in package.items():
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        shutil.copyfile(HERE / "source_manifest.json", output / "source_manifest.json")
        print(f"Use {output / 'src'} on PYTHONPATH for archived experiment training")


if __name__ == "__main__":
    main()
