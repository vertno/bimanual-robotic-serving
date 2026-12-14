"""Materialize only the pinned YAM model and meshes used by the simulator."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SOURCES = ROOT / "reference" / "sources.json"


def verify(data, digest, label):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {label}")
    return data


def download(url, digest):
    request = Request(url, headers={"User-Agent": "Bimanual-Robotic-Serving/1.0"})
    with urlopen(request, timeout=60) as response:
        return verify(response.read(), digest, url)


def prepare(check_only=False):
    spec = json.loads(SOURCES.read_bytes())
    expected = spec["verified_files"]
    missing = {}
    for name, digest in expected.items():
        path = MODELS / name
        if path.is_file():
            verify(path.read_bytes(), digest, name)
        else:
            missing[name] = digest

    if missing and check_only:
        raise FileNotFoundError(
            f"Missing {len(missing)} model files. Run python src/fetch_models.py"
        )

    # Read only the files listed in the manifest. Never unpack arbitrary archive paths.
    files = {}
    xml = "yam_bimanual_empty.xml"
    if xml in missing:
        files[xml] = download(spec["xml_url"], missing.pop(xml))
    if missing:
        pkg = spec["package"]
        archive = download(pkg["uri"], pkg["sha256"])
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            members = {item.name.removeprefix("./"): item for item in tar if item.isfile()}
            for name, digest in missing.items():
                item = members[name.removeprefix("assets/")]
                with tar.extractfile(item) as src:
                    files[name] = verify(src.read(), digest, name)

    # No local file changes until all downloads and hashes have passed.
    for name, data in files.items():
        target = MODELS / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(data)
    print(f"Verified {len(expected)} files in models/ ({len(files)} new).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify the local copy without downloading"
    )
    args = parser.parse_args()
    try:
        prepare(args.check)
    except (URLError, OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\nSee reference/usage.md for asset setup.\n")
