"""Check what a package index serves for the release built in a dist folder.

The index must serve the folder's wheel and sdist byte for byte, and its wheel must
install, with the viewer extra, into a fresh env, import from there, and validate every
example file shipped in the package. Waits up to ten minutes for a new upload to show.

Usage: python check_index.py {testpypi,pypi} DIST_DIR
"""
from __future__ import annotations

import email.parser
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

API = {"testpypi": "https://test.pypi.org/pypi", "pypi": "https://pypi.org/pypi"}
WAIT_SECONDS = 600
PIP_INSTALL = ("-m", "pip", "install", "--quiet", "--disable-pip-version-check")

# Validates every example file in the installed package with the qecx command.
SMOKE_TEST = """
import subprocess, sys
from qecx import examples
names = examples.names()
failed = [name for name in names
          if subprocess.call(["qecx", str(examples.path(name)), "--validate", "--no-circuit"])]
print(f"validated {len(names)} example files, {len(failed)} failed")
sys.exit(1 if failed or not names else 0)
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wheel_metadata(wheel: Path) -> tuple[str, str]:
    with zipfile.ZipFile(wheel) as archive:
        member = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        meta = email.parser.HeaderParser().parsestr(archive.read(member).decode())
    return meta["Name"], meta["Version"]


def listing(index: str, name: str, version: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"{API[index]}/{name}/{version}/json", timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def run(*cmd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    index, dist = sys.argv[1], Path(sys.argv[2])
    files = sorted(dist.glob("*.whl")) + sorted(dist.glob("*.tar.gz"))
    wheel = files[0]
    name, version = wheel_metadata(wheel)
    print(f"{index}: {name} {version}", flush=True)

    deadline = time.monotonic() + WAIT_SECONDS
    while not (release := listing(index, name, version)):
        if time.monotonic() > deadline:
            sys.exit(f"{index} still doesn't list {name} {version}")
        print("not listed yet; retrying in 15 s", flush=True)
        time.sleep(15)
    served = {entry["filename"]: entry for entry in release["urls"]}
    for path in files:
        entry = served.get(path.name)
        if not entry or entry["digests"]["sha256"] != sha256(path):
            sys.exit(f"{index} doesn't serve {path.name} as built")
        print(f"{path.name}: served byte for byte", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp) / "env"
        run(sys.executable, "-m", "venv", str(env))
        python = str(env / "bin" / "python")
        if index == "testpypi":
            # The wheel TestPyPI serves, with its dependencies from PyPI: resolving against
            # both indexes could pull look-alike packages from TestPyPI.
            target = Path(tmp) / wheel.name
            urllib.request.urlretrieve(served[wheel.name]["url"], target)
            if sha256(target) != sha256(wheel):
                sys.exit(f"the {wheel.name} downloaded from TestPyPI isn't the one built")
            run(python, *PIP_INSTALL, f"{target}[viewer]")
        else:
            # The simple index can lag the JSON API for a minute or two.
            requirement = f"{name}[viewer]=={version}"
            while True:
                try:
                    run(python, *PIP_INSTALL, "--no-cache-dir", requirement)
                    break
                except subprocess.CalledProcessError:
                    if time.monotonic() > deadline:
                        raise
                    print("install failed; retrying in 30 s", flush=True)
                    time.sleep(30)
        run(python, "-c", "import qecx; assert '/site-packages/' in qecx.__file__, qecx.__file__")
        # The qecx command is in the env's bin folder, so put it first on PATH.
        smoke_env = {**os.environ, "PATH": f"{env / 'bin'}{os.pathsep}{os.environ['PATH']}"}
        print("$ smoke test: validate every example file", flush=True)
        subprocess.run([python, "-c", SMOKE_TEST], check=True, env=smoke_env, cwd=tmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
