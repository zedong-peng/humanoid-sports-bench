"""Download the official originals that this repository cites but does not redistribute, and verify their digests.

The US federal documents under ``standards/originals/`` are public-domain works and ship with the repository.
Documents issued by non-US ministries are listed in ``standards/sources.json`` with ``"redistributed": false``;
this script fetches each from its issuing authority and checks the recorded SHA-256. Nothing in the benchmark,
its referees or its tests needs these files.

    python -m tools.fetch_originals            # all non-redistributed originals
    python -m tools.fetch_originals cn-adults  # selected ids
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STANDARDS = ROOT / "standards"


def main():
    sources = json.loads((STANDARDS / "sources.json").read_text(encoding="utf-8"))
    missing = [s for s in sources if s.get("redistributed") is False]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ids", nargs="*", help="Source ids: " + ", ".join(s["id"] for s in missing))
    args = p.parse_args()
    unknown = set(args.ids) - {s["id"] for s in missing}
    if unknown:
        p.error("not a non-redistributed source: " + ", ".join(sorted(unknown)))
    failed = 0
    for source in missing:
        if args.ids and source["id"] not in args.ids:
            continue
        target = STANDARDS / source["local"]
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == source["local_sha256"]:
            print(f"ok      {source['id']}: {target.relative_to(ROOT)}")
            continue
        request = urllib.request.Request(source["url"], headers={"User-Agent": "humanoid-sports-bench/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
        except OSError as error:
            print(f"failed  {source['id']}: {error}", file=sys.stderr)
            failed += 1
            continue
        digest = hashlib.sha256(body).hexdigest()
        if digest != source["local_sha256"]:
            print(f"changed {source['id']}: publisher now serves sha256 {digest}; kept nothing", file=sys.stderr)
            failed += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        print(f"fetched {source['id']}: {target.relative_to(ROOT)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
