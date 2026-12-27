"""Replay the held-out study in temporary directories and compare with the original seal."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from confirm import check, evaluate, seal
from deduplicate import amend
from multiwoz import derive, verify_sources
from mw_models import MW
from selection import read, sha


def replay():
    target = MW / "deduplicated"
    assert verify_sources() == check(target)["git_blobs"]
    with TemporaryDirectory() as folder:
        raw = Path(folder) / "raw"
        clean = Path(folder) / "clean"
        raw.mkdir()
        shutil.copyfile(target / "FROZEN.json", raw / "FROZEN.json")
        derive("test", raw)
        amend(raw, clean)
        for name in ["test.inputs.json", "test.labels.json"]:
            assert sha(clean / name) == sha(target / name)
        seal(clean)
        assert sha(clean / "PREDICTIONS.json") == sha(target / "PREDICTIONS.json")
        evaluate(clean)
        for name in ("summary", "domains", "primary", "secondary", "probes", "scores"):
            assert read(clean / "RESULTS.json")[name] == read(target / "RESULTS.json")[name], name
        print(
            "PASS: identical inputs, labels, sealed predictions, scores, main and secondary tests."
        )


if __name__ == "__main__":
    replay()
