# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==27.0.0", "tokenizers==0.23.3"]
# ///
"""Compare Unigram seed probabilities and held-out segmentation on MASSIVE bn-BD."""

import argparse
import hashlib
import io
import math
import os
import subprocess
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from tokenizers.pre_tokenizers import ByteLevel

HERE = Path(__file__).resolve().parent
BASE = "b54f6462d17b09c387754d32fd86f51db597224e"
PATCH = "fc7387c79ad3a6dc9a8ebe9ab2e4993af0e4d8cc"
SOURCE = "tokenizers/tk-train/src/trainers/unigram.rs"
SHA256 = {
    "train": "947f65c28cce0d9a57c16bc1a99df08f84e9b7599dff25f47fd5b9760256c17d",
    "test": "71996ba55c7c133ef516b7b032d74f2ba40ca04ff5e1796cc87b4b05ed01c019",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parents[1])


def prepare(data, root):
    byte = ByteLevel(add_prefix_space=False)
    training = {}
    for split, digest in SHA256.items():
        path = data / f"bn-{split}.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected MASSIVE snapshot at {path}")
        rows = pq.read_table(path, columns=["utt"])["utt"].to_pylist()
        for kind, counts in (
            ("whitespace", Counter(w for row in rows for w in row.split())),
            ("byte", Counter(w for row in rows for w, _ in byte.pre_tokenize_str(row))),
        ):
            directory = root / kind
            directory.mkdir(exist_ok=True)
            with (directory / f"{split}.tsv").open("w", encoding="utf8") as out:
                for word, n in sorted(counts.items()):
                    assert word and not any(c in word for c in "\0\t\n\r")
                    print(n, word, sep="\t", file=out)
            if split == "train":
                training[kind] = counts
    return training


def reference(counts):
    # Bound the trainer's u32 intermediates for these multipliers and piece lengths.
    assert 30 * 16 * sum(len(w) * n for w, n in counts.items()) < 2**32
    mass = Counter()
    for word, n in counts.items():
        for start in range(len(word)):
            for size in range(1, min(16, len(word) - start) + 1):
                mass[word[start : start + size]] += size * n
    return mass


def compare(directory, label, counts):
    mass = reference(counts)
    for scale in (1, 10, 30):
        scores = {}
        with (directory / f"seeds-{scale}").open(encoding="utf8") as seed_file:
            for line in seed_file:
                value, piece = line.rstrip("\n").split("\t")
                assert piece not in scores and mass[piece] > 0
                scores[piece] = float(value)
        vocab = set(
            (directory / f"vocab-{scale}").read_text(encoding="utf8").split("\n")
        )
        pieces = int((directory / f"pieces-{scale}").read_text())
        if scale == 1:
            initial, original_vocab = scores, vocab
        assert scores.keys() == initial.keys() and len(vocab) == 512
        assert abs(math.fsum(map(math.exp, scores.values())) - 1) < 1e-10

        # The scale cancels when all candidates are weighted by count.
        normalizer = math.log(sum(mass[p] for p in scores))
        error = max(
            abs(s - (math.log(mass[p]) - normalizer)) for p, s in scores.items()
        )
        drift = max(abs(s - initial[p]) for p, s in scores.items())
        print(
            label,
            directory.name,
            scale,
            len(scores),
            f"{error:.4g}",
            f"{drift:.4g}",
            int((directory / f"retained-{scale}").read_text()),
            len(vocab & original_vocab),
            pieces,
            flush=True,
        )
        if label == "draft":
            assert error < 1e-10 and drift < 1e-10
        elif scale > 1:
            assert drift > 1e-10, (
                "Expected to reproduce the issue on the pinned baseline"
            )


def run(data, root, cpp):
    training = prepare(data, root)
    with tarfile.open(
        fileobj=io.BytesIO(git("archive", BASE, "tokenizers"))
    ) as archive:
        archive.extractall(root, filter="data")
    cargo = ["cargo", "test", "--locked", "--release", "-p", "tk-train"]
    if cpp:
        cargo.extend(["--features", "esaxx_fast"])
    print(
        "source split_method scale seeds max_error max_drift after_first_em shared_vocab test_pieces",
        flush=True,
    )
    for label, revision in [("main", BASE), ("draft", PATCH)]:
        source = git("show", f"{revision}:{SOURCE}")
        (root / SOURCE).write_bytes(source + b"\n" + (HERE / "probe.rs").read_bytes())
        for kind, counts in training.items():
            directory = root / kind
            subprocess.run(
                [*cargo, "bengali_audit"],
                cwd=root / "tokenizers",
                env=dict(os.environ, RAYON_NUM_THREADS="1", PROBE_DIR=str(directory)),
                check=True,
            )
            compare(directory, label, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="Directory holding bn-{train,test}.parquet"
    )
    parser.add_argument("--cpp", action="store_true", help="Enable esaxx_fast")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        run(args.data, Path(tmp), args.cpp)
