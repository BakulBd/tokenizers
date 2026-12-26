# Does repeating Bengali training data change Unigram seeds?

This experiment checks [craigschmidt’s report](https://github.com/huggingface/tokenizers/issues/2852) and [unspecifiedcoder’s proposed fix](https://github.com/huggingface/tokenizers/pull/2856). Multiplying every training count by the same factor preserves relative frequencies. With the proposed fix, all 10,368 whitespace and 2,927 ByteLevel seed log probabilities matched an independent count within `1e-10` at 1×, 10× and 30×.

## Results

Each row uses the same 2,974 held-out utterances. All models reached 512 vocabulary entries including the unknown token. Both the Rust and C++ suffix arrays gave the same counts.

| Input | Trainer | Pieces at 1× | At 10× | At 30× | Largest absolute seed log probability change from 1× to 30× |
| --- | --- | ---: | ---: | ---: | ---: |
| Whitespace | Main | 36,698 | 40,715 | 42,040 | 2.837 |
| Whitespace | Draft | 36,468 | 36,863 | 36,561 | 1.78e-15 |
| ByteLevel | Main | 79,361 | 108,197 | 110,126 | 3.265 |
| ByteLevel | Draft | 78,157 | 78,158 | 78,129 | 3.55e-15 |

**Why do the final counts still change?** The first expectation-maximization update already retains different numbers of candidates. With ByteLevel and the draft, it kept 1,755 at 1× and 2,463 at 30×, excluding the unknown token. The [M-step](https://github.com/huggingface/tokenizers/blob/fc7387c79ad3a6dc9a8ebe9ab2e4993af0e4d8cc/tokenizers/tk-train/src/trainers/unigram.rs#L603-L625) drops expected counts below 0.5 and uses digamma smoothing. The final two vocabularies shared 504 entries. A test for stable seed probabilities can therefore pass even when the trained models differ.

## Reproduce

Use Git, curl, uv, stable Rust and a C++ compiler on Linux. The script verifies both Parquet files by SHA-256 and builds in a temporary directory. It takes the Rust workspace from [main at b54f646](https://github.com/huggingface/tokenizers/commit/b54f6462d17b09c387754d32fd86f51db597224e), then substitutes the draft’s only changed file, `unigram.rs`. The original file matches the draft’s base exactly.

```bash
git clone --depth=2 -b research/unigram-bengali-validation https://github.com/BakulBd/tokenizers.git
cd tokenizers
git fetch --depth=1 https://github.com/huggingface/tokenizers.git fc7387c79ad3a6dc9a8ebe9ab2e4993af0e4d8cc

data=$(mktemp -d)
revision=ed58ac423a2f4121720918bf5301577edce4ffd3
for split in train test; do
    curl -fLsS "https://huggingface.co/datasets/AmazonScience/massive/resolve/$revision/bn-BD/$split/0000.parquet" \
        -o "$data/bn-$split.parquet"
done

export CARGO_PROFILE_RELEASE_OPT_LEVEL=2
uv run --python 3.12 research/unigram-bengali/check.py "$data"
uv run --python 3.12 research/unigram-bengali/check.py "$data" --cpp
```

## What the numbers measure

- Data comes from Amazon Science’s [MASSIVE bn-BD](https://huggingface.co/datasets/AmazonScience/massive/viewer/bn-BD) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the `utt` field is used. The 11,514 training utterances are split with Python `str.split()` or `ByteLevel(add_prefix_space=False)` from Tokenizers 0.23.3. There is no separate normalization step or extra initial alphabet. Counts are sorted by string, and the trainer runs with one Rayon thread.
- [check.py](check.py) enumerates overlapping substrings up to 16 Unicode scalar values within each training unit. Each occurrence contributes its length times the unit’s frequency. The reference normalizes over the trainer’s returned candidates, so it tests weighting only. `max_error` compares log probabilities to the reference. `max_drift` compares them to the same trainer at 1×.
- [probe.rs](probe.rs) measures the seed scores and the first update separately, then trains from scratch. `shared_vocab` counts entries shared with the 1× model. `test_pieces` counts tokens emitted on held-out units with their original frequencies. The probe checks exact reconstruction of each unit. Compare counts within each input method. This experiment measures segmentation on one corpus and vocabulary size. It does not assess throughput or downstream model quality.
