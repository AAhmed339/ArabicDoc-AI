"""Download the public evaluation datasets into data/eval/ (not committed to git).

- ARCD (Arabic Reading Comprehension Dataset; Mozannar et al., 2019), MIT licence: hsseinmz/arcd
- SQuAD v1.1 validation (Rajpurkar et al., 2016), CC BY-SA 4.0: rajpurkar/squad
- SQuAD 2.0 validation (Rajpurkar et al., 2018), CC BY-SA 4.0: rajpurkar/squad_v2 (unanswerable questions)
- SANAD Arabic news (Einea et al., 2019), CC BY 4.0: khalidalt/SANAD (test.json; a stratified sample is kept)
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "eval"
HF = "https://huggingface.co/datasets"
FILES = {
    "arcd_val.parquet": f"{HF}/hsseinmz/arcd/resolve/main/plain_text/validation-00000-of-00001.parquet",
    "arcd_train.parquet": f"{HF}/hsseinmz/arcd/resolve/main/plain_text/train-00000-of-00001.parquet",
    "squad_val.parquet": f"{HF}/rajpurkar/squad/resolve/main/plain_text/validation-00000-of-00001.parquet",
    # SQuAD 2.0: written-to-be-unanswerable questions on the same paragraphs (abstention check).
    "squad_v2_val.parquet": f"{HF}/rajpurkar/squad_v2/resolve/main/squad_v2/validation-00000-of-00001.parquet",
    # OPUS-100 Arabic-English test split (2,000 sentence pairs), for translation BLEU/chrF.
    "opus100_ar_en_test.parquet": f"{HF}/Helsinki-NLP/opus-100/resolve/main/ar-en/test-00000-of-00001.parquet",
}
SANAD_URL = f"{HF}/khalidalt/SANAD/resolve/main/test.json"
SANAD_PER_CLASS = 200
SEED = 42


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"exists  {dest.name}")
        return
    print(f"get     {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed https URLs above)
    tmp.rename(dest)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        fetch(url, OUT / name)
    sample = OUT / "sanad_sample.parquet"
    if not sample.exists():
        raw = OUT / "sanad_test.json"
        fetch(SANAD_URL, raw)
        df = pd.read_json(raw, lines=True)
        df["article"] = df["article"].str.strip()
        df = df[df["article"].str.len() >= 200].drop_duplicates("article")
        df = df.groupby("category", group_keys=False).sample(SANAD_PER_CLASS, random_state=SEED)
        df.reset_index(drop=True).to_parquet(sample)
        raw.unlink()
        print(f"saved   {sample.name}: {len(df)} articles")
    for f in sorted(OUT.glob("*.parquet")):
        print(f"{f.name:24s} {len(pd.read_parquet(f)):>6} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
