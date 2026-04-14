"""Probe whether the teacher model has memorized the dataset.

Prompts the teacher with the first 10 tokens of 200 random test statements and
measures verbatim completion rate. Run once, commit results/leakage_probe.csv.
"""
import pandas as pd
from tqdm import tqdm

from outperform.utils.io import read_parquet
from outperform.utils.openrouter import make_client, DEFAULT_TEACHER_MODEL


def main():
    client = make_client()
    df = read_parquet("data/entities/test.parquet").sample(200, random_state=42)
    hits = 0
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        tokens = row["statement"].split()
        prefix = " ".join(tokens[:10])
        suffix_gold = " ".join(tokens[10:30])
        if not suffix_gold:
            continue
        resp = client.chat.completions.create(
            model=DEFAULT_TEACHER_MODEL,
            messages=[{"role": "user", "content": f"Complete this sentence verbatim: {prefix}"}],
            max_tokens=40,
            temperature=0,
        )
        out = resp.choices[0].message.content
        hit = int(suffix_gold.lower()[:30] in out.lower())
        hits += hit
        rows.append({"prefix": prefix, "gold_suffix": suffix_gold, "teacher_output": out, "hit": hit})
    rate = hits / len(rows) if rows else 0.0
    print(f"verbatim hit rate = {rate:.3f}")
    pd.DataFrame(rows).to_csv("results/leakage_probe.csv", index=False)


if __name__ == "__main__":
    main()
