"""Sample 50 random train rows and print statement + entities for manual audit."""
from outperform.utils.io import read_parquet


def main():
    df = read_parquet("data/entities/train.parquet")
    sample = df.sample(50, random_state=42)
    for i, row in enumerate(sample.itertuples(), 1):
        print(f"\n--- {i} ---")
        print(f"STATEMENT: {row.statement}")
        print(f"LABEL: {row.label}")
        print(f"ENTITIES: {row.entities}")


if __name__ == "__main__":
    main()
