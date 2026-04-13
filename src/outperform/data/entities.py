from __future__ import annotations
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from outperform.utils.io import read_parquet, write_parquet

# UMLS semantic type IDs (TUIs) for healthcare-relevant concepts
KEEP_SEMANTIC_TYPES = {
    "T047",  # Disease or Syndrome
    "T184",  # Sign or Symptom
    "T121",  # Pharmacologic Substance
    "T061",  # Therapeutic or Preventive Procedure
    "T060",  # Diagnostic Procedure
    "T023",  # Body Part, Organ, or Organ Component
    "T201",  # Clinical Attribute
    "T033",  # Finding
    "T046",  # Pathologic Function
}

SPLIT_DIR = Path("data/splits")
OUT_DIR = Path("data/entities")

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        from scispacy.linking import EntityLinker  # noqa: F401  (registers pipe component)
        nlp = spacy.load("en_core_sci_scibert")
        nlp.add_pipe(
            "scispacy_linker",
            config={"resolve_abbreviations": True, "linker_name": "umls"},
        )
        _nlp = nlp
    return _nlp


def extract_entities(df: pd.DataFrame, min_sim: float = 0.85) -> pd.DataFrame:
    nlp = _get_nlp()
    linker = nlp.get_pipe("scispacy_linker")
    rows = []
    for text in tqdm(df["statement"].tolist(), desc="entities"):
        doc = nlp(str(text))
        ents_out = []
        for ent in doc.ents:
            for cui, score in ent._.kb_ents:
                if score < min_sim:
                    continue
                concept = linker.kb.cui_to_entity[cui]
                types = set(concept.types) & KEEP_SEMANTIC_TYPES
                if not types:
                    continue
                ents_out.append(
                    {
                        "mention": ent.text,
                        "CUI": cui,
                        "semantic_type": sorted(types)[0],
                        "score": float(score),
                    }
                )
                break  # top concept only
        rows.append(ents_out)
    out = df.copy()
    out["entities"] = rows
    return out


def main() -> None:
    for split in ("train", "dev", "test"):
        df = read_parquet(SPLIT_DIR / f"{split}.parquet")
        out = extract_entities(df)
        write_parquet(out, OUT_DIR / f"{split}.parquet")
        avg = sum(len(e) for e in out["entities"]) / max(len(out), 1)
        print(f"{split}: {len(out)} rows, avg {avg:.2f} entities/row")


if __name__ == "__main__":
    main()
