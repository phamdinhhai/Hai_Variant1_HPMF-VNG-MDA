from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _norm_name(x: object) -> str:
    return str(x).strip().lower() if pd.notna(x) else ""


def _tfidf_similarity(texts: list[str], analyzer: str = "word", ngram_range: tuple[int, int] = (1, 2)) -> np.ndarray:
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, min_df=1)
    X = vec.fit_transform(texts)
    S = cosine_similarity(X).astype(np.float32)
    np.fill_diagonal(S, 1.0)
    return np.clip(S, 0.0, 1.0)


def build_from_excel(excel_path: str | Path, out_path: str | Path) -> None:
    excel_path = Path(excel_path)
    out_path = Path(out_path)
    df = pd.read_excel(excel_path, sheet_name="Sheet1")
    df = df.dropna(subset=["mir", "disease"]).copy()
    df["mir_norm"] = df["mir"].map(_norm_name)
    df["disease_norm"] = df["disease"].map(_norm_name)
    mirnas = sorted(df["mir_norm"].unique())
    diseases = sorted(df["disease_norm"].unique())
    mir_idx = {x: i for i, x in enumerate(mirnas)}
    dis_idx = {x: i for i, x in enumerate(diseases)}
    A = np.zeros((len(mirnas), len(diseases)), dtype=np.float32)
    for r in df.itertuples(index=False):
        A[mir_idx[r.mir_norm], dis_idx[r.disease_norm]] = 1.0

    mir_text = []
    for m in mirnas:
        rows = df[df["mir_norm"] == m]
        cats = " ".join(rows.get("category", pd.Series(dtype=str)).dropna().astype(str).tolist())
        # Name-level similarity is independent from associations and acts as a sequence/name proxy.
        mir_text.append((m.replace("hsa-", "") + " " + cats).strip())

    dis_text = []
    for d in diseases:
        rows = df[df["disease_norm"] == d]
        cols = ["disease", "root_name", "doid", "icd10cm", "mesh", "omim", "hpo", "description", "category"]
        parts: list[str] = []
        for c in cols:
            if c in rows:
                parts.extend(rows[c].dropna().astype(str).tolist())
        dis_text.append(" ".join(parts) if parts else d)

    MFS = _tfidf_similarity(mir_text, analyzer="char_wb", ngram_range=(3, 5))
    MSS = _tfidf_similarity([m.replace("hsa-", "") for m in mirnas], analyzer="char_wb", ngram_range=(2, 4))
    DSS = _tfidf_similarity(dis_text, analyzer="word", ngram_range=(1, 2))
    DFS = _tfidf_similarity([d.replace("-", " ") for d in diseases], analyzer="char_wb", ngram_range=(3, 5))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, A=A, MFS=MFS, MSS=MSS, DSS=DSS, DFS=DFS, mirna_names=np.array(mirnas), disease_names=np.array(diseases))
    print(f"rows={len(df)} miRNA={len(mirnas)} disease={len(diseases)} positives={int(A.sum())}")
    print(f"wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Convert v3_alldata.xlsx into HPMF-MDA NPZ input.")
    p.add_argument("--excel", default="../v3_alldata.xlsx")
    p.add_argument("--out", default="data/v3_alldata_hpmf.npz")
    args = p.parse_args()
    build_from_excel(args.excel, args.out)


if __name__ == "__main__":
    main()
