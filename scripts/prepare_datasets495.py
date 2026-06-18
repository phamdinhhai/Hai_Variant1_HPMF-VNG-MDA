from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_txt(path: Path) -> np.ndarray:
    return np.loadtxt(path).astype(np.float32)


def _clean_sim(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    x = 0.5 * (x + x.T)
    np.fill_diagonal(x, 1.0)
    return x


def _read_names(path: Path, col: str) -> np.ndarray:
    df = pd.read_csv(path)
    if col in df.columns:
        return df[col].astype(str).to_numpy()
    return df.iloc[:, -1].astype(str).to_numpy()


def build_dataset(input_dir: str | Path, out_path: str | Path) -> None:
    input_dir = Path(input_dir)
    out_path = Path(out_path)

    A = (_load_txt(input_dir / "interaction.txt") > 0).astype(np.float32)
    MFS = _clean_sim(_load_txt(input_dir / "M_FSM.txt"))
    MSS = _clean_sim(_load_txt(input_dir / "M_GSM.txt"))
    dss1 = _clean_sim(_load_txt(input_dir / "D_SSM1.txt"))
    dss2 = _clean_sim(_load_txt(input_dir / "D_SSM2.txt"))
    DSS = _clean_sim((dss1 + dss2) / 2.0)
    DFS = _clean_sim(_load_txt(input_dir / "D_GSM.txt"))

    mirna_names = _read_names(input_dir / "miRNA_name.csv", "miRNA")
    disease_names = _read_names(input_dir / "disease_name.csv", "disease")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        A=A,
        MFS=MFS,
        MSS=MSS,
        DSS=DSS,
        DFS=DFS,
        mirna_names=mirna_names,
        disease_names=disease_names,
    )
    stats = {
        "source": str(input_dir),
        "num_mirna": int(A.shape[0]),
        "num_disease": int(A.shape[1]),
        "positives": int(A.sum()),
        "density": float(A.mean()),
        "MFS": list(MFS.shape),
        "MSS": list(MSS.shape),
        "DSS": list(DSS.shape),
        "DFS": list(DFS.shape),
    }
    (out_path.with_suffix(".stats.json")).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PCACFMDA datasets495 into HPMF-MDA NPZ format.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", default="data/datasets495_hpmf.npz")
    args = parser.parse_args()
    build_dataset(args.input_dir, args.out)


if __name__ == "__main__":
    main()
