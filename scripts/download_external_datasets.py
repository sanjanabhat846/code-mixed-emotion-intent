"""Script to download official external benchmark datasets.

Downloads:
1. DravidianCodeMix Kannada-English dataset from Zenodo (Record 4750858) or official mirrors.
2. SemEval-2020 Task 9 SentiMix Hindi-English dataset (14,000 CoNLL split).
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
import sys
import zipfile
import requests
from rich.console import Console

console = Console()
logging.basicConfig(level=logging.INFO)

ZENODO_API_URL = "https://zenodo.org/api/records/4750858"
ZENODO_DIRECT_ZIP = "https://zenodo.org/records/4750858/files/DravidianCodeMix-2020.zip?download=1"
SENTIMIX_HIN_URL = "https://huggingface.co/RTT1/SentiMix/raw/main/train_14k_split_conll.txt"


def download_dravidian_codemix(raw_dir: Path) -> Path:
    console.print("[cyan]Fetching DravidianCodeMix Kannada-English dataset from Zenodo...[/cyan]")
    target_tsv = raw_dir / "dravidian_codemix_kannada_full.tsv"

    if target_tsv.exists() and target_tsv.stat().st_size > 1000:
        console.print(f"[green]DravidianCodeMix Kannada already exists at: {target_tsv}[/green]")
        return target_tsv

    # Try Zenodo API first to get exact file link
    try:
        resp = requests.get(ZENODO_API_URL, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            files = data.get("files", [])
            zip_url = None
            for f in files:
                if "DravidianCodeMix" in f.get("key", "") or f.get("key", "").endswith(".zip"):
                    zip_url = f.get("links", {}).get("self") or f.get("links", {}).get("download")
                    break
            download_url = zip_url or ZENODO_DIRECT_ZIP
        else:
            download_url = ZENODO_DIRECT_ZIP
    except Exception:
        download_url = ZENODO_DIRECT_ZIP

    console.print(f"Downloading from: {download_url}")
    zip_resp = requests.get(download_url, timeout=60)
    zip_resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as z:
        # Find Kannada sentiment files
        kannada_files = [name for name in z.namelist() if "kannada" in name.lower() and name.endswith(".tsv") or name.endswith(".csv")]
        console.print(f"Found archive members: {kannada_files}")

        # Target train split or largest Kannada file
        train_member = None
        for k in kannada_files:
            if "train" in k.lower():
                train_member = k
                break
        if not train_member and kannada_files:
            train_member = kannada_files[0]

        if not train_member:
            raise RuntimeError(f"No Kannada TSV/CSV found in zip archive: {z.namelist()}")

        console.print(f"Extracting {train_member} -> {target_tsv}")
        with z.open(train_member) as src, open(target_tsv, "wb") as dst:
            dst.write(src.read())

    console.print(f"[bold green]Successfully downloaded DravidianCodeMix Kannada ({target_tsv.stat().st_size} bytes)[/bold green]")
    return target_tsv


def download_sentimix_hindi(raw_dir: Path) -> Path:
    console.print("[cyan]Fetching SemEval-2020 Task 9 SentiMix Hindi-English dataset...[/cyan]")
    target_txt = raw_dir / "semeval_2020_sentimix_hindi_full.txt"

    if target_txt.exists() and target_txt.stat().st_size > 1000:
        console.print(f"[green]SentiMix Hindi already exists at: {target_txt}[/green]")
        return target_txt

    console.print(f"Downloading from: {SENTIMIX_HIN_URL}")
    resp = requests.get(SENTIMIX_HIN_URL, timeout=60)
    resp.raise_for_status()

    with open(target_txt, "w", encoding="utf-8") as f:
        f.write(resp.text)

    console.print(f"[bold green]Successfully downloaded SentiMix Hindi ({target_txt.stat().st_size} bytes)[/bold green]")
    return target_txt


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    kn_raw_dir = project_root / "data" / "raw" / "kannada_english"
    hi_raw_dir = project_root / "data" / "raw" / "hindi_english"

    kn_raw_dir.mkdir(parents=True, exist_ok=True)
    hi_raw_dir.mkdir(parents=True, exist_ok=True)

    download_dravidian_codemix(kn_raw_dir)
    download_sentimix_hindi(hi_raw_dir)
    console.print("[bold green]All external dataset downloads completed.[/bold green]")


if __name__ == "__main__":
    main()
