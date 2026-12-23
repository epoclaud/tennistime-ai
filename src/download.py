"""Download and validate the ATP match files used by TennisTime AI."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MIRROR_RAW_URL = (
    "https://raw.githubusercontent.com/farhadGithub/tennis-atp-data/main/data/raw"
)
START_YEAR = 2015
END_YEAR = 2024


def _csv_header(content: bytes) -> list[str]:
    """Return the first CSV row as a list of column names."""

    first_line = content.decode("utf-8-sig").splitlines()[0]
    return next(csv.reader(io.StringIO(first_line)))


def download_year(year: int, output_dir: Path, timeout: int = 60) -> Path:
    """Download one year and verify that it has the required ``minutes`` column."""

    destination = output_dir / f"atp_matches_{year}.csv"
    url = f"{MIRROR_RAW_URL}/atp_matches_{year}.csv"
    request = Request(url, headers={"User-Agent": "TennisTime-AI/1.0"})

    try:
        with urlopen(request, timeout=timeout) as response:
            content = response.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Impossible de télécharger {url}: {exc}") from exc

    if not content:
        raise RuntimeError(f"Le fichier distant est vide: {url}")

    header = _csv_header(content)
    if "minutes" not in header:
        raise RuntimeError(
            f"Le fichier {url} ne contient pas la colonne obligatoire 'minutes'."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    return destination


def download_dataset(
    output_dir: Path,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> list[Path]:
    """Download every requested year and fail before returning on any bad file."""

    if start_year > end_year:
        raise ValueError("start_year doit être inférieur ou égal à end_year")

    paths: list[Path] = []
    for year in range(start_year, end_year + 1):
        path = download_year(year, output_dir)
        line_count = path.read_bytes().count(b"\n") - 1
        print(f"{year}: {path} | {max(line_count, 0):,} lignes | colonne minutes: OK")
        paths.append(path)
    return paths


def main() -> None:
    """CLI entry point for downloading the 2015-2024 ATP dataset."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
    )
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    args = parser.parse_args()
    download_dataset(args.output_dir, args.start_year, args.end_year)


if __name__ == "__main__":
    main()
