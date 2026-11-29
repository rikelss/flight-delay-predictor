"""Скачать помесячные zip BTS Marketing Carrier On-Time Performance.

Один файл качается несколькими кусками: сервер часто замирает на одном соединении.
"""

import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Marketing_Carrier_On_Time_Performance_Beginning_January_2018_"
)
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "bts"
MONTHS = [
    f"{year}_{month}"
    for year in (2025, 2026)
    for month in range(1, 13)
    if not (year == 2026 and month > 9)
]
PARTS = 4


def complete(path: Path) -> bool:
    if not path.exists() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.endswith(".csv") for name in archive.namelist())


def content_length(url: str) -> int:
    result = subprocess.run(
        ["curl", "-sI", "-A", "Mozilla/5.0", url],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"no content-length for {url}")


def fetch_range(url: str, start: int, end: int, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == end - start + 1:
        return
    if dest.exists():
        dest.unlink()
    subprocess.run(
        [
            "curl",
            "-fL",
            "--retry",
            "5",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--speed-limit",
            "1000",
            "--speed-time",
            "20",
            "-A",
            "Mozilla/5.0",
            "-r",
            f"{start}-{end}",
            "-o",
            str(dest),
            url,
        ],
        check=True,
    )


def download(month: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{month}.zip"
    if complete(path):
        print(f"ok {month}", flush=True)
        return
    url = f"{BASE}{month}.zip"
    total = content_length(url)
    have = path.stat().st_size if path.exists() else 0
    if have > total or (have == total and not complete(path)):
        path.unlink(missing_ok=True)
        have = 0
    if have == total and complete(path):
        print(f"ok {month}", flush=True)
        return
    print(f"get {month} have={have} total={total}", flush=True)
    ranges = []
    remaining = total - have
    width = max(1, (remaining + PARTS - 1) // PARTS)
    cursor = have
    while cursor < total:
        end = min(total - 1, cursor + width - 1)
        ranges.append((cursor, end))
        cursor = end + 1
    part_dir = OUT / f".{month}.parts"
    part_dir.mkdir(exist_ok=True)

    def one(item: tuple[int, tuple[int, int]]) -> Path:
        index, (start, end) = item
        dest = part_dir / f"{index}.part"
        fetch_range(url, start, end, dest)
        print(f"part {month} {index} {end - start + 1}", flush=True)
        return dest

    with ThreadPoolExecutor(max_workers=PARTS) as pool:
        parts = list(pool.map(one, enumerate(ranges)))
    with path.open("ab" if have else "wb") as handle:
        for part in parts:
            handle.write(part.read_bytes())
            part.unlink()
    part_dir.rmdir()
    if not complete(path):
        raise RuntimeError(f"{month} downloaded but is not a valid zip")
    print(f"ok {month}", flush=True)


if __name__ == "__main__":
    for month in MONTHS:
        for attempt in range(1, 8):
            try:
                download(month)
                break
            except (subprocess.CalledProcessError, RuntimeError) as error:
                print(f"retry {month} {attempt}: {error}", flush=True)
                time.sleep(20)
        else:
            print(f"FAILED {month}", flush=True)
