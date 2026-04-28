from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


BASE_URL = "https://datashare.ed.ac.uk"


@dataclass(frozen=True)
class DownloadItem:
    name: str
    sequence: int
    md5: str
    size_note: str

    @property
    def url(self) -> str:
        return f"{BASE_URL}/bitstream/handle/10283/2791/{self.name}?sequence={self.sequence}&isAllowed=y"


ITEMS = {
    "clean_test": DownloadItem("clean_testset_wav.zip", 1, "34eb1c0ba7ef667e9b966866c542fc16", "147.1 MB"),
    "noisy_test": DownloadItem("noisy_testset_wav.zip", 5, "fb1b86caa31e8ba5b506c0c64da9aab5", "162.6 MB"),
    "clean_train_28": DownloadItem("clean_trainset_28spk_wav.zip", 2, "d2d5a45ec32f8fcbf201bde0447e20ba", "2.315 GB"),
    "noisy_train_28": DownloadItem("noisy_trainset_28spk_wav.zip", 6, "1fca9e8bafb8cd069f6653c6d92f9e9c", "2.635 GB"),
    "test_txt": DownloadItem("testset_txt.zip", 8, "6ca8ef3756f3769c05bb694e77ad29f0", "429.9 KB"),
    "train_txt_28": DownloadItem("trainset_28spk_txt.zip", 9, "48bfcd5945165c60ab9d2f312f4d6e1c", "6.188 MB"),
    "license": DownloadItem("license_text", 11, "2946b37a07baeba80cea628909e28cae", "17 KB"),
}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(item: DownloadItem, zip_dir: Path, force: bool = False) -> Path:
    zip_dir.mkdir(parents=True, exist_ok=True)
    target = zip_dir / item.name
    if target.exists() and not force:
        print(f"[skip] {item.name} already exists")
    else:
        print(f"[download] {item.name} ({item.size_note})")
        with urllib.request.urlopen(item.url) as response, target.open("wb") as output:
            shutil.copyfileobj(response, output)
    actual = md5sum(target)
    if actual.lower() != item.md5.lower():
        raise RuntimeError(f"MD5 mismatch for {target}: expected {item.md5}, got {actual}")
    print(f"[ok] {item.name} md5 verified")
    return target


def extract_zip(path: Path, dataset_root: Path) -> None:
    if path.suffix.lower() != ".zip":
        return
    print(f"[extract] {path.name}")
    with zipfile.ZipFile(path) as archive:
        archive.extractall(dataset_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the official VoiceBank+DEMAND files needed by the chapter 4 experiments."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data") / "voicebank_demand")
    parser.add_argument("--zip-dir", type=Path, default=Path("data") / "voicebank_demand_zips")
    parser.add_argument("--test-only", action="store_true", help="Download only clean/noisy test sets for metric smoke tests.")
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = ["clean_test", "noisy_test", "test_txt", "license"]
    if not args.test_only:
        keys += ["clean_train_28", "noisy_train_28", "train_txt_28"]

    print("Source: University of Edinburgh DataShare, DOI https://doi.org/10.7488/ds/2117")
    print("The 28-speaker train set plus test set is about 5.25 GB before extraction.")
    args.dataset_root.mkdir(parents=True, exist_ok=True)

    downloaded = [download(ITEMS[key], args.zip_dir, force=args.force) for key in keys]
    if not args.no_extract:
        for path in downloaded:
            extract_zip(path, args.dataset_root)
    print(f"Dataset ready under: {args.dataset_root.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted.")
