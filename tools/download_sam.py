"""Download Meta's official SAM ViT-B weights without touching source images."""
import argparse
import os
from pathlib import Path
from urllib.request import urlopen

URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"


def download(destination: Path):
    if destination.is_file():
        print(f"Already exists: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(URL, timeout=60) as response, temporary.open("wb") as output:
            total = int(response.headers.get("Content-Length", 0))
            count, last = 0, -1
            while chunk := response.read(4 * 1024 * 1024):
                output.write(chunk)
                count += len(chunk)
                percentage = int(count * 100 / total) if total else 0
                if percentage // 10 != last:
                    print(f"SAM ViT-B: {count / 1024**2:.0f} / {total / 1024**2:.0f} MiB", flush=True)
                    last = percentage // 10
            if not total or count != total:
                raise OSError("Incomplete model download")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        print(f"Saved: {destination}", flush=True)
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "sam_vit_b_01ec64.pth")
    download(parser.parse_args().output)
