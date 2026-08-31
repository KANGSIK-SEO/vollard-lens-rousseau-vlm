from pathlib import Path

from PIL import Image

from real_quantum import run_real_hardware


if __name__ == "__main__":
    image_path = next(Path("data/met_images").glob("*.jpg"))
    print(run_real_hardware(Image.open(image_path), timeout_seconds=30.0))
