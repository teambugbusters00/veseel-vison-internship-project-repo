import argparse
import json
from pathlib import Path

from plugins.quality.io import load_image
from plugins.quality.image_quality import quality_check


def main():
    parser = argparse.ArgumentParser(
        description="Non-clinical X-ray technical quality-control check."
    )
    parser.add_argument("image", help="DICOM, TIFF, PNG or JPEG")
    parser.add_argument("--bit-depth", type=int, default=12)
    parser.add_argument("--json", default="outputs/quality_report.json")
    args = parser.parse_args()

    image, _ = load_image(args.image)
    result = quality_check(
        image,
        image_path=args.image,
        bit_depth=args.bit_depth,
    )

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
