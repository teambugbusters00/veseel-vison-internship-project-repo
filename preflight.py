import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from core.load_plugins import load_plugins
from core.pipeline import choose_device, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    set_seed(int(config["training"].get("seed", 42)))
    device = choose_device(config["training"].get("device", "auto"))

    print("=== Vessel Vision Pre-Training Check ===")
    print("torch:", torch.__version__)
    print("cuda_available:", torch.cuda.is_available())
    print("selected_device:", device)

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print("gpu:", torch.cuda.get_device_name(0))
        print("torch_cuda:", torch.version.cuda)
        print("vram_gb:", round(props.total_memory / 1024**3, 2))

    plugins = load_plugins(config)
    datasets = plugins["datasets"]

    sample_count = int(
        config.get("validation", {}).get("max_scan_items", 16)
    )
    check_readability = bool(
        config.get("validation", {}).get("check_image_readability", True)
    )

    for split in ("train", "val", "test"):
        dataset = datasets[split]
        counts = dataset.class_counts()

        print(f"\n{split.upper()}")
        print("counts:", counts)
        if counts["total"]:
            print("positive%:", round(counts["positive"] / counts["total"] * 100, 2))
            print("negative%:", round(counts["negative"] / counts["total"] * 100, 2))
        print("missing_dicom:", len(dataset.missing))

        if dataset.missing:
            raise RuntimeError(
                f"{split}: missing DICOM files. "
                f"First examples: {dataset.missing[:5]}"
            )

        if check_readability:
            bad = dataset.scan_readability(sample_count)
            print(
                f"readability_checked: "
                f"{min(sample_count, len(dataset))}"
            )
            print("unreadable_sampled:", len(bad))

            if bad:
                raise RuntimeError(
                    f"{split}: unreadable sampled DICOMs. "
                    f"Examples: {bad[:5]}"
                )
        else:
            print("readability check: skipped")

    # One real batch is enough to prove the tensor/model interface.
    loader = DataLoader(
        datasets["train"],
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )

    images, targets = next(iter(loader))
    size = int(config["preprocessing"]["image_size"])

    print("\nfirst_batch_images:", tuple(images.shape))
    print("first_batch_targets:", tuple(targets.shape))

    if images.shape[1:] != (3, size, size):
        raise RuntimeError("Unexpected tensor shape")

    model = plugins["model"].model.to(device).eval()

    with torch.no_grad():
        output = model(images.to(device))

    loss = torch.nn.BCEWithLogitsLoss()(
        output,
        targets.float().view(-1, 1).to(device),
    )

    print("forward_output:", tuple(output.shape))
    print("one_batch_loss:", float(loss))
    print("\nREADY FOR TRAINING")


if __name__ == "__main__":
    main()
