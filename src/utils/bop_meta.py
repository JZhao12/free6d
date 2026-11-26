"""Shared BOP dataset metadata and naming conventions."""

from __future__ import annotations

import argparse
import os.path as osp

BOP23_DATASETS = ("lmo", "tless", "tudl", "icbin", "itodd", "hb", "ycbv")


def split_name(dataset_name: str) -> str:
    """Return the BOP test split directory name for `dataset_name`."""
    return "test_primesense" if dataset_name in ("tless", "hb") else "test"


def split_dashed(dataset_name: str) -> str:
    """Return the BOP result filename split token (underscores replaced by hyphens)."""
    return split_name(dataset_name).replace("_", "-")


def cad_dir_name(dataset_name: str) -> str:
    """Return the CAD model subdirectory name for `dataset_name`."""
    return "models_cad" if dataset_name == "tless" else "models"


def cad_dir(dataset_dir: str, dataset_name: str) -> str:
    """Return the full CAD model directory path for `dataset_name`."""
    return osp.join(dataset_dir, cad_dir_name(dataset_name))


def seg_template_hw(dataset_name: str) -> tuple[int, int]:
    """Return the (height, width) of pyrender segmentation templates."""
    return (540, 720) if "tless" in dataset_name else (480, 640)


def default_prediction_filename(
    dataset_name: str,
    rendering: str = "pyrender",
    level: int = 0,
    agg: str = "avg_5",
    seg_name: str = "CustomSam2AutomaticMaskGenerator",
) -> str:
    """Return the Stage 1 localisation prediction JSON filename."""
    return f"{seg_name}_template_{rendering}{level}_agg{agg}_{dataset_name}.json"


def _main() -> None:
    parser = argparse.ArgumentParser(description="Query BOP dataset metadata")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("split")
    p_split.add_argument("dataset")

    p_split_dashed = sub.add_parser("split_dashed")
    p_split_dashed.add_argument("dataset")

    p_cad = sub.add_parser("cad_dir_name")
    p_cad.add_argument("dataset")

    p_pred = sub.add_parser("pred_filename")
    p_pred.add_argument("dataset")
    p_pred.add_argument("--rendering", default="pyrender")
    p_pred.add_argument("--level", type=int, default=0)
    p_pred.add_argument("--agg", default="avg_5")
    p_pred.add_argument("--seg_name", default="CustomSam2AutomaticMaskGenerator")

    args = parser.parse_args()
    if args.cmd == "split":
        print(split_name(args.dataset))
    elif args.cmd == "split_dashed":
        print(split_dashed(args.dataset))
    elif args.cmd == "cad_dir_name":
        print(cad_dir_name(args.dataset))
    elif args.cmd == "pred_filename":
        print(
            default_prediction_filename(
                args.dataset,
                rendering=args.rendering,
                level=args.level,
                agg=args.agg,
                seg_name=args.seg_name,
            )
        )


if __name__ == "__main__":
    _main()
