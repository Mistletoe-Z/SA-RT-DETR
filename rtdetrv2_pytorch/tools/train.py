"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
)

import argparse


def _configure_multiprocessing_sharing():
    strategy = os.environ.get("TORCH_MULTIPROCESSING_SHARING_STRATEGY")
    if strategy:
        import torch.multiprocessing as multiprocessing
        multiprocessing.set_sharing_strategy(strategy)

from src.misc import dist_utils
from src.core import YAMLConfig, yaml_utils
from src.solver import TASKS


class _TeeWriter:
    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, text):
        self.terminal.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return self.terminal.isatty()

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")

    def fileno(self):
        return self.terminal.fileno()


def _find_output_dir(args):
    config = yaml_utils.load_config(args.config)
    updates = yaml_utils.parse_cli(args.update)
    output_dir = (
        args.output_dir
        or updates.get("output_dir")
        or config.get("output_dir")
    )
    if not output_dir:
        raise ValueError(
            "Cannot create train_Logger.log because output_dir is not configured"
        )
    return Path(output_dir)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_run_metadata(args, cfg):
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = output_dir / "resolved_config.yml"
    with resolved_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            cfg.yaml_cfg,
            handle,
            allow_unicode=True,
            sort_keys=False,
        )

    datasets = {}
    for split in ("train", "val"):
        loader = cfg.yaml_cfg.get(f"{split}_dataloader", {})
        annotation = loader.get("dataset", {}).get("ann_file")
        if annotation:
            annotation_path = Path(annotation)
            datasets[split] = {
                "annotations": str(annotation_path),
                "sha256": (
                    _sha256(annotation_path)
                    if annotation_path.is_file() else None
                ),
            }
    config_path = Path(args.config)
    semantic_assets = {}
    model_cfg = cfg.yaml_cfg.get("SAExpertAdaptRTDETR", {})
    x_decoder = model_cfg.get("x_decoder", {})
    for key in ("semantic_prototype_path", "semantic_class_names_path"):
        value = x_decoder.get(key)
        if value:
            asset_path = Path(value)
            semantic_assets[key] = {
                "path": str(asset_path.resolve()),
                "sha256": _sha256(asset_path) if asset_path.is_file() else None,
            }
    provenance = {
        "stage": output_dir.name,
        "config": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "resolved_config_sha256": _sha256(resolved_path),
        "initialized_from": cfg.resume or cfg.tuning,
        "datasets": datasets,
        "semantic_assets": semantic_assets,
    }
    with (
        output_dir / "checkpoint_provenance.json"
    ).open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(args, ) -> None:
    """main
    """
    _configure_multiprocessing_sharing()
    dist_utils.setup_distributed(
        args.print_rank, args.print_method, seed=args.seed
    )

    assert not all([args.tuning, args.resume]), (
        'Only support from_scrach or resume or tuning at one time'
    )

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({
        key: value
        for key, value in args.__dict__.items()
        if key not in ['update'] and value is not None
    })

    cfg = YAMLConfig(args.config, **update_dict)
    print('cfg: ', cfg.__dict__)
    if dist_utils.is_main_process():
        _write_run_metadata(args, cfg)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument(
        '-r', '--resume', type=str, help='resume from checkpoint'
    )
    parser.add_argument(
        '-t', '--tuning', type=str, help='tuning from checkpoint'
    )
    parser.add_argument('-d', '--device', type=str, help='device')
    parser.add_argument('--seed', type=int, help='exp reproducibility')
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--output-dir', type=str, help='output directory')
    parser.add_argument('--summary-dir', type=str)
    parser.add_argument(
        '--test-only', action='store_true', default=False
    )

    parser.add_argument(
        '-u', '--update', nargs='+', help='update configuration'
    )

    parser.add_argument(
        '--print-method', type=str, default='builtin'
    )
    parser.add_argument('--print-rank', type=int, default=0)
    parser.add_argument('--local-rank', type=int)

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    output_dir = _find_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_Logger.log"

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
        sys.stdout = _TeeWriter(original_stdout, log_file)
        sys.stderr = _TeeWriter(original_stderr, log_file)
        try:
            print(
                f"\n===== training process started "
                f"{datetime.now().isoformat()} ====="
            )
            main(args)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = original_stdout
            sys.stderr = original_stderr
