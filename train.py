import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

warnings.filterwarnings("ignore", message="triton not found")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")

import configargparse
from pathlib import Path
import logging
from datetime import datetime

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger

from utils.utils import (
    argparse_summary,
    get_class_by_path,
)
from utils.configargparse_arguments import build_configargparser

logging.disable(logging.WARNING)


def _to_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.strip().lower() in {"true", "1", "yes", "y"}
    return bool(x)


def _to_none_or_str(x):
    if x is None:
        return None
    if isinstance(x, str) and x.strip().lower() in {"none", "null", ""}:
        return None
    return x


def normalize_hparams_types(hparams):
    if hasattr(hparams, "fast_dev_run"):
        hparams.fast_dev_run = _to_bool(hparams.fast_dev_run)
    if hasattr(hparams, "mstcn_causal_conv"):
        hparams.mstcn_causal_conv = _to_bool(hparams.mstcn_causal_conv)
    if hasattr(hparams, "resume_from_checkpoint"):
        hparams.resume_from_checkpoint = _to_none_or_str(hparams.resume_from_checkpoint)

    int_fields = [
        "max_epochs",
        "min_epochs",
        "num_workers",
        "num_sanity_val_steps",
        "check_val_every_n_epoch",
        "save_top_k",
        "log_save_interval",
        "row_log_interval",
        "batch_size",
        "mstcn_stages",
        "mstcn_layers",
        "mstcn_f_maps",
        "mstcn_f_dim",
        "out_features",
        "input_height",
        "input_width",
    ]
    for field in int_fields:
        if hasattr(hparams, field):
            setattr(hparams, field, int(getattr(hparams, field)))

    float_fields = [
        "learning_rate",
        "train_percent_check",
        "val_percent_check",
        "test_percent_check",
        "overfit_pct",
        "features_per_seconds",
        "features_subsampling",
    ]
    for field in float_fields:
        if hasattr(hparams, field):
            setattr(hparams, field, float(getattr(hparams, field)))

    return hparams


def train(hparams, ModuleClass, ModelClass, DatasetClass, loggers):
    model = ModelClass(hparams=hparams)
    dataset = DatasetClass(hparams=hparams)
    module = ModuleClass(hparams, model, dataset)

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(hparams.output_path / "checkpoints"),
        filename="{epoch:02d}-{val_acc:.4f}",
        save_top_k=hparams.save_top_k,
        verbose=True,
        monitor=hparams.early_stopping_metric,
        mode="max",
        save_last=True,
    )

    early_stop_callback = EarlyStopping(
        monitor=hparams.early_stopping_metric,
        min_delta=0.00,
        patience=3,
        mode="max",
    )

    trainer = Trainer(
        accelerator="gpu" if len(hparams.gpus) > 0 else "cpu",
        devices=len(hparams.gpus) if len(hparams.gpus) > 0 else 1,
        logger=loggers,
        callbacks=[checkpoint_callback, early_stop_callback],
        max_epochs=hparams.max_epochs,
        min_epochs=hparams.min_epochs,
        num_sanity_val_steps=hparams.num_sanity_val_steps,
        limit_train_batches=hparams.train_percent_check,
        limit_val_batches=hparams.val_percent_check,
        limit_test_batches=hparams.test_percent_check,
        overfit_batches=hparams.overfit_pct,
        check_val_every_n_epoch=hparams.check_val_every_n_epoch,
        fast_dev_run=hparams.fast_dev_run,
        log_every_n_steps=hparams.row_log_interval,
        default_root_dir=str(hparams.output_path),
    )

    ckpt_path = hparams.resume_from_checkpoint if hparams.resume_from_checkpoint else None
    trainer.fit(module, ckpt_path=ckpt_path)

    best_score = checkpoint_callback.best_model_score
    best_path = checkpoint_callback.best_model_path

    print(
        f"Best: {best_score} | "
        f"monitor: {checkpoint_callback.monitor} | "
        f"path: {best_path}\nTesting..."
    )

    if not best_path:
        raise RuntimeError("No best checkpoint was saved. Cannot run test.")

    test_model = ModelClass(hparams=hparams)
    test_dataset = DatasetClass(hparams=hparams)
    test_module = ModuleClass(hparams, test_model, test_dataset)

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    test_module.load_state_dict(checkpoint["state_dict"], strict=False)

    trainer.test(model=test_module)


if __name__ == "__main__":
    root_dir = Path(__file__).parent

    parser = configargparse.ArgParser(
        config_file_parser_class=configargparse.YAMLConfigFileParser
    )
    parser.add("-c", is_config_file=True, help="config file path")
    parser, hparams = build_configargparser(parser)

    module_path = f"modules.{hparams.module}"
    ModuleClass = get_class_by_path(module_path)
    parser = ModuleClass.add_module_specific_args(parser)

    model_path = f"models.{hparams.model}"
    ModelClass = get_class_by_path(model_path)
    parser = ModelClass.add_model_specific_args(parser)

    dataset_path = f"datasets.{hparams.dataset}"
    DatasetClass = get_class_by_path(dataset_path)
    parser = DatasetClass.add_dataset_specific_args(parser)

    hparams = parser.parse_args()
    hparams = normalize_hparams_types(hparams)

    exp_name = (
        hparams.module.split(".")[-1]
        + "_"
        + hparams.dataset.split(".")[-1]
        + "_"
        + hparams.model.replace(".", "_")
    )
    date_str = datetime.now().strftime("%y%m%d-%H%M%S_")
    hparams.name = date_str + exp_name
    hparams.output_path = Path(hparams.output_path).absolute() / hparams.name

    tb_logger = TensorBoardLogger(str(hparams.output_path), name="tb")

    argparse_summary(hparams, parser)
    print("Output path: ", hparams.output_path)

    loggers = [tb_logger]
    train(hparams, ModuleClass, ModelClass, DatasetClass, loggers)