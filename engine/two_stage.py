"""Run counterfactual pretraining and supervised fine-tuning on one model."""

from argparse import Namespace
from typing import Any

import torch

from engine.finetune import run_finetuning
from engine.pretrain import run_pretraining
from engine.runtime import initialize_device, resolve_project_path, set_data_root
from engine.supervised import build_model
from utils.config import load_config


def run_training(cfg: dict[str, Any], args: Namespace) -> None:
    pretrain_file = cfg.get("pretrain_config")
    start_at_finetuning = args.resume is not None or args.pretrained is not None
    if args.resume_pretrain is not None and (not pretrain_file or start_at_finetuning):
        raise ValueError(
            "--resume-pretrain needs a two-stage config and cannot be combined with --resume or --pretrained."
        )
    if not pretrain_file or start_at_finetuning:
        run_finetuning(cfg, args)
        return

    path = resolve_project_path(args.config).parent / pretrain_file
    pretrain_cfg = load_config(path)
    set_data_root(pretrain_cfg, getattr(args, "data_root", None))
    # The train preset defines the shared architecture. Auxiliary outputs are stage-specific.
    return_aux = pretrain_cfg.get("model", {}).get("return_aux", True)
    pretrain_cfg["model"] = {**cfg["model"], "return_aux": return_aux}
    if args.device is not None:
        pretrain_cfg["runtime"]["device"] = args.device
    if args.pretrain_epochs is not None:
        pretrain_cfg["train"]["epochs"] = args.pretrain_epochs

    epochs = int(pretrain_cfg["train"]["epochs"])
    print(f"[1/2] Causal pretraining to epoch {epochs}")
    device = initialize_device(pretrain_cfg, stage="pretrain")
    model = build_model(cfg, device)
    pretrain_args = Namespace(resume=args.resume_pretrain)
    run_pretraining(pretrain_cfg, pretrain_args, model=model)
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[2/2] Supervised fine-tuning from pretraining epoch {epochs}")
    run_finetuning(cfg, args, model=model)
