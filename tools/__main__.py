"""Command-line interface for CFI-MEF."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "train": ("engine.two_stage", "Run pretraining and supervised fine-tuning"),
    "pretrain": ("engine.pretrain", "Run counterfactual pretraining alone"),
    "infer": ("tools.infer", "Fuse exposure pairs into RGB images"),
    "evaluate": ("eval.evaluate", "Evaluate saved images on SICE or MEFB"),
    "build-manifest": ("tools.build_manifest", "Pair exposures for inference and evaluation"),
    "fit-brackets": ("tools.fit_brackets", "Estimate exposure curves on the SICE training split"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m tools", usage="%(prog)s COMMAND [OPTIONS]")
    parser.add_argument("command", choices=COMMANDS)
    if not argv or argv[0] in ("--list", "-h", "--help"):
        parser.print_help()
        for name, (_, description) in COMMANDS.items():
            print(f"  {name:15} {description}")
        return
    command = parser.parse_args(argv[:1]).command
    module = import_module(COMMANDS[command][0])
    if command in ("train", "pretrain"):
        from engine.runtime import build_parser, load_run_config

        args = build_parser(command).parse_args(argv[1:])
        run = module.run_training if command == "train" else module.run_pretraining
        run(load_run_config(args, command), args)
    else:
        module.main(argv[1:])


if __name__ == "__main__":
    main()
