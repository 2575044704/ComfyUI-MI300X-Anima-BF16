"""ComfyUI startup extension for validated MI308X BF16 GEMM selections."""
import csv
import logging
import os
from pathlib import Path

import torch

NODE_CLASS_MAPPINGS = {}
logger = logging.getLogger("MI308X-Anima-BF16")


def activate():
    if not torch.version.hip or not torch.cuda.is_available():
        return
    # TunableOp is process-wide. Respect a configuration supplied by the operator.
    if any(key.startswith("PYTORCH_TUNABLEOP_") and key != "PYTORCH_TUNABLEOP_VERBOSE"
           for key in os.environ):
        logger.info("[MI308X BF16] External TunableOp configuration detected; skipping preset")
        return
    tunable = getattr(torch.cuda, "tunable", None)
    if tunable is None or tunable.is_enabled():
        logger.info("[MI308X BF16] TunableOp unavailable or already configured; skipping preset")
        return
    if torch.cuda.device_count() != 1:
        logger.info("[MI308X BF16] Preset requires one visible GPU; skipping")
        return
    device = torch.cuda.get_device_properties(0)
    if device.gcnArchName.split(":")[0] != "gfx942" or device.multi_processor_count != 80:
        logger.info("[MI308X BF16] GPU does not match the MI308X preset: %s", device.name)
        return
    directory = Path(__file__).resolve().parent / "profiles"
    profile = directory / "local.csv"
    if not profile.exists():
        profile = directory / "gfx942.csv"
    with profile.open(newline="") as file:
        entries = list(csv.reader(file))
    expected = {row[1]: row[2] for row in entries if len(row) == 3 and row[0] == "Validator"}
    if expected != dict(tunable.get_validators()):
        logger.warning("[MI308X BF16] Version mismatch in %s; using default GEMM", profile.name)
        return
    solutions = {(row[0], row[1], row[2]) for row in entries if len(row) == 4}
    if len(solutions) != 10 or any(not op.startswith("GemmTunableOp_BFloat16_")
                                   for op, _, _ in solutions):
        raise ValueError("expected ten BF16 GEMM selections")
    if not tunable.read_file(str(profile)):
        raise ValueError(f"PyTorch rejected {profile.name}")
    registered = {tuple(row[:3]) for row in tunable.get_results()}
    if not solutions.issubset(registered):
        raise ValueError("could not verify all ten solutions in PyTorch")
    tunable.tuning_enable(False)
    tunable.enable(True)
    logger.info("[MI308X BF16] Loaded 10 BF16 GEMM solutions from %s; online tuning disabled", profile.name)


try:
    activate()
except (AttributeError, OSError, RuntimeError, ValueError) as error:
    logger.warning("[MI308X BF16] Preset inactive: %s", error)
