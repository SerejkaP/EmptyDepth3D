"""Prepare the SceneDAP inference weights for EmptyDepth3D."""

import argparse
import hashlib
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download


REPO = "SerejkaP/EmptyDepth3D"
DAP_REPO = "Insta360-Research/DAP-weights"
DAP_REVISION = "841dee1c335dd1b835903cfd2051cdcf3262eeda"
HEADS = "emptydepth3d-heads.pth"
FULL = "full/emptydepth3d-full.pth"

# Pin file contents independently of the Hub cache and the model card.
DAP_SHA256 = "247f33754976cae1f76cb9a3b9737f336575e8cbd121c382ab1bff18387bc7d3"
HEADS_SHA256 = "9b3e0032466da9b12ccfbc129fff2740f6f9999b7c376fe58c3a74675b14aeb0"
FULL_SHA256 = "e8bebc07a571e8dd75b18ab22a6b0f2b390e53e68306c725fd8083c8097d6d8c"


def check_digest(stream, expected):
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {stream.name}. Expected {expected}, got {actual}")
    stream.seek(0)


def assemble(dap, heads, target):
    import torch

    with dap.open("rb") as base_file, heads.open("rb") as heads_file:
        check_digest(base_file, DAP_SHA256)
        check_digest(heads_file, HEADS_SHA256)
        base = torch.load(base_file, map_location="cpu", weights_only=True)
        learned = torch.load(heads_file, map_location="cpu", weights_only=True)

    core = {
        key.removeprefix("module."): value
        for key, value in base.items()
        if key.removeprefix("module.").startswith("core.")
    }
    counts = Counter(key.partition(".")[0] for key in learned)
    if len(core) != 858 or counts != {
        "occ_head": 64, "bnd_head": 64, "vis_head": 64, "empty_adapter": 64,
    }:
        raise ValueError("Unexpected DAP or EmptyDepth3D checkpoint layout")
    state = {**core, **learned}
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Expected only SceneDAP tensors")
    torch.save(state, target)


def prepare(args):
    output = args.output
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} already exists. Choose a new path with --output.")

    filename = FULL if args.full else HEADS
    if args.local_dir is not None:
        weights = args.local_dir / filename
    else:
        weights = Path(hf_hub_download(repo_id=REPO, filename=filename, revision=args.revision))
    dap = args.dap
    if not args.full and dap is None:
        dap = Path(hf_hub_download(repo_id=DAP_REPO, filename="model.pth", revision=DAP_REVISION))

    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the completed file without replacing an output created by another process.
    stage = NamedTemporaryFile(dir=output.parent, prefix=".scene-", delete=False)
    try:
        with stage as target:
            if args.full:
                with weights.open("rb") as source:
                    check_digest(source, FULL_SHA256)
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            else:
                assemble(dap, weights, target)
        os.link(stage.name, output)
    finally:
        Path(stage.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Get the complete SceneDAP file without fetching DAP")
    parser.add_argument("--dap", type=Path, help="Use a local copy of the original DAP model.pth")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--local-dir", type=Path, help="Read the EmptyDepth3D model folder offline")
    source.add_argument("--revision", default="main", help="EmptyDepth3D Hub revision (default: main)")
    parser.add_argument("--output", type=Path, default=Path("weights/best.pth"),
                        help="New checkpoint path (default: weights/best.pth)")
    args = parser.parse_args(argv)
    if args.full and args.dap is not None:
        parser.error("--full already includes DAP. Omit --dap.")
    if args.local_dir is not None and not args.full and args.dap is None:
        parser.error("Offline assembly requires --dap PATH with --local-dir.")
    try:
        prepare(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Could not prepare SceneDAP weights. {exc}\n")
    print(f"Saved SceneDAP inference weights to {args.output}")


if __name__ == "__main__":
    main()
