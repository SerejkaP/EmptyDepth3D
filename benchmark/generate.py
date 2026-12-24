import os

import hydra
from omegaconf import DictConfig, OmegaConf
from utils.outputs import dataset_directory
from utils.preflight import plan_sources
from utils.tensorboard_logger import TensorBoardLogger

GENERATORS = frozenset({
    "emptydepth3d",
    "emptydepth3d_with_seg",
    "without_empty",
    "without_empty_boundary",
    "without_empty_boundary_bilateral",
    "without_empty_boundary_bilateral_with_seg",
    "without_empty_with_seg",
})


def require_generator(model_name: str) -> None:
    if model_name not in GENERATORS:
        raise ValueError(
            f"No generator for '{model_name}'. Supply existing PLY files and run "
            "evaluate.py with generate=false. See benchmark/README.md."
        )


def create_gs(model_name: str, pano_path, save_path, model_params=None):
    require_generator(model_name)
    if os.path.lexists(save_path):
        raise FileExistsError(f"PLY already exists: {save_path}")
    from utils.emptydepth3d import emptydepth3d_generate

    return emptydepth3d_generate(pano_path, save_path, **(model_params or {}))


def generate_2d3ds_scene(
    cfg, pano_rgb_path, ply_save_path, tb_logger: TensorBoardLogger, counter
):
    print(f"[2d3ds] Generate scene for {os.path.basename(pano_rgb_path)}")
    model_params = (
        OmegaConf.to_container(cfg.model.params, resolve=True)
        if hasattr(cfg.model, "params") and cfg.model.params
        else {}
    )
    generation_time = create_gs(
        cfg.model.name, pano_rgb_path, ply_save_path, model_params
    )
    tb_logger.log_scalar(
        "Performance/generation_time_seconds", generation_time, counter
    )
    print(f"Generation time: {generation_time}")
    return generation_time


def generate_ob3d_scene(
    cfg, room_name, pano_rgb_path, ply_save_path, tb_logger: TensorBoardLogger, counter
):
    print(f"[ob3d] Generate scene for {room_name}")
    model_params = (
        OmegaConf.to_container(cfg.model.params, resolve=True)
        if hasattr(cfg.model, "params") and cfg.model.params
        else {}
    )
    generation_time = create_gs(
        cfg.model.name, pano_rgb_path, ply_save_path, model_params
    )
    tb_logger.log_scalar(
        "Performance/generation_time_seconds", generation_time, counter
    )
    print(f"Generation time: {generation_time}")
    return generation_time


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def generate(cfg: DictConfig):
    if not cfg.generate:
        raise ValueError("Use evaluate.py generate=false to evaluate existing PLY files.")
    require_generator(cfg.model.name)
    dataset_name = str(cfg.dataset.name)
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name}")
    print(f"{'='*60}\n")

    save_path = dataset_directory(cfg)
    os.makedirs(save_path, exist_ok=True)

    sources = plan_sources(cfg, save_path, evaluate=False)
    tb_logger = TensorBoardLogger(
        log_dir=cfg.tensorboard.log_dir,
        enabled=cfg.tensorboard.enabled,
        flush_secs=cfg.tensorboard.flush_secs,
        max_image_size=2048,
    )

    try:
        dataset_times = []
        for counter, source in enumerate(sources):
            os.makedirs(source.outputs.directory, exist_ok=True)
            if dataset_name == "2d3ds":
                elapsed = generate_2d3ds_scene(cfg, source.rgb, source.outputs.ply, tb_logger, counter)
            else:
                elapsed = generate_ob3d_scene(
                    cfg, source.room_name, source.rgb, source.outputs.ply, tb_logger, counter
                )
            dataset_times.append(elapsed)

        if dataset_times:
            avg = sum(dataset_times) / len(dataset_times)
            print(
                f"\n[{dataset_name}] Average generation time: {avg:.2f}s ({len(dataset_times)} scenes)"
            )
            tb_logger.log_scalar(f"Performance/{dataset_name}/avg_generation_time", avg, 0)
    finally:
        tb_logger.close()


if __name__ == "__main__":
    generate()
