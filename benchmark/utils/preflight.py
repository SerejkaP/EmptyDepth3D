"""Select the benchmark sources once, in the original evaluation order."""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dataset_2d3ds_utils import pose_json_by_image_path
from .outputs import FACES, SceneOutputs, check_outputs
from .splits import load_split

_logger = logging.getLogger(__name__)
OB3D_SCENES = ("archiviz-flat", "barbershop", "classroom", "sun-temple")


@dataclass(frozen=True)
class Source:
    scene: str
    root: str
    rgb: str
    outputs: SceneOutputs
    cameras: tuple[str, ...] = ()

    @property
    def room_name(self):
        return f"{self.scene}/Non-Egocentric/{self.outputs.name}"


def _file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing benchmark input: {path}")
    return path


def _camera(path, shapes, *, extrinsics=False):
    with open(_file(path), encoding="utf-8") as fp:
        try:
            info = json.load(fp)
            if extrinsics:
                info = info[0]["extrinsics"]
            for key, shape in shapes.items():
                value = np.asarray(info[key], dtype=float)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {key}")
            if "K" in shapes and (int(info["width"]) <= 0 or int(info["height"]) <= 0):
                raise ValueError("Invalid image dimensions")
            return info
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid camera in {path}: {error}") from error


def ob3d_pose(path, strict):
    if strict:
        info = _camera(path, {"rotation": (3, 3), "translation": (3,)}, extrinsics=True)
    elif os.path.exists(path):
        with open(path, encoding="utf-8") as fp:
            info = json.load(fp)[0]["extrinsics"]
    else:
        _logger.warning(
            "[ob3d] Missing pose %s. Using historical identity rotation and zero translation.", path
        )
        return np.eye(3), np.zeros(3)
    return np.array(info["rotation"]), np.array(info["translation"])


def _ob3d_cameras(root, ids, strict):
    data = Path(root) / "data"
    if not data.is_dir() and not strict:
        _logger.warning("[ob3d] Missing target directory %s", data)
        return ()
    files = list(data.iterdir())
    cameras = tuple(sorted(p.name for p in files if p.name.endswith(".json")))
    if strict:
        # Each listed panorama contributes six targets, even for a one-source run.
        pano_ids = set(ids)
        for path in files:
            if path.suffix in (".json", ".png", ".exr"):
                pano_id, _, face = path.stem.removesuffix("_depth").rpartition("_")
                if not pano_id or face not in FACES:
                    raise ValueError(f"Unknown OB3D face in {path}")
                pano_ids.add(pano_id)
        for pano_id in sorted(pano_ids):
            ob3d_pose(Path(root) / "cameras" / f"{pano_id}_cam.json", strict=True)
            for face in FACES:
                stem = f"{pano_id}_{face}"
                _camera(data / f"{stem}.json", {"K": (3, 3), "R": (3, 3)})
                _file(data / f"{stem}.png")
                _file(data / f"{stem}_depth.exr")
    return cameras


def _ob3d_sources(cfg, save_path, evaluate):
    strict = cfg.strict_inputs
    for scene in OB3D_SCENES:
        root = os.path.join(cfg.dataset.path, scene, "Non-Egocentric")
        listing = Path(root) / "test.txt"
        if not strict and not listing.exists():
            _logger.warning("[ob3d] Missing split, skipping %s", listing)
            continue
        ids = [f"{int(line.strip()):05d}" for line in listing.read_text().splitlines()]
        if strict and (not ids or len(set(ids)) != len(ids)):
            raise ValueError(f"Expected a nonempty list of unique source IDs in {listing}")
        directory = os.path.join(save_path, scene, "Non-Egocentric")
        cameras = None
        for name in ids:
            rgb = os.path.join(root, "images", f"{name}_rgb.png")
            outputs = SceneOutputs(directory, name, ob3d=True)
            if not cfg.generate and not _existing_ply(outputs.ply, strict):
                continue
            if strict:
                _file(rgb)
                if evaluate:
                    _file(Path(root) / "depths" / f"{name}_depth.exr")
            if evaluate and cameras is None:
                cameras = _ob3d_cameras(root, ids, strict)
            yield Source(scene, root, rgb, outputs, cameras or ())


def _existing_ply(path, strict):
    if strict:
        _file(path)
    elif not os.path.exists(path):
        _logger.warning("PLY not found, skipping: %s", path)
        return False
    return True


def _2d3ds_sources(cfg, save_path, evaluate):
    strict = cfg.strict_inputs
    entries = load_split(str(cfg.splits_path), "2d3ds")
    if strict and not entries:
        raise ValueError("Empty 2D-3D-Semantics test split")
    previous_area = None
    # Sorting (area, filename) reproduces the two sorted directory listings.
    for area, filename in sorted(entry.split("/") for entry in entries):
        if not area.startswith("area_") or not filename.endswith(".png") or "\\" in area + filename:
            raise ValueError(f"Invalid 2D-3D-Semantics split entry: {area}/{filename}")
        root = os.path.join(cfg.dataset.path, area)
        rgb = os.path.join(root, "pano", "rgb", filename)
        if strict:
            _file(rgb)
        elif not os.path.exists(rgb):
            _logger.warning("[2d3ds] Missing source, skipping %s", rgb)
            continue
        outputs = SceneOutputs(os.path.join(save_path, area), filename[:-4], ob3d=False)
        if not cfg.generate and not _existing_ply(outputs.ply, strict):
            continue
        cameras = ()
        if evaluate:
            data = Path(root) / "data"
            pose, prefix = pose_json_by_image_path(filename, os.path.join(root, "pano", "pose"))
            if previous_area != area:
                # Preserve the original filesystem order for metric accumulation.
                poses = os.listdir(data / "pose")
                if strict:
                    targets = {
                        p.name.removesuffix("_rgb.png") for p in (data / "rgb").glob("*_rgb.png")
                    }
                    targets.update(
                        p.name.removesuffix("_depth.png")
                        for p in (data / "depth").glob("*_depth.png")
                    )
                previous_area = area
            cameras = tuple(p for p in poses if p.startswith(prefix + "_"))
            if strict:
                _file(Path(root) / "pano" / "depth" / filename.replace("_rgb.png", "_depth.png"))
                shapes = {"camera_location": (3,), "camera_rt_matrix": (3, 4)}
                _camera(pose, shapes)
                stems = {p.removesuffix("_pose.json") for p in cameras}
                stems.update(t for t in targets if t.startswith(prefix + "_"))
                if not stems:
                    raise FileNotFoundError(f"No target cameras for {rgb}")
                for stem in sorted(stems):
                    _camera(
                        data / "pose" / f"{stem}_pose.json", {**shapes, "camera_k_matrix": (3, 3)}
                    )
                    _file(data / "rgb" / f"{stem}_rgb.png")
                    _file(data / "depth" / f"{stem}_depth.png")
        yield Source(area, root, rgb, outputs, cameras)


def plan_sources(cfg, save_path, *, evaluate):
    """Resolve the requested prefix, then check the entire batch before any writes."""
    dataset = cfg.dataset.name
    if dataset == "ob3d":
        candidates = _ob3d_sources(cfg, save_path, evaluate)
    elif dataset == "2d3ds":
        candidates = _2d3ds_sources(cfg, save_path, evaluate)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    sources = []
    paths = []
    limit = cfg.generation_iters
    if limit != -1 and limit <= 0:
        return sources
    for source in candidates:
        outputs = source.outputs
        if not Path(outputs.directory).resolve().is_relative_to(Path(save_path).resolve()):
            raise ValueError(f"Output directory escapes save_path: {outputs.directory}")
        if cfg.generate:
            paths.append(outputs.ply)
        if evaluate:
            stems = (p[:-5] if outputs.ob3d else p.rsplit("_", 1)[0] for p in source.cameras)
            paths.extend(outputs.renders(stems))
        sources.append(source)
        if len(sources) == limit:
            break
    check_outputs(paths)
    _logger.info(
        "[%s] Selected %d sources, strict_inputs=%s", dataset, len(sources), cfg.strict_inputs
    )
    return sources
