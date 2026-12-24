"""Shared names for the benchmark's output checks, renderers and cleanup."""

import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

FACES = ("front", "right", "back", "left", "top", "bottom")


def dataset_directory(cfg):
    model = cfg.model.get("save_name") or cfg.model.name
    path = os.path.join(cfg.save_path, model, cfg.dataset.name)
    if not Path(path).resolve().is_relative_to(Path(cfg.save_path).resolve()):
        raise ValueError(f"Output directory escapes save_path: {path}")
    return path


def face_paths(path):
    stem, extension = os.path.splitext(path)
    return {name: f"{stem}_{name}{extension}" for name in FACES}


def check_outputs(paths):
    """Reject duplicates, existing files and dangling links before a batch starts."""
    seen = set()
    for path in paths:
        if path is None:
            continue
        key = os.path.normcase(os.path.abspath(path))
        if key in seen or os.path.lexists(path):
            raise FileExistsError(
                f"Output already exists or is planned twice: {path}. Choose a fresh save_path."
            )
        seen.add(key)


@dataclass(frozen=True)
class SceneOutputs:
    directory: str
    name: str
    ob3d: bool

    @property
    def ply(self):
        return os.path.join(self.directory, f"{self.name}_render.ply")

    @property
    def panorama(self):
        prefix = self.name + "_render" if self.ob3d else self.name
        base = os.path.join(self.directory, prefix)
        return base + "_pano.png", base + "_depth.exr"

    def camera(self, stem):
        prefix = f"{self.name}_data_{stem}" if self.ob3d else stem
        base = os.path.join(self.directory, prefix)
        return base + "_render.png", base + "_depth.exr"

    def renders(self, stems):
        yield from self.panorama
        yield from face_paths(self.panorama[0]).values()
        for stem in stems:
            yield from self.camera(stem)

    @contextmanager
    def evaluation(self, cfg, source, restricted):
        """Keep disposable files in a fresh private directory for this source."""
        os.makedirs(self.directory, exist_ok=True)
        keep = source.lower().strip() in restricted
        discard_ply = cfg.generate and cfg.remove_generate and not keep
        discard_renders = cfg.remove_renders and not keep
        if not (discard_ply or discard_renders):
            yield self.ply, self
            return
        with TemporaryDirectory(prefix=".emptydepth3d-", dir=self.directory) as work:
            temporary = replace(self, directory=work)
            yield (
                temporary.ply if discard_ply else self.ply,
                temporary if discard_renders else self,
            )
