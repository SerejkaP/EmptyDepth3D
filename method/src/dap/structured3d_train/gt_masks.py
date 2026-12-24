import numpy as np
import cv2
from label_groups import (
    GROUP_LAYOUT,
    GROUP_OCC,
    GROUP_UNCERTAIN,
    GROUP_DYNAMIC,
    STRUCTURED3D_LABEL_MAP,
    OCC_LABEL_IDS,
)


_BND_KERNEL = np.ones((3, 3), np.uint8)
_DEPTH_EDGE_KERNEL = np.ones((3, 3), np.uint8)

# Базовая достоверность по семантической группе
_VIS_BASE: dict[str, float] = {
    GROUP_LAYOUT: 1.00,  # стены/пол/потолок - идеальная геометрия
    GROUP_OCC: 0.65,  # мебель (интерьер, не граница)
    GROUP_UNCERTAIN: 0.40,  # зеркала, шторы и т.п.
    GROUP_DYNAMIC: 0.20,  # движущиеся объекты
}
_VIS_DEFAULT = 0.50  # label 0 (void)


def make_occ(semantic: np.ndarray) -> np.ndarray:
    """Классы, считающиеся окклюдерами (M_occ)"""
    return np.isin(semantic, list(OCC_LABEL_IDS)).astype(np.float32)


def find_depth_edges(depth: np.ndarray, dilate_iter: int = 2) -> np.ndarray:
    """Детекция резких разрывов глубины, приводящих к появлению расплывшихся по глубине точек.
    Повторяет логику find_depth_edge из Pano2Room
    """
    gray = (depth / (depth.max() + 1e-6) * 255).astype(np.uint8)
    edges = cv2.Canny(gray, 60, 150)
    if dilate_iter > 0:
        edges = cv2.dilate(edges, _DEPTH_EDGE_KERNEL, iterations=dilate_iter)
    return edges


def make_bnd(semantic: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Границы семантических классов и резкие разрывы глубины"""
    # Семантические границы
    sem_bnd = cv2.dilate(semantic, _BND_KERNEL) != semantic

    # Границы по глубине (dilate_iter=1 - расширяем на 1 пиксель, чтобы захватить зоны артефактов размазывания)
    depth_bnd = (
        (find_depth_edges(depth, dilate_iter=1) > 0)
        if depth.max() > 0
        else np.zeros_like(sem_bnd)
    )

    return (sem_bnd | depth_bnd).astype(np.float32)


def make_empty_conf(semantic: np.ndarray, depth_empty_mm: np.ndarray) -> np.ndarray:
    """уверенность в глубине пустой сцены [0, 1]:
    1.0 - пиксель виден в заставленной сцене (layout: стены/пол/потолок)
    0.5 - пиксель закрыт мебелью (occluder), виден только в пустой сцене
    0.0 - нет данных глубины (depth_empty == 0)
    """
    valid = (depth_empty_mm > 0).astype(np.float32)
    occ = make_occ(semantic)  # 1.0 где мебель в заставленной сцене
    return (valid * (1.0 - 0.5 * occ)).astype(np.float32)


def make_vis(depth: np.ndarray, semantic: np.ndarray, bnd: np.ndarray) -> np.ndarray:
    """карта уровня доверия к пикселю в пределах [0, 1]:
    1.0 - layout (стены, пол, потолок)
    0.5-0.8 - устойчивая мебель (интерьер, не граница)
    0.2-0.6 - неоднозначные объекты (uncertain)
    0.2-0.5 - на семантических границах (M_bnd)
    <=0.15 - на разрывах глубины (зоны артефактов размазывания)
    """
    # Базовая достоверность из семантической группы
    vis = np.full(depth.shape, _VIS_DEFAULT, dtype=np.float32)
    for label_id, (_, group) in STRUCTURED3D_LABEL_MAP.items():
        vis[semantic == label_id] = _VIS_BASE.get(group, _VIS_DEFAULT)

    # Ослабляем на семантических границах: возможно размазывание регионов
    bnd_mask = bnd > 0.5
    vis[bnd_mask] = np.minimum(vis[bnd_mask], 0.35)

    # Ослабляем на разрывах глубины (Canny + dilation) - зоны расплывающихся точек (артефактов)
    if depth.max() > 0:
        depth_edges = find_depth_edges(depth, dilate_iter=2)
        vis[depth_edges > 0] = np.minimum(vis[depth_edges > 0], 0.15)

    return vis
