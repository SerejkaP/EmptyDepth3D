GROUP_LAYOUT = "layout"  # walls, floor, ceiling
GROUP_OCC = "occluder"  # furniture (sofa, table, ...)
GROUP_UNCERTAIN = "uncertain"  # ambiguous (mirrors, curtains, ...) - не входят в M_occ
GROUP_DYNAMIC = "dynamic"  # движущиеся объекты - Входят в M_occ

STRUCTURED3D_LABEL_MAP = {
    1: ("wall", GROUP_LAYOUT),
    2: ("floor", GROUP_LAYOUT),
    3: ("cabinet", GROUP_OCC),
    4: ("bed", GROUP_OCC),
    5: ("chair", GROUP_OCC),
    6: ("sofa", GROUP_OCC),
    7: ("table", GROUP_OCC),
    8: ("door", GROUP_LAYOUT),
    9: ("window", GROUP_LAYOUT),
    10: ("bookshelf", GROUP_OCC),
    11: ("picture", GROUP_UNCERTAIN),
    12: ("counter", GROUP_OCC),
    13: ("blinds", GROUP_UNCERTAIN),
    14: ("desk", GROUP_OCC),
    15: ("shelves", GROUP_OCC),
    16: ("curtain", GROUP_UNCERTAIN),
    17: ("dresser", GROUP_OCC),
    18: ("pillow", GROUP_UNCERTAIN),
    19: ("mirror", GROUP_UNCERTAIN),
    20: ("floor mat", GROUP_UNCERTAIN),
    21: ("clothes", GROUP_UNCERTAIN),
    22: ("ceiling", GROUP_LAYOUT),
    23: ("books", GROUP_UNCERTAIN),
    24: ("refrigerator", GROUP_OCC),
    25: ("television", GROUP_UNCERTAIN),
    26: ("paper", GROUP_UNCERTAIN),
    27: ("towel", GROUP_UNCERTAIN),
    28: ("shower curtain", GROUP_UNCERTAIN),
    29: ("box", GROUP_UNCERTAIN),
    30: ("whiteboard", GROUP_UNCERTAIN),
    31: ("person", GROUP_DYNAMIC),
    32: ("nightstand", GROUP_OCC),
    33: ("toilet", GROUP_OCC),
    34: ("sink", GROUP_OCC),
    35: ("lamp", GROUP_UNCERTAIN),
    36: ("bathtub", GROUP_OCC),
    37: ("bag", GROUP_UNCERTAIN),
    38: ("otherstructure", GROUP_LAYOUT),
    39: ("otherfurniture", GROUP_OCC),
    40: ("otherprop", GROUP_UNCERTAIN),
}

# Id семантических классов, которые считаются окклюдерами (входят в M_occ)
OCC_LABEL_IDS: set[int] = {
    label_id
    for label_id, (_, group) in STRUCTURED3D_LABEL_MAP.items()
    if group in (GROUP_OCC, GROUP_DYNAMIC)
}
