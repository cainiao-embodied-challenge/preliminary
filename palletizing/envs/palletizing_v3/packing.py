from collections import Counter
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Placement:
    box_id: str
    sku: str
    center: tuple
    yaw: float
    layer: int
    below: tuple[str, ...]


def mixed_counts(n) -> dict:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    weights = {"S": 2, "M": 3, "L": 5}
    counts = {sku: n * weight // 10 for sku, weight in weights.items()}
    order = sorted(weights, key=lambda sku: -(n * weights[sku] % 10))
    for sku in order[:n - sum(counts.values())]:
        counts[sku] += 1
    return counts


def make_plan(skus: list[str], config: dict, mixed: bool = False) -> list[Placement]:
    scale = float(config["scale"])
    gap_mm = float(config["gap_mm"])
    if not math.isfinite(scale) or scale <= 0 or not 0 <= gap_mm < 10:
        raise ValueError("Require positive scale and 0 <= gap_mm < 10")
    factor = scale / 1000.0
    pallet = tuple(float(v) * factor for v in config["pallet_mm"])
    sizes = {
        sku: tuple(float(v) * factor for v in config["cartons"][sku]["size_mm"])
        for sku in ("S", "M", "L")
    }
    if any(len(size) != 3 or any(not math.isfinite(v) or v <= 0 for v in size)
           for size in [pallet, *sizes.values()]):
        raise ValueError("Pallet and carton sizes must contain three positive dimensions")
    limit = float(config["stack_limit_mm"]) * factor
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("stack_limit_mm must be positive")
    gap = gap_mm * factor
    if any(sku not in sizes for sku in skus):
        raise ValueError("Unknown carton SKU")
    if not skus:
        return []
    ids = [(f"{sku}{i:02d}", sku) for i, sku in enumerate(skus)]
    plan = []

    def place(box_id, sku, xy, support=None, yaw=0.0):
        height = sizes[sku][2]
        bottom = 0.0 if support is None else support.center[2] + sizes[support.sku][2] / 2
        if bottom + height > limit + 1e-10:
            raise ValueError("Carton stack exceeds stack_limit_mm")
        item = Placement(
            box_id, sku, (xy[0], xy[1], bottom + height / 2), yaw,
            0 if support is None else support.layer + 1,
            () if support is None else (support.box_id,),
        )
        plan.append(item)
        return item

    if not mixed:
        if len(set(skus)) != 1:
            raise ValueError("Heterogeneous inputs require mixed=True")
        sku = skus[0]
        dx, dy, _ = sizes[sku]
        options = []
        for yaw, width, depth in ((0.0, dx, dy), (math.pi / 2, dy, dx)):
            edge_margin = .5 * factor
            nx = math.floor((pallet[0] - 2 * edge_margin + gap + 1e-12) / (width + gap))
            ny = math.floor((pallet[1] - 2 * edge_margin + gap + 1e-12) / (depth + gap))
            options.append((nx * ny, yaw, width, depth, nx, ny))
        capacity, yaw, width, depth, nx, ny = max(options, key=lambda item: item[0])
        if capacity == 0:
            raise ValueError("Carton footprint does not fit the pallet")
        supports = {}
        for i, (box_id, _) in enumerate(ids):
            slot = i % capacity
            col, row = slot % nx, slot // nx
            xy = ((col - (nx - 1) / 2) * (width + gap),
                  (row - (ny - 1) / 2) * (depth + gap))
            supports[slot] = place(box_id, sku, xy, supports.get(slot), yaw)
        return plan

    counts = {sku: Counter(skus)[sku] for sku in sizes}
    base_count = min(4, counts["L"])
    extra_l = counts["L"] - base_count
    if base_count == 0 or extra_l > base_count or counts["M"] > base_count:
        raise ValueError("Mixed counts cannot fit the four-column, three-layer layout")
    lx, ly, _ = sizes["L"]
    if 2 * lx + gap > pallet[0] + 1e-10 or 2 * ly + gap > pallet[1] + 1e-10:
        raise ValueError("The fixed 2x2 L footprint does not fit the pallet")
    queues = {sku: [box_id for box_id, kind in ids if kind == sku] for sku in sizes}
    positions = [((col - 0.5) * (lx + gap), (row - 0.5) * (ly + gap))
                 for row in range(2) for col in range(2)]
    columns = [place(queues["L"][i], "L", positions[i]) for i in range(base_count)]
    for i in range(extra_l):
        columns[i] = place(queues["L"][base_count + i], "L", positions[i], columns[i])

    def add_to_column(box_id, sku, index):
        support = columns[index]
        if support.layer >= 2:
            raise ValueError("Mixed layout would exceed three layers")
        xy = support.center[:2]
        if sku != support.sku:
            child_edge_margin = min(gap / 4, (10 - gap_mm) * factor / 5)
            offsets = [(sizes[support.sku][axis] - sizes[sku][axis]) / 2 - child_edge_margin
                       for axis in (0, 1)]
            if any(offset < -1e-10 for offset in offsets):
                raise ValueError("Child footprint including edge margin does not fit its support")
            xy = tuple(center - math.copysign(min(abs(center), max(0.0, offset)), center)
                       for center, offset in zip(xy, offsets))
        columns[index] = place(box_id, sku, xy, support)

    order = sorted(range(base_count), key=lambda index: (columns[index].layer, index))
    for box_id, index in zip(queues["M"], order):
        add_to_column(box_id, "M", index)
    for box_id in queues["S"]:
        available = [i for i, item in enumerate(columns) if item.layer < 2 and item.sku != "S"]
        if not available:
            raise ValueError("No fully supported column remains for S within three layers")
        index = min(available, key=lambda i: (columns[i].sku != "M", -columns[i].layer, i))
        add_to_column(box_id, "S", index)
    return plan


def feasible_mixes(n, config) -> list[dict]:
    """All S/M/L compositions of n that the mixed three-layer layout accepts."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    result = []
    for large in range(1, min(8, n) + 1):
        for medium in range(0, min(min(4, large), n - large) + 1):
            small = n - large - medium
            skus = ["S"] * small + ["M"] * medium + ["L"] * large
            try:
                make_plan(skus, config, mixed=True)
            except ValueError:
                continue
            result.append({"S": small, "M": medium, "L": large})
    return result
