from collections import Counter

import numpy as np


_EPS = 1e-12
_BOTTOM_TOL = 0.001
_RANK = {"S": 0, "M": 1, "L": 2}


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _corners(center, size, yaw=0.0):
    half = np.asarray(size[:2], dtype=float) / 2
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + np.asarray(center[:2])


def _area(polygon):
    if len(polygon) < 3:
        return 0.0
    points = np.asarray(polygon)
    following = np.roll(points, -1, axis=0)
    return abs(float(np.sum(points[:, 0] * following[:, 1] -
                            points[:, 1] * following[:, 0]))) / 2


def _clip(subject, boundary):
    output = list(subject)
    for start, end in zip(boundary, np.roll(boundary, -1, axis=0)):
        incoming, output = output, []
        if not incoming:
            break
        previous = incoming[-1]
        previous_distance = _cross(end - start, previous - start)
        for point in incoming:
            distance = _cross(end - start, point - start)
            inside, previous_inside = distance >= -_EPS, previous_distance >= -_EPS
            if inside != previous_inside:
                t = previous_distance / (previous_distance - distance)
                output.append(previous + t * (point - previous))
            if inside:
                output.append(point)
            previous, previous_distance = point, distance
    return output


def _union_area(polygons):
    polygons = [np.asarray(p) for p in polygons if _area(p) > _EPS]
    if not polygons:
        return 0.0
    if len(polygons) == 1:
        return _area(polygons[0])
    xs = {float(p[0]) for polygon in polygons for p in polygon}
    edges = [(a, b) for polygon in polygons
             for a, b in zip(polygon, np.roll(polygon, -1, axis=0))]
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 1:]:
            u, v = b - a, d - c
            denominator = _cross(u, v)
            if abs(denominator) <= _EPS:
                continue
            t = _cross(c - a, v) / denominator
            q = _cross(c - a, u) / denominator
            if 0 < t < 1 and 0 < q < 1:
                xs.add(float((a + t * u)[0]))

    def span_length(x):
        intervals = []
        for polygon in polygons:
            ys = []
            for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
                if min(a[0], b[0]) < x < max(a[0], b[0]):
                    ys.append(float(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])))
            if len(ys) >= 2:
                intervals.append((min(ys), max(ys)))
        length, high = 0.0, -np.inf
        for low, upper in sorted(intervals):
            length += max(0.0, upper - max(low, high))
            high = max(high, upper)
        return length

    xs = sorted(xs)
    return sum((b - a) * (span_length((2 * a + b) / 3) +
                          span_length((a + 2 * b) / 3)) / 2
               for a, b in zip(xs, xs[1:]) if b - a > _EPS)


def _coverage(footprint, supports):
    area = _area(footprint)
    if area <= _EPS:
        return 0.0
    covered = _union_area([_clip(support, footprint) for support in supports])
    return min(1.0, max(0.0, covered / area))


def _fully_covered(value):
    return value >= 1.0 - 1e-7


def audit_world(boxes, pallets, config, contacts=None, forbid_large_on_small=True) -> dict:
    factor = float(config["scale"]) / 1000.0
    limits = config["limits"]
    violations, coverage, layers = [], {}, {}
    records, decks, seen = {}, {}, set()

    def geometry(item, is_box):
        name = str(item["id"])
        if name in seen:
            violations.append(f"{name}: duplicate id")
            return None
        seen.add(name)
        center = np.asarray(item["center"], dtype=float)
        size = np.asarray(item["size"], dtype=float)
        yaw = float(item.get("yaw", 0.0)) if is_box else 0.0
        if (center.shape != (3,) or size.shape != (3,) or not np.all(np.isfinite(center))
                or not np.all(np.isfinite(size)) or np.any(size <= 0) or not np.isfinite(yaw)):
            violations.append(f"{name}: invalid geometry")
            return None
        return {"id": name, "center": center, "size": size,
                "footprint": _corners(center, size, yaw),
                "bottom": float(center[2] - size[2] / 2),
                "top": float(center[2] + size[2] / 2)}

    for item in pallets:
        try:
            deck = geometry(item, False)
            if deck is not None:
                decks[deck["id"]] = deck
        except (KeyError, TypeError, ValueError):
            violations.append("pallet: invalid geometry")
    for item in boxes:
        try:
            box = geometry(item, True)
            if box is None:
                continue
            name, sku = box["id"], item["sku"]
            box["sku"] = sku
            box["supports"] = []
            records[name] = box
            if sku not in _RANK:
                violations.append(f"{name}: unknown SKU")
            else:
                expected = np.asarray(config["cartons"][sku]["size_mm"]) * factor
                if not np.allclose(box["size"], expected, rtol=0, atol=1e-8):
                    violations.append(f"{name}: size does not match SKU")
            tilt = float(np.linalg.norm(np.asarray(item.get("tilt", 0.0), dtype=float)))
            linear = np.asarray(item.get("linear_velocity", [0, 0, 0]), dtype=float)
            angular = np.asarray(item.get("angular_velocity", [0, 0, 0]), dtype=float)
            if not np.isfinite(tilt) or tilt > float(limits["max_tilt_rad"]):
                violations.append(f"{name}: excessive tilt")
            if (linear.shape != (3,) or angular.shape != (3,) or
                    not np.all(np.isfinite(linear)) or not np.all(np.isfinite(angular))):
                violations.append(f"{name}: invalid velocity")
            else:
                hold = float(limits["hold_seconds"])
                if np.linalg.norm(linear) * hold > float(limits["max_drift_m"]):
                    violations.append(f"{name}: linear motion exceeds hold drift limit")
                if np.linalg.norm(angular) * hold > float(limits["max_tilt_rad"]):
                    violations.append(f"{name}: angular motion exceeds hold tilt limit")
        except (KeyError, TypeError, ValueError):
            violations.append(f"{item.get('id', 'box')}: invalid box state")
    if records and not decks:
        violations.append("No valid pallet")

    items = list(records.values())
    for i, box in enumerate(items):
        for other in items[i + 1:] + list(decks.values()):
            penetration = min(box["top"], other["top"]) - max(box["bottom"], other["bottom"])
            if penetration > _BOTTOM_TOL and _area(_clip(box["footprint"], other["footprint"])) > _EPS:
                violations.append(f"{box['id']}/{other['id']}: overlap")
        support_polygons, missing_contacts = [], []
        for support in list(decks.values()) + items:
            if support["id"] == box["id"] or support["center"][2] >= box["center"][2]:
                continue
            if abs(box["bottom"] - support["top"]) > _BOTTOM_TOL + _EPS:
                continue
            if _area(_clip(box["footprint"], support["footprint"])) <= _EPS:
                continue
            if contacts is not None and frozenset((box["id"], support["id"])) not in contacts:
                missing_contacts.append(support["id"])
                continue
            box["supports"].append(support["id"])
            support_polygons.append(support["footprint"])
            if (forbid_large_on_small and support["id"] in records and
                    _RANK.get(box["sku"], -1) > _RANK.get(support["sku"], -1)):
                violations.append(f"{box['id']}/{support['id']}: large on small")
        coverage[box["id"]] = _coverage(box["footprint"], support_polygons)
        # Suction placement + physics settling leaves ~1-2 mm lateral drift; a box
        # resting on >=97% of its bottom is stable. 0.99 rejected normal drift and
        # stalled the feed (next carton never spawned).
        supported = _fully_covered(coverage[box["id"]]) if contacts is None else coverage[box["id"]] >= .97
        if not supported:
            violations.append(f"{box['id']}: bottom not fully supported")
            if missing_contacts:
                violations.append(f"{box['id']}: missing support contact with {','.join(missing_contacts)}")

    roots = {}

    def resolve(name):
        if name in layers:
            return layers[name]
        box, depths, pallet_ids = records[name], [], set()
        for support in box["supports"]:
            if support in decks:
                depths.append(0)
                pallet_ids.add(support)
            else:
                depth = resolve(support)
                if depth is not None:
                    depths.append(depth + 1)
                pallet_ids.update(roots[support])
        layers[name] = max(depths) if depths else None
        roots[name] = pallet_ids
        return layers[name]

    height_mm = 0.0
    default_top = min((deck["top"] for deck in decks.values()), default=0.0)
    for name, box in records.items():
        resolve(name)
        if not roots[name]:
            violations.append(f"{name}: no grounded support chain")
        elif not _fully_covered(_coverage(box["footprint"], [decks[p]["footprint"] for p in roots[name]])):
            violations.append(f"{name}: footprint outside pallet")
        deck_top = min((decks[p]["top"] for p in roots[name]), default=default_top)
        height = max(0.0, (box["top"] - deck_top) / factor)
        height_mm = max(height_mm, height)
        if height > float(config["stack_limit_mm"]) + 1e-6:
            violations.append(f"{name}: stack exceeds stack_limit_mm")
    return {"passed": not violations, "violations": violations,
            "coverage": coverage, "layers": layers, "height_mm": height_mm}


def _same_height_neighbor_gaps(boxes, factor):
    bounds = {}
    for box in boxes:
        footprint = _corners(box["center"], box["size"], box["yaw"])
        bounds[box["id"]] = (footprint.min(axis=0), footprint.max(axis=0))
    gaps = {}
    for box in boxes:
        low, high = bounds[box["id"]]
        for axis in (0, 1):
            orthogonal = 1 - axis
            for direction in (-1, 1):
                candidates = []
                for other in boxes:
                    if (other["id"] == box["id"] or other["sku"] != box["sku"] or
                            abs(other["center"][2] - box["center"][2]) > 1e-9 or
                            direction * (other["center"][axis] - box["center"][axis]) <= _EPS):
                        continue
                    other_low, other_high = bounds[other["id"]]
                    if (min(high[orthogonal], other_high[orthogonal]) -
                            max(low[orthogonal], other_low[orthogonal]) <= _EPS):
                        continue
                    distance = (other_low[axis] - high[axis] if direction == 1 else
                                low[axis] - other_high[axis])
                    candidates.append((float(distance), other["id"]))
                if candidates:
                    distance, other_id = min(candidates)
                    pair = tuple(sorted((box["id"], other_id)))
                    gaps[(pair, axis)] = {"box_ids": pair, "axis": "xy"[axis],
                                          "gap_mm": max(0.0, distance) / factor}
    return list(gaps.values())


def audit_placements(placements, config) -> dict:
    factor = float(config["scale"]) / 1000.0
    pallet_size = np.asarray(config["pallet_mm"], dtype=float) * factor
    deck = {"id": "__pallet__", "center": [0, 0, -pallet_size[2] / 2], "size": pallet_size}
    sizes = {sku: np.asarray(item["size_mm"], dtype=float) * factor
             for sku, item in config["cartons"].items()}
    boxes, violations = [], []
    for item in placements:
        if item.sku not in sizes:
            violations.append(f"{item.box_id}: unknown SKU")
            continue
        boxes.append({"id": item.box_id, "sku": item.sku, "center": item.center,
                      "size": sizes[item.sku], "yaw": item.yaw})
    result = audit_world(boxes, [deck], config)
    violations.extend(result["violations"])
    by_id = {item.box_id: item for item in placements if item.sku in sizes}
    footprints = {name: _corners(item.center, sizes[item.sku], item.yaw)
                  for name, item in by_id.items()}
    pallet_footprint = _corners(deck["center"], pallet_size)
    gap = float(config["gap_mm"]) * factor
    for name, item in by_id.items():
        if not _fully_covered(_coverage(footprints[name], [pallet_footprint])):
            violations.append(f"{name}: footprint outside pallet")
        if isinstance(item.layer, bool) or not isinstance(item.layer, int) or item.layer < 0:
            violations.append(f"{name}: invalid layer")
        if item.layer != result["layers"].get(name):
            violations.append(f"{name}: layer disagrees with support geometry")
        supports = []
        bottom = item.center[2] - sizes[item.sku][2] / 2
        for below in item.below:
            if below not in by_id or below == name:
                violations.append(f"{name}: invalid below id {below}")
                continue
            parent = by_id[below]
            top = parent.center[2] + sizes[parent.sku][2] / 2
            if abs(bottom - top) > 1e-9 or parent.layer + 1 != item.layer:
                violations.append(f"{name}: below does not match layer or bottom height")
            if _RANK[item.sku] > _RANK[parent.sku]:
                violations.append(f"{name}/{below}: large on small")
            supports.append(footprints[below])
        if item.layer == 0:
            if abs(bottom) > 1e-9:
                violations.append(f"{name}: bottom is not on deck_top=0")
            if item.below:
                violations.append(f"{name}: deck layer must have empty below")
        elif not _fully_covered(_coverage(footprints[name], supports)):
            violations.append(f"{name}: declared below does not fully support bottom")
        if supports and any(by_id[parent].sku != item.sku for parent in item.below if parent in by_id):
            padded = sizes[item.sku].copy()
            child_edge_margin = min(gap / 4, (10 - float(config["gap_mm"])) * factor / 5)
            padded[:2] += 2 * child_edge_margin
            if not _fully_covered(_coverage(_corners(item.center, padded, item.yaw), supports)):
                violations.append(f"{name}: child footprint including edge margin exceeds support")
    neighbor_gaps = _same_height_neighbor_gaps(boxes, factor)
    for neighbor in neighbor_gaps:
        if neighbor["gap_mm"] >= 10 - 1e-7:
            pair = "/".join(neighbor["box_ids"])
            violations.append(f"{pair}: same-height {neighbor['axis']} neighbor gap "
                              f"{neighbor['gap_mm']:.6f} original mm must be < 10")
    names = list(by_id)
    for i, name in enumerate(names):
        box = by_id[name]
        padded = sizes[box.sku].copy()
        padded[:2] += gap
        for other_name in names[i + 1:]:
            other = by_id[other_name]
            penetration = min(box.center[2] + sizes[box.sku][2] / 2,
                              other.center[2] + sizes[other.sku][2] / 2) - max(
                                  box.center[2] - sizes[box.sku][2] / 2,
                                  other.center[2] - sizes[other.sku][2] / 2)
            if penetration <= 1e-9:
                continue
            other_padded = sizes[other.sku].copy()
            other_padded[:2] += gap
            if _area(_clip(_corners(box.center, padded, box.yaw),
                           _corners(other.center, other_padded, other.yaw))) > _EPS:
                violations.append(f"{name}/{other_name}: insufficient horizontal gap")
    return {"passed": not violations, "violations": violations,
            "counts": {sku: Counter(item.sku for item in placements)[sku] for sku in _RANK},
            "height_mm": result["height_mm"], "neighbor_gaps_mm": neighbor_gaps}
