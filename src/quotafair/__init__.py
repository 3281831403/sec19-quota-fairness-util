"""Global quota decision tree kept in a compact byte string.

The grant rule behind the workload does not depend on the tenant identity:
the same feature thresholds decide every tenant.  Pooling every tenant's
rows into one global tree therefore generalises to tenants that never
appeared during fitting, which is what keeps the decision quality stable
when the number of tenants grows while each tenant only contributes a
handful of rows.  A per-tenant table, by contrast, starves every tenant of
data and leaves most queries without any profile at all.

The serialised form is a single depth-bounded axis-aligned decision tree,
so its byte size is independent of the number of tenants.
"""

from __future__ import annotations

HEADER = b"PF2"
MAX_DEPTH = 3
MIN_LEAF = 4

_TAG_LEAF = 0
_TAG_NODE = 1


def _impurity(positives, total):
    if total == 0:
        return 0.0
    p = positives / total
    q = 1.0 - p
    return 1.0 - (p * p + q * q)


def _leaf_label(rows):
    positives = sum(1 for _feats, label in rows if label)
    return 1 if positives * 2 >= len(rows) else 0


def _best_split(rows, feature_count):
    total = len(rows)
    total_pos = sum(1 for _feats, label in rows if label)
    base = _impurity(total_pos, total)
    best = None
    best_gain = 0.0
    for feature in range(feature_count):
        ordered = sorted(
            (feats[feature], 1 if label else 0) for feats, label in rows
        )
        left_total = 0
        left_pos = 0
        for index in range(total - 1):
            value, label = ordered[index]
            left_total += 1
            left_pos += label
            if ordered[index + 1][0] == value:
                continue
            right_total = total - left_total
            right_pos = total_pos - left_pos
            weighted = (
                left_total * _impurity(left_pos, left_total)
                + right_total * _impurity(right_pos, right_total)
            ) / total
            gain = base - weighted
            if gain > best_gain + 1e-12:
                best_gain = gain
                best = (feature, value)
    if best is None:
        return None
    feature, threshold = best
    left = [row for row in rows if row[0][feature] <= threshold]
    right = [row for row in rows if row[0][feature] > threshold]
    return feature, threshold, left, right


def _grow(rows, depth, feature_count, min_leaf):
    labels = {label for _feats, label in rows}
    if depth >= MAX_DEPTH or len(labels) < 2 or len(rows) < 2 * min_leaf:
        return ("l", _leaf_label(rows))
    split = _best_split(rows, feature_count)
    if split is None:
        return ("l", _leaf_label(rows))
    feature, threshold, left, right = split
    return (
        "n",
        feature,
        threshold,
        _grow(left, depth + 1, feature_count, min_leaf),
        _grow(right, depth + 1, feature_count, min_leaf),
    )


def fit(samples):
    rows = [
        (tuple(int(v) for v in feats), 1 if int(label) else 0)
        for _entity, feats, label in samples
    ]
    if not rows:
        return {"tree": ("l", 0)}
    feature_count = len(rows[0][0])
    tree = _grow(rows, 0, feature_count, MIN_LEAF)
    return {"tree": tree}


def _walk(node, feats):
    while node[0] == "n":
        _tag, feature, threshold, left, right = node
        node = left if feats[feature] <= threshold else right
    return node[1]


def score(model, queries):
    tree = model["tree"]
    out = []
    for _entity, feats in queries:
        out.append(_walk(tree, tuple(int(v) for v in feats)))
    return out


def _write(node, out):
    if node[0] == "l":
        out.append(_TAG_LEAF)
        out.append(node[1])
        return
    _tag, feature, threshold, left, right = node
    out.append(_TAG_NODE)
    out.append(feature)
    out.append(threshold)
    _write(left, out)
    _write(right, out)


def _read(data, pos):
    if pos >= len(data):
        raise ValueError("truncated tree data")
    tag = data[pos]
    if tag == _TAG_LEAF:
        if pos + 1 >= len(data):
            raise ValueError("truncated leaf")
        label = data[pos + 1]
        if label not in (0, 1):
            raise ValueError("bad leaf label")
        return ("l", label), pos + 2
    if tag != _TAG_NODE:
        raise ValueError("bad tree tag")
    if pos + 2 >= len(data):
        raise ValueError("truncated node")
    feature = data[pos + 1]
    threshold = data[pos + 2]
    left, pos = _read(data, pos + 3)
    right, pos = _read(data, pos)
    return ("n", feature, threshold, left, right), pos


def serialize(model):
    body = bytearray(HEADER)
    _write(model["tree"], body)
    return bytes(body)


def deserialize(data):
    data = bytes(data)
    if not data.startswith(HEADER):
        raise ValueError("bad decision tree header")
    tree, pos = _read(data, len(HEADER))
    if pos != len(data):
        raise ValueError("trailing bytes")
    return {"tree": tree}
