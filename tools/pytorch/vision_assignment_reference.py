"""Writes tests/Idrak.Tests/data/vision-detection/assignment.json: which candidates of a detector learn which true box, and
the loss and gradients that follow, computed with torchvision and PyTorch (and the published formulas in plain Python where
neither has them), so Idrak.Vision's matchers and DetectionObjective can be checked against them.

Run: python tools/pytorch/vision_assignment_reference.py
     (torch 2.14.0, torchvision 0.29.0, numpy). Reruns write the same bytes.
Checked by `IDRAK_FILTER="vision detection: assignment"`.

The scene: two images of 64 x 48 pixels on a grid of 8 x 6 cells of 8 pixels, three anchors a cell (144 candidates), four
true boxes in the first (a large one, a middle one, a small one inside the large one, and one smaller than a cell) and one in
the second. The predictions are the anchors moved at random; the logits are random. All drawn from numpy's default_rng(3)
and written out.

  iou             torchvision.ops.box_iou of the anchors with the first image's truths
  threshold       torchvision's detection Matcher(0.5, 0.4, allow_low_quality_matches=True) on the anchors' IoU
  top_k           each truth its 5 best anchors of at least half its best one's IoU (or 0.5 when that is less); a candidate of
                  several truths to the one it overlaps most; the others ignored from an IoU of 0.4
  task_aligned    TOOD (arXiv:2108.07755): each truth the 6 candidates of its highest score^0.5 * IoU^6 among the anchors with
                  their centre inside it (with its 6 nearest when fewer have), and each match's target; by the anchors' centres,
                  by the predicted boxes' own (_centers), and without the centres' limit (_free)
  objectives      the loss of each way of matching and balancing, and its gradients for the boxes, class logits and objectness
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models.detection._utils import Matcher
from torchvision.ops import box_iou, generalized_box_iou, generalized_box_iou_loss, sigmoid_focal_loss

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "Idrak.Tests", "data", "vision-detection")
WIDTH, HEIGHT, STRIDE, CLASSES = 64, 48, 8, 3


def values(t):
    return [float(str(np.float32(v))) for v in np.asarray(t.detach() if isinstance(t, torch.Tensor) else t).reshape(-1).tolist()]


def quality(candidates, truths):
    """The IoU of each pair; a truth nothing overlaps is scored by its generalized IoU less 1."""
    iou = box_iou(candidates, truths)
    none = iou.max(0).values <= 0
    iou[:, none] = generalized_box_iou(candidates, truths[none]) - 1
    return iou


def best(column, k):
    """The k best rows of a column (the first of equals), those of -inf left out."""
    order = sorted(range(len(column)), key=lambda i: (-column[i], i))[:k]
    return [i for i in order if column[i] != -float("inf")]


def share(q, picks):
    """Each candidate to the truth of its highest quality among those that picked it; a truth left with none takes one back."""
    matches = [-1] * len(q)
    for g, rows in enumerate(picks):
        for i in rows:
            if matches[i] < 0 or q[i][g] > q[i][matches[i]]:
                matches[i] = g
    for g, rows in enumerate(picks):
        for i in rows:
            if g not in matches and matches.count(matches[i]) > 1:
                matches[i] = g
    return matches


def top_k(q, k, positive=0.5, negative=0.4, part=0.5):
    picks = []
    for g in range(len(q[0])):
        column = [row[g] for row in q]
        rows = best(column, k)
        top = column[rows[0]]
        picks.append(rows[:1] if top <= 0 else [i for i in rows if column[i] >= min(positive, part * top)])
    matches = share(q, picks)
    return [m if m >= 0 else -2 if max(row) >= negative else -1 for m, row in zip(matches, q)]


def task_aligned(q, scores, anchors, truths, k, a=0.5, b=6.0):
    n, t = len(q), len(q[0])
    allowed = np.ones((n, t), bool)
    if anchors is not None:
        cx, cy = (anchors[:, 0] + anchors[:, 2]) / 2, (anchors[:, 1] + anchors[:, 3]) / 2
        for g in range(t):
            x1, y1, x2, y2 = truths[g].tolist()
            inside = (cx > x1) & (cx < x2) & (cy > y1) & (cy < y2)
            if int(inside.sum()) < k:
                distance = (cx - (truths[g, 0] + truths[g, 2]) / 2) ** 2 + (cy - (truths[g, 1] + truths[g, 3]) / 2) ** 2
                inside[best((-distance).tolist(), k)] = True
            allowed[:, g] = inside.numpy()
    align = [[-float("inf") if not allowed[i][g] else float(np.float32(scores[i][g]) ** np.float32(a) * np.float32(q[i][g]) ** np.float32(b)) if q[i][g] > 0 else q[i][g]
              for g in range(t)] for i in range(n)]
    picks = [best([row[g] for row in align], k) for g in range(t)]
    if anchors is None:
        # without the centres' limit, a truth some candidate overlaps takes none that does not touch it
        picks = [[i for i in rows if align[i][g] > 0 or align[rows[0]][g] <= 0] for g, rows in enumerate(picks)]
    matches, targets = share(q, picks), [0.0] * n
    for g, rows in enumerate(picks):
        top, overlap = max(0.0, max(align[i][g] for i in rows)), max(0.0, max(q[i][g] for i in rows))
        for i in rows:
            if matches[i] == g and top > 0:
                targets[i] = min(1.0, max(0.0, align[i][g] / top * overlap))
    return matches, targets


def main():
    rng = np.random.default_rng(3)
    columns, rows = WIDTH // STRIDE, HEIGHT // STRIDE
    sizes = [(10.0, 10.0), (28.0, 8.0), (44.0, 34.0)]
    centres = [((c + 0.5) * STRIDE, (r + 0.5) * STRIDE) for r in range(rows) for c in range(columns)]
    anchors = torch.tensor([[x - w / 2, y - h / 2, x + w / 2, y + h / 2] for w, h in sizes for x, y in centres], dtype=torch.float32)
    truths = [torch.tensor([[3, 4, 50, 44], [30, 10, 60, 19], [8, 8, 17, 18], [57.5, 40.25, 61, 43]], dtype=torch.float32),
              torch.tensor([[20, 12, 34, 20]], dtype=torch.float32)]
    labels = [[0, 1, 2, 1], [2]]
    p = len(anchors)
    move = rng.normal(0, 2.5, (2, p, 4)).astype(np.float32)
    predicted = anchors[None] + torch.tensor(move)
    predicted[..., 2:] = torch.maximum(predicted[..., 2:], predicted[..., :2] + 0.5)
    logits = torch.tensor(rng.normal(-1, 1.5, (2, p, CLASSES)).astype(np.float32))
    objectness = torch.tensor(rng.normal(-1, 1.5, (2, p)).astype(np.float32))

    def assign(kind, image):
        """The matches of an image, and the targets of the matched."""
        t = truths[image]
        if kind.startswith("task"):
            q = quality(predicted[image], t)
            scores = (logits[image].sigmoid() * objectness[image].sigmoid()[:, None])[:, labels[image]]
            centred = {"task_aligned": anchors, "task_aligned_free": None, "task_aligned_centers": predicted[image]}[kind]
            return task_aligned(q.tolist(), scores.tolist(), centred, t, 6)
        q = quality(predicted[image] if kind == "threshold_predicted" else anchors, t)
        m = top_k(q.tolist(), 5) if kind == "top_k" else Matcher(0.5, 0.4, allow_low_quality_matches=True)(q.T.clone()).tolist()
        return m, None

    kinds = ["threshold", "threshold_predicted", "top_k", "task_aligned", "task_aligned_free", "task_aligned_centers"]
    assignments = {k: [dict(zip(("matches", "targets"), assign(k, i))) for i in range(2)] for k in kinds}

    def objective(kind, balance="candidates", alpha=-1.0, gamma=0.0, weights=(1.0, 1.0, 1.0), objectness_head=True):
        b, c, o = (x.clone().requires_grad_() for x in (predicted, logits, objectness))
        boxes, classes, target, used = [], [], torch.zeros(2, p), torch.ones(2, p)
        for i, a in enumerate(assignments[kind]):
            for k, m in enumerate(a["matches"]):
                if m >= 0:
                    boxes.append((i, k, m))
                    target[i, k] = a["targets"][k] if a["targets"] else 1.0
                elif m == -2:
                    used[i, k] = 0
        n = max(1, len(boxes))
        chosen = torch.stack([b[i, k] for i, k, _ in boxes])
        box = generalized_box_iou_loss(chosen, torch.stack([truths[i][m] for i, _, m in boxes]), reduction="sum", eps=1e-7) / n
        onehot = F.one_hot(torch.tensor([labels[i][m] for i, _, m in boxes]), CLASSES).float()
        cls = sigmoid_focal_loss(torch.stack([c[i, k] for i, k, _ in boxes]), onehot, alpha=0.25, gamma=2.0, reduction="sum") / n
        obj = (sigmoid_focal_loss(o, target, alpha=alpha, gamma=gamma, reduction="none") * used)
        scored = max(1.0, float(used.sum()))
        hit = torch.zeros(2, p)
        for i, k, _ in boxes:
            hit[i, k] = 1
        if not objectness_head:                                                # every candidate learns its classes, a match its own with 1
            aim = torch.zeros(2, p, CLASSES)
            for i, k, m in boxes:
                aim[i, k, labels[i][m]] = 1
            each = sigmoid_focal_loss(c, aim, alpha=0.25, gamma=2.0, reduction="none").sum(-1) * used
            cls = (each * hit).sum() / n + (each * (1 - hit)).sum() / (scored if balance == "separate" else n)
            obj = 0 * o.sum()
        elif balance == "separate":                                            # each side by its own number: the matched by the matched
            obj = (obj * hit).sum() / n + (obj * (1 - hit)).sum() / scored
        else:
            obj = obj.sum() / (n if balance == "matched" else scored)
        loss = weights[0] * box + weights[1] * cls + weights[2] * obj
        loss.backward()
        return {"matcher": kind, "balance": balance, "objectness": objectness_head, "alpha": alpha, "gamma": gamma, "weights": list(weights), "loss": values(loss)[0],
                "matched": len(boxes), "grad_boxes": values(b.grad), "grad_logits": values(c.grad), "grad_objectness": values(o.grad)}

    reference = {
        "torch": torch.__version__.split("+")[0], "torchvision": torchvision.__version__.split("+")[0],
        "classes": CLASSES, "anchors": values(anchors), "predicted": values(predicted), "logits": values(logits), "objectness": values(objectness),
        "truths": [values(t) for t in truths], "labels": labels, "iou": values(box_iou(anchors, truths[0])),
        "assignments": {k: [{"matches": a["matches"], "targets": None if a["targets"] is None else values(torch.tensor(a["targets"]))} for a in v] for k, v in assignments.items()},
        "objectives": [objective("threshold"), objective("threshold_predicted"), objective("top_k", "matched", 0.25, 2.0, (2.0, 0.5, 1.5)),
                       objective("task_aligned", "matched"), objective("task_aligned", "separate"), objective("threshold", "separate"),
                       objective("task_aligned", "separate", objectness_head=False), objective("threshold", objectness_head=False)],
    }
    with open(os.path.join(OUT, "assignment.json"), "w", newline="\n") as f:
        f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(reference[k], sort_keys=True, separators=(',', ':'))}" for k in sorted(reference)) + "\n}\n")
    print(f"wrote assignment.json: {p} candidates; " + ", ".join(f"{k} {[sum(m >= 0 for m in a['matches']) for a in v]}" for k, v in assignments.items()))


if __name__ == "__main__":
    main()
