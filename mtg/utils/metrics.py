"""One-to-one IoU matching in annotation/prediction order; micro aggregation."""

from mtg.data.geometry import valid_polygon

def evaluate_image(gt, ignored, predictions, details=False):
    shapes = [valid_polygon(p) for p in gt]
    detections = [valid_polygon(p) for p in predictions]
    ignore_predictions = {j for j, p in enumerate(detections)
                          if any(p.intersection(g).area / p.area > .5
                                 for g, flag in zip(shapes, ignored) if flag)}
    matched_gt, matched_pred = set(), set()
    for i, (g, flag) in enumerate(zip(shapes, ignored)):
        if flag:
            continue
        for j, p in enumerate(detections):
            if j in ignore_predictions or j in matched_pred:
                continue
            intersection = g.intersection(p).area
            iou = intersection / (g.area + p.area - intersection)
            if iou > .5:
                matched_gt.add(i)
                matched_pred.add(j)
                break
    result = dict(tp=len(matched_gt), gt=sum(not v for v in ignored),
                  pred=len(detections) - len(ignore_predictions), ignored_pred=len(ignore_predictions))
    if details:
        result.update(matched_predictions=sorted(matched_pred), ignored_predictions=sorted(ignore_predictions),
                      missed_gt=[i for i, flag in enumerate(ignored) if not flag and i not in matched_gt])
    return result

def aggregate(results):
    total = {k: sum(r[k] for r in results) for k in ('tp', 'gt', 'pred', 'ignored_pred')}
    precision = total['tp'] / total['pred'] if total['pred'] else 0.
    recall = total['tp'] / total['gt'] if total['gt'] else 0.
    hmean = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return dict(precision=precision, recall=recall, hmean=hmean, **total)
