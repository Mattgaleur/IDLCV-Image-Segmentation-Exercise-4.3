import numpy as np

def compute_iou(box1, box2):
    xmin = max(box1[0], box2[0])
    ymin = max(box1[1], box2[1])
    xmax = min(box1[2], box2[2])
    ymax = min(box1[3], box2[3])

    inter_w = max(0, xmax - xmin)
    inter_h = max(0, ymax - ymin)
    inter = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - inter

    if union > 0:
        return inter / union
    else:
        return 0.0


def nms(boxes, scores, iou_threshold=0.5):
    scores_array = np.array(scores)
    indices = np.argsort(scores_array)[::-1]
    kept = []

    while len(indices) > 0:
        current = indices[0]
        kept.append(current)

        remaining_indices = []

        for index in indices[1:]:
            iou = compute_iou(boxes[current], boxes[index])

            if iou <= iou_threshold:
                remaining_indices.append(index)

        indices = np.array(remaining_indices)

    return kept



def compute_ap(boxes, scores, GTs):
    scores_array = np.array(scores)
    indices = np.argsort(scores_array)[::-1]

    true_pos = []
    false_pos = []
    matched = np.zeros(len(GTs), dtype=bool)

    for index in indices:
        keep = False

        for i, GT in enumerate(GTs):
            iou = compute_iou(boxes[index], GT)

            if iou > 0.5 and not matched[i]:
                keep = True
                matched[i] = True
                break

        if keep:
            true_pos.append(1)
            false_pos.append(0)
        else:
            true_pos.append(0)
            false_pos.append(1)

    if len(GTs) == 0:
        return 0.0

    cTP = np.cumsum(true_pos)
    cFP = np.cumsum(false_pos)
    precision = cTP / (cTP + cFP)
    recall = cTP / len(GTs)
    
    recall = np.concatenate(([0], recall))
    precision = np.concatenate(([1], precision))

    p_interp = np.maximum.accumulate(precision[::-1])[::-1]
    AP = np.sum(np.diff(recall) * p_interp[1:])

    return AP

	
def detect_and_evaluate(boxes, scores, GTs, nms_threshold=0.5, iou_threshold=0.5):
    
    kept_indices = nms(boxes, scores, nms_threshold)

    filtered_boxes = [boxes[i] for i in kept_indices]
    filtered_scores = [scores[i] for i in kept_indices]

    AP = compute_ap(filtered_boxes, filtered_scores, GTs)

    return filtered_boxes, filtered_scores, AP
