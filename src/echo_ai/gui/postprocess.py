"""Optional per-class cosmetics; never modifies input labels in place."""
import cv2
import numpy as np

def clean_mask(mask, min_area=20, radius=1, largest=False):
    result = np.zeros_like(mask)
    scores = np.zeros((5, *mask.shape), np.float32)
    for k in range(1, 5):
        binary = (mask == k).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        if largest and keep:
            keep = [max(keep, key=lambda i: stats[i, cv2.CC_STAT_AREA])]
        binary = np.isin(labels, keep).astype(np.float32)
        scores[k] = cv2.GaussianBlur(binary, (2*radius+1, 2*radius+1), 0) if radius else binary
    winner = scores.argmax(0)
    valid = scores.max(0) >= .5
    result[valid] = winner[valid]
    return result
