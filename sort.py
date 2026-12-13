"""SORT-compatible tracker for the restored application.

Uses the published SORT design (Bewley et al., 2016): constant-velocity
Kalman filtering, IoU cost and Hungarian association. This is a new local
implementation of the required interface, not the historical sort.py file.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(box_a, box_b):
    left, top = np.maximum(box_a[:2], box_b[:2])
    right, bottom = np.minimum(box_a[2:], box_b[2:])
    intersection = max(0, right-left) * max(0, bottom-top)
    a = max(0, box_a[2]-box_a[0]) * max(0, box_a[3]-box_a[1])
    b = max(0, box_b[2]-box_b[0]) * max(0, box_b[3]-box_b[1])
    return intersection / (a+b-intersection) if a+b > intersection else 0.0


def measurement(box):
    w, h = np.maximum(box[2:4]-box[:2], 1e-6)
    return np.array([(box[0]+box[2])/2, (box[1]+box[3])/2, w*h, w/h])


class KalmanBoxTracker:
    def __init__(self, box, track_id):
        self.id = track_id
        self.x = np.r_[measurement(box), 0., 0., 0.]
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.
        self.H = np.eye(4, 7)
        self.P = np.diag([10., 10., 10., 10., 10000., 10000., 10000.])
        self.R = np.diag([1., 1., 10., 10.])
        self.Q = np.diag([1., 1., 1., 1., .01, .01, .0001])
        self.time_since_update = 0
        self.hit_streak = 1

    def box(self):
        cx, cy, area, ratio = self.x[:4]
        w = np.sqrt(max(area, 1e-6) * max(ratio, 1e-6))
        h = max(area, 1e-6) / w
        return np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])

    def predict(self):
        if self.x[2]+self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.box()

    def update(self, box):
        residual = measurement(box) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x += K @ residual
        I_KH = np.eye(7) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.time_since_update = 0
        self.hit_streak += 1


class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.next_id = 1

    def update(self, dets):
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        dets = dets[np.isfinite(dets).all(axis=1) & (dets[:, 2] > dets[:, 0]) & (dets[:, 3] > dets[:, 1])]
        self.frame_count += 1
        predicted = [t.predict() for t in self.trackers]
        matched = set()
        if len(dets) and predicted:
            overlaps = np.array([[iou(d[:4], b) for b in predicted] for d in dets])
            rows, cols = linear_sum_assignment(-overlaps)
            for i, j in zip(rows, cols):
                if overlaps[i, j] >= self.iou_threshold:
                    self.trackers[j].update(dets[i, :4])
                    matched.add(i)
        for i, det in enumerate(dets):
            if i not in matched:
                self.trackers.append(KalmanBoxTracker(det[:4], self.next_id))
                self.next_id += 1
        result = []
        for t in self.trackers:
            if t.time_since_update == 0 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                result.append(np.r_[t.box(), t.id])
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return np.asarray(result).reshape(-1, 5)
