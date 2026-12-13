import unittest
import numpy as np
import cv2
from sort import Sort, iou

class SortTests(unittest.TestCase):
    def test_overlap(self):
        self.assertAlmostEqual(iou(np.array([0,0,10,10]),np.array([5,0,15,10])), 1/3)
        self.assertEqual(iou(np.array([0,0,10,10]),np.array([11,0,21,10])), 0)

    def test_identity_across_motion(self):
        tracker = Sort(min_hits=3)
        for i in range(10):
            boxes = np.array([[10+i,20,40+i,80,.9],[120-i,20,150-i,80,.9]])
            if i % 2:
                boxes = boxes[::-1]
            results = tracker.update(boxes)
            self.assertEqual(sorted(results[:,4].astype(int).tolist()), [1,2])
            self.assertEqual(int(results[np.argmin(results[:,0]),4]),1)

    def test_empty_frames_expire(self):
        tracker = Sort(max_age=2,min_hits=1)
        box = [[10,10,30,50,.9]]
        self.assertEqual(tracker.update(box)[0,4], 1)
        for _ in range(3):
            self.assertEqual(tracker.update([]).shape,(0,5))
        self.assertEqual(len(tracker.trackers),0)
        self.assertEqual(tracker.update(box)[0,4],2)

    def test_minimum_hits_after_startup(self):
        tracker = Sort(min_hits=3)
        for _ in range(5): tracker.update([])
        box = [[10,10,30,50,.9]]
        self.assertEqual(len(tracker.update(box)),0)
        self.assertEqual(len(tracker.update(box)),0)
        self.assertEqual(len(tracker.update(box)),1)

    def test_invalid_boxes(self):
        self.assertEqual(Sort().update([[4,4,0,0,.8],[np.nan,0,1,1,.9]]).shape,(0,5))

    def test_walkway_boundary(self):
        polygon = np.array([[0,0],[100,0],[100,100],[0,100]],np.int32)
        self.assertGreaterEqual(cv2.pointPolygonTest(polygon,(50,100),False),0)
        self.assertLess(cv2.pointPolygonTest(polygon,(50,101),False),0)

if __name__ == '__main__': unittest.main()
