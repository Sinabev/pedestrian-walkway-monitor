"""Exercise the local video/export path with controlled detector observations.
This deliberately does not test the neural network or report detection accuracy.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]

class VideoPipelineTest(unittest.TestCase):
    def test_video_export_and_completed_event(self):
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            clip = work/'input.mp4'
            cap = cv2.VideoCapture(str(ROOT/'media'/'original-tracking.mp4'))
            width, height = int(cap.get(3)), int(cap.get(4))
            fps = cap.get(cv2.CAP_PROP_FPS)
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width,height))
            self.assertTrue(writer.isOpened())
            for i in range(8):
                ok, frame = cap.read()
                self.assertTrue(ok)
                writer.write(frame)
            cap.release(); writer.release()
            (work/'polygon.json').write_text(json.dumps([[10,10],[100,10],[100,100],[10,100]]))
            # Substitute controlled detections ONLY inside this integration test.
            (work/'ultralytics.py').write_text('''import numpy as np
class Tensor:
    def __init__(self,x): self.x=x
    def __getitem__(self,i): return Tensor(self.x[i])
    def cpu(self): return self
    def numpy(self): return np.asarray(self.x)
class Box:
    xyxy=Tensor([[200,120,240,200]])
    conf=Tensor([.9])
class Result:
    def __init__(self,boxes): self.boxes=boxes
class YOLO:
    def __init__(self,*args): self.i=0
    def predict(self,*args,**kwargs):
        self.i+=1
        return [Result([Box()] if self.i<=4 else [])]
''')
            env = dict(os.environ, PYTHONPATH=str(work)+os.pathsep+str(ROOT))
            output=work/'results'
            run=subprocess.run([sys.executable,str(ROOT/'monitor.py'),'--video',str(clip),'--polygon',str(work/'polygon.json'),'--output',str(output),'--headless','--grace-frames','1'],env=env,capture_output=True,text=True,timeout=60)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            events=json.loads((output/'violations.json').read_text())
            self.assertEqual(len(events),1)
            self.assertEqual(events[0]['status'],'track_lost')
            self.assertAlmostEqual(events[0]['violation_duration'],3/fps,places=3)
            with (output/'total_positive_detections.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),8)
            cap=cv2.VideoCapture(str(output/'annotated.mp4'))
            n=0
            while cap.read()[0]: n+=1
            cap.release()
            self.assertEqual(n,8)

if __name__ == '__main__': unittest.main()
