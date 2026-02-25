import cv2
from ultralytics import YOLO

class HumanDetector:
    def __init__(self):
        # Use smallest model for speed
        self.model = YOLO("yolov8n.pt")
        self.model.conf = 0.3
        
    def detect(self, frame):
        """Fast person detection"""
        results = self.model(frame, verbose=False)[0]
        
        for box in results.boxes:
            if int(box.cls[0]) == 0:  # person class
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                return True, (x1, y1, x2, y2)
        return False, None