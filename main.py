import cv2
import time
import yaml
import numpy as np
import threading
from flask import Flask, render_template, Response, jsonify
from detector import HumanDetector
from db_logger import Logger
from alert import Alert
from datetime import datetime

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Global variables
latest_frame = None
current_state = "UNKNOWN"
state_history = []
frame_lock = threading.Lock()
state_lock = threading.Lock()
start_time = time.time()
state_start_time = time.time()

# Flask app
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        global latest_frame
        while True:
            with frame_lock:
                if latest_frame is None:
                    continue
                frame_with_info = latest_frame.copy()
                timestamp = datetime.now().strftime("%H:%M:%S")
                cv2.putText(frame_with_info, timestamp, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                _, buffer = cv2.imencode('.jpg', frame_with_info, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03)
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/state')
def get_state():
    """Get current state"""
    with state_lock:
        duration = int(time.time() - state_start_time)
        return jsonify({
            'state': current_state,
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'uptime': int(time.time() - start_time),
            'duration': duration
        })

@app.route('/api/history')
def get_history():
    """Get state history"""
    with state_lock:
        return jsonify(state_history[-20:])

@app.route('/api/stats')
def get_stats():
    """Get statistics"""
    with state_lock:
        counts = {'ACTIVE': 0, 'IDLE': 0, 'ABSENT': 0}
        for item in state_history:
            if item['state'] in counts:
                counts[item['state']] += 1
        
        return jsonify({
            'counts': counts,
            'total': len(state_history)
        })

def run_dashboard():
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

def main():
    global latest_frame, current_state, state_history, start_time, state_start_time
    
    # Start dashboard
    threading.Thread(target=run_dashboard, daemon=True).start()
    print("="*50)
    print("🚀 Operator Monitoring System")
    print("📊 Dashboard: http://localhost:5000")
    print("="*50)
    
    # Initialize camera
    cap = cv2.VideoCapture(config['camera']['source'])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config['camera']['width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config['camera']['height'])
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("❌ Camera failed to open")
        return
    
    # Initialize components
    detector = HumanDetector()
    logger = Logger(config['logging']['csv_path'])
    alert = Alert()
    
    # Thresholds
    IDLE_TIME = config['thresholds']['idle_seconds']
    ABSENT_TIME = config['thresholds']['absence_seconds']
    
    # Motion filtering settings
    MOTION_THRESHOLD = 15000  # Adjust this to ignore fans
    MIN_MOTION_AREA = 500
    BLUR_SIZE = 5
    PROCESS_EVERY_N_FRAMES = 2
    
    print(f"⚙️ Motion Threshold: {MOTION_THRESHOLD}")
    print(f"⚙️ Idle Threshold: {IDLE_TIME}s")
    print(f"⚙️ Absent Threshold: {ABSENT_TIME}s")
    print("✅ System running. Press Ctrl+C to stop.")
    print("-" * 50)
    
    # State tracking
    last_seen = time.time()
    last_motion = time.time()
    prev_gray = None
    prev_state = None
    
    frame_count = 0
    state = "UNKNOWN"  # Initialize state variable
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Camera error, reconnecting...")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(config['camera']['source'])
                continue
            
            current_time = time.time()
            frame_count += 1
            
            # Process every N frames for better performance
            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                # Detect person
                detected, box = detector.detect(frame)
                
                if detected:
                    last_seen = current_time
                    x1, y1, x2, y2 = box
                    
                    # Convert to grayscale and apply blur
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    gray = cv2.GaussianBlur(gray, (BLUR_SIZE, BLUR_SIZE), 0)
                    
                    if prev_gray is not None:
                        # Get person ROI
                        person_roi = gray[y1:y2, x1:x2]
                        prev_roi = prev_gray[y1:y2, x1:x2]
                        
                        if person_roi.size > 0 and prev_roi.size > 0:
                            # Calculate difference
                            diff = cv2.absdiff(prev_roi, person_roi)
                            
                            # Apply threshold
                            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                            
                            # Calculate motion
                            motion_area = np.count_nonzero(thresh)
                            motion_intensity = np.sum(diff)
                            
                            # Check if motion is significant
                            if motion_area > MIN_MOTION_AREA and motion_intensity > MOTION_THRESHOLD:
                                last_motion = current_time
                    
                    prev_gray = gray
                    
                    # Calculate time since last motion
                    time_since_motion = current_time - last_motion
                    
                    # Determine state
                    if time_since_motion > IDLE_TIME:
                        state = "IDLE"
                        # Draw idle timer
                        cv2.putText(frame, f"IDLE: {int(time_since_motion)}s", (x1, y1-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    else:
                        state = "ACTIVE"
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                else:
                    # No person detected
                    time_absent = current_time - last_seen
                    if time_absent > ABSENT_TIME:
                        state = "ABSENT"
                    else:
                        state = "ACTIVE"
                    
                    # Reset motion timer when no person
                    last_motion = current_time
                
                # Update state if changed
                with state_lock:
                    if state != prev_state:
                        logger.log(state)
                        if state == "ABSENT":
                            alert.send("🚨 Operator ABSENT")
                        elif state == "IDLE":
                            alert.send(f"⚠️ Operator IDLE for {IDLE_TIME}s")
                        elif state == "ACTIVE" and prev_state == "IDLE":
                            print("✅ Operator ACTIVE again")
                        
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        print(f"📝 [{timestamp}] State: {prev_state} -> {state}")
                        
                        prev_state = state
                        current_state = state
                        state_start_time = current_time
                        
                        state_history.append({
                            'state': state,
                            'time': timestamp
                        })
                        if len(state_history) > 100:
                            state_history = state_history[-100:]
            
            # Draw state on frame (always do this, even when not processing)
            if state == "ACTIVE":
                color = (0, 255, 0)
                status_text = "ACTIVE"
            elif state == "IDLE":
                color = (0, 255, 255)
                status_text = f"IDLE ({int(current_time - last_motion)}s)"
            elif state == "ABSENT":
                color = (0, 0, 255)
                status_text = "ABSENT"
            else:
                color = (255, 255, 255)
                status_text = "UNKNOWN"
            
            # Add overlay
            cv2.rectangle(frame, (10, 10), (250, 70), (0, 0, 0), -1)
            cv2.putText(frame, status_text, (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Update dashboard
            with frame_lock:
                latest_frame = frame.copy()
            
            # Optional: Show window
            cv2.imshow('Monitor', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\n🛑 System stopped")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()