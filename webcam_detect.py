from ultralytics import YOLO
import cv2

# Load your best trained model
model = YOLO('runs/detect/medium_range_run_15/weights/best.pt')

print("🚀 Starting Real-Time Construction Safety Detection...")
print("💡 Press 'q' to quit the camera window.")

# Open the webcam (source 0)
# 'stream=True' is more efficient for live video
results = model.predict(source='0', show=True, stream=True, conf=0.4)

# This loop keeps the window open until you press 'q'
for r in results:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()