from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
results = model("https://ultralytics.com/images/bus.jpg")

# Save the result as an image instead
results[0].save("output.jpg")
print("Done! Check output.jpg")