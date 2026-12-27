import cv2
import os

# Set this to your mobile IP webcam stream
url = "http://192.168.1.34:8080/video"
cap = cv2.VideoCapture(0)

# Folder setup
label = "hand_open"
output_dir = f"dataset/"
os.makedirs(output_dir, exist_ok=True)

count = 0
max_images = 300

# Define ROI and button area
roi_top_left = (100, 100)
roi_bottom_right = (300, 300)

button_top_left = (350, 100)
button_bottom_right = (500, 150)

def mouse_callback(event, x, y, flags, param):
    global count
    if event == cv2.EVENT_LBUTTONDOWN:
        if button_top_left[0] <= x <= button_bottom_right[0] and button_top_left[1] <= y <= button_bottom_right[1]:
            # Capture ROI
            ret, frame = cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                roi = frame[roi_top_left[1]:roi_bottom_right[1], roi_top_left[0]:roi_bottom_right[0]]
                filename = os.path.join(output_dir, f"{count}.jpg")
                cv2.imwrite(filename, roi)
                print(f"Saved: {filename}")
                count += 1

cv2.namedWindow("Mobile Camera Stream")
cv2.setMouseCallback("Mobile Camera Stream", mouse_callback)

while True:
    ret, frame = cap.read()
    if not ret or count >= max_images:
        break

    frame = cv2.flip(frame, 1)

    # Draw ROI box
    cv2.rectangle(frame, roi_top_left, roi_bottom_right, (0, 255, 0), 2)
    cv2.putText(frame, f"Images: {count}/{max_images}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Draw button
    cv2.rectangle(frame, button_top_left, button_bottom_right, (50, 170, 250), -1)
    cv2.putText(frame, "CAPTURE", (button_top_left[0] + 10, button_top_left[1] + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Show windows
    cv2.imshow("Mobile Camera Stream", frame)

    if cv2.waitKey(1) == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
