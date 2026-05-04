import cv2
import pyautogui

# Disable PyAutoGUI failsafe so the mouse doesn't crash if it hits the screen edge
pyautogui.FAILSAFE = False

# Load OpenCV's built-in Haar Cascades (No external XML files needed!)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Initialize the camera
cam = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

# Variables to handle blinking
eyes_closed_frames = 0
BLINK_THRESHOLD = 3  # How many frames the eyes must be "missing" to count as a blink

print("Starting Pure OpenCV Tracker... Press 'q' to quit.")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    # Flip frame like a mirror and convert to grayscale for OpenCV processing
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    eyes_detected = False

    for (x, y, w, h) in faces:
        # Draw a blue rectangle around the face for debugging
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Eyes are usually in the top half of the face, so we restrict our search area
        roi_gray = gray[y:y + int(h / 2), x:x + w]

        # Detect eyes within the top half of the face
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)

        if len(eyes) > 0:
            eyes_detected = True

            # Grab the coordinates of the first eye it finds
            ex, ey, ew, eh = eyes[0]

            # Calculate the rough center of the eye relative to the whole frame
            eye_center_x = x + ex + (ew // 2)
            eye_center_y = y + ey + (eh // 2)

            # Draw a green circle on the tracked eye
            cv2.circle(frame, (eye_center_x, eye_center_y), 5, (0, 255, 0), -1)

            # --- CURSOR MOVEMENT ---
            cam_w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
            cam_h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Map the eye coordinates to the screen size
            # We multiply by 1.5 to increase sensitivity so you don't have to turn your head as far
            cursor_x = int((eye_center_x / cam_w) * screen_w * 1.5)
            cursor_y = int((eye_center_y / cam_h) * screen_h * 1.5)

            try:
                pyautogui.moveTo(cursor_x, cursor_y)
            except Exception:
                pass  # Ignore movement errors if math goes slightly off screen

    # --- BLINK DETECTION (CLICKING) ---
    # If we see a face, but suddenly can't see the eyes, start counting frames
    if not eyes_detected and len(faces) > 0:
        eyes_closed_frames += 1
    elif eyes_detected:
        # If eyes reappear and they were closed long enough, trigger a click!
        if eyes_closed_frames >= BLINK_THRESHOLD:
            print("Blink detected! Clicking...")
            pyautogui.click()
        # Reset the counter
        eyes_closed_frames = 0

    # Show the camera feed window
    cv2.imshow("Pure OpenCV Eye Tracker", frame)

    # Press 'q' on your keyboard to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()