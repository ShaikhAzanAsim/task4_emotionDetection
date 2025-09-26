import cv2
from fer import FER

# Initialize detector
detector = FER(mtcnn=True)

# Open video
video_path = "test_video.mp4"
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Detect emotions for all faces in the frame
    results = detector.detect_emotions(frame)

    # Draw results
    for result in results:
        (x, y, w, h) = result["box"]
        emotions = result["emotions"]

        # Pick the emotion with the highest score
        top_emotion = max(emotions, key=emotions.get)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, top_emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Emotion Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
