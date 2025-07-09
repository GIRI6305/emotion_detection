import cv2
import numpy as np
from deepface import DeepFace
from typing import List, Tuple, Dict, Any, Optional

def initialize_webcam(camera_index: int = 0):
    """
    Initialize the webcam.
    
    Args:
        camera_index: Index of the camera to use, defaults to 0
        
    Returns:
        Initialized video capture object
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise IOError("Cannot open webcam")
    return cap

def detect_faces(frame: np.ndarray, face_cascade: cv2.CascadeClassifier) -> List[Tuple[int, int, int, int]]:
    """
    Detect faces in the given frame.
    
    Args:
        frame: Input image frame
        face_cascade: Pre-trained face detector
        
    Returns:
        List of face rectangles as (x, y, width, height)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return face_cascade.detectMultiScale(gray, 1.1, 4)

def analyze_emotion(frame: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Analyze emotions in the frame using DeepFace.
    
    Args:
        frame: Input image frame
        
    Returns:
        Emotion analysis result or None if analysis fails
    """
    try:
        # Convert to RGB as DeepFace expects RGB images
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Set detector_backend to avoid potential issues
        return DeepFace.analyze(img_path=rgb_frame, actions=['emotion'], 
                               enforce_detection=False, detector_backend='opencv')
    except Exception as e:
        print(f"Emotion analysis error: {e}")
        return None

def display_emotion(frame: np.ndarray, emotion: str, position: Tuple[int, int] = (50, 50)) -> None:
    """
    Display emotion text on the frame.
    
    Args:
        frame: Input image frame
        emotion: Emotion text to display
        position: Position (x, y) to display the text, defaults to (50, 50)
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        frame,
        emotion,
        position,
        font, 1,  # Reduced font size for better display
        (0, 0, 255),
        2,
        cv2.LINE_4
    )

def main():
    """Main function to run the emotion detection webcam application."""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = initialize_webcam()
    
    print("Emotion detection started. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        # Detect and draw faces
        faces = detect_faces(frame, face_cascade)
        
        # Only analyze emotions if faces are detected
        if len(faces) > 0:
            # Analyze emotions (with error handling)
            result = analyze_emotion(frame)
            
            # Display emotion if available
            if result:
                try:
                    # Handle different DeepFace result structures
                    if isinstance(result, list):
                        dominant_emotion = result[0]['dominant_emotion']
                    else:
                        dominant_emotion = result['dominant_emotion']
                    
                    # Display emotion text
                    display_emotion(frame, f"Emotion: {dominant_emotion}", (50, 50))
                    print(f"Detected emotion: {dominant_emotion}")
                except (KeyError, TypeError) as e:
                    print(f"Error extracting emotion: {e}")
                    print(f"Result structure: {result}")
        
        # Draw rectangles for detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.imshow('Emotion Detection', frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()