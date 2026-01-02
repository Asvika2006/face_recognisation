import os
import cv2
from deepface import DeepFace
import numpy as np

# 1. Silencing logs for a cleaner terminal
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

DB_PATH = "my_database"

def check_mask(face_roi):
    """Analyzes the lower face texture to decide if a mask is present."""
    try:
        h, w, _ = face_roi.shape
        # Focus on the lower half of the detected face
        lower_half = face_roi[int(h/1.8):h, :]
        gray = cv2.cvtColor(lower_half, cv2.COLOR_BGR2GRAY)
        # Texture check: Smooth = Mask, Textured = Skin/Beard
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        return "Mask ON" if variance < 100 else "Mask OFF"
    except:
        return "Unknown"

def run_system():
    # Use DirectShow to prevent camera initialization errors
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    print("AI Online. RetinaFace is active for masked detection.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        try:
            # RETINAFACE is the key here. It finds faces even with masks.
            results = DeepFace.find(img_path=frame, 
                                    db_path=DB_PATH, 
                                    model_name='Facenet512', 
                                    detector_backend='retinaface', # CRITICAL: Change from MediaPipe to RetinaFace
                                    distance_metric='cosine',
                                    enforce_detection=False, 
                                    align=True, # Alignment helps the AI see your eyes better
                                    silent=True)

            if len(results) > 0 and not results[0].empty:
                df = results[0]
                for index, row in df.iterrows():
                    # Get the location of the face in the frame
                    x, y, w, h = int(row['source_x']), int(row['source_y']), \
                                 int(row['source_w']), int(row['source_h'])
                    
                    face_roi = frame[y:y+h, x:x+w]
                    mask_status = check_mask(face_roi)
                    
                    # Recognition Logic
                    identity_path = row['identity']
                    name = os.path.basename(os.path.dirname(identity_path))
                    dist = row['distance']
                    
                    # If distance is too high (above 0.4), mark as Unknown
                    display_name = name if dist < 0.4 else "Unknown"
                    accuracy = max(0, min(100, (1 - (dist / 0.4)) * 100))

                    # UI Styling: Green for Masked, Orange for No Mask
                    color = (0, 255, 0) if mask_status == "Mask ON" else (0, 165, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.rectangle(frame, (x, y - 65), (x + w, y), color, -1)
                    
                    cv2.putText(frame, f"{display_name} ({accuracy:.1f}%)", (x + 5, y - 40), 
                                cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
                    cv2.putText(frame, f"Status: {mask_status}", (x + 5, y - 10), 
                                cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)
        except Exception:
            pass

        cv2.imshow('RetinaFace Masked Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_system()