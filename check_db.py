import os
import cv2
from deepface import DeepFace

# Suppress TensorFlow logging for a cleaner report
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def check_database_quality(db_path):
    print(f"{'='*60}")
    print(f"{'DATABASE QUALITY REPORT (Facenet512 + RetinaFace)':^60}")
    print(f"{'='*60}")
    
    # Track overall database stats
    total_images = 0
    poor_images = 0

    for person_folder in os.listdir(db_path):
        folder_path = os.path.join(db_path, person_folder)
        if not os.path.isdir(folder_path): 
            continue
        
        for img_name in os.listdir(folder_path):
            total_images += 1
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"[ERROR] {img_name}: Invalid image file.")
                continue
            
            # 1. Physics Check (Resolution & Lighting)
            h, w, _ = img.shape
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            brightness = gray.mean()
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

            # 2. AI Check (Can RetinaFace find the face?)
            try:
                # We use extract_faces to see if the AI can "see" you
                faces = DeepFace.extract_faces(
                    img_path=img_path, 
                    detector_backend='retinaface', 
                    enforce_detection=True,
                    align=True
                )
                ai_readable = "YES"
            except:
                ai_readable = "NO (Face not detected)"

            # Determine final status
            reasons = []
            if h < 240 or w < 240: reasons.append("Low Res")
            if brightness < 60: reasons.append("Too Dark")
            if sharpness < 100: reasons.append("Blurry")
            if ai_readable == "NO (Face not detected)": reasons.append("AI-Blind")

            status = "GOOD" if not reasons else f"POOR ({', '.join(reasons)})"
            if "POOR" in status: poor_images += 1
            
            print(f"[{person_folder}/{img_name}]")
            print(f"  -> Status: {status}")
            print(f"  -> Metrics: {w}x{h}px | Sharp: {int(sharpness)} | AI-Ready: {ai_readable}")
            print("-" * 30)

    print(f"{'='*60}")
    print(f"Summary: {total_images} total, {poor_images} need replacement.")
    print(f"{'='*60}")

if __name__ == "__main__":
    # Ensure your folder name matches
    check_database_quality("my_database")