import os
import pickle

import mediapipe as mp
import cv2
import matplotlib.pyplot as plt


model_path = '/Users/student/Documents/ASLRochesterProject/hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# Create a hand landmarker instance with the video mode:
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2 )

DATA_DIR = '/Users/student/Documents/ASLRochesterProject/sign-language-detector-python-master/data'

data = []
labels = []
with HandLandmarker.create_from_options(options) as landmarker:
    # The landmarker is initialized. Use it here.
    # ...
    for dir_ in os.listdir(DATA_DIR):
        for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):
            data_aux = []

            x_ = []
            y_ = []

            #img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path))
            # img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Load the input image from an image file.
            mp_image = mp.Image.create_from_file(os.path.join(DATA_DIR, dir_, img_path))
            
            # Perform hand landmarks detection on the provided single image.
            # The hand landmarker must be created with the image mode.
            hand_landmarker_result = landmarker.detect(mp_image)
            
            if hand_landmarker_result.hand_landmarks:
                # Process each detected hand
                for hand_idx, hand_landmarks in enumerate(hand_landmarker_result.hand_landmarks):
                    # Get hand label (Left or Right)
                    hand_label = hand_landmarker_result.handedness[hand_idx][0].category_name  if hand_landmarker_result.handedness else f"Hand_{hand_idx}"
                    
                    # Extract x, y coordinates for this hand (21 landmarks per hand)
                    for landmark in hand_landmarks:
                        x = landmark.x  # Normalized x coordinate (0-1)
                        y = landmark.y  # Normalized y coordinate (0-1)
                        x_.append(x)
                        y_.append(y)
                        data_aux.append(x)
                        data_aux.append(y)
                        
                data.append(data_aux)
                labels.append(dir_)
                    
                    # Optional: Add hand label to data
                    # data_aux.append(1 if hand_label == "Left" else 0)
            else:
                # No hands detected - you can choose to append zeros or skip
                # For now, append zeros for 21 landmarks * 2 coordinates
                for _ in range(42):  # 21 landmarks * 2 (x,y)
                    data_aux.append(0)



    f = open('/Users/student/Documents/ASLRochesterProject/sign-language-detector-python-master/data.pickle', 'wb')
    pickle.dump({'data': data, 'labels': labels}, f)
    f.close()
