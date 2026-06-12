import pickle
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time
import numpy as np
import threading
from queue import Queue

model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']
labels_dict = {0: 'Person', 1: 'Cat', 2: 'Car'}

####Visualization####
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    # Loop through the detected hands to visualize.
    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        # Draw the hand landmarks.
        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())

        # Get the top left corner of the detected hand's bounding box.
        height, width, _ = annotated_image.shape
        x_coordinates = [landmark.x for landmark in hand_landmarks]
        y_coordinates = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        # Draw handedness (left or right hand) on the image.
        cv2.putText(annotated_image, f"{handedness[0].category_name}",
                    (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                    FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

    return annotated_image
####End Visualization####

model_path = '/Users/student/Documents/ASLRochesterProject/hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
# Queue to pass frames from callback to main thread
frame_queue = Queue(maxsize=2)

def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    """Callback function that runs in a separate thread"""
    
    data_aux = []
    x_ = []
    y_ = []
    
    try:
        
        # Get the frame from the output_image
        frame = output_image.numpy_view().copy()
        
        # Process the frame with hand landmarks
        if result.hand_landmarks:
            annotated_image = draw_landmarks_on_image(frame, result)
            # Convert RGB to BGR for OpenCV display
            display_frame = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
        else:
            display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Loop through the detected hands to visualize.
        hand_landmarks_list = result.hand_landmarks
        handedness_list = result.handedness

        for idx in range(len(hand_landmarks_list)):
            hand_landmarks = hand_landmarks_list[idx]
            
            # 1. Clear coordinates for EVERY hand iteration to avoid bleeding data 
            # between multiple hands or compounding frames.
            x_ = []
            y_ = []
            data_aux = []

            # 2. FIX: Iterate through hand_landmarks directly (no .landmark attribute)
            for landmark in hand_landmarks:
                x_.append(landmark.x)
                y_.append(landmark.y)
            
            # 3. FIX: Build your normalized data array using the same direct access
            for landmark in hand_landmarks:
                data_aux.append(landmark.x - min(x_))
                data_aux.append(landmark.y - min(y_))

            # Make sure data_aux matches the exact length your model expects (usually 42 features)
            prediction = model.predict([np.asarray(data_aux)])
            predicted_character = labels_dict[int(prediction[0])]
          
            cv2.putText(display_frame, predicted_character, (10, 80 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3,
                        cv2.LINE_AA)
            
                    
        # for i in range(len(result.hand_landmarks)):
        #         x = result.hand_landmarks[i][0].x
        #         y = result.hand_landmarks[i][0].y
        #         data_aux.append(x - min(x_))
        #         data_aux.append(y - min(y_))
        
        # Put the frame in the queue (non-blocking, drop if full to avoid lag)
        if frame_queue.qsize() < 2:
            frame_queue.put_nowait(display_frame)
            
    except Exception as e:
        print(f"Error in callback: {e}")

options = HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2 ,
    result_callback=print_result )

with HandLandmarker.create_from_options(options) as landmarker:
    # Open the default camera
    cam = cv2.VideoCapture(0)
    
    if not cam.isOpened():
        print("Error: Could not open camera")
        exit()

    # Get the default frame width and height
    frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # For timestamp tracking
    timer_start = time.perf_counter() * 1000
    frame_count = 0
    
    # For FPS calculation
    fps_start_time = time.time()
    fps_display = "FPS: --"

    print("Starting hand tracking. Press 'q' to quit.")
    
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Error: Failed to grab frame")
            break
        
        frame_count += 1
        
        # Convert frame to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Calculate timestamp for this frame
        current_time = int(time.perf_counter() * 1000 - timer_start)
        
        # Send frame to MediaPipe for async processing
        landmarker.detect_async(mp_image, current_time)
        
        # Check if we have a processed frame from the callback
        try:
            # Try to get frame from queue (non-blocking)
            display_frame = frame_queue.get_nowait()
            # Update FPS display on frame
            current_fps_time = time.time()
            if current_fps_time - fps_start_time >= 1.0:
                fps = frame_count / (current_fps_time - fps_start_time)
                fps_display = f"FPS: {fps:.1f}"
                frame_count = 0
                fps_start_time = current_fps_time
            
            # Add FPS text to frame
            cv2.putText(display_frame, fps_display, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Camera', display_frame)
            
        except:
            # If no frame in queue, just show the original frame
            cv2.imshow('Camera', frame)
        
        # Press 'q' to exit the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release the capture and destroy windows
    cam.release()
    cv2.destroyAllWindows()