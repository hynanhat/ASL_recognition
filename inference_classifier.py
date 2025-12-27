import pickle
import cv2
import mediapipe as mp
import numpy as np


MODEL_PATH = './model.p'
CONFIDENCE_THRESHOLD = 20  


try:
    print("Đang tải mô hình...")
    model_dict = pickle.load(open(MODEL_PATH, 'rb'))
    model = model_dict['model']
    print("Tải mô hình thành công!")
except FileNotFoundError:
    print(f"LỖI: Không tìm thấy file '{MODEL_PATH}'")
    exit()


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)


sentence = ""       
prev_char = ""      
count_frame = 0     


cap = cv2.VideoCapture(0)

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        mp_drawing.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            x_.append(x)
            y_.append(y)

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            data_aux.append(x - min(x_))
            data_aux.append(y - min(y_))

    
        if len(data_aux) == 42:
            prediction = model.predict([np.asarray(data_aux)])
            predicted_character = prediction[0]
            
            if predicted_character == prev_char:
                count_frame += 1
            else:
                count_frame = 0
            
            prev_char = predicted_character

            if count_frame > CONFIDENCE_THRESHOLD:
                if predicted_character == "space":
                    sentence += " "
                elif predicted_character == "del":
                    sentence = sentence[:-1]
                elif predicted_character == "nothing":
                    pass
                else:
                    sentence += predicted_character
                
                count_frame = 0

            x1 = int(min(x_) * W) - 10
            y1 = int(min(y_) * H) - 10
            x2 = int(max(x_) * W) - 10
            y2 = int(max(y_) * H) - 10

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
        
  
    cv2.rectangle(frame, (0, 0), (W, 60), (245, 117, 16), -1)
    display_text = sentence[-20:] if len(sentence) > 20 else sentence
    cv2.putText(frame, 'Output: ' + display_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Sign Language AI', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()