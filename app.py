# app.py
import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration, WebRtcMode

# --- Load model ---
MODEL_PATH = "digit_model_cnn.h5"  # hoặc digit_model.h5
model = tf.keras.models.load_model(MODEL_PATH)
model.build((None,28,28,1))  # build model trước khi predict

st.title("🔢 Real-time Digit Recognition (CNN)")

# --- Hàm deskew ---
def deskew(image):
    m = cv2.moments(image)
    if abs(m['mu02']) < 1e-2:
        return image
    skew = m['mu11'] / m['mu02']
    M = np.float32([[1, skew, -0.5*28*skew],
                    [0, 1, 0]])
    img = cv2.warpAffine(image, M, (28,28),
                         flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img

# --- Hàm center image ---
def center_image(img28):
    if np.any(img28>0):
        cy, cx = np.array(np.where(img28 > 0)).mean(axis=1)
    else:
        cy, cx = 14,14
    shiftx = np.round(img28.shape[1]/2.0 - cx).astype(int)
    shifty = np.round(img28.shape[0]/2.0 - cy).astype(int)
    M = np.float32([[1,0,shiftx],[0,1,shifty]])
    shifted = cv2.warpAffine(img28, M, (img28.shape[1], img28.shape[0]),
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return shifted

# --- Tiền xử lý frame camera ---
def preprocess_frame(frame):
    """
    Input: frame BGR từ camera
    Output: 28x28 float32 [0,1], chữ số trắng trên nền đen
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.bitwise_not(th)  # invert -> trắng trên nền đen

    contours, _ = cv2.findContours(th.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)==0:
        return np.zeros((28,28,1), dtype=np.float32)

    c = max(contours, key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(c)
    margin = 8
    x0 = max(x - margin//2, 0)
    y0 = max(y - margin//2, 0)
    x1 = min(x + w + margin//2, th.shape[1])
    y1 = min(y + h + margin//2, th.shape[0])
    roi = th[y0:y1, x0:x1]

    # pad to square
    hroi, wroi = roi.shape
    size = max(hroi, wroi)
    square = np.zeros((size, size), dtype=np.uint8)
    x_off = (size - wroi)//2
    y_off = (size - hroi)//2
    square[y_off:y_off+hroi, x_off:x_off+wroi] = roi

    resized = cv2.resize(square, (28,28), interpolation=cv2.INTER_AREA)
    deskewed = deskew(resized)
    centered = center_image(deskewed)
    out = centered.astype(np.float32)/255.0
    out = out.reshape(28,28,1)
    return out

# --- Wrapper predict TensorFlow ---
@tf.function
def predict_fn(x):
    return model(x, training=False)

# --- Transformer real-time cải tiến ---
class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.buffer = []  # trung bình 5 frame gần nhất

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w, _ = img.shape

        # --- ROI trung tâm (50-60% màn hình cho điện thoại) ---
        roi_size = min(h, w) * 3 // 4
        x0 = w//2 - roi_size//2
        y0 = h//2 - roi_size//2
        x1 = x0 + roi_size
        y1 = y0 + roi_size
        roi = img[y0:y1, x0:x1]

        # --- Tiền xử lý ROI ---
        preproc = preprocess_frame(roi)
        x_batch = np.expand_dims(preproc, axis=0)
        preds = predict_fn(x_batch)[0].numpy()

        # --- Trung bình 5 frame ---
        self.buffer.append(preds)
        if len(self.buffer) > 5:
            self.buffer.pop(0)
        avg_preds = np.mean(self.buffer, axis=0)

        # --- Top-3 dự đoán ---
        top3_idx = avg_preds.argsort()[-3:][::-1]
        top3_text = ", ".join([f"{i}:{avg_preds[i]*100:.1f}%" for i in top3_idx])

        # --- Vẽ khung ROI và text ---
        cv2.rectangle(img, (x0,y0), (x1,y1), (0,255,0), 3)  # khung xanh trung tâm
        cv2.putText(img, top3_text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 2)

        # --- Cảnh báo độ tin cậy thấp ---
        if avg_preds[top3_idx[0]] < 0.6:
            cv2.putText(img, "Low confidence!", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 2)

        return img

# --- WebRTC config ---
RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

webrtc_streamer(
    key="digit-recognizer",
    mode=WebRtcMode.SENDRECV,
    video_transformer_factory=VideoTransformer,
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False},
    async_transform=True,
)
