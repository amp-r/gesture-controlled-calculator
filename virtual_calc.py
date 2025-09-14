import cv2
import mediapipe as mp
import time
import math

# -----------------------
# Utility: count fingers
# -----------------------
def count_fingers(hand_landmarks, handedness_str):
    # landmarks: list of 21 landmarks with .x, .y
    tips_ids = [4, 8, 12, 16, 20]
    count = 0
    lm = hand_landmarks.landmark

    # Thumb logic (depends on hand side). This function assumes the image is NOT mirrored.
    # For Right hand: thumb extended if tip.x < ip.x
    # For Left  hand: thumb extended if tip.x > ip.x
    if handedness_str == "Right":
        if lm[4].x < lm[3].x:
            count += 1
    else:  # Left
        if lm[4].x > lm[3].x:
            count += 1

    # Other four fingers: tip y < pip y (tip is above pip in image)
    finger_tips = [8, 12, 16, 20]
    for tip in finger_tips:
        if lm[tip].y < lm[tip - 2].y:
            count += 1

    return count

# -----------------------
# Gesture calculator
# -----------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(max_num_hands=2,
                                min_detection_confidence=0.6,
                                min_tracking_confidence=0.6)

# Operation mapping (right-hand counts)
op_map = {
    2: '+',
    3: '-',
    5: '*',
    1: '/'
}

# Stage machine states
ST_NUM1 = "NUM1"
ST_OP   = "OPERATION"
ST_NUM2 = "NUM2"
ST_RES  = "RESULT"

state = ST_NUM1
num1 = None
num2 = None
op = None
result = None

# Debounce / stability timers
stable_start = None
stable_value = None
STABLE_TIME = 1.0  # seconds required to confirm gesture

# For clear/equals detection require short hold
clear_start = None
equals_start = None
CLEAR_HOLD = 0.8
EQUALS_HOLD = 0.8

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

font = cv2.FONT_HERSHEY_SIMPLEX

def form_number(left_count, right_count):
    # If a hand is missing we treat it as 0
    l = 0 if left_count is None else left_count
    r = 0 if right_count is None else right_count
    return l * 10 + r

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img = frame.copy()
        h, w, _ = img.shape
        # Note: we do NOT mirror the frame; MediaPipe handedness logic is used as-is.
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands_detector.process(rgb)

        left_count = None
        right_count = None

        if res.multi_hand_landmarks and res.multi_handedness:
            # multi_handedness and multi_hand_landmarks align by index
            for hand_h, hand_land in zip(res.multi_handedness, res.multi_hand_landmarks):
                label = hand_h.classification[0].label  # 'Left' or 'Right'
                cnt = count_fingers(hand_land, label)
                if label == "Left":
                    left_count = cnt
                else:
                    right_count = cnt

                # Draw landmarks
                mp_drawing.draw_landmarks(img, hand_land, mp_hands.HAND_CONNECTIONS)

        # Overlay info box
        cv2.rectangle(img, (0, 0), (w, 120), (10, 10, 10), -1)
        cv2.putText(img, f"Stage: {state}", (10, 25), font, 0.9, (255, 255, 255), 2)
        cv2.putText(img, f"Left hand fingers: {left_count if left_count is not None else '-'}", (10, 55), font, 0.7, (200,200,200), 2)
        cv2.putText(img, f"Right hand fingers: {right_count if right_count is not None else '-'}", (10, 80), font, 0.7, (200,200,200), 2)

        # Number seen (two-hand)
        curr_number = form_number(left_count, right_count)
        cv2.putText(img, f"Detected number (L*10+R): {curr_number}", (10, 105), font, 0.7, (180,180,255), 2)

        # Detect clear (both fists)
        if left_count == 0 and right_count == 0:
            if clear_start is None:
                clear_start = time.time()
            elif time.time() - clear_start > CLEAR_HOLD:
                # Clear everything
                state = ST_NUM1
                num1 = num2 = op = result = None
                stable_start = stable_value = None
                clear_start = None
        else:
            clear_start = None

        # Detect equals (both open hands - >=5 each)
        if (left_count is not None and right_count is not None and left_count >= 5 and right_count >= 5):
            if equals_start is None:
                equals_start = time.time()
            elif time.time() - equals_start > EQUALS_HOLD:
                # If we have num1, op, num2 -> compute
                if num1 is not None and op is not None and num2 is not None:
                    try:
                        if op == '/' and num2 == 0:
                            result = "Err(Div0)"
                        else:
                            result = eval(f"{num1}{op}{num2}")
                    except Exception as e:
                        result = "Err"
                    state = ST_RES
                equals_start = None
        else:
            equals_start = None

        # State logic with stability: require stable detection for STABLE_TIME
        # We'll use the tuple (left_count,right_count,right_count_for_op) depending on state
        detected = None
        if state == ST_NUM1 or state == ST_NUM2:
            # The detection source is the two-hand number
            detected = ("NUM", left_count, right_count)
        elif state == ST_OP:
            # Operation depends on right hand count only
            detected = ("OP", right_count)
        elif state == ST_RES:
            detected = ("RES", None)

        # Check stability
        now = time.time()
        if detected != stable_value:
            stable_value = detected
            stable_start = now
        else:
            # same as last inspected detection
            if stable_start is None:
                stable_start = now

        elapsed = (now - stable_start) if stable_start is not None else 0.0

        # Accept detection if stable long enough
        if elapsed >= STABLE_TIME:
            if state == ST_NUM1:
                # require at least one hand visible to record a number
                if left_count is not None or right_count is not None:
                    num1 = form_number(left_count, right_count)
                    state = ST_OP
                    stable_start = None
                    stable_value = None
            elif state == ST_OP:
                if right_count in op_map:
                    op = op_map[right_count]
                    state = ST_NUM2
                    stable_start = None
                    stable_value = None
            elif state == ST_NUM2:
                if left_count is not None or right_count is not None:
                    num2 = form_number(left_count, right_count)
                    state = ST_RES  # Wait for equals gesture to compute (or auto compute if you prefer)
                    stable_start = None
                    stable_value = None
            # ST_RES handled above by equals detection

        # Draw current expression/result top-right
        expr_text = f"{num1 if num1 is not None else '_'} {op if op is not None else '_'} {num2 if num2 is not None else '_'}"
        cv2.putText(img, expr_text, (w - 10 - 400, 35), font, 0.9, (0, 230, 180), 2)

        if state == ST_RES:
            res_str = f"Result: {result if result is not None else '_'}"
            cv2.putText(img, res_str, (w - 10 - 400, 70), font, 1.0, (0, 255, 0), 2)
            cv2.putText(img, "Show fists to CLEAR", (w - 10 - 400, 100), font, 0.6, (255, 180, 180), 1)

        # Helpful hints
        cv2.putText(img, "Hints: Right-hand ops -> 2:+ 3:- 5:* 1:/ | Both open = equals | Both fists = clear", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        cv2.imshow("Air Gesture Calculator (Real-time)", img)
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()
