"""Hand sources: real webcam (MediaPipe Hands) or a keyboard/mouse simulator."""
import cv2

from .gestures import HandInfo, describe_hand


class WebcamHands:
    def __init__(self, cam_index=0):
        import mediapipe as mp
        self.mp = mp
        self.hands = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1,
                                              min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise SystemExit("Could not open the webcam. Try --cam 1, or run with --sim.")
        self.frame = None

    def read(self, now, mouse_norm=None):
        ok, frame = self.cap.read()
        if not ok:
            return []
        frame = cv2.flip(frame, 1)                     # mirror, so moving right moves right
        res = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        out = []
        if res.multi_hand_landmarks:
            draw = self.mp.solutions.drawing_utils
            for lm in res.multi_hand_landmarks:
                draw.draw_landmarks(frame, lm, self.mp.solutions.hands.HAND_CONNECTIONS)
                out.append(describe_hand(lm.landmark))  # frame is already mirrored
        self.frame = frame
        return out

    def close(self):
        self.cap.release()


class SimHands:
    """No camera. Free hand: fixed spot moved with W/A/S/D. Mouse hand: follows the mouse.
    Keys: = / - add or remove a hand, M toggles 'only the mouse hand is visible',
    P toggles pinch on the free hand."""
    frame = None

    def __init__(self):
        self.count = 1
        self.mouse_only = False
        self.free = [0.22, 0.5]
        self.pinch = False
        self.mouse_pinch = False   # for two-hand zoom tests

    def read(self, now, mouse_norm=(0.5, 0.5)):
        free = self._hand(self.free, 0.1 if self.pinch else 0.8)
        mouse = self._hand(mouse_norm, 0.1 if self.mouse_pinch else 0.8)
        if self.count <= 0:
            return []
        if self.count == 1:
            return [mouse] if self.mouse_only else [free]
        return [free, mouse]

    @staticmethod
    def _hand(c, ratio):
        return HandInfo(center=tuple(c), tip=(c[0], c[1] - 0.05), knuckle=tuple(c),
                        palm_size=0.18, pinch_ratio=ratio, pose=None)

    def move_free(self, dx, dy):
        self.free = [min(0.95, max(0.05, self.free[0] + dx)), min(0.95, max(0.05, self.free[1] + dy))]

    def close(self):
        pass
