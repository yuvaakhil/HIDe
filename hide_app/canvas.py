"""Drawing surface (OpenCV/numpy) with undo/redo."""
import cv2
import numpy as np

from .config import CANVAS, PALETTE


class Canvas:
    def __init__(self):
        self.img = np.full((CANVAS[3] - CANVAS[1], CANVAS[2] - CANVAS[0], 3), 255, np.uint8)
        self.undo_stack, self.redo_stack = [], []
        self.drag = None

    def push(self):
        self.undo_stack = (self.undo_stack + [self.img.copy()])[-30:]
        self.redo_stack.clear()

    def undo(self):
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.img.copy())
        self.img = self.undo_stack.pop()
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.img.copy())
        self.img = self.redo_stack.pop()
        return True

    def clear(self):
        self.push()
        self.img[:] = 255

    def reset(self):
        self.img[:] = 255
        self.undo_stack, self.redo_stack, self.drag = [], [], None

    def local(self, x, y):
        return int(x - CANVAS[0]), int(y - CANVAS[1])

    @staticmethod
    def params(tool, size, color):
        col = PALETTE[color]
        if tool == "eraser":
            return (255, 255, 255), size * 2
        if tool == "pencil":
            return col, max(1, size // 3)
        if tool == "marker":
            return col, int(size * 1.5)
        return col, size

    def begin(self, x, y, tool, size, color):
        self.push()
        p = self.local(x, y)
        self.drag = {"start": p, "last": p, "base": self.img.copy()}
        self.move(x, y, tool, size, color)

    def move(self, x, y, tool, size, color):
        if not self.drag:
            return
        p = self.local(x, y)
        col, th = self.params(tool, size, color)
        if tool in ("brush", "pencil", "marker", "eraser"):
            cv2.line(self.img, self.drag["last"], p, col, th, cv2.LINE_AA)
            self.drag["last"] = p
            return
        self.img = self.drag["base"].copy()
        a, t2 = self.drag["start"], max(2, th // 2)
        if tool == "line":
            cv2.line(self.img, a, p, col, t2, cv2.LINE_AA)
        elif tool == "rect":
            cv2.rectangle(self.img, a, p, col, t2, cv2.LINE_AA)
        elif tool == "ellipse":
            c = ((a[0] + p[0]) // 2, (a[1] + p[1]) // 2)
            cv2.ellipse(self.img, c, (abs(p[0] - a[0]) // 2, abs(p[1] - a[1]) // 2), 0, 0, 360, col, t2, cv2.LINE_AA)

    def end(self):
        self.drag = None
