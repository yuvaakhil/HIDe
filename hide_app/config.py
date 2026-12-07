"""Shared constants. Colours are BGR (OpenCV)."""
W, H = 1280, 720
CANVAS = (190, 70, 1090, 616)          # x0, y0, x1, y1; never moves (no layout shift)
PANEL_W = 180                           # width of each side panel in the full layout

ENTER_MS = 220                          # a higher hand count must persist this long
EXIT_MS = 900                           # a lower hand count must persist this long
PINCH_ON, PINCH_OFF = 0.28, 0.42        # thumb-index distance / palm size (hysteresis)

PAL_W, PAL_H = 306, 134                 # size of the near-hand palette
EXPAND_PX = 10                          # predicted target grows by this on each side
PIN_STILL_S = 0.35                      # hand still this long -> palette pins
UNPIN_DIST = 320                        # hand this far from a pinned palette -> follow again

PALETTE = [(142, 165, 242), (164, 139, 233), (107, 198, 246), (182, 211, 143),
           (224, 184, 143), (122, 112, 40), (143, 78, 107), (68, 42, 31)]
PALETTE_NAMES = ["coral", "rose", "amber", "mint", "sky", "teal", "plum", "ink"]
BG, INK, PANEL, LINE, ACCENT, MUTED = ((252, 248, 244), (68, 42, 31), (255, 255, 255),
                                       (227, 213, 199), (122, 112, 40), (131, 112, 91))

ALL_TOOLS = ["select", "move", "crop", "brush", "pencil", "marker", "eraser",
             "line", "rect", "ellipse", "picker", "text"]
LIVE_TOOLS = {"brush", "pencil", "marker", "eraser", "line", "rect", "ellipse", "picker"}
NEAR_TOOLS = ["brush", "pencil", "eraser", "picker"]
ESSENTIAL = ("brush", "eraser", "color", "size", "undo")

CONDITIONS = ["adaptive", "smart", "static", "manual"]   # keys 1..4

PIN_AFTER_S = 0.6        # palette pins this long after it opens, even if the hand keeps moving
DWELL_S = 0.8            # hold the pointer on a button this long to click it (no pinch needed)
GESTURE_DRAWS = False    # a pinch only clicks buttons; strokes are drawn with the mouse

VOICE_MIN_CONF = 0.8     # minimum Vosk word confidence to accept a command (0–1)
