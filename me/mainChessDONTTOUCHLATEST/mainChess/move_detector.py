"""Chess Buddy: board setup, capture, move detection, tests, and lessons.

Commands:
    python move_detector.py [watch options]       Watch and detect chess moves
    python move_detector.py setup PHOTO           Find board corners and save setup images
    python move_detector.py capture [SOURCE]      Save a camera frame
    python move_detector.py test PHOTO            Run the synthetic move-detector tests
    python move_detector.py lessons [TARGET]      Print lessons; --html also writes HTML

Watch-window keys:
    S = start watching       R = accept the current position as the reference
    C = recalibrate corners  U = undo the last move
    D = toggle debug scores  Q or ESC = quit

Needs: pip install opencv-python numpy chess
"""

import argparse
import html
import json
import sys
import textwrap
import time
import webbrowser
from pathlib import Path

import chess
import cv2
import numpy as np

CAMERA_SOURCE = "http://192.168.1.7:8080/video"
CAPTURE_CAMERA_SOURCE = "http://192.168.1.7:8080/video"

BOARD_SIZE = 800
SQUARE = BOARD_SIZE // 8
FILES = "abcdefgh"

CORNER_NAMES = ["a1", "h1", "h8", "a8"]
MARGIN = int(SQUARE * 0.2)          # only the middle 60% of each square is compared
ALL_SQUARES = [f"{f}{r}" for f in FILES for r in range(1, 9)]


# ---------- board setup ----------

def order_corners(points):
    """Order points as a1, h1, h8, a8 (White at the bottom)."""
    pts = np.array(points, dtype=np.float32)
    sums = pts.sum(axis=1)
    differences = np.diff(pts, axis=1).ravel()
    top_left = pts[np.argmin(sums)]
    bottom_right = pts[np.argmax(sums)]
    top_right = pts[np.argmin(differences)]
    bottom_left = pts[np.argmax(differences)]
    return np.array([bottom_left, bottom_right, top_right, top_left], dtype=np.float32)


def find_corners_auto(img):
    """Detect the checkerboard's inner corners and extrapolate the playing area."""
    h, w = img.shape[:2]
    scale = 1400 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    found, inner = cv2.findChessboardCornersSB(
        gray, (7, 7), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        found, inner = cv2.findChessboardCorners(
            gray, (7, 7),
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None

    inner = inner.reshape(-1, 2) / scale
    ideal = np.array([(col, row) for row in range(1, 8) for col in range(1, 8)],
                     dtype=np.float32)
    matrix, _ = cv2.findHomography(ideal, inner)
    if matrix is None:
        return None
    outer = np.array([[[0, 0], [8, 0], [8, 8], [0, 8]]], dtype=np.float32)
    return order_corners(cv2.perspectiveTransform(outer, matrix)[0])


def click_corners(img):
    """Select a1, h1, h8, and a8 on an image; return None if cancelled."""
    h, w = img.shape[:2]
    scale = min(1000 / w, 800 / h, 1.0)
    shown = cv2.resize(img, None, fx=scale, fy=scale)
    clicks = []

    def redraw():
        canvas = shown.copy()
        for i, (x, y) in enumerate(clicks):
            cv2.circle(canvas, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(canvas, CORNER_NAMES[i], (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        prompt = (f"Click {CORNER_NAMES[len(clicks)]}" if len(clicks) < 4
                  else "ENTER = accept, R = redo, ESC = cancel")
        cv2.putText(canvas, prompt, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 200, 255), 2)
        cv2.imshow("Calibrate board corners", canvas)

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))
            redraw()

    cv2.namedWindow("Calibrate board corners")
    cv2.setMouseCallback("Calibrate board corners", on_mouse)
    redraw()
    cancelled = False
    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("r"), ord("R")):
            clicks.clear()
            redraw()
        elif key in (10, 13) and len(clicks) == 4:
            break
        elif key == 27:
            cancelled = True
            break
    cv2.destroyWindow("Calibrate board corners")
    if cancelled:
        return None
    return np.array(clicks, dtype=np.float32) / scale


def flatten_board(img, corners):
    """Warp the camera image to an 800-by-800 top-down board."""
    target = np.array([[0, BOARD_SIZE - 1], [BOARD_SIZE - 1, BOARD_SIZE - 1],
                       [BOARD_SIZE - 1, 0], [0, 0]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.array(corners, dtype=np.float32), target)
    return cv2.warpPerspective(img, matrix, (BOARD_SIZE, BOARD_SIZE))


def square_name(col, row):
    return f"{FILES[col]}{8 - row}"


def cut_squares(flat):
    return {
        square_name(col, row): flat[row * SQUARE:(row + 1) * SQUARE,
                                   col * SQUARE:(col + 1) * SQUARE]
        for row in range(8) for col in range(8)
    }


def draw_grid(flat):
    out = flat.copy()
    for i in range(9):
        cv2.line(out, (i * SQUARE, 0), (i * SQUARE, BOARD_SIZE), (0, 0, 255), 1)
        cv2.line(out, (0, i * SQUARE), (BOARD_SIZE, i * SQUARE), (0, 0, 255), 1)
    for row in range(8):
        for col in range(8):
            cv2.putText(out, square_name(col, row),
                        (col * SQUARE + 6, row * SQUARE + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out


def orientation_looks_right(squares):
    a1 = cv2.cvtColor(squares["a1"], cv2.COLOR_BGR2GRAY).mean()
    b1 = cv2.cvtColor(squares["b1"], cv2.COLOR_BGR2GRAY).mean()
    return a1 < b1


# ---------- small helpers ----------

def square_cell(name):
    """Pixel box (y0, y1, x0, x1) of the middle part of a square on the flat board."""
    col = FILES.index(name[0])
    row = 8 - int(name[1])
    return (row * SQUARE + MARGIN, (row + 1) * SQUARE - MARGIN,
            col * SQUARE + MARGIN, (col + 1) * SQUARE - MARGIN)


def small_gray(flat):
    """A small, blurry grey copy of the board. Used only to tell if something is moving.
    Its brightness is evened out, so the camera's auto-exposure does not look like movement."""
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    return gray * (128.0 / max(float(gray.mean()), 1.0))      # cancels brightness flicker from the camera


def match_light(ref, cur):
    """Match the brightness of the new picture to the old one, so a lamp or auto-exposure
    change is not mistaken for a move. Uses the middle value of each colour."""
    out = cur.astype(np.float32)
    for c in range(3):
        m = np.median(out[:, :, c])
        if m > 1:
            out[:, :, c] *= np.clip(np.median(ref[:, :, c]) / m, 0.7, 1.3)
    return np.clip(out, 0, 255)


def expected_squares(board, move):
    """Which squares should look different after this move?"""
    squares = {move.from_square, move.to_square}
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            squares |= {chess.square(7, rank), chess.square(5, rank)}     # king side rook
        else:
            squares |= {chess.square(0, rank), chess.square(3, rank)}     # queen side rook
    if board.is_en_passant(move):
        squares.add(chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square)))
    return {chess.square_name(s) for s in squares}


def match_move(board, scores):
    """Pick the legal move that best fits the changed squares.
    Returns (move, cost, margin) or None if nothing fits well enough.
    cost   = how badly the best move fits (0 is perfect)
    margin = how much better it is than the next best move"""
    ranked = []
    for move in board.legal_moves:
        if move.promotion and move.promotion != chess.QUEEN:
            continue                                  # promotions look the same, so only try the queen
        expected = expected_squares(board, move)
        cost = 0.0
        for name in ALL_SQUARES:
            v = scores[name]
            if name in expected:
                cost += 1.0 if v < 0.5 else (0.4 if v < 1.0 else 0.0)    # a square that should change, but did not
            elif v >= 1.0:
                cost += 1.0                                              # a square that changed, but should not have
        ranked.append((cost, move))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0])
    best_cost, best_move = ranked[0]
    margin = (ranked[1][0] - best_cost) if len(ranked) > 1 else 9.0
    if best_cost <= 0.85 and margin >= 0.5:
        return best_move, best_cost, margin
    return None


# ---------- the tracker ----------

class MoveTracker:
    """Keeps the game board and the 'last accepted picture', and looks for the next move."""

    def __init__(self, still_seconds=1.0, motion_limit=2.0, color_limit=14.0, edge_limit=0.05, max_changed=5):
        self.still_seconds = still_seconds     # how long the board must be still before I look
        self.motion_limit = motion_limit       # bigger number = ignores more movement
        self.color_limit = color_limit         # smaller number = more sensitive to colour changes
        self.edge_limit = edge_limit           # smaller number = more sensitive to new shapes
        self.max_changed = max_changed         # more changed squares than this means a hand, not a move
        self.board = chess.Board()
        self.ref = None
        self.history = []
        self.scores = {}
        self.status = "Press S when the pieces are set up"
        self.prev_gray = None
        self.still_since = None
        self.evaluated = True

    # --- picture bookkeeping
    @staticmethod
    def _prepare(flat):
        blur = cv2.GaussianBlur(flat, (7, 7), 0)
        edges = cv2.Canny(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY), 40, 120)
        return blur, edges

    def _reset_motion(self):
        self.prev_gray, self.still_since, self.evaluated = None, None, True
        self.scores = {}

    def start(self, flat, board=None):
        self.board = board or chess.Board()
        self.history = []
        self.ref = self._prepare(flat)
        self._reset_motion()
        self.status = "Watching"

    def resync(self, flat):
        self.ref = self._prepare(flat)
        self._reset_motion()
        self.status = "Re-synced: I accept the board as it looks now"

    def undo(self):
        if not self.history:
            return False
        self.board.pop()
        self.ref = self.history.pop()
        self._reset_motion()
        self.status = "Undid the last move"
        return True

    # --- the main step: call once for every camera picture
    def update(self, flat, now):
        if self.ref is None:
            return None
        gray = small_gray(flat)
        if self.prev_gray is None:
            self.prev_gray, self.still_since, self.evaluated = gray, now, False
            return None
        motion = float(np.abs(gray - self.prev_gray).mean())
        self.prev_gray = gray

        if motion > self.motion_limit:                    # something is moving (a hand, probably)
            self.still_since, self.evaluated = None, False
            self.status = "Movement seen, waiting for the board to be still"
            return None
        if self.still_since is None:
            self.still_since = now
        if self.evaluated or now - self.still_since < self.still_seconds:
            return None

        self.evaluated = True                             # look only once for each quiet moment
        return self._evaluate(flat)

    def _score_squares(self, flat):
        blur, edges = self._prepare(flat)
        ref_blur, ref_edges = self.ref
        cur = match_light(ref_blur, blur)
        diff = np.abs(ref_blur.astype(np.float32) - cur).mean(axis=2)
        scores = {}
        for name in ALL_SQUARES:
            y0, y1, x0, x1 = square_cell(name)
            color_change = diff[y0:y1, x0:x1].mean()
            edge_change = abs(edges[y0:y1, x0:x1].mean() / 255.0 - ref_edges[y0:y1, x0:x1].mean() / 255.0)
            scores[name] = max(color_change / self.color_limit, edge_change / self.edge_limit)
        return scores, (blur, edges)

    def _evaluate(self, flat):
        self.scores, new_ref = self._score_squares(flat)
        changed = [n for n in ALL_SQUARES if self.scores[n] >= 1.0]

        if not changed:
            self.ref = new_ref                            # nothing moved; soak up slow light changes
            self.status = "Watching (no change)"
            return {"type": "nothing"}
        if len(changed) > self.max_changed:
            self.status = f"Too many squares changed ({len(changed)}): a hand on the board?"
            return {"type": "hand", "changed": changed}

        found = match_move(self.board, self.scores)
        if found is None:
            self.status = "Changes seen on " + ", ".join(changed) + " but no legal move fits"
            return {"type": "unclear", "changed": changed}

        move, cost, margin = found
        number, side = self.board.fullmove_number, ("White" if self.board.turn == chess.WHITE else "Black")
        san = self.board.san(move)
        self.history.append(self.ref)
        self.board.push(move)
        self.ref = new_ref
        self.status = f"Move detected: {san}"
        return {"type": "move", "move": move, "san": san, "uci": move.uci(), "number": number,
                "side": side, "changed": changed, "cost": cost, "margin": margin}


# ---------- camera, corners, window ----------

def normalize_source(src):
    """Clean up camera source strings (auto-adds http:// or /video if omitted)."""
    if isinstance(src, int):
        return src
    src = str(src).strip()
    if src.isdigit():
        return int(src)
    if not (src.startswith("http://") or src.startswith("https://") or src.startswith("rtsp://")):
        if ":" in src or src.replace(".", "").isdigit():
            src = "http://" + src
    if src.startswith("http://") or src.startswith("https://"):
        if not (src.endswith("/video") or src.endswith("/video.mjpg") or src.endswith("/videofeed")):
            src = src.rstrip("/") + "/video"
    return src


def open_source(text):
    source = normalize_source(text)
    is_file = not (isinstance(source, int) or (isinstance(source, str) and (source.isdigit() or source.lower().startswith(("http://", "https://", "rtsp://")))))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"I could not open '{source}'.\n"
                         "For IP Webcam: check the Wi-Fi, the address, and that the server is started.")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)       # keep the delay small for live cameras
    return cap, is_file


def load_corners(path, frame_shape):
    """Load corners.json and fit it to the size of the live picture."""
    with open(path) as f:
        data = json.load(f)
    corners = np.array([data[n] for n in CORNER_NAMES], dtype=np.float32)
    h, w = frame_shape[:2]
    size = data.get("image_size")
    if size:
        sw, sh = size
        corners *= np.array([w / sw, h / sh], dtype=np.float32)
    else:
        # Check if coordinates exceed the live frame dimensions
        max_x = corners[:, 0].max()
        max_y = corners[:, 1].max()
        if max_x > w or max_y > h:
            print(f"Warning: corners coordinates ({max_x:.0f}x{max_y:.0f}) exceed camera frame ({w}x{h}). Auto-scaling from 3456x4608...")
            corners *= np.array([w / 3456.0, h / 4608.0], dtype=np.float32)
        else:
            print("Note: corners.json does not say which picture size it came from. Assuming 1:1.")
    return corners


def save_corners(path, corners, frame_shape):
    h, w = frame_shape[:2]
    data = {name: [float(x), float(y)]
            for name, (x, y) in zip(CORNER_NAMES, corners)}
    data["image_size"] = [w, h]
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as corner_file:
        json.dump(data, corner_file, indent=2)


def recalibrate_corners(frame, corner_path, tracker):
    """Pause on the current frame and replace the saved board geometry."""
    print("Click the board corners in order: a1, h1, h8, a8. Press ESC to cancel.")
    corners = click_corners(frame)
    if corners is None:
        print("Corner recalibration cancelled.")
        return None

    h, w = frame.shape[:2]
    if (not np.isfinite(corners).all()
            or np.any(corners[:, 0] < 0) or np.any(corners[:, 0] >= w)
            or np.any(corners[:, 1] < 0) or np.any(corners[:, 1] >= h)
            or not cv2.isContourConvex(corners.astype(np.float32))
            or abs(cv2.contourArea(corners.astype(np.float32))) < 100):
        print("Invalid corner selection; the saved calibration was not changed.")
        return None

    save_corners(corner_path, corners, frame.shape)
    flat = flatten_board(frame, corners)
    if tracker.ref is not None:
        tracker.resync(flat)
    else:
        tracker.status = "Corners recalibrated; press S to start watching"
    print(f"Board corners recalibrated and saved to {corner_path}.")
    return corners


def draw_view(frame, flat, tracker, corners, show_debug, banner):
    panel_h = 560
    scale = panel_h / max(frame.shape[0], 1)
    cam_w = int(frame.shape[1] * scale)
    cam_view = cv2.resize(frame, (cam_w, panel_h))

    # Draw green outline and corner points on camera view
    scaled_corners = corners * scale
    pts = scaled_corners.astype(np.int32)
    for i in range(4):
        p1 = tuple(pts[i])
        p2 = tuple(pts[(i + 1) % 4])
        cv2.line(cam_view, p1, p2, (0, 255, 0), 2)
    for name, pt in zip(CORNER_NAMES, pts):
        cv2.circle(cam_view, tuple(pt), 6, (0, 0, 255), -1)
        cv2.putText(cam_view, name, (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Subtitle for camera view
    cv2.rectangle(cam_view, (0, panel_h - 30), (cam_w, panel_h), (25, 25, 25), -1)
    cv2.putText(cam_view, "LIVE CAMERA FEED", (10, panel_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    # Right panel: Warped top-down board with change indicators
    board_view = cv2.resize(flat, (panel_h, panel_h))
    cell = panel_h // 8
    overlay = board_view.copy()
    for name, value in tracker.scores.items():
        col, row = FILES.index(name[0]), 8 - int(name[1])
        x, y = col * cell, row * cell
        if value >= 1.0:
            cv2.rectangle(overlay, (x, y), (x + cell, y + cell), (0, 200, 0), -1)
        elif show_debug and value >= 0.5:
            cv2.rectangle(overlay, (x, y), (x + cell, y + cell), (0, 200, 220), -1)
        if show_debug:
            cv2.putText(board_view, f"{value:.1f}", (x + 4, y + cell - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    board_view = cv2.addWeighted(overlay, 0.35, board_view, 0.65, 0)

    # Subtitle for warped board
    cv2.rectangle(board_view, (0, panel_h - 30), (panel_h, panel_h), (25, 25, 25), -1)
    cv2.putText(board_view, "WARPED 8x8 BOARD", (10, panel_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    # Combine side-by-side
    combined_panels = np.hstack([cam_view, board_view])

    # Top banner bar
    banner_bar = np.full((55, combined_panels.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(banner_bar, banner[:80], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(banner_bar, "S start  |  R re-sync  |  C calibrate  |  U undo  |  D debug  |  Q quit", (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    return np.vstack([banner_bar, combined_panels])


def say(event):
    """Print what happened in the terminal."""
    if event["type"] == "move":
        dots = "." if event["side"] == "White" else "..."
        print(f"{event['number']}{dots} {event['san']:<6} ({event['side']}, {event['uci']})   "
              f"changed: {', '.join(event['changed'])}")
    elif event["type"] == "hand":
        print("   ... a hand or something else is on the board, waiting")
    elif event["type"] == "unclear":
        print(f"   ... I saw changes on {', '.join(event['changed'])} but no legal move fits. "
              "Fix the pieces or press R.")


def watch_main(argv=None):
    parser = argparse.ArgumentParser(description="Watch the board and detect the chess moves.")
    parser.add_argument("--source", default=CAMERA_SOURCE,
                        help=f"phone address, webcam number, or video file (default: {CAMERA_SOURCE})")
    parser.add_argument("--corners", default="setup_output/corners.json", help="the corners.json made by board_setup.py")
    parser.add_argument("--still", type=float, default=1.0, help="seconds the board must be still (default 1.0)")
    parser.add_argument("--motion", type=float, default=2.0, help="movement limit (bigger = ignores more movement)")
    parser.add_argument("--color", type=float, default=14.0, help="colour change limit (smaller = more sensitive)")
    parser.add_argument("--edge", type=float, default=0.05, help="shape change limit (smaller = more sensitive)")
    parser.add_argument("--fen", default=None, help="start from this position instead of the normal start")
    parser.add_argument("--debug", action="store_true", help="show the score of every square")
    args = parser.parse_args(argv)

    print(f"Connecting to camera: {args.source}")
    cap, is_file = open_source(args.source)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("The camera did not send a picture.")
    h, w = frame.shape[:2]
    print(f"Camera stream resolution: {w} x {h}")
    corners = load_corners(args.corners, frame.shape)

    tracker = MoveTracker(args.still, args.motion, args.color, args.edge)
    start_board = chess.Board(args.fen) if args.fen else None
    show_debug = args.debug
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_number = 0
    window_name = "Chess Buddy: move detector"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    if is_file:                                   # a video file starts by itself
        tracker.start(flatten_board(frame, corners), start_board)
        print("Video mode: starting from the starting position at the first frame.")
    else:
        print("Set up the pieces, then press S in the window.")

    while True:
        flat = flatten_board(frame, corners)
        now = (frame_number / fps) if is_file else time.monotonic()
        event = tracker.update(flat, now)
        if event:
            say(event)
        view = draw_view(frame, flat, tracker, corners, show_debug, tracker.status)
        cv2.imshow(window_name, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("s"), ord("S")):
            tracker.start(flat, start_board)
            print("Started. Waiting for the first move.")
        elif key in (ord("r"), ord("R")):
            tracker.resync(flat)
            print("Re-synced.")
        elif key in (ord("c"), ord("C")):
            updated_corners = recalibrate_corners(frame, args.corners, tracker)
            if updated_corners is not None:
                corners = updated_corners
        elif key in (ord("u"), ord("U")):
            print("Undid the last move." if tracker.undo() else "Nothing to undo.")
        elif key in (ord("d"), ord("D")):
            show_debug = not show_debug

        ok, frame = cap.read()
        if not ok:
            if is_file:
                break
            print("The camera stopped sending pictures.")
            break
        frame_number += 1

    cap.release()
    cv2.destroyAllWindows()
    moves = tracker.board.move_stack
    if moves:
        print("\nGame so far:", chess.Board().variation_san(moves))


def setup_main(argv):
    parser = argparse.ArgumentParser(
        description="Find board corners, flatten the board, and save square images.")
    parser.add_argument("photo", help="photo of the empty board (White at the bottom)")
    parser.add_argument("--click", action="store_true", help="click the corners manually")
    parser.add_argument("--out", default="setup_output",
                        help="output folder (default: setup_output)")
    args = parser.parse_args(argv)

    img = cv2.imread(args.photo)
    if img is None:
        raise SystemExit(f"I could not open '{args.photo}'.")

    corners = None if args.click else find_corners_auto(img)
    if not args.click:
        print("Automatic corner search:",
              "worked" if corners is not None else "did not work, switching to clicking")
    if corners is None:
        corners = click_corners(img)
    if corners is None:
        raise SystemExit("Corner selection cancelled.")

    out = Path(args.out)
    (out / "squares").mkdir(parents=True, exist_ok=True)
    save_corners(out / "corners.json", corners, img.shape)
    flat = flatten_board(img, corners)
    squares = cut_squares(flat)
    cv2.imwrite(str(out / "flat_board.png"), flat)
    cv2.imwrite(str(out / "grid_check.png"), draw_grid(flat))
    for name, crop in squares.items():
        cv2.imwrite(str(out / "squares" / f"{name}.png"), crop)

    marked = img.copy()
    for name, (x, y) in zip(CORNER_NAMES, corners):
        cv2.circle(marked, (int(x), int(y)), 25, (0, 0, 255), -1)
        cv2.putText(marked, name, (int(x) + 30, int(y) - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 6)
    cv2.imwrite(str(out / "corners_marked.jpg"), marked)

    print(f"Saved results in: {out.resolve()}")
    print("  corners.json, flat_board.png, grid_check.png, corners_marked.jpg, squares/a1.png ... h8.png")
    if not orientation_looks_right(squares):
        print("WARNING: a1 should be a dark square. The board may be turned around.")
        print("         Check that White is at the bottom, or use --click and click a1 first.")


def capture_main(argv):
    parser = argparse.ArgumentParser(description="Save one picture from a camera or stream.")
    parser.add_argument("source", nargs="?", default=CAPTURE_CAMERA_SOURCE,
                        help=f"web address, webcam number, or video file (default: {CAPTURE_CAMERA_SOURCE})")
    parser.add_argument("--out", default="empty_board.jpg",
                        help="image file to save (default: empty_board.jpg)")
    args = parser.parse_args(argv)

    print(f"Connecting to camera: {args.source}")
    cap, _ = open_source(args.source)
    print("Press SPACE to save the picture, ESC to quit.")
    cv2.namedWindow("grab_frame", cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("The camera stopped sending pictures.")
            h, w = frame.shape[:2]
            scale = min(900 / w, 700 / h, 1.0)
            shown = cv2.resize(frame, None, fx=scale, fy=scale)
            cv2.putText(shown, "SPACE = save   ESC = quit", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.imshow("grab_frame", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                if not cv2.imwrite(args.out, frame):
                    raise SystemExit(f"Could not save '{args.out}'.")
                print(f"Saved {args.out}  (picture size: {w} x {h})")
                break
            if key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


# ---------- chess lesson reader ----------

def find_lesson_files(target):
    path = Path(target)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("*.json"))
    raise SystemExit(f"I could not find '{target}'. Check the folder or file name.")


def load_lesson(path):
    with path.open(encoding="utf-8") as lesson_file:
        return json.load(lesson_file)


def move_label(move):
    dots = "." if move["color"] == "white" else "..."
    return f"{move['number']}{dots} {move['san']}"


def notes_for(move):
    notes = []
    if move.get("capture"):
        notes.append("capture")
    if move.get("castling"):
        notes.append("castling")
    return notes


def who_label(move):
    return "You" if move["player"] == "child" else "Program"


def print_lesson(lesson):
    title = f"{lesson['name']}  (you play {lesson['child_plays'].title()})"
    line = "=" * max(len(title), 40)
    print(f"\n{line}\n{title}\n{line}")
    print(textwrap.fill(lesson["intro"], 70))
    print()
    print(f"{'Move':<10}{'Who':<9}{'What it means'}")
    print("-" * 70)
    for move in lesson["moves"]:
        sentence = move["sentence"]
        notes = notes_for(move)
        if notes:
            sentence += "  [" + ", ".join(notes) + "]"
        wrapped = textwrap.wrap(sentence, 50) or [""]
        print(f"{move_label(move):<10}{who_label(move):<9}{wrapped[0]}")
        for extra in wrapped[1:]:
            print(f"{'':<19}{extra}")
    print("-" * 70)
    print(textwrap.fill(lesson["finish"], 70))
    total_you = sum(1 for move in lesson["moves"] if move["player"] == "child")
    print(f"({len(lesson['moves'])} moves in total, {total_you} of them are yours)")


LESSON_CSS = """
:root { --bg:#f6f7f9; --card:#ffffff; --text:#1f2430; --muted:#5f6675; --line:#e3e6ec;
        --you:#e8f1fb; --accent:#2f5d8a; --tag:#fff1db; --tagtext:#8a5a12; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14171c; --card:#1d2128; --text:#e8eaee; --muted:#9aa1ae; --line:#2b313b;
          --you:#1e2d3d; --accent:#7fb0e0; --tag:#3a2f1c; --tagtext:#f0c27a; }
}
* { box-sizing:border-box; }
body { margin:0; padding:2rem 1rem; background:var(--bg); color:var(--text);
       font-family:"Segoe UI", Calibri, Arial, sans-serif; line-height:1.5; }
main { max-width:760px; margin:0 auto; }
h1 { font-size:1.6rem; margin:0 0 1.5rem; color:var(--accent); }
.card { background:var(--card); border:1px solid var(--line); border-radius:14px;
        padding:1.25rem 1.4rem; margin-bottom:1.5rem; }
.card h2 { margin:0 0 .25rem; font-size:1.3rem; }
.badge { display:inline-block; font-size:.8rem; padding:.1rem .6rem; border-radius:999px;
         background:var(--accent); color:#fff; margin-bottom:.6rem; }
.intro, .finish { color:var(--muted); margin:.4rem 0 1rem; }
.finish { margin:1rem 0 0; }
.tablewrap { overflow-x:auto; }
table { width:100%; border-collapse:collapse; font-size:.95rem; }
th { text-align:left; font-size:.8rem; text-transform:uppercase; letter-spacing:.04em;
     color:var(--muted); padding:.4rem .6rem; border-bottom:2px solid var(--line); }
td { padding:.5rem .6rem; border-bottom:1px solid var(--line); vertical-align:top; }
tr.you td { background:var(--you); }
td.move { font-weight:600; white-space:nowrap; font-variant-numeric:tabular-nums; }
td.who { white-space:nowrap; color:var(--muted); }
.tag { display:inline-block; font-size:.75rem; padding:0 .45rem; margin-left:.4rem;
       border-radius:6px; background:var(--tag); color:var(--tagtext); }
.legend { font-size:.85rem; color:var(--muted); margin-top:.6rem; }
"""


def lesson_to_html(lesson):
    escape = html.escape
    rows = []
    for move in lesson["moves"]:
        css = "you" if move["player"] == "child" else "program"
        tags = "".join(
            f'<span class="tag">{escape(note)}</span>' for note in notes_for(move))
        rows.append(
            f'<tr class="{css}">'
            f'<td class="move">{escape(move_label(move))}</td>'
            f'<td class="who">{escape(who_label(move))}</td>'
            f'<td>{escape(move["sentence"])}{tags}</td>'
            f"</tr>")
    total_you = sum(1 for move in lesson["moves"] if move["player"] == "child")
    return f"""
<section class="card">
  <h2>{escape(lesson['name'])}</h2>
  <span class="badge">You play {escape(lesson['child_plays'].title())}</span>
  <p class="intro">{escape(lesson['intro'])}</p>
  <div class="tablewrap">
    <table>
      <thead><tr><th>Move</th><th>Who</th><th>What it means</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
  <p class="legend">{len(lesson['moves'])} moves in total, {total_you} of them are yours (shaded rows).</p>
  <p class="finish">{escape(lesson['finish'])}</p>
</section>"""


def build_lessons_html(lessons):
    body = "".join(lesson_to_html(lesson) for lesson in lessons)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chess Buddy Lessons</title>
<style>{LESSON_CSS}</style>
</head>
<body>
<main>
<h1>Chess Buddy: Opening Lessons</h1>
{body}
</main>
</body>
</html>
"""


def lessons_main(argv):
    default_target = Path(__file__).parent / "Chess_Openings"
    parser = argparse.ArgumentParser(
        description="Show chess lesson JSON files in a readable way.")
    parser.add_argument("target", nargs="?", default=str(default_target),
                        help="lessons folder or one .json file")
    parser.add_argument("--html", action="store_true",
                        help="also save lessons_readable.html")
    parser.add_argument("--open", action="store_true",
                        help="open the HTML page (use with --html)")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print lessons in the terminal")
    args = parser.parse_args(argv)

    files = find_lesson_files(args.target)
    if not files:
        raise SystemExit("No .json lesson files were found there.")
    lessons = [load_lesson(path) for path in files]
    if not args.quiet:
        for lesson in lessons:
            print_lesson(lesson)
        print()
    if args.html:
        out = Path(__file__).parent / "Chess_Openings" / "lessons_readable.html"
        out.write_text(build_lessons_html(lessons), encoding="utf-8")
        print(f"Saved: {out}")
        if args.open:
            webbrowser.open(out.resolve().as_uri())


# ---------- camera-free move detector tests ----------

FPS = 15
SETTLE = 17
TEST_RNG = np.random.default_rng(7)
LESSONS = {
    "Ruy Lopez": "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O",
    "Queen's Gambit": "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7",
    "French Defense": "e4 e6 d4 d5 Nc3 Nf6 e5 Nfd7 f4 c5 Nf3 Nc6 Be3 cxd4 Nxd4 Bc5",
}


def centre(name):
    col, row = FILES.index(name[0]), 8 - int(name[1])
    return col * SQUARE + SQUARE // 2, row * SQUARE + SQUARE // 2


def draw_piece(img, x, y, white):
    cv2.ellipse(img, (x + 5, y + 9), (27, 19), 0, 0, 360, (45, 55, 55), -1)
    body, line = ((225, 235, 242), (70, 80, 90)) if white else ((38, 32, 32), (150, 150, 150))
    cv2.circle(img, (x, y), 28, body, -1)
    cv2.circle(img, (x, y), 28, line, 3)
    cv2.circle(img, (x, y - 6), 12, line, 2)


def draw_hand(img, x, y, big=False):
    skin = (125, 155, 210)
    cv2.line(img, (x + 120, BOARD_SIZE + 150), (x, y), skin,
             80 if big else 55)
    cv2.ellipse(img, (x, y), (70, 48) if big else (48, 34),
                -30, 0, 360, skin, -1)


class Scene:
    """Synthetic board scene used to test move tracking without a live camera."""

    def __init__(self, photo):
        self.photo = photo
        self.h, self.w = photo.shape[:2]
        self.corners = find_corners_auto(photo)
        if self.corners is None:
            raise SystemExit(
                "I could not find the board in the photo. Try a photo with the whole board in view.")
        self.flat_empty = flatten_board(photo, self.corners)
        target = np.array([[0, BOARD_SIZE - 1], [BOARD_SIZE - 1, BOARD_SIZE - 1],
                           [BOARD_SIZE - 1, 0], [0, 0]], dtype=np.float32)
        self.to_photo = np.linalg.inv(
            cv2.getPerspectiveTransform(self.corners, target))
        self.mask = cv2.warpPerspective(
            np.full((BOARD_SIZE, BOARD_SIZE), 255, np.uint8),
            self.to_photo, (self.w, self.h))

    def picture(self, pieces, hand=None, carried=None, big_hand=False):
        flat = self.flat_empty.copy()
        for name, white in pieces.items():
            draw_piece(flat, *centre(name), white)
        if hand is not None:
            draw_hand(flat, *hand, big=big_hand)
            if carried is not None:
                draw_piece(flat, hand[0] - 8, hand[1] - 8, carried)
        flat = flat.astype(np.float32) * TEST_RNG.uniform(0.97, 1.03)
        flat += TEST_RNG.normal(0, 4, flat.shape)
        flat = np.clip(flat, 0, 255).astype(np.uint8)
        warped = cv2.warpPerspective(flat, self.to_photo, (self.w, self.h))
        return np.where(self.mask[..., None] > 0, warped, self.photo)


class Runner:
    def __init__(self, scene):
        self.scene = scene
        self.corners = scene.corners
        self.tracker = MoveTracker()
        self.frame_no = 0
        self.events = []

    def feed(self, pieces, **kwargs):
        frame = self.scene.picture(pieces, **kwargs)
        flat = flatten_board(frame, self.corners)
        event = self.tracker.update(flat, self.frame_no / FPS)
        self.frame_no += 1
        if event:
            self.events.append(event)
        return flat

    def still(self, pieces, frames=SETTLE):
        for _ in range(frames):
            self.feed(pieces)

    def trip(self, pieces, src, dst, removed=(), settle=SETTLE):
        pieces = dict(pieces)
        white = pieces[src]
        x0, y0 = centre(src)
        x1, y1 = centre(dst)
        for t in np.linspace(0, 1, 5):
            self.feed(pieces, hand=(int(840 + (x0 - 840) * t),
                                    int(940 + (y0 - 940) * t)))
        del pieces[src]
        for square in removed:
            pieces.pop(square, None)
        for _ in range(2):
            self.feed(pieces, hand=(x0, y0), carried=white)
        for t in np.linspace(0, 1, 5):
            self.feed(pieces, hand=(int(x0 + (x1 - x0) * t),
                                    int(y0 + (y1 - y0) * t)), carried=white)
        pieces[dst] = white
        for _ in range(2):
            self.feed(pieces, hand=(x1 + 25, y1 + 25))
        for t in np.linspace(0, 1, 5):
            self.feed(pieces, hand=(int(x1 + (840 - x1) * t),
                                    int(y1 + (940 - y1) * t)))
        self.still(pieces, settle)
        return pieces


def piece_colours(board):
    return {chess.square_name(square): (piece.color == chess.WHITE)
            for square, piece in board.piece_map().items()}


def play_move(runner, board, move, settle=SETTLE):
    pieces = piece_colours(board)
    from_name, to_name = (chess.square_name(move.from_square),
                          chess.square_name(move.to_square))
    castling = board.is_castling(move)
    en_passant = board.is_en_passant(move)
    rank = chess.square_rank(move.from_square)
    if castling:
        king_side = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        rook_from, rook_to = ((chess.square(7, rank), chess.square(5, rank))
                              if king_side else (chess.square(0, rank), chess.square(3, rank)))
    removed = [to_name] if board.is_capture(move) and not en_passant else []
    if en_passant:
        removed = [chess.square_name(
            chess.square(chess.square_file(move.to_square), rank))]
    if castling:
        pieces = runner.trip(pieces, from_name, to_name, settle=4)
        pieces = runner.trip(pieces, chess.square_name(rook_from),
                             chess.square_name(rook_to), settle=settle)
    else:
        pieces = runner.trip(pieces, from_name, to_name, removed=removed,
                             settle=settle)
    board.push(move)
    return pieces


def check(label, passed, detail=""):
    print(("  PASS  " if passed else "  FAIL  ") + label
          + (f"   {detail}" if detail else ""))
    return passed


def test_main(argv):
    parser = argparse.ArgumentParser(
        description="Test move detection using a photo of an empty board.")
    parser.add_argument("photo", help="photo of the empty board")
    args = parser.parse_args(argv)
    photo = cv2.imread(args.photo)
    if photo is None:
        raise SystemExit(f"I could not open '{args.photo}'.")
    photo = cv2.resize(photo, None, fx=1152 / photo.shape[1],
                       fy=1152 / photo.shape[1], interpolation=cv2.INTER_AREA)
    scene = Scene(photo)
    results = []
    started = time.time()

    for name, line in LESSONS.items():
        runner = Runner(scene)
        board = chess.Board()
        pieces = piece_colours(board)
        runner.still(pieces)
        runner.tracker.start(runner.feed(pieces), chess.Board())
        expected = []
        for san in line.split():
            move = board.parse_san(san)
            expected.append(move.uci())
            pieces = play_move(runner, board, move)
        found = [move.uci() for move in runner.tracker.board.move_stack]
        results.append(check(
            f"Lesson: {name} ({len(expected)} moves)", found == expected,
            "" if found == expected else f"\n         expected {expected}\n         found    {found}"))

    runner = Runner(scene)
    board = chess.Board()
    pieces = piece_colours(board)
    runner.still(pieces)
    runner.tracker.start(runner.feed(pieces), chess.Board())
    runner.trip(pieces, "g1", "g1")
    results.append(check("Piece lifted and put back: no move reported",
                         len(runner.tracker.board.move_stack) == 0))
    pieces = play_move(runner, board, board.parse_san("e4"))
    results.append(check(
        "The next real move is still detected afterwards",
        [move.uci() for move in runner.tracker.board.move_stack] == ["e2e4"]))

    runner = Runner(scene)
    board = chess.Board()
    pieces = piece_colours(board)
    runner.still(pieces)
    runner.tracker.start(runner.feed(pieces), chess.Board())
    for t in np.linspace(0, 1, 5):
        runner.feed(pieces, hand=(int(840 + (400 - 840) * t),
                                  int(940 + (400 - 940) * t)), big_hand=True)
    for _ in range(FPS * 3):
        runner.feed(pieces, hand=(400, 400), big_hand=True)
    for t in np.linspace(0, 1, 5):
        runner.feed(pieces, hand=(int(400 + 440 * t),
                                  int(400 + 540 * t)), big_hand=True)
    runner.still(pieces)
    event_types = [event["type"] for event in runner.events]
    results.append(check(
        "Hand resting on the board: no move reported",
        len(runner.tracker.board.move_stack) == 0
        and ("hand" in event_types or "unclear" in event_types),
        f"events seen: {sorted(set(event_types))}"))
    pieces = play_move(runner, board, board.parse_san("d4"))
    results.append(check(
        "The next real move is still detected afterwards",
        [move.uci() for move in runner.tracker.board.move_stack] == ["d2d4"]))

    for seed in (1, 2):
        game_rng = np.random.default_rng(seed)
        runner = Runner(scene)
        board = chess.Board()
        pieces = piece_colours(board)
        runner.still(pieces)
        runner.tracker.start(runner.feed(pieces), chess.Board())
        played, captures = [], 0
        for _ in range(14):
            legal = list(board.legal_moves)
            captures_available = [move for move in legal if board.is_capture(move)]
            move = (captures_available[0] if captures_available and game_rng.random() < 0.7
                    else legal[int(game_rng.integers(len(legal)))])
            if move.promotion and move.promotion != chess.QUEEN:
                move = chess.Move(move.from_square, move.to_square, chess.QUEEN)
            captures += board.is_capture(move)
            played.append(move.uci())
            pieces = play_move(runner, board, move)
        found = [move.uci() for move in runner.tracker.board.move_stack]
        results.append(check(
            f"Random game {seed}: 14 moves, {captures} captures", found == played,
            "" if found == played else f"\n         expected {played}\n         found    {found}"))

    print(f"\n{sum(results)} of {len(results)} checks passed  "
          f"({time.time() - started:.0f} seconds)")
    runner = Runner(scene)
    pieces = piece_colours(chess.Board())
    x, y = centre("e2")
    cv2.imwrite("test_sample_frame.jpg",
                scene.picture(pieces, hand=(x + 60, y - 120), carried=True))


def main():
    commands = {"watch", "setup", "capture", "test", "lessons"}
    argv = sys.argv[1:]
    command = argv[0] if argv and argv[0] in commands else "watch"
    command_args = argv[1:] if command != "watch" or (argv and argv[0] == "watch") else argv
    handlers = {
        "watch": watch_main,
        "setup": setup_main,
        "capture": capture_main,
        "test": test_main,
        "lessons": lessons_main,
    }
    handlers[command](command_args)


if __name__ == "__main__":
    main()
