"""
move_detector.py - Steps 4 to 9 of the pipeline.

It watches the board through the camera and tells you which chess move was played:
  - flattens every camera picture into a top-down board (using corners.json)
  - waits until the board is still (so a hand is not in the way)
  - finds the squares that changed since the last accepted picture
  - tries every legal move and picks the one that fits those squares (python-chess)

Run it directly (uses CAMERA_SOURCE defined at the top):

    python move_detector.py

Or override with a video file / other camera:

    python move_detector.py --source my_test_video.mp4

Keys in the window:
    S = pieces are set up, start watching      R = re-sync (accept what I see now as the truth)
    C = recalibrate the board guide
    U = undo the last detected move            D = show / hide the debug numbers
    Q or ESC = quit

If a move is not detected, press D. Green squares are the ones the program thinks changed.
Change --color or --edge (smaller = more sensitive) until only the squares that really changed turn green.

Needs:  pip install opencv-python numpy chess
Keep board_setup.py in the same folder, because this file uses it.
"""

import argparse
import json
import time
from pathlib import Path

import chess
import cv2
import numpy as np

from board_setup import flatten_board, click_corners, SQUARE, FILES


CAMERA_SOURCE = "http://192.168.1.2:8080/video"
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
DISPLAY_WIDTH = 1920
DISPLAY_HEIGHT = 1080


CORNER_NAMES = ["a1", "h1", "h8", "a8"]
MARGIN = int(SQUARE * 0.2)          # only the middle 60% of each square is compared
ALL_SQUARES = [f"{f}{r}" for f in FILES for r in range(1, 9)]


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
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)       # keep the delay small for live cameras
    return cap, is_file


def normalize_frame(frame):
    """Give the detector and saved corner coordinates a consistent 1920x1080 frame."""
    if frame.shape[1] == FRAME_WIDTH and frame.shape[0] == FRAME_HEIGHT:
        return frame
    interpolation = cv2.INTER_AREA if frame.shape[1] > FRAME_WIDTH else cv2.INTER_LINEAR
    return cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=interpolation)


def load_corners(path, frame_shape):
    """Load corners.json and fit it to the size of the live picture."""
    with open(path) as f:
        data = json.load(f)
    corners = np.array([data[n] for n in CORNER_NAMES], dtype=np.float32)
    h, w = frame_shape[:2]
    size = data.get("image_size")
    if not size:
        raise ValueError("Saved corners have no image_size, so their alignment cannot be checked.")
    sw, sh = size
    saved_aspect = sw / sh
    frame_aspect = w / h
    if abs(saved_aspect - frame_aspect) > 0.02:
        raise ValueError(
            f"Saved corners use {sw}x{sh}, but the processing frame is {w}x{h}. "
            "Click the board corners to realign the guide."
        )
    corners *= np.array([w / sw, h / sh], dtype=np.float32)
    if (corners[:, 0].min() < 0 or corners[:, 0].max() >= w
            or corners[:, 1].min() < 0 or corners[:, 1].max() >= h):
        raise ValueError("Saved board corners fall outside the processing frame.")
    return corners


def save_corners(path, corners, frame_shape):
    """Save guide points against the normalized frame size used by this program."""
    h, w = frame_shape[:2]
    data = {name: [float(x), float(y)] for name, (x, y) in zip(CORNER_NAMES, corners)}
    data["image_size"] = [w, h]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def draw_view(frame, flat, tracker, corners, show_debug, banner):
    banner_h = 65
    footer_h = 40
    camera_w = 1200
    board_size = DISPLAY_WIDTH - camera_w
    content_h = DISPLAY_HEIGHT - banner_h
    scale = min(camera_w / frame.shape[1], (content_h - footer_h) / frame.shape[0])
    cam_w = int(round(frame.shape[1] * scale))
    cam_h = int(round(frame.shape[0] * scale))
    cam_view = cv2.resize(frame, (cam_w, cam_h), interpolation=cv2.INTER_AREA)
    cam_x = (camera_w - cam_w) // 2
    cam_y = (content_h - footer_h - cam_h) // 2

    # Draw green outline and corner points on camera view
    pts = (corners * scale + np.array([cam_x, cam_y], dtype=np.float32)).astype(np.int32)
    for i in range(4):
        p1 = (int(pts[i, 0] - cam_x), int(pts[i, 1] - cam_y))
        p2 = (int(pts[(i + 1) % 4, 0] - cam_x), int(pts[(i + 1) % 4, 1] - cam_y))
        cv2.line(cam_view, p1, p2, (0, 255, 0), 2)
    for name, pt in zip(CORNER_NAMES, pts):
        local_pt = (int(pt[0] - cam_x), int(pt[1] - cam_y))
        cv2.circle(cam_view, local_pt, 6, (0, 0, 255), -1)
        cv2.putText(cam_view, name, (local_pt[0] + 8, local_pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Place the undistorted camera preview in a fixed 1920x1080 display canvas.
    camera_panel = np.full((content_h, camera_w, 3), 25, dtype=np.uint8)
    camera_panel[cam_y:cam_y + cam_h, cam_x:cam_x + cam_w] = cam_view
    cv2.rectangle(camera_panel, (0, content_h - footer_h), (camera_w, content_h), (25, 25, 25), -1)
    cv2.putText(camera_panel, "LIVE CAMERA FEED  |  C recalibrate guide", (10, content_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    # Right panel: Warped top-down board with change indicators
    board_view = cv2.resize(flat, (board_size, board_size), interpolation=cv2.INTER_AREA)
    cell = board_size // 8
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

    board_panel = np.full((content_h, board_size, 3), 25, dtype=np.uint8)
    board_y = (content_h - footer_h - board_size) // 2
    board_panel[board_y:board_y + board_size] = board_view
    cv2.rectangle(board_panel, (0, content_h - footer_h), (board_size, content_h), (25, 25, 25), -1)
    cv2.putText(board_panel, "WARPED 8x8 BOARD", (10, content_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    # Combine side-by-side
    combined_panels = np.hstack([camera_panel, board_panel])

    # Top banner bar
    banner_bar = np.full((banner_h, DISPLAY_WIDTH, 3), 30, dtype=np.uint8)
    cv2.putText(banner_bar, banner[:80], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(banner_bar, "S start  |  R re-sync  |  U undo  |  D debug  |  C recalibrate  |  Q quit", (12, 51),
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


def main():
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
    args = parser.parse_args()

    print(f"Connecting to camera: {args.source}")
    cap, is_file = open_source(args.source)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("The camera did not send a picture.")
    native_h, native_w = frame.shape[:2]
    print(f"Camera stream resolution: {native_w} x {native_h}")
    if (native_w, native_h) != (FRAME_WIDTH, FRAME_HEIGHT):
        print("The stream is not native 1080p; frames will be resized to 1920 x 1080. "
              "Set the camera app's stream resolution to 1920 x 1080 for native 1080p detail.")
    frame = normalize_frame(frame)
    print(f"Processing and display resolution: {FRAME_WIDTH} x {FRAME_HEIGHT}")
    try:
        corners = load_corners(args.corners, frame.shape)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Board guide needs calibration: {exc}")
        print("Click a1, h1, h8, and a8 on the board.")
        corners = click_corners(frame)
        save_corners(args.corners, corners, frame.shape)
        print(f"Saved aligned guide to {args.corners}")

    tracker = MoveTracker(args.still, args.motion, args.color, args.edge)
    start_board = chess.Board(args.fen) if args.fen else None
    show_debug = args.debug
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_number = 0
    last_text = tracker.status

    window_name = "Chess Buddy: move detector"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)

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
        elif key in (ord("u"), ord("U")):
            print("Undid the last move." if tracker.undo() else "Nothing to undo.")
        elif key in (ord("d"), ord("D")):
            show_debug = not show_debug
        elif key in (ord("c"), ord("C")):
            cv2.destroyWindow(window_name)
            print("Click a1, h1, h8, and a8 on the board.")
            corners = click_corners(frame)
            save_corners(args.corners, corners, frame.shape)
            tracker.resync(flatten_board(frame, corners))
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
            print(f"Saved aligned guide to {args.corners}")

        ok, frame = cap.read()
        if not ok:
            if is_file:
                break
            print("The camera stopped sending pictures.")
            break
        frame = normalize_frame(frame)
        frame_number += 1

    cap.release()
    cv2.destroyAllWindows()
    moves = tracker.board.move_stack
    if moves:
        print("\nGame so far:", chess.Board().variation_san(moves))


if __name__ == "__main__":
    main()
