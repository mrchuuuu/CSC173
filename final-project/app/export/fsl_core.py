"""fsl_core.py: shared code for the FSL Spell notebook and the local webcam app."""
import json, re, time, urllib.request
from pathlib import Path
import numpy as np, cv2, torch, torch.nn as nn
from torchvision import models, transforms as T
from PIL import Image

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HAND_MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
]

# ---------------- model ----------------
def build_model(name, n_classes, pretrained=True, dropout=0.3):
    if name == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[2] = nn.Dropout(dropout)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    elif name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[0] = nn.Dropout(dropout)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    else:
        raise ValueError(name)
    for mod in m.modules():          # torchvision MobileNetV3 uses momentum 0.01, which makes eval-mode
        if isinstance(mod, nn.BatchNorm2d):  # statistics lag badly when fine-tuning; 0.1 is the PyTorch default
            mod.momentum = 0.1
    return m

def eval_transform(img_size):
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])

def load_bundle(folder, device="cpu"):
    folder = Path(folder)
    info = json.loads((folder / "model_info.json").read_text())
    classes = json.loads((folder / "classes.json").read_text())
    m = build_model(info["backbone"], len(classes), pretrained=False)
    m.load_state_dict(torch.load(folder / "best.pt", map_location=device))
    m.to(device).eval()
    calib = json.loads((folder / "calibration.json").read_text()) if (folder / "calibration.json").exists() else {}
    dec = json.loads((folder / "decoder.json").read_text()) if (folder / "decoder.json").exists() else {}
    return m, classes, info, calib, dec

# ---------------- hand detection ----------------
def foreground_box(rgb, thr=25, min_frac=0.005):
    """Fallback only: box around pixels that differ from the border colour (plain backgrounds)."""
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int16)
    bg = np.median(border, axis=0)
    mask = np.abs(rgb.astype(np.int16) - bg).max(-1) > thr
    if mask.mean() < min_frac:
        return None
    ys, xs = np.where(mask)
    return (float(np.percentile(xs, 0.5)), float(np.percentile(ys, 0.5)),
            float(np.percentile(xs, 99.5)), float(np.percentile(ys, 99.5)))

class HandDetector:
    def __init__(self, model_dir=".", min_conf=0.5):
        self.backend, self.reason = "fallback", ""
        try:
            import mediapipe as mp
            self.mp = mp
        except Exception as e:
            self.reason = f"mediapipe not importable: {e}"; return
        sol = getattr(mp, "solutions", None)
        if sol is not None and hasattr(sol, "hands"):
            self._hands = sol.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=min_conf)
            self.backend = "solutions"; return
        try:
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python import vision
            path = Path(model_dir) / "hand_landmarker.task"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                last = None
                for url in HAND_MODEL_URLS:
                    try:
                        urllib.request.urlretrieve(url, path); break
                    except Exception as e:
                        last = e
                if not path.exists():
                    raise RuntimeError(f"could not download hand_landmarker.task ({last})")
            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.IMAGE,
                num_hands=1, min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf)
            self._lm = vision.HandLandmarker.create_from_options(opts)
            self.backend = "tasks"
        except Exception as e:
            self.reason = f"Tasks API failed: {e}"

    @property
    def available(self):
        return self.backend in ("solutions", "tasks")

    def landmarks(self, rgb):
        """21 hand landmarks as an (21, 2) array in pixel coordinates, or None."""
        h, w = rgb.shape[:2]
        if self.backend == "solutions":
            r = self._hands.process(rgb)
            if not r.multi_hand_landmarks:
                return None
            pts = [(l.x * w, l.y * h) for l in r.multi_hand_landmarks[0].landmark]
        elif self.backend == "tasks":
            r = self._lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if not r.hand_landmarks:
                return None
            pts = [(l.x * w, l.y * h) for l in r.hand_landmarks[0]]
        else:
            return None
        return np.array(pts, dtype=np.float32)

    def detect_box(self, rgb, pad_frac=0.0):
        """Hand box (x0, y0, x1, y1) in pixels. pad_frac adds a replicated border first (helps tight close-ups)."""
        if not self.available:
            return foreground_box(rgb)
        pad = int(round(max(rgb.shape[:2]) * pad_frac))
        img = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else rgb
        pts = self.landmarks(img)
        if pts is None:
            return None
        pts = pts - pad
        return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))

def crop_square(rgb, box, scale):
    """Square crop centred on the box, side = scale * longest box side, border replicated if needed."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * scale / 2
    half = max(half, 8)
    X0, Y0, X1, Y1 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    h, w = rgb.shape[:2]
    pl, pt, pr, pb = max(0, -X0), max(0, -Y0), max(0, X1 - w), max(0, Y1 - h)
    img = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else rgb
    return img[Y0 + pt:Y1 + pt, X0 + pl:X1 + pl]

def center_square(rgb):
    h, w = rgb.shape[:2]; s = min(h, w)
    return rgb[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]

def blur_score(rgb):
    return float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())

# ---------------- per-frame prediction ----------------
class FramePredictor:
    def __init__(self, model, classes, device, img_size, detector, crop_scale=1.25, use_crop=True, blur_min=0.0):
        self.model, self.classes, self.device = model.eval(), classes, device
        self.tf, self.det, self.img_size = eval_transform(img_size), detector, img_size
        self.scale = crop_scale if detector.available else 1.0
        self.use_crop, self.blur_min = use_crop, blur_min

    @torch.no_grad()
    def __call__(self, rgb):
        t0 = time.perf_counter()
        box = self.det.detect_box(rgb)
        t1 = time.perf_counter()
        out = dict(hand=box is not None, box=box, letter=None, conf=0.0, top3="", blur=np.nan,
                   det_ms=(t1 - t0) * 1000, cls_ms=0.0)
        if box is None:
            return out
        crop = crop_square(rgb, box, self.scale) if self.use_crop else center_square(rgb)
        out["blur"] = blur_score(cv2.resize(crop, (self.img_size, self.img_size)))  # same scale as the threshold
        if self.blur_min and out["blur"] < self.blur_min:
            return out                      # hand present but too blurry: no letter
        x = self.tf(Image.fromarray(crop)).unsqueeze(0).to(self.device)
        p = torch.softmax(self.model(x).float(), 1)[0].cpu().numpy()
        top = np.argsort(-p)[:3]
        out.update(letter=self.classes[top[0]], conf=float(p[top[0]]),
                   top3=" ".join(f"{self.classes[k]}:{p[k]:.2f}" for k in top),
                   cls_ms=(time.perf_counter() - t1) * 1000, crop=crop)
        return out

def iter_video(path, target_fps):
    """Yield (time_s, frame_index, rgb) for about target_fps frames per second."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(native / target_fps)))
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i / native, i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()

def draw_overlay(bgr, out, text="", corrected=None):
    """Draw the hand box, current letter and decoded text on a BGR frame (in place)."""
    h, w = bgr.shape[:2]
    if out.get("box") is not None:
        x0, y0, x1, y1 = map(int, out["box"])
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 255, 0), 2)
        if out.get("letter"):
            cv2.putText(bgr, f"{out['letter']} {out['conf']:.2f}", (x0, max(25, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.rectangle(bgr, (0, h - 60), (w, h), (0, 0, 0), -1)
    cv2.putText(bgr, text[-40:], (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if corrected is not None:
        cv2.putText(bgr, corrected[-40:], (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 220, 255), 1)
    return bgr

# ---------------- letters -> words -> sentences ----------------
class SpellDecoder:
    """Streaming decoder. Feed one analysed frame at a time with step(t, hand, letter, conf).
    - a letter is committed after `stability_n` consecutive frames agree with conf >= conf_thresh
    - the same letter is committed again only after the hand is gone for >= repeat_gap_s (double letters)
    - no hand for >= word_pause_s -> space; >= sent_pause_s -> end of sentence
    """
    def __init__(self, stability_n=4, conf_thresh=0.6, repeat_gap_s=0.25, word_pause_s=1.0, sent_pause_s=2.0):
        self.p = dict(stability_n=stability_n, conf_thresh=conf_thresh, repeat_gap_s=repeat_gap_s,
                      word_pause_s=word_pause_s, sent_pause_s=sent_pause_s)
        self.reset()

    def reset(self):
        self.chars, self.events = [], []
        self.cand, self.run, self.locked, self.absent_since = None, 0, None, None
        self.word_open = self.sent_open = False

    def step(self, t, hand, letter, conf):
        p = self.p
        if not hand:
            if self.absent_since is None:
                self.absent_since = t
            gap = t - self.absent_since
            self.cand, self.run = None, 0
            if gap >= p["repeat_gap_s"]:
                self.locked = None
            if gap >= p["word_pause_s"] and self.word_open:
                self.chars.append(" "); self.word_open = False
            if gap >= p["sent_pause_s"] and self.sent_open:
                while self.chars and self.chars[-1] == " ":
                    self.chars.pop()
                self.chars.append(". "); self.sent_open = False
            return None
        self.absent_since = None
        if letter is None or conf < p["conf_thresh"]:
            self.cand, self.run = None, 0
            return None
        self.run = self.run + 1 if letter == self.cand else 1
        self.cand = letter
        if self.run >= p["stability_n"] and letter != self.locked:
            self.chars.append(letter); self.locked = letter
            self.word_open = self.sent_open = True
            self.events.append((t, letter))
            return letter
        return None

    @property
    def text(self):
        return re.sub(r"\s+", " ", "".join(self.chars)).strip()

def decode_frames(frames, **params):
    """frames: iterable of dicts/rows with t, hand, letter, conf. Returns the decoded text."""
    d = SpellDecoder(**params)
    for f in frames:
        d.step(f["t"], bool(f["hand"]), f["letter"] if isinstance(f["letter"], str) else None, float(f["conf"]))
    return d.text

# ---------------- dictionary correction ----------------
def levenshtein(a, b, max_d=None):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if max_d is not None and min(cur) > max_d:
            return max_d + 1
        prev = cur
    return prev[-1]

class Corrector:
    def __init__(self, langs=("en", "fil"), top_n=10000, edit_max=2, extra_words=()):
        from wordfreq import top_n_list, zipf_frequency
        self.freq = {}
        for lang in langs:
            for w in top_n_list(lang, top_n):
                W = w.upper()
                if W.isascii() and W.isalpha():
                    self.freq[W] = max(self.freq.get(W, 0.0), zipf_frequency(w, lang))
        for w in extra_words:
            self.freq[w.upper()] = max(self.freq.get(w.upper(), 0.0), 3.0)
        self.by_len = {}
        for w in self.freq:
            self.by_len.setdefault(len(w), []).append(w)
        self.edit_max = edit_max

    def max_dist(self, w):
        if len(w) <= 2:
            return 0                    # never "correct" one- or two-letter words
        return 1 if len(w) <= 5 else min(2, self.edit_max)

    def correct_word(self, w):
        md = self.max_dist(w)
        if w in self.freq or md == 0:
            return w
        best = None
        for L in range(len(w) - md, len(w) + md + 1):
            for cand in self.by_len.get(L, []):
                d = levenshtein(w, cand, md)
                if d <= md:
                    key = (d, -self.freq[cand])
                    if best is None or key < best[0]:
                        best = (key, cand)
        return best[1] if best else w

    def correct_text(self, text):
        out = []
        for sent in text.split("."):
            words = [self.correct_word(w) for w in sent.split()]
            if words:
                out.append(" ".join(words))
        return ". ".join(out)

# ---------------- scoring ----------------
def norm_text(s):
    s = re.sub(r"[^A-Z ]", " ", str(s).upper())
    return re.sub(r"\s+", " ", s).strip()

def cer(ref, hyp):
    r, h = norm_text(ref), norm_text(hyp)
    return levenshtein(r, h) / max(1, len(r))

def wer(ref, hyp):
    r, h = norm_text(ref).split(), norm_text(hyp).split()
    return levenshtein(r, h) / max(1, len(r))
