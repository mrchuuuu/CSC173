"""FSL Spell live webcam demo.  Usage: python app.py [--camera 0] [--mirror] [--no-correct]"""
import argparse, time
from pathlib import Path
import cv2, torch
import fsl_core as fc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--no-correct", action="store_true")
    a = ap.parse_args()
    here = Path(__file__).parent
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, info, calib, dec = fc.load_bundle(here, dev)
    det = fc.HandDetector(model_dir=here)
    if not det.available:
        print("WARNING: MediaPipe hand detector unavailable:", det.reason)
    pred = fc.FramePredictor(model, classes, dev, info["img_size"], det, calib.get("crop_scale", 1.25),
                             blur_min=dec.get("blur_min", 0))
    decoder = fc.SpellDecoder(**dec.get("decoder", {}))
    target = dec.get("target_fps", 8)
    corr = None
    if not a.no_correct:
        try:
            c = dec.get("corrector", {})
            corr = fc.Corrector(c.get("langs", ["en", "fil"]), c.get("top_n", 10000), c.get("edit_max", 2))
        except Exception as e:
            print("Dictionary correction off:", e)
    cap = cv2.VideoCapture(a.camera)
    t0, last, out = time.time(), -1.0, {}
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if a.mirror:
            bgr = cv2.flip(bgr, 1)
        t = time.time() - t0
        if t - last >= 1.0 / target:          # analyse ~target fps, same as in Colab
            last = t
            out = pred(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            decoder.step(t, out["hand"], out["letter"], out["conf"])
        fc.draw_overlay(bgr, out, decoder.text, corr.correct_text(decoder.text) if corr else None)
        cv2.imshow("FSL Spell  (q = quit, c = clear)", bgr)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            decoder.reset()
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
