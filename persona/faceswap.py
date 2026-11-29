"""Put her face back on every frame of a 🎭 recreate.

Viggle takes hair, skin and clothes from the edited frame but rebuilds the face
from the original footage: on 2026-10-10 the edited frames matched her at
0.72-0.77 (InsightFace) and the video's frames fell to 0.06-0.2 within seconds --
"the hair changed but the face is still the original". So after Viggle each
frame's face is swapped to her identity (inswapper_128, her embedding averaged
over her refs) and sharpened (GFPGAN 1.4, inswapper works at 128px).

    python -m persona.faceswap <video> <out>

Models: ~/.insightface/swap/{inswapper_128.onnx,gfpgan_1.4.onnx}, fetched from
the FaceFusion assets release on first use. Note: inswapper_128 is released for
non-commercial research use -- fine for the review channel, but look at its
license before anything made with it goes to Fanvue.
"""
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from . import config

MODELS = Path.home() / ".insightface" / "swap"
ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"
# FFHQ 512 alignment (what GFPGAN was trained on), as used by FaceFusion.
# Her face against her averaged identity, front-on frames of a good recreate:
# 0.6-0.8; Viggle's own faces (the original girl's): 0.05-0.3.
LOOKS_LIKE_HER = 0.45
# HyperSwap 1b (FaceFusion 3.3, 256px, ResearchRAIL licence): twice inswapper's 128px, the mouth
# stays sharp (2026-11-29, remakes' lips looked smeared). Its crop: FaceFusion's arcface_128 template.
SWAP_MODEL = "inswapper_128"
ARCFACE_128 = np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                        [0.38710391, 0.72160547], [0.61507734, 0.72034453]], dtype=np.float32)
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.19366], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)


def log(msg):
    print(f"[persona.faceswap] {msg}", flush=True)


def _model(name):
    path = MODELS / name
    if not path.exists() or path.stat().st_size < 1_000_000:
        MODELS.mkdir(parents=True, exist_ok=True)
        log(f"downloading {name}")
        urllib.request.urlretrieve((ASSETS.replace("3.0.0", "3.3.0") if name.startswith("hyperswap") else ASSETS) + name, path)
    return path


def _providers():
    import onnxruntime as ort
    have = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in have]


class Swapper:
    def __init__(self, char):
        import cv2
        import insightface
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        self.cv2 = cv2
        # Its own detector on the GPU: faceid's CPU one took 0.9s a call, twice a
        # frame, most of a recreate's swap time.
        self.app = FaceAnalysis(name="buffalo_l", providers=_providers(), allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=0 if "CUDAExecutionProvider" in _providers() else -1, det_size=(640, 640))
        self.model = config.env("PERSONA_SWAP_MODEL", SWAP_MODEL)
        if self.model.startswith("hyperswap"):
            self.hyper = ort.InferenceSession(str(_model(f"{self.model}.onnx")), providers=_providers())
        else:
            self.hyper = None
            self.swap = insightface.model_zoo.get_model(str(_model("inswapper_128.onnx")), providers=_providers())
        self.restore = ort.InferenceSession(str(_model("gfpgan_1.4.onnx")), providers=_providers())
        embs = []
        refs = sorted(char.refs_dir.glob("*.jpg")) + sorted((char.refs_dir / "sheet").glob("*.jpg"))
        for p in refs:
            img = cv2.imread(str(p))
            faces = self.app.get(img) if img is not None else []
            if faces:
                embs.append(max(faces, key=_area).normed_embedding)
        if not embs:
            raise RuntimeError(f"no face found in her refs ({char.refs_dir})")
        mean = np.mean(embs, axis=0)

        class Source:  # what INSwapper.get reads from the source face
            normed_embedding = mean / np.linalg.norm(mean)
        self.source = Source()
        log(f"her identity from {len(embs)} refs")

    def _sharpen(self, frame, face, blend=0.8):
        cv2 = self.cv2
        m = cv2.estimateAffinePartial2D(face.kps.astype(np.float32), FFHQ_512, method=cv2.LMEDS)[0]
        crop = cv2.warpAffine(frame, m, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        x = (crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
        out = self.restore.run(None, {self.restore.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
        out = ((out.transpose(1, 2, 0).clip(-1, 1) + 1) / 2 * 255).astype(np.uint8)[:, :, ::-1]
        out = cv2.addWeighted(out, blend, crop, 1 - blend, 0)
        mask = np.zeros((512, 512), np.float32)
        cv2.ellipse(mask, (256, 280), (170, 215), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 18)
        inv = cv2.invertAffineTransform(m)
        h, w = frame.shape[:2]
        back = cv2.warpAffine(out, inv, (w, h), borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpAffine(mask, inv, (w, h))[:, :, None]
        return (back * alpha + frame * (1 - alpha)).astype(np.uint8)

    def _text_mask(self, img):
        """On-screen captions over her face (white text, dark outline): the swap and
        GFPGAN turned "POV: you wear a tube top" into noise (2026-10-10), so those
        pixels are kept from the frame as it was."""
        cv2 = self.cv2
        white = (img.min(axis=2) > 225) & (img.max(axis=2).astype(int) - img.min(axis=2) < 25)
        mask = cv2.dilate(white.astype(np.uint8), np.ones((5, 5), np.uint8))
        return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)[:, :, None]

    def _hyperswap(self, img, face, src=None, src_face=None):
        """HyperSwap: her identity on the face in `src` (its expression and mouth), pasted at
        `face` in `img`. Without `src`, `img`'s own face. Pasted through the model's own face
        mask; when driven from another frame, only the inside of the face (brows to chin)."""
        cv2 = self.cv2
        size = 256
        src, src_face = (img, face) if src is None else (src, src_face)
        ms = cv2.estimateAffinePartial2D(src_face.kps.astype(np.float32), ARCFACE_128 * size, method=cv2.LMEDS)[0]
        crop = cv2.warpAffine(src, ms, (size, size), borderMode=cv2.BORDER_REPLICATE)
        x = ((crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        out, mask = self.hyper.run(None, {"source": self.source.normed_embedding.reshape(1, -1).astype(np.float32),
                                          "target": x})
        fake = ((out[0].transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1)[:, :, ::-1] * 255).astype(np.float32)
        mask = mask[0, 0].clip(0, 1).astype(np.float32)
        mt = cv2.estimateAffinePartial2D(face.kps.astype(np.float32), ARCFACE_128 * size, method=cv2.LMEDS)[0]
        if src is not img:
            tcrop = cv2.warpAffine(img, mt, (size, size), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            c = slice(size // 4, size * 3 // 4)  # the target's light and colour
            fm, fs = fake[c, c].mean((0, 1)), fake[c, c].std((0, 1)) + 1e-3
            cm, cs = tcrop[c, c].mean((0, 1)), tcrop[c, c].std((0, 1)) + 1e-3
            fake = np.clip((fake - fm) / fs * cs + cm, 0, 255)
            inner = np.zeros((size, size), np.float32)
            cv2.ellipse(inner, (size // 2, int(size * 0.6)), (int(size * 0.3), int(size * 0.36)), 0, 0, 360, 1.0, -1)
            mask = np.minimum(mask, inner)
        mask = cv2.GaussianBlur(mask, (0, 0), size * 0.02)
        inv = cv2.invertAffineTransform(mt)
        h, w = img.shape[:2]
        back = cv2.warpAffine(fake, inv, (w, h), borderValue=0.0)
        alpha = cv2.warpAffine(mask, inv, (w, h), borderValue=0.0)[:, :, None]
        return (back * alpha + img.astype(np.float32) * (1 - alpha)).astype(np.uint8)

    def _driven(self, img, face, drv):
        """Her face with the mouth of the original clip's frame `drv` (2026-11-29: "the face
        swaps are not really doing the lip sync"). Viggle redraws the face with an almost
        still mouth, and inswapper keeps the expression of the face it swaps -- so the swap
        reads the original frame (whose lips move with the audio) and is pasted onto Viggle's
        face at Viggle's own position. None when the original frame has no face."""
        from insightface.utils import face_align
        cv2 = self.cv2
        faces = self.app.get(drv)
        if not faces:
            return None
        if self.hyper is not None:
            return self._hyperswap(img, face, drv, max(faces, key=_area))
        fake, _ = self.swap.get(drv, max(faces, key=_area), self.source, paste_back=False)
        size = fake.shape[0]
        crop, m = face_align.norm_crop2(img, face.kps, size)
        # Viggle's light and colour on her face: mean and spread matched per channel.
        c = slice(size // 4, size * 3 // 4)
        f32, c32 = fake.astype(np.float32), crop.astype(np.float32)
        fm, fs = f32[c, c].mean((0, 1)), f32[c, c].std((0, 1)) + 1e-3
        cm, cs = c32[c, c].mean((0, 1)), c32[c, c].std((0, 1)) + 1e-3
        fake = np.clip((f32 - fm) / fs * cs + cm, 0, 255)
        inv = cv2.invertAffineTransform(m)
        h, w = img.shape[:2]
        back = cv2.warpAffine(fake, inv, (w, h), borderValue=0.0)
        # Only the inside of the face, brows to chin: the crop's edges are the original
        # girl's hair, cap and ears, which pasted as a square block (first test 2026-11-29).
        inner = np.zeros((size, size), np.float32)
        cv2.ellipse(inner, (size // 2, int(size * 0.6)), (int(size * 0.3), int(size * 0.36)), 0, 0, 360, 1.0, -1)
        inner = cv2.GaussianBlur(inner, (0, 0), size * 0.04)
        mask = cv2.warpAffine(inner, inv, (w, h), borderValue=0.0)[:, :, None]
        return (back * mask + img.astype(np.float32) * (1 - mask)).astype(np.uint8)

    def frame(self, img, drv=None):
        """(swapped frame, how front-on her face is 0..1) -- (img, 0.0) without a face.
        `drv`: the original clip's frame at the same moment, whose mouth she takes."""
        faces = self.app.get(img)
        if not faces:
            return img, 0.0
        face = max(faces, key=_area)
        orig = img
        driven = self._driven(img, face, drv) if drv is not None else None
        if driven is not None:
            img = driven
        elif self.hyper is not None:
            img = self._hyperswap(img, face)
        else:
            img = self.swap.get(img, face, self.source, paste_back=True)
        img = self._sharpen(img, face)  # the swap keeps the face where it was
        text = self._text_mask(orig)
        img = (orig * text + img * (1 - text)).astype(np.uint8)
        return img, _frontal(face)


    def check(self, frames, frontal, fps, step=4, low=LOOKS_LIKE_HER):
        """How much the finished video looks like her: every `step`-th frame where
        she faces the camera, her face against her identity. Turned-away frames
        are not judged (they are left as Viggle made them on purpose)."""
        sims = []
        for i in range(0, len(frames), step):
            if frontal[i] < 0.5:
                continue
            faces = self.app.get(self.cv2.imread(str(frames[i])))
            sims.append((i, float(max(faces, key=_area).normed_embedding @ self.source.normed_embedding) if faces else 0.0))
        if not sims:
            return {"judged": 0}
        run = longest = 0
        for _, sim in sims:
            run = run + 1 if sim < low else 0
            longest = max(longest, run)
        vals = [sim for _, sim in sims]
        return {"judged": len(sims), "median": round(float(np.median(vals)), 2), "min": round(min(vals), 2),
                "low_share": round(sum(v < low for v in vals) / len(vals), 2),
                "low_seconds": round(longest * step / fps, 1)}


def _frontal(face):
    """1 facing the camera, 0 in profile: where the nose sits between the eyes
    (InsightFace keypoints: eyes, nose, mouth corners), and how wide the eyes
    are next to the face box."""
    le, re_, nose = face.kps[0], face.kps[1], face.kps[2]
    eye_w = abs(re_[0] - le[0]) or 1.0
    centred = 1 - min(1.0, abs(nose[0] - (le[0] + re_[0]) / 2) / (eye_w / 2))
    spread = min(1.0, eye_w / max(1.0, face.bbox[2] - face.bbox[0]) / 0.4)
    return float(centred * spread)


def weights(frontal, lo=0.15, hi=0.45, smooth=5):
    """How much of the swap each frame gets. inswapper only knows front-on faces:
    on a head turned into profile it pasted a frontal face onto the side of her
    head (2026-10-10, "when she turns her head her face does something weird").
    So it fades out between `hi` and `lo`, smoothed over `smooth` frames so the
    face never pops from one identity to the other. Measured: profile frames
    0-0.1, front-on and three-quarter 0.45+; at 0.35-0.65 most frames of a
    slightly angled clip were only half swapped."""
    w = np.clip((np.array(frontal, dtype=np.float32) - lo) / (hi - lo), 0, 1)
    if len(w) > smooth:
        k = np.ones(smooth, np.float32) / smooth
        w = np.minimum(w, np.convolve(np.pad(w, smooth // 2, mode="edge"), k, mode="valid"))
    return w


def _area(f):
    return (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])


class Sharpener(Swapper):
    """Only the face sharpening of a swap (GFPGAN 1.4), no swap: a talk's face from LTX
    is soft at the mouth (2026-11-11, "the mouth is still foggy"; the user picked the
    strong 0.8 blend over 0.5)."""

    def __init__(self):
        import cv2
        from insightface.app import FaceAnalysis
        import onnxruntime as ort
        self.cv2 = cv2
        self.app = FaceAnalysis(name="buffalo_l", providers=_providers(), allowed_modules=["detection"])
        self.app.prepare(ctx_id=0 if "CUDAExecutionProvider" in _providers() else -1, det_size=(640, 640))
        self.restore = ort.InferenceSession(str(_model("gfpgan_1.4.onnx")), providers=_providers())


def sharpen_video(src, out, blend=0.8):
    """Every frame's face sharpened, the rest of the frame and the sound as they were."""
    sh = Sharpener()
    cv2 = sh.cv2
    fps = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate",
                          "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip() or "24"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-q:v", "1", str(tmp / "%05d.png")], check=True)
        n = 0
        for f in sorted(tmp.glob("*.png")):
            img = cv2.imread(str(f))
            faces = sh.app.get(img)
            if faces:
                cv2.imwrite(str(f), sh._sharpen(img, max(faces, key=_area), blend=blend))
                n += 1
        log(f"sharpened her face in {n} frames")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-i", str(tmp / "%05d.png"), "-i", str(src),
                        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                        "-c:a", "copy", "-shortest", str(out)], check=True)
    return Path(out)


def video(src, out, char=None, drive=None):
    """`drive`: the original clip (same fps and frames as `src`), for her mouth."""
    from . import character
    slug = config.env("PERSONA_RECREATE_SLUG")
    char = char or (character.Character(slug) if slug else character.active())
    sw = Swapper(char)
    cv2 = sw.cv2
    fps = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate",
                          "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip() or "24"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-q:v", "1", str(tmp / "%05d.png")], check=True)
        frames = sorted(tmp.glob("*.png"))
        drv = []
        if drive:
            (tmp / "drive").mkdir()
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(drive), "-vf", f"fps={fps}", "-q:v", "1",
                            str(tmp / "drive" / "%05d.png")], check=True)
            drv = sorted((tmp / "drive").glob("*.png"))
            log(f"mouth from the original: {len(drv)} frames for {len(frames)}")
        swapped_dir = tmp / "swapped"
        swapped_dir.mkdir()
        frontal = []
        for i, f in enumerate(frames):
            img = cv2.imread(str(f))
            d = cv2.imread(str(drv[i])) if i < len(drv) else None
            if d is not None and d.shape != img.shape:
                d = cv2.resize(d, (img.shape[1], img.shape[0]))  # Viggle renders smaller than the clip
            img, front = sw.frame(img, d)
            frontal.append(front)
            cv2.imwrite(str(swapped_dir / f.name), img)
        w = weights(frontal)
        for f, a in zip(frames, w):
            if a > 0:
                orig, img = cv2.imread(str(f)), cv2.imread(str(swapped_dir / f.name))
                cv2.imwrite(str(f), (img * a + orig * (1 - a)).astype(np.uint8))
        log(f"{len(frames)} frames: swapped {int((w >= 0.99).sum())}, faded {int(((w > 0) & (w < 0.99)).sum())}, "
            f"left as is {int((w == 0).sum())} (no face or turned away)")
        report = sw.check(frames, frontal, float(fps.split("/")[0]) / float((fps.split("/") + ["1"])[1]))
        Path(out).with_suffix(".json").write_text(json.dumps(report))
        log(f"face check: {report}")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-i", str(tmp / "%05d.png"), "-i", str(src),
                        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "copy", "-shortest", str(out)], check=True)
    return Path(out)


if __name__ == "__main__":
    config.load_env()
    print(video(sys.argv[1], sys.argv[2], drive=sys.argv[3] if len(sys.argv) > 3 else None))
