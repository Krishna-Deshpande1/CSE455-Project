"""Crop every frame to the taped work area.

ONE box per (domain, camera), frozen. Same function on the training rows, the
test dataframe and the few-shot prompt samples -- if these ever disagree you
get a silent train/test mismatch, which cost Molmo 11 points on PixMo-Count.
"""
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont

# Starting values, read by eye off one frame per camera. TUNE THESE: run
# preview_boxes() and nudge until the box hugs the tape with no cube clipped.
BOXES = {
("synth", "nadir"): (230,  0, 1730,  970),   # 1500x970   ar 1.55
("synth", "side"):  (625, 10, 1640, 1080),   # 1015x1070  ar 0.95
("real",  "nadir"): (240,  0, 1690,  975),   # 1450x975   ar 1.49
("real",  "side"):  (625, 10, 1640, 1080),   # 1015x1070  ar 0.95
}


def to_pil(v):
    """datasets .to_pandas() turns Image features into {'bytes','path'} dicts,
    NOT PIL objects. This is the usual source of 'AttributeError: dict has no
    attribute convert' further down."""
    if isinstance(v, dict):
        return Image.open(BytesIO(v["bytes"])).convert("RGB")
    if isinstance(v, (bytes, bytearray)):
        return Image.open(BytesIO(v)).convert("RGB")
    return v.convert("RGB")



def crop_to_tape(image, domain, camera):
    img = to_pil(image)
    box = BOXES[(domain, camera)]
    out = img.crop(box)
    if out.width < 50 or out.height < 50:
        raise ValueError(f"degenerate crop {out.size} for {(domain, camera)}")
    return out


# ---------------------------------------------------------------- previews --
def preview_boxes(samples, domain, out_path="boxes.png", cols=2, w=740):
    """samples: list of (camera, image). Draws each proposed box on the frame."""
    try:
        f = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    except OSError:
        f = ImageFont.load_default()
    tiles = []
    for cam, im in samples:
        im = to_pil(im).copy()
        d = ImageDraw.Draw(im)
        box = BOXES[(domain, cam)]
        d.rectangle(box, outline=(0, 255, 120), width=9)
        d.text((box[0] + 12, box[1] + 12), f"{domain}_{cam} {box}",
               fill=(0, 255, 120), font=f, stroke_width=4, stroke_fill=(0, 0, 0))
        tiles.append(im)
    _sheet(tiles, cols, w).save(out_path)
    return out_path


def _sheet(images, cols, w, bg=(24, 24, 27), pad=12):
    th = [im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
          for im in images]
    h = max(t.height for t in th)
    rows = (len(th) + cols - 1) // cols
    s = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad) + pad), bg)
    for i, t in enumerate(th):
        s.paste(t, (pad + (i % cols) * (w + pad), pad + (i // cols) * (h + pad)))
    return s