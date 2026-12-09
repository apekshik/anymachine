"""Contact sheet: one frame per second of a rendered clip (frame folders 0001.jpg ... or an .mp4), frame number on each tile.

    python multi/bake/make_sheet.py <frames dir | clip.mp4> <out.jpg> [--cols 5] [--tile 640] [--every 24]
"""
import sys, os, glob, subprocess, tempfile
from PIL import Image, ImageDraw, ImageFont
a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
src, out = a[0], a[1]; cols = int(opt('--cols', 5)); tw = int(opt('--tile', 640)); every = int(opt('--every', 24))
if os.path.isdir(src):
    files = sorted(glob.glob(os.path.join(src, '[0-9][0-9][0-9][0-9].*')))
else:
    tmp = tempfile.mkdtemp()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, os.path.join(tmp, '%04d.jpg')], check=True)
    files = sorted(glob.glob(os.path.join(tmp, '*.jpg')))
pick = files[::every]
ims = [Image.open(f).convert('RGB') for f in pick]
th = round(tw * ims[0].height / ims[0].width)
rows = (len(ims) + cols - 1) // cols
sheet = Image.new('RGB', (cols * tw, rows * th), (0, 0, 0))
try:
    font = ImageFont.truetype('arial.ttf', max(14, tw // 28))
except Exception:
    font = ImageFont.load_default()
for i, (im, f) in enumerate(zip(ims, pick)):
    t = im.resize((tw, th), Image.LANCZOS)
    d = ImageDraw.Draw(t); d.rectangle([0, 0, tw // 5, tw // 22 + 6], fill=(0, 0, 0)); d.text((5, 2), 'f %d' % (files.index(f) + 1), fill=(255, 255, 0), font=font)
    sheet.paste(t, ((i % cols) * tw, (i // cols) * th))
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
sheet.save(out, quality=90)
print(out, len(ims), 'frames', sheet.size)
