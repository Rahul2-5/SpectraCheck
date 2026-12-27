"""Take stills from videos, AI-made and real ones in the same way.

    python stills.py VIDEO NAME [NUMBER]

saves a still of VIDEO as NAME-NUMBER with the ending of its file type. The study used the address of
the video in its public dataset as NAME; all random choices depend on NAME and NUMBER only, never on
the class. Every still is taken at a random moment. For half of them, the moment around it is first
saved again as a video (480 to 1,080 lines, H.264 at a random quality), like on a social network. Then
the still is saved as PNG (40%), JPEG (50%) or WebP (10%).

It needs PyAV (``pip install av==19.1.0``), which the project does not use elsewhere. Another
version can give slightly different pictures.
"""

from io import BytesIO
from pathlib import Path
import sys
import zlib

import av
import numpy as np
from PIL import Image

LINES = (480, 720, 720, 1080, 1080)
FRAMES = 18  # length of the part that is saved again as a video


def saved_again(frames: list, rng: np.random.Generator, rate: float) -> tuple[Image.Image, str]:
    """Encode the frames at another size and quality, and return one of the later ones."""
    width, height = frames[0].width, frames[0].height
    factor = int(rng.choice(LINES)) / min(width, height)
    width, height = round(width * factor / 2) * 2, round(height * factor / 2) * 2
    way = str(rng.choice(["LANCZOS", "BICUBIC", "BILINEAR"]))
    quality = str(int(rng.integers(20, 34)))
    stream = BytesIO()
    with av.open(stream, "w", format="mp4") as output:
        options = {"crf": quality, "preset": "veryfast", "threads": "1"}
        video = output.add_stream("libx264", rate=max(1, round(rate)), options=options)
        video.cctx.width, video.cctx.height, video.cctx.pix_fmt = width, height, "yuv420p"
        for frame in frames:
            output.mux(video.encode(frame.reformat(width, height, "yuv420p", interpolation=way)))
        output.mux(video.encode())
    stream.seek(0)
    with av.open(stream) as container:
        container.streams.video[0].cctx.thread_type = "NONE"
        decoded = list(container.decode(video=0))
    number = int(rng.integers(len(decoded) // 3, len(decoded)))
    return decoded[number].to_image(), f"h264 {width}x{height} crf{quality} {way.lower()} frame{number}"


def moment(path: str | Path, rng: np.random.Generator) -> tuple[Image.Image, str]:
    """The picture at a random moment, for half of the stills from a copy of the video."""
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        video.cctx.thread_type = "NONE"
        second = float(rng.uniform(0.08, 0.85)) * float(container.duration or 0) / 1e6
        again, frames = rng.random() < 0.5, []
        container.seek(int(second * 1e6))
        for frame in container.decode(video):
            if frame.time is not None and frame.time + 1e-6 < second and second - frame.time < 12:
                continue
            frames.append(frame)
            if len(frames) == (FRAMES if again else 1):
                break
        if again:
            return saved_again(frames, rng, float(video.average_rate or 24))
        return frames[0].to_image(), "as in the video"


def take_still(path: str | Path, name: str, number: int = 0) -> tuple[bytes, str, str]:
    """The still as a file, the ending of its name, and how it was made."""
    rng = np.random.default_rng(zlib.crc32(f"{name}#{number}".encode()))
    image, way = moment(path, rng)
    stream, kind, quality = BytesIO(), rng.random(), int(rng.integers(82, 98))
    if kind < 0.4:
        image.save(stream, "PNG")
        return stream.getvalue(), ".png", way
    if kind < 0.9:
        image.save(stream, "JPEG", quality=quality, subsampling=int(rng.choice([0, 2, 2])))
        return stream.getvalue(), ".jpg", way
    image.save(stream, "WEBP", quality=quality)
    return stream.getvalue(), ".webp", way


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    still, ending, how = take_still(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:4]))
    Path(f"{Path(sys.argv[2]).name}-{(sys.argv[3:4] or ['0'])[0]}{ending}").write_bytes(still)
    print(how)
