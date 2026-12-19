"""Bounded image decoding and sanitized local attachment previews."""
from io import BytesIO

from PIL import Image, ImageOps

from .workspace import MIB

IMAGE_FORMATS = {"PNG","JPEG","WEBP","BMP","GIF","TIFF","ICO"}
IMAGE_SUFFIXES = {".png",".jpg",".jpeg",".jfif",".webp",".bmp",".gif",".tif",".tiff",".ico"}
MAX_IMAGES = 8


def load_image(path, size=(1000,750)):
    if not isinstance(path,BytesIO) and path.stat().st_size>40*MIB:
        raise ValueError("单张图片超过 40 MiB，请缩小后重试")
    try:
        with Image.open(path) as source:
            if source.format not in IMAGE_FORMATS or source.width*source.height>20_000_000:
                raise ValueError("图片格式或像素数超出支持范围")
            display = ImageOps.exif_transpose(source)
            display.thumbnail(size)
            if "A" in display.getbands() or "transparency" in display.info:
                rgba = display.convert("RGBA")
                rgb = Image.new("RGB",rgba.size,"white")
                rgb.paste(rgba,mask=rgba.getchannel("A"))
                return rgb
            return display.convert("RGB")
    except (OSError,Image.DecompressionBombError):
        raise ValueError("无法解码图片，请检查文件是否损坏") from None


def preview_image(path, thumbnail):
    image = load_image(path,(100,80) if thumbnail else (1200,900))
    output = BytesIO()
    image.save(output,format="JPEG",quality=85)
    return output.getvalue()
