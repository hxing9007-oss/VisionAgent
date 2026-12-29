"""Bounded image decoding and sanitized local attachment previews."""
from io import BytesIO
import json
import re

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


def normalized_boxes(text,size,labels):
    """Bind by visible label, never by list order. Observations cannot authorize a click."""
    from .model import ModelError
    from .policy import suspicious

    if not isinstance(text,str) or len(text)>6000 or suspicious(text):
        raise ModelError("界面框选结果无法通过安全检查")
    raw = re.sub(r"^```(?:json)?\s*|\s*```$","",text.strip(),flags=re.I)
    try:
        payload = json.loads(raw)
    except (ValueError,RecursionError):
        raise ModelError("视觉模型没有返回合法的控件坐标") from None
    if isinstance(payload,dict) and len(payload)==1 and isinstance(payload.get("boxes"),list):
        payload = payload["boxes"]
    if isinstance(payload,dict):
        payload = [{"label":key,"bbox_2d":box} for key,box in payload.items()]
    if not isinstance(payload,list) or len(payload)>32:
        raise ModelError("控件坐标列表格式无效")
    def identifier(label):
        value = re.sub(r"[\s_-]+"," ",label.strip().casefold()).rstrip(":：")
        return re.sub(r"\s+(?:text )?(?:input|field|box|input field|input box)$","",value)
    names = {identifier(name):key for key,value in labels.items() for name in (value,key)}
    regions = {}
    for item in payload:
        if isinstance(item,dict) and "name" in item and {"left","top","right","bottom"}<=item.keys():
            item = {"label":item["name"],"bbox_2d":[item[k] for k in ("left","top","right","bottom")]}
        label = item.get("label",item.get("name")) if isinstance(item,dict) else None
        if not isinstance(label,str):
            raise ModelError("视觉模型遗漏了控件标签")
        key = names.get(identifier(label))
        rect = item.get("bbox_2d",item.get("bbox",item.get("box")))
        if not key or key in regions:
            raise ModelError("控件标签无法与授权表单唯一对应")
        if not isinstance(rect,list) or len(rect)!=4:
            raise ModelError("视觉模型缺少四个边界坐标")
        if not all(type(n) is int and 0<=n<=1000 for n in rect):
            raise ModelError("控件的归一化坐标越界")
        x,y,right,bottom = [round(v*size[i%2]/1000) for i,v in enumerate(rect)]
        if not (x<right and y<bottom and (right-x)*(bottom-y)<size[0]*size[1]*.2):
            raise ModelError("控件区域为空或过大，无法可靠定位")
        regions[key] = [x,y,right,bottom]
    if not regions:
        raise ModelError("未定位到输入框")
    return regions


def form_regions(hub,image,labels,checkpoint,telemetry=None):
    if hub.vision.backend!="ollama":
        from .model import ModelError
        raise ModelError("表单定位仅使用本机视觉模型")
    result = hub.request("vision","You locate visible controls in a screenshot. Output only JSON.",
        "Locate the "+str(len(labels))+" long white text input rectangles in this image. "
        "Output a JSON list with bbox_2d and label. Use these labels: "+", ".join(labels.values())+
        ". Use normalized 0-1000 coordinates, in [x1,y1,x2,y2] order.",
        image=image,checkpoint=checkpoint,telemetry=telemetry)
    return normalized_boxes(result,image.size,labels)
