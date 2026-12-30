"""Resolve the text source for a standalone Word request before selecting any file tools."""
from dataclasses import dataclass
import re
from typing import Literal

from .documents import WORD_BODY_LIMIT, clean_xml_text
from .model import ModelError
from .routing import routes

WORD_FORMAT = r"(?<![a-z0-9_])(?:word|woed|docx)(?![a-z0-9_])"
_TARGET = re.compile(WORD_FORMAT+r"(?:\s*(?:文档|文件|报告|格式))?|文档",re.I)
_READ_WORD = re.compile(
    r"(介绍|讲解|解释|阅读|读取|解读|分析|查看|提取|概括|总结|概述|汇总)(?:一下|下)?\s*"
    r"(?:(?:[这那][份个篇些]|该|我?(?:发来|上传|选中)的|附件(?:里|中)?的)\s*)?"
    +WORD_FORMAT+r"(?:\s*(?:文档|文件|报告))?",re.I)
_PREFIX = r"(?:(?:请|帮我|给我|为我|麻烦你?|能不能|可以|我想要?|我希望)\s*)*"
_CREATE = re.compile(_PREFIX+r"(创建|新建|生成|制作|生产)\s*(?:一个|一份|个)?\s*(空白的?\s*)?"
                     +WORD_FORMAT+r"\s*(?:文档|文件)?(?:\s*([:：，,])\s*(.*))?\s*[。.!！]?",re.I|re.S)
_ACTION = re.compile(r"创建|新建|生成|生产|制作|撰写|编写|写(?:一|入|到|进|成|在|份|篇)|"
                     r"放置?(?:到|入|进|在)|填(?:入|到|进)|保?存(?:为|成|到|进|入)|(?:导出|输出)到?|"
                     r"整理(?:为|成|到|进)|转(?:换)?(?:成|为)|做(?:成|一份|个|一个)|复制到|添加到|插入|"
                     r"发我|给我(?=一[份个篇]|个|关于|word|docx|文档)",re.I)
_REFERENCE = re.compile(r"上面|上文|上述|上一?[个条轮次]|前面|刚才|刚刚|刚生成|刚创建|之前|先前|"
                        r"你的?(?:回答|回复|答案|生成的|写的)|(?:以上|这些|[这那]段|这份|这篇|刚才的)(?:文字|内容|文本|回答|回复|话)|"
                        r"把这[些个]|将这[些个]")
# Explicit source/side-effect requests belong to the existing evidence and permission paths.
_SOURCE = re.compile(r"附件|上传|文件夹|工作区|所选|指定文件|原文件|源文件|本地文件|目录(?:中|下|里)|"
                     r"读取|读完|阅读|提取|查重|重命名|移动文件|删除|覆盖|窗口|扫描件|"
                     r"(?:我发的|这篇|这份|上述|已读|总结|根据|汇总|分析|解读).{0,12}论文|"
                     r"图片(?!识别|分类)|截图|照片|图像(?!识别|分类|生成|处理)|幻灯片|表格|"
                     r"(?<![a-z])(?:pdf|xlsx?|excel|pptx?|powerpoint|mcp)(?![a-z])|"
                     r"(?:这份|那份|前面|上面|刚才|这些|之前|上述|上一份|原有|已有)(?:的|发的|已读的)?(?:文件|资料|文档)|"
                     r"(?:总结|分析|汇总|整理|根据).{0,12}(?:文件|材料|资料|文档内容)|"
                     r"(?:总结|分析|汇总)(?:这份|这些|该)?文档|\.(?:docx?|txt|csv|md)(?![a-z0-9_])",re.I)
_ADVICE = re.compile(r"^(?:请|请问|帮我|告诉我|你能告诉我)?(?:如何|怎么|为什么|怎样|能否教我|教我|什么是)|"
                     r"(?:不要|不用|别|禁止|无需|不想|不能)\s*(?:再|帮我|给我)?(?:创建|新建|生成|制作|写[入在进到]|导出|放置?[到在入进]|保存|做成|转成)|"
                     r"只(?:需|要)?(?:回答|解释|展示|显示)")
_FILLERS = re.compile(r"请|帮我|给我|为我|麻烦你?|然后|接着|并且|继续|直接|一下|可以|能不能|把它|将它|"
                      r"一[个份篇]|这[个份篇]|那个|空白|文字|文本|内容|回答|答案|回复|结果|正文|"
                      r"保存|输出|格式|形式|版本?|报告|文件|里面|里边|文中|去$|[个份篇中里的在把到将为成下以进再也并吗吧呢]")
_DRAFT_ERROR = re.compile(r"^(?:很抱歉|抱歉|对不起|我(?:目前|暂时)?(?:不能|无法|没法|没有权限)|"
                          r"作为(?:一个|一款)?(?:AI|人工智能)|请(?:先)?(?:提供|上传|告诉我|添加)|"
                          r"(?:已|已经|成功)(?:为你|为您)?(?:创建|生成|保存).{0,10}(?:文件|文档|Word))",re.I)
_FILE_GUIDE = re.compile(r"(?:打开|启动|新建|保存|点击|复制到|粘贴到)\s*(?:一个|你的|您的)?\s*(?:Microsoft\s*)?Word|"
                         r"(?:Word|文档).{0,24}(?:以下步骤|操作步骤|步骤如下|按以下方式)",re.I)
_CUT = " \r\n\t，,。；;、：:！!？?"
_TOPIC = re.compile(r"(?:文档|里边|里面?|内|中)?\s*(?:请|帮我|给我|关于|介绍|讲解|说明|写|分析|总结|阅读|根据|包含|主题|用来|用于|内容.{0,3}关于)")


@dataclass(frozen=True)
class WordRequest:
    kind: Literal["literal","answer","draft","blank"]
    title: str = ""
    body: str = ""


def delivery_prompt(prompt,files):
    """A Word attachment being read doesn't specify the output format."""
    if any(name.lower().endswith(".docx") for name in files):
        return _READ_WORD.sub(r"\1文档",prompt)
    return prompt


def word_advice(prompt):
    """Instructions about how to create a document don't authorize a file operation."""
    return bool(_TARGET.search(prompt) and (_ADVICE.search(prompt.strip()) or
                re.search(r"(?:Word|文档|docx).{0,5}(?:怎么|如何|怎样)(?:创建|生成|导出|保存|写入)",prompt,re.I)
                or not _ACTION.search(prompt) and re.match(_PREFIX+r"(?:介绍|讲解|解释|说说|了解)",prompt)))


def word_request(prompt):
    """A literal, a reference to a completed answer, or a new subject. Never infer file inputs."""
    prompt = prompt.strip()
    if not _TARGET.search(prompt):
        return None
    matched = _CREATE.fullmatch(prompt)
    if matched and not (matched[4] and _TOPIC.match(matched[4]) and
                        (matched[3] in ("，",",") or matched[4].startswith("主题"))):
        _,blank,_,body = matched.groups()
        if body is None:
            return WordRequest("blank" if blank else "answer")
        body = clean_xml_text(body)
        title = ""
        header = re.match(r"标题(?:是|为|[:：])\s*([^\n，,；;]{1,120})(?:[\n，,；;]+(.*)|$)",body,re.S)
        if header:
            title,body = header.group(1).strip(),header.group(2) or ""
        return WordRequest("literal",title,re.sub(r"^\s*(?:正文|内容)(?:是|为|[:：])\s*","",body,count=1))
    compact = re.sub(r"\s+","",prompt)
    if not _ACTION.search(compact) or word_advice(prompt) or _SOURCE.search(prompt):
        return None
    if not re.search(WORD_FORMAT,prompt,re.I):
        tail = compact.rsplit("文档",1)[-1]
        if not (_TOPIC.match(tail) or re.fullmatch(r"(?:里面?|内|中)?(?:[。！!？?,，.].*)?",tail)):
            return None
    if _REFERENCE.search(compact):
        return WordRequest("answer")
    rest = _TARGET.sub("",prompt)
    rest = re.sub(r"[\s，。！？,.!?:：、；;]+","",rest)
    if not _FILLERS.sub("",_ACTION.sub("",rest)):
        return WordRequest("answer")
    return WordRequest("draft")


def checked_reply(text):
    if not isinstance(text,str):
        raise ModelError("Word 正文必须是完整文本，未创建文件")
    text = clean_xml_text(text).replace("\r\n","\n").replace("\r","\n")
    if not text.strip():
        raise ModelError("未收到可写入的 Word 正文，请提供具体内容或重新生成")
    if len(text)>WORD_BODY_LIMIT:
        raise ModelError(f"Word 正文超过 {WORD_BODY_LIMIT} 字符，请分段导出")
    return text


def draft_subject(prompt):
    """Separate what to write from delivery wording, which can elicit a Word tutorial."""
    target = _TARGET.search(prompt)
    left = prompt[:target.start()].strip(_CUT)
    right = re.sub(r"^(?:里边|里面?|[内中](?=$|写|放|介绍))","",prompt[target.end():].strip(_CUT)).strip(_CUT)
    left = re.sub(r"(?:[一1][份个篇]|这个|这份|个)?\s*$","",left)
    left = re.sub(r"(?:"+_ACTION.pattern+r")(?:成|为)?\s*$","",left).rstrip(_CUT)
    left = re.sub(r"(?:把|将)[它其]?$","",left).rstrip(_CUT)
    left = re.sub(r"(?:然后|接着|并且?|再|最后|的|请?[用以])$","",left).rstrip(_CUT)
    left = re.sub(r"^"+_PREFIX+r"(?:先)?(?:把|将|生成|生产|创建|撰写|编写|制作|写|做)?\s*"
                  r"(?:[一1][份篇个]|个)?\s*(?:关于)?","",left).strip(_CUT)
    right = re.sub(r"^(?:的?(?:格式|形式)?(?:发给我|给我|输出|导出)|的?格式|文档(?=介绍|讲解|说明)|主题[为是：:])","",right).strip(_CUT)
    subject = "，".join(filter(None,[left,right]))
    if "人工智能" not in subject:
        subject = re.sub(r"(?<![A-Za-z0-9])ai(?![A-Za-z0-9])","人工智能（AI）",subject,flags=re.I)
    if not subject:
        raise ModelError("请说明 Word 正文要写的主题")
    return subject


def draft_parts(answer,subject):
    """Only text is taken from a model. It cannot choose a path, a tool or approval."""
    text = checked_reply(answer).strip()
    if (_DRAFT_ERROR.match(text) or
            not re.search(r"word|文档",subject,re.I) and _FILE_GUIDE.search(text)):
        raise ModelError("模型返回了说明或拒绝信息，未得到可用的 Word 正文，请补充主题后重试")
    first,_,rest = text.partition("\n")
    title = re.sub(r"^(?:#+\s*|标题\s*[:：]\s*)","",first).strip().strip("*").strip()
    if 0<len(title)<=80 and rest.strip() and not re.search(r"[。！？；：]$",title):
        body = re.sub(r"^正文\s*[:：]\s*","",rest.strip())
        if _DRAFT_ERROR.match(body):
            raise ModelError("模型没有提供可用的 Word 正文，请补充主题后重试")
        return title,checked_reply(body)
    if len(text)<12 or text.startswith(("#","标题：","标题:")) and not rest.strip():
        raise ModelError("模型仅返回了标题或过短的回答，未创建空白文档")
    # Some small models omit the requested heading. Use only a short standalone
    # topic as a title, never the full instruction or the first line of a paragraph.
    topic = re.sub(r"^(?:请|介绍一下|介绍|讲解|解释|关于)\s*","",subject).strip()
    if not re.fullmatch(r"[\w（）() .+、-]{1,36}",topic) or "标题" in topic:
        topic = ""
    return topic,text


def compose(agent,prompt,selection,checkpoint,telemetry,progress):
    """Use the configured text route for content only, with no history or document data."""
    subject = draft_subject(prompt)
    choices = routes(agent,prompt,selection)
    if not choices or choices[0].profile.backend=="off":
        raise ModelError("撰写新内容需要启用文本模型。也可以直接发送「创建 Word 文档：正文：…」")
    for attempt,choice in enumerate(choices[:2]):
        checkpoint()
        profile = choice.profile
        progress(choice)
        length = min(600,max(40,profile.tokens//2))
        instruction = (
            "你是一名专业作者。根据给定主题写一篇可以独立阅读的短文，直接输出文章，不要对话、客套话或操作说明。"
            "第一行只写简明标题，从第二行开始分段写正文，不加标题或正文标签，不使用 Markdown 标记。"
            "使用用户要求的语言，默认中文。先写出主题的全称和定义，再用例子解释其原理与应用。"
            f"如未指定长度，正文约 {length} 字，结尾完整。")
        try:
            answer = agent.models.request(choice.role,instruction,"文章主题与要求："+subject,profile_override=profile,
                external=profile.backend=="openai",checkpoint=checkpoint,telemetry=telemetry)
            checkpoint()
            return draft_parts(answer,subject)
        except ModelError:
            if attempt or len(choices)<2 or not agent.limits.retries:
                raise
