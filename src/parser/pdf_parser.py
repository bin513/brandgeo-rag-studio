"""版面感知 PDF 解析器：PyMuPDF 坐标重排 + 原页截图导出 + RapidOCR/VLM 图表文字补全。"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz

from src.config import RAGConfig
from src.models import PageDocument


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text).lower()


def _clean_text(text: str) -> str:
    return "".join(ch for ch in text if not (0xE000 <= ord(ch) <= 0xF8FF)).strip()


def _extract_visual_atoms(page_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """按行内水平间隙切分 Span，再对垂直紧邻且水平对齐的行合并为视觉原子块。"""
    line_frags: list[dict[str, Any]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = sorted(line.get("spans", []), key=lambda s: s.get("bbox", [0])[0])
            seg_text: list[str] = []
            seg_bbox: list[float] | None = None
            seg_font = 0.0

            for span in spans:
                raw_txt = _clean_text(span.get("text", ""))
                if not raw_txt:
                    continue
                sx0, sy0, sx1, sy1 = [float(v) for v in span["bbox"]]
                sfont = float(span.get("size", 0.0))

                if seg_bbox is not None and (sx0 - seg_bbox[2]) > 22.0:
                    joined = "".join(seg_text).strip()
                    if joined:
                        line_frags.append(
                            {
                                "x0": seg_bbox[0],
                                "y0": seg_bbox[1],
                                "x1": seg_bbox[2],
                                "y1": seg_bbox[3],
                                "width": seg_bbox[2] - seg_bbox[0],
                                "max_font": seg_font,
                                "text": joined,
                            }
                        )
                    seg_text = [raw_txt]
                    seg_bbox = [sx0, sy0, sx1, sy1]
                    seg_font = sfont
                else:
                    seg_text.append(raw_txt)
                    if seg_bbox is None:
                        seg_bbox = [sx0, sy0, sx1, sy1]
                    else:
                        seg_bbox[0] = min(seg_bbox[0], sx0)
                        seg_bbox[1] = min(seg_bbox[1], sy0)
                        seg_bbox[2] = max(seg_bbox[2], sx1)
                        seg_bbox[3] = max(seg_bbox[3], sy1)
                    seg_font = max(seg_font, sfont)

            if seg_bbox is not None:
                joined = "".join(seg_text).strip()
                if joined:
                    line_frags.append(
                        {
                            "x0": seg_bbox[0],
                            "y0": seg_bbox[1],
                            "x1": seg_bbox[2],
                            "y1": seg_bbox[3],
                            "width": seg_bbox[2] - seg_bbox[0],
                            "max_font": seg_font,
                            "text": joined,
                        }
                    )

    if not line_frags:
        return []

    # 按 y0 排序，将同一栏内垂直紧邻、水平投影重合度高且字号相近的行片段合并为语义原子块
    line_frags.sort(key=lambda b: (b["y0"], b["x0"]))
    merged: list[dict[str, Any]] = []
    for frag in line_frags:
        placed = False
        for target in reversed(merged):
            dy = frag["y0"] - target["y1"]
            # 超大字号标记（如 01/02/03 章节号）或字号差异过大时不与正文行合并
            if max(target["max_font"], frag["max_font"]) >= 40.0 and abs(target["max_font"] - frag["max_font"]) > 8.0:
                continue
            if abs(target["max_font"] - frag["max_font"]) > 10.0:
                continue
            max_gap = min(target["max_font"], frag["max_font"]) * 0.9 + 8.0
            if dy < -4.0 or dy > max_gap:
                continue
            overlap = min(target["x1"], frag["x1"]) - max(target["x0"], frag["x0"])
            min_w = max(1.0, min(target["width"], frag["width"]))
            # 同段换行或同一卡片紧邻行（避免把横跨不同卡片的同基线文字并到一起）
            if overlap / min_w >= 0.45 and abs(target["x0"] - frag["x0"]) <= 60.0:
                target["x0"] = min(target["x0"], frag["x0"])
                target["y0"] = min(target["y0"], frag["y0"])
                target["x1"] = max(target["x1"], frag["x1"])
                target["y1"] = max(target["y1"], frag["y1"])
                target["width"] = target["x1"] - target["x0"]
                target["max_font"] = max(target["max_font"], frag["max_font"])
                target["text"] = f"{target['text']}\n{frag['text']}"
                placed = True
                break
        if not placed:
            merged.append(dict(frag))
    return merged


def _xy_cut_cards(
    atoms: list[dict[str, Any]], depth: int = 0
) -> list[list[dict[str, Any]]]:
    """基于递归 XY-Cut 投影切分将幻灯片元素拆分为互不串行的有序卡片。"""
    if not atoms:
        return []
    if len(atoms) == 1 or depth >= 5:
        return [sorted(atoms, key=lambda b: (b["y0"], b["x0"]))]

    # 1. 优先尝试 Y-Cut（按全宽水平空白带切分上下区）
    by_y = sorted(atoms, key=lambda b: (b["y0"], b["x0"]))
    y_groups: list[list[dict[str, Any]]] = [[by_y[0]]]
    max_y1 = by_y[0]["y1"]
    for item in by_y[1:]:
        if item["y0"] - max_y1 >= 10.0:
            y_groups.append([item])
        else:
            y_groups[-1].append(item)
        max_y1 = max(max_y1, item["y1"])

    if len(y_groups) > 1:
        out: list[list[dict[str, Any]]] = []
        for grp in y_groups:
            out.extend(_xy_cut_cards(grp, depth + 1))
        return out

    # 2. 若无全宽水平间隙，尝试 X-Cut（按垂直空白带切分左右分栏/多卡片）
    by_x = sorted(atoms, key=lambda b: (b["x0"], b["y0"]))
    x_groups: list[list[dict[str, Any]]] = [[by_x[0]]]
    max_x1 = by_x[0]["x1"]
    for item in by_x[1:]:
        if item["x0"] - max_x1 >= 12.0:
            x_groups.append([item])
        else:
            x_groups[-1].append(item)
        max_x1 = max(max_x1, item["x1"])

    if len(x_groups) > 1:
        out = []
        for grp in x_groups:
            out.extend(_xy_cut_cards(grp, depth + 1))
        return out

    return [sorted(atoms, key=lambda b: (b["y0"], b["x0"]))]


class BrochurePDFParser:
    """通用版面感知品宣 PDF 解析器（章节识别、XY-Cut 重排与 OCR/VLM 补全）。"""

    CHAPTER_TITLES = {
        "01": "01 生成式搜索变革与出海机遇",
        "02": "02 CiteEngine 原生 GEO 技术体系",
        "03": "03 全球化标杆案例与合作模式",
    }
    WATERMARK_TOKENS = {"novapulse", "vs.", "brandgeo"}

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self._ocr_engine: Any = None

    def _get_ocr_engine(self) -> Any:
        if self._ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr_engine = RapidOCR()
        return self._ocr_engine

    def _run_ocr_supplement(self, image_path: Path, native_text: str) -> str:
        """提取 PDF 内嵌图片中未被文字层捕获的信息，自动与原生文本去重。"""
        try:
            ocr = self._get_ocr_engine()
            result, _ = ocr(str(image_path))
        except Exception:
            return ""

        if not result:
            return ""

        norm_native = _normalize_for_dedup(native_text)
        extra_lines: list[str] = []
        seen_norms: set[str] = set()

        for item in result:
            if len(item) < 3:
                continue
            _, text, score = item[0], str(item[1]).strip(), float(item[2])
            if score < 0.72:
                continue
            norm = _normalize_for_dedup(text)
            if len(norm) < 3:
                continue
            # 过滤纯无意义英文噪点或与原生文本重复的片段
            if norm in norm_native or norm in seen_norms:
                continue
            seen_norms.add(norm)
            extra_lines.append(text)

        return "\n".join(extra_lines).strip()

    def _serialize_image_path(self, img_path: Path) -> str:
        """若截图位于工作区内部则返回 POSIX 相对路径，外部临时目录则返回绝对路径。"""
        resolved_img = img_path.resolve()
        resolved_root = self.config.project_root.resolve()
        if resolved_img.is_relative_to(resolved_root):
            return resolved_img.relative_to(resolved_root).as_posix()
        return str(img_path)

    def _run_vlm_supplement(
        self,
        image_path: Path,
        page_num: int,
        page_title: str,
        native_text: str = "",
    ) -> str:
        """可选调用多模态视觉模型对图表/架构/截图密集页进行客观事实补全。"""
        if not (self.config.enable_vlm_enrichment and self.config.has_api_key):
            return ""

        # 跳过封面与目录页，仅对文字较精简的图表/看板密集页启用 VLM 补全
        if page_num == 1 or "目录" in page_title or "目录" in native_text:
            return ""
        if native_text and len(native_text) >= 420:
            return ""

        from openai import OpenAI

        client = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            timeout=45.0,
        )
        b64_img = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        prompt = (
            f"这是{self.config.brand_name}品宣文档第 {page_num} 页（标题：{page_title}）。\n"
            "请仅作为信息提取工具，客观提取页面中图片、截图、表格、饼图或架构图里的可见文字、数字指标、"
            "媒体/品牌名称和流程关系。\n"
            "严格禁止推测、补充图外知识或自行评价，输出简洁分点条目。"
        )
        models_to_try = [self.config.vlm_model, "Qwen/Qwen2.5-VL-7B-Instruct"]
        for model_name in dict.fromkeys(models_to_try):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    temperature=0.0,
                    max_tokens=600,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                )
                content = (resp.choices[0].message.content or "").strip()
                if content:
                    return content
            except Exception:
                continue
        return ""

    def parse(
        self,
        force_reparse: bool = False,
        enable_ocr: bool = True,
        enable_vlm: Optional[bool] = None,
    ) -> list[PageDocument]:
        """解析 PDF 全量页面并持久化缓存至 data/parsed/pages.json。"""
        self.config.ensure_dirs()

        if not force_reparse and self.config.pages_json_path.exists():
            raw = json.loads(self.config.pages_json_path.read_text(encoding="utf-8"))
            return [PageDocument.model_validate(item) for item in raw]

        if not self.config.pdf_path.exists():
            raise FileNotFoundError(f"未找到品宣 PDF 文件: {self.config.pdf_path}")

        use_vlm = self.config.enable_vlm_enrichment if enable_vlm is None else enable_vlm
        doc = fitz.open(self.config.pdf_path)
        pages: list[PageDocument] = []
        current_chapter = "00 品牌概览与核心理念"

        for idx, page in enumerate(doc):
            page_num = idx + 1
            page_dict = page.get_text("dict")
            page_width = float(page.rect.width)
            page_height = float(page.rect.height)
            image_count = len(page.get_images(full=True))

            # 1. 渲染高清原页截图供溯源展示与 OCR
            img_path = self.config.page_images_dir / f"page_{page_num:02d}.png"
            if force_reparse or not img_path.exists():
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
                pix.save(str(img_path))

            # 2. 提取视觉原子块并严格识别章节过渡页（排除目录页）
            raw_blocks = _extract_visual_atoms(page_dict)
            full_raw_text = " ".join(b["text"] for b in raw_blocks)
            markers = [
                b
                for b in raw_blocks
                if b["text"].strip() in self.CHAPTER_TITLES and b["max_font"] >= 40.0
            ]
            is_chapter_cover = len(markers) == 1 and "目录" not in full_raw_text
            if is_chapter_cover:
                marker_num = markers[0]["text"].strip()
                non_marker_candidates = [
                    b
                    for b in raw_blocks
                    if b is not markers[0]
                    and b["text"].strip().lower() not in self.WATERMARK_TOKENS
                ]
                if non_marker_candidates:
                    sub_blk = max(
                        non_marker_candidates, key=lambda b: (b["max_font"], -b["y0"])
                    )
                    subtitle = sub_blk["text"].replace("\n", " ").strip()
                    current_chapter = (
                        f"{marker_num} {subtitle}"
                        if subtitle
                        else self.CHAPTER_TITLES[marker_num]
                    )
                else:
                    current_chapter = self.CHAPTER_TITLES[marker_num]

            # 3. 识别页主标题（顶部字号最大且非纯品牌水印；章节封面页合并序号与副标题）
            title_blk = None
            if is_chapter_cover:
                marker_blk = markers[0]
                non_marker = [
                    b
                    for b in raw_blocks
                    if b is not marker_blk
                    and b["text"].strip().lower() not in self.WATERMARK_TOKENS
                ]
                if non_marker:
                    sub_blk = max(non_marker, key=lambda b: (b["max_font"], -b["y0"]))
                    title_blk = sub_blk
                    page_title = f"{marker_blk['text'].strip()} {sub_blk['text'].replace(chr(10), ' ').strip()}"
                else:
                    page_title = current_chapter
                body_blocks = [
                    b for b in raw_blocks if b is not marker_blk and b is not title_blk
                ]
            else:
                top_candidates = [
                    b
                    for b in raw_blocks
                    if b["y0"] < page_height * 0.28
                    and b["text"].strip().lower() not in self.WATERMARK_TOKENS
                    and b["text"].strip() not in self.CHAPTER_TITLES
                ]
                if top_candidates:
                    title_blk = max(top_candidates, key=lambda b: (b["max_font"], -b["y0"]))
                    page_title = title_blk["text"].replace("\n", " ").strip()
                elif raw_blocks:
                    title_blk = max(raw_blocks, key=lambda b: (b["max_font"], -b["y0"]))
                    page_title = title_blk["text"].replace("\n", " ").strip()
                else:
                    page_title = f"第 {page_num} 页"
                body_blocks = [b for b in raw_blocks if b is not title_blk]

            # 4. 正文 XY-Cut 递归分栏与卡片聚类重排
            card_groups = _xy_cut_cards(body_blocks)
            cards: list[str] = []
            for grp in card_groups:
                card_text = "\n".join(item["text"] for item in grp).strip()
                if card_text:
                    cards.append(card_text)

            native_body = "\n\n".join(cards).strip()
            native_text = f"{page_title}\n\n{native_body}".strip() if native_body else page_title

            # 5. 图片文字 OCR 与可选 VLM 视觉补全
            ocr_supp = ""
            if enable_ocr and image_count > 0:
                ocr_supp = self._run_ocr_supplement(img_path, native_text)

            vlm_supp = ""
            if use_vlm and image_count > 0:
                vlm_supp = self._run_vlm_supplement(
                    img_path, page_num, page_title, native_text=native_text
                )

            merged_parts = [native_text]
            if ocr_supp:
                merged_parts.append(f"[页内图表与截图文字提取]\n{ocr_supp}")
                cards.append(f"[页内图表与截图文字提取]\n{ocr_supp}")
            if vlm_supp:
                merged_parts.append(f"[页内视觉图表结构化补全]\n{vlm_supp}")
                cards.append(f"[页内视觉图表结构化补全]\n{vlm_supp}")

            merged_text = "\n\n".join(p for p in merged_parts if p).strip()

            pages.append(
                PageDocument(
                    page_num=page_num,
                    chapter=current_chapter,
                    page_title=page_title,
                    native_text=native_text,
                    ocr_supplement=ocr_supp,
                    vlm_supplement=vlm_supp,
                    merged_text=merged_text,
                    cards=cards,
                    image_path=self._serialize_image_path(img_path),
                    image_count=image_count,
                )
            )

        doc.close()

        self.config.pages_json_path.write_text(
            json.dumps([p.model_dump() for p in pages], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return pages

    def load_cached_pages(self) -> list[PageDocument]:
        if not self.config.pages_json_path.exists():
            return self.parse(force_reparse=False)
        raw = json.loads(self.config.pages_json_path.read_text(encoding="utf-8"))
        return [PageDocument.model_validate(item) for item in raw]
