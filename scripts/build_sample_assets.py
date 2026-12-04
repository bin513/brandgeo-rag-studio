"""合成 BrandGEO 示例资产：双版透明 Logo 与 16 页 16:9 虚构品牌画册（星澜智寻 NovaPulse）。"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Iterable

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"
DATA_DIR = PROJECT_ROOT / "data"

FONT_BOLD_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
FONT_LIGHT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
FONT_LATIN_PATH = "/System/Library/Fonts/Avenir Next.ttc"

PAGE_W = 960.0
PAGE_H = 540.0

# 颜色体系（0-1 RGB）
C_NAVY = (15 / 255, 23 / 255, 42 / 255)        # #0F172A
C_SLATE_900 = (15 / 255, 23 / 255, 42 / 255)
C_SLATE_700 = (51 / 255, 65 / 255, 85 / 255)   # #334155
C_SLATE_500 = (100 / 255, 116 / 255, 139 / 255)
C_SLATE_200 = (226 / 255, 232 / 255, 240 / 255)
C_SLATE_100 = (241 / 255, 245 / 255, 249 / 255)
C_BG_LIGHT = (248 / 255, 250 / 255, 252 / 255) # #F8FAFC
C_WHITE = (1.0, 1.0, 1.0)
C_INDIGO = (30 / 255, 64 / 255, 175 / 255)     # #1E40AF
C_INDIGO_DEEP = (23 / 255, 37 / 255, 84 / 255) # #172554
C_INDIGO_SOFT = (239 / 255, 246 / 255, 255 / 255)
C_CYAN = (2 / 255, 132 / 255, 199 / 255)       # #0284C7
C_CYAN_BRIGHT = (56 / 255, 189 / 255, 248 / 255)
C_CYAN_SOFT = (224 / 255, 242 / 255, 254 / 255)
C_EMERALD = (5 / 255, 150 / 255, 105 / 255)
C_EMERALD_SOFT = (236 / 255, 253 / 255, 245 / 255)
C_ROSE = (225 / 255, 29 / 255, 72 / 255)
C_ROSE_SOFT = (255 / 255, 241 / 255, 242 / 255)


def _pil_font(size: int, bold: bool = True, latin: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_LATIN_PATH if latin else (FONT_BOLD_PATH if bold else FONT_LIGHT_PATH)
    return ImageFont.truetype(path, size)


def _draw_starburst(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r_outer: float,
    r_inner: float,
    primary_rgba: tuple[int, int, int, int],
    accent_rgba: tuple[int, int, int, int],
) -> None:
    """绘制四芒星脉冲图标 + 环绕脉冲弧。"""
    # 外圈圆环
    ring_r = r_outer * 1.18
    stroke = max(4, int(r_outer * 0.14))
    draw.arc(
        [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
        start=25,
        end=245,
        fill=accent_rgba,
        width=stroke,
    )
    draw.arc(
        [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
        start=270,
        end=355,
        fill=primary_rgba,
        width=stroke,
    )

    # 8 顶点四芒星
    pts: list[tuple[float, float]] = []
    for i in range(8):
        angle = math.radians(i * 45 - 90)
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(pts, fill=primary_rgba)

    # 中心脉冲点
    dot_r = r_inner * 0.55
    draw.ellipse(
        [cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r],
        fill=accent_rgba,
    )


def build_logos() -> tuple[Path, Path]:
    """生成透明底双版 Logo（280x64），使用 4x 超采样保证边缘锐利。"""
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    scale = 4
    w, h = 280 * scale, 64 * scale

    configs = [
        {
            "filename": "brand_logo_light.png",
            "primary": (30, 64, 175, 255),     # 深靛蓝 #1E40AF
            "accent": (2, 132, 199, 255),      # 电光青 #0284C7
            "text_main": (15, 23, 42, 255),    # 深海军蓝 #0F172A
            "text_sub": (30, 64, 175, 255),
            "pill_bg": (224, 242, 254, 255),
        },
        {
            "filename": "brand_logo_dark.png",
            "primary": (248, 250, 252, 255),   # 亮白 #F8FAFC
            "accent": (56, 189, 248, 255),     # 亮青 #38BDF8
            "text_main": (248, 250, 252, 255),
            "text_sub": (56, 189, 248, 255),
            "pill_bg": (30, 58, 138, 210),
        },
    ]

    paths: list[Path] = []
    for cfg in configs:
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        _draw_starburst(
            draw,
            cx=128,
            cy=h / 2,
            r_outer=72,
            r_inner=24,
            primary_rgba=cfg["primary"],
            accent_rgba=cfg["accent"],
        )

        f_main = _pil_font(96, bold=True)
        f_geo = _pil_font(66, bold=True)

        draw.text((236, 74), "NovaPulse", font=f_main, fill=cfg["text_main"])
        # GEO 徽章
        pill_box = [780, 66, 998, 190]
        draw.rounded_rectangle(pill_box, radius=28, fill=cfg["pill_bg"], outline=cfg["accent"], width=5)
        draw.text((818, 92), "GEO", font=f_geo, fill=cfg["text_sub"])

        out_img = img.resize((280, 64), Image.Resampling.LANCZOS)
        out_path = STATIC_DIR / cfg["filename"]
        out_img.save(out_path, format="PNG")
        paths.append(out_path)

    return paths[0], paths[1]


def _img_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_p6_chart_png() -> bytes:
    """P6 内嵌 PNG 数据柱状图：大号清晰文字供 RapidOCR 识别。"""
    w, h = 1120, 620
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 卡片底框
    draw.rounded_rectangle([8, 8, w - 8, h - 8], radius=24, fill=(248, 250, 252), outline=(203, 213, 225), width=3)
    draw.text((48, 32), "生成式 AI 导流跨境独立站核心增长指标", font=_pil_font(34), fill=(15, 23, 42))
    draw.text((48, 80), "NovaPulse Cross-Border GEO Benchmark Report", font=_pil_font(22), fill=(100, 116, 139))

    metrics = [
        {"label": "6.5x 流量", "sub": "独立站高意向流量", "ratio": 0.68, "color": (30, 64, 175)},
        {"label": "11x 转化", "sub": "海外询盘转化率", "ratio": 0.92, "color": (2, 132, 199)},
        {"label": "68% 采纳率", "sub": "买家 AI 选品采纳", "ratio": 0.76, "color": (14, 165, 233)},
        {"label": "4.2万亿", "sub": "2027 导购规模 USD", "ratio": 0.85, "color": (15, 118, 110)},
    ]

    base_y = 480
    top_y = 170
    max_bar_h = base_y - top_y
    bar_w = 170
    gap = 68
    start_x = 92

    # 水平网格线
    for i in range(4):
        gy = top_y + int(max_bar_h * i / 3)
        draw.line([(60, gy), (w - 60, gy)], fill=(226, 232, 240), width=2)

    f_val = _pil_font(34)
    f_sub = _pil_font(23)

    for idx, m in enumerate(metrics):
        x0 = start_x + idx * (bar_w + gap)
        x1 = x0 + bar_w
        bh = int(max_bar_h * m["ratio"])
        y0 = base_y - bh
        draw.rounded_rectangle([x0, y0, x1, base_y], radius=16, fill=m["color"])
        # 顶部大号白字/深字，确保 OCR 清晰可辨
        draw.text((x0 + 6, y0 - 46), m["label"], font=f_val, fill=m["color"])
        draw.text((x0, base_y + 18), m["sub"], font=f_sub, fill=(51, 65, 85))

    return _img_to_bytes(img)


def build_p11_dashboard_png() -> bytes:
    """P11 内嵌 PNG 看板图：CiteRadar 全链路 AI 可见性监控台。"""
    w, h = 1120, 620
    img = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([10, 10, w - 10, h - 10], radius=24, fill=(15, 23, 42), outline=(56, 189, 248), width=3)
    draw.text((44, 34), "CiteRadar 全链路 AI 可见性监控看板", font=_pil_font(34), fill=(248, 250, 252))
    draw.text((44, 80), "Real-time Multi-Engine Citation & Share-of-Voice Telemetry", font=_pil_font(20), fill=(148, 163, 184))

    # 3 张顶栏核心指标卡
    cards = [
        ("AI 答案提及份额 SoV 实时追踪", "46.8%", "主流引擎首位推荐占比"),
        ("结构化事实引用准确率 99.2%", "99.2%", "JSON-LD 校验一致率"),
        ("7×24小时跨模型声量预警", "7x24h", "异常降权自动告警"),
    ]
    cw = 324
    for i, (title, big, sub) in enumerate(cards):
        cx0 = 44 + i * (cw + 28)
        cy0 = 132
        draw.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + 186], radius=18, fill=(30, 41, 59), outline=(51, 65, 85), width=2)
        draw.text((cx0 + 18, cy0 + 20), title, font=_pil_font(20), fill=(56, 189, 248))
        draw.text((cx0 + 18, cy0 + 68), big, font=_pil_font(48), fill=(255, 255, 255))
        draw.text((cx0 + 18, cy0 + 138), sub, font=_pil_font(20), fill=(148, 163, 184))

    # 底部引擎份额横向条形图
    draw.rounded_rectangle([44, 344, w - 44, 580], radius=18, fill=(30, 41, 59), outline=(51, 65, 85), width=2)
    draw.text((68, 362), "跨引擎品牌答案可见性分布 (Share of Voice)", font=_pil_font(24), fill=(248, 250, 252))
    engines = [
        ("ChatGPT Search", 0.84, "84%", (56, 189, 248)),
        ("Perplexity Pro", 0.78, "78%", (34, 211, 238)),
        ("DeepSeek / Qwen", 0.72, "72%", (96, 165, 250)),
    ]
    for idx, (ename, ratio, pct, col) in enumerate(engines):
        ey = 414 + idx * 52
        draw.text((68, ey), ename, font=_pil_font(22), fill=(226, 232, 240))
        bar_x0 = 310
        bar_max = 640
        draw.rounded_rectangle([bar_x0, ey + 4, bar_x0 + bar_max, ey + 28], radius=10, fill=(51, 65, 85))
        draw.rounded_rectangle([bar_x0, ey + 4, bar_x0 + int(bar_max * ratio), ey + 28], radius=10, fill=col)
        draw.text((bar_x0 + bar_max + 24, ey), pct, font=_pil_font(24), fill=col)

    return _img_to_bytes(img)


def build_p13_attribution_png() -> bytes:
    """P13 内嵌 PNG 归因看板图：包含大号清晰 VoltPeak / 26,480 / USD 31,250 / TOP 1。"""
    w, h = 1120, 620
    img = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([8, 8, w - 8, h - 8], radius=24, fill=(15, 23, 42), outline=(56, 189, 248), width=3)
    draw.text((48, 34), "VoltPeak AI Search Attribution", font=_pil_font(38), fill=(255, 255, 255))
    draw.text((48, 84), "North America Portable Power Station · CiteEngine Deployment", font=_pil_font(22), fill=(148, 163, 184))

    # TOP 1 徽章
    draw.rounded_rectangle([880, 36, 1068, 100], radius=18, fill=(2, 132, 199))
    draw.text((918, 48), "TOP 1", font=_pil_font(36), fill=(255, 255, 255))

    # 3 个大字号指标卡
    kpis = [
        ("26,480 AI Sessions", "月度 AI 搜索引流会话"),
        ("USD 31,250 Revenue", "单月可归因 AI 订单额"),
        ("+42% Sales Growth", "AI 渠道销售额增长"),
    ]
    kw = 322
    for i, (val, label) in enumerate(kpis):
        kx0 = 48 + i * (kw + 28)
        ky0 = 142
        draw.rounded_rectangle([kx0, ky0, kx0 + kw, ky0 + 168], radius=18, fill=(30, 41, 59), outline=(56, 189, 248), width=2)
        draw.text((kx0 + 18, ky0 + 28), val, font=_pil_font(28), fill=(56, 189, 248))
        draw.text((kx0 + 18, ky0 + 96), label, font=_pil_font(22), fill=(226, 232, 240))

    # 底部趋势折线图
    draw.rounded_rectangle([48, 336, w - 48, 578], radius=18, fill=(30, 41, 59), outline=(51, 65, 85), width=2)
    draw.text((76, 356), "VoltPeak AI 推荐流量与营收增长曲线 (W1 - W8)", font=_pil_font(24), fill=(248, 250, 252))
    pts = [(90, 536), (220, 512), (350, 484), (480, 466), (610, 434), (740, 408), (870, 386), (1010, 366)]
    draw.line(pts, fill=(56, 189, 248), width=6)
    for px, py in pts:
        draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(255, 255, 255), outline=(2, 132, 199), width=3)

    return _img_to_bytes(img)


class SlideBuilder:
    """基于 PyMuPDF 的 16:9 矢量文字 + 图表画册绘制器。"""

    def __init__(self) -> None:
        self.doc = fitz.open()

    def new_page(self, dark: bool = False) -> fitz.Page:
        page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_font(fontname="heiti_m", fontfile=FONT_BOLD_PATH)
        page.insert_font(fontname="heiti_l", fontfile=FONT_LIGHT_PATH)
        bg = C_NAVY if dark else C_BG_LIGHT
        page.draw_rect(fitz.Rect(0, 0, PAGE_W, PAGE_H), color=None, fill=bg)
        return page

    def add_chrome(self, page: fitz.Page, page_num: int, eyebrow: str, dark: bool = False) -> None:
        """绘制页眉标签与页脚编号（页脚位于底部，不干扰顶部标题识别）。"""
        if not dark:
            page.draw_rect(fitz.Rect(0, 0, PAGE_W, 4), color=None, fill=C_INDIGO)
        tag_color = C_CYAN_BRIGHT if dark else C_CYAN
        page.insert_text(
            fitz.Point(44, 28),
            eyebrow,
            fontname="heiti_m",
            fontsize=10,
            color=tag_color,
        )
        foot_color = (148 / 255, 163 / 255, 184 / 255) if dark else C_SLATE_500
        page.insert_text(
            fitz.Point(44, PAGE_H - 18),
            "星澜智寻 NovaPulse · CiteEngine GEO Whitepaper",
            fontname="heiti_l",
            fontsize=9,
            color=foot_color,
        )
        page.insert_text(
            fitz.Point(PAGE_W - 76, PAGE_H - 18),
            f"P{page_num:02d}",
            fontname="heiti_m",
            fontsize=9,
            color=foot_color,
        )

    def add_title(self, page: fitz.Page, title: str, dark: bool = False) -> None:
        col = C_WHITE if dark else C_SLATE_900
        page.insert_textbox(
            fitz.Rect(44, 42, PAGE_W - 44, 92),
            title,
            fontname="heiti_m",
            fontsize=24,
            color=col,
            lineheight=1.2,
        )
        line_col = (51 / 255, 65 / 255, 85 / 255) if dark else C_SLATE_200
        page.draw_line(fitz.Point(44, 96), fitz.Point(PAGE_W - 44, 96), color=line_col, width=1.2)

    def draw_card_box(
        self,
        page: fitz.Page,
        rect: fitz.Rect,
        fill: tuple[float, float, float] = C_WHITE,
        border: tuple[float, float, float] | None = C_SLATE_200,
        accent_top: tuple[float, float, float] | None = None,
    ) -> None:
        page.draw_rect(rect, color=border, fill=fill, width=1.0 if border else 0, radius=0.04)
        if accent_top is not None:
            bar = fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + 5)
            page.draw_rect(bar, color=None, fill=accent_top)

    def build_all(self, out_pdf: Path) -> None:
        self._p1_cover()
        self._p2_team()
        self._p3_toc()
        self._p4_ch1()
        self._p5_search_landscape()
        self._p6_cross_border_chart()
        self._p7_risk_vs_compliance()
        self._p8_ch2()
        self._p9_geo_vs_seo()
        self._p10_four_modules()
        self._p11_citeradar_dashboard()
        self._p12_ch3()
        self._p13_voltpeak_case()
        self._p14_anonymous_odm()
        self._p15_anonymous_consumer_industrial()
        self._p16_cooperation_modes()

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        self.doc.subset_fonts()
        self.doc.save(out_pdf, garbage=4, deflate=True)
        self.doc.close()

    def _p1_cover(self) -> None:
        p = self.new_page(dark=True)
        # 几何装饰条
        p.draw_rect(fitz.Rect(0, 0, 14, PAGE_H), color=None, fill=C_CYAN_BRIGHT)
        p.draw_circle(fitz.Point(840, 140), 170, color=(30 / 255, 64 / 255, 175 / 255), fill=(23 / 255, 37 / 255, 84 / 255), width=2)
        p.draw_circle(fitz.Point(840, 140), 105, color=C_CYAN, fill=None, width=1.5)

        p.insert_text(fitz.Point(56, 76), "2026 GENERATIVE ENGINE OPTIMIZATION WHITEPAPER", fontname="heiti_m", fontsize=11, color=C_CYAN_BRIGHT)
        p.insert_textbox(
            fitz.Rect(56, 118, 760, 260),
            "星澜智寻 NovaPulse：CiteEngine 原生生成式引擎优化平台",
            fontname="heiti_m",
            fontsize=32,
            color=C_WHITE,
            lineheight=1.25,
        )
        p.insert_textbox(
            fitz.Rect(56, 278, 760, 340),
            "让可信品牌事实成为生成式 AI 的首选引用源",
            fontname="heiti_l",
            fontsize=18,
            color=C_CYAN_BRIGHT,
            lineheight=1.35,
        )
        p.draw_line(fitz.Point(56, 390), fitz.Point(520, 390), color=C_CYAN, width=1.5)
        p.insert_textbox(
            fitz.Rect(56, 412, 760, 470),
            "https://novapulse.example.com | hello@novapulse.example.com",
            fontname="heiti_m",
            fontsize=14,
            color=(203 / 255, 213 / 255, 225 / 255),
        )

    def _p2_team(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 2, "00 · BRAND OVERVIEW & LEADERSHIP")
        self.add_title(p, "品牌使命与核心创始团队")

        # 使命横幅
        self.draw_card_box(p, fitz.Rect(44, 114, 916, 188), fill=C_INDIGO_SOFT, border=C_INDIGO)
        p.insert_textbox(
            fitz.Rect(64, 126, 896, 178),
            "品牌使命：构建可验证、结构化、机器可读的第一方品牌事实底座，帮助全球化企业赢得生成式 AI 搜索时代的权威推荐与长期信任。",
            fontname="heiti_m",
            fontsize=14,
            color=C_INDIGO_DEEP,
            lineheight=1.35,
        )

        # 左：林知远；右：苏沐晴（间距 40pt）
        c1 = fitz.Rect(44, 210, 458, 404)
        c2 = fitz.Rect(502, 210, 916, 404)
        self.draw_card_box(p, c1, accent_top=C_INDIGO)
        self.draw_card_box(p, c2, accent_top=C_CYAN)

        p.insert_textbox(
            fitz.Rect(64, 228, 438, 390),
            "林知远 博士（Dr. Zhiyuan Lin）创始人 & CEO\n深耕人工智能信息检索、知识图谱与多语言语义搜索架构十余年，主导设计 CiteEngine 原生 GEO 双通道语义引擎，推动企业级可信事实图谱落地。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.45,
        )
        p.insert_textbox(
            fitz.Rect(522, 228, 896, 390),
            "苏沐晴 博士（Dr. Muqing Su）联合创始人 & CTO\n分布式大模型检索系统与 Schema 结构化工程专家，主导研发 CiteRadar 全链路跨模型可见性监控平台，保障多源事实引证准确率。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.45,
        )

        # 底部两项权威背书
        k1 = fitz.Rect(44, 424, 458, 496)
        k2 = fitz.Rect(502, 424, 916, 496)
        self.draw_card_box(p, k1, fill=C_WHITE)
        self.draw_card_box(p, k2, fill=C_WHITE)
        p.insert_textbox(
            fitz.Rect(64, 438, 438, 484),
            "研发团队占比 78% · 核心成员来自检索算法与知识工程一线团队",
            fontname="heiti_m",
            fontsize=14,
            color=C_INDIGO,
        )
        p.insert_textbox(
            fitz.Rect(522, 438, 896, 484),
            "累计获 15+ 科技与商业媒体合规技术专题报道与行业方法论引用",
            fontname="heiti_m",
            fontsize=14,
            color=C_CYAN,
        )

    def _p3_toc(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 3, "00 · CONTENTS")
        self.add_title(p, "白皮书目录 · 核心章节索引")

        items = [
            ("01 生成式搜索变革与出海机遇", "全球 AI 搜索入口月活格局、跨境独立站流量转化增长与合规信源治理（P04 – P07）"),
            ("02 CiteEngine 原生 GEO 技术体系", "GEO 与传统 SEO 架构对比、四大核心技术模块及 CiteRadar 监控台（P08 – P11）"),
            ("03 全球化标杆案例与合作模式", "北美储能 VoltPeak 与匿名 B2B/消费电子客户实证，三大灵活交付体系（P12 – P16）"),
        ]
        for idx, (ch_title, ch_desc) in enumerate(items):
            y0 = 128 + idx * 124
            rect = fitz.Rect(44, y0, 916, y0 + 102)
            self.draw_card_box(p, rect, fill=C_WHITE, border=C_SLATE_200, accent_top=C_INDIGO if idx % 2 == 0 else C_CYAN)
            p.insert_textbox(
                fitz.Rect(68, y0 + 18, 890, y0 + 92),
                f"{ch_title}\n{ch_desc}",
                fontname="heiti_m",
                fontsize=15,
                color=C_SLATE_900,
                lineheight=1.5,
            )

    def _chapter_cover(self, page_num: int, marker: str, subtitle: str, desc: str) -> None:
        p = self.new_page(dark=True)
        self.add_chrome(p, page_num, f"CHAPTER {marker}", dark=True)
        p.draw_rect(fitz.Rect(56, 120, 180, 126), color=None, fill=C_CYAN_BRIGHT)
        # 独立大字号块 >= 44pt，内容严格为 "01"/"02"/"03"
        p.insert_text(
            fitz.Point(56, 212),
            marker,
            fontname="heiti_m",
            fontsize=72,
            color=C_CYAN_BRIGHT,
        )
        # 独立副标题块
        p.insert_textbox(
            fitz.Rect(56, 250, 880, 330),
            subtitle,
            fontname="heiti_m",
            fontsize=32,
            color=C_WHITE,
            lineheight=1.25,
        )
        p.insert_textbox(
            fitz.Rect(56, 354, 820, 420),
            desc,
            fontname="heiti_l",
            fontsize=15,
            color=(203 / 255, 213 / 255, 225 / 255),
            lineheight=1.45,
        )

    def _p4_ch1(self) -> None:
        self._chapter_cover(
            4,
            "01",
            "生成式搜索变革与出海机遇",
            "当全球买家从关键词点击转向对话式直接采购，品牌可信事实正在取代传统外链排名。",
        )

    def _p5_search_landscape(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 5, "01 · GENERATIVE SEARCH LANDSCAPE")
        self.add_title(p, "全球生成式搜索入口月活格局")

        # 3 张独立卡片，水平间距 40pt >= 36pt，内部垂直间距 <= 6pt 确保 XY-Cut 准确切分为 3 张互不串行卡片
        cards = [
            (
                C_INDIGO,
                "ChatGPT Search",
                "月度访问量达 38.4亿",
                "全球覆盖面最广的生成式检索入口，直接影响欧美消费者与企业采购者的品牌初筛、对比总结与官网跳转。",
            ),
            (
                C_CYAN,
                "Perplexity",
                "月度精准商业问询达 4.6亿",
                "主打带权威信源引用的深度研究引擎，高频检索独立站技术白皮书、参数对比表与第三方垂直评测。",
            ),
            (
                C_EMERALD,
                "同义千问 等主流中文助手",
                "月度选品问询达 3.2亿",
                "覆盖国内与跨境中文商家及消费选品决策场景，多轮对话直接输出结构化推荐品牌清单与采购理由。",
            ),
        ]
        card_w = 264.0
        gap = 40.0
        for i, (accent, name, kpi, desc) in enumerate(cards):
            x0 = 44.0 + i * (card_w + gap)
            rect = fitz.Rect(x0, 124, x0 + card_w, 480)
            self.draw_card_box(p, rect, accent_top=accent)
            p.insert_textbox(
                fitz.Rect(x0 + 18, 146, x0 + card_w - 18, 460),
                f"{name}\n{kpi}\n{desc}",
                fontname="heiti_m",
                fontsize=14,
                color=C_SLATE_900,
                lineheight=1.55,
            )

    def _p6_cross_border_chart(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 6, "01 · CROSS-BORDER GROWTH IMPACT")
        self.add_title(p, "生成式 AI 重塑跨境采购与独立站增长")

        # 左侧核心正文区 + 右侧内嵌 PNG 柱状图
        left = fitz.Rect(44, 120, 384, 488)
        self.draw_card_box(p, left, fill=C_WHITE, accent_top=C_INDIGO)
        p.insert_textbox(
            fitz.Rect(62, 142, 366, 470),
            "AI 搜索导流带动独立站高意向流量增长 6.5倍，询盘转化率提升 11倍，海外买家 AI 选品采纳率达 68%，2027 年全球生成式导购交易额预计达 USD 4.2万亿。\n\n与传统泛流量广告不同，通过生成式引擎问答筛选进入品牌独立站的访客已完成前期需求对齐，具备更明确的规格匹配度与采购预算。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.55,
        )

        chart_bytes = build_p6_chart_png()
        p.insert_image(fitz.Rect(410, 120, 916, 488), stream=chart_bytes, keep_proportion=True)

    def _p7_risk_vs_compliance(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 7, "01 · GOVERNANCE & COMPLIANCE")
        self.add_title(p, "黑帽语料污染风险与合规信源治理")

        left = fitz.Rect(44, 124, 458, 482)
        right = fitz.Rect(502, 124, 916, 482)
        self.draw_card_box(p, left, fill=C_ROSE_SOFT, border=C_ROSE, accent_top=C_ROSE)
        self.draw_card_box(p, right, fill=C_EMERALD_SOFT, border=C_EMERALD, accent_top=C_EMERALD)

        p.insert_textbox(
            fitz.Rect(64, 146, 438, 464),
            "黑帽语料污染风险（不可持续）\n1. 黑帽水军批量灌水与伪造评测：通过低质站群与匿名水军刷量制造虚假口碑，极易触发主流大模型反作弊过滤与权威降权。\n2. 语料污染导致幻觉反噬：无证据支撑的夸大文案被模型交叉校验识破后，品牌将在高意图推荐清单中被长期屏蔽。\n3. 法律与平台合规风险：违背跨境广告披露规范与数据源可追溯要求。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.5,
        )
        p.insert_textbox(
            fitz.Rect(522, 146, 896, 464),
            "合规可验证事实信源治理（长期复利）\n1. 真实可验证第一方证据：以实测报告、技术白皮书、认证编号与公开基准数据作为引用锚点。\n2. 跨信源事实一致性：统一官网规格参数、权威科技媒体测评与社区真实用户反馈，强化多源交叉印证权重。\n3. 透明规范结构化交付：严格遵循机器人协议与 Schema.org 标准，只优化真实存在的产品力与服务指标。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.5,
        )

    def _p8_ch2(self) -> None:
        self._chapter_cover(
            8,
            "02",
            "CiteEngine 原生 GEO 技术体系",
            "面向大语言模型检索、推理与事实核验偏好打造的工程化技术架构。",
        )

    def _p9_geo_vs_seo(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 9, "02 · ARCHITECTURE COMPARISON")
        self.add_title(p, "原生 GEO 与传统 SEO 架构对比")

        left = fitz.Rect(44, 124, 458, 482)
        right = fitz.Rect(502, 124, 916, 482)
        self.draw_card_box(p, left, fill=C_WHITE, border=C_SLATE_200, accent_top=C_SLATE_500)
        self.draw_card_box(p, right, fill=C_INDIGO_SOFT, border=C_INDIGO, accent_top=C_INDIGO)

        p.insert_textbox(
            fitz.Rect(64, 146, 438, 464),
            "传统 SEO 架构\n• 优化目标：关键词密度堆砌，围绕静态搜索词匹配页面标题与正文重复率。\n• 信任机制：依赖外链权重数量与锚文本传递排名，难以应对无点击的零点击答案分发。\n• 页面形态：单层 HTML 页面混排视觉脚本与营销修饰语，大模型抓取噪音高、关键参数易丢失。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_700,
            lineheight=1.55,
        )
        p.insert_textbox(
            fitz.Rect(522, 146, 896, 464),
            "CiteEngine 原生 GEO 架构\n• 优化目标：意图知识图谱，对齐复杂多轮采购追问背后的实体属性与场景约束。\n• 信任机制：多源交叉事实印证，以权威媒体、评测库与第一方白皮书互证提升引用置信度。\n• 页面形态：人读 Markdown + AI 读 JSON-LD 双通道架构，零歧义传递产品规格、适用场景与证据来源。",
            fontname="heiti_m",
            fontsize=13,
            color=C_INDIGO_DEEP,
            lineheight=1.55,
        )

    def _p10_four_modules(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 10, "02 · CORE TECHNOLOGY MODULES")
        self.add_title(p, "CiteEngine 四大核心技术模块")

        # 2x2 网格：水平间距 44pt，行间垂直间距 24pt
        grid = [
            (
                fitz.Rect(44, 120, 458, 286),
                C_INDIGO,
                "1. 买家意图预测图谱\n分析海外采购商与终端买家在多轮对话中的真实提问路径，构建覆盖行业痛点、选型维度与竞品对比的意图知识图谱。",
            ),
            (
                fitz.Rect(502, 120, 916, 286),
                C_CYAN,
                "2. AI 原生站点与 Schema 基建\n为独立站部署标准化 JSON-LD 结构化数据与 Markdown 语义镜像，建立人读展示与机器读取分离的双通道信息层。",
            ),
            (
                fitz.Rect(44, 310, 458, 476),
                C_CYAN,
                "3. 紫烟语言与思维连友好型深度内容重构\n契合大模型推理链特征，采用事实前置、对比表格化与证据编号锚点重写技术白皮书与 FAQ 知识库。",
            ),
            (
                fitz.Rect(502, 310, 916, 476),
                C_INDIGO,
                "4. 全球权威媒体与社区信源矩阵\n联动 TechCrunch、Reddit、Trustpilot、G2 与垂直评测库沉淀客观第三方测评，形成可追溯的多源交叉事实印证。",
            ),
        ]
        for rect, accent, text in grid:
            self.draw_card_box(p, rect, fill=C_WHITE, accent_top=accent)
            p.insert_textbox(
                fitz.Rect(rect.x0 + 18, rect.y0 + 18, rect.x1 - 18, rect.y1 - 14),
                text,
                fontname="heiti_m",
                fontsize=13,
                color=C_SLATE_900,
                lineheight=1.45,
            )

    def _p11_citeradar_dashboard(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 11, "02 · VISIBILITY TELEMETRY")
        self.add_title(p, "CiteRadar 全链路 AI 可见性监控台")

        left = fitz.Rect(44, 120, 376, 488)
        self.draw_card_box(p, left, fill=C_WHITE, accent_top=C_CYAN)
        p.insert_textbox(
            fitz.Rect(62, 142, 358, 470),
            "CiteRadar 为品牌提供跨引擎全链路可观测能力：\n\n• 覆盖 ChatGPT、Perplexity、Gemini 及主流中文大模型，持续跟踪核心品类词与长尾选型问答的回答结果。\n• 自动比对模型回答与企业官方事实库的一致性，识别参数误读、过时价格或竞品混淆。\n• 支持按周输出可见性归因报告，驱动内容与 Schema 持续迭代。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.5,
        )

        dash_bytes = build_p11_dashboard_png()
        p.insert_image(fitz.Rect(402, 120, 916, 488), stream=dash_bytes, keep_proportion=True)

    def _p12_ch3(self) -> None:
        self._chapter_cover(
            12,
            "03",
            "全球化标杆案例与合作模式",
            "以可验证归因结果检验 GEO 成效，以严格保密机制守护企业客户隐私，以分层合作匹配不同阶段诉求。",
        )

    def _p13_voltpeak_case(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 13, "03 · BENCHMARK CASE STUDY")
        self.add_title(p, "出海标杆案例：VoltPeak 北美便携储能品牌")

        left = fitz.Rect(44, 120, 384, 488)
        self.draw_card_box(p, left, fill=C_WHITE, accent_top=C_INDIGO)
        p.insert_textbox(
            fitz.Rect(62, 142, 366, 470),
            "客户背景：北美户外便携储能电源与家庭应急备电独立站品牌 VoltPeak。\n\n优化动作：重构磷酸铁锂电芯循环寿命、低温放电实测与太阳能快充 JSON-LD 参数层，并联合海外垂类评测站发布对比实测。\n\n核心成果：核心品类词获主流 AI 引擎 TOP 1 推荐，AI 渠道销售额增长 42%。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.5,
        )

        attr_bytes = build_p13_attribution_png()
        p.insert_image(fitz.Rect(410, 120, 916, 488), stream=attr_bytes, keep_proportion=True)

    def _p14_anonymous_odm(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 14, "03 · CONFIDENTIAL B2B CASE")
        self.add_title(p, "出海标杆案例：匿名制造与 B2B 客户")

        main = fitz.Rect(44, 124, 916, 360)
        self.draw_card_box(p, main, fill=C_WHITE, accent_top=C_CYAN)
        p.insert_textbox(
            fitz.Rect(68, 150, 892, 342),
            "欧洲某头部智能家居照明 ODM 制造企业（基于商业保密协议匿名披露）\n\n业务痛点：海外商业地产工程商与照明品牌方通过 AI 引擎筛选 Matter / Zigbee 协议 ODM 供应商时，企业官网多语种 PDF 手册无法被模型正确解析核心认证与量产交付能力。\n\n落地成果：欧洲某头部智能家居照明 ODM 制造企业：多语种技术白皮书重构后海外 B2B 有效采购询盘增长 215%，定制大单成交周期缩短 35%。",
            fontname="heiti_m",
            fontsize=14,
            color=C_SLATE_900,
            lineheight=1.55,
        )

        # 底部 2 个独立指标卡
        b1 = fitz.Rect(44, 382, 458, 482)
        b2 = fitz.Rect(502, 382, 916, 482)
        self.draw_card_box(p, b1, fill=C_INDIGO_SOFT, border=C_INDIGO)
        self.draw_card_box(p, b2, fill=C_CYAN_SOFT, border=C_CYAN)
        p.insert_textbox(fitz.Rect(64, 404, 438, 466), "海外 B2B 有效采购询盘增长 215%", fontname="heiti_m", fontsize=18, color=C_INDIGO_DEEP)
        p.insert_textbox(fitz.Rect(522, 404, 896, 466), "定制大单成交周期缩短 35%", fontname="heiti_m", fontsize=18, color=C_CYAN)

    def _p15_anonymous_consumer_industrial(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 15, "03 · CONFIDENTIAL MULTI-SECTOR CASES")
        self.add_title(p, "出海标杆案例：匿名消费电子与工业客户")

        c1 = fitz.Rect(44, 122, 458, 342)
        c2 = fitz.Rect(502, 122, 916, 342)
        self.draw_card_box(p, c1, fill=C_WHITE, accent_top=C_CYAN)
        self.draw_card_box(p, c2, fill=C_WHITE, accent_top=C_INDIGO)

        p.insert_textbox(
            fitz.Rect(64, 144, 438, 326),
            "某新锐跨境个护家电品牌（高速等离子吹风机）\n围绕护发温控精度、风速实测与多国电压适配参数构建结构化对比页面，打通海外美妆硬件评测社区信源，显著提升高客单新品在对话式导购中的被推荐概率。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.5,
        )
        p.insert_textbox(
            fitz.Rect(522, 144, 896, 326),
            "国内某知名上市工业自动化传感器企业\n针对海外工厂集成商的高频技术选型问询，将光电与激光位移传感器的检测精度、防护等级与应用案例重构为双通道规格知识库，直接触达海外区域渠道伙伴。",
            fontname="heiti_m",
            fontsize=13,
            color=C_SLATE_900,
            lineheight=1.5,
        )

        # 下方综合成果横幅
        summary = fitz.Rect(44, 366, 916, 476)
        self.draw_card_box(p, summary, fill=C_INDIGO_SOFT, border=C_INDIGO)
        p.insert_textbox(
            fitz.Rect(68, 390, 892, 458),
            "联合实证成效：部署 Markdown + JSON-LD 双通道产品页后 AI 答案引用率提升 3.8倍，海外区域经销商主动建联增长 160%。",
            fontname="heiti_m",
            fontsize=16,
            color=C_INDIGO_DEEP,
            lineheight=1.45,
        )

    def _p16_cooperation_modes(self) -> None:
        p = self.new_page()
        self.add_chrome(p, 16, "03 · COOPERATION & DELIVERY")
        self.add_title(p, "灵活合作模式与交付体系")

        modes = [
            (
                C_CYAN,
                "1. SaaS 自助工作台订阅",
                "按席位与算力配额计费\n面向拥有内部内容与工程团队的成长型企业，提供 CiteEngine 双通道构建工具与 CiteRadar 实时监控看板，支持自助管理与周期检测。",
            ),
            (
                C_INDIGO,
                "2. 跨境增长敏捷共创",
                "阶段化联合冲刺交付\n面向海外新品上市或大促窗口期的出海品牌，由星澜智寻策略专家联合企业团队共创核心产品知识库、Schema 基建与媒体信源矩阵。",
            ),
            (
                C_INDIGO_DEEP,
                "3. 企业级全托管交付",
                "基础服务费 + 核心可见性 KPI 考核\n面向跨区域中大型品牌与 B2B 制造龙头，提供全站双通道架构改造、多语种合规治理及持续效果对赌式运维。",
            ),
        ]
        card_w = 264.0
        gap = 40.0
        for i, (accent, title, body) in enumerate(modes):
            x0 = 44.0 + i * (card_w + gap)
            rect = fitz.Rect(x0, 124, x0 + card_w, 480)
            self.draw_card_box(p, rect, accent_top=accent)
            p.insert_textbox(
                fitz.Rect(x0 + 18, 146, x0 + card_w - 18, 460),
                f"{title}\n{body}",
                fontname="heiti_m",
                fontsize=13,
                color=C_SLATE_900,
                lineheight=1.55,
            )


def main() -> None:
    light_logo, dark_logo = build_logos()
    pdf_path = DATA_DIR / "novapulse_brochure.pdf"
    SlideBuilder().build_all(pdf_path)
    print("Generated:", light_logo, dark_logo, pdf_path)


if __name__ == "__main__":
    main()
