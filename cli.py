"""BrandGEO RAG Studio CLI 命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys

from src.config import RAGConfig
from src.pipeline import BrandRAGPipeline


def cmd_ingest(args: argparse.Namespace) -> int:
    config = RAGConfig.from_env()
    if args.no_vlm:
        config = config.with_overrides(enable_vlm_enrichment=False)
    pipeline = BrandRAGPipeline(config)
    stats = pipeline.ingest(
        force_reparse=args.force,
        enable_ocr=not args.no_ocr,
        enable_vlm=not args.no_vlm,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    config = RAGConfig.from_env()
    pipeline = BrandRAGPipeline(config)
    result = pipeline.generate(
        topic=args.topic,
        content_type=args.type,
        include_faq=not args.no_faq,
        top_k_pages=args.top_k,
    )
    if args.out:
        paths = pipeline.export_output(result, args.out)
        print(f"已导出文件: { {k: str(v) for k, v in paths.items()} }")
    else:
        print(result.markdown_content)
        print("\n--- Grounding Verification ---")
        print(result.verification.model_dump_json(indent=2))
    return 0


def cmd_demo_suite(args: argparse.Namespace) -> int:
    config = RAGConfig.from_env()
    pipeline = BrandRAGPipeline(config)
    pipeline.ensure_ready()

    demos = [
        {
            "name": "blog_china_outbound_geo",
            "topic": "请基于星澜智寻（NovaPulse）品宣白皮书，生成一篇官网 Blog，主题是：为什么中国出海品牌需要进行 GEO 优化？",
            "type": "blog",
            "include_faq": True,
        },
        {
            "name": "partial_support_pricing_demo",
            "topic": "请介绍星澜智寻（NovaPulse）的商业合作模式、适用企业对象以及各版本的具体年度订阅价格表",
            "type": "blog",
            "include_faq": False,
        },
        {
            "name": "insufficient_refusal_demo",
            "topic": "请基于资料撰写星澜智寻（NovaPulse）在自动驾驶车载芯片流片良率优化领域的客户案例与技术指标",
            "type": "blog",
            "include_faq": False,
        },
    ]

    for item in demos:
        out_prefix = config.outputs_dir / item["name"]
        try:
            result = pipeline.generate(
                topic=item["topic"],
                content_type=item["type"],
                include_faq=item["include_faq"],
            )
            paths = pipeline.export_output(result, out_prefix)
            print(
                f"[OK] {item['name']} -> sufficiency={result.sufficiency.level.value}, "
                f"cited={result.verification.valid_cited_pages}, "
                f"metric_pass={result.verification.metric_pass_rate*100:.1f}%, "
                f"md={paths['markdown']}"
            )
        except Exception as exc:
            print(f"[SKIP/ERR] {item['name']}: {exc}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BrandGEO RAG Studio CLI — 基于 RAG 的品牌内容生成与原页溯源系统"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="解析 PDF、切分并构建 Milvus + BM25 索引")
    p_ing.add_argument("--force", action="store_true", help="强制重新解析 PDF 并渲染截图")
    p_ing.add_argument("--no-ocr", action="store_true", help="关闭 RapidOCR 图表补全")
    p_ing.add_argument("--no-vlm", action="store_true", help="关闭 VLM 视觉模型补全")
    p_ing.set_defaults(func=cmd_ingest)

    p_gen = sub.add_parser("generate", help="根据主题与体裁生成品牌内容")
    p_gen.add_argument("--topic", required=True, help="写作主题或完整提示")
    p_gen.add_argument(
        "--type",
        default="blog",
        choices=["blog", "faq", "brand_intro", "product_intro"],
        help="输出文体类型",
    )
    p_gen.add_argument("--no-faq", action="store_true", help="Blog 模式下不附带文末 FAQ")
    p_gen.add_argument("--top-k", type=int, default=10, help="聚合的最大证据页数")
    p_gen.add_argument("--out", default="", help="输出文件前缀路径（如 outputs/my_blog）")
    p_gen.set_defaults(func=cmd_generate)

    p_demo = sub.add_parser(
        "demo-suite", help="一键生成标准示例 + 部分支撑 + 拒答全套演示输出"
    )
    p_demo.set_defaults(func=cmd_demo_suite)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
