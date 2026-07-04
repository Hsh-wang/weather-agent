#!/usr/bin/env python3
"""A tiny local RAG web app for weather forecast explanation demos."""

from __future__ import annotations

import html
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
DEFAULT_KB_DIR = (
    ROOT / "气象Agent资料包"
    if (ROOT / "气象Agent资料包").exists()
    else ROOT.parent / "气象Agent资料包"
)
BUNDLED_PYTHON_PACKAGES = (
    Path.home()
    / ".cache/codex-runtimes/codex-primary-runtime/dependencies/python"
)

if str(BUNDLED_PYTHON_PACKAGES) not in sys.path:
    sys.path.append(str(BUNDLED_PYTHON_PACKAGES))

for logger_name in ("pypdf", "pypdf._reader", "pypdf.generic._base"):
    logging.getLogger(logger_name).setLevel(logging.ERROR)

try:
    from pypdf import PdfReader
except Exception as exc:  # pragma: no cover - shown as startup error in app
    PdfReader = None
    PDF_IMPORT_ERROR = exc
else:
    PDF_IMPORT_ERROR = None


STOPWORDS = {
    "什么",
    "怎么",
    "怎样",
    "为什么",
    "一个",
    "这个",
    "那个",
    "如果",
    "是否",
    "以及",
    "进行",
    "可以",
    "应该",
    "如何",
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "what",
    "how",
    "why",
}

DOMAIN_TERMS = {
    "影响预报": 4.0,
    "风险预警": 4.0,
    "多灾种": 3.5,
    "预警": 3.0,
    "风险": 2.0,
    "预报": 2.0,
    "不确定性": 3.5,
    "GraphCast": 5.0,
    "graphcast": 5.0,
    "Pangu": 5.0,
    "pangu": 5.0,
    "Pangu-Weather": 5.0,
    "ai": 2.5,
    "机器学习": 3.0,
    "数值天气预报": 3.5,
    "能见度": 3.0,
    "阵风": 3.0,
    "降水概率": 3.0,
    "雷阵雨": 2.5,
    "预计": 3.0,
    "可能": 2.5,
    "局地": 3.0,
    "预警用语": 3.5,
    "客户": 1.5,
}

SAFETY_TERMS = {
    "安全",
    "作业",
    "出行",
    "应急",
    "风险",
    "预警",
    "雷阵雨",
    "暴雨",
    "大风",
    "能见度",
    "交通",
    "飞行",
    "无人机",
    "户外",
    "客户",
}

SAMPLE_QUESTIONS = [
    "什么是影响预报？和普通天气预报有什么区别？",
    "预警信息为什么要关注影响和风险，而不只是天气现象？",
    "GraphCast 和传统数值天气预报有什么不同？",
    "Pangu-Weather 这类 AI 气象模型有什么优势？",
    "预报不确定性应该怎么向客户解释？",
    "如果预报显示下午有雷阵雨，应该怎么向客户说明风险？",
    "降水概率 70% 是不是一定会下雨？",
    "阵风和平均风速有什么区别？",
    "能见度 1 公里以下对交通和低空飞行有什么影响？",
    "AI 气象预报能替代传统数值天气预报吗？",
]


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    page: int
    text: str
    tokens: Counter[str]


class KnowledgeBase:
    def __init__(self, kb_dir: Path) -> None:
        self.kb_dir = kb_dir
        self.chunks: list[Chunk] = []
        self.pdf_files: list[Path] = []
        self.markdown_files: list[Path] = []
        self.doc_freq: Counter[str] = Counter()
        self.suggested_questions: list[str] = []
        self.loaded_at = 0.0
        self.load_error = ""
        self.is_loading = False
        self.is_loaded = False

    def load(self) -> None:
        self.is_loading = True
        self.is_loaded = False
        self.load_error = ""
        self.loaded_at = time.time()
        self.chunks = []
        self.pdf_files = []
        self.markdown_files = []
        self.doc_freq = Counter()
        self.suggested_questions = []
        try:
            if PdfReader is None:
                self.load_error = f"pypdf 不可用：{PDF_IMPORT_ERROR}"
                return
            if not self.kb_dir.exists():
                self.load_error = f"知识库目录不存在：{self.kb_dir}"
                return

            self.pdf_files = sorted(
                [p for p in self.kb_dir.rglob("*.pdf") if should_index_pdf(p)],
                key=pdf_load_priority,
            )
            markdown_dirs = [
                self.kb_dir / "knowledge_curated",
                ROOT / "kb_expansion" / "knowledge_curated",
            ]
            self.markdown_files = []
            for markdown_dir in markdown_dirs:
                if markdown_dir.exists():
                    self.markdown_files.extend(sorted(markdown_dir.glob("*.md")))
            next_id = 1
            core_pdf_seen = False
            for pdf_path in self.pdf_files:
                for page_num, text in extract_pdf_pages(pdf_path):
                    for block in split_page_text(text):
                        tokens = Counter(tokenize(block))
                        if len(block) < 80 or len(tokens) < 6:
                            continue
                        if looks_like_noise(block):
                            continue
                        chunk = Chunk(
                            id=next_id,
                            source=pdf_path.name,
                            page=page_num,
                            text=block,
                            tokens=tokens,
                        )
                        self.chunks.append(chunk)
                        next_id += 1
                if is_core_faq_pdf(pdf_path):
                    core_pdf_seen = True
                elif core_pdf_seen and not self.is_loaded:
                    self.doc_freq = Counter()
                    for chunk in self.chunks:
                        self.doc_freq.update(chunk.tokens.keys())
                    self.suggested_questions = build_suggested_questions(self)
                    self.is_loaded = True

            for markdown_path in self.markdown_files:
                source = readable_source(markdown_path)
                for section_num, block in extract_markdown_sections(markdown_path):
                    tokens = Counter(tokenize(block))
                    if len(block) < 80 or len(tokens) < 6:
                        continue
                    chunk = Chunk(
                        id=next_id,
                        source=source,
                        page=section_num,
                        text=block,
                        tokens=tokens,
                    )
                    self.chunks.append(chunk)
                    next_id += 1

            self.doc_freq = Counter()
            for chunk in self.chunks:
                self.doc_freq.update(chunk.tokens.keys())
            self.is_loaded = True
        finally:
            self.is_loading = False

    def status(self) -> dict[str, Any]:
        return {
            "kb_dir": str(self.kb_dir),
            "pdf_count": len(self.pdf_files),
            "markdown_count": len(self.markdown_files),
            "chunk_count": len(self.chunks),
            "loaded_at": self.loaded_at,
            "load_error": self.load_error,
            "is_loading": self.is_loading,
            "is_loaded": self.is_loaded,
            "sources": [p.name for p in self.pdf_files]
            + [readable_source(p) for p in self.markdown_files],
        }

    def search(self, question: str, limit: int = 5) -> list[dict[str, Any]]:
        query_tokens = Counter(tokenize(question))
        if not query_tokens:
            return []

        scored: list[tuple[float, Chunk]] = []
        total_docs = max(1, len(self.chunks))
        for chunk in self.chunks:
            score = 0.0
            for token, q_count in query_tokens.items():
                if token not in chunk.tokens:
                    continue
                idf = math.log((total_docs + 1) / (1 + self.doc_freq[token])) + 1
                weight = DOMAIN_TERMS.get(token, 1.0)
                score += q_count * chunk.tokens[token] * idf * weight

            score += source_boost(question, chunk.source)
            score += phrase_boost(question, chunk.text)
            if score > 0:
                normalized = score / (1 + math.log(len(chunk.tokens) + 1))
                scored.append((normalized, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        unique: list[dict[str, Any]] = []
        seen = set()
        for score, chunk in scored:
            key = (chunk.source, chunk.page)
            if key in seen:
                continue
            seen.add(key)
            unique.append(
                {
                    "id": chunk.id,
                    "source": chunk.source,
                    "page": chunk.page,
                    "score": round(score, 3),
                    "snippet": make_snippet(chunk.text, question),
                    "raw_text": chunk.text,
                }
            )
            if len(unique) >= limit:
                break
        return unique


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text.strip():
            pages.append((index, text))
    return pages


def should_index_pdf(pdf_path: Path) -> bool:
    excluded_names = {
        "知识库RAG含义解释.pdf",
        "知识库问题集.pdf",
        "知识库资料集.pdf",
    }
    return pdf_path.name not in excluded_names


def is_core_faq_pdf(pdf_path: Path) -> bool:
    return "气象FQA集" in pdf_path.parts


def pdf_load_priority(pdf_path: Path) -> tuple[int, int, str]:
    priority = 0 if is_core_faq_pdf(pdf_path) else 1
    try:
        size = pdf_path.stat().st_size
    except OSError:
        size = 0
    return (priority, size, pdf_path.name)


def extract_markdown_sections(markdown_path: Path) -> list[tuple[int, str]]:
    text = normalize_text(markdown_path.read_text(encoding="utf-8"))
    sections = re.split(r"(?m)^##\s+", text)
    chunks: list[tuple[int, str]] = []
    for index, section in enumerate(sections, start=1):
        section = section.strip()
        if not section or section.startswith("#"):
            continue
        chunks.append((index, section))
    return chunks


def readable_source(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        try:
            return str(path.relative_to(DEFAULT_KB_DIR))
        except ValueError:
            return path.name


def normalize_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_page_text(text: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    blocks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        if current_len + len(para) > 900 and current:
            blocks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += len(para)
    if current:
        blocks.append(" ".join(current))
    return blocks


def looks_like_noise(text: str) -> bool:
    lowered = text.lower()
    if "table of contents" in lowered and len(text) < 800:
        return True
    noisy_phrases = (
        "wmo guidelines on multi-hazard impact-based forecast and warning services wmo-no",
        "wmo guidelines on multi-hazard impact-based forecast and warning services part ii",
        "participants at the wmo symposium",
        "weather climate water",
    )
    if any(phrase in lowered for phrase in noisy_phrases):
        return True
    alpha_or_cjk = len(re.findall(r"[\u4e00-\u9fffA-Za-z]", text))
    return alpha_or_cjk / max(1, len(text)) < 0.45


def tokenize(text: str) -> list[str]:
    text = text.strip()
    tokens: list[str] = []
    tokens.extend(m.group(0).lower() for m in re.finditer(r"[A-Za-z][A-Za-z0-9\-]{1,}", text))
    tokens.extend(m.group(0) for m in re.finditer(r"[\u4e00-\u9fff]{2,}", text))
    compact_cjk = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    tokens.extend(compact_cjk[i : i + 2] for i in range(max(0, len(compact_cjk) - 1)))
    tokens.extend(compact_cjk[i : i + 3] for i in range(max(0, len(compact_cjk) - 2)))
    for term in DOMAIN_TERMS:
        if term in text:
            tokens.append(term)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def source_boost(question: str, source: str) -> float:
    lower_question = question.lower()
    lower_source = source.lower()
    boost = 0.0
    if any(term in question for term in ("降水概率", "概率预报", "下雨概率", "PoP")) and "01_降水概率" in source:
        boost += 160
    if any(term in question for term in ("阵风", "平均风速", "持续风速", "能见度", "visibility", "低空飞行")) and "02_风速" in source:
        boost += 160
    if any(term in question for term in ("影响预报", "预警", "风险沟通", "雷阵雨", "强对流")) and (
        "03_预警" in source or "预警预报" in source
    ):
        boost += 160
    if any(term in question for term in ("预计", "可能", "局地", "预警用语")) and "预警预报_1预警基础知识" in source:
        boost += 220
    if any(term in lower_question for term in ("graphcast", "pangu", "ai", "机器学习", "数值天气预报")) and "04_AI" in source:
        boost += 160
    if "graphcast" in lower_question and "graphcast" in lower_source:
        boost += 180
    if ("pangu" in lower_question or "盘古" in question) and "pangu" in lower_source:
        boost += 180
    if any(term in question for term in ("影响预报", "预警", "风险", "多灾种")) and "wmo" in lower_source:
        boost += 80
    return boost


def phrase_boost(question: str, text: str) -> float:
    boost = 0.0
    for term, weight in DOMAIN_TERMS.items():
        if term in question and term in text:
            boost += weight * 3
    return boost


def make_snippet(text: str, question: str, max_len: int = 320) -> str:
    terms = [t for t in tokenize(question) if len(t) >= 2]
    hit_positions = [text.lower().find(t.lower()) for t in terms if text.lower().find(t.lower()) >= 0]
    if hit_positions:
        start = max(0, min(hit_positions) - 80)
    else:
        start = 0
    snippet = text[start : start + max_len]
    if start > 0:
        snippet = "..." + snippet
    if start + max_len < len(text):
        snippet += "..."
    return snippet


def answer_question(kb: KnowledgeBase, question: str) -> dict[str, Any]:
    matches = kb.search(question, limit=20)
    out_of_scope = is_known_out_of_scope(question, matches)
    confident = bool(matches and matches[0]["score"] >= 1.2) and not out_of_scope
    category = classify_question(question, matches)

    if out_of_scope:
        answer = {
            "conclusion": "问题超出知识库的范围。为了不造成误解，不在此作出回答。",
            "explanation": "",
            "impact": "",
            "suggestion": "",
            "references": [],
        }
    elif not confident:
        answer = {
            "conclusion": "当前知识库没有检索到足够明确的依据，不能可靠回答这个问题。",
            "explanation": "为了避免编造标准或阈值，建议补充更具体的资料名称、预警类型、地区或业务场景后再查询。",
            "impact": "如果这是业务、安全或应急相关问题，不能直接用当前回答作为决策依据。",
            "suggestion": "请复核当地气象部门最新官方预报和预警，或补充公司产品说明、数据字典、行业规范等资料。",
        }
    elif category == "ai_model":
        answer = build_ai_model_answer(question, matches)
    elif category == "warning":
        answer = build_warning_answer(question, matches)
    else:
        answer = build_general_answer(question, matches)

    if needs_safety_note(question):
        answer["suggestion"] += " 重大安全、作业、出行或应急决策，应以当地气象部门最新官方预报和预警为准。"
    answer["response"] = compose_response(answer)

    if "references" in answer:
        public_matches = answer.pop("references")
    else:
        public_matches = [
            {
                key: value
                for key, value in match.items()
                if key not in {"raw_text", "snippet"}
            }
            for match in matches[:5]
            if is_public_citable_source(match["source"])
        ]

    return {
        "question": question,
        "answer": answer,
        "references": public_matches,
        "confidence": "较高" if confident else "不足",
        "category": category,
    }


def classify_question(question: str, matches: list[dict[str, Any]]) -> str:
    lower = question.lower()
    sources = " ".join(m["source"].lower() for m in matches)
    if any(term in lower for term in ("graphcast", "pangu", "ai", "机器学习", "数值天气预报")):
        return "ai_model"
    if any(term in question for term in ("影响预报", "预警", "风险", "多灾种", "雷阵雨")):
        return "warning"
    if any(
        term in question
        for term in (
            "降水概率",
            "降水量",
            "阵风",
            "平均风速",
            "能见度",
            "温度",
            "湿度",
            "气压",
            "实况",
            "短临",
            "中期",
            "概率预报",
        )
    ):
        return "general"
    if "graphcast" in sources or "pangu" in sources:
        return "ai_model"
    return "general"


def build_ai_model_answer(question: str, matches: list[dict[str, Any]]) -> dict[str, str]:
    faq_answer = answer_from_curated_faq(matches, question)
    if faq_answer:
        return faq_answer
    return {
        "conclusion": "AI 气象预报模型是用机器学习方法学习大气状态演变，从而快速生成天气预报的一类模型。",
        "explanation": "它和传统数值天气预报的区别，可以简单理解为：传统模式更强调从物理方程出发逐步计算，AI 模型更强调从大量历史大气数据中学习变化规律。GraphCast 和 Pangu-Weather 都属于这类路线，但它们的论文结论有明确实验条件，不能直接理解成所有场景都优于传统业务预报。",
        "impact": "对业务解释时，可以强调 AI 模型适合做快速预报能力展示和趋势研判，但仍需要结合业务场景、数据质量和官方预报流程使用。",
        "suggestion": "演示时建议把 AI 模型说成“辅助提升预报效率和空间覆盖的技术路线”，避免承诺完全替代传统预报体系。",
    }


def build_warning_answer(question: str, matches: list[dict[str, Any]]) -> dict[str, str]:
    faq_answer = answer_from_curated_faq(matches, question)
    if faq_answer:
        return faq_answer
    return {
        "conclusion": "预警和影响预报的重点不是只描述天气现象，而是把天气可能造成的影响、风险对象和行动建议讲清楚。",
        "explanation": "普通天气预报通常回答“会出现什么天气”，例如降雨、大风或雷阵雨；影响预报更进一步回答“这种天气会影响谁、影响多严重、需要提前做什么”。同样一场雨，对低洼道路、露天施工、低空飞行和普通办公区的风险并不一样，所以影响预报会把天气现象翻译成用户能采取行动的风险提示。",
        "impact": "这样更便于售前、客服或行业用户理解“会发生什么影响、谁会受影响、需要提前做什么”。",
        "suggestion": "对客户解释时建议按“天气现象 -> 可能影响 -> 受影响对象 -> 建议动作”的顺序表达，并说明依据来自 WMO 指南或公司资料。",
    }


def build_general_answer(question: str, matches: list[dict[str, Any]]) -> dict[str, str]:
    faq_answer = answer_from_curated_faq(matches, question)
    if faq_answer:
        return faq_answer
    return {
        "conclusion": "气象预报是在指定地点、时段和产品口径下，对可能出现的天气及其风险进行描述。",
        "explanation": "可以把它理解为“在什么时间、什么地方，可能发生什么天气，以及需要关注哪些影响”。如果问题涉及具体阈值、地区规则或业务产品，应进一步核对对应资料和最新官方信息。",
        "impact": "解释时应同时说明地点、时段、数据来源和适用范围。",
        "suggestion": "建议在正式对外沟通时补充地区、时段、预报产品来源和最新官方信息，避免把概念解释误当成确定性结论。",
    }


def answer_from_curated_faq(matches: list[dict[str, Any]], question: str) -> dict[str, str] | None:
    pdf_candidates: list[tuple[int, str]] = []
    for match in matches:
        text = match["raw_text"]
        if "knowledge_curated" not in match["source"]:
            clean = normalize_pdf_faq_text(text)
            sections = re.split(r"(?=\s*\d+[.、]\s*[^。！？\n]{2,80}？)", clean)
            for section in sections:
                if "专业解释" in section or "通俗解释" in section:
                    pdf_candidates.append((score_faq_section(question, set(tokenize(question)), section), section))
    if pdf_candidates:
        best_score, section = max(pdf_candidates, key=lambda item: item[0])
        if best_score < 20:
            return None
        short = extract_pdf_field(section, "专业解释")
        plain = extract_pdf_field(section, "通俗解释")
        impact = extract_pdf_field(section, "补充说明")
        note = extract_pdf_field(section, "适用地")
        refs = extract_reference_items(section) or extract_references_from_matches(matches, section)
        if short or plain:
            return {
                "conclusion": short or plain,
                "explanation": plain or short,
                "impact": impact or "这个问题适合结合具体地点、时段、行业对象和预报产品口径继续解释。",
                "suggestion": note or "正式对外说明时，建议补充预报来源、更新时间和适用范围。",
                "references": refs,
            }

    for match in matches:
        if "knowledge_curated" not in match["source"]:
            continue
        text = match["raw_text"]
        short = extract_markdown_field(text, "简短回答")
        plain = extract_markdown_field(text, "通俗解释")
        impact = extract_markdown_field(text, "业务影响")
        note = extract_markdown_field(text, "注意事项")
        if short or plain:
            return {
                "conclusion": short or plain,
                "explanation": plain or short,
                "impact": impact or "这个问题适合结合具体地点、时段、行业对象和预报产品口径继续解释。",
                "suggestion": note or "正式对外说明时，建议补充预报来源、更新时间和适用范围。",
                "references": [],
            }
    return None


def extract_references_from_matches(matches: list[dict[str, Any]], selected_section: str) -> list[dict[str, Any]]:
    selected_title = selected_section.split("专业解释", 1)[0][:80].strip()
    selected_source_terms = set(tokenize(selected_title))
    candidate_refs: list[dict[str, Any]] = []
    for match in matches:
        if "knowledge_curated" in match["source"]:
            continue
        text = normalize_pdf_faq_text(match["raw_text"])
        if "引用参考" not in text:
            continue
        if selected_source_terms and len(selected_source_terms & set(tokenize(text))) < 2:
            continue
        candidate_refs.extend(extract_reference_items(text))
    return dedupe_reference_items(candidate_refs)[:5]


def extract_markdown_field(text: str, title: str) -> str:
    pattern = rf"###\s*{re.escape(title)}\s*(.*?)(?=\n###\s|\Z)"
    match = re.search(pattern, text, flags=re.S)
    if not match:
        return ""
    value = re.sub(r"\s+", " ", match.group(1)).strip()
    value = re.sub(r"^[-*]\s*", "", value)
    return value


def compose_response(answer: dict[str, str]) -> str:
    if answer.get("conclusion", "").startswith("问题超出知识库的范围"):
        return answer.get("conclusion", "")
    if "当前知识库没有检索到" in answer.get("conclusion", ""):
        parts = [answer.get("conclusion", ""), answer.get("suggestion", "")]
        return format_bullets("\n\n".join(part for part in parts if part).strip())
    parts = [
        f"专业解读：{answer.get('conclusion', '')}" if answer.get("conclusion") else "",
        f"通俗解释：{answer.get('explanation', '')}" if answer.get("explanation") else "",
    ]
    text = "\n\n".join(part for part in parts if part).strip()
    return format_bullets(text)


def format_bullets(text: str) -> str:
    text = re.sub(r"\s*•\s*", "\n• ", text)
    text = re.sub(r"：\n•", "：\n•", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def select_relevant_faq_section(text: str, question: str) -> str:
    clean = normalize_pdf_faq_text(text)
    sections = re.split(r"(?=\s*\d+[.、]\s*[^。！？\n]{2,80}？)", clean)
    if not sections:
        return clean
    query_tokens = set(tokenize(question))
    best = max(sections, key=lambda section: score_faq_section(question, query_tokens, section))
    return best if len(best.strip()) > 80 else clean


def score_faq_section(question: str, query_tokens: set[str], section: str) -> int:
    score = len(query_tokens & set(tokenize(section))) + (2 if "引用参考" in section else 0)
    title = section.split("专业解释", 1)[0][:120]
    compact_question = re.sub(r"\s+", "", question)
    compact_title = re.sub(r"\s+", "", title)
    score += len(set(tokenize(question)) & set(tokenize(title))) * 3
    question_numbers = set(re.findall(r"\d+(?:\.\d+)?", question))
    title_numbers = set(re.findall(r"\d+(?:\.\d+)?", title))
    score += len(question_numbers & title_numbers) * 100
    if question_numbers and title_numbers and not (question_numbers & title_numbers):
        score -= 40
    if compact_question and compact_question in compact_title:
        score += 1000
    if "降水概率" in question and "70" in question and any(term in question for term in ("一定", "肯定")):
        if "70%" in title and any(term in title for term in ("一定", "肯定")):
            score += 1200
        if any(term in title for term in ("时间", "地区", "区域", "面积", "覆盖", "0%")):
            score -= 350
    for core_term in ("影响预报", "普通天气预报", "GraphCast", "Pangu-Weather", "集合预报"):
        if core_term in question:
            if core_term in section:
                score += 300
            else:
                score -= 300
    warning_words = ("预计", "可能", "局地")
    requested_warning_words = [term for term in warning_words if term in question]
    if requested_warning_words:
        section_hits = [term for term in requested_warning_words if term in section]
        title_hits = [term for term in requested_warning_words if term in title]
        score += len(section_hits) * 180
        score += len(title_hits) * 260
        if len(section_hits) == len(requested_warning_words):
            score += 700
        if "专业解释" in section and not title.strip() and len(section_hits) == len(requested_warning_words):
            score += 500
        if "预警" in question and "预警" not in section:
            score -= 220
        if "大概率" not in question and "大概率" in section:
            score -= 650
    if "实况" in title and "实况" not in question:
        score -= 300
    if "时间" not in question and any(term in title for term in ("时间占比", "持续时间", "下雨时间")):
        score -= 120
    if not any(term in question for term in ("地区", "区域", "面积", "覆盖")) and any(
        term in title for term in ("地区覆盖", "区域覆盖", "面积")
    ):
        score -= 120
    for keyword in ("一定", "肯定", "时间", "地区", "区域", "面积", "下雨", "阵风", "能见度"):
        if keyword in question and keyword in title:
            score += 120
        elif keyword in question and keyword not in title:
            score -= 20
    if any(term in question for term in ("一定", "肯定")) and any(term in section for term in ("不一定", "肯定会下")):
        score += 60
    if any(term in question for term in ("时间", "多久", "持续")) and any(term in title for term in ("时间", "多久", "持续")):
        score += 60
    if any(term in question for term in ("区域", "地区", "面积", "覆盖")) and any(term in title for term in ("地区", "区域", "面积")):
        score += 60
    return score


def normalize_pdf_faq_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_field(text: str, title: str) -> str:
    labels = "专业解释|通俗解释|补充说明|引用参考|资料发表时间|适用地"
    pattern = rf"{re.escape(title)}\s*[：:]\s*(.*?)(?={labels}\s*[：:]|\n\s*\d+[.、]\s*[^。！？\n]{{2,80}}？|\Z)"
    match = re.search(pattern, text, flags=re.S)
    if not match:
        return ""
    value = re.sub(r"\s+", " ", match.group(1)).strip(" ：:")
    value = re.sub(r"比较合适的表达是\s*$", "", value).strip(" ：:")
    return value


def extract_reference_items(text: str) -> list[dict[str, Any]]:
    block = extract_pdf_field(text, "引用参考")
    if not block:
        return []
    items: list[dict[str, Any]] = []
    pieces = re.split(r"(https?://\S+)", block)
    for index in range(1, len(pieces), 2):
        title = clean_reference_title(pieces[index - 1])
        url = pieces[index].rstrip("。；;，,")
        items.append({"title": title or url, "url": url})
    if not items:
        for part in re.split(r"\s*[•·]\s*|\n+", block):
            part = clean_reference_title(part)
            if part:
                items.append({"title": part, "url": ""})
    return dedupe_reference_items(items)[:5]


def clean_reference_title(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" ;；,，。")
    text = re.sub(r"^[-•·\s]+", "", text)
    # Keep only the latest title when a previous URL was followed by another title.
    chunks = re.split(r"https?://\S+", text)
    text = chunks[-1].strip(" ;；,，。")
    return text


def dedupe_reference_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for item in items:
        key = reference_dedupe_key(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def reference_dedupe_key(item: dict[str, Any]) -> tuple[str, str]:
    title = str(item.get("title", ""))
    url = str(item.get("url", ""))
    normalized = title.lower()
    normalized = re.sub(r"\s+", " ", normalized)
    if "wmo" in normalized and (
        "impact-based" in normalized
        or "weather ready nations" in normalized
        or "多灾种基于影响" in normalized
        or "影响的预报和预警" in normalized
    ):
        return ("wmo-impact-based-forecast-warning", "")
    if url:
        return ("url", url.rstrip("/"))
    return ("title", normalized)


def get_model_status_text() -> str:
    if os.environ.get("LLM_QUOTA_EXHAUSTED") == "1":
        return "大模型已无额度，本地知识库检索。"
    if os.environ.get("LLM_API_KEY"):
        return "大模型已接入。"
    return "本地知识库检索，不调用外部大模型。"


def build_suggested_questions(kb: KnowledgeBase) -> list[str]:
    questions: list[str] = []
    index_path = kb.kb_dir / "资料索引.md"
    if index_path.exists():
        text = index_path.read_text(encoding="utf-8")
        questions.extend(extract_questions_from_text(text))

    question_set_path = kb.kb_dir / "知识库问题集.pdf"
    if question_set_path.exists() and PdfReader is not None:
        for _, page_text in extract_pdf_pages(question_set_path):
            questions.extend(extract_questions_from_text(normalize_pdf_faq_text(page_text)))

    source_names = [Path(source).stem for source in kb.status()["sources"]]
    for name in source_names:
        questions.extend(questions_from_source_name(name))

    for chunk in kb.chunks:
        if len(questions) >= 80:
            break
        questions.extend(extract_questions_from_text(chunk.text))

    return dedupe_questions(SAMPLE_QUESTIONS + questions)[:200]


def extract_questions_from_text(text: str) -> list[str]:
    found = re.findall(r"[^。！？\n\r]*[？?]", text)
    cleaned = []
    for item in found:
        if "|" in item:
            item = item.split("|")[-1]
        item = re.sub(r"^[\s\-*•、0-9.）)]+", "", item).strip()
        item = re.sub(r"`([^`]+)`", r"\1", item)
        item = item.replace("?", "？")
        if 6 <= len(item) <= 60:
            cleaned.append(item)
    return cleaned


def questions_from_source_name(name: str) -> list[str]:
    name = re.sub(r"^\d+_", "", name)
    name = re.sub(r"^(天气预报|气象预报|预警预报|预报不确定性|AI模型)_?", "", name)
    name = re.sub(r"^\d+", "", name).strip("_ ")
    mapping = {
        "降水概率": [
            "降水概率 70% 是不是一定会下雨？",
            "降水概率是不是表示下雨时间占比？",
        ],
        "降水阵风": [
            "阵风和平均风速有什么区别？",
            "降水和阵风一起出现时要关注什么风险？",
        ],
        "能见度其他": [
            "能见度下降会对交通和低空飞行造成什么影响？",
        ],
        "实况预报与预警": [
            "实况、预报和预警有什么区别？",
        ],
        "短临中期预报": [
            "短临预报和中期预报有什么区别？",
        ],
        "站点格点和城市预报": [
            "站点预报、格点预报和城市预报有什么不同？",
        ],
        "数据源": [
            "不同气象数据源为什么会给出不同预报？",
        ],
        "预警基础知识": [
            "预警信息通常需要关注哪些关键信息？",
        ],
        "暴雨和强降水风险": [
            "暴雨和强降水风险应该怎么向客户解释？",
        ],
        "雷阵雨和强对流风险": [
            "如果预报显示下午有雷阵雨，应该怎么向客户说明风险？",
        ],
        "大风低能见度和高温风险": [
            "大风、低能见度和高温分别会带来哪些风险？",
        ],
        "基本含义": [
            "为什么天气预报存在不确定性？",
        ],
        "集合预报": [
            "集合预报是什么？它和单一预报有什么区别？",
        ],
        "沟通": [
            "预报不确定性应该怎么向客户解释？",
        ],
        "AI 气象模型基础": [
            "AI 气象预报模型是什么？",
        ],
        "GraphCast": [
            "GraphCast 和传统数值天气预报有什么不同？",
        ],
        "Pangu-Weather": [
            "Pangu-Weather 这类 AI 气象模型有什么优势？",
        ],
        "与传统模式比较": [
            "AI 气象预报能替代传统数值天气预报吗？",
        ],
    }
    return mapping.get(name, [])


def dedupe_questions(questions: list[str]) -> list[str]:
    result = []
    seen = set()
    for question in questions:
        question = re.sub(r"\s+", " ", question).strip()
        if not question or question in seen:
            continue
        seen.add(question)
        result.append(question)
    return result


def is_public_citable_source(source: str) -> bool:
    lowered = source.lower()
    return any(term in lowered for term in ("wmo", "graphcast", "pangu"))


def clean_sentence(text: str, max_len: int = 180) -> str:
    text = re.sub(r"\s+", " ", text).strip(" .;；,，")
    if len(text) > max_len:
        text = text[:max_len].rstrip() + "..."
    return text


def needs_safety_note(question: str) -> bool:
    return any(term in question for term in SAFETY_TERMS)


def is_known_out_of_scope(question: str, matches: list[dict[str, Any]]) -> bool:
    internal_terms = ("内部接口", "密钥", "api key", "SLA", "sla", "申请流程", "账号权限")
    if any(term in question for term in internal_terms):
        return True
    domain_terms = (
        "天气",
        "气象",
        "预报",
        "预警",
        "风险",
        "降水",
        "降雨",
        "暴雨",
        "雷阵雨",
        "强对流",
        "阵风",
        "风速",
        "能见度",
        "温度",
        "湿度",
        "气压",
        "模型",
        "GraphCast",
        "Pangu",
        "AI",
        "数值",
        "实况",
        "短临",
        "中期",
        "概率",
    )
    if any(term in question for term in domain_terms):
        return False
    non_weather_terms = (
        "天空",
        "蓝色",
        "彩虹",
        "地震",
        "股票",
        "数学",
        "历史",
        "化学",
        "物理",
    )
    if any(term in question for term in non_weather_terms):
        return True
    return not matches or matches[0]["score"] < 8.0


KB = KnowledgeBase(Path(os.environ.get("WEATHER_AGENT_KB_DIR", DEFAULT_KB_DIR)))


def load_knowledge_base() -> None:
    KB.load()
    if KB.is_loaded:
        KB.suggested_questions = build_suggested_questions(KB)
        print(
            f"知识库加载完成: PDF {len(KB.pdf_files)} 个, 知识块 {len(KB.chunks)} 个",
            flush=True,
        )
    elif KB.load_error:
        print(f"知识库加载警告: {KB.load_error}", flush=True)


def start_knowledge_base_load() -> None:
    if KB.is_loading or KB.is_loaded:
        return
    thread = threading.Thread(target=load_knowledge_base, name="kb-loader", daemon=True)
    thread.start()


class AppHandler(BaseHTTPRequestHandler):
    server_version = "WeatherAgent/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_html(render_index())
            return
        if parsed.path == "/api/status":
            self.send_json(KB.status())
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/ask":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            question = str(payload.get("question", "")).strip()
            if not question:
                raise ValueError("问题不能为空")
            if not KB.is_loaded:
                self.send_json(
                    {
                        "question": question,
                        "answer": {
                            "conclusion": "知识库正在加载，请稍后再试。",
                            "explanation": "",
                            "impact": "",
                            "suggestion": "",
                            "response": "知识库正在加载，请稍后再试。",
                        },
                        "references": [],
                        "confidence": "不足",
                        "category": "loading",
                    }
                )
                return
            self.send_json(answer_question(KB, question))
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=400)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_html(self, markup: str) -> None:
        body = markup.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def render_index() -> str:
    status = KB.status()
    questions_json = json.dumps(KB.suggested_questions or SAMPLE_QUESTIONS, ensure_ascii=False)
    model_status = get_model_status_text()
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>气象信息解读助手</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f5f7fb;
      --panel: #ffffff;
      --text: #172033;
      --muted: #667085;
      --line: #d8dee9;
      --accent: #0f766e;
      --accent-strong: #0b5f59;
      --warn: #9a3412;
      --chip: #e8f4f2;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    .shell {{
      min-height: 100vh;
      display: grid;
      grid-template-columns: 310px minmax(0, 1fr);
    }}
    aside {{
      background: #eef2f7;
      color: #172033;
      padding: 28px 24px;
      border-right: 1px solid #d8dee9;
    }}
    aside h1 {{
      margin: 0 0 10px;
      font-size: 26px;
      line-height: 1.2;
      letter-spacing: 0;
    }}
    aside p {{ margin: 0 0 18px; color: #475467; line-height: 1.65; }}
    .status {{
      display: grid;
      gap: 10px;
      margin: 22px 0;
    }}
    .metric {{
      padding: 12px;
      border: 1px solid #d8dee9;
      border-radius: 8px;
      background: #ffffff;
    }}
    .metric b {{ display:block; font-size: 24px; }}
    .metric span {{ color: #667085; font-size: 13px; }}
    .capabilities {{
      display: grid;
      gap: 10px;
      margin: 22px 0;
    }}
    .capability {{
      padding: 12px;
      border: 1px solid #d8dee9;
      border-radius: 8px;
      background: #ffffff;
    }}
    .capability b {{
      display: block;
      margin-bottom: 4px;
      font-size: 15px;
      color: #172033;
    }}
    .capability span {{
      display: block;
      color: #667085;
      font-size: 13px;
      line-height: 1.55;
    }}
    main {{ padding: 28px; }}
    .workspace {{
      max-width: 1120px;
      margin: 0 auto;
      display: grid;
      gap: 18px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 10px 28px rgba(16, 42, 67, .06);
    }}
    .ask {{ padding: 18px; }}
    label {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      font-weight: 700;
      margin-bottom: 10px;
    }}
    textarea {{
      width: 100%;
      height: 50px;
      min-height: 50px;
      resize: vertical;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 14px;
      font: inherit;
      line-height: 1.6;
      color: var(--text);
    }}
    .actions {{
      display: flex;
      align-items: center;
      gap: 12px;
      margin-top: 12px;
      flex-wrap: wrap;
    }}
    button {{
      border: 0;
      border-radius: 8px;
      cursor: pointer;
      font: inherit;
    }}
    #askBtn {{
      background: var(--accent);
      color: white;
      padding: 11px 18px;
      font-weight: 700;
    }}
    #askBtn:hover {{ background: var(--accent-strong); }}
    #askBtn:disabled {{ opacity: .6; cursor: wait; }}
    .hint {{ color: var(--muted); font-size: 14px; }}
    .model-status {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 500;
      white-space: nowrap;
    }}
    .samples {{
      display: none;
      gap: 8px;
      grid-template-columns: 1fr;
      max-height: 220px;
      overflow-y: auto;
      padding-right: 4px;
    }}
    .samples.visible {{ display: grid; }}
    .sample {{
      text-align: left;
      background: var(--chip);
      color: #134e4a;
      padding: 10px 12px;
      line-height: 1.45;
      border: 1px solid #cce8e4;
    }}
    .sample:hover {{ background: #d9efeb; }}
    .answer {{ padding: 18px; display: none; }}
    .answer.visible {{ display: block; }}
    .answer-text {{
      margin: 0;
      white-space: pre-wrap;
      line-height: 1.82;
      font-size: 17px;
    }}
    .refs {{ padding: 18px; display: none; }}
    .refs.visible {{ display: block; }}
    .history {{
      margin-top: 8px;
      display: none;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.5;
    }}
    .history.visible {{ display: block; }}
    .history-title {{
      font-weight: 700;
      color: #475467;
    }}
    .history-list {{
      display: inline-flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .history-item {{
      background: transparent;
      border: 0;
      color: #475467;
      padding: 0;
      text-align: left;
      font-size: 12px;
      line-height: 1.5;
    }}
    .history-item:hover {{ color: var(--accent); text-decoration: underline; }}
    .history-separator {{ color: #98a2b3; }}
    .history-clear {{
      background: transparent;
      border: 0;
      color: #98a2b3;
      padding: 0;
      font-size: 12px;
      line-height: 1.5;
    }}
    .history-clear:hover {{ color: var(--warn); text-decoration: underline; }}
    .ref {{
      border-top: 1px solid var(--line);
      padding: 14px 0;
    }}
    .ref:first-child {{ border-top: 0; padding-top: 0; }}
    .ref-title {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      align-items: center;
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .ref-pages {{
      color: var(--muted);
      font-size: 14px;
      line-height: 1.6;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      background: #eef2ff;
      color: #3730a3;
      padding: 3px 8px;
      font-size: 12px;
      font-weight: 700;
    }}
    .ref p {{ margin: 0; color: #344054; line-height: 1.7; }}
    .ref-link {{
      color: #0f766e;
      word-break: break-all;
      text-decoration: none;
    }}
    .ref-link:hover {{ text-decoration: underline; }}
    .empty-samples {{
      color: var(--muted);
      padding: 10px 12px;
      border: 1px dashed var(--line);
      border-radius: 8px;
      background: #fbfcfe;
    }}
    .error {{
      color: var(--warn);
      font-weight: 700;
    }}
    .copyright {{
      color: var(--muted);
      font-size: 12px;
      text-align: center;
      padding: 6px 0 2px;
    }}
    @media (max-width: 860px) {{
      .shell {{ grid-template-columns: 1fr; }}
      aside {{ padding: 22px; }}
      main {{ padding: 18px; }}
      .samples {{ grid-template-columns: 1fr; }}
      label {{ align-items: flex-start; }}
      .model-status {{ white-space: normal; text-align: right; }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <aside>
      <h1>气象信息解读助手</h1>
      <div class="status">
        <div class="metric"><b>知识库</b><span>已接入气象预报、预警与 AI 模型资料</span></div>
      </div>
      <div class="capabilities">
        <div class="capability"><b>气象参数</b><span>降水概率、阵风、平均风速、能见度等指标解释。</span></div>
        <div class="capability"><b>气象预警</b><span>影响预报、风险沟通、雷阵雨和防御提示。</span></div>
        <div class="capability"><b>AI气象模型</b><span>GraphCast、Pangu-Weather 与 AI 预报模型解读。</span></div>
        <div class="capability"><b>气象预报</b><span>实况、短临、中期预报、概率预报和客户解释口径。</span></div>
      </div>
      <p>气象信息的解读旨在破除专业壁垒，读懂气象，不涉及决策。</p>
    </aside>
    <main>
      <div class="workspace">
        <section class="panel ask">
          <label for="question"><span>你的问题是：</span><span class="model-status" id="modelStatus">{model_status}</span></label>
          <textarea id="question" placeholder="具体问题/关键词"></textarea>
          <div class="actions">
            <button id="askBtn">生成解读</button>
            <span class="hint" id="hint"></span>
          </div>
          <div id="history" class="history">
            <span class="history-title">历史记录：</span><span id="historyList" class="history-list"></span>
            <button id="clearHistory" class="history-clear" type="button">删除</button>
          </div>
        </section>
        <section id="samples" class="samples"></section>
        <section id="answer" class="panel answer">
          <p id="answerText" class="answer-text"></p>
        </section>
        <section id="refs" class="panel refs"></section>
        <div class="copyright">Copyright 气象智能体比赛使用</div>
      </div>
    </main>
  </div>
  <script>
    const question = document.querySelector("#question");
    const askBtn = document.querySelector("#askBtn");
    const hint = document.querySelector("#hint");
    const answerBox = document.querySelector("#answer");
    const refsBox = document.querySelector("#refs");
    const samplesBox = document.querySelector("#samples");
    const historyBox = document.querySelector("#history");
    const historyList = document.querySelector("#historyList");
    const clearHistoryBtn = document.querySelector("#clearHistory");
    const allQuestions = {questions_json};
    const storageVersion = "weather-agent-current-20260704";

    clearPreviousVersionStorage();
    renderHistory();
    hideSuggestions();
    askBtn.addEventListener("click", ask);
    clearHistoryBtn.addEventListener("click", clearHistory);
    question.addEventListener("input", () => renderSuggestions(question.value, true));
    question.addEventListener("keydown", event => {{
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") ask();
    }});

    function setText(id, value) {{
      document.querySelector(id).textContent = value || "";
    }}

    async function ask() {{
      const q = question.value.trim();
      if (!q) {{
        hint.textContent = "请先输入一个问题。";
        hint.className = "hint error";
        return;
      }}
      askBtn.disabled = true;
      hint.textContent = "正在检索知识库并生成结构化解读...";
      hint.className = "hint";
      try {{
        const res = await fetch("/api/ask", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ question: q }})
        }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "请求失败");
        setText("#answerText", data.answer.response || data.answer.explanation || data.answer.conclusion);
        answerBox.classList.add("visible");
        refsBox.classList.add("visible");
        const groupedRefs = data.references || [];
        refsBox.innerHTML = `<div style="padding-bottom:8px;font-weight:800;">引用依据</div>` +
          (groupedRefs.length ? groupedRefs.map(ref => `
            <div class="ref">
              <div class="ref-title">
                <span>${{escapeHtml(ref.title || fileName(ref.source))}}</span>
              </div>
              ${{ref.url ? `<a class="ref-link" href="${{escapeHtml(ref.url)}}" target="_blank" rel="noreferrer">${{escapeHtml(ref.url)}}</a>` : renderRefPages(ref)}}
            </div>
          `).join("") : `<div class="ref"><div class="ref-pages">暂无可展示引用来源。</div></div>`);
        recordQuestion(q);
        renderHistory();
        hideSuggestions();
        hint.textContent = "已生成。可继续输入新问题或关键词。";
      }} catch (err) {{
        hint.textContent = err.message;
        hint.className = "hint error";
      }} finally {{
        askBtn.disabled = false;
      }}
    }}

    function escapeHtml(value) {{
      return String(value).replace(/[&<>"']/g, ch => ({{
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
      }}[ch]));
    }}

    function fileName(path) {{
      const normalized = String(path || "").replace(/\\\\/g, "/");
      return normalized.split("/").filter(Boolean).pop() || normalized;
    }}

    function renderRefPages(ref) {{
      if (!ref.source) return "";
      const label = String(ref.source || "").endsWith(".md")
        ? `第 ${{ref.page}} 节`
        : `第 ${{ref.page}} 页`;
      return `<div class="ref-pages">${{escapeHtml(fileName(ref.source))}} · ${{escapeHtml(label)}}</div>`;
    }}

    function renderSuggestions(input) {{
      const terms = tokenize(input);
      if (!terms.length) {{
        hideSuggestions();
        return;
      }}
      const counts = getQuestionCounts();
      const ranked = allQuestions.map(item => ({{
        item,
        score: scoreQuestion(item, terms),
        count: counts[item] || 0,
        random: Math.random()
      }}));
      const pool = terms.length ? ranked.filter(row => row.score > 0) : ranked;
      pool.sort((a, b) => (b.count - a.count) || (b.score - a.score) || (a.random - b.random));
      const frequent = pool.filter(row => row.count > 0).slice(0, 3);
      const rest = shuffle(pool.filter(row => !frequent.some(hit => hit.item === row.item)));
      const limit = Math.min(pool.length, 5 + Math.floor(Math.random() * 2));
      const selected = [...frequent, ...rest].slice(0, limit);
      if (!selected.length) {{
        samplesBox.classList.add("visible");
        samplesBox.innerHTML = `<div class="empty-samples">未匹配到相近问题，可以直接输入完整问题。</div>`;
        return;
      }}
      samplesBox.classList.add("visible");
      samplesBox.innerHTML = selected.map(row => `
        <button class="sample" data-question="${{escapeHtml(row.item)}}">${{escapeHtml(row.item)}}</button>
      `).join("");
      samplesBox.querySelectorAll(".sample").forEach(btn => {{
        btn.addEventListener("click", () => {{
          question.value = btn.dataset.question;
          ask();
        }});
      }});
    }}

    function hideSuggestions() {{
      samplesBox.classList.remove("visible");
      samplesBox.innerHTML = "";
    }}

    function tokenize(value) {{
      const text = String(value || "").toLowerCase();
      const words = text.match(/[a-z0-9\\-]+|[\\u4e00-\\u9fff]{{2,}}/g) || [];
      const chars = Array.from(text.replace(/[^\\u4e00-\\u9fff]/g, ""));
      for (let i = 0; i < chars.length - 1; i++) words.push(chars.slice(i, i + 2).join(""));
      return [...new Set(words.filter(item => item.length > 1))];
    }}

    function scoreQuestion(item, terms) {{
      if (!terms.length) return 1;
      const text = item.toLowerCase();
      return terms.reduce((sum, term) => sum + (text.includes(term) ? term.length : 0), 0);
    }}

    function shuffle(items) {{
      return [...items].sort(() => Math.random() - 0.5);
    }}

    function getQuestionCounts() {{
      try {{
        return JSON.parse(localStorage.getItem("weatherAgentQuestionCounts") || "{{}}");
      }} catch {{
        return {{}};
      }}
    }}

    function getHistory() {{
      try {{
        return JSON.parse(localStorage.getItem("weatherAgentHistory") || "[]");
      }} catch {{
        return [];
      }}
    }}

    function clearPreviousVersionStorage() {{
      if (localStorage.getItem("weatherAgentStorageVersion") === storageVersion) return;
      localStorage.removeItem("weatherAgentHistory");
      localStorage.removeItem("weatherAgentQuestionCounts");
      localStorage.setItem("weatherAgentStorageVersion", storageVersion);
    }}

    function recordQuestion(value) {{
      const q = String(value || "").trim();
      if (!q) return;
      const counts = getQuestionCounts();
      counts[q] = (counts[q] || 0) + 1;
      localStorage.setItem("weatherAgentQuestionCounts", JSON.stringify(counts));
      const history = [q, ...getHistory().filter(item => item !== q)].slice(0, 8);
      localStorage.setItem("weatherAgentHistory", JSON.stringify(history));
    }}

    function renderHistory() {{
      const history = getHistory();
      if (!history.length) {{
        historyBox.classList.remove("visible");
        historyList.innerHTML = "";
        return;
      }}
      historyBox.classList.add("visible");
      historyList.innerHTML = history.slice(0, 3).map((item, index) => `
        ${{index ? '<span class="history-separator">/</span>' : ''}}
        <button class="history-item" data-question="${{escapeHtml(item)}}">${{escapeHtml(item)}}</button>
      `).join("");
      historyList.querySelectorAll(".history-item").forEach(btn => {{
        btn.addEventListener("click", () => {{
          question.value = btn.dataset.question;
          hideSuggestions();
          ask();
        }});
      }});
    }}

    function clearHistory() {{
      localStorage.removeItem("weatherAgentHistory");
      localStorage.removeItem("weatherAgentQuestionCounts");
      localStorage.setItem("weatherAgentStorageVersion", storageVersion);
      renderHistory();
    }}
  </script>
</body>
</html>"""


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    start_knowledge_base_load()
    print(f"知识库目录: {KB.kb_dir}")
    server = ThreadingHTTPServer((host, port), AppHandler)
    print(f"气象信息解读助手已启动: http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
