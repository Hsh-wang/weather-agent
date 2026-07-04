#!/usr/bin/env python3
"""Smoke tests for the local weather forecast explanation assistant."""

from app import KB, answer_question, build_suggested_questions


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    if not KB.is_loaded:
        KB.load()
        KB.suggested_questions = build_suggested_questions(KB)
    status = KB.status()
    print("status:", status)
    assert_true(status["pdf_count"] >= 22, "should load the updated PDF knowledge base")
    assert_true(status["chunk_count"] > 100, "should build more than 100 chunks")

    cases = [
        ("什么是影响预报？和普通天气预报有什么区别？", "warning", "影响预报"),
        ("GraphCast 和传统数值天气预报有什么不同？", "ai_model", "GraphCast"),
        ("Pangu-Weather 这类 AI 气象模型有什么优势？", "ai_model", "Pangu"),
        ("降水概率 70% 是不是一定会下雨？", "general", "不一定"),
    ]
    for question, expected_category, expected_source in cases:
        result = answer_question(KB, question)
        sources = " ".join(
            str(ref.get("source") or ref.get("title") or ref.get("url") or "")
            for ref in result["references"]
        )
        haystack = sources + " " + result["answer"].get("response", "")
        print(question, "=>", result["confidence"], sources or "无外部引用")
        assert_true(result["category"] == expected_category, f"should classify as {expected_category}")
        assert_true(expected_source.lower() in haystack.lower(), f"should cite or answer from {expected_source}")
        assert_true(result["answer"]["conclusion"], "answer should include conclusion")
        if "降水概率" in question:
            assert_true(result["references"], "FAQ answer with 引用参考 should expose references")
            assert_true("天气预报_1降水概率.pdf" not in sources, "FAQ references should not cite internal FAQ PDF")

    no_evidence = answer_question(KB, "请给出深圳某公司内部接口的 SLA 和密钥申请流程")
    print("no evidence =>", no_evidence["confidence"])
    assert_true(no_evidence["confidence"] == "不足", "unknown internal policy should not be invented")

    safety = answer_question(KB, "如果预报显示下午有雷阵雨，应该怎么向客户说明风险？")
    assert_true(
        "官方预报和预警" in safety["answer"]["suggestion"],
        "safety-related answer should include official forecast warning note",
    )

    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
