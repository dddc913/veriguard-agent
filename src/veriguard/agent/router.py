"""Intent & Skill Router with Small/Strong Model Cascading ([LLMSEC-06])."""

from __future__ import annotations

from pydantic import BaseModel


class RouteDecision(BaseModel):
    skill_name: str
    model_tier: str  # "small" | "strong"
    top_k: int
    reason: str


AUDIT_TRIGGERS = ("方案审查", "违规", "风险点", "合规问题", "整改", "审计", "设计", "架构")
DIFF_TRIGGERS = ("版本差异", "对比版本", "v1", "v2", "修订变化", "更新了哪些")


def route_query(query: str) -> RouteDecision:
    """Route incoming queries to the appropriate Skill and cost-optimal model tier."""
    q_low = query.lower()

    if any(tok in q_low for tok in DIFF_TRIGGERS):
        return RouteDecision(
            skill_name="diff_skill",
            model_tier="small",
            top_k=6,
            reason="检测到版本变更对比意图，路由至 diff_skill + 轻量模型",
        )

    audit_hits = sum(1 for tok in AUDIT_TRIGGERS if tok in query)
    if audit_hits >= 1 or len(query) >= 48:
        # Multi-clause compliance audits route to strong tier when complexity is high
        tier = "strong" if (audit_hits >= 2 or len(query) >= 60) else "small"
        return RouteDecision(
            skill_name="audit_skill",
            model_tier=tier,
            top_k=7,
            reason=f"检测到方案审查/复杂多条款场景（命中 {audit_hits} 特征），路由至 audit_skill + {tier} 模型",
        )

    return RouteDecision(
        skill_name="qa_skill",
        model_tier="small",
        top_k=5,
        reason="常规单点制度问答，路由至 qa_skill + 低成本轻量模型",
    )
