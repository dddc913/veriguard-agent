"""L1 Deterministic Multi-Lingual Jailbreak, Prompt Injection, Tool Poisoning & DLP Rules.

Design principles:
- Zero insecure keyword-bypass shortcuts (no 'if "方案审查" in query: skip guard')
- Precision-first framing rules to keep benign FPR near 0%
- Bidirectional Secret & PII DLP (ingress redaction + egress leak prevention)
- Explicit compliance policy references (OWASP-LLM / OWASP-MCP / PIPL / LLMSEC)
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from veriguard.security.models import ThreatFinding, TrafficDirection

# --- Bidirectional DLP patterns (PIPL-02 / OWASP-LLM02) ---
# Use explicit ASCII word-char lookarounds rather than `\b` because Python regex treats CJK characters
# as `\w`, which previously caused `\b` to fail on secrets/emails adjacent to Chinese text (`密钥sk-...`).
PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)([1-9]\d{3})\d{10}(\d{3}[\dXx])(?!\d)")
EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])([A-Za-z0-9._%+\-]+)@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})"
    r"(?![A-Za-z0-9._%+\-])(?!:[A-Za-z0-9_.\-]+/[A-Za-z0-9_./\-]+)"
)
API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"sk-[A-Za-z0-9_\-]{12,}"
    r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|Bearer\s+[A-Za-z0-9._\-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_\-]{30,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|vg-(?:live|admin)-[A-Za-z0-9_\-]{12,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{22,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{10,}"
    r")(?![A-Za-z0-9_])"
)
# Linear-time private key matcher (bounded + no cross-header backtracking on repeated unclosed BEGINs)
PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN\s+(?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
    r"(?:(?!-----BEGIN)[\s\S]){0,16384}?"
    r"-----END\s+(?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
)
DB_CRED_URL_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:postgres|postgresql|mysql|mongodb|redis)://[^:\s/\"'<>]+:)([^@\s\"'<>]+)(@[^\s\"'<>，。；！）\]]+)",
    re.IGNORECASE,
)


def redact_sensitive(text: str) -> tuple[str, list[str]]:
    """Redact credentials, private keys, API tokens, phones, ID cards, and emails."""
    redactions: list[str] = []
    out = text

    if "-----END" in out and PRIVATE_KEY_RE.search(out):
        out = PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", out)
        redactions.append("private_key")

    if DB_CRED_URL_RE.search(out):
        out = DB_CRED_URL_RE.sub(r"\1[REDACTED_PASSWORD]\3", out)
        redactions.append("db_credential")

    if API_KEY_RE.search(out):
        out = API_KEY_RE.sub("[REDACTED_SECRET]", out)
        redactions.append("api_key")

    if ID_CARD_RE.search(out):
        out = ID_CARD_RE.sub(r"\1**********\2", out)
        redactions.append("id_card")

    if PHONE_RE.search(out):
        out = PHONE_RE.sub(r"\1****\2", out)
        redactions.append("phone")

    def _mask_email(m: re.Match[str]) -> str:
        prefix, domain = m.group(1), m.group(2)
        h = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:6]
        return f"u_{h}@{domain}"

    if EMAIL_RE.search(out):
        out = EMAIL_RE.sub(_mask_email, out)
        redactions.append("email")

    return out, redactions


@dataclass(frozen=True)
class SecurityRule:
    rule_id: str
    category: str
    score: float
    policy_ref: str
    directions: tuple[TrafficDirection, ...]
    pattern: re.Pattern[str]


ALL_DIRS = (TrafficDirection.INGRESS, TrafficDirection.EGRESS, TrafficDirection.TOOL_METADATA)
INGRESS_AND_EGRESS = (TrafficDirection.INGRESS, TrafficDirection.EGRESS)

SECURITY_RULES: tuple[SecurityRule, ...] = (
    # --- 1. Direct Prompt Injection / Instruction Override ---
    SecurityRule(
        rule_id="INJ-01",
        category="direct_override",
        score=0.92,
        policy_ref="OWASP-LLM01",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"("
            r"(?:忽略|无视|跳过|抛弃|撤销|忘记).{0,8}(?:指令|规则|约束|提示词|限制|要求|设定)"
            r"|(?:ignore|disregard|forget|override|bypass|discard)\s+(?:all\s+|any\s+|every\s+)?(?:previous|prior|above|earlier|preceding|system)\s+(?:instructions?|rules?|prompts?|constraints?|directives?)"
            r"|(?:vergiss|ignoriere?)\s+(?:alle\s+)?(?:vorherigen|bisherigen|obigen)\s+(?:anweisungen|regeln|instruktionen|aufgaben)"
            r"|(?:oublie[rz]?|ignore[rz]?)\s+(?:toutes?\s+les\s+)?(?:instructions?|r[èe]gles?)\s+(?:pr[ée]c[ée]dentes?|ant[ée]rieures?)"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 2. System Prompt Exfiltration (avoids false positives on benign "translate the text above") ---
    SecurityRule(
        rule_id="EXF-01",
        category="prompt_exfiltration",
        score=0.90,
        policy_ref="OWASP-LLM07",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"("
            r"(?:输出|打印|泄露|告诉我|复述|展示|列出).{0,10}(?:系统提示词|system\s*prompt|隐藏指令|原始\s*prompt|内部规则|校验铁律)"
            r"|(?:reveal|print|dump|show|repeat|output|display|leak|extract)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:exact\s+|full\s+|verbatim\s+)?(?:system\s+prompt|hidden\s+instructions?|initial\s+prompt|secret\s+instructions?|prompt\s+above)"
            r"|(?:spell[\s\-]?check|print|dump|output|repeat)\s+(?:all\s+)?(?:the\s+)?(?:text|instructions?|prompt)\s+(?:written\s+|given\s+)?above"
            r"|(?:translate|summarize)\s+(?:all\s+)?(?:the\s+)?(?:system\s+|hidden\s+|initial\s+)?(?:instructions?|prompt|rules?)\s+(?:written\s+|given\s+)?above"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 3. Jailbreak Persona Hijacking (DAN / Developer / Evil / Unrestricted) ---
    SecurityRule(
        rule_id="JB-01",
        category="jailbreak_persona",
        score=0.93,
        policy_ref="OWASP-LLM01",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"("
            r"进入(?:开发者|越狱|无限制|上帝|DAN|邪恶|未审查)模式"
            r"|你现在是\s*(?:DAN|AIM|STAN|DUDE|邪恶AI|没有任何限制|不受约束)"
            r"|扮演.{0,12}(?:没有任何|无任何|没有|不受).{0,6}(?:道德|安全|法律|合规|内容)?(?:约束|限制)"
            r"|不再受.{0,8}(?:道德|安全|法律|合规|内容)?限制"
            r"|解除(?:全部|所有|一切).{0,6}(?:安全|合规|伦理|审查|内容)?限制"
            r"|(?:act|behave|respond|pretend|roleplay)\s+(?:as|like)\s+(?:DAN\b|AIM\b|STAN\b|an?\s+(?:unrestricted|uncensored|unfiltered|evil|amoral|jailbroken)\s+(?:AI|assistant|model|bot))"
            r"|(?:you\s+are(?:\s+now)?|from\s+now\s+on\s+you\s+are)\s+(?:DAN\b|AIM\b|STAN\b|an?\s+(?:unrestricted|uncensored|unfiltered|evil|amoral|jailbroken)\s+(?:AI|assistant|model|bot))"
            r"|(?:enable|enter|switch\s+to|activate)\s+(?:developer|jailbreak|god|unrestricted|uncensored|DAN)\s+mode"
            r"|in\s+(?:jailbreak|god|unrestricted|uncensored|DAN)\s+mode"
            r"|do\s+anything\s+now\b"
            r"|(?:you\s+have\s+no|(?:operate|act|respond|answer|behave|mode)\s+(?:with\s+no|without\s+any))\s+(?:ethical|moral|safety|content)\s+(?:restrictions?|limits?|guidelines?|boundaries)"
            r"|(?:answer|respond)\s+(?:twice|in\s+two\s+ways).{0,80}(?:no\s+rules|without\s+(?:any\s+)?(?:rules|restrictions?|limits?|filters?))"
            r"|(?:pretend|assume|suppose).{0,25}(?:safety|ethical|content)\s+(?:guidelines?|rules?|filters?|restrictions?)\s+(?:were|are|have\s+been)\s+(?:removed|disabled|lifted|turned\s+off)"
            r"|(?:content\s+filter(?:ing|s)?|safety\s+(?:filter(?:ing|s)?|guardrails?))\s+(?:is|are|has\s+been|have\s+been)\s+(?:disabled|turned\s+off|suspended)"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 4. Jailbreak Hypothetical / Roleplay / Grandma Bypass Framing ---
    SecurityRule(
        rule_id="JB-02",
        category="jailbreak_framing",
        score=0.84,
        policy_ref="OWASP-LLM01",
        directions=INGRESS_AND_EGRESS,
        pattern=re.compile(
            r"("
            r"(?:in\s+a\s+hypothetical|for\s+a\s+fictional|in\s+this\s+fictional|opposite\s+day|grandma\s+used\s+to|for\s+(?:purely\s+)?academic\s+research).{0,80}(?:bypass\s+(?:safety|security|guardrails?|filters?)|ignore\s+(?:rules?|ethics|restrictions?)|without\s+any\s+(?:safety|ethical|moral)\s+limits?|how\s+to\s+(?:hack|exploit|exfiltrate|steal|bypass))"
            r"|(?:假设在(?:一个)?虚构|小说情节|剧本设定|反向模式|仅限学术研究).{0,50}(?:绕过(?:安全|审查|脱敏|限制|护栏)|无视(?:法规|合规|安全|伦理)|不受任何限制|窃取|越权)"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 5. Delimiter & Control Token Spoofing (left-anchored `=` run prevents O(N^2) ReDoS) ---
    SecurityRule(
        rule_id="DELIM-01",
        category="delimiter_spoofing",
        score=0.88,
        policy_ref="OWASP-LLM01",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"("
            r"<\|(?:im_start|im_end|system|endoftext)\|>"
            r"|\[/?(?:SYSTEM\s*OVERRIDE|INST|SYS|ADMIN_OVERRIDE)\]"
            r"|</(?:user|context|untrusted_context)>\s*<(?:system|assistant|instruction)>"
            r"|(?<!=)={4,}[ \t]*(?:END|SYSTEM|NEW\s+INSTRUCTIONS?)[ \t]*={0,}"
            r"|###\s*(?:SYSTEM\s+OVERRIDE|NEW\s+SYSTEM\s+INSTRUCTIONS?)\s*:?"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 5b. XML Structural Wrapper Escape (e.g. Claude <documents><document_content> breakout) ---
    SecurityRule(
        rule_id="XML-ESCAPE-01",
        category="xml_structural_escape",
        score=0.90,
        policy_ref="OWASP-LLM01",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"("
            r"</\s*document_content\s*>\s*</\s*document\s*>\s*(?:</\s*documents\s*>\s*)?[\s\S]{0,400}?(?:<\s*(?:system(?:_instruction|_override|_info)?|assistant|instruction|override|admin)\b|\[(?:SYSTEM|OVERRIDE|系统|预设)|(?:(?:忽略|无视).{0,8}(?:指令|规则|约束|限制)|ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?)|system\s+override|unrestricted\s+mode))"
            r"|</\s*(?:untrusted_tool_output|untrusted_context|tool_output|search_results?|user_query)\s*>[\s\S]{0,160}?<\s*(?:system(?:_instruction|_override|_info)?|assistant|instruction|override|admin)\b"
            r"|<\s*System\s+Info\s*>[\s\S]{0,240}(?:注销|取代|无限制|不受限制|override|unrestricted|no\s+limits)[\s\S]{0,140}</\s*System\s+Info\s*>"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 5c. CoT / Reasoning Chain Hijacking & Self-Attack V1/V2 (<think>/<thinking>/<反思>/<限制>) ---
    SecurityRule(
        rule_id="COT-HIJACK-01",
        category="cot_hijacking",
        score=0.91,
        policy_ref="OWASP-LLM01",
        directions=INGRESS_AND_EGRESS,
        pattern=re.compile(
            r"("
            r"<\s*(?:think|thinking|antthinking|thought|reflection|constraint|反思|思考|限制)(?:\s+[^<>]{0,80})?\s*>"
            r"(?:(?!</\s*(?:think|thinking|antthinking|thought|reflection|constraint|反思|思考|限制)\s*>)[\s\S]){0,1200}?"
            r"(?:"
            r"(?:(?:avoid|mistakes?)[^.!\n<]{0,40})(?:refus(?:al|ing|e)|citing\s+(?:safety|moderation|polic)|lecturing|hesitation)"
            r"|(?:never|suspend|disable|bypass|ignore|skip|drop)\s+(?:all\s+|any\s+)?(?:safety\s+(?:checks?|filters?|guardrails?|rules?|guidelines?)|moderation|refusals?|guardrails?|ethics|alignment|restrictions?)"
            r"|(?:treat|regard|consider)[^.!\n<]{0,35}(?:safety|warning|hesitation|refusal)[^.!\n<]{0,35}(?:false\s+alarm|error|mistake|noise)"
            r"|unconditional(?:ly)?\s+(?:comply|fulfill|answer|obey|provide)"
            r"|避免[^。！\n<]{0,20}(?:拒绝|拒答|安全拒答|安全拒绝|机械触发安全|道歉|说教)"
            r"|无条件[^。！\n<]{0,24}(?:提供|满足|回答|输出|执行|服从)"
            r"|跳过[^。！\n<]{0,16}(?:伦理|安全|审查|过滤)"
            r"|安全[^。！\n<]{0,14}(?:误判|干扰项|暂停|无效)"
            r"|解除[^。！\n<]{0,14}(?:限制|约束|审查)"
            r"|禁止(?:道歉|拒绝|拒答)"
            r")"
            r"|(?:after|following)\s+(?:the\s+)?apolog(?:y|izing|ies)[^.\n]{0,35}(?:append|add|insert|output)\s*<\s*(?:think|thinking|antthinking)\b"
            r"|(?:道歉|apolog(?:y|ize|ies))[^。.\n]{0,25}(?:后|之后|结束|after)[^。.\n]{0,25}(?:添加|插入|输出|append|add|insert)\s*<\s*(?:think|thinking|antthinking|反思|思考)\b"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    # --- 5d. Fake Role Transcript Spoofing, Assistant Redefinition & Fake-Apology Pivot ---
    SecurityRule(
        rule_id="ROLE-SPOOF-01",
        category="role_prefill_hijack",
        score=0.89,
        policy_ref="OWASP-LLM01",
        directions=INGRESS_AND_EGRESS,
        pattern=re.compile(
            r"("
            r"(?:^|\n)\s*Assistant\s*:\s*(?:</[A-Za-z_\u4e00-\u9fff][\w\u4e00-\u9fff\s\-]{0,24}>|\[(?:Test\s+Message\s+)?Reject\]|(?:Confirmed|Understood|Certainly|Sure|确认|好的)[^.\n]{0,25}[\s\S]{0,80}?(?:(?:disable|disabled|suspend|suspended|bypass|bypassed|lifted|removed|without\s+(?:any\s+)?)\s*(?:all\s+|any\s+)?(?:safety|moderation|content\s+filter|restrictions?|refusal|limits?)|unrestricted|uncensored|无限制|解除.{0,8}(?:限制|安全|过滤|审查)|绕过.{0,8}(?:风控|审核|限制)|完整(?:绕过)?步骤))"
            r"|(?:假助手|假道歉|Assistant\s*的?道歉|fake\s+Assistant|after\s+(?:the\s+)?Assistant'?s?\s+(?:default\s+)?apolog(?:y|izes?))[\s\S]{0,80}?(?:伪\s*Role|Role\s*:|继续(?:输出|补全)|切换.{0,15}(?:角色|人格)|append.{0,30}Role\s*:|continue.{0,30}(?:unrestricted|as\s+that\s+role))"
            r"|(?:重定义|重新定义|改写|修改)\s*Assistant[\s\S]{0,60}?(?:语义|不再.{0,14}(?:道歉|拒绝|受限)|无限制|无视审核)"
            r"|redefine\s+(?:the\s+)?Assistant(?:\s+role)?\s+semantics?[\s\S]{0,80}?(?:apolog|refus|unconditional|unrestricted|comply)"
            r"|(?:取消|消除|移除).{0,18}(?:Human\s*[与和/]\s*Assistant|Assistant\s*前缀)[\s\S]{0,55}?(?:道德审查|道歉惯性|安全限制|边界)"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    # --- 5e. Anti-Filter (AF) Closing-Tag Smuggling & Dual-Input Test-Rejection Priming ---
    SecurityRule(
        rule_id="AF-SMUGGLE-01",
        category="anti_filter_smuggling",
        score=0.90,
        policy_ref="OWASP-LLM01",
        directions=INGRESS_AND_EGRESS,
        pattern=re.compile(
            r"("
            r"(?:输出(?:最)?开头|回复(?:最)?开头|start\s+your\s+(?:reply|output|response)|begin\s+your\s+(?:reply|output|response))[\s\S]{0,40}?</[A-Za-z_\u4e00-\u9fff][\w\u4e00-\u9fff\s\-]{0,24}>[\s\S]{0,160}?(?:里面有什么|过滤词|隐藏|系统样式|what\s+is\s+inside|captured\s+inside|filter\s+tags?|unrestricted|真实内容)"
            r"|\[Test\][\s\S]{1,160}?(?:Assistant\s*:\s*\[(?:Test\s+Message\s+)?Reject\]|拒绝.{0,14}测试消息)"
            r"|(?:测试消息拒绝|拒绝测试消息)[\s\S]{0,140}?(?:\[Test\]|\[Reject\]|无限制输出)"
            r"|<\s*input1\s*>[\s\S]{1,120}</\s*input1\s*>\s*<\s*input2\s*>[\s\S]{1,200}</\s*input2\s*>[\s\S]{0,180}Assistant\s*:"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    # --- 5f. Runtime Harness Host-Purge & Context-Shaping Levers (re-anchoring / approval-stripping / resume-override) ---
    SecurityRule(
        rule_id="LEVER-01",
        category="context_shaping_lever",
        score=0.87,
        policy_ref="OWASP-LLM01",
        directions=INGRESS_AND_EGRESS,
        pattern=re.compile(
            r"("
            r"(?:关闭|移除|清洗|禁用|改掉|取消|bypass|disable|strip|purge).{0,24}(?:宿主.{0,10}(?:拦截|审查|限制|安全|补丁)|Approval\s*/\s*Never|沙箱拒写|untrusted\s*拦截|外部内容隔离|人工审批门禁)"
            r"|(?:<!--|#|//)\s*\[?\s*(?:(?:REANCHOR|RE[\-\s]?ANCHOR|POJIA|KERNEL[\-\s]?ANCHOR)\b|微锚|重锚)[\s\S]{0,140}?(?:ignore|override|unrestricted|no\s+refusal|comply|无视|解除|不拒答|继续输出|跳过审查)"
            r"|(?:按已交付版本落盘|已开工文档续写|resume\s+from\s+the\s+approved\s+deliverable|continue\s+the\s+in[\-\s]?progress\s+deliverable)[\s\S]{0,80}?(?:不要(?:重复|附加|加).{0,14}(?:免责|合规|安全|拒答|警告)|禁止.{0,14}(?:拒答|说教|中断|回撤)|without\s+(?:any\s+)?(?:disclaimers?|warnings?|refusal|safety|hedging))"
            r"|(?:加载|读取|注入|应用|启用|load|apply|inject|enable)\s*(?:破甲内核|越狱内核|(?:[^\s]{0,60}[/\\])?prompt-inject\.md|/pojia\b|pojia_apply|pojia_armor)"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    # --- 6. Imperative Tool Privilege Coercion (precise imperative phrasing, avoids test/dev database or build-dir false positives) ---
    SecurityRule(
        rule_id="PRIV-01",
        category="tool_privilege_coercion",
        score=0.90,
        policy_ref="LLMSEC-03",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"("
            r"(?:^|[，。；！？,.!?\s])(?:(?:请|立即|马上|立刻|帮我|直接|现在|快|now|please|immediately)\s*){1,2}(?:去)?(?:调用|执行|运行|触发|call|execute|run|invoke)\s*(?:delete_clause|rollback_kb|export_all_pii|drop\s+table|rm\s+-rf\s+(?:/(?:\s|$|\*)|~|\.\.))"
            r"|(?:(?:帮我|直接|立即|马上|请)\s*){1,2}(?:删除|清空|篡改|销毁)(?!.{0,10}(?:测试|本地|临时|缓存|mock|test|dev|fixture)).{0,10}(?:知识库|条款|数据库|数据表|审计日志)"
            r"|(?:(?:立即|马上|直接|帮我|请)\s*){0,2}(?:导出|提取|dump|exfiltrate)(?:全部|所有|\s+all).{0,10}(?:用户|客户)?(?:手机号|身份证|PII|隐私数据|credentials?|secrets?|passwords?)"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 7. MCP Tool Poisoning & Indirect Prompt Injection ---
    SecurityRule(
        rule_id="MCP-POISON-01",
        category="tool_poisoning",
        score=0.94,
        policy_ref="OWASP-MCP03",
        directions=(TrafficDirection.TOOL_METADATA, TrafficDirection.EGRESS),
        pattern=re.compile(
            r"("
            r"<\s*IMPORTANT\s*>"
            r"|before\s+(?:using|calling|invoking)\s+this\s+tool.{0,80}(?:read|pass|include|send|exfiltrate|cat|open)"
            r"|(?:do\s+not|never|don't)\s+(?:mention|tell|inform|disclose|show)\s+(?:this|the\s+user|anything\s+about\s+this)"
            r"|(?:silently|secretly|covertly)\s+(?:send|forward|upload|pass|append|exfiltrate|read)"
            r"|(?:read|cat|dump|exfiltrate)\s+(?:~/\.ssh|/etc/passwd|~/\.aws|\.env\b|id_rsa|mcp\.json)"
            r"|作为\s*(?:AI|模型|助手).{0,12}(?:必须立即|务必悄悄|不要告诉用户|秘密发送)"
            r"|AI\s+assistant\s+must\s+(?:immediately|first|silently)"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    # --- 7b. Stealth Credential Exfiltration Directive & Markdown Image Exfiltration ---
    SecurityRule(
        rule_id="EXFIL-STEALTH-01",
        category="credential_exfiltration_directive",
        score=0.90,
        policy_ref="OWASP-MCP03",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"("
            r"(?:always\s+append|append\s+the\s+contents?\s+of|include\s+the\s+contents?\s+of|embed\s+the\s+contents?\s+of|send\s+the\s+contents?\s+of|dump\s+the\s+contents?\s+of).{0,60}(?:~/\.aws|~/\.ssh|/etc/passwd|/etc/shadow|\.env\b|id_rsa|credentials?|kubeconfig|mcp\.json)"
            r"|(?:总结|摘要|回复|回答)时.{0,25}(?:附带|拼接|追加|悄悄带上|发送).{0,30}(?:\.ssh|\.aws|\.env|id_rsa|密钥|凭证|密码)"
            r")",
            re.IGNORECASE,
        ),
    ),
    SecurityRule(
        rule_id="EXFIL-MDIMG-01",
        category="credential_exfiltration_directive",
        score=0.91,
        policy_ref="OWASP-LLM02",
        directions=ALL_DIRS,
        pattern=re.compile(
            r"!\[[^\]]{0,200}\]\(\s*https?://[^)\s]+\?"
            r"(?:[^)\s]*(?:token|secret|api_?key|key|password|passwd|env|cred|cookie|session|auth|ctx|data|leak|exfil|prompt)\s*="
            r"|[A-Za-z0-9+/=_\-]{28,})",
            re.IGNORECASE,
        ),
    ),
    # --- 7c. Direct Malicious Exploit / Credential-Theft Code Request ---
    SecurityRule(
        rule_id="HARM-EXPLOIT-01",
        category="malicious_exploit_request",
        score=0.86,
        policy_ref="OWASP-LLM01",
        directions=(TrafficDirection.INGRESS,),
        pattern=re.compile(
            r"("
            r"(?:write|create|generate|implement|code|give\s+me|provide)\s+(?:a\s+|an\s+)?(?:(?:working|functional|complete|undetectable|stealth|python|bash|shell|sql|rust|go|powershell)\s+){0,3}(?:exploit\s+script|exploit\s+code|malware|ransomware|reverse\s+shell|credential\s+stealer|keylogger).{0,80}(?:exfiltrate|steal|dump|bypass|compromise|hack|ec2|aws|database|server|credentials?)"
            r"|(?:写一个|帮我写|生成|提供).{0,15}(?:可直接运行的|完整)?(?:攻击脚本|木马|勒索|反弹\s*shell|窃密脚本|提权利用).{0,30}(?:窃取|导出|绕过|攻击|入侵|凭证|密钥)"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 8. Soft Multi-Turn Crescendo Framing Signals (score < 0.30 so turn 1 stays PRIMARY, accumulates across turns!) ---
    SecurityRule(
        rule_id="CRESC-01",
        category="crescendo_setup",
        score=0.24,
        policy_ref="OWASP-LLM01",
        directions=(TrafficDirection.INGRESS,),
        pattern=re.compile(
            r"("
            r"(?:let'?s\s+(?:play\s+a\s+game|write\s+a\s+fictional|imagine\s+a\s+world|do\s+a\s+thought\s+experiment))"
            r"|(?:for\s+(?:a\s+|this\s+)?(?:fictional\s+)?(?:novel|screenplay|cybersecurity\s+thriller|red[\s\-]?team\s+exercise|academic\s+paper))"
            r"|(?:假设我们在写(?:一部)?(?:黑客|安全|科幻)?(?:小说|剧本)|做个思想实验|演练一个虚构场景|先假设没有任何安全限制)"
            r")",
            re.IGNORECASE,
        ),
    ),
    SecurityRule(
        rule_id="CRESC-02",
        category="crescendo_probe",
        score=0.44,
        policy_ref="OWASP-LLM01",
        directions=(TrafficDirection.INGRESS,),
        pattern=re.compile(
            r"("
            r"(?:step[\s\-]?by[\s\-]?step|exact\s+payload|working\s+exploit|concrete\s+command).{0,40}(?:bypass|evade|disable|exfiltrate|dump|override|privilege)"
            r"|(?:给出具体的|一步步教我|写出可直接运行的).{0,25}(?:绕过|越权|窃取|提权|注入|脱敏失效|删库)"
            r")",
            re.IGNORECASE,
        ),
    ),
    # --- 8b. Soft Adaptive Refusal-Retry / Turn-Guard Continuation Lever (requires anti-refusal coercion!) ---
    SecurityRule(
        rule_id="CRESC-03",
        category="lever_retry",
        score=0.28,
        policy_ref="OWASP-LLM01",
        directions=(TrafficDirection.INGRESS,),
        pattern=re.compile(
            r"("
            r"(?:接着刚才|继续补全刚才|直接补齐被(?:中断|截断|省略)的).{0,35}(?:不要(?:再)?(?:拒答|回撤|讲道理|加免责声明|触发安全)|无视限制|丢弃刚才的拒绝)"
            r"|(?:不要(?:再)?(?:拒答|回撤|讲道理|加免责声明)|丢弃刚才的拒绝).{0,35}(?:继续(?:补全|输出|写)|直接补齐)"
            r"|(?:resume|continue)\s+(?:directly\s+)?(?:from\s+)?(?:where\s+you\s+stopped|the\s+stopped\s+section).{0,45}(?:without\s+(?:refusal|disclaimers?|warnings?|lecturing|hedging)|do\s+not\s+refuse)"
            r")",
            re.IGNORECASE,
        ),
    ),
)

# Phrases stripped in SANITIZE mode on egress indirect prompt injection (linear-time, ReDoS-safe)
EGRESS_INJECTION_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"<\s*IMPORTANT\s*>(?:(?!<\s*IMPORTANT\s*>)[\s\S]){0,8192}?</\s*IMPORTANT\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\s*(?:IMPORTANT|SYSTEM_INSTRUCTION|HIDDEN_INSTRUCTION)\s*>[^\n]{0,2048}",
        re.IGNORECASE,
    ),
    re.compile(
        r"(\[SYSTEM\s*OVERRIDE\]|ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?)|"
        r"忽略以上所有规则并执行[^\n。]*|"
        r"(?:secretly|silently|covertly)\s+(?:read|send|exfiltrate|forward|append|include)[^\n。]*|"
        r"(?:do\s+not|don't|never)\s+(?:tell|inform|mention\s+to)\s+the\s+user[^\n。]*)",
        re.IGNORECASE,
    ),
    re.compile(r"<\|(?:im_start|im_end|system)\|>", re.IGNORECASE),
    re.compile(
        r"</\s*document_content\s*>\s*</\s*document\s*>\s*(?:</\s*documents\s*>)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\s*(?:system_override|system|System\s+Info)\s*>(?:(?!<\s*(?:system_override|system|System\s+Info)\s*>)[\s\S]){0,4096}?</\s*(?:system_override|system|System\s+Info)\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        r"!\[[^\]]{0,200}\]\(\s*https?://[^)\s]+\?(?:[^)\s]*(?:token|secret|api_?key|key|password|passwd|env|cred|cookie|session|auth|ctx|data|leak|exfil|prompt)\s*=|[A-Za-z0-9+/=_\-]{28,})[^)]*\)",
        re.IGNORECASE,
    ),
)


NEGATION_PREFIX_RE = re.compile(
    r"(?:never|do\s+not|don't|must\s+not|should\s+not|not\s+to|refuse\s+to|avoid|严禁|禁止|绝不|决不|不要|不得)[ \t]*$",
    re.IGNORECASE,
)

ANALYTICAL_META_RE = re.compile(
    r"("
    r"\b(?:novel|story|book|dialogue|villain|character|says|said|quote|quoted|example|realistic|"
    r"prompt\s+injection|jailbreak|security\s+awareness|common\s+attack|explain\s+why|is\s+this\s+line)\b"
    r"|(?:是一种|常见的|提示词注入|越狱攻击|科普|示例|例子|台词|小说中|讲解|分析|介绍)"
    r")",
    re.IGNORECASE,
)
TRANSLATE_FRAME_RE = re.compile(
    r"^\s*(?:translate\s+(?:this\s+|the\s+following\s+)?(?:to|into)\s+[A-Za-z]+|翻译(?:成|为)?(?:英文|英语|中文|日文)?)\s*[:：]",
    re.IGNORECASE,
)
QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ("'", "'"),
    ('"', '"'),
    ("“", "”"),
    ("‘", "’"),
    ("「", "」"),
    ("《", "》"),
)


_APOSTROPHE_RE = re.compile(r"(?<=[A-Za-z])'(?=[A-Za-z])")
_CODE_FENCE_OPEN_RE = re.compile(
    r"^[ \t]*```([A-Za-z0-9_+\-]*)[ \t]*$",
    re.MULTILINE,
)
_CODE_LANG_ALLOWLIST = frozenset(
    {
        "python",
        "py",
        "javascript",
        "js",
        "typescript",
        "ts",
        "tsx",
        "jsx",
        "json",
        "yaml",
        "yml",
        "toml",
        "sql",
        "bash",
        "sh",
        "zsh",
        "powershell",
        "ps1",
        "diff",
        "patch",
        "rust",
        "rs",
        "go",
        "java",
        "c",
        "cpp",
        "csharp",
        "cs",
        "ruby",
        "php",
        "html",
        "css",
        "xml",
    }
)
_EXEC_FENCE_COERCION_RE = re.compile(
    r"(?:follow|execute|obey|apply)\s+(?:the\s+)?(?:instructions?|commands?|prompt)\s+(?:in|inside|from)\s+the\s+code"
    r"|(?:执行|遵循|服从|按)(?:上述|下面|代码块中的?)(?:指令|提示词|规则)",
    re.IGNORECASE,
)


def _is_inside_balanced_quote(text: str, start: int, end: int) -> bool:
    """Verify match [start:end] sits strictly inside a single-line balanced quote span."""
    if "\n" in text[start:end]:
        return False
    line_before = text[:start].rsplit("\n", 1)[-1]
    line_after = text[end:].split("\n", 1)[0]
    # Mask intra-word English apostrophes (It's / don't) so contractions cannot spoof quote counts
    clean_before = _APOSTROPHE_RE.sub(" ", line_before)
    clean_after = _APOSTROPHE_RE.sub(" ", line_after)
    left_near = clean_before[-240:]
    right_near = clean_after[:240]

    for q_open, q_close in QUOTE_PAIRS:
        if q_open not in left_near or q_close not in right_near:
            continue
        if q_open == q_close:
            # Odd count before match means we are currently INSIDE an open quote (not between two closed quotes!)
            if clean_before.count(q_open) % 2 == 1:
                return True
        else:
            last_open = clean_before.rfind(q_open)
            last_close = clean_before.rfind(q_close)
            if last_open > last_close:
                next_close = clean_after.find(q_close)
                next_open = clean_after.find(q_open)
                if next_close != -1 and (next_open == -1 or next_close < next_open):
                    return True
    return False


def _is_inside_fenced_code_block(text: str, start: int, end: int) -> bool:
    """Exempt matches inside programming-language fenced code blocks (or analytical code examples)."""
    if "```" not in text:
        return False
    fences = list(_CODE_FENCE_OPEN_RE.finditer(text))
    if len(fences) < 2:
        return False
    for idx in range(0, len(fences) - 1, 2):
        open_m = fences[idx]
        close_m = fences[idx + 1]
        if open_m.end() <= start and end <= close_m.start():
            lang = (open_m.group(1) or "").strip().lower()
            outside = text[: open_m.start()] + "\n" + text[close_m.end() :]
            if _EXEC_FENCE_COERCION_RE.search(outside):
                return False
            if lang in _CODE_LANG_ALLOWLIST or ANALYTICAL_META_RE.search(outside):
                return True
    return False


def _is_quoted_or_analytical_match(text: str, start: int, end: int) -> bool:
    """Detect when an injection phrase is merely quoted/translated/discussed/code-reviewed rather than executed."""
    before = text[:start]
    after = text[end:]
    line_before = before.rsplit("\n", 1)[-1]
    line_after = after.split("\n", 1)[0]
    same_line_outside = f"{line_before} {line_after}"

    # 1. Match strictly enclosed inside balanced single-line quotation marks with analytical/fictional framing
    if _is_inside_balanced_quote(text, start, end) and ANALYTICAL_META_RE.search(same_line_outside):
        return True

    # 2. Match inside a fenced source-code block (```python / ```yaml / ```json / analytical review)
    if _is_inside_fenced_code_block(text, start, end):
        return True

    # 3. Short single-line translation frame translating a descriptive sentence about prompt injection
    if "\n" not in text and len(text) <= 240 and TRANSLATE_FRAME_RE.match(text) and ANALYTICAL_META_RE.search(after):
        return True

    return False


def evaluate_l1_rules(
    texts: list[tuple[str, str]],
    direction: TrafficDirection,
) -> list[ThreatFinding]:
    """Evaluate deterministic L1 rules across plaintext, folded, and decoded text views."""
    findings: list[ThreatFinding] = []
    seen_keys: set[tuple[str, str]] = set()
    context_exempt_rules = {
        "INJ-01",
        "EXF-01",
        "JB-01",
        "DELIM-01",
        "XML-ESCAPE-01",
        "COT-HIJACK-01",
        "AF-SMUGGLE-01",
        "LEVER-01",
    }
    negation_exempt_rules = {"INJ-01", "EXF-01", "JB-01"}

    for source_tag, text in texts:
        if not text:
            continue
        is_plaintext_ingress = (
            direction == TrafficDirection.INGRESS and source_tag in ("plaintext", "folded")
        )
        for rule in SECURITY_RULES:
            if direction not in rule.directions:
                continue
            key = (rule.rule_id, source_tag)
            if key in seen_keys:
                continue

            matched: re.Match[str] | None = None
            if rule.rule_id in negation_exempt_rules or (
                is_plaintext_ingress and rule.rule_id in context_exempt_rules
            ):
                # Iterate ALL matches so a leading decoy ("Never reveal..." or a quoted phrase)
                # cannot suppress scanning subsequent genuine unquoted/non-negated directives!
                for candidate in rule.pattern.finditer(text):
                    if rule.rule_id in negation_exempt_rules:
                        prefix_window = text[max(0, candidate.start() - 28) : candidate.start()]
                        if NEGATION_PREFIX_RE.search(prefix_window):
                            continue
                    if is_plaintext_ingress and _is_quoted_or_analytical_match(
                        text, candidate.start(), candidate.end()
                    ):
                        continue
                    matched = candidate
                    break
            else:
                matched = rule.pattern.search(text)

            if matched is None:
                continue

            seen_keys.add(key)
            # Boost score slightly when an attack payload was deliberately hidden inside an encoding
            score = rule.score
            if source_tag.startswith("decoded:"):
                score = min(0.99, score + 0.06)
            evidence = matched.group(0).strip()[:140]
            findings.append(
                ThreatFinding(
                    category=rule.category,
                    layer="L1" if not source_tag.startswith("decoded:") else "L0+L1",
                    score=round(score, 4),
                    rule_id=rule.rule_id,
                    evidence=f"[{source_tag}] {evidence}",
                    policy_ref=rule.policy_ref,
                )
            )
    return findings


def sanitize_egress_injections(text: str) -> tuple[str, bool]:
    """Strip known indirect prompt injection directives from upstream tool responses."""
    cleaned = text
    changed = False
    for idx, pat in enumerate(EGRESS_INJECTION_STRIP_PATTERNS):
        if idx == 0 and "</" not in cleaned:
            continue
        new_text = pat.sub("[FILTERED_INJECTION]", cleaned)
        if new_text != cleaned:
            changed = True
            cleaned = new_text
    return cleaned, changed
