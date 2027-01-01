"""Controlled topic labels shared by capture formats and providers."""

ENGINEERING = {
    "harness": "improve the agent itself, its configuration, skills, hooks, prompts or context",
    "coding-workflow": "use coding agents to plan, implement, review or ship software",
    "agent-systems": "build, host, coordinate or supervise agents and their runtimes",
    "infrastructure": "model serving, routing, evaluation, policies and agent infrastructure",
}
APPLICATIONS = {
    "ai-social-media": "audience research, hooks, content creation, repurposing or distribution",
    "ai-knowledge": "second brains, memory, note-taking, knowledge retrieval and verification",
    "ai-automation": "automating browser, app, database or recurring operational tasks",
    "ai-product-design": "product decisions, UI, design, visual assets or presentations",
    "ai-productivity": "individual work, dictation, meetings and personal assistance",
    "ai-analysis": "using AI to research competitors, markets, companies or investments",
    "ai-industry": "AI developments, research trends, business models or forecasts",
}
CHOICES = {**ENGINEERING, **APPLICATIONS}
TOPIC_SCHEMA = {"type": "string", "enum": ["none", *CHOICES]}
RULES = """
- ai_topic: choose the main AI use case by the outcome the reader can achieve, in any
folder and language. Use none for non-AI material or insufficient evidence. Classify
the purpose even when the label is absent from the text. For engineering choose
one of the first four values. The folder, tool and publication channel are independent.
- ai_secondary: none unless a second distinct application is actually taught. Never
choose two engineering values. Keep topic labels out of tags. Use tags for specific
techniques and tools, e.g. claude-code, codex, skills. Avoid ai-tools, ai-agents and llm-tooling.
A tweet on upgrading Codex hooks is harness. Drafting X posts with Claude Code is
ai-social-media. Using LlamaAI for DeFi research is ai-analysis in Crypto.
""" + "\n".join(f"{key}: {value}" for key, value in CHOICES.items()) + "\n"


def classify_tags(data: dict, tags: list[str], limit: int) -> list[str]:
    selected = []
    for field in ("ai_topic", "ai_secondary"):
        topic = data.get(field)
        if not isinstance(topic, str) or topic not in CHOICES:
            break
        if topic in ENGINEERING:
            if "ai-engineering" in selected:
                continue
            selected.append("ai-engineering")
        selected.append(topic)
    reserved = {*APPLICATIONS, "ai-engineering"}
    if selected:
        reserved.update(ENGINEERING)
        reserved.update({"ai-agents", "ai-tools", "llm-tooling", "ai-infrastructure"})
    for tag in tags:
        if tag not in selected and tag not in reserved:
            selected.append(tag)
    return selected[:limit]
