from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Literal, List, Callable
import json
import functools
from logger_config import get_logger

logger = get_logger(__name__)

def log_tool_call(func: Callable):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger.info("\n--- [Tool Call] %s ---", func.__name__)
        if args:
            logger.info("Args: %s", args)
        if kwargs:
            logger.info("Kwargs: %s", kwargs)
        result = func(*args, **kwargs)
        logger.info("Result: %s...", str(result)[:500])
        logger.info("--- [End Tool] ---\n")
        return result
    return wrapper

class JobDefinition(BaseModel):
    level: str = ""
    title: str = ""
    tasks: str = ""

class JobProfile(BaseModel):
    job_definition: JobDefinition = Field(default_factory=JobDefinition)
    hard_skills: List[str] = Field(default_factory=list)
    experience_quality: List[str] = Field(default_factory=list)
    nice_to_have: List[str] = Field(default_factory=list)
    veto_items: List[str] = Field(default_factory=list)

# ==================== MVP 全局状态（本地验证用）===================
PROFILE: JobProfile = JobProfile()

class CardItem(BaseModel):
    id: str
    type: str          # recommendation / quick_form / button / veto_form
    section: str
    title: str
    items: List[dict] | List[str] | None = None
    action: str | None = None   # multi_select / fill / open_form

# ==================== 所有工具 ====================

@tool
@log_tool_call
def render_company_job_levels() -> List[dict]:
    """返回公司内部完整职级列表（单选卡片）"""
    options = [
        {"label": "P1 - 初级工程师", "value": "P1"},
        {"label": "P2 - 中级工程师", "value": "P2"},
        {"label": "P3 - 高级工程师", "value": "P3"},
        {"label": "P4 - 资深工程师", "value": "P4"},
        {"label": "P5 - 专家", "value": "P5"},
    ]
    return [CardItem(
        id="job_level_select",
        type="single_select",
        section="job_definition",
        title="选择目标职级（单选）",
        items=options,
        action="select_job_level"
    ).model_dump()]

@tool
@log_tool_call
def get_current_profile() -> str:
    """获取当前完整的岗位画像"""
    return PROFILE.model_dump_json(indent=2, ensure_ascii=False)

@tool
@log_tool_call
def update_job_definition(level: str, title: str, tasks: str) -> str:
    """更新岗位定义"""
    PROFILE.job_definition = JobDefinition(level=level, title=title, tasks=tasks)
    return "✅ 岗位定义已更新"

@tool
@log_tool_call
def add_to_section(
    section: Literal["hard_skills", "experience_quality", "nice_to_have", "veto_items"],
    items: List[str],
) -> str:
    """向JobProfile的指定 section 添加 items"""
    if section == "hard_skills":
        PROFILE.hard_skills.extend(items)
    elif section == "experience_quality":
        PROFILE.experience_quality.extend(items)
    elif section == "nice_to_have":
        PROFILE.nice_to_have.extend(items)
    elif section == "veto_items":
        PROFILE.veto_items.extend(items)
    return f"✅ {section} 已添加 {len(items)} 项"

@tool
@log_tool_call
def get_recommendations_for_section(section: Literal["hard_skills", "experience_quality", "nice_to_have"]) -> List[dict]:
    """基于当前岗位生成推荐项卡片"""
    mock = {
        "hard_skills": ["熟练使用 React/Vue", "3年以上前端开发经验", "熟悉 TypeScript"],
        "experience_quality": ["主导过大型项目重构", "带过 3 人以上团队", "参与过开源项目"],
        "nice_to_have": ["有 AI 产品经验", "英语流利", "有专利/论文"]
    }
    items = mock.get(section, [])
    return [CardItem(
        id=f"rec_{section}_{i}",
        type="recommendation",
        section=section,
        title=f"推荐 {section}",
        items=[items[i]],
        action="multi_select"
    ).model_dump() for i in range(len(items))]

@tool
@log_tool_call
def render_multi_select_card(
    section: Literal["hard_skills", "experience_quality", "nice_to_have"],
    title: str,
    options: List[str],
) -> List[dict]:
    """渲染多选卡片（纯渲染：section + title + options）"""
    return [CardItem(
        id=f"{section}_multi_select",
        type="multi_select",
        section=section,
        title=title,
        items=[{"label": o, "value": o} for o in options],
        action="multi_select"
    ).model_dump()]

@tool
@log_tool_call
def generate_quick_form() -> List[dict]:
    """生成快速填写表单卡片"""
    return [CardItem(
        id="quick_form",
        type="quick_form",
        section="fast_mode",
        title="🚀 快速模式：一次性填写 hard_skills / experience_quality / nice_to_have",
        items=None,
        action="fill_sections"
    ).model_dump()]

@tool
@log_tool_call
def decide_collection_mode(familiarity: Literal["familiar", "unfamiliar"]) -> List[dict]:
    """根据用户画像中的熟悉程度决定收集模式，并返回对应卡片"""
    if familiarity == "familiar":
        return [CardItem(
            id="quick_form",
            type="quick_form",
            section="fast_mode",
            title="🚀 快速模式：一次性填写 hard_skills / experience_quality / nice_to_have",
            items=None,
            action="fill_sections"
        ).model_dump()]
    return [CardItem(
        id="guided_mode",
        type="info",
        section="guided_mode",
        title="将采用引导式提问逐步收集信息",
        items=None,
        action=None
    ).model_dump()]

@tool
@log_tool_call
def generate_veto_form_button() -> List[dict]:
    """生成一票否决项按钮"""
    return [CardItem(
        id="veto_btn",
        type="button",
        section="veto_items",
        title="填写一票否决项",
        action="open_veto_form"
    ).model_dump()]

@tool
@log_tool_call
def assess_completeness() -> dict:
    """自检当前画像完整度"""
    return {
        "job_definition_complete": bool(PROFILE.job_definition.level and PROFILE.job_definition.title),
        "core_sections_complete": len(PROFILE.hard_skills) >= 2,
        "veto_items_complete": len(PROFILE.veto_items) > 0,
        "suggestion": "岗位定义已完善，继续收集硬实力" if not bool(PROFILE.job_definition.level) else "可以进入 review"
    }

@tool
@log_tool_call
def finish_profile() -> str:
    """完成整个画像"""
    logger.info("\n🎉 === 最终岗位画像 ===")
    logger.info("%s", PROFILE.model_dump_json(indent=2, ensure_ascii=False))
    return "✅ 岗位画像已完整生成！"

# 导出所有工具
all_tools = [
    render_company_job_levels,
    get_current_profile,
    update_job_definition,
    add_to_section,
    get_recommendations_for_section,
    render_multi_select_card,
    decide_collection_mode,
    generate_veto_form_button,
    assess_completeness,
    finish_profile,
]
