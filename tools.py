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
    level: str = Field(default="")
    title: str = Field(default="")
    core_mission: str = Field(default="")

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
def get_company_job_levels() -> str:
    """返回公司内部完整职级列表"""
    return json.dumps([
        {"level": "P1", "name": "初级工程师"},
        {"level": "P2", "name": "中级工程师"},
        {"level": "P3", "name": "高级工程师"},
        {"level": "P4", "name": "资深工程师"},
        {"level": "P5", "name": "专家"},
    ], ensure_ascii=False)

@tool
@log_tool_call
def generate_job_levels() -> List[dict]:
    """生成推荐岗位职级卡片"""
    options = [
        {"label": "P1 - 初级工程师", "value": "P1"},
        {"label": "P2 - 中级工程师", "value": "P2"},
        {"label": "P3 - 高级工程师", "value": "P3"},
        {"label": "P4 - 资深工程师", "value": "P4"},
        {"label": "P5 - 专家", "value": "P5",}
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
def update_job_basics(title: str, core_mission: str) -> str:
    """Update job_definition basics. Collect title and core_mission first, then decide level later."""
    PROFILE.job_definition.title = title
    PROFILE.job_definition.core_mission = core_mission
    return "✅ 岗位名称与核心任务已更新"

@tool
@log_tool_call
def update_job_level(level: Literal["P1", "P2", "P3", "P4", "P5"]) -> str:
    """Set job_definition.level after user confirms the recommended level."""
    PROFILE.job_definition.level = level
    return "✅ 职级已更新"

def update_job_definition(level: str, title: str, core_mission: str) -> str:
    """更新岗位定义"""
    PROFILE.job_definition = JobDefinition(level=level, title=title, core_mission=core_mission)
    return "✅ 岗位定义已更新"

@tool
@log_tool_call
def update_JobProfile_section(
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
def generate_recommend_for_section(section: Literal["hard_skills", "experience_quality", "nice_to_have"]) -> List[dict]:
    """基于岗位定义job_definition生成对应section的推荐项(硬实力/经验质量/加分项)"""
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
def finish_profile() -> str:
    """完成整个画像"""
    logger.info("\n🎉 === 最终岗位画像 ===")
    logger.info("%s", PROFILE.model_dump_json(indent=2, ensure_ascii=False))
    return "✅ 岗位画像已完整生成！"

# 导出所有工具
all_tools = [
    generate_job_levels,
    get_current_profile,
    update_job_basics,
    update_job_level,
    update_JobProfile_section,
    generate_recommend_for_section,
    decide_collection_mode,
    generate_veto_form_button,
    finish_profile,
]
