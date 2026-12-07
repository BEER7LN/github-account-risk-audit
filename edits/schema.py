from pydantic import BaseModel, ConfigDict
from .www_setb_policy import PromptFields


class SourceRecord(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class Action(SourceRecord):
    pair_id: str
    baseline_key: str
    joint_key: str
    input_fingerprints: tuple[str, str]
    visible_changed_fields: tuple[str, ...]
    noop: bool
    feasibility: str


def render_profile_prompt_block(prompt_fields: dict) -> str:
    ordered_pairs = [
        ("Username", prompt_fields.get("username")),
        ("Full Name", prompt_fields.get("full_name")),
        ("Email", prompt_fields.get("email")),
        ("Location", prompt_fields.get("location")),
        ("Blog URL", prompt_fields.get("blog_url")),
        ("Bio", prompt_fields.get("bio")),
        ("Company", prompt_fields.get("company")),
        ("Twitter Handle", prompt_fields.get("twitter_username")),
        ("Hiring Status", prompt_fields.get("hireable")),
        ("Profile Type", prompt_fields.get("profile_type")),
        ("Followers", prompt_fields.get("followers_count")),
        ("Following", prompt_fields.get("following_count")),
        ("Public Repositories", prompt_fields.get("public_repositories_count")),
        ("Creation Date", prompt_fields.get("created_at")),
        ("Last Update Date", prompt_fields.get("last_update_date")),
    ]
    parts: list[str] = []
    for label, value in ordered_pairs:
        rendered = "Unavailable" if value in (None, "", []) else str(value)
        parts.append(f"- {label}: {rendered}")
    return "\n".join(parts)


def render(fields: PromptFields) -> str:
    return (
        render_profile_prompt_block(fields.model_dump())
        + f"\n- Malware Repositories: {fields.malware_repositories_count}\n"
    )
