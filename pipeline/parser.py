import json
from dataclasses import dataclass
from typing import Optional


@dataclass
class ParsedResult:
    img_index: int
    tags: list[str]
    category: str
    description: str
    parse_success: bool
    parse_error: Optional[str] = None


def parse_response(raw: str, expected_n: int) -> list[ParsedResult]:
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip().startswith("{")]

    if len(lines) != expected_n:
        err = f"Expected {expected_n} JSON lines, got {len(lines)}"
        return [ParsedResult(i, [], "", "", False, err) for i in range(expected_n)]

    results = []
    for i, line in enumerate(lines):
        try:
            obj = json.loads(line)
            if obj.get("img") != i + 1:
                raise ValueError(f"img index mismatch: expected {i+1}, got {obj.get('img')}")
            results.append(ParsedResult(
                img_index=i,
                tags=obj.get("tags", []),
                category=obj.get("category", "other"),
                description=obj.get("description", ""),
                parse_success=True,
            ))
        except (json.JSONDecodeError, ValueError) as e:
            results.append(ParsedResult(i, [], "", "", False, str(e)))

    return results
