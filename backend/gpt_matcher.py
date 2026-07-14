import base64
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()

CLIENT = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "explanations": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "reason": {"type": "string"},
                    "similar_features": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 4,
                    },
                },
                "required": ["name", "reason", "similar_features"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "explanations"],
    "additionalProperties": False,
}


def image_bytes_to_data_url(image_bytes: bytes, mime_type: str) -> str:
    if not image_bytes:
        raise ValueError("사용자 이미지가 비어 있습니다.")

    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def create_default_explanations(top3: list[dict[str, Any]]) -> dict[str, Any]:
    reasons = [
        "얼굴 전체 비율과 이목구비 배치에서 가장 높은 벡터 유사도를 보였습니다.",
        "눈매와 얼굴형을 중심으로 후보군 안에서 상대적으로 높은 유사도를 보였습니다.",
        "코와 입매, 전체적인 얼굴 비율이 후보군 안에서 비슷하게 분석됐습니다.",
    ]

    result = []

    for rank, candidate in enumerate(top3[:3], start=1):
        result.append(
            {
                **candidate,
                "rank": rank,
                "reason": reasons[rank - 1],
                "similar_features": ["얼굴형", "이목구비 배치"],
            }
        )

    return {
        "summary": "InsightFace 얼굴 벡터 유사도를 기준으로 상위 3명을 선정했습니다.",
        "top3": result,
    }


def build_content(
    user_image_bytes: bytes,
    user_mime_type: str,
    top3: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidate_lines = []

    for candidate in top3:
        candidate_lines.append(
            f"{candidate['rank']}위: {candidate['name']} / "
            f"코사인 유사도 {candidate.get('cosine_similarity', 0):.6f} / "
            f"표시 점수 {candidate.get('score', 0):.1f}"
        )

    allowed_names = ", ".join(candidate["name"] for candidate in top3)

    prompt = f"""
첫 번째 이미지는 사용자 사진입니다.

InsightFace 얼굴 벡터 분석으로 아래 순위가 이미 확정되었습니다.

{chr(10).join(candidate_lines)}

당신은 순위나 점수를 다시 정하지 않습니다.
각 후보가 사용자와 어떤 외형적 특징에서 상대적으로 비슷하게 분석됐는지만 설명하세요.

반드시 지켜야 할 규칙:
1. 순위를 절대로 변경하지 마세요.
2. 새로운 연예인을 추가하지 마세요.
3. 점수를 만들거나 수정하지 마세요.
4. 닮지 않은 부분을 억지로 과장하지 마세요.
5. 확신이 낮으면 '상대적으로 비슷하게 분석됐다'고 표현하세요.
6. 얼굴형, 눈매, 이목구비 배치, 코, 입매, 턱선처럼 보이는 외형만 설명하세요.
7. 성격, 나이, 건강, 인종 등 민감하거나 보이지 않는 특성을 추측하지 마세요.
8. 각 reason은 한국어 한 문장으로 작성하세요.
9. similar_features는 짧은 특징 2~4개로 작성하세요.
10. 허용 이름은 다음 세 명뿐입니다: {allowed_names}
""".strip()

    return [
        {"type": "input_text", "text": prompt},
        {
            "type": "input_image",
            "image_url": image_bytes_to_data_url(
                user_image_bytes,
                user_mime_type,
            ),
            "detail": "high",
        },
    ]


def validate_and_merge(
    parsed: dict[str, Any],
    top3: list[dict[str, Any]],
) -> dict[str, Any]:
    candidate_map = {candidate["name"]: candidate for candidate in top3}
    explanations = parsed.get("explanations", [])

    if len(explanations) != 3:
        raise ValueError("GPT 설명 결과가 정확히 3명이 아닙니다.")

    explanation_map = {}

    for item in explanations:
        name = str(item.get("name", "")).strip()

        if name not in candidate_map:
            raise ValueError(f"허용되지 않은 이름입니다: {name}")

        if name in explanation_map:
            raise ValueError(f"중복된 후보 설명입니다: {name}")

        reason = str(item.get("reason", "")).strip()
        features = [
            str(feature).strip()
            for feature in item.get("similar_features", [])
            if str(feature).strip()
        ]

        explanation_map[name] = {
            "reason": reason or "얼굴 벡터 분석에서 상대적으로 높은 유사도를 보였습니다.",
            "similar_features": features[:4] if len(features) >= 2 else ["얼굴형", "이목구비 배치"],
        }

    merged = []

    # InsightFace 순서 그대로 유지
    for candidate in top3:
        explanation = explanation_map.get(
            candidate["name"],
            {
                "reason": "얼굴 벡터 분석에서 상대적으로 높은 유사도를 보였습니다.",
                "similar_features": ["얼굴형", "이목구비 배치"],
            },
        )

        merged.append(
            {
                **candidate,
                "reason": explanation["reason"],
                "similar_features": explanation["similar_features"],
            }
        )

    return {
        "summary": str(parsed.get("summary", "")).strip()
        or "InsightFace 순위를 유지한 채 얼굴 특징 설명을 생성했습니다.",
        "top3": merged,
    }


def add_gpt_explanations(
    user_image_bytes: bytes,
    top3: list[dict[str, Any]],
    user_mime_type: str = "image/jpeg",
) -> dict[str, Any]:
    if len(top3) < 3:
        raise ValueError("설명할 Top3 후보가 부족합니다.")

    fixed_top3 = [
        {**candidate, "rank": rank}
        for rank, candidate in enumerate(top3[:3], start=1)
    ]

    if CLIENT is None:
        return create_default_explanations(fixed_top3)

    response = CLIENT.responses.create(
        model=OPENAI_MODEL,
        input=[
            {
                "role": "user",
                "content": build_content(
                    user_image_bytes,
                    user_mime_type,
                    fixed_top3,
                ),
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "celebrity_match_explanations",
                "strict": True,
                "schema": EXPLANATION_SCHEMA,
            }
        },
    )

    if not response.output_text:
        raise ValueError("GPT 설명 응답이 비어 있습니다.")

    try:
        parsed = json.loads(response.output_text)
    except json.JSONDecodeError as error:
        raise ValueError("GPT 설명 JSON을 해석하지 못했습니다.") from error

    return validate_and_merge(parsed, fixed_top3)
