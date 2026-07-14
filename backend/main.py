import os
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis

from gpt_matcher import (
    OPENAI_API_KEY,
    add_gpt_explanations,
    create_default_explanations,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

EMBEDDING_DB_PATH = os.path.join(BASE_DIR, "celebrity_embeddings.npz")
CROPPED_IMAGE_DIR = os.path.join(BASE_DIR, "cropped_images")
FRONTEND_DIR = os.path.join(PROJECT_DIR, "frontend")

MODEL_NAME = "buffalo_l"
DETECTION_SIZE = (640, 640)
TOP_K = 20
FINAL_TOP_K = 3
MIN_DETECTION_SCORE = 0.50
MAX_UPLOAD_SIZE = 10 * 1024 * 1024

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}

FACE_APP = None
CELEBRITY_DATABASE = None


def create_face_app():
    print("\nInsightFace 모델 불러오는 중...")

    face_app = FaceAnalysis(
        name=MODEL_NAME,
        providers=["CPUExecutionProvider"],
    )

    face_app.prepare(
        ctx_id=-1,
        det_size=DETECTION_SIZE,
    )

    print("InsightFace 모델 준비 완료\n")
    return face_app


def load_celebrity_database():
    if not os.path.exists(EMBEDDING_DB_PATH):
        raise FileNotFoundError(
            "celebrity_embeddings.npz가 없습니다. "
            "먼저 build_celebrity_embeddings.py를 실행하세요."
        )

    database = np.load(EMBEDDING_DB_PATH)

    required_keys = {
        "embeddings",
        "names",
        "jobs",
        "groups",
        "images",
        "image_filenames",
    }

    missing_keys = required_keys - set(database.files)

    if missing_keys:
        raise ValueError(
            "연예인 DB에 필요한 정보가 없습니다: "
            + ", ".join(sorted(missing_keys))
        )

    embeddings = database["embeddings"].astype(np.float32)

    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("연예인 얼굴 벡터 DB 형식이 잘못됐습니다.")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0

    return {
        "embeddings": embeddings / norms,
        "names": database["names"],
        "jobs": database["jobs"],
        "groups": database["groups"],
        "images": database["images"],
        "image_filenames": database["image_filenames"],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global FACE_APP
    global CELEBRITY_DATABASE

    print("\n" + "=" * 60)
    print("K-Celebrity Lookalike API 시작")
    print("=" * 60)

    FACE_APP = create_face_app()
    CELEBRITY_DATABASE = load_celebrity_database()

    print(
        "연예인 얼굴 DB 로드 완료: "
        f"{len(CELEBRITY_DATABASE['names'])}명"
    )

    if OPENAI_API_KEY:
        print("OpenAI API 키 확인 완료")
        print("GPT는 순위를 바꾸지 않고 설명만 생성합니다.")
    else:
        print("OpenAI API 키 없음 → 기본 설명 사용")

    print("=" * 60 + "\n")

    yield

    FACE_APP = None
    CELEBRITY_DATABASE = None


app = FastAPI(
    title="K-Celebrity Lookalike API",
    description="InsightFace가 순위를 결정하고 GPT는 설명만 생성합니다.",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(CROPPED_IMAGE_DIR, exist_ok=True)

app.mount(
    "/celebrity-images",
    StaticFiles(directory=CROPPED_IMAGE_DIR),
    name="celebrity-images",
)


def select_largest_face(faces):
    if not faces:
        return None

    return max(
        faces,
        key=lambda face: (
            (face.bbox[2] - face.bbox[0])
            * (face.bbox[3] - face.bbox[1])
        ),
    )


def normalize_embedding(embedding):
    embedding = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding)

    if norm == 0:
        raise ValueError("얼굴 벡터 길이가 0입니다.")

    return embedding / norm


def decode_uploaded_image(image_bytes):
    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise ValueError("이미지를 읽을 수 없습니다.")

    return image


def extract_user_face(image):
    if FACE_APP is None:
        raise RuntimeError("얼굴 분석 모델이 준비되지 않았습니다.")

    faces = FACE_APP.get(image)

    if not faces:
        raise ValueError(
            "사진에서 얼굴을 찾지 못했습니다. "
            "밝고 선명한 정면 사진을 사용해주세요."
        )

    selected_face = select_largest_face(faces)
    detection_score = float(selected_face.det_score)

    if detection_score < MIN_DETECTION_SCORE:
        raise ValueError(
            "얼굴 검출 신뢰도가 너무 낮습니다. "
            "밝고 선명한 정면 사진을 사용해주세요."
        )

    embedding = getattr(selected_face, "normed_embedding", None)

    if embedding is None:
        embedding = getattr(selected_face, "embedding", None)

    if embedding is None:
        raise ValueError("얼굴 특징 벡터를 생성하지 못했습니다.")

    return {
        "embedding": normalize_embedding(embedding),
        "face_count": len(faces),
        "detection_score": detection_score,
        "bbox": selected_face.bbox.astype(float).tolist(),
    }


def similarity_to_score(similarity):
    """
    실제 동일인 확률이 아니라 상대적 얼굴 유사도 표시값입니다.
    기존처럼 GPT가 80~90점을 임의로 만들지 않습니다.
    """

    return max(0.0, min(similarity * 100.0, 100.0))


def find_top_matches(user_embedding, top_k=TOP_K):
    if CELEBRITY_DATABASE is None:
        raise RuntimeError("연예인 얼굴 DB가 준비되지 않았습니다.")

    similarities = CELEBRITY_DATABASE["embeddings"] @ user_embedding
    count = min(top_k, len(similarities))
    indices = np.argsort(similarities)[::-1][:count]

    matches = []

    for rank, database_index in enumerate(indices, start=1):
        similarity = float(similarities[database_index])
        filename = str(
            CELEBRITY_DATABASE["image_filenames"][database_index]
        )

        matches.append(
            {
                "rank": rank,
                "name": str(
                    CELEBRITY_DATABASE["names"][database_index]
                ),
                "job": str(
                    CELEBRITY_DATABASE["jobs"][database_index]
                ),
                "group": str(
                    CELEBRITY_DATABASE["groups"][database_index]
                ),
                "image_filename": filename,
                "image_url": f"/celebrity-images/{filename}",
                "cosine_similarity": round(similarity, 6),
                "score": round(similarity_to_score(similarity), 1),
            }
        )

    return matches


def create_final_result(image_bytes, content_type, matches):
    fixed_top3 = [
        {**candidate, "rank": rank}
        for rank, candidate in enumerate(matches[:FINAL_TOP_K], start=1)
    ]

    try:
        explained = add_gpt_explanations(
            user_image_bytes=image_bytes,
            top3=fixed_top3,
            user_mime_type=content_type or "image/jpeg",
        )

        return {
            "method": (
                "insightface_rank_gpt_explanation"
                if OPENAI_API_KEY
                else "insightface_only"
            ),
            **explained,
        }

    except Exception as error:
        print(f"GPT 설명 생성 실패: {type(error).__name__}: {error}")

        fallback = create_default_explanations(fixed_top3)

        return {
            "method": "insightface_only",
            "gpt_error": str(error),
            **fallback,
        }


@app.get("/api/status")
def status():
    count = (
        len(CELEBRITY_DATABASE["names"])
        if CELEBRITY_DATABASE is not None
        else 0
    )

    return {
        "message": "K-Celebrity Lookalike API",
        "status": "running",
        "version": "3.0.0",
        "celebrity_count": count,
        "model_ready": FACE_APP is not None,
        "database_ready": CELEBRITY_DATABASE is not None,
        "openai_ready": bool(OPENAI_API_KEY),
        "ranking_method": "InsightFace only",
        "gpt_role": "explanation only",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="JPG, PNG, WEBP 이미지를 사용해주세요.",
        )

    image_bytes = await image.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="업로드한 이미지가 비어 있습니다.",
        )

    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="이미지 용량은 10MB 이하여야 합니다.",
        )

    try:
        print("\n" + "=" * 60)
        print(f"분석 시작: {image.filename}")

        user_face = extract_user_face(
            decode_uploaded_image(image_bytes)
        )

        matches = find_top_matches(
            user_embedding=user_face["embedding"],
            top_k=TOP_K,
        )

        print(
            "InsightFace 고정 Top3: "
            + ", ".join(match["name"] for match in matches[:3])
        )

        final_result = create_final_result(
            image_bytes=image_bytes,
            content_type=image.content_type,
            matches=matches,
        )

        print("순위는 InsightFace 결과에서 변경되지 않았습니다.")
        print("=" * 60 + "\n")

        response = {
            "success": True,
            "filename": image.filename,
            "face_count": user_face["face_count"],
            "detection_score": round(
                user_face["detection_score"],
                6,
            ),
            "bbox": [round(value, 2) for value in user_face["bbox"]],
            "selection_method": final_result["method"],
            "summary": final_result["summary"],
            "top3": final_result["top3"],
            "matches": matches,
        }

        if "gpt_error" in final_result:
            response["gpt_error"] = final_result["gpt_error"]

        return response

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        print(f"서버 분석 오류: {type(error).__name__}: {error}")

        raise HTTPException(
            status_code=500,
            detail="이미지를 분석하는 중 서버 오류가 발생했습니다.",
        ) from error


# 모든 API 경로보다 아래에 있어야 함
if not os.path.exists(FRONTEND_DIR):
    raise RuntimeError(f"frontend 폴더가 없습니다: {FRONTEND_DIR}")

app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend",
)
