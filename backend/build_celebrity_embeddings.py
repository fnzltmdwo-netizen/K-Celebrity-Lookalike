import csv
import json
import os
from datetime import datetime

import cv2
import numpy as np
from insightface.app import FaceAnalysis

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "celebrity.csv")
CROPPED_DIR = os.path.join(BASE_DIR, "cropped_images")
OUTPUT_NPZ_PATH = os.path.join(BASE_DIR, "celebrity_embeddings.npz")
OUTPUT_JSON_PATH = os.path.join(BASE_DIR, "celebrity_embeddings_info.json")
FAILED_CSV_PATH = os.path.join(BASE_DIR, "failed_embeddings.csv")

EXPECTED_EMBEDDING_SIZE = 512
MIN_DETECTION_SCORE = 0.40


def create_face_app():
    print("\nInsightFace 모델 불러오는 중...")

    face_app = FaceAnalysis(
        name="buffalo_l",
        providers=[
            "CPUExecutionProvider"
        ],
    )

    face_app.prepare(
        ctx_id=-1,
        det_size=(640, 640),
    )

    print("InsightFace 모델 준비 완료\n")

    return face_app


def load_celebrities():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"celebrity.csv를 찾을 수 없습니다.\n{CSV_PATH}"
        )

    celebrities = []

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            name = str(
                row.get("name", "")
            ).strip()

            job = str(
                row.get("job", "")
            ).strip()

            group = str(
                row.get("group", "")
            ).strip()

            image = str(
                row.get("image", "")
            ).strip()

            if not name or not image:
                continue

            celebrities.append(
                {
                    "name": name,
                    "job": job,
                    "group": group,
                    "image": image,
                    "image_filename": (
                        f"{os.path.splitext(image)[0]}.jpg"
                    ),
                }
            )

    return celebrities


def make_failed_item(
    celebrity,
    reason,
):
    return {
        "name": celebrity.get(
            "name",
            "",
        ),
        "job": celebrity.get(
            "job",
            "",
        ),
        "group": celebrity.get(
            "group",
            "",
        ),
        "image": celebrity.get(
            "image",
            "",
        ),
        "reason": str(reason),
    }


def save_failed_list(
    failed_items,
):
    fieldnames = [
        "name",
        "job",
        "group",
        "image",
        "reason",
    ]

    with open(
        FAILED_CSV_PATH,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()

        for item in failed_items:
            writer.writerow(
                {
                    field: item.get(
                        field,
                        "",
                    )
                    for field in fieldnames
                }
            )


def normalize_embedding(
    embedding,
):
    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )

    norm = np.linalg.norm(
        embedding
    )

    if norm == 0:
        raise ValueError(
            "얼굴 벡터 길이가 0입니다."
        )

    return embedding / norm


def select_largest_face(
    faces,
):
    if not faces:
        return None

    return max(
        faces,
        key=lambda face: (
            (
                face.bbox[2]
                - face.bbox[0]
            )
            *
            (
                face.bbox[3]
                - face.bbox[1]
            )
        ),
    )


def extract_embedding(
    face_app,
    image_path,
):
    image = cv2.imread(
        image_path
    )

    if image is None:
        raise ValueError(
            "이미지를 읽을 수 없습니다."
        )

    faces = face_app.get(
        image
    )

    if len(faces) == 0:
        raise ValueError(
            "얼굴을 찾지 못했습니다."
        )

    selected_face = (
        select_largest_face(
            faces
        )
    )

    detection_score = float(
        selected_face.det_score
    )

    if (
        detection_score
        < MIN_DETECTION_SCORE
    ):
        raise ValueError(
            "검출 신뢰도가 너무 낮습니다: "
            f"{detection_score:.3f}"
        )

    embedding = getattr(
        selected_face,
        "normed_embedding",
        None,
    )

    if embedding is None:
        embedding = getattr(
            selected_face,
            "embedding",
            None,
        )

    if embedding is None:
        raise ValueError(
            "얼굴 임베딩을 생성하지 못했습니다."
        )

    embedding = normalize_embedding(
        embedding
    )

    if (
        embedding.shape[0]
        != EXPECTED_EMBEDDING_SIZE
    ):
        raise ValueError(
            "예상하지 못한 벡터 크기: "
            f"{embedding.shape[0]}"
        )

    return {
        "embedding": embedding,
        "face_count": len(faces),
        "detection_score": (
            detection_score
        ),
    }


def save_embedding_database(
    records,
):
    embeddings = np.stack(
        [
            record["embedding"]
            for record in records
        ]
    ).astype(
        np.float32
    )

    np.savez_compressed(
        OUTPUT_NPZ_PATH,
        embeddings=embeddings,
        names=np.array(
            [
                record["name"]
                for record in records
            ],
            dtype=str,
        ),
        jobs=np.array(
            [
                record["job"]
                for record in records
            ],
            dtype=str,
        ),
        groups=np.array(
            [
                record["group"]
                for record in records
            ],
            dtype=str,
        ),
        images=np.array(
            [
                record["image"]
                for record in records
            ],
            dtype=str,
        ),
        image_filenames=np.array(
            [
                record["image_filename"]
                for record in records
            ],
            dtype=str,
        ),
        detection_scores=np.array(
            [
                record["detection_score"]
                for record in records
            ],
            dtype=np.float32,
        ),
    )

    return embeddings.shape


def save_info_json(
    records,
    failed_items,
    embedding_shape,
):
    info = {
        "created_at": (
            datetime.now()
            .isoformat(
                timespec="seconds"
            )
        ),
        "model_name": "buffalo_l",
        "celebrity_count": len(
            records
        ),
        "failed_count": len(
            failed_items
        ),
        "embedding_shape": list(
            embedding_shape
        ),
        "failed_names": [
            item.get(
                "name",
                "",
            )
            for item in failed_items
        ],
    }

    with open(
        OUTPUT_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as json_file:
        json.dump(
            info,
            json_file,
            ensure_ascii=False,
            indent=2,
        )


def main():
    celebrities = (
        load_celebrities()
    )

    face_app = (
        create_face_app()
    )

    records = []
    failed_items = []

    total_count = len(
        celebrities
    )

    print("=" * 60)
    print(
        "연예인 얼굴 벡터 DB 생성 시작"
    )
    print(
        f"전체 인원: {total_count}명"
    )
    print(
        f"입력 폴더: {CROPPED_DIR}"
    )
    print("=" * 60)
    print()

    try:
        for index, celebrity in enumerate(
            celebrities,
            start=1,
        ):
            image_path = os.path.join(
                CROPPED_DIR,
                celebrity[
                    "image_filename"
                ],
            )

            print(
                f"[{index}/{total_count}] "
                f"{celebrity['name']}"
            )

            if not os.path.exists(
                image_path
            ):
                print(
                    "    크롭 이미지 없음"
                )

                failed_items.append(
                    make_failed_item(
                        celebrity,
                        "크롭 이미지 없음",
                    )
                )

                save_failed_list(
                    failed_items
                )

                print()
                continue

            try:
                result = extract_embedding(
                    face_app=face_app,
                    image_path=image_path,
                )

                records.append(
                    {
                        **celebrity,
                        "embedding": result[
                            "embedding"
                        ],
                        "face_count": result[
                            "face_count"
                        ],
                        "detection_score": result[
                            "detection_score"
                        ],
                    }
                )

                print(
                    "    얼굴 벡터 생성 완료"
                )

                print(
                    f"    얼굴 수: "
                    f"{result['face_count']}개"
                )

                print(
                    f"    검출 신뢰도: "
                    f"{result['detection_score']:.3f}"
                )

            except Exception as error:
                print(
                    f"    벡터 생성 실패: "
                    f"{error}"
                )

                failed_items.append(
                    make_failed_item(
                        celebrity,
                        error,
                    )
                )

            save_failed_list(
                failed_items
            )

            print()

    except KeyboardInterrupt:
        print(
            "\n사용자가 실행을 중단했습니다."
        )

    if not records:
        print(
            "\n생성된 얼굴 벡터가 없습니다."
        )
        return

    embedding_shape = (
        save_embedding_database(
            records
        )
    )

    save_info_json(
        records=records,
        failed_items=failed_items,
        embedding_shape=embedding_shape,
    )

    save_failed_list(
        failed_items
    )

    print()
    print("=" * 60)
    print(
        "연예인 얼굴 벡터 DB 생성 완료"
    )
    print(
        f"저장 인원: {len(records)}명"
    )
    print(
        f"벡터 배열: {embedding_shape}"
    )
    print(
        f"실패: {len(failed_items)}명"
    )
    print(
        f"벡터 DB: {OUTPUT_NPZ_PATH}"
    )
    print(
        f"실패 목록: {FAILED_CSV_PATH}"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()
