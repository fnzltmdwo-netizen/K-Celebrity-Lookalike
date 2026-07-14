import csv
import os

import cv2
from insightface.app import FaceAnalysis
from PIL import Image


# ==================================================
# 경로 설정
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

CSV_PATH = os.path.join(
    BASE_DIR,
    "celebrity.csv"
)

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "images"
)

CROPPED_DIR = os.path.join(
    BASE_DIR,
    "cropped_images"
)

FAILED_CSV_PATH = os.path.join(
    BASE_DIR,
    "failed_face_crop.csv"
)


# ==================================================
# 설정
# ==================================================

OUTPUT_SIZE = 600

FACE_PADDING = 0.65

MIN_FACE_SIZE = 50

MODEL_NAME = "buffalo_l"

DETECTION_SIZE = (
    640,
    640
)


# ==================================================
# InsightFace 준비
# ==================================================

def create_face_app():
    print()
    print(
        "InsightFace 모델 불러오는 중..."
    )

    face_app = FaceAnalysis(
        name=MODEL_NAME,
        providers=[
            "CPUExecutionProvider"
        ]
    )

    face_app.prepare(
        ctx_id=-1,
        det_size=DETECTION_SIZE
    )

    print(
        "InsightFace 모델 준비 완료"
    )
    print()

    return face_app


# ==================================================
# CSV 불러오기
# ==================================================

def load_celebrities():
    if not os.path.exists(
        CSV_PATH
    ):
        raise FileNotFoundError(
            "celebrity.csv를 찾을 수 없습니다.\n"
            f"{CSV_PATH}"
        )

    celebrities = []

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as csv_file:

        reader = csv.DictReader(
            csv_file
        )

        for row in reader:
            name = str(
                row.get(
                    "name",
                    ""
                )
            ).strip()

            job = str(
                row.get(
                    "job",
                    ""
                )
            ).strip()

            group = str(
                row.get(
                    "group",
                    ""
                )
            ).strip()

            image = str(
                row.get(
                    "image",
                    ""
                )
            ).strip()

            if not name or not image:
                continue

            filename_without_extension = (
                os.path.splitext(
                    image
                )[0]
            )

            image_filename = (
                f"{filename_without_extension}.jpg"
            )

            celebrities.append(
                {
                    "name": name,
                    "job": job,
                    "group": group,
                    "image": image,
                    "image_filename": (
                        image_filename
                    )
                }
            )

    return celebrities


# ==================================================
# 실패 항목 만들기
# ==================================================

def make_failed_item(
    celebrity,
    reason
):
    return {
        "name": celebrity.get(
            "name",
            ""
        ),
        "job": celebrity.get(
            "job",
            ""
        ),
        "group": celebrity.get(
            "group",
            ""
        ),
        "image": celebrity.get(
            "image",
            ""
        ),
        "reason": str(
            reason
        )
    }


# ==================================================
# 실패 목록 저장
# ==================================================

def save_failed_list(
    failed_items
):
    fieldnames = [
        "name",
        "job",
        "group",
        "image",
        "reason"
    ]

    with open(
        FAILED_CSV_PATH,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()

        for item in failed_items:
            writer.writerow(
                {
                    field: item.get(
                        field,
                        ""
                    )
                    for field in fieldnames
                }
            )


# ==================================================
# 저장 이미지 정상 여부 확인
# ==================================================

def is_valid_saved_image(
    image_path
):
    try:
        with Image.open(
            image_path
        ) as image:
            image.verify()

        return True

    except Exception:
        return False


# ==================================================
# 가장 큰 얼굴 선택
# ==================================================

def select_largest_face(
    faces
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
        )
    )


# ==================================================
# 얼굴 크롭 영역 계산
# ==================================================

def calculate_crop_box(
    image,
    face
):
    image_height, image_width = (
        image.shape[:2]
    )

    x1, y1, x2, y2 = (
        face.bbox.astype(
            int
        )
    )

    face_width = (
        x2 - x1
    )

    face_height = (
        y2 - y1
    )

    if (
        face_width < MIN_FACE_SIZE
        or face_height < MIN_FACE_SIZE
    ):
        raise ValueError(
            "얼굴이 너무 작습니다: "
            f"{face_width}x{face_height}"
        )

    center_x = (
        x1 + x2
    ) / 2

    center_y = (
        y1 + y2
    ) / 2

    # 머리카락이 잘리지 않도록
    # 중심을 조금 위로 이동
    center_y -= (
        face_height * 0.10
    )

    base_size = max(
        face_width,
        face_height
    )

    crop_size = int(
        base_size
        * (
            1
            + FACE_PADDING * 2
        )
    )

    crop_size = max(
        crop_size,
        250
    )

    left = int(
        center_x
        - crop_size / 2
    )

    top = int(
        center_y
        - crop_size / 2
    )

    right = (
        left + crop_size
    )

    bottom = (
        top + crop_size
    )

    # 이미지 바깥으로 나가면
    # 크롭 영역을 안쪽으로 이동
    if left < 0:
        right -= left
        left = 0

    if top < 0:
        bottom -= top
        top = 0

    if right > image_width:
        difference = (
            right
            - image_width
        )

        left -= difference
        right = image_width

    if bottom > image_height:
        difference = (
            bottom
            - image_height
        )

        top -= difference
        bottom = image_height

    left = max(
        left,
        0
    )

    top = max(
        top,
        0
    )

    right = min(
        right,
        image_width
    )

    bottom = min(
        bottom,
        image_height
    )

    if (
        right <= left
        or bottom <= top
    ):
        raise ValueError(
            "얼굴 크롭 영역이 올바르지 않습니다."
        )

    return (
        left,
        top,
        right,
        bottom
    )


# ==================================================
# 얼굴 검출 및 크롭
# ==================================================

def crop_face(
    face_app,
    input_path,
    output_path
):
    image = cv2.imread(
        input_path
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

    crop_box = calculate_crop_box(
        image,
        selected_face
    )

    left, top, right, bottom = (
        crop_box
    )

    cropped_image = image[
        top:bottom,
        left:right
    ]

    if (
        cropped_image is None
        or cropped_image.size == 0
    ):
        raise ValueError(
            "크롭 결과가 비어 있습니다."
        )

    cropped_image = cv2.resize(
        cropped_image,
        (
            OUTPUT_SIZE,
            OUTPUT_SIZE
        ),
        interpolation=cv2.INTER_LANCZOS4
    )

    save_success = cv2.imwrite(
        output_path,
        cropped_image,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            92
        ]
    )

    if not save_success:
        raise ValueError(
            "크롭 이미지를 저장하지 못했습니다."
        )

    return {
        "face_count": len(
            faces
        ),
        "detection_score": float(
            selected_face.det_score
        ),
        "bbox": (
            selected_face
            .bbox
            .astype(float)
            .tolist()
        ),
        "crop_box": list(
            crop_box
        )
    }


# ==================================================
# 메인 실행
# ==================================================

def main():
    os.makedirs(
        CROPPED_DIR,
        exist_ok=True
    )

    celebrities = (
        load_celebrities()
    )

    face_app = (
        create_face_app()
    )

    total_count = len(
        celebrities
    )

    success_count = 0

    skip_count = 0

    multiple_face_count = 0

    failed_items = []

    print("=" * 60)
    print(
        "InsightFace 얼굴 자동 크롭 시작"
    )
    print(
        f"전체 인원: {total_count}명"
    )
    print(
        f"원본 폴더: {IMAGE_DIR}"
    )
    print(
        f"저장 폴더: {CROPPED_DIR}"
    )
    print("=" * 60)
    print()

    try:
        for index, celebrity in enumerate(
            celebrities,
            start=1
        ):
            name = celebrity[
                "name"
            ]

            image_filename = celebrity[
                "image_filename"
            ]

            input_path = os.path.join(
                IMAGE_DIR,
                image_filename
            )

            output_path = os.path.join(
                CROPPED_DIR,
                image_filename
            )

            print(
                f"[{index}/{total_count}] "
                f"{name}"
            )

            # 원본 이미지가 없으면 실패 기록
            if not os.path.exists(
                input_path
            ):
                print(
                    "    원본 이미지 없음"
                )

                failed_items.append(
                    make_failed_item(
                        celebrity,
                        "원본 이미지 없음"
                    )
                )

                save_failed_list(
                    failed_items
                )

                print()
                continue

            # 이미 정상 크롭된 이미지가 있으면 건너뛰기
            if (
                os.path.exists(
                    output_path
                )
                and os.path.getsize(
                    output_path
                ) > 5000
                and is_valid_saved_image(
                    output_path
                )
            ):
                print(
                    "    이미 크롭됨 → 건너뜀"
                )

                skip_count += 1

                print()
                continue

            # 깨졌거나 불완전한 크롭 파일 삭제
            if os.path.exists(
                output_path
            ):
                try:
                    os.remove(
                        output_path
                    )

                except OSError:
                    pass

            try:
                result = crop_face(
                    face_app=face_app,
                    input_path=input_path,
                    output_path=output_path
                )

                face_count = result[
                    "face_count"
                ]

                detection_score = result[
                    "detection_score"
                ]

                if face_count > 1:
                    multiple_face_count += 1

                    print(
                        f"    얼굴 "
                        f"{face_count}개 감지"
                    )

                    print(
                        "    가장 큰 얼굴 선택"
                    )

                else:
                    print(
                        "    얼굴 1개 감지"
                    )

                print(
                    "    검출 신뢰도: "
                    f"{detection_score:.3f}"
                )

                print(
                    "    저장 완료: "
                    f"cropped_images/"
                    f"{image_filename}"
                )

                success_count += 1

            except Exception as error:
                print(
                    "    크롭 실패: "
                    f"{error}"
                )

                failed_items.append(
                    make_failed_item(
                        celebrity,
                        error
                    )
                )

            save_failed_list(
                failed_items
            )

            print()

    except KeyboardInterrupt:
        print()
        print(
            "사용자가 실행을 중단했습니다."
        )

    finally:
        save_failed_list(
            failed_items
        )

    print()
    print("=" * 60)
    print(
        "InsightFace 얼굴 자동 크롭 종료"
    )
    print(
        f"새로 크롭: "
        f"{success_count}명"
    )
    print(
        f"기존 파일: "
        f"{skip_count}명"
    )
    print(
        "여러 얼굴 감지: "
        f"{multiple_face_count}명"
    )
    print(
        f"실패: "
        f"{len(failed_items)}명"
    )
    print(
        "실패 목록: "
        f"{FAILED_CSV_PATH}"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()