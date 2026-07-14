import csv
import os
import random
import time
from io import BytesIO
from urllib.parse import urlparse

import requests
from ddgs import DDGS
from PIL import Image, UnidentifiedImageError

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "celebrity.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
FAILED_CSV_PATH = os.path.join(BASE_DIR, "failed_images.csv")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8",
}
REQUEST_TIMEOUT = 15
MAX_RESULTS = 10
MAX_QUERIES = 2
MIN_WIDTH = 250
MIN_HEIGHT = 250
MAX_SAVE_SIZE = 1000
WAIT_MIN = 0.8
WAIT_MAX = 1.6

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def load_celebrities():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"celebrity.csv를 찾을 수 없습니다.\n{CSV_PATH}")

    celebrities = []
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            item = {
                "name": str(row.get("name", "")).strip(),
                "job": str(row.get("job", "")).strip(),
                "group": str(row.get("group", "")).strip(),
                "image": str(row.get("image", "")).strip(),
            }
            if item["name"] and item["image"]:
                celebrities.append(item)
    return celebrities


def make_search_queries(celebrity):
    name = celebrity["name"]
    job = celebrity["job"]
    group = celebrity["group"]
    queries = []

    if group:
        queries.append(f"{name} {group} 프로필 얼굴 고화질")
    if job:
        queries.append(f"{name} {job} 프로필 얼굴 고화질")
    queries.append(f"{name} 연예인 프로필 사진")

    return list(dict.fromkeys(queries))[:MAX_QUERIES]


def is_valid_url(url):
    if not url:
        return False
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def get_image_url(result):
    for key in ("image", "thumbnail", "url"):
        value = result.get(key)
        if isinstance(value, str) and is_valid_url(value):
            return value
    return None


def is_blocked_url(url):
    blocked_words = (
        ".svg", "logo", "favicon", "sprite", "icon",
        "placeholder", "default_profile", "transparent",
    )
    lower_url = url.lower()
    return any(word in lower_url for word in blocked_words)


def download_image(image_url):
    response = SESSION.get(
        image_url,
        timeout=REQUEST_TIMEOUT,
        allow_redirects=True,
    )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if (
        content_type
        and "image" not in content_type
        and "octet-stream" not in content_type
    ):
        raise ValueError(f"이미지 응답이 아님: {content_type}")

    if len(response.content) < 5000:
        raise ValueError("이미지 용량이 너무 작음")

    return response.content


def save_image(image_bytes, output_path):
    try:
        image = Image.open(BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("이미지를 열 수 없음") from error

    width, height = image.size
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        raise ValueError(f"이미지가 너무 작음: {width}x{height}")

    ratio = width / height
    if not 0.45 <= ratio <= 2.0:
        raise ValueError(f"이미지 비율 부적합: {width}x{height}")

    image = image.convert("RGB")
    image.thumbnail(
        (MAX_SAVE_SIZE, MAX_SAVE_SIZE),
        Image.Resampling.LANCZOS,
    )

    temp_path = output_path + ".temp"
    image.save(temp_path, format="JPEG", quality=90, optimize=True)
    os.replace(temp_path, output_path)


def search_images(query):
    try:
        return list(
            DDGS().images(
                query=query,
                region="kr-kr",
                safesearch="moderate",
                max_results=MAX_RESULTS,
            )
        )
    except Exception as error:
        print(f"    검색 오류: {error}")
        return []


def find_and_save_image(celebrity, output_path):
    attempted_urls = set()
    queries = make_search_queries(celebrity)

    for query_index, query in enumerate(queries, start=1):
        print(f"    검색 시도 {query_index}/{len(queries)}: {query}")
        results = search_images(query)
        print(f"    검색 결과: {len(results)}개")

        for result_index, result in enumerate(results, start=1):
            image_url = get_image_url(result)
            if not image_url or image_url in attempted_urls:
                continue

            attempted_urls.add(image_url)
            if is_blocked_url(image_url):
                continue

            try:
                print(f"    이미지 확인 {result_index}/{len(results)}")
                save_image(download_image(image_url), output_path)
                return {
                    "query": query,
                    "title": str(result.get("title", "")).strip(),
                    "url": image_url,
                }
            except Exception as error:
                print(f"        사용 불가: {error}")

        time.sleep(random.uniform(0.8, 1.3))

    return None


def save_failed_list(failed_items):
    with open(
        FAILED_CSV_PATH,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        fields = ["name", "job", "group", "image", "reason"]
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(failed_items)


def main():
    os.makedirs(IMAGE_DIR, exist_ok=True)
    celebrities = load_celebrities()

    success_count = 0
    skip_count = 0
    failed_items = []

    print("\n" + "=" * 60)
    print("남자 연예인 이미지 수집 시작")
    print(f"전체 인원: {len(celebrities)}명")
    print("=" * 60 + "\n")

    try:
        for index, celebrity in enumerate(celebrities, start=1):
            output_filename = (
                f"{os.path.splitext(celebrity['image'])[0]}.jpg"
            )
            output_path = os.path.join(IMAGE_DIR, output_filename)

            print(f"[{index}/{len(celebrities)}] {celebrity['name']}")

            if (
                os.path.exists(output_path)
                and os.path.getsize(output_path) > 5000
            ):
                print("    이미 존재함 → 건너뜀\n")
                skip_count += 1
                continue

            if os.path.exists(output_path):
                try:
                    os.remove(output_path)
                except OSError:
                    pass

            result = find_and_save_image(celebrity, output_path)
            if result:
                print(f"    저장 완료: images/{output_filename}")
                print(f"    검색어: {result['query']}")
                success_count += 1
            else:
                print("    사진을 찾지 못함")
                failed_items.append(
                    {
                        **celebrity,
                        "reason": "검색 결과 없음 또는 이미지 다운로드 실패",
                    }
                )

            save_failed_list(failed_items)
            print()
            time.sleep(random.uniform(WAIT_MIN, WAIT_MAX))

    except KeyboardInterrupt:
        print("\n사용자가 실행을 중단했습니다.")
    finally:
        save_failed_list(failed_items)
        SESSION.close()

    print("\n" + "=" * 60)
    print("이미지 수집 종료")
    print(f"새로 저장: {success_count}명")
    print(f"기존 파일: {skip_count}명")
    print(f"실패: {len(failed_items)}명")
    print(f"실패 목록: {FAILED_CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
