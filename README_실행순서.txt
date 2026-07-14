K-Celebrity-Lookalike 전체 실행 순서

1. backend 폴더 이동
   cd C:\Users\jsj_1\Desktop\K-Celebrity-Lookalike\backend

2. Python 3.11 가상환경 생성
   py -3.11 -m venv venv311

3. PowerShell 실행 정책 임시 해제
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

4. 가상환경 활성화
   .\venv311\Scripts\Activate.ps1

5. 라이브러리 설치
   python -m pip install --upgrade pip setuptools wheel
   python -m pip install -r requirements.txt

6. .env.example 파일을 복사해 .env로 만들고 API 키 입력
   OPENAI_API_KEY=sk-proj-...
   OPENAI_MODEL=gpt-4.1-mini

7. 연예인 이미지 300명 수집
   python download_images_ddgs.py

8. 얼굴 크롭
   python crop_faces_insightface.py

9. 얼굴 벡터 DB 생성
   python build_celebrity_embeddings.py

10. 서버 실행
    python -m uvicorn main:app --reload

11. 브라우저 접속
    http://127.0.0.1:8000

12. 상태 확인
    http://127.0.0.1:8000/api/status

주의:
- images, cropped_images, celebrity_embeddings.npz는 실행하면서 생성됩니다.
- InsightFace 모델은 첫 실행 때 자동 다운로드될 수 있습니다.
- .env와 venv311 폴더는 GitHub에 올리지 마세요.
