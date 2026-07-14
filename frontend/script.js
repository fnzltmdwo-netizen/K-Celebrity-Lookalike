const API_BASE_URL = window.location.origin;


// ==================================================
// HTML 요소 가져오기
// ==================================================

const get = (id) => {
    return document.getElementById(id);
};


const uploadSection = get("uploadSection");

const loadingSection = get("loadingSection");

const resultSection = get("resultSection");

const imageInput = get("imageInput");

const uploadBox = get("uploadBox");

const uploadPlaceholder = get(
    "uploadPlaceholder"
);

const previewImage = get("previewImage");

const loadingPreview = get(
    "loadingPreview"
);

const resultUserImage = get(
    "resultUserImage"
);

const analyzeButton = get(
    "analyzeButton"
);

const removeImageButton = get(
    "removeImageButton"
);

const retryButton = get("retryButton");

const fileInfo = get("fileInfo");

const fileName = get("fileName");

const resultCards = get("resultCards");

const faceCountText = get(
    "faceCountText"
);

const detectionScoreText = get(
    "detectionScoreText"
);

const loadingMessage = get(
    "loadingMessage"
);

const loadingProgressBar = get(
    "loadingProgressBar"
);

const errorModal = get("errorModal");

const errorMessage = get(
    "errorMessage"
);

const closeErrorButton = get(
    "closeErrorButton"
);


// ==================================================
// 상태값
// ==================================================

let selectedFile = null;

let selectedImageUrl = null;

let loadingInterval = null;

let isAnalyzing = false;

let celebrityCount = 475;


// ==================================================
// 서버 상태 확인
// ==================================================

async function loadServerStatus() {
    try {
        const response = await fetch(
            `${API_BASE_URL}/api/status`,
            {
                method: "GET",
                cache: "no-store",
            }
        );

        const responseText =
            await response.text();

        if (!responseText.trim()) {
            return;
        }

        const data = JSON.parse(
            responseText
        );

        const count = Number(
            data.celebrity_count
        );

        if (
            Number.isFinite(count)
            && count > 0
        ) {
            celebrityCount = count;
        }

        console.log(
            "서버 상태:",
            data
        );

    } catch (error) {
        console.warn(
            "서버 상태 확인 실패:",
            error
        );
    }
}


// ==================================================
// 사진 선택창 열기
// ==================================================

uploadBox.addEventListener(
    "click",
    () => {
        if (isAnalyzing) {
            return;
        }

        imageInput.click();
    }
);


// ==================================================
// 파일 선택 처리
// ==================================================

imageInput.addEventListener(
    "change",
    (event) => {
        const file =
            event.target.files[0];

        if (!file) {
            return;
        }

        handleSelectedFile(file);
    }
);


// ==================================================
// 드래그 앤 드롭
// ==================================================

uploadBox.addEventListener(
    "dragover",
    (event) => {
        event.preventDefault();

        if (isAnalyzing) {
            return;
        }

        uploadBox.classList.add(
            "dragging"
        );
    }
);


uploadBox.addEventListener(
    "dragleave",
    () => {
        uploadBox.classList.remove(
            "dragging"
        );
    }
);


uploadBox.addEventListener(
    "drop",
    (event) => {
        event.preventDefault();

        uploadBox.classList.remove(
            "dragging"
        );

        if (isAnalyzing) {
            return;
        }

        const file =
            event.dataTransfer.files[0];

        if (!file) {
            return;
        }

        handleSelectedFile(file);
    }
);


// ==================================================
// 선택한 파일 검사 및 미리보기
// ==================================================

function handleSelectedFile(file) {
    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp",
    ];

    if (
        !allowedTypes.includes(
            file.type
        )
    ) {
        showError(
            "JPG, PNG, WEBP 형식의 사진만 사용할 수 있어요."
        );

        return;
    }

    const maxFileSize =
        10 * 1024 * 1024;

    if (
        file.size
        > maxFileSize
    ) {
        showError(
            "사진 용량은 10MB 이하로 선택해주세요."
        );

        return;
    }

    selectedFile = file;

    if (selectedImageUrl) {
        URL.revokeObjectURL(
            selectedImageUrl
        );
    }

    selectedImageUrl =
        URL.createObjectURL(file);

    previewImage.src =
        selectedImageUrl;

    loadingPreview.src =
        selectedImageUrl;

    resultUserImage.src =
        selectedImageUrl;

    uploadPlaceholder.classList.add(
        "hidden"
    );

    previewImage.classList.remove(
        "hidden"
    );

    fileInfo.classList.remove(
        "hidden"
    );

    fileName.textContent =
        `${file.name} · ${formatFileSize(file.size)}`;

    analyzeButton.disabled = false;
}


// ==================================================
// 파일 용량 표시
// ==================================================

function formatFileSize(bytes) {
    if (bytes < 1024) {
        return `${bytes} B`;
    }

    if (
        bytes
        < 1024 * 1024
    ) {
        return (
            `${(
                bytes / 1024
            ).toFixed(1)} KB`
        );
    }

    return (
        `${(
            bytes
            / 1024
            / 1024
        ).toFixed(1)} MB`
    );
}


// ==================================================
// 선택한 이미지 제거
// ==================================================

removeImageButton.addEventListener(
    "click",
    (event) => {
        event.stopPropagation();

        if (isAnalyzing) {
            return;
        }

        resetSelectedImage();
    }
);


function resetSelectedImage() {
    selectedFile = null;

    imageInput.value = "";

    previewImage.src = "";

    loadingPreview.src = "";

    resultUserImage.src = "";

    previewImage.classList.add(
        "hidden"
    );

    uploadPlaceholder.classList.remove(
        "hidden"
    );

    fileInfo.classList.add(
        "hidden"
    );

    fileName.textContent = "";

    analyzeButton.disabled = true;

    if (selectedImageUrl) {
        URL.revokeObjectURL(
            selectedImageUrl
        );

        selectedImageUrl = null;
    }
}


// ==================================================
// 분석 버튼
// ==================================================

analyzeButton.addEventListener(
    "click",
    analyzeImage
);


// ==================================================
// 사진 분석
// ==================================================

async function analyzeImage() {
    if (isAnalyzing) {
        return;
    }

    if (!selectedFile) {
        showError(
            "분석할 사진을 먼저 선택해주세요."
        );

        return;
    }

    isAnalyzing = true;

    analyzeButton.disabled = true;

    showSection(
        loadingSection
    );

    startLoadingAnimation();

    const formData =
        new FormData();

    formData.append(
        "image",
        selectedFile
    );

    try {
        const response = await fetch(
            `${API_BASE_URL}/analyze`,
            {
                method: "POST",
                body: formData,
            }
        );

        /*
        서버 응답을 바로 response.json()으로
        변환하지 않는다.

        먼저 문자열로 받아야 서버가 빈 응답이나
        HTML 오류를 보냈을 때 원인을 확인할 수 있다.
        */

        const responseText =
            await response.text();

        console.log(
            "서버 상태 코드:",
            response.status
        );

        console.log(
            "서버 원본 응답:",
            responseText
        );

        if (
            !responseText
            || !responseText.trim()
        ) {
            throw new Error(
                "서버가 빈 응답을 보냈습니다. 백엔드 터미널에 표시된 오류를 확인해주세요."
            );
        }

        let data;

        try {
            data = JSON.parse(
                responseText
            );

        } catch (jsonError) {
            console.error(
                "JSON 변환 실패:",
                jsonError
            );

            console.error(
                "JSON이 아닌 서버 응답:",
                responseText
            );

            throw new Error(
                `서버 응답 형식이 올바르지 않습니다. 상태 코드: ${response.status}`
            );
        }

        if (!response.ok) {
            const errorDetail =
                typeof data.detail === "string"
                    ? data.detail
                    : data.message
                    || (
                        `서버 오류가 발생했습니다. (${response.status})`
                    );

            throw new Error(
                errorDetail
            );
        }

        if (!data.success) {
            throw new Error(
                data.detail
                || data.message
                || "분석 결과를 받지 못했습니다."
            );
        }

        if (
            !Array.isArray(data.top3)
            || data.top3.length === 0
        ) {
            throw new Error(
                "서버에서 닮은꼴 Top3 결과를 받지 못했습니다."
            );
        }

        stopLoadingAnimation();

        renderResults(data);

        showSection(
            resultSection
        );

        window.scrollTo({
            top: 0,
            behavior: "smooth",
        });

    } catch (error) {
        console.error(
            "분석 요청 실패:",
            error
        );

        stopLoadingAnimation();

        showSection(
            uploadSection
        );

        showError(
            error.message
            || "서버에 연결하지 못했습니다."
        );

    } finally {
        isAnalyzing = false;

        analyzeButton.disabled =
            !selectedFile;
    }
}


// ==================================================
// 로딩 애니메이션
// ==================================================

function startLoadingAnimation() {
    const messages = [
        "얼굴 특징을 확인하는 중...",
        `${celebrityCount}명 연예인 DB와 비교하는 중...`,
        "가장 유사한 얼굴을 찾는 중...",
        "닮은 얼굴 특징을 설명하는 중...",
        "최종 Top3를 정리하는 중...",
    ];

    let messageIndex = 0;

    let progress = 10;

    loadingMessage.textContent =
        messages[0];

    loadingProgressBar.style.width =
        "10%";

    if (loadingInterval) {
        clearInterval(
            loadingInterval
        );
    }

    loadingInterval = setInterval(
        () => {
            messageIndex =
                (
                    messageIndex + 1
                ) % messages.length;

            loadingMessage.textContent =
                messages[
                    messageIndex
                ];

            progress +=
                Math.random() * 11;

            progress = Math.min(
                progress,
                93
            );

            loadingProgressBar.style.width =
                `${progress}%`;
        },
        1100
    );
}


function stopLoadingAnimation() {
    if (loadingInterval) {
        clearInterval(
            loadingInterval
        );

        loadingInterval = null;
    }

    loadingProgressBar.style.width =
        "100%";
}


// ==================================================
// 결과 출력
// ==================================================

function renderResults(data) {
    resultCards.innerHTML = "";

    const top3 =
        Array.isArray(data.top3)
            ? data.top3
            : [];

    if (top3.length === 0) {
        throw new Error(
            "닮은꼴 결과가 없습니다."
        );
    }

    top3
        .slice(0, 3)
        .forEach(
            (match, index) => {
                const card =
                    createResultCard(
                        match,
                        index
                    );

                resultCards.appendChild(
                    card
                );
            }
        );

    const faceCount = Number(
        data.face_count || 1
    );

    faceCountText.textContent =
        `${faceCount}개`;

    const detectionScore =
        Number(
            data.detection_score || 0
        ) * 100;

    detectionScoreText.textContent =
        `${detectionScore.toFixed(1)}%`;
}


// ==================================================
// 결과 카드 생성
// ==================================================

function createResultCard(
    match,
    index
) {
    const card =
        document.createElement(
            "article"
        );

    card.className =
        "result-card";

    if (index === 0) {
        card.classList.add(
            "rank-one"
        );
    }

    const ranks = [
        "🥇 1위",
        "🥈 2위",
        "🥉 3위",
    ];

    const metaParts = [
        match.job,
        match.group,
    ].filter(
        (item) => {
            return Boolean(item);
        }
    );

    const meta =
        metaParts.length > 0
            ? metaParts.join(" · ")
            : "남자 연예인";

    const features =
        Array.isArray(
            match.similar_features
        )
            ? match.similar_features
            : [];

    const featuresHtml =
        features
            .map(
                (item) => {
                    return `
                        <span class="feature-tag">
                            ${escapeHtml(item)}
                        </span>
                    `;
                }
            )
            .join("");

    const imagePath =
        String(
            match.image_url || ""
        );

    const imageUrl =
        imagePath.startsWith("http")
            ? imagePath
            : (
                `${API_BASE_URL}${imagePath}`
            );

    const name =
        String(
            match.name
            || "이름 없음"
        );

    const reason =
        String(
            match.reason
            || (
                "얼굴 벡터 분석에서 상대적으로 높은 유사도를 보였습니다."
            )
        );

    const scoreNumber =
        Number(
            match.score || 0
        );

    const safeScore =
        Number.isFinite(
            scoreNumber
        )
            ? Math.max(
                0,
                Math.min(
                    scoreNumber,
                    100
                )
            )
            : 0;

    card.innerHTML = `
        <div class="rank-badge">
            ${ranks[index] || ""}
        </div>

        <img
            class="celebrity-image"
            src="${escapeHtml(imageUrl)}"
            alt="${escapeHtml(name)}"
        >

        <div class="result-info">
            <h2>
                ${escapeHtml(name)}
            </h2>

            <div class="celebrity-meta">
                ${escapeHtml(meta)}
            </div>

            <div class="match-reason">
                ${escapeHtml(reason)}
            </div>

            <div class="feature-tags">
                ${featuresHtml}
            </div>

            <div class="score-row">
                <span>
                    AI 닮은꼴 점수
                </span>

                <strong>
                    ${safeScore.toFixed(1)}점
                </strong>
            </div>
        </div>
    `;

    const celebrityImage =
        card.querySelector(
            ".celebrity-image"
        );

    celebrityImage.addEventListener(
        "error",
        () => {
            celebrityImage.removeAttribute(
                "src"
            );

            celebrityImage.alt =
                "연예인 이미지를 불러오지 못했습니다.";

            celebrityImage.classList.add(
                "image-error"
            );
        }
    );

    return card;
}


// ==================================================
// HTML 특수문자 안전 처리
// ==================================================

function escapeHtml(value) {
    return String(value)
        .replaceAll(
            "&",
            "&amp;"
        )
        .replaceAll(
            "<",
            "&lt;"
        )
        .replaceAll(
            ">",
            "&gt;"
        )
        .replaceAll(
            '"',
            "&quot;"
        )
        .replaceAll(
            "'",
            "&#039;"
        );
}


// ==================================================
// 다시 하기
// ==================================================

retryButton.addEventListener(
    "click",
    () => {
        if (isAnalyzing) {
            return;
        }

        resultCards.innerHTML = "";

        resetSelectedImage();

        showSection(
            uploadSection
        );

        window.scrollTo({
            top: 0,
            behavior: "smooth",
        });
    }
);


// ==================================================
// 화면 전환
// ==================================================

function showSection(section) {
    uploadSection.classList.add(
        "hidden"
    );

    loadingSection.classList.add(
        "hidden"
    );

    resultSection.classList.add(
        "hidden"
    );

    section.classList.remove(
        "hidden"
    );
}


// ==================================================
// 오류창
// ==================================================

function showError(message) {
    errorMessage.textContent =
        message;

    errorModal.classList.remove(
        "hidden"
    );
}


function closeErrorModal() {
    errorModal.classList.add(
        "hidden"
    );
}


closeErrorButton.addEventListener(
    "click",
    closeErrorModal
);


errorModal.addEventListener(
    "click",
    (event) => {
        if (
            event.target === errorModal
        ) {
            closeErrorModal();
        }
    }
);


document.addEventListener(
    "keydown",
    (event) => {
        if (
            event.key === "Escape"
            && !errorModal.classList.contains(
                "hidden"
            )
        ) {
            closeErrorModal();
        }
    }
);


// ==================================================
// 페이지 시작
// ==================================================

loadServerStatus();