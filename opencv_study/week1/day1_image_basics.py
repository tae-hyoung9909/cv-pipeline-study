"""
Week 1 - Day 1: 이미지 읽기/쓰기/색공간 변환
목표: OpenCV의 이미지 표현 방식을 이해하고 색공간을 자유롭게 변환한다.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import os

# ──────────────────────────────────────────
# 0. 실습용 테스트 이미지 준비
#    - 직접 이미지를 만들어서 사용 (외부 파일 없어도 실행 가능)
# ──────────────────────────────────────────
def make_sample_image():
    """색상 블록으로 이루어진 샘플 이미지를 생성한다."""
    img = np.zeros((300, 400, 3), dtype=np.uint8) # 300x400 크기의 검은색 이미지 (BGR)
    img[0:150, 0:200]   = [255, 0, 0]    # 파란색 (BGR)
    img[0:150, 200:400] = [0, 255, 0]    # 초록색
    img[150:300, 0:200] = [0, 0, 255]    # 빨간색
    img[150:300, 200:400] = [255, 255, 0] # 청록색
    return img

# ──────────────────────────────────────────
# 1. 이미지 읽기/쓰기
# ──────────────────────────────────────────
def lesson_read_write():
    print("=== 1. 이미지 읽기/쓰기 ===")

    img = make_sample_image() # (300, 400, 3) - BGR 컬러 이미지

    # ★ 핵심 포인트: OpenCV는 BGR 순서로 저장한다 (RGB가 아님)
    print(f"이미지 shape: {img.shape}")   # (height, width, channels) # (300, 400, 3)
    print(f"이미지 dtype: {img.dtype}")   # uint8 = 0~255
    print(f"이미지 크기: {img.size} pixels") # 300*400*3 = 360000 pixels

    # 파일로 저장
    save_path = "opencv_study/assets/sample.png"
    os.makedirs("opencv_study/assets", exist_ok=True)
    cv2.imwrite(save_path, img)
    print(f"저장 완료: {save_path}")

    # 파일에서 읽기
    loaded = cv2.imread(save_path)           # 기본: BGR 컬러
    gray   = cv2.imread(save_path, cv2.IMREAD_GRAYSCALE)  # 그레이스케일로 읽기

    #######################################################
    # 그레이스케일이란?
    # -> 컬러 정보를 제거하고 밝기 정보만 남긴 이미지 (채널이 1개)
    # (h, w, 3) -> (h, w) - 채널이 사라짐

    # grayscale 내부 계산식 : Y = 0.299 R + 0.587 G + 0.114 B
    # 식의 이유 -> 사람 눈의 생리 + 영상 표준(ITU-R BT.601)
    ########################################################

    print(f"컬러 shape: {loaded.shape}")     # (H, W, 3) - (300, 400, 3)
    print(f"그레이 shape: {gray.shape}")     # (H, W) - 채널 없음 - (300, 400)

    return img, loaded, gray # (300, 400, 3), (300, 400, 3), (300, 400)

# ──────────────────────────────────────────
# 2. 색공간 변환
# ──────────────────────────────────────────
def lesson_color_spaces(img):
    # img: 원본 이미지 (300, 400, 3) - BGR 컬러
    print("\n=== 2. 색공간 변환 ===")

    # BGR → RGB  (matplotlib으로 보려면 반드시 변환)
    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # (300, 400, 3) - RGB 컬러

    # BGR → GRAY
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # (300, 400) - 그레이스케일 (채널 없음)

    # BGR → HSV  (H:색조, S:채도, V:밝기)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # [B, G, R] → [H, S, V]

    # BGR → LAB  (조명 변화에 강한 색공간)
    lab  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB) # [B, G, R] → [L, A, B]

    # ★ HSV 채널 의미
    h, s, v = cv2.split(hsv)
    print(f"H 범위: {h.min()} ~ {h.max()} (색조, 0~180)") # 색조: 무슨 색이냐
    print(f"S 범위: {s.min()} ~ {s.max()} (채도, 0~255)") # 채도: 색의 선명함, 0이면 회색, 255면 가장 선명한 색
    print(f"V 범위: {v.min()} ~ {v.max()} (밝기, 0~255)") # 밝기: 0이면 검은색, 255면 가장 밝은 색

    # ★ 특정 색상 추출 (HSV 활용) - 빨간색 영역 마스킹
    lower_red1 = np.array([0,   120, 70]) 
    upper_red1 = np.array([10,  255, 255]) 
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    # inRange 함수: HSV 이미지에서 빨간색 범위에 해당하는 픽셀은 255, 나머지는 0으로 마스크 생성
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    # bitwise_or 함수: 두 마스크를 합쳐서 최종 빨간색 마스크 생성
    red_mask = cv2.bitwise_or(mask1, mask2)

    return rgb, gray, hsv, lab, red_mask # (300, 400, 3), (300, 400), (300, 400, 3), (300, 400, 3), (300, 400)

# ──────────────────────────────────────────
# 3. 픽셀 직접 접근
# ──────────────────────────────────────────
def lesson_pixel_access(img):
    print("\n=== 3. 픽셀 직접 접근 ===")

    # 단일 픽셀 읽기
    pixel = img[50, 50]          # [B, G, R] [:50, :50, 3] - (50, 50) 위치의 픽셀 값 (BGR)
    print(f"(50,50) 픽셀 BGR: {pixel}") # 

    #######################################333
    # img[50, 50]
    # = img[50, 50, :]
    # → [B, G, R]

    # img[50, 50, 0] = B 채널
    # img[50, 50, 1] = G 채널
    # img[50, 50, 2] = R 채널
    
    # 때문에 pixel이 [B, G, R] 순서로 나오는 것
    ###########################################


    # 단일 픽셀 쓰기
    img_copy = img.copy() # (300, 400, 3) - BGR 컬러 이미지
    img_copy[50, 50] = [255, 255, 255]  # 흰색으로 변경 
    # [255, 0, 0] -> [255, 255, 255] : 파란색 → 흰색 (BGR)



    # 영역(ROI) 잘라내기
    roi = img[0:150, 0:200]      # [y_start:y_end, x_start:x_end] # [0:150, 0:200, :] - 왼쪽 상단 150x200 영역 (파란색 블록)
    print(f"ROI shape: {roi.shape}") # (150, 200, 3) - 원본 이미지에서 왼쪽 상단 150x200 영역 (파란색 블록)


    # 채널 분리/병합
    # split -> B, G, R 채널로 분리
    b, g, r = cv2.split(img) # (300, 400, 3) -> (300, 400)
    merged  = cv2.merge([b, g, r]) # 병합
    print(f"B채널 shape: {b.shape}") # (300, 400) - 채널이 사라짐
    print(f"G채널 shape: {g.shape}") # (300, 400) - 채널이 사라짐
    print(f"R채널 shape: {r.shape}") # (300, 400) - 채널이 사라짐

    return roi # (150, 200, 3) - 원본 이미지에서 왼쪽 상단 150x200 영역 (파란색 블록)

# ──────────────────────────────────────────
# 4. 시각화 (matplotlib)
# ──────────────────────────────────────────
def visualize_all(img, rgb, gray, hsv, lab, red_mask, roi):
    plt.rcParams['font.family'] = 'Malgun Gothic'  # Windows 한글 폰트
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Week1 Day1 - 색공간 비교", fontsize=14)

    # ★ OpenCV 이미지를 matplotlib으로 볼 때는 반드시 BGR→RGB 변환
    axes[0,0].imshow(rgb);                  axes[0,0].set_title("원본 (RGB)")
    axes[0,1].imshow(gray, cmap='gray');    axes[0,1].set_title("Grayscale")
    axes[0,2].imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)); axes[0,2].set_title("HSV→RGB")
    axes[0,3].imshow(red_mask, cmap='gray'); axes[0,3].set_title("Red Mask (HSV)")

    # 채널 분리
    b, g, r = cv2.split(img)
    axes[1,0].imshow(r, cmap='Reds');       axes[1,0].set_title("R 채널")
    axes[1,1].imshow(g, cmap='Greens');     axes[1,1].set_title("G 채널")
    axes[1,2].imshow(b, cmap='Blues');      axes[1,2].set_title("B 채널")
    axes[1,3].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)); axes[1,3].set_title("ROI 추출")

    for ax in axes.flat:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("opencv_study/assets/day1_result.png", dpi=100, bbox_inches='tight')
    plt.show()
    print("\n결과 이미지 저장: opencv_study/assets/day1_result.png")


# ──────────────────────────────────────────
# 실행
# ──────────────────────────────────────────
if __name__ == "__main__":
    img, loaded, gray_loaded = lesson_read_write() # (300, 400, 3), (300, 400, 3), (300, 400)
    rgb, gray, hsv, lab, red_mask = lesson_color_spaces(img)
    roi = lesson_pixel_access(img)
    visualize_all(img, rgb, gray, hsv, lab, red_mask, roi)

    print("\n✅ Day1 완료!")
    print("다음 학습: day2_resize_transform.py (resize, crop, rotate, flip)")
