"""
Week 1 - Day 2: resize, crop, rotate, flip
목표: 이미지 기하학적 변환을 자유자재로 다루고 커스텀 변환 파이프라인을 만든다.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def make_sample_image():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[0:150, 0:200]    = [255, 0,   0]
    img[0:150, 200:400]  = [0,   255, 0]
    img[150:300, 0:200]  = [0,   0,   255]
    img[150:300, 200:400]= [255, 255, 0]
    # 십자선 그리기 (위치 참조용)
    cv2.line(img, (200, 0), (200, 300), (255,255,255), 2)
    cv2.line(img, (0, 150), (400, 150), (255,255,255), 2)
    cv2.circle(img, (200, 150), 30, (0,0,0), -1)
    return img

# ──────────────────────────────────────────
# 1. Resize
# ──────────────────────────────────────────
def lesson_resize(img):
    print("=== 1. Resize ===")

    # 절대 크기 
    # opencv = (height, wdith, channel)
    small  = cv2.resize(img, (200, 150))                     # (width, height) 순서!
    # (300, 400, 3) -> (150, 200, 3)
    large  = cv2.resize(img, (800, 600))
    # (300, 400, 3) -> (600, 800, 3)

    # 비율로 지정
    # fx = 너비 스케일 비율, fy = 높이 스케일 비율
    half   = cv2.resize(img, None, fx=0.5, fy=0.5)          # 50%
    double = cv2.resize(img, None, fx=2.0, fy=2.0)          # 200%

    # ★ 보간법 선택 기준
    # 보간법이란 이미지를 확대하고 축소할때, 새로운 픽셀을 어떻게 추가할지 정하는 방법
    # INTER_AREA    : 축소할 때 권장 (계단 현상 최소화)
    # INTER_LINEAR  : 기본값, 빠르고 무난 (default)
    # INTER_CUBIC   : 확대할 때 더 부드럽지만 느림
    # INTER_LANCZOS4: 고품질 확대, 가장 느림
    small_area   = cv2.resize(img, (200, 150), interpolation=cv2.INTER_AREA)
    large_cubic  = cv2.resize(img, (800, 600), interpolation=cv2.INTER_CUBIC)

    print(f"원본: {img.shape[:2]}")
    print(f"절반: {half.shape[:2]}")
    print(f"두배: {double.shape[:2]}")
    print(f"보간법 - 축소: {small_area.shape[:2]}, 확대: {large_cubic.shape[:2]}")

    return small, large, half, double, small_area, large_cubic

# ──────────────────────────────────────────
# 2. Crop (영역 잘라내기)
# ──────────────────────────────────────────
def lesson_crop(img):
    print("\n=== 2. Crop ===")

    h, w = img.shape[:2] # (300, 400, 3) -> (300, 400)

    # 기본 crop: numpy 슬라이싱 [y_start:y_end, x_start:x_end]
    top_left     = img[0:h//2,  0:w//2]
    center_crop  = img[75:225, 100:300]   # 중앙 150x200 영역

    # ★ 비율 기반 중앙 crop (커스텀 함수)
    def center_crop_ratio(image, ratio=0.6):
        h, w = image.shape[:2]
        new_h, new_w = int(h * ratio), int(w * ratio)
        y = (h - new_h) // 2
        x = (w - new_w) // 2
        return image[y:y+new_h, x:x+new_w]

    center60 = center_crop_ratio(img, 0.6)

    print(f"원본: {img.shape[:2]}")
    print(f"좌상단: {top_left.shape[:2]}")
    print(f"중앙60%: {center60.shape[:2]}")

    return top_left, center_crop, center60

# ──────────────────────────────────────────
# 3. Rotate (회전)
# ──────────────────────────────────────────
def lesson_rotate(img):
    print("\n=== 3. Rotate ===")

    h, w = img.shape[:2]
    center = (w // 2, h // 2)

    # 방법 1: cv2.rotate (90/180/270도 고정)
    rot90  = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) #90
    rot180 = cv2.rotate(img, cv2.ROTATE_180) # 180
    rot270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE) # 270

    # 방법 2: getRotationMatrix2D (임의 각도, 중심점 지정)
    # getRotationMatrix2D(center, angle, scale) 
    # angle: 양수=반시계, 음수=시계
    M_45 = cv2.getRotationMatrix2D(center, 45, 1.0)
    rot45 = cv2.warpAffine(img, M_45, (w, h))

    #####################################################
    # getRotationMatrix2D와 rotate 차이
    # getRotationMatrix2D는 회전용 행렬을 만들어주는 함수(이미지 자체는 안바뀜)
    # rotate는 이미지를 바로 회전
    # getRotationMatrix2D는 warpAffine와 같이 사용해서 회전된 이미지를 얻음 (이미지 적용)
    #####################################################

    # ★ 회전해도 이미지가 잘리지 않게 하는 커스텀 함수
    def rotate_no_crop(image, angle):
        # 이미지 크기 추출
        # ex) 400x300 이미지 → h=300, w=400
        h, w = image.shape[:2]

        # 회전 중심점 (이미지 중앙)
        # ex) cx=200, cy=150
        cx, cy = w // 2, h // 2

        # 회전 변환 행렬 생성 (중심 기준, angle도 회전, 배율 1.0 유지)
        # ex) angle=45 → M = [[cos45, sin45, tx], [-sin45, cos45, ty]]
        #                   = [[0.707, 0.707, tx], [-0.707, 0.707, ty]]
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

        # 회전 행렬에서 cos, sin 값 추출
        # M[0,0]=cos(angle), M[0,1]=sin(angle)
        # ex) angle=45 → cos=0.707, sin=0.707
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])

        # 회전 후 이미지가 잘리지 않도록 새 캔버스 크기 계산
        # 회전된 직사각형의 바운딩 박스 공식:
        #   new_w = h*sin + w*cos  (가로: 원본 높이의 기여 + 원본 너비의 기여)
        #   new_h = h*cos + w*sin  (세로: 원본 높이의 기여 + 원본 너비의 기여)
        # ex) w=400, h=300, angle=45:
        #   new_w = int(300*0.707 + 400*0.707) = int(212 + 283) = 495
        #   new_h = int(300*0.707 + 400*0.707) = int(212 + 283) = 495
        new_w = int(h * sin + w * cos)
        new_h = int(h * cos + w * sin)

        # 새 캔버스 중심으로 이동하도록 변환 행렬의 평행이동 성분 보정
        # 원래 중심(cx,cy)이 새 캔버스 중심(new_w/2, new_h/2)에 오도록 조정
        # ex) M[0,2] += (495/2) - 200 = 247.5 - 200 = 47.5
        #     M[1,2] += (495/2) - 150 = 247.5 - 150 = 97.5
        M[0, 2] += (new_w / 2) - cx
        M[1, 2] += (new_h / 2) - cy

        # 보정된 변환 행렬로 새 캔버스 크기에 맞게 회전 적용
        # 결과: 400x300 이미지를 45도 회전 → 495x495 이미지 (잘림 없음)
        return cv2.warpAffine(image, M, (new_w, new_h))

    rot45_full = rotate_no_crop(img, 45)

    print(f"원본: {img.shape[:2]}")
    print(f"90도: {rot90.shape[:2]}")
    print(f"45도(잘림): {rot45.shape[:2]}")
    print(f"45도(전체): {rot45_full.shape[:2]}")

    return rot90, rot45, rot45_full

# ──────────────────────────────────────────
# 4. Flip (뒤집기)
# ──────────────────────────────────────────
def lesson_flip(img):
    print("\n=== 4. Flip ===")

    # flipCode: 0=상하, 1=좌우, -1=양쪽
    flip_h = cv2.flip(img, 1)   # 좌우 반전 (수평)
    flip_v = cv2.flip(img, 0)   # 상하 반전 (수직)
    flip_b = cv2.flip(img, -1)  # 양방향

    return flip_h, flip_v, flip_b

# ──────────────────────────────────────────
# 5. 커스텀 변환 파이프라인
# ──────────────────────────────────────────
def custom_pipeline(img, target_size=(224, 224), augment=False):
    """
    딥러닝 전처리에서 자주 쓰는 변환 파이프라인 예시
    target_size: 출력 크기
    augment: 데이터 증강 여부
    """
    result = img.copy()

    # 1) 비율 유지하며 리사이즈 (letterbox 방식)
    h, w = result.shape[:2]
    th, tw = target_size
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)
    result = cv2.resize(result, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 2) 패딩으로 target_size 맞추기
    pad_top    = (th - new_h) // 2
    pad_bottom = th - new_h - pad_top
    pad_left   = (tw - new_w) // 2
    pad_right  = tw - new_w - pad_left
    result = cv2.copyMakeBorder(result, pad_top, pad_bottom,
                                pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)

    # 3) 데이터 증강 (학습 시)
    if augment:
        if np.random.rand() > 0.5:
            result = cv2.flip(result, 1)           # 50% 확률로 좌우반전
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((tw//2, th//2), angle, 1.0)
        result = cv2.warpAffine(result, M, (tw, th))

    return result

# ──────────────────────────────────────────
# 시각화
# ──────────────────────────────────────────
def visualize(img, small, half, double, small_area, large_cubic,
              top_left, center_crop,
              rot90, rot45, rot45_full, flip_h, flip_v, pipeline_out):
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    fig.suptitle("Week1 Day2 - 기하 변환", fontsize=14)

    def show(ax, image, title):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis('off')

    show(axes[0,0], img,         "원본 (400x300)")
    show(axes[0,1], small,       "Resize (200x150)")
    show(axes[0,2], half,        "Resize 50%")
    show(axes[0,3], double,      "Resize 200%")

    show(axes[1,0], small_area,  "Resize INTER_AREA (축소)")
    show(axes[1,1], large_cubic, "Resize INTER_CUBIC (확대)")
    show(axes[1,2], top_left,    "Crop 좌상단")
    show(axes[1,3], center_crop, "Crop 중앙")

    show(axes[2,0], rot90,       "Rotate 90°")
    show(axes[2,1], rot45,       "Rotate 45° (잘림)")
    show(axes[2,2], rot45_full,  "Rotate 45° (전체)")
    show(axes[2,3], flip_h,      "Flip 좌우")

    show(axes[3,0], flip_v,      "Flip 상하")
    show(axes[3,1], pipeline_out,"Pipeline 224x224")
    axes[3,2].axis('off')
    axes[3,3].axis('off')

    plt.tight_layout()
    os.makedirs("opencv_study/assets", exist_ok=True)
    plt.savefig("opencv_study/assets/day2_result.png", dpi=100, bbox_inches='tight')
    plt.show()
    print("결과 저장: opencv_study/assets/day2_result.png")


if __name__ == "__main__":
    img = make_sample_image()
    print(img.shape) # (300, 400, 3)

    small, large, half, double, small_area, large_cubic = lesson_resize(img)
    top_left, center_crop, center60 = lesson_crop(img)
    rot90, rot45, rot45_full = lesson_rotate(img)
    flip_h, flip_v, flip_b   = lesson_flip(img)
    pipeline_out = custom_pipeline(img, target_size=(224,224), augment=False)

    visualize(img, small, half, double, small_area, large_cubic,
              top_left, center_crop,
              rot90, rot45, rot45_full, flip_h, flip_v, pipeline_out)

    print("\n✅ Day2 완료!")
    print("다음 학습: day3_histogram_brightness.py (히스토그램, 밝기/대비 조정)")
