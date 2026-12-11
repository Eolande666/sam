import cv2
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor

# =========================
# 1. 配置
# =========================
IMAGE_PATH = "/Users/eolande/vscode_project/sam/segment-anything/drone_images/00001.jpg"  # 替换成你的图片路径
SAM_CHECKPOINT = "/Users/eolande/vscode_project/sam/segment-anything/sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"
DEVICE = "mps"  # Mac 可用 mps，没有就改成 cpu

drawing = False
ix, iy = -1, -1
fx, fy = -1, -1
box_selected = False

# =========================
# 2. 鼠标回调
# =========================
def draw_rectangle(event, x, y, flags, param):
    global ix, iy, fx, fy, drawing, box_selected, display_img

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        fx, fy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            fx, fy = x, y
            temp = image_bgr.copy()
            cv2.rectangle(temp, (ix, iy), (fx, fy), (0, 255, 0), 2)
            display_img = temp

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        fx, fy = x, y
        box_selected = True
        temp = image_bgr.copy()
        cv2.rectangle(temp, (ix, iy), (fx, fy), (0, 255, 0), 2)
        display_img = temp

# =========================
# 3. 读取图片
# =========================
image_bgr = cv2.imread(IMAGE_PATH)
if image_bgr is None:
    raise FileNotFoundError(f"无法读取图片: {IMAGE_PATH}")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
display_img = image_bgr.copy()

# =========================
# 4. 手动框选
# =========================
cv2.namedWindow("Draw Box")
cv2.setMouseCallback("Draw Box", draw_rectangle)

print("请用鼠标拖动框选无人机，按 Enter 确认，按 r 重画，按 q 退出。")

while True:
    cv2.imshow("Draw Box", display_img)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):
        display_img = image_bgr.copy()
        box_selected = False
        print("已重置，请重新框选。")

    elif key == 13:  # Enter
        if box_selected:
            break

    elif key == ord("q"):
        cv2.destroyAllWindows()
        exit()

cv2.destroyAllWindows()

# 规范化 box 坐标
x1, x2 = sorted([ix, fx])
y1, y2 = sorted([iy, fy])
box = np.array([x1, y1, x2, y2])

print("选择的框:", box)

# =========================
# 5. 加载 SAM
# =========================
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device=DEVICE)

predictor = SamPredictor(sam)
predictor.set_image(image_rgb)

# =========================
# 6. SAM 分割
# =========================
masks, scores, logits = predictor.predict(
    box=box,
    multimask_output=True
)

best_idx = np.argmax(scores)
best_mask = masks[best_idx]

# =========================
# 7. 保存结果
# =========================
mask_uint8 = (best_mask * 255).astype(np.uint8)
cv2.imwrite("mask.png", mask_uint8)

# 可视化叠加
overlay = image_rgb.copy()
overlay[best_mask] = [255, 0, 0]

vis = cv2.addWeighted(image_rgb, 0.7, overlay, 0.3, 0)
cv2.imwrite("vis.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

print("已保存:")
print(" - mask.png")
print(" - vis.png")

# =========================
# 8. 显示结果
# =========================
plt.figure(figsize=(10, 10))
plt.imshow(vis)
plt.title(f"SAM Result, score={scores[best_idx]:.4f}")
plt.axis("off")
plt.show()