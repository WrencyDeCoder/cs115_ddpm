import cv2
import numpy as np
import os

INPUT_DIR = "thinh_04"
OUTPUT_DIR = "test_thinh_04"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====== KEEP THIS ======
def mnist_style_resize(img, size=28):
    coords = cv2.findNonZero(img)
    if coords is None:
        return np.zeros((size, size), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)
    char = img[y:y+h, x:x+w]

    scale = 20.0 / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    char = cv2.resize(char, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = char

    return canvas


# ====== CORE IDEA ======
def keep_center_cluster(binary, margin_ratio=0.08, link_dist_ratio=0.5):
    h, w = binary.shape
    cx, cy = w / 2, h / 2

    # mask bỏ rìa (line thường ở rìa)
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)
    mask = np.zeros_like(binary)
    mask[my:h-my, mx:w-mx] = 255
    binary = cv2.bitwise_and(binary, mask)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    if num_labels <= 1:
        return binary

    # --- tìm main body (lớn + gần center) ---
    best = None
    best_score = -1

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 20:
            continue

        c_x, c_y = centroids[i]
        dist = np.hypot(c_x - cx, c_y - cy)

        score = area / (dist + 1)
        if score > best_score:
            best_score = score
            best = i

    if best is None:
        return binary

    # --- giữ mọi component gần main body ---
    main_x, main_y = centroids[best]
    max_link_dist = max(h, w) * link_dist_ratio

    result = np.zeros_like(binary)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8:
            continue

        c_x, c_y = centroids[i]
        dist = np.hypot(c_x - main_x, c_y - main_y)

        # giữ main body + dấu gần chữ
        if dist < max_link_dist:
            result[labels == i] = 255

    return result



def process_image(path, out_name):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return

    _, bw = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    bw = cv2.medianBlur(bw, 3)

    bw = keep_center_cluster(bw)

    if cv2.countNonZero(bw) < 20:
        return

    out = mnist_style_resize(bw)

    cv2.imwrite(os.path.join(OUTPUT_DIR, out_name), out)


def main():
    for f in os.listdir(INPUT_DIR):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            print("Processing:", f)
            process_image(
                os.path.join(INPUT_DIR, f),
                f
            )


if __name__ == "__main__":
    main()
