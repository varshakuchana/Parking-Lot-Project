import os
import sys
import json
import csv
import cv2
import numpy as np

# =========================================================
# Small helpers
# =========================================================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def get_stem(image_path):
    return os.path.splitext(os.path.basename(image_path))[0]

HOMOGRAPHY_SUFFIX = "_homography.json"
STALLMAP_SUFFIX   = "_stallmap.json"

# Tunable weights for occupancy score
EDGE_WEIGHT = 0.6
BRIGHT_WEIGHT = 0.4  # used as (1 - normalized V)


# =========================================================
# Homography (rectification)
# =========================================================

def save_homography(json_path, H, out_size):
    data = {
        "H": H.tolist(),
        "width": int(out_size[0]),
        "height": int(out_size[1]),
    }
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[INFO] Saved homography to {json_path}")

def load_homography(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    H = np.array(data["H"], dtype=np.float32)
    size = (int(data["width"]), int(data["height"]))
    return H, size

def click_points(image, num_points=4, window_name="Click 4 corners (clockwise)"):
    points = []
    clone = image.copy()

    def mouse_cb(event, x, y, flags, param):
        nonlocal points, clone
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(clone, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow(window_name, clone)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_cb)

    print(f"[INSTR] Left-click {num_points} corners of the parking region (clockwise).")
    print("[INSTR] Press 'q' when done.")

    while True:
        cv2.imshow(window_name, clone)
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        if len(points) >= num_points:
            break

    cv2.destroyWindow(window_name)
    return points

def get_or_create_homography(image, homography_path):
    if os.path.exists(homography_path):
        print(f"[INFO] Using existing homography: {homography_path}")
        return load_homography(homography_path)

    print("[INFO] Homography not found. Need 4-point selection.")
    h, w = image.shape[:2]
    src_pts = click_points(image, num_points=4)
    if len(src_pts) != 4:
        raise RuntimeError("You must click exactly 4 points for homography.")

    # Map clicked quadrilateral to full image rectangle
    out_width, out_height = w, h
    dst_pts = [(0, 0),
               (out_width - 1, 0),
               (out_width - 1, out_height - 1),
               (0, out_height - 1)]

    src = np.array(src_pts, dtype=np.float32)
    dst = np.array(dst_pts, dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    save_homography(homography_path, H, (out_width, out_height))
    return H, (out_width, out_height)

def apply_homography(image, H, out_size):
    out_w, out_h = out_size
    rect = cv2.warpPerspective(image, H, (out_w, out_h))
    return rect

# =========================================================
# Manual stall annotation
# =========================================================

def save_stallmap(json_path, image_name, rect_shape, stalls):
    h, w = rect_shape[:2]
    data = {
        "image": image_name,
        "width": int(w),
        "height": int(h),
        "stalls": []
    }
    for s in stalls:
        poly = s["poly"].tolist()
        data["stalls"].append({
            "id": int(s["id"]),
            "polygon": poly
        })
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[INFO] Saved stallmap to {json_path}")

def load_stallmap(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    stalls = []
    for s in data.get("stalls", []):
        poly = np.array(s["polygon"], dtype=np.int32)
        stalls.append({
            "id": int(s["id"]),
            "poly": poly
        })
    return stalls, (data["height"], data["width"])

def annotate_stalls(rectified, stallmap_path, image_name):
    """
    If stallmap exists, load and return.
    Otherwise let the user draw rectangular stalls by clicking two opposite corners.
    """
    if os.path.exists(stallmap_path):
        print(f"[INFO] Using existing stallmap: {stallmap_path}")
        stalls, _ = load_stallmap(stallmap_path)
        return stalls

    print("[INFO] Stallmap not found. Enter manual stall annotation.")
    print("[INSTR] For each stall:")
    print("       - Left-click top-left corner")
    print("       - Left-click bottom-right corner")
    print("       - A green rectangle will appear.")
    print("       Keys: 'u' = undo last, 's' or ENTER = save & finish, 'q' = quit without saving")

    base = rectified.copy()
    h, w = base.shape[:2]

    state = {
        "clicks": [],   # up to 2 points
        "stalls": []    # list of dicts {id, poly}
    }

    def mouse_cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["clicks"].append((x, y))
            if len(state["clicks"]) == 2:
                (x0, y0), (x1, y1) = state["clicks"]
                x_min, x_max = sorted([x0, x1])
                y_min, y_max = sorted([y0, y1])
                poly = np.array([
                    [x_min, y_min],
                    [x_max, y_min],
                    [x_max, y_max],
                    [x_min, y_max]
                ], dtype=np.int32)
                stall_id = len(state["stalls"])
                state["stalls"].append({"id": stall_id, "poly": poly})
                state["clicks"] = []

    win = "Stall Annotation"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, mouse_cb)

    while True:
        vis = base.copy()
        # draw existing stalls
        for s in state["stalls"]:
            cv2.polylines(vis, [s["poly"]], True, (0, 255, 0), 2)
        # draw current partial rectangle if 1 click
        if len(state["clicks"]) == 1:
            (x0, y0) = state["clicks"][0]
            cv2.circle(vis, (x0, y0), 5, (0, 0, 255), -1)

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('u'):
            if state["stalls"]:
                state["stalls"].pop()
                print("[INFO] Undid last stall.")
        elif key in (ord('s'), 13):  # 's' or ENTER
            print(f"[INFO] Saving {len(state['stalls'])} stalls.")
            save_stallmap(stallmap_path, image_name, base.shape, state["stalls"])
            cv2.destroyWindow(win)
            return state["stalls"]
        elif key == ord('q'):
            print("[WARN] Quit without saving stallmap.")
            cv2.destroyWindow(win)
            return state["stalls"]

    # just in case loop somehow ends
    cv2.destroyWindow(win)
    return state["stalls"]

# =========================================================
# Edge & feature computation
# =========================================================

def compute_edges(rectified_bgr, low=50, high=150):
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, low, high)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    return edges

def compute_stall_features(rectified_bgr, edges, stalls, erode_iters=2):
    hsv = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2HSV)
    Hc, S, V = cv2.split(hsv)
    h, w = rectified_bgr.shape[:2]

    feats = []
    for s in stalls:
        poly = s["poly"]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)

        if erode_iters > 0:
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=erode_iters)

        area = int(np.sum(mask > 0))
        if area == 0:
            s_med = v_med = edge_density = 0.0
        else:
            s_vals = S[mask > 0]
            v_vals = V[mask > 0]
            s_med = float(np.median(s_vals))
            v_med = float(np.median(v_vals))
            edge_pixels = np.sum((edges > 0) & (mask > 0))
            edge_density = float(edge_pixels) / float(area)

        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            y_center = float(np.mean(ys))
            height = float(ys.max() - ys.min() + 1)
        else:
            y_center = 0.0
            height = 0.0

        feats.append({
            "stall_id": int(s["id"]),
            "S_med": s_med,
            "V_med": v_med,
            "edge_density": edge_density,
            "y_center": y_center,
            "height": height
        })

    return feats

# =========================================================
# Otsu + row-wise classification
# =========================================================

def otsu_threshold(values_uint8):
    vals = values_uint8.astype(np.uint8)
    hist, _ = np.histogram(vals, bins=256, range=(0, 255))
    total = vals.size
    if total == 0:
        return 128

    sum_total = np.dot(np.arange(256), hist)
    sumB = 0.0
    wB = 0
    var_max = 0.0
    threshold = 0

    for t in range(256):
        wB += hist[t]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += t * hist[t]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF
        var_between = wB * wF * (mB - mF) ** 2
        if var_between > var_max:
            var_max = var_between
            threshold = t

    return threshold

def classify_stalls_rowwise(feats):
    """
    Group stalls into rows by y_center, then
    apply Otsu thresholding on an edge+brightness score per row.
    """
    n = len(feats)
    if n == 0:
        return []

    # Estimate row structure
    centers = np.array([f["y_center"] for f in feats], dtype=np.float32)
    heights = np.array([max(f["height"], 1.0) for f in feats], dtype=np.float32)
    median_height = np.median(heights)
    gap_thresh = 1.5 * median_height

    order = np.argsort(centers)
    rows = []
    current_row = [order[0]]
    for idx in order[1:]:
        if abs(centers[idx] - centers[current_row[-1]]) > gap_thresh:
            rows.append(current_row)
            current_row = [idx]
        else:
            current_row.append(idx)
    rows.append(current_row)

    occupied = [0] * n

    for row_idxs in rows:
        v_vals = np.array([feats[i]["V_med"] for i in row_idxs], dtype=np.float32)
        e_vals = np.array([feats[i]["edge_density"] for i in row_idxs], dtype=np.float32)

        v_min, v_max = v_vals.min(), v_vals.max()
        e_min, e_max = e_vals.min(), e_vals.max()
        v_norm = (v_vals - v_min) / (v_max - v_min + 1e-6)
        e_norm = (e_vals - e_min) / (e_max - e_min + 1e-6)

        score = BRIGHT_WEIGHT * (1.0 - v_norm) + EDGE_WEIGHT * e_norm
        score_u8 = (score * 255.0).astype(np.uint8)
        thr = otsu_threshold(score_u8)

        for k, i in enumerate(row_idxs):
            occupied[i] = 1 if score_u8[k] > thr else 0

    return occupied

# =========================================================
# Overlay + CSV
# =========================================================

def create_overlay(rectified_bgr, stalls, occupied_flags, alpha=0.5):
    overlay = rectified_bgr.copy()
    out = rectified_bgr.copy()

    for s, occ in zip(stalls, occupied_flags):
        poly = s["poly"]
        color = (0, 0, 255) if occ == 1 else (0, 255, 0)  # red or green
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(overlay, [poly], True, (255, 255, 255), 1)

    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
    return out

def write_results_csv(csv_path, image_name, feats, occupied_flags):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "stall_id", "occupied", "S_med", "V_med", "edge_density"])
        for feat, occ in zip(feats, occupied_flags):
            writer.writerow([
                image_name,
                feat["stall_id"],
                int(occ),
                feat["S_med"],
                feat["V_med"],
                feat["edge_density"]
            ])
    print(f"[INFO] Saved CSV to {csv_path}")

# =========================================================
# Main pipeline
# =========================================================

def process_image(image_path, output_dir):
    ensure_dir(output_dir)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    stem = get_stem(image_path)
    image_name = os.path.basename(image_path)

    # Homography
    homography_path = os.path.join(output_dir, stem + HOMOGRAPHY_SUFFIX)
    H, out_size = get_or_create_homography(img, homography_path)
    rectified = apply_homography(img, H, out_size)

    rectified_path = os.path.join(output_dir, stem + "_rectified.png")
    cv2.imwrite(rectified_path, rectified)
    print(f"[INFO] Saved rectified image to {rectified_path}")

    # Stallmap (manual if needed)
    stallmap_path = os.path.join(output_dir, stem + STALLMAP_SUFFIX)
    stalls = annotate_stalls(rectified, stallmap_path, image_name)

    if not stalls:
        print("[WARN] No stalls defined; overlay will just be rectified image.")
        overlay = rectified.copy()
        overlay_path = os.path.join(output_dir, stem + "_overlay.png")
        cv2.imwrite(overlay_path, overlay)
        csv_path = os.path.join(output_dir, stem + "_results.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "stall_id", "occupied", "S_med", "V_med", "edge_density"])
        return

    # Edges + features + classification
    edges = compute_edges(rectified)
    feats = compute_stall_features(rectified, edges, stalls)
    occupied_flags = classify_stalls_rowwise(feats)

    # Overlay
    overlay = create_overlay(rectified, stalls, occupied_flags)
    overlay_path = os.path.join(output_dir, stem + "_overlay.png")
    cv2.imwrite(overlay_path, overlay)
    print(f"[INFO] Saved overlay to {overlay_path}")

    # CSV
    csv_path = os.path.join(output_dir, stem + "_results.csv")
    write_results_csv(csv_path, image_name, feats, occupied_flags)

    print("[DONE] Processing complete for", image_path)

# =========================================================
# CLI
# =========================================================

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python parking_manual_stalls.py <image_path> <output_dir>")
        print("  OR")
        print("  python parking_manual_stalls.py <folder_with_images> <output_dir>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2]

    if os.path.isdir(input_path):
        files = sorted(os.listdir(input_path))
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        print(f"[INFO] Directory mode. Found {len(files)} entries.")
        for fname in files:
            if fname.lower().endswith(exts):
                img_path = os.path.join(input_path, fname)
                print("\n[INFO] === Processing", img_path, "===")
                process_image(img_path, output_dir)
        print("\n[ALL DONE] Finished processing directory.")
    else:
        process_image(input_path, output_dir)
