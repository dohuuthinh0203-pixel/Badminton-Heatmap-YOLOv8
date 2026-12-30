import time
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("best.pt")

SOURCE = "test.mp4"
MAP_W, MAP_H = 305, 670

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"Không mở được nguồn video: {SOURCE}")

ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Video rỗng hoặc lỗi.")

points = []


def click_corner(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])


win_name = "Chon 4 goc san (Tren-Trai, Tren-Phai, Duoi-Phai, Duoi-Trai)"
cv2.namedWindow(win_name)
cv2.setMouseCallback(win_name, click_corner)

while True:
    temp = first_frame.copy()
    for i, pt in enumerate(points):
        cv2.circle(temp, (pt[0], pt[1]), 6, (0, 0, 255), -1)
        cv2.putText(temp, str(i + 1), (pt[0] + 8, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(
        temp,
        f"Click 4 goc san ({len(points)}/4) - Bam Enter khi xong",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    cv2.imshow(win_name, temp)
    key = cv2.waitKey(1) & 0xFF
    if len(points) == 4 and (key == 13 or key == 32):
        break
    if key == ord("q"):
        cap.release()
        cv2.destroyAllWindows()
        raise SystemExit

cv2.destroyAllWindows()

src_pts = np.float32(points)
dst_pts = np.float32([[0, 0], [MAP_W, 0], [MAP_W, MAP_H], [0, MAP_H]])
H = cv2.getPerspectiveTransform(src_pts, dst_pts)

# Vẽ sẵn nền sân cầu lông 2D
court_bg = np.zeros((MAP_H, MAP_W, 3), dtype=np.uint8)
court_bg[:] = (45, 115, 45)
cv2.rectangle(court_bg, (0, 0), (MAP_W - 1, MAP_H - 1), (255, 255, 255), 2)
cv2.line(court_bg, (0, MAP_H // 2), (MAP_W, MAP_H // 2), (255, 255, 255), 2)
cv2.line(court_bg, (23, 0), (23, MAP_H), (255, 255, 255), 1)
cv2.line(court_bg, (MAP_W - 23, 0), (MAP_W - 23, MAP_H), (255, 255, 255), 1)
cv2.line(court_bg, (0, int(MAP_H * 0.35)), (MAP_W, int(MAP_H * 0.35)), (255, 255, 255), 1)
cv2.line(court_bg, (0, int(MAP_H * 0.65)), (MAP_W, int(MAP_H * 0.65)), (255, 255, 255), 1)

heatmap_acc = np.zeros((MAP_H, MAP_W), dtype=np.float32)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

map_disp_w = int(MAP_W * (h / MAP_H))
out = cv2.VideoWriter("output_demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w + map_disp_w, h))

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
prev_time = time.time()
final_heatmap = court_bg.copy()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, imgsz=640, conf=0.35, verbose=False)
    r = results[0]
    annotated = frame.copy()

    near_player = None
    max_y2 = -1

    if r.boxes is not None:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names.get(cls_id, "")
            if label == "player":
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                if y2 > max_y2:
                    max_y2 = y2
                    near_player = (x1, y1, x2, y2)

    if near_player is not None:
        x1, y1, x2, y2 = near_player
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
        cv2.putText(annotated, "Near Player", (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        foot_x = (x1 + x2) / 2.0
        foot_y = y2
        cv2.circle(annotated, (int(foot_x), int(foot_y)), 5, (0, 0, 255), -1)

        pt = np.float32([[[foot_x, foot_y]]])
        mapped = cv2.perspectiveTransform(pt, H)[0][0]
        mx, my = int(mapped[0]), int(mapped[1])
        if 0 <= mx < MAP_W and 0 <= my < MAP_H:
            cv2.circle(heatmap_acc, (mx, my), 12, 1.0, -1)

    if heatmap_acc.max() > 0:
        heat_blur = cv2.GaussianBlur(heatmap_acc, (0, 0), sigmaX=15, sigmaY=15)
        heat_norm = np.uint8(255 * heat_blur / heat_blur.max())
        heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
        final_heatmap = cv2.addWeighted(court_bg, 0.4, heat_color, 0.6, 0)
    else:
        final_heatmap = court_bg.copy()

    curr_time = time.time()
    fps = 1.0 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time
    cv2.putText(annotated, f"FPS: {fps:.1f}", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    map_resized = cv2.resize(final_heatmap, (map_disp_w, h))
    combined = np.hstack((annotated, map_resized))

    # Xuất video đúng độ phân giải gốc
    out.write(combined)

    # Thu nhỏ khung hiển thị vừa khít màn hình laptop để không bị khuất heatmap
    disp = cv2.resize(combined, (1280, 560))
    cv2.imshow("Badminton Tracking & Live Heatmap", disp)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

cv2.imwrite("heatmap_near_player.png", final_heatmap)
print("Da xuat xong output_demo.mp4 va heatmap_near_player.png")