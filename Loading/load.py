import cv2, yaml, time
import numpy as np
from multiprocessing import Process


def start_camera_with_loader(cam_id, cfg):
   
    cam_key = f'background_p{cam_id}'
    cam_conf = cfg[cam_key]
   
    size = (cam_conf['window_size_x'], cam_conf['window_size_y'])
    place = (cam_conf['window_place_x'], cam_conf['window_place_y'])

    cam_sources = cfg.get('camera_pos_list', [])
    cam_src = cam_sources[cam_id] if cam_id < len(cam_sources) else cam_id

    # === Loading Animation ===
    w, h = size
    bw, bh = int(w * 0.8), 40
    bx, by = (w - bw) // 2, (h - bh) // 2

    cv2.namedWindow("Loading" ,flags=cv2.WINDOW_GUI_NORMAL + cv2.WINDOW_AUTOSIZE)
    cv2.resizeWindow("Loading", w, h)

    start = time.time()
    while (time.time() - start) < 3:
        progress = (time.time() - start) / 3
        frame = np.zeros((h, w, 3), np.uint8)
        cv2.putText(frame, "Loading Inference...", (bx, by - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255,255,255), 2)
        cv2.rectangle(frame, (bx, by), (bx + int(bw * progress), by + bh), (235, 206, 135), -1)
        cv2.imshow("Loading", frame)
        cv2.moveWindow("Loading", place[0], place[1])
        if cv2.waitKey(30) & 0xFF == 27: break
    cv2.destroyWindow("Loading")

    print(f"📷 Trying to open camera source: {cam_src} ({type(cam_src).__name__})")
    cap = cv2.VideoCapture(cam_src)

    if not cap.isOpened():
        print(f" Could not open camera: {cam_src}")
        return
    else:
        print("Camera opened successfully")

    cv2.namedWindow("Camera Feed" ,flags=cv2.WINDOW_GUI_NORMAL + cv2.WINDOW_AUTOSIZE)
    cv2.resizeWindow("Camera Feed", w, h)

    while True:
        ret, frame = cap.read()
        if not ret: break
        resized_frame = cv2.resize(frame, (w, h))
        cv2.imshow("Camera Feed", resized_frame)
        cv2.moveWindow("Camera Feed", place[0], place[1])
        if cv2.waitKey(1) & 0xFF == 27: break

    cap.release()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    cam_ids = cfg.get("camera_pos_list", [])  # Use the cam_id values you want to run
    processes = []

    for cam_id in cam_ids:
        p = Process(target=start_camera_with_loader, args=(cam_id,cfg))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()


        
