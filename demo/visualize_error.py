import argparse
import torch
import kornia as K
import kornia.feature as KF
import cv2
import numpy as np
from math import atan2
from pathlib import Path

device = torch.device('cpu')
matcher = KF.LoFTR(pretrained='outdoor').to(device).eval()

# --- LoFTR input size ---
LOFTR_W, LOFTR_H = 640, 480

# --- Indicator ---
INDICATOR_RADIUS = 5        # green center circle
INDICATOR_LINE_SCALE = 3.0    # px of line per px of displacement
INDICATOR_COLOR = (0, 255, 0)
INDICATOR_THICKNESS = 2


def to_tensor(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    t = K.image_to_tensor(gray, keepdim=False).float() / 255.
    return t.to(device)


def match_pair(prev_t, curr_t):
    with torch.inference_mode():
        out = matcher({"image0": prev_t, "image1": curr_t})
    return (
        out['keypoints0'].cpu().numpy(),
        out['keypoints1'].cpu().numpy(),
        out['confidence'].cpu().numpy(),
    )


def estimate_se2_pixels(mkpts0, mkpts1, conf, conf_thresh=0.5):
    mask = conf > conf_thresh
    mkpts0 = mkpts0[mask]
    mkpts1 = mkpts1[mask]
    if mkpts0.shape[0] < 10:
        return None
    M, inliers = cv2.estimateAffinePartial2D(mkpts0, mkpts1, method=cv2.RANSAC)
    if M is None:
        return None
    tx = M[0, 2]
    ty = M[1, 2]
    yaw = atan2(M[1, 0], M[0, 0])
    n_inliers = int(inliers.ravel().sum())
    return tx, ty, yaw, n_inliers


def draw_indicator(frame_bgr, dx, dy):
    """
    Draw a green circle at the center of the frame, plus two lines:
    - horizontal line proportional to dx
    - vertical line proportional to dy
    """
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2

    if dx is not None:
        max_len_x = cx - 10
        line_len = int(np.clip(dx * INDICATOR_LINE_SCALE, -max_len_x, max_len_x))
        cv2.line(out, (cx, cy), (cx + line_len, cy),
                 INDICATOR_COLOR, INDICATOR_THICKNESS, cv2.LINE_AA)

    if dy is not None:
        max_len_y = cy - 10
        line_len = int(np.clip(dy * INDICATOR_LINE_SCALE, -max_len_y, max_len_y))
        cv2.line(out, (cx, cy), (cx, cy + line_len),
                 INDICATOR_COLOR, INDICATOR_THICKNESS, cv2.LINE_AA)

    # Center circle drawn last so it sits over the line origins
    cv2.circle(out, (cx, cy), INDICATOR_RADIUS,
               INDICATOR_COLOR, INDICATOR_THICKNESS, cv2.LINE_AA)

    # Numeric readout in the top-left
    if dx is not None and dy is not None:
        label = f"dx={dx:+.2f}  dy={dy:+.2f}"
    else:
        label = "estimation failed"
    cv2.putText(out, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description='Annotate video with per-frame dx/dy indicator.')
    parser.add_argument('video', help='path to input video')
    parser.add_argument('--conf-thresh', type=float, default=0.5)
    parser.add_argument('--skip', type=int, default=1)
    parser.add_argument('--max-frames', type=int, default=None)
    parser.add_argument('--output', type=str, default=None,
                        help='output video path (default: <input>_annotated.mp4)')
    parser.add_argument('--log', type=str, default=None)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    if args.output is None:
        in_path = Path(args.video)
        out_path = str(in_path.with_name(in_path.stem + '_annotated.mp4'))
    else:
        out_path = args.output

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps_out = fps_in / args.skip
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps_out, (LOFTR_W, LOFTR_H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer for: {out_path}")
    print(f"Writing annotated video to: {out_path}")

    log_file = open(args.log, 'w') if args.log else None
    if log_file:
        log_file.write("frame,dx,dy,dyaw_deg,n_inliers\n")
        log_file.flush()

    prev_tensor = None
    frame_idx = 0
    processed = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames is not None and frame_idx >= args.max_frames:
            break
        if frame_idx % args.skip != 0:
            frame_idx += 1
            continue

        resized = cv2.resize(frame, (LOFTR_W, LOFTR_H))
        curr_tensor = to_tensor(resized)

        dx_val = None
        dy_val = None
        dyaw_val = None
        n_in = 0

        if prev_tensor is not None:
            mkpts0, mkpts1, conf = match_pair(prev_tensor, curr_tensor)
            result = estimate_se2_pixels(mkpts0, mkpts1, conf,
                                         conf_thresh=args.conf_thresh)
            if result is not None:
                dx_val, dy_val, dyaw_val, n_in = result
                print(f"frame {frame_idx:05d}: "
                      f"dx={dx_val:+7.2f} dy={dy_val:+7.2f} "
                      f"dyaw={np.degrees(dyaw_val):+6.2f}° inl={n_in}")
                if log_file:
                    log_file.write(f"{frame_idx},{dx_val:.3f},{dy_val:.3f},"
                                   f"{np.degrees(dyaw_val):.3f},{n_in}\n")
                    log_file.flush()
            else:
                print(f"frame {frame_idx:05d}: estimation failed")

        annotated = draw_indicator(resized, dx_val, dy_val)
        writer.write(annotated)

        prev_tensor = curr_tensor
        frame_idx += 1
        processed += 1

    cap.release()
    writer.release()
    if log_file:
        log_file.close()
    print(f"\nProcessed {processed} frames. Output saved to: {out_path}")


if __name__ == '__main__':
    main()