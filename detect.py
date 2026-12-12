import time

import cv2

from src.simulator import ConveyorSimulator
from src.detector import ObjectDetector


def main():

    simulator = ConveyorSimulator()

    detector = ObjectDetector()

    target_fps = 30

    frame_duration = 1.0 / target_fps

    previous_time = time.perf_counter()

    fps_start = previous_time

    frame_counter = 0
    current_fps = 0.0

    show_mask = True

    print("=" * 60)
    print("COMPUTER VISION OBJECT DETECTION")
    print("=" * 60)

    print("SPACE : Stop / Resume")
    print("+     : Increase speed")
    print("-     : Decrease speed")
    print("A     : Add object")
    print("T     : Add touching objects")
    print("L     : Change lighting")
    print("S     : Add slipping object")
    print("M     : Toggle binary mask")
    print("R     : Reset simulation")
    print("Q     : Exit")

    print("=" * 60)

    try:

        while True:

            frame_start = time.perf_counter()

            dt = frame_start - previous_time

            previous_time = frame_start

            dt = min(dt, 0.1)

            # Update simulator
            simulator.update(dt)

            # Obtain clean video frame
            frame = simulator.generate_frame()

            # Independent computer vision detection
            detections, mask = detector.detect(frame)

            # Draw detected objects
            display = detector.draw_detections(
                frame,
                detections
            )

            # Calculate FPS
            frame_counter += 1

            elapsed = frame_start - fps_start

            if elapsed >= 1.0:

                current_fps = frame_counter / elapsed

                frame_counter = 0

                fps_start = frame_start

            # Dashboard background
            cv2.rectangle(
                display,
                (0, 0),
                (999, 85),
                (30, 33, 40),
                -1
            )

            # Title
            cv2.putText(
                display,
                "COMPUTER VISION | OBJECT DETECTION",
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 220, 255),
                2,
                cv2.LINE_AA
            )

            # Detected objects
            cv2.putText(
                display,
                f"Detected objects: {len(detections)}",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            # Processing FPS
            cv2.putText(
                display,
                f"FPS: {current_fps:.1f}",
                (360, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # Detection status
            cv2.putText(
                display,
                "DETECTION ACTIVE",
                (700, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 255, 0),
                2
            )

            # Bottom panel
            cv2.rectangle(
                display,
                (0, 515),
                (999, 599),
                (30, 33, 40),
                -1
            )

            cv2.putText(
                display,
                "SPACE: Stop/Resume    +/-: Speed    "
                "A: Add    T: Touching    L: Lighting",
                (20, 542),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (230, 230, 230),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                display,
                "S: Slipping    M: Mask    R: Reset    Q: Exit",
                (20, 575),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (230, 230, 230),
                1,
                cv2.LINE_AA
            )

            # Display detection results
            cv2.imshow(
                "Object Detection",
                display
            )

            # Display segmentation mask
            if show_mask:

                cv2.imshow(
                    "Binary Mask",
                    mask
                )

            processing_time = (
                time.perf_counter() - frame_start
            )

            delay = max(
                1,
                round(
                    (frame_duration - processing_time)
                    * 1000
                )
            )

            key = cv2.waitKey(delay) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            elif key == 32:
                simulator.toggle_running()

            elif key in (ord("+"), ord("=")):
                simulator.increase_speed()

            elif key in (ord("-"), ord("_")):
                simulator.decrease_speed()

            elif key in (ord("a"), ord("A")):
                simulator.add_object()

            elif key in (ord("t"), ord("T")):
                simulator.add_touching_objects()

            elif key in (ord("l"), ord("L")):
                simulator.change_lighting()

            elif key in (ord("s"), ord("S")):
                simulator.add_slipping_object()

            elif key in (ord("m"), ord("M")):

                show_mask = not show_mask

                if not show_mask:
                    cv2.destroyWindow("Binary Mask")

            elif key in (ord("r"), ord("R")):
                simulator.reset()

    finally:

        cv2.destroyAllWindows()

        print("Object detection closed successfully.")


if __name__ == "__main__":
    main()