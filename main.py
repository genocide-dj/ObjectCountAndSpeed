import argparse
import time

import cv2

from src.camera import Camera


def main():

    parser = argparse.ArgumentParser(
        description="Object Count and Speed Monitoring System"
    )

    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or video file path"
    )

    args = parser.parse_args()

    source = (
        int(args.source)
        if args.source.isdigit()
        else args.source
    )

    try:
        camera = Camera(source)

    except RuntimeError as error:
        print(f"Error: {error}")
        return

    width, height = camera.get_resolution()
    source_fps = camera.get_fps()

    print("=" * 50)
    print("OBJECT COUNT AND SPEED MONITORING SYSTEM")
    print("=" * 50)
    print(f"Source: {source}")
    print(f"Resolution: {width} x {height}")
    print(f"Source FPS: {source_fps:.2f}")
    print("Press Q to exit.")
    print("=" * 50)

    frame_count = 0
    processing_fps = 0.0
    start_time = time.perf_counter()

    try:
        while True:

            frame_start = time.perf_counter()

            frame = camera.read_frame()

            if frame is None:
                print("Video ended or frame unavailable.")
                break

            frame_count += 1

            current_time = time.perf_counter()
            elapsed_time = current_time - start_time

            if elapsed_time >= 1.0:

                processing_fps = frame_count / elapsed_time

                frame_count = 0
                start_time = current_time

            # Information panel
            cv2.rectangle(
                frame,
                (10, 10),
                (380, 145),
                (25, 25, 25),
                -1
            )

            # Application title
            cv2.putText(
                frame,
                "CONVEYOR MONITOR",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )

            # Processing FPS
            cv2.putText(
                frame,
                f"FPS: {processing_fps:.1f}",
                (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Camera resolution
            cv2.putText(
                frame,
                f"Resolution: {width} x {height}",
                (20, 102),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # System status
            cv2.putText(
                frame,
                "STATUS: RUNNING",
                (20, 132),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Object Count and Speed",
                frame
            )

            # Maintain video playback speed
            delay = 1

            if isinstance(source, str) and source_fps > 0:

                processing_time = (
                    time.perf_counter() - frame_start
                )

                delay = max(
                    1,
                    round(
                        (1 / source_fps - processing_time)
                        * 1000
                    )
                )

            key = cv2.waitKey(delay) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

        print("Camera released successfully.")


if __name__ == "__main__":
    main()