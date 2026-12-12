import time

import cv2

from src.simulator import ConveyorSimulator


WINDOW_NAME = "Virtual Conveyor Belt Simulator"


def draw_dashboard(frame, simulator, fps):
    """Draw simulator controls and ground-truth values."""

    display = frame.copy()

    truth = simulator.get_ground_truth()

    # Dashboard background
    cv2.rectangle(
        display,
        (0, 0),
        (999, 85),
        (30, 33, 40),
        -1
    )

    # Application title
    cv2.putText(
        display,
        "VIRTUAL CONVEYOR BELT",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 220, 255),
        2,
        cv2.LINE_AA
    )

    # Simulation status
    status = (
        "RUNNING"
        if simulator.running
        else "STOPPED"
    )

    status_color = (
        (70, 230, 100)
        if simulator.running
        else (60, 60, 255)
    )

    cv2.putText(
        display,
        status,
        (850, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA
    )

    # Ground-truth measurements
    cv2.putText(
        display,
        f"True count: {truth['actual_count']}",
        (20, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Belt: {truth['belt_speed']:.1f} cm/s",
        (220, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (80, 230, 100),
        2
    )

    cv2.putText(
        display,
        f"Visible: {len(truth['objects'])}",
        (480, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"FPS: {fps:.1f}",
        (680, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    brightness = simulator.light_levels[
        simulator.light_index
    ]

    cv2.putText(
        display,
        f"Light: {brightness * 100:.0f}%",
        (830, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    # Virtual counting line
    line_x = simulator.counting_line

    cv2.line(
        display,
        (line_x, simulator.belt_top),
        (line_x, simulator.belt_bottom),
        (0, 255, 255),
        2
    )

    cv2.putText(
        display,
        "COUNT LINE",
        (line_x + 10, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1
    )

    # Reference object labels
    for obj in truth["objects"]:

        x = int(obj["x"])
        y = int(obj["y"])

        label = (
            f"ID:{obj['id']} "
            f"{obj['speed']:.1f} cm/s"
        )

        label_x = max(
            5,
            min(x - 60, simulator.width - 155)
        )

        label_y = y - 43

        cv2.putText(
            display,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # Bottom control panel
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
        "A: Add Object    T: Touching Objects",
        (20, 542),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (225, 225, 225),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        display,
        "L: Lighting    S: Slipping Object    "
        "R: Reset    Q: Exit",
        (20, 575),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (225, 225, 225),
        1,
        cv2.LINE_AA
    )

    return display


def main():

    simulator = ConveyorSimulator()

    target_fps = 30

    frame_duration = 1.0 / target_fps

    previous_time = time.perf_counter()

    fps_start = previous_time

    frame_counter = 0
    current_fps = 0.0

    print("=" * 55)
    print("VIRTUAL CONVEYOR BELT SIMULATOR")
    print("=" * 55)

    print("SPACE : Stop / Resume")
    print("+     : Increase speed")
    print("-     : Decrease speed")
    print("A     : Add object")
    print("T     : Add touching objects")
    print("L     : Change lighting")
    print("S     : Add slipping object")
    print("R     : Reset simulation")
    print("Q     : Exit")

    print("=" * 55)

    try:

        while True:

            frame_start = time.perf_counter()

            dt = frame_start - previous_time

            previous_time = frame_start

            # Avoid large jumps after long interruptions
            dt = min(dt, 0.1)

            # Update simulation
            simulator.update(dt)

            # Generate clean video frame
            frame = simulator.generate_frame()

            # Calculate actual display FPS
            frame_counter += 1

            elapsed = frame_start - fps_start

            if elapsed >= 1.0:

                current_fps = frame_counter / elapsed

                frame_counter = 0

                fps_start = frame_start

            # Draw simulation reference information
            display = draw_dashboard(
                frame,
                simulator,
                current_fps
            )

            cv2.imshow(
                WINDOW_NAME,
                display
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

            # Keyboard controls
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

            elif key in (ord("r"), ord("R")):
                simulator.reset()

    finally:

        cv2.destroyAllWindows()

        print("Simulation closed successfully.")


if __name__ == "__main__":
    main()