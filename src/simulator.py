import random

import cv2
import numpy as np


class ConveyorSimulator:
    """Generate synthetic conveyor belt video frames."""

    def __init__(self):

        # Frame dimensions
        self.width = 1000
        self.height = 600

        # Physical scale
        self.pixels_per_cm = 10

        # Conveyor boundaries
        self.belt_top = 100
        self.belt_bottom = 500

        # Conveyor settings
        self.speed = 15.0
        self.maximum_speed = 50.0
        self.minimum_speed = 1.0

        self.running = True

        # Simulation state
        self.offset = 0.0
        self.objects = []
        self.next_id = 1

        # Ground truth
        self.actual_count = 0
        self.counting_line = self.width // 2

        # Lighting settings
        self.light_levels = [1.0, 0.75, 0.50, 1.20]
        self.light_index = 0

        # Object generation
        self.spawn_distance = 0.0
        self.next_spawn_distance = 220

        # Object colors in BGR format
        self.colors = [
            (245, 245, 245),
            (50, 220, 255),
            (80, 230, 100),
            (100, 175, 255),
            (255, 190, 100)
        ]

        # Generate the belt texture once
        self.texture = self.create_texture()

        # Initial objects
        self.add_object(x=100, y=235)
        self.add_object(x=300, y=350)
        self.add_object(x=650, y=240)

    def create_texture(self):
        """Create a textured industrial conveyor surface."""

        belt_height = self.belt_bottom - self.belt_top

        texture = np.full(
            (belt_height, self.width, 3),
            (60, 60, 60),
            dtype=np.uint8
        )

        rng = np.random.default_rng(42)

        # Subtle surface noise
        noise = rng.integers(
            -8,
            9,
            size=(belt_height, self.width, 1),
            dtype=np.int16
        )

        texture = np.clip(
            texture.astype(np.int16) + noise,
            0,
            255
        ).astype(np.uint8)

        # Conveyor surface joints
        for x in range(0, self.width, 100):

            cv2.line(
                texture,
                (x, 0),
                (x, belt_height - 1),
                (45, 45, 45),
                2
            )

        # Textured margins for optical flow
        for _ in range(500):

            x = int(rng.integers(0, self.width))

            if rng.random() < 0.5:
                y = int(rng.integers(8, 55))
            else:
                y = int(
                    rng.integers(
                        belt_height - 55,
                        belt_height - 8
                    )
                )

            brightness = int(rng.integers(85, 175))

            radius = int(rng.integers(1, 4))

            cv2.circle(
                texture,
                (x, y),
                radius,
                (brightness, brightness, brightness),
                -1
            )

        return texture

    def add_object(
        self,
        x=None,
        y=None,
        radius=None,
        speed_factor=1.0
    ):
        """Add an individual object to the conveyor."""

        if radius is None:
            radius = random.choice([25, 30, 35])

        if x is None:
            x = -radius

        if y is None:
            y = random.randint(200, 400)

        obj = {
            "id": self.next_id,
            "x": float(x),
            "y": int(y),
            "radius": radius,
            "color": random.choice(self.colors),
            "speed_factor": speed_factor,
            "counted": x >= self.counting_line
        }

        self.objects.append(obj)

        self.next_id += 1

    def add_touching_objects(self):
        """Create two objects touching each other."""

        radius = 30

        x = -radius

        y = 270

        self.add_object(
            x=x,
            y=y,
            radius=radius
        )

        self.add_object(
            x=x,
            y=y + (2 * radius),
            radius=radius
        )

    def add_slipping_object(self):
        """Add an object moving at 60% of belt speed."""

        self.add_object(
            x=-30,
            y=380,
            radius=30,
            speed_factor=0.6
        )

    def increase_speed(self):

        self.speed = min(
            self.speed + 5,
            self.maximum_speed
        )

    def decrease_speed(self):

        self.speed = max(
            self.speed - 5,
            self.minimum_speed
        )

    def toggle_running(self):

        self.running = not self.running

    def change_lighting(self):

        self.light_index = (
            self.light_index + 1
        ) % len(self.light_levels)

    def get_belt_speed(self):
        """Return the actual simulated belt speed."""

        if self.running:
            return self.speed

        return 0.0

    def update(self, dt):
        """Update the simulation using elapsed seconds."""

        if not self.running:
            return

        movement = (
            self.speed
            * self.pixels_per_cm
            * dt
        )

        self.offset = (
            self.offset + movement
        ) % self.width

        self.spawn_distance += movement

        # Automatically generate objects
        if self.spawn_distance >= self.next_spawn_distance:

            self.add_object()

            self.spawn_distance = 0.0

            self.next_spawn_distance = random.randint(
                180,
                350
            )

        # Update object positions
        for obj in self.objects:

            previous_x = obj["x"]

            obj["x"] += (
                movement * obj["speed_factor"]
            )

            # Ground-truth crossing count
            if (
                not obj["counted"]
                and previous_x < self.counting_line
                and obj["x"] >= self.counting_line
            ):

                obj["counted"] = True

                self.actual_count += 1

        # Remove objects outside the frame
        self.objects = [
            obj for obj in self.objects
            if obj["x"] - obj["radius"] < self.width
        ]

    def generate_frame(self):
        """Generate a clean frame for computer vision."""

        frame = np.full(
            (self.height, self.width, 3),
            (22, 25, 30),
            dtype=np.uint8
        )

        # Move conveyor texture
        moving_texture = np.roll(
            self.texture,
            int(self.offset),
            axis=1
        )

        frame[
            self.belt_top:self.belt_bottom,
            :
        ] = moving_texture

        # Upper conveyor rail
        cv2.rectangle(
            frame,
            (0, self.belt_top - 12),
            (self.width - 1, self.belt_top - 1),
            (120, 125, 130),
            -1
        )

        # Lower conveyor rail
        cv2.rectangle(
            frame,
            (0, self.belt_bottom),
            (self.width - 1, self.belt_bottom + 12),
            (120, 125, 130),
            -1
        )

        # Draw moving objects
        for obj in self.objects:

            center = (
                int(obj["x"]),
                int(obj["y"])
            )

            cv2.circle(
                frame,
                center,
                obj["radius"],
                obj["color"],
                -1,
                cv2.LINE_AA
            )

        # Apply illumination changes
        brightness = self.light_levels[
            self.light_index
        ]

        frame = cv2.convertScaleAbs(
            frame,
            alpha=brightness,
            beta=0
        )

        return frame

    def get_ground_truth(self):
        """Return reference values for evaluation only."""

        belt_speed = self.get_belt_speed()

        visible_objects = []

        for obj in self.objects:

            if (
                obj["x"] + obj["radius"] >= 0
                and obj["x"] - obj["radius"] < self.width
            ):

                visible_objects.append({
                    "id": obj["id"],
                    "x": obj["x"],
                    "y": obj["y"],
                    "speed": (
                        belt_speed * obj["speed_factor"]
                    )
                })

        return {
            "belt_speed": belt_speed,
            "actual_count": self.actual_count,
            "objects": visible_objects
        }

    def reset(self):
        """Restart the simulation."""

        self.__init__()