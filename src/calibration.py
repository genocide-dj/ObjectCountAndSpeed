import json
import math
from pathlib import Path


class Calibration:
    """Convert pixel measurements into real-world distances."""

    def __init__(self):

        project_root = Path(__file__).resolve().parent.parent

        self.config_path = (
            project_root / "config" / "calibration.json"
        )

        self.pixels_per_cm = None

        self.width = None
        self.height = None

        self.point1 = None
        self.point2 = None

        self.reference_cm = None

    def calculate(
        self,
        point1,
        point2,
        reference_cm,
        resolution
    ):
        """Calculate the pixel-to-centimeter conversion."""

        if not math.isfinite(reference_cm) or reference_cm <= 0:
            raise ValueError(
                "Reference distance must be positive."
            )

        pixel_distance = math.dist(point1, point2)

        if pixel_distance < 30:
            raise ValueError(
                "Selected points are too close."
            )

        self.pixels_per_cm = (
            pixel_distance / reference_cm
        )

        self.point1 = point1
        self.point2 = point2

        self.reference_cm = reference_cm

        self.width, self.height = resolution

        return self.pixels_per_cm

    def pixels_to_cm(self, pixels):
        """Convert pixels into centimeters."""

        if self.pixels_per_cm is None:
            raise ValueError(
                "Calibration has not been performed."
            )

        return pixels / self.pixels_per_cm

    def calculate_speed(self, pixel_distance, elapsed_time):
        """Calculate speed in centimeters per second."""

        if elapsed_time <= 0:
            raise ValueError(
                "Elapsed time must be positive."
            )

        distance_cm = self.pixels_to_cm(
            abs(pixel_distance)
        )

        return distance_cm / elapsed_time

    def save(self):
        """Save calibration parameters to JSON."""

        if self.pixels_per_cm is None:
            raise ValueError(
                "Cannot save incomplete calibration."
            )

        self.config_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "pixels_per_cm": self.pixels_per_cm,
            "reference_cm": self.reference_cm,
            "point1": self.point1,
            "point2": self.point2,
            "resolution": {
                "width": self.width,
                "height": self.height
            }
        }

        with self.config_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(data, file, indent=4)

        print(
            f"Calibration saved to {self.config_path}"
        )

    def load(self, resolution=None):
        """Load saved calibration parameters."""

        if not self.config_path.exists():
            return False

        with self.config_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        saved_resolution = (
            data["resolution"]["width"],
            data["resolution"]["height"]
        )

        if resolution is not None:
            if tuple(resolution) != saved_resolution:
                raise ValueError(
                    "Camera resolution changed. "
                    "Please recalibrate."
                )

        scale = float(data["pixels_per_cm"])

        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(
                "Invalid calibration scale."
            )

        self.pixels_per_cm = scale

        self.reference_cm = data["reference_cm"]

        self.point1 = tuple(data["point1"])
        self.point2 = tuple(data["point2"])

        self.width, self.height = saved_resolution

        return True

    def is_calibrated(self):
        """Check whether calibration is available."""

        return self.pixels_per_cm is not None