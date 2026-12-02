from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    layers: int
    hidden: int
    heads: int
    mlp: int
    vocabulary: int = 8192

    def __post_init__(self):
        fields = (self.layers, self.hidden, self.heads, self.mlp, self.vocabulary)
        if any(type(value) is not int or value <= 0 for value in fields):
            raise ValueError("Model dimensions must be positive integers")
        if self.hidden % (2 * self.heads):
            raise ValueError("Rotary attention requires an even head dimension")

    @property
    def parameters(self):
        width = self.hidden
        block = 4 * width**2 + 3 * width * self.mlp + 2 * width
        return self.vocabulary * width + self.layers * block + width


PROFILES = {
    "10m": Profile(10, 256, 4, 704),
    "50m": Profile(14, 512, 8, 1408),
    "100m": Profile(19, 640, 10, 1728),
    "300m": Profile(23, 1024, 16, 2752),
}
