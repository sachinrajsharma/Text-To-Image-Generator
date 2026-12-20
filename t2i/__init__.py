"""Self-learning, CPU-friendly text to image generator."""
__version__ = "0.1.0"
from .engine import PromptEngine, Selection  # noqa: F401
from .learning import Learner  # noqa: F401
from .studio import Studio  # noqa: F401
