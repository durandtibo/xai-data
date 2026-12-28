from __future__ import annotations

from coola.testing.marks import requires
from coola.utils.imports import is_numpy_available, module_available

pytest_plugins = ["coola.testing.fixtures"]

numpy_available, numpy_not_available = requires(is_numpy_available(), "numpy")
sklearn_available, sklearn_not_available = requires(module_available("sklearn"), "scikit-learn")
