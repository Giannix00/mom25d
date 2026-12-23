"""Fast direct solver for chip-scale passives: recursive skeletonization on quadrilateral cells."""

try:
    from .solver import PortSource, SkeletonResult, SkeletonSolver
    from .structure import Slab, Structure
except ModuleNotFoundError as error:
    if error.name in ("numba", "shapely", "triangle", "threadpoolctl"):
        raise ModuleNotFoundError(f"mom25d.skeleton needs the package {error.name}: pip install 'mom25d[chip]'",
                                  name=error.name) from error
    raise

__all__ = ["PortSource", "SkeletonResult", "SkeletonSolver", "Slab", "Structure"]
