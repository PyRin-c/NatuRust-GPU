from collections.abc import Iterable, Mapping, Sequence
from typing import Any, SupportsFloat, SupportsIndex, Union, final

import numpy as np
import numpy.typing as npt

__all__ = ["NotAdultError", "SwayModel", "VertexMap", "arm_swing", "drive_from_poses"]

_Vector = tuple[float, float, float]
_Float = Union[SupportsFloat, SupportsIndex, str, bytes]
_Displacement = Union[Mapping[str, npt.ArrayLike], npt.ArrayLike]

class NotAdultError(ValueError): ...

@final
class SwayModel:
    def __new__(
        cls,
        volume_ml: SupportsFloat,
        condition: str,
        *,
        adult: bool | None = None,
        side: str = ...,
        softness: SupportsFloat | None = None,
        damping: SupportsFloat | None = None,
    ) -> SwayModel: ...
    def tune(self, *, softness: SupportsFloat | None = None, damping: SupportsFloat | None = None) -> None: ...
    def reset(self) -> None: ...
    def step(self, dt: SupportsFloat, drive: Iterable[_Float], arm: _Float = ...) -> dict[str, _Vector]: ...
    def run(
        self, dt: _Float, drives: npt.ArrayLike, arms: npt.ArrayLike | None = None
    ) -> np.ndarray[Any, np.dtype[np.float64]]: ...
    def positions(self, displacement: Mapping[str, _Vector]) -> dict[str, _Vector]: ...
    @property
    def rest(self) -> dict[str, _Vector]: ...
    @property
    def volume_ml(self) -> float: ...
    @property
    def condition(self) -> str: ...
    @property
    def side(self) -> str: ...
    @property
    def softness(self) -> float: ...
    @property
    def damping(self) -> float: ...
    def __copy__(self) -> SwayModel: ...
    def __deepcopy__(self, memo: Any, /) -> SwayModel: ...

@final
class VertexMap:
    def __new__(
        cls,
        vertices: npt.ArrayLike,
        tip: npt.ArrayLike,
        rest: _Displacement,
        *,
        size: float = 1.0,
        spread: float = 0.022,
        reach: float = 0.05,
    ) -> VertexMap: ...
    def __len__(self) -> int: ...
    def weights(self, vertex: SupportsIndex) -> dict[str, float]: ...
    def apply(
        self, displacement: _Displacement, rotation: npt.ArrayLike | None = None
    ) -> np.ndarray[Any, np.dtype[np.float64]]: ...

def arm_swing(left_deg: float, right_deg: float) -> float: ...
def drive_from_poses(
    positions: Sequence[Sequence[float]] | np.ndarray[Any, Any],
    rotations: Sequence[Sequence[Sequence[float]]] | np.ndarray[Any, Any],
    fps: float,
    loop: object = None,
) -> list[list[float]]: ...
