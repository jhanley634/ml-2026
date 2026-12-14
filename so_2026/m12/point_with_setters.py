#! /usr/bin/env python

# Source - https://stackoverflow.com/a/80022883
# Posted by J_H, modified by community. See post 'Timeline' for change history
# Retrieved 2026-12-13, License - CC BY-SA 4.0


class Point:
    def __init__(self, x: float = 0, y: float = 0) -> None:
        self._x = x
        self._y = y

    @property
    def x(self) -> float:
        return self._x

    @x.setter
    def x(self, value: float) -> None:
        self._x = value

    @property
    def y(self) -> float:
        return self._y

    @y.setter
    def y(self, value: float) -> None:
        self._y = value

    def __str__(self) -> str:
        return f"({self._x}, {self._y})"


if __name__ == "__main__":
    p = Point(1, 2)
    print("before:", p)

    p.x, p.y = p.y, p.x
    print("after: ", p)
