#! /usr/bin/env python


class Greeter:
    """
    Hello World, with a peculiar Public API.

    >>> gr = Greeter()
    >>> gr.greeting()
    'Hello, Alice.'
    """

    def __init__(self, name: str = "Alice", salutation: str = "Hello") -> None:
        self.name = name
        self.salutation = salutation

    def greeting(self) -> str:
        return f"{self.salutation}, {self.name}."


if __name__ == "__main__":
    gr = Greeter()
    print(gr.greeting())
