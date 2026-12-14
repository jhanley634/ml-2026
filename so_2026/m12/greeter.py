#! /usr/bin/env python

from typing import Self


class Greeter:
    """
    This is Hello World, with a peculiar Public API.

    >>> gr = Greeter('world')
    >>> gr.greeting()
    'Hello, world.'

    >>> gr.aloha.greeting()
    'Aloha, world.'
    """

    # Think of it as "builder pattern gone horribly wrong".

    def __init__(self, person: str = "Alice", salutation: str = "Hello") -> None:
        self.person = person
        self.salutation = salutation

    def __getattr__(self, name: str) -> Self:
        self.salutation = name.title()
        return self

    def __setattr__(self, name: str, value: str) -> None:
        is_recognized = name in {"person", "salutation"}
        if is_recognized:
            object.__setattr__(self, name, f"{value}")
        else:
            print(f"Setting {name} ...")
            self.salutation = f"debug << {name=}  {value=} >>"

    def greeting(self) -> str:
        return f"{self.salutation}, {self.person}."


if __name__ == "__main__":
    a = Greeter().howdy
    print(a.aloha.greeting())
    print(a.shalom.greeting())
