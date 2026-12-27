from __future__ import annotations


class KitchenDemoEnvironment:
    """Tiny local environment for trying the full action/observation loop."""

    rules = (
        "\nCommands and requirements:\n"
        "- take apple: requires empty hands and the apple on the table.\n"
        "- open fridge: requires a closed fridge. It does not move the apple.\n"
        "- put apple in fridge: you must be holding the apple AND the fridge must be open.\n"
        "Check both your hands and the door against the current state before choosing an action."
    )

    def decision_context(self, previous_action=None, outcome=None):
        """The simple demo shows the full kitchen. Lab tasks have separate visibility rules."""
        state = self.observe()
        if not self.holding_apple:
            state += " Your hands are empty. You are not holding the apple."
        if previous_action and outcome:
            return f"Result of your last action '{previous_action}': {outcome}\nCurrent state: {state}"
        return state

    def __init__(self):
        self.apple_location = "table"
        self.holding_apple = False
        self.fridge_open = False

    @property
    def is_complete(self) -> bool:
        return self.apple_location == "fridge"

    def observe(self) -> str:
        if self.is_complete:
            return "The apple is inside the fridge."
        door = "open" if self.fridge_open else "closed"
        if self.holding_apple:
            return f"You are holding the apple. The fridge is {door}."
        return f"You are in the kitchen. An apple is on the table. The fridge is {door}."

    def execute(self, action: str) -> str:
        normalized = action.casefold()
        if "apple" in normalized and any(word in normalized for word in ("pick", "take", "grab")):
            if self.apple_location == "table":
                self.apple_location = "held"
                self.holding_apple = True
                return "You picked up the apple and are holding it."
        if any(word in normalized for word in ("open", "unlock")) and any(
            word in normalized for word in ("fridge", "refrigerator")
        ):
            self.fridge_open = True
            return "The fridge is open."
        if any(word in normalized for word in ("put", "place", "store")) and "apple" in normalized and any(
            word in normalized for word in ("fridge", "refrigerator")
        ):
            if not self.holding_apple:
                return "You are not holding the apple; nothing changed."
            if not self.fridge_open:
                return "The fridge is closed; nothing changed. You are still holding the apple."
            self.apple_location = "fridge"
            self.holding_apple = False
            return "You put the apple in the fridge. The task is complete."
        return self.observe() + f" The action had no effect, nothing changed: {action}"
