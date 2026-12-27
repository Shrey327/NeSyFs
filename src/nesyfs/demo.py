"""Scripted responses for the three-step Studio tutorial. No model calls."""
from nesyfs.models import ActionProposal, EntityNames, MemoryDelta, Prediction, Reflection


class TutorialPolicy:
    def extract_entities(self, text):
        return EntityNames(names=["apple", "fridge"])

    def extract_memory(self, action, observation, existing):
        state = observation.split("Current state: ")[-1].lower()
        changes = {}
        if "on the table" in state:
            changes["apple"] = "on table"
        if "you are holding the apple" in state or "are holding it" in state:
            changes["apple"] = "held"
        if "put the apple in" in state:
            changes["apple"] = "in fridge"
        if "fridge is closed" in state:
            changes["fridge"] = "closed"
        if "fridge is open" in state:
            changes["fridge"] = "open"
        return MemoryDelta(
            facts=[{"subject": name, "predicate": "is", "object": value} for name, value in changes.items()],
            superseded_fact_ids=[f.id for f in existing if f.subject in changes and changes[f.subject] != f.object],
        )

    def propose_action(self, task, observation, facts, feedback="", sampled=False):
        state = {fact.subject: fact.object for fact in facts}
        if state["apple"] == "on table":
            return ActionProposal(action="take apple", rationale="The apple must be in hand before storage.")
        if sampled and state["fridge"] == "closed":
            return ActionProposal(action="open fridge", rationale="Open the door before storing the apple.")
        return ActionProposal(action="put apple in fridge", rationale="The apple is in hand. Store it now.")

    def reflect(self, task, observation, action, facts):
        if action == "put apple in fridge" and any(f.object == "closed" for f in facts):
            return Reflection(aligned=False, feedback="The fridge is still closed. Open it first.")
        return Reflection(aligned=True)

    def predict(self, task, observation, action, facts):
        return Prediction(observation="The fridge is open." if action == "open fridge"
                          else "You put the apple in the fridge.", progress=True)
