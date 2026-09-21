"""entity dataclasses for the redesigned DisasterSim."""

from .agent import Agent
from .casualty import Casualty, Severity
from .depot import Depot
from .area import Area

__all__ = ["Agent", "Casualty", "Severity", "Depot", "Area"]