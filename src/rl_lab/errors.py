"""Typed errors for the Reinforcement Learning Lab."""


class RLLabError(Exception):
    """Base error for every subsystem in this package."""


class ValidationError(RLLabError, ValueError):
    """Raised when a configuration value fails validation."""


class EnvironmentError(RLLabError):
    """Raised for invalid environment use (bad action, stepping after done)."""


class AgentError(RLLabError):
    """Raised for invalid agent use."""


class RegistryError(RLLabError, KeyError):
    """Raised when a registry lookup fails or a duplicate is registered."""


class PersistenceError(RLLabError):
    """Raised when saving or loading experiment data fails."""
