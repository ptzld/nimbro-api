from .client_base import ClientBase
from ..utility.misc import UnrecoverableError, assert_type_value, assert_log

client_default_settings = {
    'logger_severity': None,
    'logger_name': "Client",
    'logger_wrap_cutoff': None,
    'logger_wrap_failure_prefix': True,
    'logger_temporary_settings_debug': False,
    'retry': 2
}

class Client:
    """
    This class serves as a container for all user-exposed API implementations
    of nimbro_api, providing common design principles and standardization.

    To be used in conjunction with `nimbro_api.client.ClientBase`.
    """

    def __init__(self, client_base, *, settings=None, default_settings=None, **kwargs):
        """
        Initialize the Client and its underlying implementation.

        Args:
            client_base (type):
                The class providing the API implementation. Must be a subclass of `ClientBase`.
            settings (dict | None, optional):
                Settings initializing the object. Settings not contained are initialized to their default values.
                See the documentation of `get_settings()` for a comprehensive list of all available settings.
                Nested settings can be specified using dot-separated keys (e.g., "a.b.c" is equivalent to {"a": {"b": {"c": ...}}}).
                Use `None` to initialize with default settings. Defaults to `None`.
            default_settings (dict | None, optional):
                Client-specific additions and overrides to 'client_default_settings'.
                Use `None` to inherit all shared defaults. Defaults to `None`.
            **kwargs:
                All settings (see `get_settings()`) can also be initialized via keyword arguments.
                When doing so, 'settings' must be `None` or an empty `dict`.

        Raises:
            UnrecoverableError: If input arguments are invalid or initialization fails.
        """
        try:
            assert_type_value(obj=client_base, type_or_value=type, name="argument 'client_base'")
            assert_log(expression=issubclass(client_base, ClientBase), message="Expected value of argument 'client_base' to be a subclass of 'ClientBase'.")
            assert_type_value(obj=default_settings, type_or_value=[dict, None], name="argument 'default_settings'")
            defaults = {} if default_settings is None else default_settings.copy()
            for name, value in client_default_settings.items():
                defaults.setdefault(name, value)
            self._base = client_base(settings=settings, default_settings=defaults, **kwargs)
            self._base._finish_initialization(self)
        except UnrecoverableError:
            raise
        except Exception as exc:
            raise UnrecoverableError(f"Failed to initialize '{type(self).__name__}': {exc}") from exc

    def get_settings(self, name=None):
        """
        Retrieve all current settings or a specific one.

        Args:
            name (str | None, optional):
                If provided, the one setting with this name is returned directly.
                Use `None` to return all settings as a dictionary. Defaults to `None`.

        Settings:
            logger_severity (str | int | None):
                Logger severity for this client: "off" (`0`), "debug" (`10`), "info" (`20`),
                "warn" (`30`), "error" (`40`), or "fatal" (`50`). Use `None` to adopt the process-wide severity.
            logger_name (str | None):
                Logger name shown in each log for identifying this object.
            logger_wrap_cutoff (int | None):
                Maximum visible message body length in wrapper result and retry logs, excluding prefixes. Longer bodies end with "...".
                Use `0` to suppress result logs and retain only retry prefixes. Use `None` to apply no restriction.
            logger_wrap_failure_prefix (bool):
                Include function and attempt information before ordinary failure messages logged by the wrapper.
                Use `False` to log only the operation message.
            logger_temporary_settings_debug (bool):
                Log temporary setting changes and their reversions at DEBUG instead of INFO.
                Explicit setting changes are unaffected.
            retry (bool | int):
                Defines retry behavior in failure cases, if the cause is eligible for retry:
                - If `True`, retries indefinitely. If `False` or `0`, failure is returned immediately.
                - Use a positive integer (`int`) to permit a specific number of additional retry attempts.

        Raises:
            UnrecoverableError: If 'name' is provided and does not refer to an existing setting.

        Returns:
            object: A deep copy of the current settings (`dict`) or a single setting when providing 'name'.

        Notes:
            - See 'client_default_settings' for shared defaults. Subclasses document new settings and changed behavior.
            - For clients with endpoint settings, a full settings snapshot consolidates the selected endpoint into 'endpoint', including its 'name', and omits 'endpoints'.
        """
        return self._base.get_settings(name)

    def set_settings(self, settings=None, **kwargs):
        """
        Configure all settings or a subset of them.

        Args:
            settings (dict | None, optional):
                New settings to apply. Settings not contained are kept.
                See the documentation of `get_settings()` for a comprehensive list of all available settings.
                Nested settings can be specified using dot-separated keys (e.g., "a.b.c" is equivalent to {"a": {"b": {"c": ...}}}).
                Use `None` to reset all settings to their initial values. Defaults to `None`.
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments.
                When doing so, 'settings' must be `None` or an empty `dict`.

        Returns:
            tuple[bool, str]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.

        Notes:
            - Overwrite this function in the class inheriting from `Client` to expose all public functions directly.
        """
        return self._base.wrap(0, self._base.set_settings, settings, **kwargs)

    # def example_function(self, number, **kwargs):
    #     """
    #     This API inverts a non-negative number.

    #     Args:
    #         number (int):
    #             A non-negative number sent to the API.
    #         **kwargs:
    #             All settings (see `get_settings()`) can also be configured via keyword arguments from here.
    #             Additionally, special keyword arguments can be passed to `wrap()`:
    #                 persist (bool):
    #                     If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
    #                 mute (bool):
    #                     If `True`, all logs emitted by this function are muted. Defaults to `False`.

    #     Raises:
    #         UnrecoverableError: If input arguments are invalid.

    #     Returns:
    #         tuple[bool, str, dict | str | None]: A tuple containing:
    #             - bool: `True` if the operation succeeded, `False` otherwise.
    #             - str: A descriptive message about the operation result.
    #             - str | None: The inverted number, or `None` if not successful.
    #
    #     Notes:
    #         - This serves as an example function for the class inheriting from `Client`.
    #         - It exposes, documents and wraps it's actual implementation within `self._base`.
    #         - The return format of `self._base.example_function` must be success[bool], message[str], payload_a[any], payload_b[any], ...
    #         - The first positional argument of `wrap()` must specify the number of payload results returned by `self._base.example_function`.
    #     """
    #     return self._base.wrap(1, self._base.example_function, number, **kwargs)
