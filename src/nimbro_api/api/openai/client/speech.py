import os

from nimbro_api.client import Client
from nimbro_api.utility.io import get_cache_location
from ..base.speech_base import SpeechBase

default_settings = {
    'logger_name': "Speech",
    'endpoints': {
        'OpenAI': {
            'api_url': "https://api.openai.com/v1/audio/speech",
            'models_url': "https://api.openai.com/v1/models",
            'key_type': "environment",
            'key_value': "OPENAI_API_KEY"
        },
        'OpenRouter': {
            'api_url': "https://openrouter.ai/api/v1/audio/speech",
            'models_url': "https://openrouter.ai/api/v1/models?output_modalities=speech",
            'key_type': "environment",
            'key_value': "OPENROUTER_API_KEY"
        },
        'Mistral': {
            'api_url': "https://api.mistral.ai/v1/audio/speech",
            'models_url': "https://api.mistral.ai/v1/models",
            'key_type': "environment",
            'key_value': "MISTRAL_API_KEY"
        },
        'Groq': {
            'api_url': "https://api.groq.com/openai/v1/audio/speech",
            'models_url': "https://api.groq.com/openai/v1/models",
            'key_type': "environment",
            'key_value': "GROQ_API_KEY"
        },
        'AIS': {
            'api_url': "https://api-code.ais.uni-bonn.de/v1/audio/speech",
            'models_url': "https://api-code.ais.uni-bonn.de/v1/models",
            'key_type': "environment",
            'key_value': "AIS_API_KEY"
        },
        'vLLM': {
            'api_url': "http://localhost:8000/v1/audio/speech",
            'models_url': "http://localhost:8000/v1/models",
            'key_type': "environment",
            'key_value': "VLLM_API_KEY"
        }
    },
    'endpoint': "OpenRouter",
    'model': "google/gemini-3.8-flash-lite-tts",
    'validate_model': 3600,
    # 'voice_presets': os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "voice_presets.json"),
    'voice_presets': None,
    'voice': "Kore",
    'instructions': "",
    'speed': 1.0,
    'response_format': "wav",
    'return_path': True,
    'return_encoding': "base64",
    'cache_folder': os.path.join(get_cache_location(), "speech"),
    'cache_file': "cache_speech.json",
    'cache_read': 30.0,
    'cache_write': True,
    'timeout_connect': 2.0,
    'timeout_read': 5.0
}

class Speech(Client):
    """
    This is an implementation of OpenAI's v1 Speech API (https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create),
    with sensible default settings and behaviors throughout, extensive capabilities for configuring endpoints and models,
    managing connections, converting audio encodings, caching responses, and logging.
    """

    def __init__(self, settings=None, **kwargs):
        """
        Create a client implementing OpenAI's v1 Speech API (https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create).

        Args:
            settings (dict | None, optional):
                Settings initializing the object. Settings not contained are initialized to their default values.
                See the documentation of `get_settings()` for a comprehensive list of all available settings.
                Nested settings can be specified using dot-separated keys (e.g., "a.b.c" is equivalent to {"a": {"b": {"c": ...}}}).
                Use `None` to initialize with default settings. Defaults to `None`.
            **kwargs:
                All settings (see `get_settings()`) can also be initialized via keyword arguments.
                When doing so, 'settings' must be `None` or an empty `dict`.

        Raises:
            UnrecoverableError: If initialization fails, including invalid settings.
        """
        super().__init__(client_base=SpeechBase, settings=settings, default_settings=default_settings, **kwargs)

    def get_settings(self, name=None):
        """
        Obtain all settings or a specific one.

        Args:
            name (str | None, optional):
                If provided, the one setting with this name is returned directly.
                Use `None` to return all settings as a dictionary. Defaults to `None`.

        Settings:
            endpoints (dict):
                Endpoint definitions mapping names (`str`) to endpoints/providers (`dict`) of the targeted API.
                - The mapping must contain at least one endpoint and all names must contain a non-whitespace character.
                - Each endpoint must be a dictionary (`dict`), with the required keys 'api_url',
                  'key_type', and 'key_value', and the optional key 'models_url'.
                - The value of 'key_type' must be either "environment" or "plain".
                - All values must be non-empty strings (`str`), except 'key_value', which may be empty.
                - Use 'key_type'="plain" and 'key_value'="" for an unauthenticated server.
            endpoint (str | dict):
                Name of the defined endpoint to be used from the list of keys in setting 'endpoints'.
                Pass an endpoint definition (`dict`) with the additional key 'name' (a string containing a non-whitespace character) to automatically add/update the setting 'endpoints' and select it.
            model (str):
                Name of the model used (see `get_models()`).
            validate_model (float | int | bool):
                Numeric cache ages must be non-negative. Use `0` to force a fresh check.
                Checks are skipped when the selected endpoint has no 'models_url' or the requested speech is cached.
                Validate the set 'model' is available with the Models API of the set 'endpoint' when using `get_speech()`:
                - Use `float` or `int` to set the time in seconds permitted for cached responses to be reused before requesting a new one.
                - Use `True` to force validation, or `False` to deactivate it.
            voice_presets (str | None):
                Path of a file containing voice presets. Use "" for the bundled OpenAI presets, or `None` to disable preset lookup.
            voice (str):
                Voice used to generate speech. Use a supported voice directly or the name of a voice preset.
            instructions (str):
                Supply additional instructions to shape the tonality of the generated speech.
                Use an empty string (`str`) for no special instructions, or the name of a voice preset.
            speed (float | int):
                Speed of the generated speech in interval (from 0.25 to 4.0).
            response_format (str):
                Response format in ["wav", "mp3"]. Supported values depend on the set 'model'.
            return_path (bool):
                Return speech as file path (`str`) instead of returning the file directly according to 'return_encoding' (`str` or `bytes`).
            return_encoding (str):
                File encoding when not using 'return_path'. Use "bytes" for returning `bytes` or "base64" for a Base64 encoding (`str`).
            cache_folder (str | None):
                Folder path used to store all caching-related files. Use `None` or "" to select the default location.
            cache_file (str):
                File name used as cache-index.
            cache_read (bool | float | int):
                Numeric ages must be non-negative. Use `0` to read the cache-index from disk instead of reusing a process-wide cached copy.
                A cache hit returns before credential retrieval and model validation.
                Attempt to retrieve requested speech from either the process-wide cache, or from disk using 'cache_folder' and 'cache_file':
                - Use `float` or `int` to set the time in seconds permitted for responses
                  cached in the process-wide cache to be reused before attempting to read cache from disk.
                - Use `True` to force reading cache from disk, or `False` to deactivate reading cache in general.
            cache_write (bool):
                Cache generated speech to disk using 'cache_folder' and 'cache_file'.
            timeout_connect (float | int | None):
                Time in seconds waited for connecting to the 'endpoint', or `None` to wait indefinitely.
                Numeric values must be positive and finite.
            timeout_read (float | int | None):
                Time in seconds waited for receiving a response from the 'endpoint', or `None` to wait indefinitely.
                Numeric values must be positive and finite.

        Raises:
            UnrecoverableError: If 'name' is provided and does not refer to an existing setting.

        Returns:
            object: A deep copy of the current settings (`dict`) or a single setting when providing 'name'.

        Notes:
            - See `nimbro_api.Client.get_settings()` for inherited settings.
            - See the global dictionary 'default_settings' on top of this file for client-specific defaults.
            - A full settings snapshot consolidates the selected endpoint into 'endpoint', including its 'name', and omits 'endpoints'.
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
        """
        return self._base.wrap(0, self._base.set_settings, settings, **kwargs)

    def get_api_key(self, **kwargs):
        """
        Obtain the API key for the 'endpoint' currently set.

        Args:
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str, str | None]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.
                - str | None: The API key for the 'endpoint' currently set, or `None` if not successful.
        """
        return self._base.wrap(1, self._base.get_api_key, **kwargs)

    def get_models(self, age=0, **kwargs):
        """
        Request all available models from the Models API of the set 'endpoint'.

        Args:
            age (float | int | None, optional):
                Maximum cache age in seconds. Numeric values must be non-negative.
                Use `0` to force a request, a positive value to reuse sufficiently recent cached responses, or `None` to allow any cache age.
                A cache miss still requires a request. Defaults to `0`.
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str, list[str] | None]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.
                - list[str] | None: A list of all model names served by the current 'endpoint', or `None` if not successful.

        Notes:
            - Responses by the Models API are cached for the duration of this process:
              `nimbro_api.query_cache(category="models", identifier=settings['endpoint']['models_url'])`
        """
        return self._base.wrap(1, self._base.get_models, age, **kwargs)

    def get_speech(self, text, **kwargs):
        """
        Request a text-to-speech generation.

        Args:
            text (str):
                The text to generate speech for.
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str, str | bytes | None]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.
                - str | bytes | None: The audio-file formatted according to the settings 'response_format', 'return_path' and 'return_encoding', or `None` if not successful.
        """
        return self._base.wrap(1, self._base.get_speech, text, **kwargs)
