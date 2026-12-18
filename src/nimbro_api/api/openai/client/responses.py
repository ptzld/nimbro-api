from nimbro_api.client import Client
from ..base.responses_base import ResponsesBase

default_settings = {
    'logger_name': "Responses",
    'logger_info_prompt': True,
    'logger_info_prompt_threshold': 500,
    'logger_info_prompt_cutoff': 0,
    'logger_info_response': True,
    'logger_debug_chunks': False,
    'endpoints': {
        'OpenAI': {
            'api_flavor': "openai",
            'api_url': "https://api.openai.com/v1/responses",
            'models_url': "https://api.openai.com/v1/models",
            'key_type': "environment",
            'key_value': "OPENAI_API_KEY"
        },
        'OpenRouter': {
            'api_flavor': "openrouter",
            'api_url': "https://openrouter.ai/api/v1/responses",
            'models_url': "https://openrouter.ai/api/v1/models",
            'key_type': "environment",
            'key_value': "OPENROUTER_API_KEY"
        },
        'vLLM': {
            'api_flavor': "vllm",
            'api_url': "http://localhost:8000/v1/responses",
            'models_url': "http://localhost:8000/v1/models",
            'key_type': "environment",
            'key_value': "VLLM_API_KEY"
        }
    },
    'endpoint': "OpenAI",
    'model': "gpt-6-luna",
    'validate_model': 3600,
    'service_tier': None,
    'instructions': None,
    'temperature': None,
    'top_p': None,
    'max_tokens': 10000,
    'presence_penalty': None,
    'frequency_penalty': None,
    'top_k': None,
    'stop': None,
    'reasoning_effort': "",
    'reasoning_summary': None,
    'send_reasoning': True,
    'verbosity': None,
    'truncation': "disabled",
    'include': ["reasoning.encrypted_content"],
    'download_image': False,
    'download_audio': True,
    'download_video': False,
    'download_file': True,
    'stream': False,
    'parallel_tool_calls': True,
    'max_tool_calls': None,
    'timeout_connect': 10.0,
    'timeout_read': 20.0,
    'timeout_chunk_first': 10.0,
    'timeout_chunk_next': 5.0,
    'timeout_response': 30.0
}

class Responses(Client):
    """
    This is an implementation of OpenAI's v1 Responses API (https://developers.openai.com/api/reference/resources/responses/methods/create),
    with support for OpenAI, OpenRouter, vLLM, and compatible Open Responses servers. It supports local context
    management and compaction, multimodal input, tools, reasoning, structured output, streaming, and logging.
    """

    def __init__(self, settings=None, **kwargs):
        """
        Create a client implementing OpenAI's v1 Responses API (https://developers.openai.com/api/reference/resources/responses/methods/create).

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
        super().__init__(client_base=ResponsesBase, settings=settings, default_settings=default_settings, **kwargs)

    def get_settings(self, name=None):
        """
        Obtain all settings or a specific one.

        Args:
            name (str | None, optional):
                If provided, the one setting with this name is returned directly.
                Use `None` to return all settings as a dictionary. Defaults to `None`.

        Settings:
            logger_info_prompt (bool | int):
                Logger behavior regarding an INFO log with each call of `prompt()`:
                - Use `False` to deactivate this log.
                - Use `True` to log general info and all items in context.
                - Use `0` to log general info without any context items.
                - Use a positive `int` to restrict the number of context items shown ending with the last.
                - Use a negative `int` to restrict the number of context items shown starting with the first.
                Context-only calls with 'response_type' set to "none" do not emit this prompt log.
            logger_info_prompt_threshold (int):
                Number of characters above which content is shortened in prompt logs. Must be positive.
                Text is shortened to this length, followed by an ellipsis.
                Media URLs/data and encrypted content use 'logger_info_prompt_cutoff' instead.
            logger_info_prompt_cutoff (int):
                Number of characters shown for media URLs/data and encrypted content exceeding 'logger_info_prompt_threshold',
                followed by an ellipsis. Must be non-negative.
                Use `0` to show only an ellipsis. Does not affect text content.
            logger_info_response (bool):
                Emit an INFO log showing the contents of each received assistant response.
            logger_debug_chunks (bool):
                Emit DEBUG logs showing each decoded response chunk when streaming, or the decoded response otherwise.
            endpoints (dict):
                Endpoint definitions mapping names (`str`) to endpoints/providers (`dict`) of the targeted API.
                - The mapping must contain at least one endpoint and all names must contain a non-whitespace character.
                - Each endpoint must be a dictionary (`dict`), with the required keys 'api_flavor',
                  'api_url', 'key_type', and 'key_value', and the optional key 'models_url'.
                - The value of 'api_flavor' must be "openai", "openrouter", "vllm", or "openresponses".
                - The value of 'key_type' must be either "environment" or "plain".
                - All values must be non-empty strings (`str`), except 'key_value', which may be empty.
                - Use 'key_type'="plain" and 'key_value'="" for an unauthenticated server.
            endpoint (str | dict):
                Name of the defined endpoint to be used from the list of keys in setting 'endpoints'.
                Pass an endpoint definition (`dict`) with the additional key 'name' (a string containing a non-whitespace character) to automatically add/update the setting 'endpoints' and select it.
                Use "OpenRouter" with a provider model ID such as "openai/gpt-6-luna", or "vLLM" with the served model ID.
                The bundled definitions use "OPENROUTER_API_KEY" and "VLLM_API_KEY", respectively.
                For a server implementing the Open Responses specification (https://www.openresponses.org/reference),
                supply its own endpoint definition with 'api_flavor' set to "openresponses".
            model (str):
                Name of the model used (see `get_models()`).
            validate_model (float | int | bool):
                Numeric cache ages must be non-negative. Use `0` to force a fresh check.
                Checks are skipped when the selected endpoint has no 'models_url' or 'response_type' is "none".
                Validate the set 'model' is available with the Models API of the set 'endpoint' when using `prompt()`:
                - Use `float` or `int` to set the time in seconds permitted for cached responses to be reused before requesting a new one.
                - Use `True` to force validation, or `False` to deactivate it.
            service_tier (str | None):
                Choose a service preference:
                - `None`: Keep the endpoint's defaults without sending a service preference.
                - "price": Prefer lower cost.
                - "latency": Prefer a faster initial response.
                - "throughput": Prefer faster token generation.
                Support depends on the provider, model, and account. vLLM ignores this setting.
                Speed preferences opt into premium tiers where available and may cost more.
                The distinction between "latency" and "throughput" applies only to OpenRouter.
                For `compact()`, only the "openai" flavor forwards a service preference.
            instructions (str | None):
                System or developer instructions sent separately from the context on generation and compaction requests.
                Use `None` to omit the parameter or "" to send empty instructions.
            temperature (float | int | None):
                Model temperature parameter (from 0.0 to 2.0 inclusive). Use `None` to omit the parameter.
            top_p (float | int | None):
                Model top_p parameter (from 0.0 to 1.0 inclusive). Use `None` to omit the parameter.
            max_tokens (int):
                Maximum number of tokens generated per assistant response. Must be positive.
                Includes reasoning tokens and is sent as 'max_output_tokens'.
            presence_penalty (float | int | None):
                Model presence penalty (from -2.0 to +2.0 inclusive). Use `None` to omit the parameter.
                Not sent for the "openai" flavor.
            frequency_penalty (float | int | None):
                Model frequency penalty (from -2.0 to +2.0 inclusive). Use `None` to omit the parameter.
                Not sent for the "openai" flavor.
            top_k (int | None):
                Sampling candidate limit. Use a positive integer to limit, `0` to disable, or `None` to omit.
                Forwarded only for the "openrouter" and "vllm" flavors.
            stop (str | list[str] | None):
                One stop sequence or a list of up to four nonempty sequences.
                Only the "openrouter" and "vllm" flavors accept values other than `None`.
                Use `None` to omit the field or `[]` to send an empty list.
            reasoning_effort (str):
                Model reasoning effort in ["", "none", "minimal", "low", "medium", "high", "xhigh", "max"].
                Use an empty string to not pass this parameter explicitly and let the API choose a default instead.
            reasoning_summary (str | None):
                Request a readable reasoning summary: "auto", "concise", or "detailed". Use `None` to omit the preference.
                Not sent for the "vllm" flavor.
            send_reasoning (bool):
                Send reasoning items from context on generation and compaction requests.
                Use `False` to omit them from requests without removing them from context.
                For OpenAI, convert reasoning items that specify a 'format' to readable summaries, omitting them if no readable text is available.
                For OpenRouter, mark encrypted reasoning received from OpenAI in the current context as OpenAI format.
            verbosity (str | None):
                Output detail level: "low", "medium", or "high". Use `None` to omit the preference.
                Not sent for the "vllm" flavor.
            truncation (str):
                Use "auto" to permit server-side context truncation or "disabled" to fail on oversized input.
            include (list[str] | None):
                Extra output fields requested during generation. Accepted values:
                - "reasoning.encrypted_content": Encrypted reasoning state for subsequent requests (all flavors).
                - "file_search_call.results": Retrieved passages and metadata (OpenAI, OpenRouter, vLLM).
                - "code_interpreter_call.outputs": Provider-run code outputs such as logs and images (OpenAI, OpenRouter, vLLM).
                - "web_search_call.results": Web-search result details (OpenAI, OpenRouter).
                - "web_search_call.action.sources": Sources consulted during web search (OpenAI, OpenRouter).
                - "output.encrypted_content": Provider-specific encrypted output (OpenRouter).
                Use `None` to omit the field or `[]` to request no extra fields. The client filters unsupported
                fields from the request without changing the setting. Availability also depends on the model and server.
            download_image (bool):
                Download image URLs in items supplied to `set_context()`, `prompt()`, or `compact()`.
            download_audio (bool):
                Download audio URLs in items supplied to `set_context()`, `prompt()`, or `compact()`.
            download_video (bool):
                Download video URLs in items supplied to `set_context()`, `prompt()`, or `compact()`.
            download_file (bool):
                Download file URLs in items supplied to `set_context()`, `prompt()`, or `compact()`.
            stream (bool):
                Stream responses.
                Event obfuscation padding is disabled for the "openai" and "openresponses" flavors.
            parallel_tool_calls (bool):
                Allow parallel tool calls in one response.
            max_tool_calls (int | None):
                Maximum number of completed application tool calls permitted in a single assistant response.
                Must be positive when provided as an integer (`int`). Use `None` to put no restriction.
            timeout_connect (float | int | None):
                Time in seconds waited for connecting to the 'endpoint', or `None` to wait indefinitely.
                Numeric values must be positive and finite.
            timeout_read (float | int | None):
                Time in seconds waited for receiving a response from the 'endpoint', or `None` to wait indefinitely.
                Numeric values must be positive and finite.
            timeout_chunk_first (float | int | None):
                Time in seconds waited until the first response chunk is received when using 'stream', or `None` to wait indefinitely.
                Numeric values must be positive and finite.
            timeout_chunk_next (float | int | None):
                Time in seconds waited until the next response chunk is received when using 'stream', or `None` to wait indefinitely.
                Numeric values must be positive and finite.
            timeout_response (float | int | None):
                Time in seconds waited until the complete response is received, or `None` to wait indefinitely.
                Numeric values must be positive and finite.
                Starts with each generation or compaction request, after media preparation and any model validation.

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

    def prompt(self, text=None, reset_context=False, response_type="auto", **kwargs):
        """
        Request an assistant response.

        Args:
            text (str | dict | list[str | dict] | None, optional):
                Content added to the context window:
                - Use `str` to automatically format a context item as either user text or a tool response,
                  depending on whether a function or custom tool response is awaited (see `get_awaited_tools()`).
                  Other application tool results and approval decisions require dictionaries.
                - Use `dict` to pass a native Responses input or output item directly (see `set_context()`).
                - Use `list` to pass multiple items as `str` (auto-formatted) or `dict`.
                - Use `None` to not add anything to the context. Defaults to `None`.
            reset_context (bool, optional):
                Reset the context window before adding 'text' to it. Defaults to `False`.
            response_type (str | dict, optional):
                Determine if and which type of assistant response is being triggered:
                - "none": Apply 'text' and 'reset_context' without triggering an assistant response.
                  Supply at least one item or set 'reset_context' to `True`.
                - "auto": Allow ordinary text and calls to any configured tool.
                - "text": Request plain text without tool calls.
                - "json": Request JSON without tool calls and decode it to a Python object in the 'text' response.
                  If decoding a completed response fails, try to extract a single JSON object or array from the text.
                - "always": Request at least one call to a configured tool.
                - Tool identifier: Request a call to the selected configured tool.
                Defaults to "auto".

                Only top-level function and custom tools can be selected by 'name'. Other tools use their configured 'type',
                such as "web_search" or "code_interpreter". MCP tools use "mcp/<server_label>" to select a
                configured MCP server, or "mcp/<server_label>/<tool_name>" to select a tool on that server.
                Identifiers must resolve unambiguously. Reserved string values cannot be used as tool identifiers.

                Use a `dict` with exactly one of 'tools' and 'schema' and only the corresponding optional keys:
                - tools (list[str]): Nonempty list of tool identifiers to allow.
                  Optional 'mode' defaults to "auto", which also allows text. Use "required" to request at least one call.
                - schema (dict): JSON Schema for the 'text' response. Disables tool calls.
                  Optional keys are 'name' (`str`, defaults to "response"), 'strict' (`bool`, defaults to `True`),
                  and 'description' (`str`). 'name' must contain a non-whitespace character. For OpenAI, use 1 to 64
                  ASCII letters, digits, underscores, or hyphens. The client decodes the JSON without validating it against the schema.
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str, dict | None]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.
                - dict | None: A dictionary containing the assistant response, or `None` if not successful
                    or if 'response_type' is "none". The dictionary contains:
                    - text (object): Concatenated output text (`str`) or the decoded JSON value in JSON/schema mode.
                      In JSON/schema mode, use final-answer messages if present and otherwise exclude commentary.
                      If incomplete JSON output cannot be decoded, this is `None` and the original output remains in 'response'.
                    - refusal (str): Always "" in a successful result. Refusals are reported as failures.
                    - reasoning (list[dict]): Native reasoning items.
                    - tools (list[dict]): Complete, unanswered application tool calls from this response.
                      Function calls have decoded 'arguments' (`dict`); the native response and context retain
                      the original JSON strings. Other call fields, including custom tool 'input', are unchanged.
                    - usage (dict): Normalized provider token counts and timing for the successful API request.
                      - 'tokens_input': Total input tokens, including media and cached input.
                      - 'tokens_input_cached': Cached subset of input tokens.
                      - 'tokens_input_uncached': Input minus cached tokens, assuming zero cached tokens when cache usage is unavailable.
                      - 'tokens_output': Total output tokens, including reasoning and media.
                      - 'tokens_output_reasoning': Reasoning subset of output tokens.
                      - 'tokens_total': Reported total tokens.
                      Each token field is a non-negative integer (`int`) or `None` when unavailable; reported zeros are preserved.
                      Missing or null optional cached/reasoning details remain `None` without warnings.
                      Missing primary counts or invalid reported counts emit warnings and remain `None`; processing continues.
                      Subsets must not be added to the totals again. Counts describe the provider request.
                      Timing covers the request from its start through receipt, decoding, and any chunk logging:
                      - 'stamp_start' and 'stamp_stop': UTC ISO 8601 strings.
                      - 'duration': Elapsed seconds as a `float`.
                    - logs (list[str]): Local processing notes and warnings, ending with the generation summary.
                    - response (dict): The complete native provider response, including original usage.

        Notes:
            - Generation sends local context with server-side response storage disabled. On success, new input and output
              items are added to context, including incomplete output. Failures leave context unchanged.
            - Switching models or endpoints does not clear history. Reset explicitly if needed.
            - Generation requires nonempty outgoing context after reasoning adaptation, or nonempty 'instructions'.
              In "auto" mode a reasoning-only response can succeed with empty 'text'. An explicit text or tool
              request requires the corresponding output on completion, but an incomplete response may lack it.
            - The provider runs hosted tools. The caller runs application tools and supplies their results
              (see `set_context()` for output items). Supply all synchronous results before generating again.
              Calls with 'async' set to `True` remain pending but do not block generation (see `get_awaited_tools()`).
            - Tool selection and JSON Schema support depend on the endpoint and model.
              Function arguments must decode to a JSON object. Validation against the tool schema requires
              `jsonschema` with offline reference support and does not fetch external references.
            - Refusals follow the retry policy.
        """
        return self._base.wrap(1, self._base.prompt, text, reset_context, response_type, **kwargs)

    def interrupt(self, wait_timeout=0):
        """
        Request interruption of an ongoing response or compaction.

        Args:
            wait_timeout (float | int, optional):
                Maximum time in seconds to wait for the active operation to finish. Must be non-negative and
                no greater than `threading.TIMEOUT_MAX`. Use `0` to return immediately. Defaults to `0`.

        Returns:
            tuple[bool, str]: A tuple containing:
                - bool: `True` if the interruption request was accepted or no operation needed interruption,
                    and any requested wait finished. `False` if the wait timed out or the argument was invalid.
                - str: A descriptive message about the operation result.

        Notes:
            - An interrupted operation fails without updating context, retrying, or logging an error. The wait can include finalization and settings restoration.
            - A timed-out wait does not withdraw the cancellation request. In-progress model discovery or media downloads are not cancelled.
        """
        return self._base.interrupt(wait_timeout)

    def get_context(self, **kwargs):
        """
        Obtain the context window.

        Args:
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str, list[dict] | None]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.
                - list[dict] | None: A list of all native input and output items in the context window, or `None` if not successful.

        Notes:
            - The `context` response (or a subset of it) can be fed directly to `set_context(messages=context)`.
        """
        return self._base.wrap(1, self._base.get_context, **kwargs)

    def set_context(self, mode="reset", messages=None, index=0, reverse_indexing=True, **kwargs):
        """
        Configure the context window.

        Args:
            mode (str, optional):
                Determines how the context is edited:
                - "reset": Clear the entire context and replace it with 'messages', if provided.
                - "insert": Insert 'messages' at the specified boundary. Use `index=0` with `reverse_indexing=True` to append.
                - "replace": Replace items starting at 'index'; append supplied items that extend beyond the old context.
                - "remove": Remove the item at 'index' without supplying any new items.
                Defaults to "reset".
            messages (list[dict] | dict | None, optional):
                New native Responses input or output items added to context according to 'mode'.
                A `dict` supplies one item. Use `None` or `[]` for no items; insert and replace require at least one.
                Defaults to `None`.
            index (int, optional):
                Must be an integer. Ignored for "reset"; otherwise, a non-negative item position for
                "replace" or "remove", or a non-negative boundary position for "insert". Defaults to `0`.
            reverse_indexing (bool, optional):
                Count from the end. Index `0` appends on insert and selects the last item on replace or remove.
                Use `False` to count from the start. Defaults to `True`.
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.

        Notes:
            - Failed edits leave context unchanged.
            - System message: `{'role': "system", 'content': "You are a helpful assistant."}`.
              Use "developer" for a developer message.
            - User text: `{'role': "user", 'content': [{'type': "input_text", 'text': "Tell me a fun fact!"}]}`.
            - Image part: `{'type': "input_image", 'image_url': "photo.jpg"}`. Use 'image_url' for a URL, path,
              raw bytes, or Base64 (including a data URL), or use 'file_id' for an uploaded image.
              Synthesized data URLs are labeled "image/jpeg" without conversion. For other image types,
              supply a data URL with the correct media type. Image objects are not accepted.
            - Audio part: `{'type': "input_audio", 'input_audio': {'data': "speech.wav", 'format': "wav"}}`.
              Supply 'format' and use 'data' for a URL, path, raw bytes, or Base64. No audio transcoding is performed.
            - Video part: `{'type': "input_video", 'video_url': "clip.mp4"}`. Use 'video_url' for a URL, data URL,
              path, raw bytes, or bare Base64. Synthesized data URLs are labeled "video/mp4" without
              conversion. For other video types, supply a data URL with the correct media type.
            - File part: `{'type': "input_file", 'file_data': "document.pdf"}`. Use 'file_data' for a path,
              Base64 data URL, bare Base64, or bytes. Supply 'filename' for bytes or bare Base64;
              paths provide it by default.
              Use 'file_url' for a remote file or 'file_id' for an uploaded file.
            - Media availability and support for forwarded URLs depend on the provider and model.
              See the download settings in `get_settings()`.
            - Assistant text response: `{'type': "message", 'role': "assistant", 'content': [{'type': "output_text", 'text': "How can I help you?"}]}`.
            - Assistant tool call: `{'type': "function_call", 'call_id': "call_1", 'name': "get_weather", 'arguments': "{}"}`.
              Function arguments remain JSON strings.
            - Tool response: `{'type': "function_call_output", 'call_id': "call_1", 'output': "It is rainbows and unicorns!"}`.
              After executing the call, pass a matching result to `prompt()`.
              Programmatic function outputs without 'call_id' resolve a pending call only when 'name', 'namespace',
              and 'caller' match exactly one call.
            - Client-executed tool search output: `{'type': "tool_search_output", 'execution': "client",
              'call_id': "call_2", 'status': "completed", 'tools': []}`. Use the search call's 'call_id' and
              supply the matching native tool definitions in 'tools', or `[]` if none match.
            - Reasoning item: `{'type': "reasoning", 'summary': [{'type': "summary_text", 'text': "Compared both options."}]}`.
              Reuse native reasoning items as returned by `prompt()`.
            - See `compact()` for adopting compacted history.
            - Official item specifications: https://developers.openai.com/api/reference/resources/responses/methods/create
        """
        return self._base.wrap(0, self._base.set_context, mode, messages, index, reverse_indexing, **kwargs)

    def get_tools(self, **kwargs):
        """
        Obtain all tool definitions.

        Args:
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str, list[dict] | None]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.
                - list[dict] | None: A list of all tool definitions as passed to `set_tools()`, or `None` if not successful.

        Notes:
            - The `tools` response (or a subset of it) can be fed directly to `set_tools(tools=tools)`.
        """
        return self._base.wrap(1, self._base.get_tools, **kwargs)

    def set_tools(self, tools=None, **kwargs):
        """
        Configure all tool definitions.

        Args:
            tools (list[dict] | dict | None, optional):
                A list of native Responses tool definitions, where each one is a `dict` containing a nonblank 'type' (`str`).
                A "namespace" definition requires a nonblank 'name' (`str`), a 'description' (`str`), and a 'tools' (`list`)
                containing only "function" or "custom" definitions.
                Function and custom tools require a nonblank 'name' (`str`) unique within their namespace or at the top level.
                They accept 'description' (`str` or `None`); functions also accept 'parameters' (`dict` or `None`) and 'strict' (`bool` or `None`).
                If `jsonschema` is installed, supplied function parameter schemas are also checked locally.
                An "mcp" definition requires a nonblank 'server_label' (`str`).
                Function, custom, and MCP definitions accept an optional 'defer_loading' (`bool`).
                Passing a `dict` is interpreted as passing a `list` with a single item.
                Passing `None` is interpreted as passing an empty `list`. Defaults to `None`.
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.

        Notes:
            - Official tool specifications: https://developers.openai.com/api/docs/guides/tools
            - Example:
            {
                'type': "function",
                'name': "get_weather",
                'description': "Get the current weather at the user's location.",
                'parameters': {
                    'type': "object",
                    'properties': {},
                    'additionalProperties': False
                },
                'strict': True
            }
        """
        return self._base.wrap(0, self._base.set_tools, tools, **kwargs)

    def get_awaited_tools(self, **kwargs):
        """
        Obtain the IDs of all unanswered application tool calls in the context window.

        Args:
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
                - list[str] | None: A list of completed application tool calls' 'call_id' values in context order,
                    or `None` if not successful. Only calls without a matching terminal result are included.
                    Includes asynchronous calls, client-executed tool search, and local shell calls. Returns `[]` if none are pending.
        """
        return self._base.wrap(1, self._base.get_awaited_tools, **kwargs)

    def compact(self, input_items, **kwargs):
        """
        Return a compacted context without changing this client's context.

        Args:
            input_items (str | list[dict]):
                Text or native items to compact. See `set_context()` for the item format and media conversion.
            **kwargs:
                All settings (see `get_settings()`) can also be configured via keyword arguments from here.
                Additionally, special keyword arguments can be passed to `wrap()`:
                    persist (bool):
                        If `True`, settings applied via keyword arguments are not reverted after termination. Defaults to `False`.
                    mute (bool):
                        If `True`, all logs emitted by this function are muted. Defaults to `False`.

        Returns:
            tuple[bool, str, dict | None]: A tuple containing:
                - bool: `True` if the operation succeeded, `False` otherwise.
                - str: A descriptive message about the operation result.
                - dict | None: Compaction response dictionary including compacted 'output', or `None` if not successful.

        Notes:
            - Supported by OpenAI and compatible Open Responses servers.
            - Adopt the returned 'output' explicitly with `set_context(messages=result['output'])` when desired.
            - Official compaction reference: https://developers.openai.com/api/reference/resources/responses/methods/compact
        """
        return self._base.wrap(1, self._base.compact, input_items, **kwargs)
