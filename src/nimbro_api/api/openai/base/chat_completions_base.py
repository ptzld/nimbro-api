import os
import re
import sys
import copy
import json
import time
import uuid
import queue
import datetime
import threading
import importlib.util
import multiprocessing

from nimbro_api.client import ClientBase
from nimbro_api.utility.io import download_file, read_as_b64, encode_b64
from nimbro_api.utility.api import get_api_key, validate_endpoint, http_request, HttpRequestCancelled, _HttpRequestCancelEvent
from nimbro_api.utility.misc import UnrecoverableError, ClientInterrupt, assert_type_value, assert_keys, assert_log, escape, format_obj
from nimbro_api.utility.string import is_url, is_base64, extract_json
from ..utility import validate_connection, get_models

JSONSCHEMA_AVAILABLE = None
_JSONSCHEMA_LOCK = threading.Lock()
_JSONSCHEMA = None

def _reset_jsonschema_lock():
    global _JSONSCHEMA_LOCK
    _JSONSCHEMA_LOCK = threading.Lock()

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_jsonschema_lock)

def _load_jsonschema():
    global JSONSCHEMA_AVAILABLE, _JSONSCHEMA
    with _JSONSCHEMA_LOCK:
        if JSONSCHEMA_AVAILABLE is None:
            try:
                _JSONSCHEMA = importlib.import_module("jsonschema")
            except ImportError:
                JSONSCHEMA_AVAILABLE = False
            else:
                JSONSCHEMA_AVAILABLE = True

class CustomException(Exception):
    pass

class _CompletionMessages:
    """
    Delivers buffered completion messages without pipe serialization.
    """

    def __init__(self):
        self.messages = queue.SimpleQueue()
        self.closed = False

    def send(self, message):
        if self.closed:
            raise OSError("Completion receiver is closed.")
        self.messages.put(message)

    def poll(self):
        return not self.messages.empty()

    def recv(self):
        return self.messages.get_nowait()

    def close(self):
        self.closed = True
        while not self.messages.empty():
            self.messages.get_nowait()

class ChatCompletionsBase(ClientBase):

    def __init__(self, settings, default_settings, **kwargs):
        super().__init__(settings=settings, default_settings=default_settings, **kwargs)
        self.get_api_key = get_api_key.__get__(self)
        self.validate_connection = validate_connection.__get__(self)
        self.get_models = get_models.__get__(self)

        self.is_prompting = False
        self._completion_cancel = _HttpRequestCancelEvent()
        self._completion_interrupt_external = threading.Event()
        self._completion_finished = threading.Event()
        self._completion_finished.set()
        self.messages, self.tools = [], []

        self._logger.debug(f"Initialized '{type(self).__name__}' object.")
        self._initialized = True

    def set_settings(self, settings, mode="set"):
        settings = self._introduce_settings(settings=settings, mode=mode)

        # logger_info_prompt
        assert_type_value(obj=settings['logger_info_prompt'], type_or_value=[bool, int], name="setting 'logger_info_prompt'")

        # logger_info_prompt_threshold
        assert_type_value(obj=settings['logger_info_prompt_threshold'], type_or_value=int, name="setting 'logger_info_prompt_threshold'")
        assert_log(expression=settings['logger_info_prompt_threshold'] > 0, message=f"Expected setting 'logger_info_prompt_threshold' to be greater than zero but got '{settings['logger_info_prompt_threshold']}'.")

        # logger_info_prompt_cutoff
        assert_type_value(obj=settings['logger_info_prompt_cutoff'], type_or_value=int, name="setting 'logger_info_prompt_cutoff'")
        assert_log(expression=settings['logger_info_prompt_cutoff'] >= 0, message=f"Expected setting 'logger_info_prompt_cutoff' to be non-negative but got '{settings['logger_info_prompt_cutoff']}'.")

        # logger_info_completion
        assert_type_value(obj=settings['logger_info_completion'], type_or_value=bool, name="setting 'logger_info_completion'")

        # logger_debug_chunks
        assert_type_value(obj=settings['logger_debug_chunks'], type_or_value=bool, name="setting 'logger_debug_chunks'")

        valid_flavors = ["openai", "mistral", "openrouter", "vllm"]

        # endpoints
        assert_type_value(obj=settings['endpoints'], type_or_value=dict, name="setting 'endpoints'")
        assert_log(expression=len(settings['endpoints']) > 0, message="Expected setting 'endpoints' to define at least one endpoint.")
        for endpoint in settings['endpoints']:
            assert_type_value(obj=endpoint, type_or_value=str, name="endpoint name in setting 'endpoints'")
            assert_log(expression=len(endpoint.strip()) > 0, message=f"Expected a nonempty, non-whitespace endpoint name in setting 'endpoints' but got '{endpoint}'.")
            validate_endpoint(endpoint=settings['endpoints'][endpoint], flavors=valid_flavors, require_key=True, require_name=False, allow_models=True, setting_name=f"endpoint '{endpoint}' in setting 'endpoints'")

        # endpoint
        if isinstance(settings['endpoint'], dict):
            validate_endpoint(endpoint=settings['endpoint'], flavors=valid_flavors, require_key=True, require_name=True, allow_models=True, setting_name="endpoint provided through setting 'endpoint'")
            settings['endpoints'][settings['endpoint']['name']] = settings['endpoint']
            settings['endpoint'] = settings['endpoint']['name']
            del settings['endpoints'][settings['endpoint']]['name']
        else:
            assert_type_value(obj=settings['endpoint'], type_or_value=list(settings['endpoints'].keys()), name="setting 'endpoint'")

        # model
        assert_type_value(obj=settings['model'], type_or_value=str, name="setting 'model'")

        # validate_model
        assert_type_value(obj=settings['validate_model'], type_or_value=[float, int, bool], name="setting 'validate_model'")
        if isinstance(settings['validate_model'], (float, int)):
            assert_log(
                expression=settings['validate_model'] >= 0,
                message=f"Expected setting 'validate_model' provided as '{type(settings['validate_model']).__name__}' to be non-negative but got '{settings['validate_model']}'."
            )

        # service_tier
        assert_type_value(obj=settings['service_tier'], type_or_value=[None, "price", "latency", "throughput"], name="setting 'service_tier'")

        # choices
        assert_type_value(obj=settings['choices'], type_or_value=int, name="setting 'choices'")
        assert_log(
            expression=settings['choices'] >= 1,
            message=f"Expected setting 'choices' to be '1' or greater but got '{settings['choices']}'."
        )

        # temperature
        assert_type_value(obj=settings['temperature'], type_or_value=[float, int, None], name="setting 'temperature'")
        if settings['temperature'] is not None:
            assert_log(
                expression=0.0 <= settings['temperature'] <= 2.0,
                message=f"Expected setting 'temperature' to be between '0.0' and '2.0' (inclusive) but got '{settings['temperature']}'."
            )
            settings['temperature'] = float(settings['temperature'])

        # top_p
        assert_type_value(obj=settings['top_p'], type_or_value=[float, int, None], name="setting 'top_p'")
        if settings['top_p'] is not None:
            assert_log(
                expression=0.0 <= settings['top_p'] <= 1.0,
                message=f"Expected setting 'top_p' to be between '0.0' and '1.0' (inclusive) but got '{settings['top_p']}'."
            )
            settings['top_p'] = float(settings['top_p'])

        # max_tokens
        assert_type_value(obj=settings['max_tokens'], type_or_value=int, name="setting 'max_tokens'")
        assert_log(
            expression=settings['max_tokens'] > 0,
            message=f"Expected setting 'max_tokens' to be greater than zero but got '{settings['max_tokens']}'."
        )

        # presence_penalty
        assert_type_value(obj=settings['presence_penalty'], type_or_value=[float, int, None], name="setting 'presence_penalty'")
        if settings['presence_penalty'] is not None:
            assert_log(
                expression=-2.0 <= settings['presence_penalty'] <= 2.0,
                message=f"Expected setting 'presence_penalty' to be between '-2.0' and '+2.0' (inclusive) but got '{settings['presence_penalty']}'."
            )
            settings['presence_penalty'] = float(settings['presence_penalty'])

        # frequency_penalty
        assert_type_value(obj=settings['frequency_penalty'], type_or_value=[float, int, None], name="setting 'frequency_penalty'")
        if settings['frequency_penalty'] is not None:
            assert_log(
                expression=-2.0 <= settings['frequency_penalty'] <= 2.0,
                message=f"Expected setting 'frequency_penalty' to be between '-2.0' and '+2.0' (inclusive) but got '{settings['frequency_penalty']}'."
            )
            settings['frequency_penalty'] = float(settings['frequency_penalty'])

        # reasoning_effort
        assert_type_value(obj=settings['reasoning_effort'], type_or_value=str, name="setting 'reasoning_effort'")
        valid_values = ["", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
        assert_log(
            expression=settings['reasoning_effort'] in valid_values,
            message=f"Expected setting 'reasoning_effort' to be in {valid_values} but got '{settings['reasoning_effort']}'."
        )

        # download_image
        assert_type_value(obj=settings['download_image'], type_or_value=bool, name="setting 'download_image'")

        # download_audio
        assert_type_value(obj=settings['download_audio'], type_or_value=bool, name="setting 'download_audio'")

        # download_video
        assert_type_value(obj=settings['download_video'], type_or_value=bool, name="setting 'download_video'")

        # download_file
        assert_type_value(obj=settings['download_file'], type_or_value=bool, name="setting 'download_file'")

        # stream
        assert_type_value(obj=settings['stream'], type_or_value=bool, name="setting 'stream'")

        # max_tool_calls
        assert_type_value(obj=settings['max_tool_calls'], type_or_value=[int, None], name="setting 'max_tool_calls'")
        if isinstance(settings['max_tool_calls'], int):
            assert_log(
                expression=settings['max_tool_calls'] > 0,
                message=f"Expected setting 'max_tool_calls' to be None or greater than zero but got '{settings['max_tool_calls']}'."
            )

        # correction
        assert_type_value(obj=settings['correction'], type_or_value=bool, name="setting 'correction'")

        # timeout_connect
        assert_type_value(obj=settings['timeout_connect'], type_or_value=[float, int, None], name="setting 'timeout_connect'")
        if settings['timeout_connect'] is not None:
            assert_log(
                expression=0 < settings['timeout_connect'] <= sys.float_info.max,
                message=f"Expected setting 'timeout_connect' to be None or positive and finite but got '{settings['timeout_connect']}'."
            )

        # timeout_read
        assert_type_value(obj=settings['timeout_read'], type_or_value=[float, int, None], name="setting 'timeout_read'")
        if settings['timeout_read'] is not None:
            assert_log(
                expression=0 < settings['timeout_read'] <= sys.float_info.max,
                message=f"Expected setting 'timeout_read' to be None or positive and finite but got '{settings['timeout_read']}'."
            )

        # timeout_chunk_first
        assert_type_value(obj=settings['timeout_chunk_first'], type_or_value=[float, int, None], name="setting 'timeout_chunk_first'")
        if settings['timeout_chunk_first'] is not None:
            assert_log(
                expression=0 < settings['timeout_chunk_first'] <= sys.float_info.max,
                message=f"Expected setting 'timeout_chunk_first' to be None or positive and finite but got '{settings['timeout_chunk_first']}'."
            )

        # timeout_chunk_next
        assert_type_value(obj=settings['timeout_chunk_next'], type_or_value=[float, int, None], name="setting 'timeout_chunk_next'")
        if settings['timeout_chunk_next'] is not None:
            assert_log(
                expression=0 < settings['timeout_chunk_next'] <= sys.float_info.max,
                message=f"Expected setting 'timeout_chunk_next' to be None or positive and finite but got '{settings['timeout_chunk_next']}'."
            )

        # timeout_completion
        assert_type_value(obj=settings['timeout_completion'], type_or_value=[float, int, None], name="setting 'timeout_completion'")
        if settings['timeout_completion'] is not None:
            assert_log(
                expression=0 < settings['timeout_completion'] <= sys.float_info.max,
                message=f"Expected setting 'timeout_completion' to be None or positive and finite but got '{settings['timeout_completion']}'."
            )

        # parsers
        assert_type_value(obj=settings['parser'], type_or_value=[list, str], name="setting 'parser'")
        if isinstance(settings['parser'], str):
            settings['parser'] = [settings['parser']]
        for item in settings['parser']:
            assert_type_value(obj=item, type_or_value=str, name="element in setting 'parser'")

        # warnings
        if settings['endpoints'][settings['endpoint']]['api_flavor'] == "openai" and settings['choices'] > 1 and (settings['max_tool_calls'] is None or settings['max_tool_calls'] > 1) and settings['stream'] is True:
            self._logger.warn("OpenAI ignores the 'choices' setting when the 'max_tool_calls' setting is unrestricted (None) or greater than 1 and the 'stream' setting is True. Therefore, completions using an endpoint with the flavor \"openai\" flavor together with this particular combination of settings will likely fail because the endpoint only responds with one choice.", once=True)
        if settings['endpoints'][settings['endpoint']]['api_flavor'] == "openrouter" and settings['choices'] > 1:
            self._logger.warn("OpenRouter ignores the 'choices' setting, so completions using an endpoint with the \"openrouter\" flavor and a 'choices' setting greater than 1 will likely fail because the endpoint only responds with one choice.", once=True)

        # apply settings
        self._endpoint = settings['endpoints'][settings['endpoint']]
        return self._apply_settings(settings, mode)

    # Utilities

    def check_message_validity(self, message):
        if not isinstance(message, dict):
            raise CustomException(f"Message must be of type 'dict' but it is of type {type(message).__name__}.")
        if 'role' not in message:
            raise CustomException("Message must contain key 'role'.")
        if message['role'] not in ['system', 'user', 'assistant', 'tool']:
            raise CustomException(f"Message must contain key 'role' with value in ['system', 'user', 'assistant', 'tool'] but it is '{message['role']}'.")

        if message['role'] == 'system':
            if 'content' not in message:
                raise CustomException("System message must contain key 'content'.")
            if not isinstance(message['content'], str):
                raise CustomException(f"System message value of key 'content' must be of type 'str' but it is of type {type(message['content']).__name__}.")
            if len(message['content']) == 0:
                raise CustomException("System message value of key 'content' must not be empty.")

            if 'name' in message:
                if not isinstance(message['name'], str):
                    raise CustomException(f"System message can contain key 'name' with value that must be of type 'str' but it is of type {type(message['name']).__name__}.")
                if len(message['name']) == 0:
                    raise CustomException("System message can contain key 'name' with a value that must not be empty.")

            for key in message:
                if key not in ['role', 'content', 'name']:
                    raise CustomException(f"System message keys must be in ['role', 'content', 'name'] which '{key}' is not.")

        if message['role'] == 'user':
            if 'content' not in message:
                raise CustomException("User message must contain key 'content'.")
            if not isinstance(message['content'], str) and not isinstance(message['content'], list):
                raise CustomException(f"User message value of key 'content' must be of type 'str' or 'list' but it is of type {type(message['content']).__name__}.")

            if isinstance(message['content'], list):
                for element in message['content']:
                    if not isinstance(element, dict):
                        raise CustomException(f"User message content elements must be of type 'dict' but it is of type {type(element).__name__}.")
                    if 'type' not in element:
                        raise CustomException("User message content element must contain key 'type'.")
                    valid_types = ["text", "image_url", "input_audio", "video_url", "file"]
                    if element['type'] not in valid_types:
                        raise CustomException(f"User message content element type must be in {valid_types} but it is '{element['type']}'.")

                    if element['type'] == "text":
                        if 'text' not in element:
                            raise CustomException("User message content element of type text must contain key 'text'.")
                        if not isinstance(element['text'], str):
                            raise CustomException(f"User message content element of type text must contain key 'text' of type 'str' but it is of type '{type(element['text']).__name__}'.")
                        if len(element['text']) == 0:
                            raise CustomException("User message content element of type text must contain key 'text' that is not empty.")
                        if not len(element) == 2:
                            raise CustomException(f"User message content element of type text must contain exactly two keys 'type' and 'text' but it contains {list(element.keys())}.")

                    elif element['type'] == "image_url":
                        if 'image_url' not in element:
                            raise CustomException("User message content element of type image_url must contain key 'image_url'.")
                        if not isinstance(element['image_url'], dict):
                            raise CustomException(f"User message content element of type image_url must be of type 'dict' but it is of type {type(element['image_url']).__name__}.")
                        if len(element['image_url']) != 2:
                            raise CustomException(f"User message content element of type image_url must contain exactly two keys 'detail' and 'url' but it contains {list(element['image_url'].keys())}.")
                        if 'detail' not in element['image_url']:
                            raise CustomException("User message content element of type image_url must contain key 'detail'.")
                        if element['image_url']['detail'] not in ["low", "high", "auto"]:
                            raise CustomException(f"User message content element of type image_url must contain key 'detail' with value in ['low', 'high', 'auto'] but it is '{element['image_url']['detail']}'.")
                        if 'url' not in element['image_url']:
                            raise CustomException("User message content element of type image_url must contain key 'url'.")
                        if not isinstance(element['image_url']['url'], str):
                            raise CustomException(f"User message content element of type image_url must contain key 'url' of type 'str' but it is of type '{type(element['image_url']['url']).__name__}'.")
                        if len(element['image_url']['url']) == 0:
                            raise CustomException("User message content element of type image_url must contain key 'url' that is not empty.")

                    elif element['type'] == "input_audio":
                        if 'input_audio' not in element:
                            raise CustomException("User message content element of type input_audio must contain key 'input_audio'.")
                        if not isinstance(element['input_audio'], dict):
                            raise CustomException(f"User message content element of type input_audio must be of type 'dict' but it is of type {type(element['input_audio']).__name__}.")
                        if len(element['input_audio']) != 2:
                            raise CustomException(f"User message content element of type input_audio must contain exactly two keys 'data' and 'format' but it contains {list(element['input_audio'].keys())}.")
                        if 'data' not in element['input_audio']:
                            raise CustomException("User message content element of type input_audio must contain key 'data'.")
                        if not isinstance(element['input_audio']['data'], str):
                            raise CustomException(f"User message content element of type input_audio must contain key 'data' of type 'str' but it is of type '{type(element['input_audio']['data']).__name__}'.")
                        if len(element['input_audio']['data']) == 0:
                            raise CustomException("User message content element of type input_audio must contain key 'data' that is not empty.")
                        if 'format' not in element['input_audio']:
                            raise CustomException("User message content element of type input_audio must contain key 'format'.")
                        if element['input_audio']['format'] not in ["wav", "mp3"]:
                            raise CustomException(f"User message content element of type input_audio must contain key 'format' with value in ['wav', 'mp3'] but it is '{element['input_audio']['format']}'.")

                    elif element['type'] == "video_url":
                        if 'video_url' not in element:
                            raise CustomException("User message content element of type video_url must contain key 'video_url'.")
                        if not isinstance(element['video_url'], dict):
                            raise CustomException(f"User message content element of type video_url must be of type 'dict' but it is of type {type(element['video_url']).__name__}.")
                        if len(element['video_url']) != 1:
                            raise CustomException(f"User message content element of type video_url must contain exactly one key 'url' but it contains {list(element['video_url'].keys())}.")
                        if 'url' not in element['video_url']:
                            raise CustomException("User message content element of type video_url must contain key 'url'.")
                        if not isinstance(element['video_url']['url'], str):
                            raise CustomException(f"User message content element of type video_url must contain key 'url' of type 'str' but it is of type '{type(element['video_url']['url']).__name__}'.")
                        if len(element['video_url']['url']) == 0:
                            raise CustomException("User message content element of type video_url must contain key 'url' that is not empty.")

                    elif element['type'] == "file":
                        if 'file' not in element:
                            raise CustomException("User message content element of type file must contain key 'file'.")
                        if not isinstance(element['file'], dict):
                            raise CustomException(f"User message content element of type file must be of type 'dict' but it is of type {type(element['file']).__name__}.")
                        if len(element['file']) != 2:
                            raise CustomException(f"User message content element of type file must contain exactly two keys 'filename' and 'file_data' but it contains {list(element['file'].keys())}.")
                        if 'filename' not in element['file']:
                            raise CustomException("User message content element of type file must contain key 'filename'.")
                        if not isinstance(element['file']['filename'], str):
                            raise CustomException(f"User message content element of type file must contain key 'filename' of type 'str' but it is of type '{type(element['file']['filename']).__name__}'.")
                        if len(element['file']['filename']) == 0:
                            raise CustomException("User message content element of type file must contain key 'filename' that is not empty.")
                        if 'file_data' not in element['file']:
                            raise CustomException("User message content element of type file must contain key 'file_data'.")
                        if not isinstance(element['file']['file_data'], str):
                            raise CustomException(f"User message content element of type file must contain key 'file_data' of type 'str' but it is of type '{type(element['file']['file_data']).__name__}'.")
                        if len(element['file']['file_data']) == 0:
                            raise CustomException("User message content element of type file must contain key 'file_data' that is not empty.")

            if 'name' in message:
                if not isinstance(message['name'], str):
                    raise CustomException(f"User message can contain key 'name' with value that must be of type 'str' but it is of type {type(message['name']).__name__}.")
                if len(message['name']) == 0:
                    raise CustomException("User message can contain key 'name' with a value that must not be empty.")

            for key in message:
                if key not in ['role', 'content', 'name']:
                    raise CustomException(f"User message keys must be in ['role', 'content', 'name'] which '{key}' is not.")

        if message['role'] == 'assistant':
            if 'content' not in message:
                raise CustomException("Assistant message must contain key 'content'.")
            if message['content'] is None:
                if 'tool_calls' not in message:
                    raise CustomException("Assistant message can only contain key 'content' with value 'None' if it also contains key 'tool_calls'.")
            elif isinstance(message['content'], str):
                if len(message['content']) == 0:
                    raise CustomException("Assistant message value of key 'content' must not be an empty string.")
            else:
                raise CustomException(f"Assistant message must contain key 'content' with value of type 'None' or 'str' but it is of type '{type(message['content']).__name__}'.")

            if 'tool_calls' in message:
                if not isinstance(message['tool_calls'], list):
                    raise CustomException(f"Assistant message key 'tool_calls' must be of type 'list' but it is of type '{type(message['tool_calls']).__name__}'.")
                for element in message['tool_calls']:
                    if not isinstance(element, dict):
                        raise CustomException(f"Assistant message elements of key 'tool_calls' must be of type 'dict' but it is of type '{type(element).__name__}'.")
                    if 'id' not in element:
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain key 'id'.")
                    if not isinstance(element['id'], str):
                        raise CustomException(f"Assistant message elements of key 'tool_calls' must contain key 'id' with value of type 'str' but it of type '{type(element['id']).__name__}'.")
                    if 'type' not in element:
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain key 'type'.")
                    if element['type'] != 'function':
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain key 'type' with value 'function' but it is '{element['type']}'.")
                    if 'function' not in element:
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain key 'function'.")
                    if not isinstance(element['function'], dict):
                        raise CustomException(f"Assistant message elements of key 'tool_calls' must contain key 'function' with value of type 'dict' but it of type '{type(element['function']).__name__}'.")
                    if 'name' not in element['function']:
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain dict 'function' that must contain key 'name'.")
                    if not isinstance(element['function']['name'], str):
                        raise CustomException(f"Assistant message elements of key 'tool_calls' must contain dict 'function' that must contain key 'name' with value of type 'str' but it of type '{type(element['function']['name']).__name__}'.")
                    if len(element['function']['name']) == 0:
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain dict 'function' that must contain key 'name' with value that must not be empty.")
                    if 'arguments' not in element['function']:
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain dict 'function' that must contain key 'arguments'.")
                    if not isinstance(element['function']['arguments'], str):
                        raise CustomException(f"Assistant message elements of key 'tool_calls' must contain dict 'function' that must contain key 'arguments' with value of type 'str' but it of type '{type(element['function']['arguments']).__name__}'.")
                    if len(element['function']['arguments']) == 0:
                        raise CustomException("Assistant message elements of key 'tool_calls' must contain dict 'function' that must contain key 'arguments' with value that must not be empty.")
                    if not len(element['function']) == 2:
                        raise CustomException(f"Assistant message elements of key 'tool_calls' must contain dict 'function' with exactly two keys 'name' and 'arguments' but it contains {list(element['function'].keys())}.")
                    if not len(element) == 3:
                        raise CustomException(f"Assistant message elements of key 'tool_calls' must contain exactly three keys 'id', 'type' and 'functions' but it contains {list(element.keys())}.")

            if 'name' in message:
                if not isinstance(message['name'], str):
                    raise CustomException(f"Assistant message can contain key 'name' with value that must be of type 'str' but it is of type {type(message['name']).__name__}.")
                if len(message['name']) == 0:
                    raise CustomException("Assistant message can contain key 'name' with a value that must not be empty.")

            for key in message:
                if key not in ['role', 'content', 'tool_calls', 'name']:
                    raise CustomException(f"Assistant message keys must be in ['role', 'content', 'tool_calls', 'name'] which '{key}' is not.")

        awaited_tools = self.get_awaited_tools()[2]

        if message['role'] == "tool":
            if len(awaited_tools) == 0:
                raise CustomException("There is no tool response awaited.")
            if 'tool_call_id' not in message:
                raise CustomException("Tool message must contain key 'tool_call_id'.")
            if not isinstance(message['tool_call_id'], str):
                raise CustomException(f"Tool message value of key 'tool_call_id' must be of type 'str' but it is of type {type(message['tool_call_id']).__name__}.")
            if len(message['tool_call_id']) == 0:
                raise CustomException("Tool message value of key 'tool_call_id' must not be empty.")
            if message['tool_call_id'] not in awaited_tools:
                raise CustomException(f"Tool message value of key 'tool_call_id' must be in list of awaited responses {awaited_tools} but it is '{message['tool_call_id']}'.")
            if message['tool_call_id'] != awaited_tools[0]:
                raise CustomException(f"Tool message value of key 'tool_call_id' must be the first in list of awaited responses {awaited_tools} but it is '{message['tool_call_id']}'.")

            if 'content' not in message:
                raise CustomException("Tool message must contain key 'content'.")
            if not isinstance(message['content'], str):
                raise CustomException(f"Tool message value of key 'content' must be of type 'str' but it is of type {type(message['content']).__name__}.")
            if len(message['content']) == 0:
                raise CustomException("Tool message value of key 'content' must not be empty.")
            if not len(message) == 3:
                raise CustomException(f"Tool message must contain exactly three keys 'role', 'content' and 'tool_call_id' but it contains {list(message.keys())}.")
        elif len(awaited_tools) == 1:
            raise CustomException(f"Expected message responding to awaited tool-call '{awaited_tools[0]}'.")
        elif len(awaited_tools) > 1:
            raise CustomException(f"Expected message responding to awaited tool-calls: {awaited_tools}")

    def encode_files(self, message):
        lut = {
            'image_url': {
                'name': "image",
                'prefix': "data:image/jpeg;base64,",
                # TODO "anthropic/claude-sonnet-4.6" via OpenRouter using Azure:
                # "data:image/jpeg;base64," with PNG -> Error: The image was specified using the image/jpeg media type, but the image appears to be a image/png image.
                # "data:image/jpeg;base64," with JPEG -> Works
                # "data:image/jpg;base64," with PNG -> Error: Input should be 'image/jpeg', 'image/png', 'image/gif' or 'image/webp'.
                # "data:image/jpg;base64," with JPEG -> Works
                # "data:image/png;base64," with PNG -> Works
                # "data:image/png;base64," with JPEG -> Error: The image was specified using the image/png media type, but the image appears to be a image/jpeg image.
                # Fix: Guess type based on header/path/URL. Probably do the same for video_url and file. Check this is compatible with other providers/models.
                'data': "url"
            },
            'input_audio': {
                'name': "audio",
                'prefix': "",
                'data': "data"
            },
            'video_url': {
                'name': "video",
                'prefix': "data:video/mp4;base64,",
                'data': "url"
            },
            'file': {
                'name': "file",
                'prefix': "data:application/pdf;base64,",
                'data': "file_data"
            }
        }

        if message['role'] == "user":
            if isinstance(message['content'], list):
                for i, element in enumerate(message['content']):
                    for modality in lut:
                        if element['type'] == modality:
                            if lut[modality]['prefix'] != "" and element[modality][lut[modality]['data']][:len(lut[modality]['prefix'])] == lut[modality]['prefix']:
                                self._logger.debug(f"Provided {lut[modality]['name']} is Base64-encoded.")
                            elif is_base64(element[modality][lut[modality]['data']]) and not os.path.isfile(element[modality][lut[modality]['data']]):
                                self._logger.debug(f"Provided {lut[modality]['name']} is Base64-encoded without prefix.")
                                message['content'][i][modality][lut[modality]['data']] = f"{lut[modality]['prefix']}{element[modality][lut[modality]['data']]}"
                            elif is_url(element[modality][lut[modality]['data']]):
                                self._logger.debug(f"Provided {lut[modality]['name']} is a valid URL.")
                                if (lut[modality]['name'] == "image" and self._settings['download_image']) or \
                                    (lut[modality]['name'] == "audio" and self._settings['download_audio']) or \
                                    (lut[modality]['name'] == "video" and self._settings['download_video']) or \
                                        (lut[modality]['name'] == "file" and self._settings['download_file']):
                                    success, _message, download_bytes = download_file(url=element[modality][lut[modality]['data']], name=f"{lut[modality]['name']}", retry=1, logger=self._logger)
                                    if success:
                                        self._logger.debug(_message)
                                        success, _message, download_b64 = encode_b64(obj=download_bytes, name=f"{lut[modality]['name']}", logger=self._logger)
                                        if success:
                                            self._logger.debug(_message)
                                            message['content'][i][modality][lut[modality]['data']] = f"{lut[modality]['prefix']}{download_b64}"
                                        else:
                                            raise CustomException(_message)
                                    else:
                                        raise CustomException(_message)
                            elif os.path.exists(element[modality][lut[modality]['data']]):
                                if os.path.isfile(element[modality][lut[modality]['data']]):
                                    success, _message, b64_encoded = read_as_b64(
                                        file_path=element[modality][lut[modality]['data']],
                                        name=f"{lut[modality]['name']}",
                                        logger=self._logger
                                    )
                                    if success:
                                        self._logger.debug(_message)
                                        message['content'][i][modality][lut[modality]['data']] = f"{lut[modality]['prefix']}{b64_encoded}"
                                    else:
                                        raise CustomException(_message)
                                else:
                                    raise CustomException(f"Provided {lut[modality]['name']} points to folder '{element[modality][lut[modality]['data']]}'.")
                            else:
                                raise CustomException(f"Provided {lut[modality]['name']} is neither Base64-encoded, a valid local path, or a web URL.")
                            break
        return message

    def validate_function_properties(self, schema, function_name, path, strict):
        if not isinstance(schema, dict):
            return False, f"Function '{function_name}' does not satisfy the required format: '{path}' must be a dict."

        if schema.get('type') != "object":
            return False, f"Function '{function_name}' does not satisfy the required format: '{path}' must be of type 'object'."

        properties = schema.get("properties")
        if not isinstance(properties, dict):
            return False, f"Function '{function_name}' does not satisfy the required format: '{path}' is missing a 'properties' dict."

        valid_types = ['boolean', 'string', 'number', 'null', 'object']

        # Validate each property
        for prop_name, prop in properties.items():
            prop_path = f"{path}::properties::{prop_name}"

            if not isinstance(prop, dict):
                return False, f"Function '{function_name}' does not satisfy the required format: The field '{prop_path}' must be of type 'dict'."

            if prop.get('type') == "object":
                # Recursively validate nested object
                ok, msg = self.validate_function_properties(schema=prop, function_name=function_name, path=prop_path, strict=strict)
                if not ok:
                    return False, msg
            else:
                keys = set(prop.keys())
                if not keys.issubset({'type', 'description', 'enum'}):
                    return False, f"Function '{function_name}' does not satisfy the required format: The field '{prop_path}' must only contain 'type', 'description', and optionally 'enum'."

                if 'type' not in prop or 'description' not in prop:
                    return False, f"Function '{function_name}' does not satisfy the required format: The field '{prop_path}' must contain both 'type' and 'description'."

                if prop['type'] not in valid_types:
                    return False, f"Function '{function_name}' does not satisfy the required format: The field '{prop_path}::type' must be in {valid_types}."

                if not isinstance(prop['description'], str):
                    return False, f"Function '{function_name}' does not satisfy the required format: The field '{prop_path}::description' must be a string."

                if 'enum' in prop:
                    if not isinstance(prop['enum'], list):
                        return False, f"Function '{function_name}' does not satisfy the required format: The field '{prop_path}::enum' must be a list."

                    expected_type = str if prop['type'] == "string" else bool if prop['type'] == "boolean" else (int, float)
                    for e in prop['enum']:
                        if not isinstance(e, expected_type):
                            return False, f"Function '{function_name}' does not satisfy the required format: The field '{prop_path}::enum' must only contain elements of type '{expected_type}' but got '{type(e).__name__}'."

        # Validate 'required'
        if "required" in schema:
            required_list = schema["required"]
            if not isinstance(required_list, list):
                return False, f"Function '{function_name}' does not satisfy the required format: '{path}::required' must be a list."

            for r in required_list:
                if not isinstance(r, str):
                    return False, f"Function '{function_name}' does not satisfy the required format: All items in '{path}::required' must be strings."
                if r not in properties:
                    return False, f"Function '{function_name}' does not satisfy the required format: Required key '{r}' in '{path}::required' is not defined in 'properties'."

        # Validate 'additionalProperties' if 'strict' is true
        if strict:
            if "additionalProperties" not in schema:
                return False, f"Function '{function_name}' does not satisfy the required format: '{path}' must include 'additionalProperties' when 'strict' is True."
            if not isinstance(schema["additionalProperties"], bool):
                return False, f"Function '{function_name}' does not satisfy the required format: '{path}::additionalProperties' must be a boolean."
            if schema["additionalProperties"] is True:
                return False, f"Function '{function_name}' does not satisfy the required format: '{path}::additionalProperties' must be False when 'strict' is True."

        return True, "Properties are valid."

    # Prompt Pipeline

    def log_prompt(self, mode, response_type, num_added):
        assert mode in ["history", "reset", "add"], mode

        if self._settings['logger_info_prompt'] is not False:
            if mode == "reset":
                insert_1 = "Context reset"
                if num_added > 0:
                    insert_1 += f" with '{num_added}' new message{'' if num_added == 1 else 's'}"
            elif mode == "add" and num_added > 0:
                insert_1 = f"Added '{num_added}' new message{'' if num_added == 1 else 's'} to context"
            elif mode == "history" and num_added > 0:
                insert_1 = f"Temporarily added '{num_added}' correction message{'' if num_added == 1 else 's'} to context"
            else:
                insert_1 = None

            if response_type == "none":
                insert_2 = "without generating a completion"
            elif response_type == "text":
                insert_2 = "before generating a text-completion"
            elif response_type == "json":
                insert_2 = "before generating JSON"
            elif response_type == "auto":
                insert_2 = "before generating a completion"
            elif response_type == "always":
                if self._settings['max_tool_calls'] is None:
                    insert_2 = "before generating any number of tool-calls"
                elif self._settings['max_tool_calls'] == 1:
                    insert_2 = "before generating a tool-call"
                else:
                    insert_2 = f"before generating up to '{self._settings['max_tool_calls']}' tool-calls"
            else:
                insert_2 = f"before generating a '{response_type}' tool-call"

            if insert_1 is None:
                insert_2 = insert_2.removeprefix('before ')
                self._logger.info(f"{insert_2[:1].upper() + insert_2[1:]}.")
            else:
                self._logger.info(f"{insert_1} {insert_2}.")

            if self._settings['logger_info_prompt'] != 0 and len(self.messages) > 0:
                messages_fmt = []
                if self._settings['logger_info_prompt'] is True:
                    message_range = range(len(self.messages))
                elif self._settings['logger_info_prompt'] > 0:
                    message_range = range(max(0, len(self.messages) - self._settings['logger_info_prompt']), len(self.messages), 1)
                else:
                    message_range = range(min(len(self.messages), -self._settings['logger_info_prompt']))
                for i in message_range:
                    if isinstance(self.messages[i]['content'], str):
                        if self.messages[i]['role'] == "tool":
                            messages_fmt.append(f"{escape['blue']}>{escape['end']} {i} {self.messages[i]['role']} '{self.messages[i]['tool_call_id']}'{escape['bold']}:{escape['end']} {self.format_message(self.messages[i]['content'])}")
                        else:
                            messages_fmt.append(f"{escape['blue']}>{escape['end']} {i} {self.messages[i]['role']}{escape['bold']}:{escape['end']} {self.format_message(self.messages[i]['content'])}")
                    elif isinstance(self.messages[i]['content'], list):
                        num_contents = len(self.messages[i]['content'])
                        for j, content in enumerate(self.messages[i]['content']):
                            if num_contents > 1:
                                suffix = f".{j}"
                            else:
                                suffix = ""
                            if self.messages[i]['role'] == "tool":
                                messages_fmt.append(f"{escape['blue']}>{escape['end']} {i}{suffix} {self.messages[i]['role']} '{self.messages[i]['tool_call_id']}'{escape['bold']}:{escape['end']} {self.format_message(content)}")
                            else:
                                messages_fmt.append(f"{escape['blue']}>{escape['end']} {i}{suffix} {self.messages[i]['role']}{escape['bold']}:{escape['end']} {self.format_message(content)}")

                    if 'tool_calls' in self.messages[i]:
                        if len(self.messages[i]['tool_calls']) == 1:
                            messages_fmt.append(f"{escape['blue']}>{escape['end']} {i} {self.messages[i]['role']}{escape['bold']}:{escape['end']} {format_obj(self.messages[i]['tool_calls'][0])} (TOOL)".replace("\n", "\n| "))
                        else:
                            for j, tool_call in enumerate(self.messages[i]['tool_calls']):
                                messages_fmt.append(f"{escape['blue']}>{escape['end']} {i}.{j} {self.messages[i]['role']}{escape['bold']}:{escape['end']} {format_obj(tool_call)} (TOOL)".replace("\n", "\n| "))

                messages_fmt = '\n'.join(messages_fmt)
                self._logger.info(f"{escape['blue']}{escape['bold']}{escape['underline']}Prompt{escape['end']}:\n{messages_fmt}")

    def format_message(self, content):
        assert_type_value(obj=content, type_or_value=[str, dict], name="argument 'content'")

        threshold = self._settings['logger_info_prompt_threshold']
        cutoff = self._settings['logger_info_prompt_cutoff']

        if isinstance(content, str):
            if len(content) > threshold:
                message = f"'{content[:threshold]}...'"
            else:
                message = f"'{content}'"
        else:
            assert_keys(obj=content, keys=['type'], mode="required", name="content")
            assert_type_value(obj=content['type'], type_or_value=['text', 'image_url', 'input_audio', 'video_url', 'file'], name="content type")
            if content['type'] == "text":
                if len(content['text']) > threshold:
                    message = f"'{content['text'][:threshold]}...'"
                else:
                    message = f"'{content['text']}'"
            elif content['type'] == "image_url":
                if len(content['image_url']['url']) > threshold:
                    if cutoff > 0:
                        message = f"'{content['image_url']['url'][:cutoff]}...'"
                    else:
                        message = "..."
                else:
                    message = f"'{content['image_url']['url']}'"
                message += f" (IMAGE, detail '{content['image_url']['detail']}')"
            elif content['type'] == "input_audio":
                if len(content['input_audio']['data']) > threshold:
                    if cutoff > 0:
                        message = f"'{content['input_audio']['data'][:cutoff]}...'"
                    else:
                        message = "..."
                else:
                    message = f"'{content['input_audio']['data']}'"
                message += f" (AUDIO, format '{content['input_audio']['format']}')"
            elif content['type'] == "video_url":
                if len(content['video_url']['url']) > threshold:
                    if cutoff > 0:
                        message = f"'{content['video_url']['url'][:cutoff]}...'"
                    else:
                        message = "..."
                else:
                    message = f"'{content['video_url']['url']}'"
                message += " (VIDEO)"
            elif content['type'] == "file":
                if len(content['file']['file_data']) > threshold:
                    if cutoff > 0:
                        message = f"'{content['file']['file_data'][:cutoff]}...'"
                    else:
                        message = "..."
                else:
                    message = f"'{content['file']['file_data']}'"
                message += f" (FILE, name '{content['file']['filename']}')"
            else:
                raise NotImplementedError(content['type'])

        message = message.replace("\n", "\n| ")

        return message

    def generate_completion(self, response_type):
        # retrieve API key
        success, message, api_key = self.get_api_key()
        if not success:
            if self.messages != self.context_dump:
                self.messages = self.context_dump
                self._logger.info("Restored original context after failed API key retrieval.")
            raise UnrecoverableError(message)

        # validate connection
        success, message = self.validate_connection(api_key=api_key)
        if not success:
            if self.messages != self.context_dump:
                self.messages = self.context_dump
                self._logger.info("Restored original context after failed model validation.")
            return False, message, None

        is_valid, is_correction, logs = False, False, []
        self.set_tool_choice(response_type)

        while True:
            choices_acc, usage, is_complete, stamp_last_chunk = {}, None, False, None
            datetime_start = datetime.datetime.now(datetime.timezone.utc)
            stamp_start = time.perf_counter()

            # start completion thread
            self.completion_response = None
            if self._completion_interrupt_external.is_set():
                raise ClientInterrupt("Interrupted prompt via interrupt function.")
            self._completion_cancel.clear()
            if self._completion_interrupt_external.is_set():
                self._completion_cancel.set()
                raise ClientInterrupt("Interrupted prompt via interrupt function.")
            self._completion_cancel.deadline = None if self._settings['timeout_completion'] is None else stamp_start + self._settings['timeout_completion']
            if self._settings['stream']:
                self.pipe = multiprocessing.Pipe(duplex=True)
            else:
                messages = _CompletionMessages()
                self.pipe = (messages, messages)
            request_thread = None
            if self._settings['stream']:
                request_thread = threading.Thread(target=self.completion_thread, kwargs={'pipe': self.pipe, 'api_key': api_key})
                request_thread.daemon = True
                request_thread.start()
            interrupt = None

            # receive response
            try:
                if request_thread is None:
                    self.completion_thread(pipe=self.pipe, api_key=api_key)
                while True:
                    now = time.perf_counter()

                    if self._settings['timeout_completion'] is not None and now - stamp_start > self._settings['timeout_completion']:
                        self._completion_cancel.set()
                        usage = self.save_usage(chunk=None, stamp_start=datetime_start)
                        logs.append(f"Error while receiving completion: Timeout after '{self._settings['timeout_completion']}s' before completion was finished.")
                        break

                    if self._settings['stream'] is True:
                        if stamp_last_chunk is None:
                            if self._settings['timeout_chunk_first'] is not None and now - stamp_start > self._settings['timeout_chunk_first']:
                                self._completion_cancel.set()
                                usage = self.save_usage(chunk=None, stamp_start=datetime_start)
                                logs.append(f"Error while receiving completion: Timeout after '{self._settings['timeout_chunk_first']}s' without receiving the first chunk.")
                                break
                        elif self._settings['timeout_chunk_next'] is not None and now - stamp_last_chunk > self._settings['timeout_chunk_next']:
                            self._completion_cancel.set()
                            usage = self.save_usage(chunk=None, stamp_start=datetime_start)
                            logs.append(f"Error while receiving completion: Timeout after '{self._settings['timeout_chunk_next']}s' without receiving the next chunk.")
                            break

                    alive = request_thread is not None and request_thread.is_alive()

                    available = self.pipe[0].poll(timeout=0.01) if self._settings['stream'] else self.pipe[0].poll()
                    if available:
                        stamp_last_chunk = time.perf_counter()

                        chunk = self.pipe[0].recv()
                        assert isinstance(chunk, dict), f"Expected chunk '{chunk}' to be of type 'dict' but got '{type(chunk).__name__}'."
                        assert set(chunk.keys()) == {'code', 'content'}, f"Expected chunk '{chunk}' to have keys 'code' and 'content'."
                        assert isinstance(chunk['code'], str), f"Expected chunk code '{chunk['code']}' to be of type 'str' but got '{type(chunk['code']).__name__}'."
                        assert chunk['code'] in ['INTERRUPT', 'ERROR', 'COMPLETION', 'USAGE', 'ALL_CHUNKS_RECEIVED'], f"Expected chunk code '{chunk['code']}' to be in ['INTERRUPT', 'ERROR', 'COMPLETION', 'USAGE', 'ALL_CHUNKS_RECEIVED']."

                        if chunk['code'] == "ERROR" or chunk['code'] == 'INTERRUPT':
                            assert isinstance(chunk['content'], str), f"Expected chunk content '{chunk['content']}' to be of type 'str' but got '{type(chunk['content']).__name__}'."

                            if usage is None:
                                usage = self.save_usage(chunk=None, stamp_start=datetime_start)

                            logs.append(chunk['content'])
                            if len(logs[-1]) > 5000:
                                logs[-1] = logs[-1][:5000] + "..."

                            if chunk['code'] == 'INTERRUPT':
                                interrupt = ClientInterrupt("Interrupted completion via interrupt function.")
                            break

                        if chunk['code'] == "COMPLETION":
                            idx = chunk['content']['index']
                            acc = choices_acc.setdefault(idx, {'reasoning': "", 'text': "", 'tool_calls': [], 'logs': []})
                            acc['reasoning'], acc['text'], acc['tool_calls'] = self.parse_chunk(
                                chunk=chunk['content']['delta'],
                                reasoning=acc['reasoning'],
                                text=acc['text'],
                                tool_calls=acc['tool_calls']
                            )

                        elif chunk['code'] == "USAGE":
                            usage = self.save_usage(chunk=chunk, stamp_start=datetime_start, logs=logs)

                        elif chunk['code'] == "ALL_CHUNKS_RECEIVED":
                            n = self._settings['choices']

                            if len(choices_acc) != n:
                                logs.append(f"Expected to receive '{n}' choice{'' if n == 1 else 's'} but got '{len(choices_acc)}'.")
                                break
                            if any(acc['reasoning'] == "" and acc['text'] == "" and len(acc['tool_calls']) == 0 for acc in choices_acc.values()):
                                logs.append("Completion finished before receiving any content.")
                                break

                            is_complete = True

                            if usage is None:
                                usage = self.save_usage(chunk=None, stamp_start=datetime_start)
                                logs.append("Received completion without usage information.")
                                self._logger.warn(logs[-1])

                            for idx in sorted(choices_acc):
                                acc = choices_acc[idx]
                                choice_logs = logs if n == 1 else acc['logs']
                                acc['reasoning'], acc['text'], acc['tool_calls'], choice_logs = self.finalize_choice(
                                    response_type=response_type,
                                    reasoning=acc['reasoning'],
                                    text=acc['text'],
                                    tool_calls=acc['tool_calls'],
                                    logs=choice_logs
                                )
                                if n == 1:
                                    logs = choice_logs
                                else:
                                    acc['logs'] = choice_logs

                            if n == 1:
                                acc = next(iter(choices_acc.values()))
                                logs = self.validate_completion(
                                    reasoning=acc['reasoning'],
                                    text=acc['text'],
                                    tool_calls=acc['tool_calls'],
                                    logs=logs,
                                    add_to_context=True,
                                    choice_index=None
                                )

                            else:
                                for idx in sorted(choices_acc):
                                    acc = choices_acc[idx]
                                    acc['logs'] = self.validate_completion(
                                        reasoning=acc['reasoning'],
                                        text=acc['text'],
                                        tool_calls=acc['tool_calls'],
                                        logs=acc['logs'],
                                        add_to_context=False,
                                        choice_index=idx
                                    )
                            break

                    elif not alive:
                        usage = self.save_usage(chunk=None, stamp_start=datetime_start)
                        logs.append(f"Error while receiving completion: Completion thread unexpectedly died after '{now - stamp_start:.3f}s'.")
                        break
            except BaseException as e:
                self._completion_cancel.set()
                interrupt = e
            finally:
                # deterministically cancel the request, release pipe FDs and reap the completion thread
                if request_thread is not None and request_thread.is_alive():
                    self._completion_cancel.set()
                    if self.completion_response is not None:
                        try:
                            self.completion_response.close()
                        except Exception as e:
                            self._logger.warn(f"Failed to close HTTP response to unblock completion thread: {repr(e)}")
                        else:
                            self._logger.debug("Closed HTTP response to unblock completion thread.")
                    try:
                        request_thread.join(timeout=5.0)
                    except BaseException as e:
                        if interrupt is None or isinstance(interrupt, ClientInterrupt):
                            interrupt = e
                    else:
                        if request_thread.is_alive() and (interrupt is None or isinstance(interrupt, ClientInterrupt)):
                            message = "Completion thread did not terminate after cancelling its HTTP request."
                            self._logger.warn(message)
                            logs.append(message)
                            interrupt = UnrecoverableError(message)
                self.completion_response = None
                self._completion_cancel.deadline = None
                self.pipe[0].close()
                self.pipe[1].close()
            if interrupt is not None:
                raise interrupt

            if is_complete:
                is_valid = True
                n = self._settings['choices']
                for idx in sorted(choices_acc):
                    acc = choices_acc[idx]
                    choice_logs = logs if n == 1 else acc['logs']
                    choice_valid, correction_messages, choice_logs = self.heal_completion(response_type, acc['text'], acc['tool_calls'], choice_logs)
                    if n == 1:
                        logs = choice_logs
                    else:
                        acc['logs'] = choice_logs
                    if not choice_valid:
                        is_valid = False
                        if n > 1:
                            logs.append(f"Choice '{idx}' is invalid: {acc['logs'][-1]}")
                        break
                if is_valid:
                    break
                if self._settings['choices'] == 1 and not is_correction and self._settings['correction']:
                    is_correction = True
                    logs[-1] = f"Completion failed after '{time.perf_counter() - stamp_start:.3f}s': {logs[-1]}"
                    logs.append("Attempting to correct invalid completion: ")
                    self._logger.warn(f"{logs[-1]}{logs[-2]}")
                    logs[-1] = f"{logs[-1]}{copy.deepcopy(self.messages[-1])}"
                    success, message = self.set_context(mode="insert", messages=correction_messages, index=0, reverse_indexing=True)
                    assert success, message
                    self._logger.debug(message)
                    self.log_prompt(mode="history", response_type=response_type, num_added=len(correction_messages))
                else:
                    logs[-1] = f"Completion failed after '{time.perf_counter() - stamp_start:.3f}s': {logs[-1]}"
                    choices_acc = {}
                    break
            else:
                logs[-1] = f"Completion failed after '{time.perf_counter() - stamp_start:.3f}s': {logs[-1]}"
                choices_acc = {}
                break

        response = self.post_process_completion(
            response_type=response_type,
            choices=[
                {
                    'reasoning': choices_acc[idx]['reasoning'] if choices_acc[idx]['reasoning'] else None,
                    'text': choices_acc[idx]['text'] if choices_acc[idx]['text'] else None,
                    'tool_calls': choices_acc[idx]['tool_calls'],
                    'logs': choices_acc[idx]['logs']
                } for idx in sorted(choices_acc)
            ],
            is_valid=is_valid,
            correction=is_correction,
            usage=usage,
            logs=logs
        )

        return response

    def set_tool_choice(self, response_type):
        if self._endpoint['api_flavor'] == "openai":
            if response_type == "text":
                self.response_format = {'type': "text"}
                self.tool_choice = "none"
            elif response_type == "json":
                self.response_format = {'type': "json_object"}
                self.tool_choice = "none"
            elif response_type == "always":
                self.response_format = {'type': "text"}
                self.tool_choice = "required"
            elif response_type == "auto":
                self.response_format = {'type': "text"}
                self.tool_choice = "auto"
            else:
                self.response_format = {'type': "text"}
                self.tool_choice = {'type': "function", 'function': {'name': response_type}}

        elif self._endpoint['api_flavor'] == "mistral":
            if response_type == "text":
                self.response_format = {'type': "text"}
                self.tool_choice = "none"
            elif response_type == "json":
                self.response_format = {'type': "json_object"}
                self.tool_choice = "none"
            elif response_type == "always":
                self.response_format = {'type': "text"}
                self.tool_choice = "any"
            elif response_type == "auto":
                self.response_format = {'type': "text"}
                self.tool_choice = "auto"
            else:
                self.response_format = {'type': "text"}
                self.tool_choice = {'type': "function", 'function': {'name': response_type}}

        elif self._endpoint['api_flavor'] == "openrouter":
            if response_type == "text":
                self.response_format = {'type': "text"}
                self.tool_choice = "none"
            elif response_type == "json":
                self.response_format = {'type': "json_object"}
                self.tool_choice = "none"
            elif response_type == "always":
                self.response_format = {'type': "text"}
                self.tool_choice = "required"
            elif response_type == "auto":
                self.response_format = {'type': "text"}
                self.tool_choice = "auto"
            else:
                self.response_format = {'type': "text"}
                self.tool_choice = {'type': "function", 'function': {'name': response_type}}

        elif self._endpoint['api_flavor'] == "vllm":
            if response_type == "text":
                self.response_format = {'type': "text"}
                self.tool_choice = "none"
            elif response_type == "json":
                self.response_format = {'type': "json_object"}
                # self.response_format = {'type': "text"} # set this to deactivate JSON-mode; response with invalid JSON will still trigger self-correction.
                self.tool_choice = "none"
            elif response_type == "always":
                self.response_format = {'type': "text"}
                self.tool_choice = "auto" # wait until v1 engines supports 'required'
                self._logger.warn(f"Tool-choice '{response_type}' is not available for API flavor '{self._endpoint['api_flavor']}', using '{self.tool_choice}' instead.", once=True)
            elif response_type == "auto":
                self.response_format = {'type': "text"}
                self.tool_choice = "auto"
            else:
                self.response_format = {'type': "text"}
                self.tool_choice = {'type': "function", 'function': {'name': response_type}}

        else:
            raise NotImplementedError(f"Undefined API flavor '{self._endpoint['api_flavor']}'.")

    def completion_thread(self, pipe, api_key):
        try:
            self._completion_thread(pipe=pipe, api_key=api_key)
        except OSError:
            self._logger.debug("Completion thread stopped after its pipe was closed.")

    def _completion_thread(self, pipe, api_key):
        self._logger.debug("Starting completion thread.")

        messages = copy.deepcopy(self.messages)

        # condense consecutive user messages
        while True:
            is_user = 0
            for i, message in enumerate(messages):
                if message['role'] == "user":
                    is_user += 1
                if is_user > 1 and (message['role'] != "user" or i == len(messages) - 1):
                    first = i - is_user
                    last = i - 1
                    if i == len(messages) - 1:
                        first += 1
                        last += 1
                    contents = []
                    for j in range(first, last + 1, 1):
                        content = messages[j]['content']
                        if isinstance(content, str):
                            contents.append({
                                'type': "text",
                                'text': content
                            })
                        else:
                            contents.extend(content)
                    self._logger.debug(f"Condensing '{len(contents)}' consecutive user messages ('{first}' to '{last}') into a single one.")
                    new_message = {'role': "user", 'content': contents}
                    messages = messages[: first] + [new_message] + messages[last + 1:]
                    break
                if message['role'] != "user":
                    is_user = 0
            else:
                break

        messages_print = copy.deepcopy(messages)
        for i, message in enumerate(messages_print):
            if message['role'] == "user":
                if isinstance(message['content'], list):
                    for j, element in enumerate(message['content']):
                        if element['type'] == "image_url":
                            if self._endpoint['api_flavor'] == "vllm":
                                self._logger.debug(f"Temporarily stripping image detail '{message['content'][j]['image_url']['detail']}' for using vLLM.")
                                del messages[i]['content'][j]['image_url']['detail']
                                del messages_print[i]['content'][j]['image_url']['detail']
                            messages_print[i]['content'][j]['image_url']['url'] = "<IMAGE>"
                        elif element['type'] == "input_audio":
                            # if self._endpoint['api_flavor'] == "mistral":
                            #     self._logger.debug(f"Temporarily stripping audio format '{message['content'][j]['input_audio']['format']}' for using Mistral AI.")
                            #     del messages[i]['content'][j]['input_audio']['format']
                            #     del messages_print[i]['content'][j]['input_audio']['format']
                            messages_print[i]['content'][j]['input_audio']['data'] = "<AUDIO>"
                        elif element['type'] == "video_url":
                            messages_print[i]['content'][j]['video_url']['url'] = "<VIDEO>"
                        elif element['type'] == "file":
                            messages_print[i]['content'][j]['file']['file_data'] = "<FILE>"
            messages_print[i] = f"{i}: " + str(messages_print[i]).replace("\n", "\\n")

        self._logger.debug("Context:\n" + str('\n'.join(messages_print)))

        try:
            headers = {
                'Content-Type': "application/json",
                'Authorization': f"Bearer {api_key}",
                'HTTP-Referer': "https://github.com/ptzld/nimbro-api",
                'X-Title': "NimbRo API"
            }
            if api_key == "":
                del headers['Authorization']

            if self._endpoint['api_flavor'] == "openai":
                data = {
                    'model': self._settings['model'],
                    'messages': messages,
                    'tools': self.tools,
                    'temperature': self._settings['temperature'],
                    'top_p': self._settings['top_p'],
                    'max_completion_tokens': self._settings['max_tokens'],
                    'presence_penalty': self._settings['presence_penalty'],
                    'frequency_penalty': self._settings['frequency_penalty'],
                    'response_format': self.response_format,
                    # 'verbosity': "medium",
                    'n': self._settings['choices'],
                    'stream': self._settings['stream']
                }
                if data['n'] == 1:
                    del data['n']
                if self._settings['service_tier'] is not None:
                    data['service_tier'] = "flex" if self._settings['service_tier'] == "price" else "priority"
                if self._settings['reasoning_effort'] != "":
                    data['reasoning_effort'] = self._settings['reasoning_effort']
                if len(self.tools) == 0:
                    del data['tools']
                else:
                    data['tool_choice'] = self.tool_choice
                    if self._settings['model'][0] != "o":
                        data['parallel_tool_calls'] = self._settings['max_tool_calls'] is None or self._settings['max_tool_calls'] > 1
                if self._settings['stream'] is True:
                    data['stream_options'] = {'include_usage': True, 'include_obfuscation': False}

            elif self._endpoint['api_flavor'] == "mistral":
                data = {
                    'model': self._settings['model'],
                    'messages': messages,
                    'tools': None if len(self.tools) == 0 else self.tools,
                    'tool_choice': self.tool_choice,
                    'temperature': self._settings['temperature'],
                    'top_p': self._settings['top_p'],
                    'max_tokens': self._settings['max_tokens'],
                    'response_format': self.response_format,
                    'n': self._settings['choices'],
                    'stream': self._settings['stream']
                }
                if self._settings['service_tier'] is not None:
                    data['service_tier'] = "standard_only" if self._settings['service_tier'] == "price" else "auto"
                if self._settings['reasoning_effort'] != "":
                    data['reasoning_effort'] = self._settings['reasoning_effort']
                if len(self.tools) > 0:
                    data['parallel_tool_calls'] = self._settings['max_tool_calls'] is None or self._settings['max_tool_calls'] > 1

            elif self._endpoint['api_flavor'] == "openrouter":
                data = {
                    'model': self._settings['model'],
                    'messages': messages,
                    'tools': None if len(self.tools) == 0 else self.tools,
                    'temperature': self._settings['temperature'],
                    'top_p': self._settings['top_p'],
                    'max_tokens': self._settings['max_tokens'],
                    'presence_penalty': self._settings['presence_penalty'],
                    'frequency_penalty': self._settings['frequency_penalty'],
                    'response_format': self.response_format,
                    'n': self._settings['choices'],
                    'stream': self._settings['stream']
                }
                if self._settings['service_tier'] is not None:
                    data['provider'] = {
                        'sort': self._settings['service_tier']
                    }
                    if self._settings['service_tier'] != "price":
                        data['service_tier'] = "ultrafast"
                if self._settings['reasoning_effort'] != "":
                    data['reasoning'] = {
                        'effort': self._settings['reasoning_effort'],
                        'exclude': False
                    }
                if len(self.tools) > 0:
                    data['tool_choice'] = self.tool_choice
                if self._settings['stream'] is True:
                    data['stream_options'] = {'include_usage': True}

            elif self._endpoint['api_flavor'] == "vllm":
                data = {
                    'model': self._settings['model'],
                    'messages': messages,
                    'tools': None if len(self.tools) == 0 else self.tools,
                    'temperature': self._settings['temperature'],
                    'top_p': self._settings['top_p'],
                    'max_tokens': self._settings['max_tokens'],
                    'presence_penalty': self._settings['presence_penalty'],
                    'frequency_penalty': self._settings['frequency_penalty'],
                    'response_format': self.response_format,
                    'n': self._settings['choices'],
                    'stream': self._settings['stream'],
                }
                if self._settings['reasoning_effort'] != "":
                    data['chat_template_kwargs'] = {'enable_thinking': self._settings['reasoning_effort'] != "none"}

                if len(self.tools) > 0:
                    data['tool_choice'] = self.tool_choice
                    data['parallel_tool_calls'] = self._settings['max_tool_calls'] is None or self._settings['max_tool_calls'] > 1
                if self._settings['stream'] is True:
                    data['stream_options'] = {'include_usage': True}

            else:
                message = f"Undefined API flavor '{self._endpoint['api_flavor']}'."
                pipe[1].send({'code': "ERROR", 'content': message})
                return

            if self._settings['temperature'] is None:
                del data['temperature']
            if self._settings['top_p'] is None:
                del data['top_p']
            for key in ['presence_penalty', 'frequency_penalty']:
                if self._settings[key] is None:
                    data.pop(key, None)

            completion = http_request(
                "POST",
                self._endpoint['api_url'],
                headers=headers,
                json=data,
                stream=self._settings['stream'],
                timeout=(
                    self._settings['timeout_connect'],
                    self._settings['timeout_read']
                ),
                cancel_event=self._completion_cancel,
                logger=self._logger
            )
            self.completion_response = completion

            if not self._settings['stream']:
                if completion.status_code != 200:
                    try:
                        response_str = completion.json()
                    except Exception:
                        response_str = completion.text.strip()
                    else:
                        while True:
                            if isinstance(response_str, dict):
                                if response_str.get('code') == completion.status_code:
                                    del response_str['code']
                                if len(response_str) == 1:
                                    response_str = response_str[list(response_str.keys())[0]]
                                else:
                                    break
                            else:
                                break

                    if len(str(response_str).strip()) == 0:
                        message = f"Received unexpected HTTP status code '{completion.status_code}'."
                    else:
                        message = f"Received unexpected HTTP status code '{completion.status_code}': {format_obj(response_str)}."

                    pipe[1].send({'code': "ERROR", 'content': message})
                else:
                    try:
                        json_data = completion.json()
                    except Exception as e:
                        message = f"Error while receiving completion: Failed to parse POST response as JSON: {repr(e)}"
                        pipe[1].send({'code': "ERROR", 'content': message})
                    else:
                        self._logger.debug(f"POST response: {format_obj(json_data)}.")
                        # usage
                        if 'usage' in json_data:
                            pipe[1].send({'code': "USAGE", 'content': json_data['usage']})
                        # choices
                        if 'choices' not in json_data:
                            # This typically triggers when providers are not using HTTP error codes to signal errors.
                            if 'error' in json_data and len(str(json_data['error'])) > 0:
                                if isinstance(json_data['error'], dict):
                                    message = json.dumps(json_data['error'], indent=2)
                                else:
                                    message = str(json_data['error'])
                            else:
                                message = "Expected POST response to contain key 'choices'."
                            message = f"Error while receiving completion: {message}"
                            pipe[1].send({'code': "ERROR", 'content': message})
                        elif not isinstance(json_data['choices'], list):
                            message = f"Error while receiving completion: Expected value of key 'choices' to be of type 'list' but got '{type(json_data['choices']).__name__}'."
                            pipe[1].send({'code': "ERROR", 'content': message})
                        elif len(json_data['choices']) == 0:
                            message = "Error while receiving completion: Expected list 'choices' to contain at least one element."
                            pipe[1].send({'code': "ERROR", 'content': message})
                        # finish_reason
                        else:
                            error = None
                            for choice in json_data['choices']:
                                if 'finish_reason' not in choice:
                                    error = "Expected choice to contain key 'finish_reason'."
                                elif choice['finish_reason'] not in [None, "stop", "tool_calls", "STOP", "end_turn"]:
                                    if 'error' in choice and len(str(choice['error'])) > 0:
                                        if isinstance(choice['error'], dict):
                                            error = f"\n{json.dumps(choice['error'], indent=2)}"
                                        else:
                                            error = str(choice['error'])
                                    else:
                                        error = f"Expected value of key 'finish_reason' to be in '{[None, 'stop', 'tool_calls', 'STOP', 'end_turn']}' but got '{choice['finish_reason']}'."
                                elif 'message' not in choice:
                                    error = "Expected choice to contain key 'message'."
                                elif not isinstance(choice['message'], dict):
                                    error = f"Expected value of key 'message' to be of type 'dict' but got '{type(choice['message']).__name__}'."
                                if error is not None:
                                    break
                            if error is not None:
                                pipe[1].send({'code': "ERROR", 'content': f"Error while receiving completion: {error}"})
                            else:
                                for i, choice in enumerate(json_data['choices']):
                                    completion_message = choice['message']
                                    if 'tool_calls' in completion_message and completion_message['tool_calls'] is None:
                                        del completion_message['tool_calls']
                                    pipe[1].send({'code': "COMPLETION", 'content': {'index': choice.get('index', i), 'delta': completion_message}})
                                pipe[1].send({'code': "ALL_CHUNKS_RECEIVED", 'content': ''})
                self._logger.debug("Finished completion thread.")
                return

        except HttpRequestCancelled:
            if self._completion_interrupt_external.is_set():
                message = "Interrupted completion."
                self._logger.debug(message)
                pipe[1].send({'code': "INTERRUPT", 'content': message})
            else:
                self._logger.debug("Cancelled completion after HTTP request was interrupted.")
        except Exception as e:
            message = str(e)
            if len(message) == 0:
                message = f"Failed to POST request: {type(e).__name__}."
            else:
                message = f"Failed to POST request: {repr(e)}."
            pipe[1].send({'code': "ERROR", 'content': message})

        else:
            decoded_buffer = ""
            undecoded_buffer = b""
            error = ""
            early_stop = False
            usage = None

            try:
                for chunk in completion.iter_content(chunk_size=1):
                    # self._logger.debug(f"Chunk: {format_obj(chunk)}.")
                    if early_stop is True:
                        break
                    decoded = False

                    # attempt to decode chunk
                    if chunk:
                        if len(undecoded_buffer) > 0:
                            try:
                                decoded_chunk = (undecoded_buffer + chunk).decode('utf-8')
                            except UnicodeDecodeError:
                                try:
                                    decoded_chunk = chunk.decode('utf-8')
                                except UnicodeDecodeError:
                                    undecoded_buffer += chunk
                                else:
                                    decoded = True
                                    self._logger.warn(f"Ignoring byte sequence '{undecoded_buffer}' after failure to decode it.")
                                    undecoded_buffer = b""
                            else:
                                decoded = True
                                undecoded_buffer = b""
                        else:
                            try:
                                decoded_chunk = chunk.decode('utf-8')
                            except UnicodeDecodeError:
                                undecoded_buffer += chunk
                            else:
                                decoded = True

                    # process all decoded lines
                    if decoded:
                        decoded_buffer += decoded_chunk
                        # self._logger.debug(f"{"\n" in decoded_buffer}: decoded_buffer: {decoded_buffer.replace("\n", "\\n")}")
                        while '\n' in decoded_buffer:
                            line, decoded_buffer = decoded_buffer.split('\n', 1)
                            line = line.rstrip('\r')
                            # self._logger.debug(f"line: {line}")
                            if line != "":
                                if line.find('data:') == 0:

                                    # end of response
                                    if line == 'data: [DONE]':
                                        # forward usage before end of process
                                        if self._endpoint['api_flavor'] in ["vllm", "openrouter"]:
                                            if usage is None:
                                                self._logger.warn("Expected to receive usage before [DONE] message.")
                                            else:
                                                pipe[1].send({'code': "USAGE", 'content': usage})
                                        self._logger.debug("Received [DONE] message.")
                                        pipe[1].send({'code': "ALL_CHUNKS_RECEIVED", 'content': ''})
                                    else:
                                        try:
                                            json_data = json.loads(line[6:])
                                        except Exception as e:
                                            self._logger.warn(f"Ignoring line '{line}' after failure to parse it as JSON: {repr(e)}")
                                        else:
                                            # unexpected finish reason
                                            if json_data.get('finish_reason') not in [None, "stop", "tool_calls", "STOP", "end_turn"]:
                                                # forward usage before end of process
                                                if self._endpoint['api_flavor'] in ["vllm", "openrouter"]:
                                                    if usage is None:
                                                        self._logger.warn("Expected to receive usage before [ERROR] message.")
                                                    else:
                                                        pipe[1].send({'code': "USAGE", 'content': usage})
                                                # extract potential error
                                                if 'error' in json_data and len(str(json_data['error'])) > 0:
                                                    if isinstance(json_data['error'], dict):
                                                        message = f"\n{json.dumps(json_data['error'], indent=2)}"
                                                    else:
                                                        message = str(json_data['error'])
                                                else:
                                                    message = f"Unexpected finish reason '{json_data.get('finish_reason')}'."
                                                message = f"Error while receiving completion: {message}"
                                                pipe[1].send({'code': "ERROR", 'content': message})
                                                early_stop = True
                                                break

                                            # extract usage
                                            if json_data.get('usage') is not None:
                                                if self._endpoint['api_flavor'] in ["vllm", "openrouter"]:
                                                    usage = json_data['usage']
                                                else:
                                                    pipe[1].send({'code': "USAGE", 'content': json_data['usage']})

                                            # extract choices
                                            for json_choice in json_data.get('choices', []):
                                                # unexpected finish reason
                                                if json_choice.get('finish_reason') not in [None, "stop", "tool_calls", "STOP", "end_turn"]:
                                                    # forward usage before end of process
                                                    if self._endpoint['api_flavor'] in ["vllm", "openrouter"]:
                                                        if usage is None:
                                                            self._logger.warn("Expected to receive usage before [ERROR] message.")
                                                        else:
                                                            pipe[1].send({'code': "USAGE", 'content': usage})
                                                    # extract potential error
                                                    if 'error' in json_data and len(str(json_data['error'])) > 0:
                                                        if isinstance(json_data['error'], dict):
                                                            message = f"\n{json.dumps(json_data['error'], indent=2)}"
                                                        else:
                                                            message = str(json_data['error'])
                                                    else:
                                                        message = f"Unexpected finish reason '{json_data.get('finish_reason')}'."
                                                    message = f"Error while receiving completion: {message}"
                                                    pipe[1].send({'code': "ERROR", 'content': message})
                                                    early_stop = True
                                                    break

                                                # forward non-empty delta
                                                if 'delta' in json_choice and json_choice['delta'] not in [{}, None]:
                                                    pipe[1].send({
                                                        'code': "COMPLETION",
                                                        'content': {
                                                            'index': json_choice.get('index', 0),
                                                            'delta': json_choice['delta']
                                                        }
                                                    })
                                            if early_stop:
                                                break
                                else:
                                    error += line
                else:
                    self._logger.debug("Received full POST response.")

                    if len(undecoded_buffer) > 0:
                        self._logger.warn(f"Ignoring byte sequence '{undecoded_buffer}' after failure to decode it.")

                    if len(decoded_buffer) > 0:
                        error += decoded_buffer

                    # forward remaining usage before end of process
                    if usage is not None and self._endpoint['api_flavor'] in ["vllm", "openrouter"]:
                        pipe[1].send({'code': "USAGE", 'content': usage})

                    # forward collected error
                    if error != "":
                        message = f"Error while receiving completion: {format_obj(error)}."
                        pipe[1].send({'code': "ERROR", 'content': message})
            except HttpRequestCancelled:
                if self._completion_interrupt_external.is_set():
                    message = "Interrupted completion."
                    self._logger.debug(message)
                    pipe[1].send({'code': "INTERRUPT", 'content': message})
                else:
                    self._logger.debug("Cancelled completion after HTTP request was interrupted.")
            except Exception as e:
                message = str(e)
                if len(message) == 0:
                    message = f"Error while receiving completion: {type(e).__name__}."
                else:
                    message = f"Error while receiving completion: {repr(e)}."
                pipe[1].send({'code': "ERROR", 'content': message})
            finally:
                completion.close()
                self._logger.debug("Connection closed.")

        self._logger.debug("Completion thread finished.")

    def save_usage(self, chunk, stamp_start, logs=None):
        stamp_stop = datetime.datetime.now(datetime.timezone.utc)

        def read_count(key, *fallbacks, optional=False):
            for path in (key,) + fallbacks:
                value = chunk['content']
                parts = path.split('.')
                for i, part in enumerate(parts):
                    if optional and value is None:
                        break
                    if not isinstance(value, dict):
                        location = '.'.join(parts[:i])
                        message = f"Expected a dictionary for key '{location}' in usage but got '{type(value).__name__}'."
                        if logs is not None:
                            logs.append(message)
                        self._logger.warn(message)
                        return None
                    if part not in value:
                        break
                    value = value[part]
                else:
                    if optional and value is None:
                        continue
                    if type(value) is not int or value < 0:
                        message = f"Expected a non-negative integer for key '{path}' in usage but got '{format_obj(value)}' of type '{type(value).__name__}'."
                        if logs is not None:
                            logs.append(message)
                        self._logger.warn(message)
                        return None
                    return value
            if optional:
                return None
            message = f"Received usage message that misses expected key '{key}'."
            if logs is not None:
                logs.append(message)
            self._logger.warn(message)
            return None

        usage = {
            'tokens_input': None,
            'tokens_input_cached': None,
            'tokens_input_uncached': None,
            'tokens_output': None,
            'tokens_output_reasoning': None,
            'tokens_total': None
        }
        # usage['api_type'] = "completions"
        # usage['api_endpoint'] = self._settings['endpoint']
        # usage['model_name'] = self._settings['model']
        usage['stamp_start'] = stamp_start.isoformat()
        usage['stamp_stop'] = stamp_stop.isoformat()
        usage['duration'] = (stamp_stop - stamp_start).total_seconds()

        if chunk is not None:
            data = chunk['content']
            if not isinstance(data, dict):
                message = f"Expected usage to be a dictionary but got '{type(data).__name__}'."
                if logs is not None:
                    logs.append(message)
                self._logger.warn(message)
            else:
                usage['tokens_input'] = read_count('prompt_tokens')
                if self._endpoint['api_flavor'] == "mistral":
                    usage['tokens_input_cached'] = read_count('prompt_tokens_details.cached_tokens', 'prompt_token_details.cached_tokens', 'num_cached_tokens', optional=True)
                else:
                    usage['tokens_input_cached'] = read_count('prompt_tokens_details.cached_tokens', optional=True)
                usage['tokens_output'] = read_count('completion_tokens')
                usage['tokens_output_reasoning'] = read_count('completion_tokens_details.reasoning_tokens', optional=True)
                usage['tokens_total'] = read_count('total_tokens')
                if usage['tokens_input'] is not None:
                    if usage['tokens_input_cached'] is not None and usage['tokens_input_cached'] > usage['tokens_input']:
                        message = f"Expected cached input tokens to be at most '{usage['tokens_input']}' but got '{usage['tokens_input_cached']}'."
                        if logs is not None:
                            logs.append(message)
                        self._logger.warn(message)
                        usage['tokens_input_cached'] = None
                    usage['tokens_input_uncached'] = usage['tokens_input'] - (usage['tokens_input_cached'] or 0)
                if usage['tokens_output'] is not None and usage['tokens_output_reasoning'] is not None and usage['tokens_output_reasoning'] > usage['tokens_output']:
                    message = f"Expected reasoning output tokens to be at most '{usage['tokens_output']}' but got '{usage['tokens_output_reasoning']}'."
                    if logs is not None:
                        logs.append(message)
                    self._logger.warn(message)
                    usage['tokens_output_reasoning'] = None

            # def clean_dict(d):
            #     cleaned = {}
            #     for key, value in d.items():
            #         if isinstance(value, dict):
            #             sub = clean_dict(value)
            #             if sub:
            #                 cleaned[key] = sub
            #         elif value is not None and value != 0:
            #             cleaned[key] = value
            #     return cleaned
            # tokens = clean_dict(chunk['content'])
            # for key in tokens:
            #     assert key not in usage, f"{key}"
            #     usage[key] = tokens[key]

        usage_str = json.dumps(usage, indent=2)
        self._logger.debug(f"Usage: {format_obj(usage_str)}.")

        return usage

    def parse_chunk(self, chunk, reasoning, text, tool_calls):
        assert isinstance(chunk, dict), f"Expected chunk content '{chunk}' to be of type 'dict' but got '{type(chunk).__name__}'."

        if self._settings['logger_debug_chunks']:
            self._logger.debug(f"Received chunk: {format_obj(chunk)}.")

        # chunk contains reasoning
        for key in ['reasoning', 'reasoning_content']:
            if chunk.get(key) not in ["", None]:
                if self._settings['logger_debug_chunks']:
                    self._logger.debug(f"Chunk contains '{key}'.")
                if not isinstance(chunk[key], str):
                    raise AssertionError(f"Expected value of key '{key}' to be of type 'str' but got '{type(chunk[key]).__name__}': {chunk}")
                reasoning += chunk[key]

        # chunk contains text
        if chunk.get('content') not in ["", None]:
            if self._settings['logger_debug_chunks']:
                self._logger.debug("Chunk contains 'content'.")

            if isinstance(chunk['content'], list):
                # this entire block is required solely for Mistral
                for item in chunk['content']:
                    if not isinstance(item, dict):
                        raise AssertionError(f"Expected type of item in value of key 'content' to be of type 'dict' but got '{type(item).__name__}': {chunk}")
                    if 'type' not in item:
                        raise AssertionError(f"Expected item in value of key 'content' to contain the key 'type': {chunk}")
                    if item['type'] not in ["thinking", "text"]:
                        raise AssertionError(f"Expected value of key 'type' in item of value of key 'content' to be 'thinking' or 'text': {chunk}")
                    if item['type'] == "text":
                        if 'text' not in item:
                            raise AssertionError(f"Expected item in value of key 'content' with type 'text' to contain the key 'text': {chunk}")
                        if not isinstance(item['text'], str):
                            raise AssertionError(f"Expected value of key 'text' in item of value of key 'content' to be of type 'str' but got '{type(item['text']).__name__}': {chunk}")
                        text += item['text']
                    else:
                        if 'thinking' not in item:
                            raise AssertionError(f"Expected item in value of key 'content' with type 'thinking' to contain the key 'thinking': {chunk}")
                        if not isinstance(item['thinking'], list):
                            raise AssertionError(f"Expected value of key 'thinking' in item of value of key 'content' to be of type 'list' but got '{type(item['thinking']).__name__}': {chunk}")
                        for sub_item in item['thinking']:
                            if not isinstance(sub_item, dict):
                                raise AssertionError(f"Expected type of item in value of key 'thinking' in item of value of key 'content' to be of type 'dict' but got '{type(sub_item).__name__}': {chunk}")
                            if 'type' not in sub_item:
                                raise AssertionError(f"Expected item in value of key 'thinking' in value of key 'content' to contain the key 'type': {chunk}")
                            if sub_item['type'] != "text":
                                raise AssertionError(f"Expected value of key 'type' in value of key 'thinking' in item of value of key 'content' to be 'thinking' or 'text': {chunk}")
                            if 'text' not in sub_item:
                                raise AssertionError(f"Expected item in value of key 'thinking' in value of key 'content' with type 'text' to contain the key 'text': {chunk}")
                            if not isinstance(sub_item['text'], str):
                                raise AssertionError(f"Expected value of key 'text' in value of key 'thinking' in item of value of key 'content' to be of type 'str' but got '{type(sub_item['text']).__name__}': {chunk}")
                            reasoning += sub_item['text']
            elif not isinstance(chunk['content'], str):
                raise AssertionError(f"Expected value of key 'content' to be of type 'str' but got '{type(chunk['content']).__name__}': {chunk}")
            else:
                text += chunk['content']

        # chunk contains tool-call
        if chunk.get('tool_calls') not in [[], "", None]:
            if self._settings['logger_debug_chunks']:
                self._logger.debug("Chunk contains 'tool_calls'.")
            if not isinstance(chunk['tool_calls'], list):
                raise AssertionError(f"Expected value of key 'tool_calls' to be of type 'list' but got '{type(chunk['tool_calls']).__name__}': {chunk}")
            if self._settings['logger_debug_chunks']:
                self._logger.debug(f"Chunk contains '{len(chunk['tool_calls'])}' toll call{'' if len(chunk['tool_calls']) == 1 else 's'}.")
            for i in range(len(chunk['tool_calls'])):
                if self._settings['logger_debug_chunks']:
                    self._logger.debug(f"Handling tool-call '{i}'")
                if isinstance(chunk['tool_calls'][i].get('index'), int) and isinstance(chunk['tool_calls'][i].get('function'), dict):
                    if isinstance(chunk['tool_calls'][i].get('id'), str) and len(chunk['tool_calls'][i]['id']) > 0 and isinstance(chunk['tool_calls'][i]['function'].get('name'), str) and len(chunk['tool_calls'][i]['function']['name']) > 0:
                        if len(tool_calls) == chunk['tool_calls'][i]['index']:
                            if self._settings['logger_debug_chunks']:
                                self._logger.debug(f"Appending new tool-call with index '{chunk['tool_calls'][i]['index']}'.")
                            tool_calls.append({'id': chunk['tool_calls'][i]['id'], 'name': chunk['tool_calls'][i]['function']['name'], 'arguments': ""})
                        else:
                            raise AssertionError(f"Expected value of key 'index' in value of key 'tool_calls' to be '{len(tool_calls)}' but got '{chunk['tool_calls'][i]['index']}'.")
                    if chunk['tool_calls'][i]['function'].get('arguments') not in ["", None]:
                        if chunk['tool_calls'][i]['index'] < len(tool_calls):
                            if self._settings['logger_debug_chunks']:
                                self._logger.debug(f"Appending arguments to tool-call with index '{chunk['tool_calls'][i]['index']}'.")
                            tool_calls[chunk['tool_calls'][i]['index']]['arguments'] += chunk['tool_calls'][i]['function']['arguments']
                        else:
                            raise AssertionError(f"Expected value of key 'index' in value of key 'tool_calls' to be smaller '{len(tool_calls)}' but got '{chunk['tool_calls'][i]['index']}'.")
                elif set(chunk['tool_calls'][i].keys()) == {'id', 'type', 'function'}:
                    assert isinstance(chunk['tool_calls'][i]['id'], str) and len(chunk['tool_calls'][i]['id']) > 0, f"Expected value of key 'id' in value of key 'tool_calls' to be a non-empty string but got '{chunk['tool_calls'][i]['id']}'."
                    assert chunk['tool_calls'][i]['type'] == "function", f"Expected value of key 'id' in value of key 'tool_calls' to be 'function' but got '{chunk['tool_calls'][i]['type']}'."
                    assert isinstance(chunk['tool_calls'][i]['function'], dict), f"Expected value of key 'id' in value of key 'tool_calls' to be dictionary but got '{chunk['tool_calls'][i]['function']}'."
                    assert isinstance(chunk['tool_calls'][i]['function']['name'], str) and len(chunk['tool_calls'][i]['function']['name']) > 0, f"Expected value of key 'name' in value of key 'function' to be a non-empty string but got '{chunk['tool_calls'][i]['function']['name']}'."
                    assert isinstance(chunk['tool_calls'][i]['function']['arguments'], str), f"Expected value of key 'arguments' in value of key 'function' to be a non-empty string but got '{chunk['tool_calls'][i]['function']['arguments']}'."
                    tool_calls.append({'id': chunk['tool_calls'][i]['id'], 'name': chunk['tool_calls'][i]['function']['name'], 'arguments': chunk['tool_calls'][i]['function']['arguments']})
                else:
                    raise AssertionError(f"Expected value of key 'tool_calls' to either contain the fields 'index' and 'function', or 'id', 'type' and 'function', but got {list(chunk['tool_calls'][i].keys())}.")

        return reasoning, text, tool_calls

    def finalize_choice(self, response_type, reasoning, text, tool_calls, logs):
        # move reasoning to text when completion contains reasoning only
        if reasoning != "" and len(tool_calls) == 0 and text == "":
            self._logger.warn("Completion contains nothing but reasoning. Interpreting reasoning content as text-completion.")
            text = reasoning
            reasoning = ""

        # extract tool-calls from text
        if len(tool_calls) == 0 and response_type not in ["text", "auto", "json"]:
            text, tool_calls, logs = self.extract_tool(text=text, tool_calls=tool_calls, logs=logs)

        # extract JSON from text
        if response_type == "json":
            try:
                dict_extracted = json.loads(text)
            except Exception:
                dict_extracted = extract_json(text, first_over_longest=False)
                if dict_extracted is not None:
                    if "\n" in text:
                        text_str = f"\n{text}"
                    else:
                        text_str = text
                    logs.append(f"Extracted JSON {format_obj(dict_extracted)} from invalid text-completion: '{text_str}'.")
                    self._logger.warn(logs[-1])
                    text = json.dumps(dict_extracted, indent=2)
            else:
                text = json.dumps(dict_extracted, indent=2)

        # ensure tool-call arguments are valid and extract them if not
        for i, tool in enumerate(tool_calls):
            if tool['arguments'] == "":
                tool_calls[i]['arguments'] = r"{}"
            else:
                try:
                    parameters = json.loads(tool['arguments'])
                except Exception:
                    parameters = extract_json(tool['arguments'], first_over_longest=False)
                    if parameters is not None:
                        if "\n" in tool['arguments']:
                            text_str = f"\n{tool['arguments']}"
                        else:
                            text_str = tool['arguments']
                        logs.append(f"Extracted JSON {format_obj(parameters)} from invalid tool-call arguments: '{text_str}'.")
                        self._logger.warn(logs[-1])
                        tool_calls[i]['arguments'] = json.dumps(parameters, indent=2)
                else:
                    tool_calls[i]['arguments'] = json.dumps(parameters, indent=2)

        # ensure valid tool names
        tool_calls, logs = self.clean_tool_calls(tool_calls=tool_calls, logs=logs)

        return reasoning, text, tool_calls, logs

    def extract_tool(self, text, tool_calls, logs):
        first_text_call = extract_json(text, first_over_longest=True)
        if first_text_call is not None:
            if 'name' in first_text_call and 'arguments' in first_text_call:
                if "\n" in text:
                    text_str = f"\n{text}"
                else:
                    text_str = text
                logs.append(f"Extracted tool-call {format_obj(first_text_call)} from invalid text-completion: '{text_str}'.")
                self._logger.warn(logs[-1])
                text = text.replace(first_text_call, "")
                if 'id' in first_text_call:
                    first_text_call['id'] = first_text_call['id']
                else:
                    logs.append("Generating missing ID for extracted tool-call.")
                    self._logger.warn(logs[-1])
                    made_up_id = self.get_clock().now().seconds_nanoseconds()
                    made_up_id = f"{made_up_id[0]}_{made_up_id[1]}"
                    first_text_call['id'] = made_up_id
                first_text_call['arguments'] = json.dumps(first_text_call['arguments'], indent=2)
                tool_calls.append(first_text_call)

        return text, tool_calls, logs

    def clean_tool_calls(self, tool_calls, logs):
        # I experienced OpenAI referring to undefined function names such that they contain special characters (e.g. 'assistant.tell_joke' but got 'tell_joke').
        # Meanwhile, responding to such a function would cause the completion to trigger an 'invalid function name' error due to the illegal use of special characters.
        # Therefore, we remove special characters here, establish a legal function name before letting the self correction routines check validity w.r.t. the defined JSON Schemas.
        for i, call in enumerate(tool_calls):
            if not re.match('^[a-zA-Z0-9_-]{1,64}$', call['name']):
                tool_calls[i]['name'] = re.sub(r"[^a-zA-Z0-9_-]", "", call['name'])
                tool_calls[i]['name'] = tool_calls[i]['name'][:64]
                logs.append(f"Renaming tool-call with invalid name '{call['name']}' to '{tool_calls[i]['name']}'.")
                self._logger.warn(logs[-1])
        return tool_calls, logs

    def validate_completion(self, reasoning, text, tool_calls, logs, add_to_context, choice_index):
        def print_unvalidated_tool(dictionary):
            dictionary = copy.deepcopy(dictionary)
            try:
                dictionary['arguments'] = json.loads(dictionary['arguments'])
            except Exception:
                pass
            return json.dumps(dictionary, indent=2)

        choice_str = "" if choice_index is None else f" - Choice ID '{choice_index}' ('{choice_index + 1}' of '{self._settings['choices']}')"

        # log
        if self._settings['logger_info_completion']:
            if sum([reasoning != "", text != "", len(tool_calls) > 0]) > 1:
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Mixed-completion{escape['end']}{choice_str}:\n"
                if reasoning != "":
                    response_msg += f"\n{escape['yellow']}{escape['bold']}>{escape['end']} Reasoning\n{escape['yellow']}{escape['bold']}'{escape['end']}\n{reasoning}\n{escape['yellow']}{escape['bold']}'{escape['end']}\n"
                if text != "":
                    response_msg += f"\n{escape['cyan']}{escape['bold']}>{escape['end']} Text\n{escape['cyan']}{escape['bold']}'{escape['end']}\n{text}\n{escape['cyan']}{escape['bold']}'{escape['end']}\n"
                if len(tool_calls) > 0:
                    tool_msg = ",\n".join([f"{(str(i) + ': ') if len(tool_calls) > 1 else ''}{print_unvalidated_tool(tool)}" for i, tool in enumerate(tool_calls)])
                    if len(tool_calls) > 1:
                        tool_msg = f"[{tool_msg}]"
                    response_msg += f"\n{escape['white']}{escape['bold']}>{escape['end']} Tool-call{'' if len(tool_calls) == 1 else 's'}\n{tool_msg}\n"
            elif reasoning != "":
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Reasoning-completion{escape['end']}{choice_str}:\n{escape['yellow']}{escape['bold']}'{escape['end']}\n{reasoning}\n{escape['yellow']}{escape['bold']}'{escape['end']}"
            elif text != "":
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Text-completion{escape['end']}{choice_str}:\n{escape['cyan']}{escape['bold']}'{escape['end']}\n{text}\n{escape['cyan']}{escape['bold']}'{escape['end']}"
            elif len(tool_calls) > 0:
                tool_msg = "\n".join([f"{(str(i) + ': ') if len(tool_calls) > 1 else ''}{print_unvalidated_tool(tool)}" for i, tool in enumerate(tool_calls)])
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Tool-completion{escape['end']}{choice_str}:\n{tool_msg}"
            else:
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Malformed-completion{escape['end']}{choice_str}:\n> Reasoning: {reasoning}\n> Text: {text}\n> Tool-calls: {tool_calls}\n"
            self._logger.info(response_msg)

        # construct message
        message = {}
        message['role'] = "assistant"
        if text == "":
            message['content'] = None
        else:
            message['content'] = text
        if len(tool_calls) > 0:
            message['tool_calls'] = [{} for _ in range(len(tool_calls))]
        for i, call in enumerate(tool_calls):
            message['tool_calls'][i]['type'] = "function"
            message['tool_calls'][i]['id'] = call['id']
            message['tool_calls'][i]['function'] = {}
            message['tool_calls'][i]['function']['name'] = call['name']
            message['tool_calls'][i]['function']['arguments'] = call['arguments']

        # validate message
        try:
            self.check_message_validity(message)
        except CustomException as e:
            logs.append(f"Unexpected error in validity check of completion '{message}': {e}")
            self._logger.warn(logs[-1])

        # add message to context
        if add_to_context:
            self.messages.append(message)
            self._logger.info("Completion added to context.")
            self._logger.debug(f"Completion added to context: {format_obj(message)}.")
        else:
            self._logger.debug(f"Completion not added to context: {format_obj(message)}.")

        return logs

    def heal_completion(self, response_type, text, tool_calls, logs):
        is_valid = True

        # create generic correction response # TODO have a single correction response rather than number-of-tools-calls + 1 single messages

        correction_messages = []
        tool_call_is_valid_default_correction = "This tool-call is valid and does not require any correction."
        for i, call in enumerate(tool_calls):
            correction_messages.append({})
            correction_messages[-1]['role'] = "tool"
            correction_messages[-1]['tool_call_id'] = call['id']
            correction_messages[-1]['content'] = tool_call_is_valid_default_correction
        correction_messages.append({})
        correction_messages[-1]['role'] = "user"
        correction_messages[-1]['content'] = "Your response is invalid and will be ignored. Please correct it based on the provided error messages and try again!"

        # test error cases

        # error case: tool use when there should not be any tool use
        if (len(self.tools) == 0 or response_type == "text") and len(tool_calls) > 0:
            is_valid = False
            logs.append(f"Completion contains a tool-call despite {'no tools being defined' if len(self.tools) == 0 else 'only text was requested'}.")
            for i, message in enumerate(correction_messages):
                if 'tool_call_id' in message:
                    correction_messages[i]['content'] = "Your response must not contain any tool-call, but only text content."

        # error case: tool-choice "use specific function" was violated
        if len(self.tools) > 0 and response_type not in ["text", "auto", "always", "json"]:
            valid_ids = []
            invalid_ids_names = {}
            for c in tool_calls:
                if c['name'] == response_type:
                    valid_ids.append(c['id'])
                else:
                    invalid_ids_names[c['id']] = c['name']
            if len(valid_ids) == 0:
                is_valid = False
                logs.append(f"Completion does not contain required tool-call '{response_type}'.")
                correction_messages[-1]['content'] = f"Your response must contain a tool-call of '{response_type}'. Text content is allowed, but the tool-call is required."
            for i, message in enumerate(correction_messages):
                if message['role'] == "tool" and message['tool_call_id'] not in valid_ids:
                    is_valid = False
                    logs.append(f"Completion contains tool-call '{invalid_ids_names[message['tool_call_id']]}' despite tool-choice being set to '{response_type}'.")
                    correction_messages[i]['content'] = f"Your response must contain the tool-call '{response_type}'. Text content is allowed, but other tool-calls are not."

        # error case: exceeding maximum number of tool-calls per response
        if self._settings['max_tool_calls'] is not None and len(tool_calls) > self._settings['max_tool_calls']:
            is_valid = False
            logs.append(f"Completion contains '{len(tool_calls)}' tool-calls ({[c['name'] for c in tool_calls]}), but the maximum number of tool-calls allowed per completion is '{self._settings['max_tool_calls']}'.")
            for i, message in enumerate(correction_messages):
                if 'tool_call_id' in message:
                    correction_messages[i]['content'] = f"Your response must contain at most {self._settings['max_tool_calls']} tool-call{'' if self._settings['max_tool_calls'] == 1 else 's'}, but yours contains {len(tool_calls)} tool-calls. Please filter accordingly and try again!"

        # error case: custom tool-choice "always" was violated
        if response_type == "always" and len(tool_calls) == 0:
            is_valid = False
            logs.append("Completion does not contain a tool-call despite tool-choice being set to value 'always'.")
            for i, message in enumerate(correction_messages):
                if 'tool_call_id' not in message:
                    correction_messages[i]['content'] = "Please express your last message in a tool-call instead of a text response!"

        # error case: function call violates JSON Schema
        for call in tool_calls:
            for i, message in enumerate(correction_messages):
                if 'tool_call_id' in message:
                    if call['id'] == message['tool_call_id']:
                        if message['content'] == tool_call_is_valid_default_correction:
                            valid, reason, logs = self.validate_tool_call(tool_call=call, logs=logs)
                            if not valid:
                                is_valid = False
                                correction_messages[i]['content'] = reason
                        else:
                            self._logger.debug(f"Skipping JSON Schema based validity check of tool-call '{call['name']}' as it is already considered invalid by some previous filter.")

        # error case: text response cannot be parsed as JSON despite JSON-mode being activated
        if response_type == "json":
            try:
                json.loads(text)
            except Exception as e:
                is_valid = False
                logs.append(f"Expected text-completion to be JSON-compliant: {repr(e)}")
                correction_messages[-1]['content'] = "Your response cannot be parsed as JSON. Please try again and respond only with valid JSON and no additional text."
            else:
                self._logger.debug("Text-completion parses as JSON.")

        return is_valid, correction_messages, logs

    def validate_tool_call(self, tool_call, logs):
        success = True
        reason = None

        call_name = tool_call.get('name')
        call_args = tool_call.get('arguments')

        if call_name is None or call_args is None:
            success = False
            logs.append("Completion contains a tool-call that that misses the keys 'name' and/or 'arguments'.")
            reason = "Your response contains an invalid tool-call. A tool-call must contain the keys 'name' and 'arguments'."
        else:
            matched = next(
                (tool for tool in self.tools if tool.get('type') == "function" and tool.get("function", {}).get('name') == call_name),
                None
            )

            if matched is None:
                success = False
                logs.append("Completion contains a tool-call that cannot be associated with any defined tool.")
                reason = "Your response contains a tool-call that cannot be associated with any of the defined tools."
            else:
                schema = matched["function"].get("parameters", {})
                try:
                    arguments = json.loads(call_args)
                except json.JSONDecodeError as e:
                    success = False
                    logs.append(f"Completion contains a tool-call with key 'arguments' that cannot be parsed as JSON: {e.msg}")
                    reason = f"Your response contains a tool-call of which the arguments cannot be parsed as JSON: {e.msg}"
                else:
                    if JSONSCHEMA_AVAILABLE:
                        validator = _JSONSCHEMA.Draft7Validator(schema)
                        errors = sorted(validator.iter_errors(arguments), key=lambda e: e.path)
                        if errors:
                            success = False
                            logs.append(f"Completion contains a tool-call that violates the JSON Schema: {errors[0].message}")
                            reason = f"Your response contains a tool-call that violates the JSON Schema: {errors[0].message}"
                    else:
                        self._logger.warn("Tool-call cannot be validated against tool definitions. Install 'jsonschema' (pip install jsonschema) to support full toll-call validation.", once=True)

        if success:
            self._logger.debug("Tool-call is valid.")

        return success, reason, logs

    def post_process_completion(self, response_type, choices, is_valid, correction, usage, logs):
        n = self._settings['choices']

        if not is_valid:
            error_log_i = len(logs) - 1
            if self.messages != self.context_dump:
                self.messages = self.context_dump
                self._logger.info("Restored original context after invalid completion.")
        elif correction:
            self._logger.debug("Completion is valid after automatic correction.")
            # current context = original context + (new message) + (invalid completion + correction) * n + valid completion
            num_messages_after_correction = len(self.messages)
            num_removed = len(self.messages) - len(self.new_messages) - 1 if self.reset_context else len(self.messages) - len(self.context_dump) - len(self.new_messages) - 1
            self.messages = self.new_messages + [self.messages[-1]] if self.reset_context else self.context_dump + self.new_messages + [self.messages[-1]]
            assert len(self.messages) == num_messages_after_correction - num_removed, f"Expected context to contain '{num_messages_after_correction - num_removed}' messages after removing corrections but it contains '{len(self.messages)}'."
            self._logger.info(f"Removed '{num_removed}' correction-related message{'' if num_removed == 1 else 's'} from context.")
        else:
            num_expected = len(self.new_messages) if self.reset_context else len(self.context_dump) + len(self.new_messages)
            if n == 1:
                num_expected += 1
            assert len(self.messages) == num_expected, f"Expected context to contain '{num_expected}' messages after completion without corrections but it contains '{len(self.messages)}'."

        success = is_valid

        completion = {}
        if usage is not None:
            assert 'duration' in usage, str(usage)
            completion = {'usage': usage}

        choice_dicts = []
        for c in choices:
            choice_logs = logs if n == 1 else c['logs']
            choice = self.build_choice_dict(
                response_type=response_type,
                reasoning=c['reasoning'],
                text=c['text'],
                tool_calls=c['tool_calls'],
                logs=choice_logs
            )
            if n > 1 and len(choice_logs) > 0:
                choice['logs'] = choice_logs
            choice_dicts.append(choice)
        if n == 1 and len(choice_dicts) == 1:
            completion.update(choice_dicts[0])
        elif len(choice_dicts) > 0:
            completion['choices'] = choice_dicts

        if is_valid:
            if correction:
                correction_str = " after automatic correction"
            else:
                correction_str = ""

            if n == 1:
                if sum([completion.get('reasoning', "") != "", completion.get('text', "") != "", len(completion.get('tools', [])) > 0]) > 1:
                    type_str = "mixed"
                elif 'reasoning' in completion:
                    type_str = "reasoning"
                elif 'text' in completion:
                    type_str = "text"
                elif 'tools' in completion:
                    type_str = "tool"
                else:
                    raise RuntimeError

                if usage['tokens_output'] is not None:
                    logs.append(f"Generated {type_str}-completion with '{usage['tokens_output']}' token{'' if usage['tokens_output'] == 1 else 's'} in '{usage['duration']:.3f}s'{correction_str}.")
                else:
                    logs.append(f"Generated {type_str}-completion in '{usage['duration']:.3f}s'{correction_str}.")
            else:
                if usage['tokens_output'] is not None:
                    logs.append(f"Generated '{n}' completions with '{usage['tokens_output']}' token{'' if usage['tokens_output'] == 1 else 's'} in '{usage['duration']:.3f}s'{correction_str}.")
                else:
                    logs.append(f"Generated '{n}' completions in '{usage['duration']:.3f}s'{correction_str}.")

            completion['logs'] = logs
            message = logs[-1]

            if n == 1:
                for parser in self._settings['parser']:
                    if self._completion_interrupt_external.is_set():
                        raise ClientInterrupt("Interrupted prompt via interrupt function.")
                    success, message, completion, allow_retry = self.execute_parser(
                        path_or_name=parser,
                        success=success,
                        message=message,
                        completion=completion
                    )
                    if not success:
                        if self.messages != self.context_dump:
                            self.messages = self.context_dump
                            self._logger.info("Restored original context after failed parser.")
                        if not allow_retry:
                            raise UnrecoverableError(message)
                        break
            else:
                for i, choice in enumerate(completion['choices']):
                    if self._completion_interrupt_external.is_set():
                        raise ClientInterrupt("Interrupted prompt via interrupt function.")
                    parsed_choice = copy.deepcopy(choice)
                    parsed_choice.setdefault('logs', [])
                    for parser in self._settings['parser']:
                        success, message, parsed_choice, allow_retry = self.execute_parser(
                            path_or_name=parser,
                            success=success,
                            message=message,
                            completion=parsed_choice
                        )
                        if not success:
                            if self.messages != self.context_dump:
                                self.messages = self.context_dump
                                self._logger.info("Restored original context after failed parser.")
                            if not allow_retry:
                                raise UnrecoverableError(message)
                            break
                    if parsed_choice['logs'] == []:
                        del parsed_choice['logs']
                    completion['choices'][i] = parsed_choice
                    if not success:
                        break
        else:
            completion['logs'] = logs
            message = logs[error_log_i]

        return success, message, completion

    def build_choice_dict(self, response_type, reasoning, text, tool_calls, logs):
        choice = {}
        if reasoning is not None:
            choice['reasoning'] = reasoning
        if len(tool_calls) > 0:
            choice['tools'] = []
        for call in tool_calls:
            if call['arguments'] == "":  # fix empty arguments (e.g. Claude does that)
                logs.append(f"Fixing empty arguments of tool-call '{call['name']}' to empty dictionary.")
                self._logger.debug(logs[-1])
                call['arguments'] = r"{}"
            call['arguments'] = json.loads(call['arguments'])
            function = next((tool['function'] for tool in self.tools if tool.get('type') == "function" and tool['function']['name'] == call['name']), {})
            pending = [(call['arguments'], function.get('parameters', {}))]
            while pending:
                values, definition = pending.pop()
                if not isinstance(values, dict) or 'properties' not in definition:
                    continue
                properties = definition['properties']
                keys = [key for key in values if key in properties]
                expected = [key for key in properties if key in values]
                if keys != expected:
                    logs.append(f"Expected argument order {expected} for tool-call '{call['name']}', but got {keys}.")
                    self._logger.warn(logs[-1])
                    break
                pending.extend((values[key], properties[key]) for key in keys if isinstance(values[key], dict))
            choice['tools'].append(call)
        if text is not None:
            if response_type == "json":
                text = json.loads(text)
            choice['text'] = text
        return choice

    def execute_parser(self, path_or_name, success, message, completion):
        # resolve path
        custom_path = os.path.abspath(os.path.expanduser(path_or_name))
        if os.path.isfile(custom_path):
            self._logger.debug(f"Executing custom completion parser '{custom_path}'.")
            file_path = custom_path
        elif os.path.isfile(f"{custom_path}.py"):
            custom_path = f"{custom_path}.py"
            self._logger.debug(f"Executing custom completion parser '{custom_path}'.")
        else:
            default_path = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "parser", path_or_name)
            if os.path.isfile(default_path):
                self._logger.debug(f"Executing packaged completion parser '{default_path}'.")
                file_path = default_path
            elif os.path.isfile(f"{default_path}.py"):
                default_path = f"{default_path}.py"
                self._logger.debug(f"Executing packaged completion parser '{default_path}'.")
                file_path = default_path
            else:
                raise UnrecoverableError(f"Parser '{custom_path}' does not exist.")

        parser_executed = False
        allow_retry = True

        # import
        try:
            spec = importlib.util.spec_from_file_location(f"_dynamic_{uuid.uuid4().hex}", file_path)
            if spec is None or spec.loader is None:
                raise CustomException("Failed to load module.")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if not hasattr(module, "parse"):
                raise CustomException("Function 'parse' is not defined.")
        except CustomException as e:
            import_error = str(e)
            self._logger.debug(f"Failed to import completion parser '{file_path}': {import_error}")
        except Exception as e:
            import_error = repr(e)
            self._logger.debug(f"Failed to import completion parser '{file_path}': {import_error}")
        else:
            # execute
            try:
                response = module.parse(self, success, message, completion)
            except UnrecoverableError as e:
                message = f"Failed to execute completion parser '{file_path}': {e}"
                allow_retry = False
            except Exception as e:
                message = f"Failed to execute completion parser '{file_path}': {repr(e)}"
            else:
                parser_executed = True

        # validate response
        if parser_executed:
            self._logger.debug(f"Executed completion parser '{file_path}'.")
            try:
                assert_type_value(obj=response, type_or_value=tuple, name="completion parser response")
                assert_log(expression=len(response) == 3, message=f"Expected completion parser response to be tuple of length '3' but got tuple of length '{len(response)}'.")
                success, message, completion = response
                assert_type_value(obj=success, type_or_value=bool, name="first element in completion parser response")
                assert_type_value(obj=message, type_or_value=str, name="second element in completion parser response")
                assert_type_value(obj=completion, type_or_value=dict, name="third element in completion parser response")
                assert_log(expression='logs' in completion, message="Expected completion parser response dictionary to contain key 'logs'.")
                assert_type_value(obj=completion['logs'], type_or_value=list, name="value of key 'logs' in completion parser response")
            except UnrecoverableError as e:
                success = False
                message = f"Failed to execute completion parser '{file_path}': {e}"
                allow_retry = False
        else:
            success = False

        return success, message, completion, allow_retry

    # Callbacks

    def prompt(self, text, reset_context, response_type):
        self._completion_cancel.clear()
        self._completion_interrupt_external.clear()
        self._completion_finished.clear()
        self.is_prompting = True

        try:
            # parse arguments
            assert_type_value(obj=text, type_or_value=[str, dict, list, None], name="argument 'text'")
            assert_type_value(obj=reset_context, type_or_value=bool, name="argument 'reset_context'")
            response_choices = ["none", "text", "json", "auto"] + (["always"] if len(self.tools) > 0 else []) + [f['function']['name'] for f in self.tools]
            assert_type_value(obj=response_type, type_or_value=response_choices, name="argument 'response_type'")
            assert_log(expression=response_type != "none" or reset_context or text is not None, message="A prompt must either alter the context or trigger a chat completion.")
        except BaseException:
            self.is_prompting = False
            self._completion_finished.set()
            raise

        if self._completion_interrupt_external.is_set():
            self.is_prompting = False
            self._completion_finished.set()
            raise ClientInterrupt("Interrupted prompt via interrupt function.")

        # save context for resetting
        self.context_dump = copy.deepcopy(self.messages)
        self.reset_context = reset_context

        # set context
        if reset_context or text is not None:
            if text is None:
                self.new_messages = []
            elif isinstance(text, dict):
                self.new_messages = [text]
            elif isinstance(text, list):
                self.new_messages = []
                for item in text:
                    if isinstance(item, dict):
                        self.new_messages.append(item)
                    else:
                        awaited_tools = self.get_awaited_tools()[2]
                        if len(awaited_tools) > 0:
                            self.new_messages.append({'role': "tool", 'tool_call_id': awaited_tools[0], 'content': item})
                        else:
                            self.new_messages.append({'role': "user", 'content': [{'type': "text", 'text': item}]})
            elif reset_context:
                self.new_messages = [{'role': "user", 'content': [{'type': "text", 'text': text}]}]
            else:
                awaited_tools = self.get_awaited_tools()[2]
                if len(awaited_tools) > 0:
                    self.new_messages = [{'role': "tool", 'tool_call_id': awaited_tools[0], 'content': text}]
                else:
                    self.new_messages = [{'role': "user", 'content': [{'type': "text", 'text': text}]}]
            success, message = self.set_context(mode="reset" if reset_context else "insert", messages=self.new_messages, index=0, reverse_indexing=True)
            if success:
                if self._completion_interrupt_external.is_set():
                    self.messages = self.context_dump
                    self.is_prompting = False
                    self._completion_finished.set()
                    raise ClientInterrupt("Interrupted prompt via interrupt function.")
                if response_type == "none":
                    self.is_prompting = False
                    self._completion_finished.set()
                    return True, message, None
            else:
                self.is_prompting = False
                self._completion_finished.set()
                raise UnrecoverableError(message)
        else:
            self.new_messages = []

        # prevent completion while a tool response is awaited (OpenAI allows this actually)
        awaited_tools = self.get_awaited_tools()[2]
        num_awaited = len(awaited_tools)
        if num_awaited > 0:
            if self.messages != self.context_dump:
                self.messages = self.context_dump
                self._logger.info("Restored original context after attempt to trigger completion with awaited tools.")
            message = f"Cannot trigger completion while '{num_awaited}' tool response{' is' if num_awaited == 1 else 's are'} awaited: {awaited_tools}"
            self.is_prompting = False
            self._completion_finished.set()
            raise UnrecoverableError(message)

        # prevent completion when context is empty
        if len(self.messages) == 0:
            if self.messages != self.context_dump:
                self.messages = self.context_dump
                self._logger.info("Restored original context after attempt to trigger completion with empty context.")
            message = "Cannot trigger completion when context is empty."
            self.is_prompting = False
            self._completion_finished.set()
            raise UnrecoverableError(message)

        success, message = self.set_context(mode="reset", messages=self.messages, index=0, reverse_indexing=True)
        if not success:
            if self.messages != self.context_dump:
                self.messages = self.context_dump
                self._logger.info("Restored original context after failed attempt to set context.")
            self.is_prompting = False
            self._completion_finished.set()
            # raise UnrecoverableError(message) # failure cause can be syntax error, which is not resolvable via retry
            return False, message, None # failure cause can be failed download, which is resolvable via retry

        self.log_prompt(mode="reset" if reset_context else "add", response_type=response_type, num_added=len(self.new_messages))

        try:
            response = self.generate_completion(response_type)
            if self._completion_interrupt_external.is_set():
                raise ClientInterrupt("Interrupted prompt via interrupt function.")
        except BaseException as e:
            self._completion_cancel.set()
            if self.messages != self.context_dump:
                self.messages = self.context_dump
                message = str(e)
                if len(message) > 0:
                    self._logger.info(f"Restored original context after receiving '{type(e).__name__}': {message}")
                else:
                    self._logger.info(f"Restored original context after receiving '{type(e).__name__}'.")
            raise
        finally:
            self._completion_finished.set()
            self.is_prompting = False

        return response

    def interrupt(self):
        if not self.is_prompting:
            message = "There is no completion in progress that could be interrupted."
            self._logger.info(message)
            return True, message

        self._logger.info("Interrupting completion.")

        stamp = time.perf_counter()

        self._completion_interrupt_external.set()
        self._completion_cancel.set()

        if self.completion_response is not None:
            try:
                self.completion_response.close()
            except Exception as e:
                self._logger.warn(f"Failed to close HTTP response while interrupting completion: {repr(e)}")

        while not self._completion_finished.wait(timeout=0.05):
            self._logger.debug("Waiting until completion is interrupted.", throttle=1.0, skip_first=True)
            duration = time.perf_counter() - stamp
            if duration > 5.0:
                message = f"Failed to interrupt completion after '{duration:.3f}s'."
                self._logger.error(message)
                return False, message

        message = f"Interrupted completion after '{time.perf_counter() - stamp:.3f}s'."
        self._logger.info(message)

        return True, message

    def get_context(self):
        return True, "Retrieved context.", copy.deepcopy(self.messages)

    def set_context(self, mode, messages, index, reverse_indexing):
        # parse arguments
        assert_type_value(obj=mode, type_or_value=["reset", "insert", "replace", "remove"], name="argument 'mode'")
        assert_type_value(obj=messages, type_or_value=[list, dict, None], name="argument 'messages'")
        if messages is None:
            messages = []
        elif isinstance(messages, dict):
            messages = [messages]
        else:
            for i, item in enumerate(messages):
                assert_type_value(obj=item, type_or_value=dict, name=f"element '{i}' in argument 'messages'")
        assert_type_value(obj=index, type_or_value=int, name="argument 'index'")
        assert_type_value(obj=reverse_indexing, type_or_value=bool, name="argument 'reverse_indexing'")

        num_old_messages = len(self.messages)
        num_new_messages = len(messages)

        if mode == "reset":

            if num_new_messages > 0:
                messages_before = copy.deepcopy(self.messages)
            if num_old_messages == 0:
                message = "Kept empty context."
            else:
                self.messages = []
                message = "Cleared context."
            if num_new_messages == 0:
                success = True
            else:
                for i, msg in enumerate(messages):
                    try:
                        self.check_message_validity(msg)
                        msg = self.encode_files(msg)
                    except CustomException as e:
                        success = False
                        message = f"Restored original context after failure to construct new context at message {format_obj(msg)} (index '{i}'): {e}"
                        self.messages = messages_before
                        return success, message
                    self.messages.append(msg)
                success = True
                message = f"Set new context with '{num_new_messages}' message{'' if num_new_messages == 1 else 's'}."

        elif mode == "insert":
            if num_new_messages == 0:
                success = False
                message = "Cannot insert messages into context without providing one."
                return success, message
            if reverse_indexing:
                i = num_old_messages - index
            else:
                i = index

            messages_before = copy.deepcopy(self.messages)

            self.messages = []
            for j, msg in enumerate(messages_before[:i] + messages + messages_before[i:]):
                try:
                    self.check_message_validity(msg)
                    msg = self.encode_files(msg)
                except CustomException as e:
                    success = False
                    message = f"Failed to construct context at message {format_obj(msg)} (index '{j}'): {e}"
                    self.messages = messages_before
                    return success, message
                self.messages.append(msg)
            success = True
            if i == num_old_messages:
                message = f"Appended '{num_new_messages}' message{'' if num_new_messages == 1 else 's'} to context."
            else:
                message = f"Inserted '{num_new_messages}' message{'' if num_new_messages == 1 else 's'} into context."

        elif mode == "replace":
            if num_new_messages == 0:
                success = False
                message = "Cannot replace message in context without providing one."
                return success, message
            if reverse_indexing:
                i = num_old_messages - index - 1
            else:
                i = index
            if i < 0 or i > num_old_messages - 1:
                success = False
                message = f"Cannot replace message at index '{i}' in context containing '{num_old_messages}' message{'' if num_old_messages == 1 else 's'}."
                return success, message

            messages_before = copy.deepcopy(self.messages)

            self.messages = []
            for i, msg in enumerate(messages_before[:i] + messages + messages_before[i + num_new_messages:]):
                try:
                    self.check_message_validity(msg)
                    msg = self.encode_files(msg)
                except CustomException as e:
                    success = False
                    message = f"Failed to construct context at message {format_obj(msg)} (index '{i}'): {e}"
                    self.messages = messages_before
                    return success, message
                self.messages.append(msg)
            success = True
            added = len(self.messages) - len(messages_before)
            if added == 0:
                message = f"Replaced '{num_new_messages}' message{'' if num_new_messages == 1 else 's'} in context."
            else:
                message = f"Replaced '{num_new_messages - added}' and added '{added}' message{'' if added == 1 else 's'} to context."

        elif mode == "remove":
            if reverse_indexing:
                i = num_old_messages - index - 1
            else:
                i = index
            if i < 0 or i > num_old_messages - 1:
                success = False
                message = f"Cannot remove message '{i}' from context containing '{num_old_messages}' message{'' if num_old_messages == 1 else 's'}."
                return success, message

            messages_before = copy.deepcopy(self.messages)

            self.messages = []
            for j, msg in enumerate(copy.deepcopy(messages_before)):
                if i != j:
                    try:
                        self.check_message_validity(msg)
                        msg = self.encode_files(msg)
                    except CustomException as e:
                        success = False
                        message = f"Failed to construct context at message {format_obj(msg)} (index '{self.messages[j]}'): {e}"
                        self.messages = messages_before
                        return success, message
                    self.messages.append(msg)
            success = True
            message = f"Removed message '{i}' from context."

        return success, message

    def get_tools(self):
        if len(self.tools) == 0:
            return True, "There are no tools defined.", []

        tools = copy.deepcopy(self.tools)
        return True, f"Retrieved '{len(tools)}' tool{'' if len(tools) == 1 else 's'}.", tools

    def set_tools(self, tools):
        # parse arguments
        if tools is None:
            tools = []
        else:
            assert_type_value(obj=tools, type_or_value=[dict, list], name="argument 'tools'")
            if isinstance(tools, dict):
                tools = [tools]
            elif len(tools) > 0:
                for i, item in enumerate(tools):
                    assert_type_value(obj=item, type_or_value=dict, name=f"element '{i}' in argument 'tools'")

        success = True

        if len(tools) == 0:
            if len(self.tools) == 0:
                message = "Kept zero tool definitions."
            else:
                self.tools = []
                message = "Undefined all tools."
        elif tools == self.tools:
            message = f"Kept already existing tool definition{'' if len(tools) == 1 else 's'}."
        else:
            used_names = []

            for i, tool in enumerate(tools):
                if set(tool.keys()) != {'type', 'function'}:
                    success = False
                    message = f"Tool '{i}' does not satisfy the required format: The top-level keys must be ['type', 'function'] but got {list(tool.keys())}."
                    break

                if tool['type'] != "function":
                    success = False
                    message = f"Tool '{i}' does not satisfy the required format: Expected the value of key 'type' to be 'function' but got '{tool['type']}'."
                    break

                if not isinstance(tool['function'], dict):
                    success = False
                    message = f"Tool '{i}' does not satisfy the required format: Expected the value of key 'function' to be of type 'dict' but got '{type(tool['function']).__name__}'."
                    break

                keys_required = {'name', 'description', 'parameters'} # OpenAI allows omitting 'parameters', Mistral does not, and OpenRouter does with some models.
                keys_optional = {'strict'}

                if not (set(tool['function'].keys()).issubset(keys_required | keys_optional) and keys_required.issubset(tool['function'])):
                    success = False
                    message = f"Tool '{i}' does not satisfy the required format: The top-level keys must be {list(keys_required)} and optionally {list(keys_optional)} but got {list(tool['function'].keys())}."
                    break

                if not isinstance(tool['function']['name'], str):
                    success = False
                    message = f"Tool '{tool['function']['name']}' does not satisfy the required format: The value of key 'name' must be of type 'str' but got '{type(tool['function']['name']).__name__}'."
                    break

                if tool['function']['name'] in ("auto", "always", "none", "text", "json"):
                    success = False
                    message = f"Tool name '{tool['function']['name']}' is reserved for a response type."
                    break

                if tool['function']['name'] in used_names:
                    success = False
                    message = f"All tools must feature a unique name - The name '{tool['function']['name']}' is featured more than once."
                    break

                used_names.append(tool['function']['name'])

                if not isinstance(tool['function']['description'], str):
                    success = False
                    message = f"Tool '{tool['function']['name']}' does not satisfy the required format: The value of key 'description' must be of type 'str' but got '{type(tool['function']['description']).__name__}'."
                    break

                if 'strict' in tool['function']:
                    if not isinstance(tool['function']['strict'], bool):
                        success = False
                        message = f"Tool '{tool['function']['name']}' does not satisfy the required format: The value of key 'strict' must be of type 'bool' but got '{type(tool['function']['strict']).__name__}'."
                        break

                if 'parameters' in tool['function']:
                    if not isinstance(tool['function']['parameters'], dict):
                        success = False
                        message = f"Tool '{tool['function']['name']}' does not satisfy the required format: The value of key 'parameters' must be of type 'dict' but got '{type(tool['function']['parameters']).__name__}'."
                        break

                    keys_required = {'type', 'properties'}
                    keys_optional = {'required', 'additionalProperties'}
                    if not set(tool['function']['parameters'].keys()).issubset(keys_required | keys_optional) and keys_required.issubset(tool['function']['parameters']):
                        success = False
                        message = f"Tool '{tool['function']['name']}' does not satisfy the required format: The value of key 'parameters' must contain the keys {list(keys_required)} and optionally {list(keys_optional)}."
                        break

                    if tool['function']['parameters']['type'] != "object":
                        success = False
                        message = f"Tool '{tool['function']['name']}' does not satisfy the required format: The value of key 'type' in 'parameters' must be 'object' but got '{tool['function']['parameters']['type']}'."
                        break

                    success, message = self.validate_function_properties(schema=tool['function']['parameters'], function_name=tool['function']['name'], path="parameters", strict=tool['function'].get('strict', False))
                    if not success:
                        break
            else:
                if len(self.tools) == 0:
                    message = f"Set tool definition{'' if len(tools) == 1 else 's'}."
                    tool_msg = message.rstrip(".") + ":\n" + "\n".join([f"{i}: {json.dumps(tool, indent=2)}" for i, tool in enumerate(tools)])
                else:
                    message = "Updated tool definitions."
                    updates = 0
                    lines = []
                    for i, tool in enumerate(tools):
                        exists = tool in self.tools
                        if exists:
                            updates += 1
                        lines.append(f"{i}{'*' if exists else ''}: {json.dumps(tool, indent=2)}")
                    tool_msg = message.rstrip(".") + ":\n" + "\n".join(lines)
                    if updates > 0:
                        tool_msg += f"\n*tool existed before ('{updates}' of '{len(tools)}')"

                _load_jsonschema()
                self._logger.info(tool_msg)
                self.tools = copy.deepcopy(tools)

        return success, message

    def get_awaited_tools(self):
        all_ids = []
        awaited_tool_responses = []
        for i, message in enumerate(self.messages):
            if message['role'] == 'tool':
                assert 'tool_call_id' in message, f"{message}"
                if message['tool_call_id'] in awaited_tool_responses:
                    awaited_tool_responses.remove(message['tool_call_id'])
                else:
                    self._logger.warn(f"Message '{i}' contains a tool response without a corresponding tool-call: '{message}'")
            elif message['role'] == 'assistant':
                if 'tool_calls' in message:
                    for call in message['tool_calls']:
                        assert 'id' in call, f"{call}"
                        all_ids.append(call['id'])
                        awaited_tool_responses.append(call['id'])

        if len(awaited_tool_responses) == 0:
            message = "Awaiting '0' tool responses."
        else:
            message = f"Awaiting '{len(awaited_tool_responses)}' tool response{'' if len(awaited_tool_responses) == 1 else 's'}: {awaited_tool_responses}"

        return True, message, copy.deepcopy(awaited_tool_responses)
