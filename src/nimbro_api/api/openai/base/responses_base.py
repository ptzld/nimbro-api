import os
import re
import sys
import copy
import json
import time
import codecs
import inspect
import datetime
import threading
import importlib
import mimetypes
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx

from nimbro_api.client import ClientBase
from nimbro_api.utility.io import download_file, read_as_b64, encode_b64
from nimbro_api.utility.api import get_api_key, validate_endpoint, http_request, HttpRequestCancelled, _HttpRequestCancelEvent
from nimbro_api.utility.misc import UnrecoverableError, ClientInterrupt, assert_type_value, assert_keys, assert_log, escape, format_obj
from nimbro_api.utility.string import is_url, is_base64
from ..utility import validate_connection, get_models

class ResponsesBase(ClientBase):

    _TOOL_OUTPUT_TYPES = {
        'function_call': "function_call_output",
        'custom_tool_call': "custom_tool_call_output",
        'computer_call': "computer_call_output",
        'local_shell_call': "local_shell_call_output",
        'shell_call': "shell_call_output",
        'tool_search_call': "tool_search_output",
        'apply_patch_call': "apply_patch_call_output"
    }

    def __init__(self, settings, default_settings, **kwargs):
        super().__init__(settings=settings, default_settings=default_settings, **kwargs)
        self.get_api_key = get_api_key.__get__(self)
        self.validate_connection = validate_connection.__get__(self)
        self.get_models = get_models.__get__(self)

        self._messages = []
        self._hosted_shell_calls = []
        self._pending_hosted_shell_calls = []
        self._tools = []
        self._cancel = _HttpRequestCancelEvent()
        self._interrupt_lock = threading.Lock()
        self._operation_done = None
        self._interruptible = False
        self._pending_context = None
        self._pending_tools = None
        self._openai_reasoning = set()
        self._pending_openai_reasoning = set()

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

        # logger_info_response
        assert_type_value(obj=settings['logger_info_response'], type_or_value=bool, name="setting 'logger_info_response'")

        # logger_debug_chunks
        assert_type_value(obj=settings['logger_debug_chunks'], type_or_value=bool, name="setting 'logger_debug_chunks'")

        valid_flavors = ["openai", "openrouter", "vllm", "openresponses"]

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
        flavor = settings['endpoints'][settings['endpoint']]['api_flavor']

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

        # instructions
        assert_type_value(obj=settings['instructions'], type_or_value=[str, None], name="setting 'instructions'")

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

        # top_k
        assert_type_value(obj=settings['top_k'], type_or_value=[int, None], name="setting 'top_k'")
        if settings['top_k'] is not None:
            assert_log(
                expression=settings['top_k'] >= 0,
                message=f"Expected setting 'top_k' to be None or non-negative but got '{settings['top_k']}'."
            )

        # stop
        assert_type_value(obj=settings['stop'], type_or_value=[str, list, None], name="setting 'stop'")
        if settings['stop'] is not None:
            for stop in [settings['stop']] if isinstance(settings['stop'], str) else settings['stop']:
                assert_type_value(obj=stop, type_or_value=str, name="sequence in setting 'stop'")
                assert_log(expression=bool(stop), message=f"Expected a nonempty sequence in setting 'stop' but got '{stop}'.")
            assert_log(expression=flavor in ["openrouter", "vllm"], message=f"Expected the OpenRouter or vLLM flavor for setting 'stop' but got '{flavor}'.")
            if isinstance(settings['stop'], list):
                assert_log(expression=len(settings['stop']) <= 4, message=f"Expected at most four sequences in setting 'stop' but got '{len(settings['stop'])}'.")

        # reasoning_effort
        assert_type_value(obj=settings['reasoning_effort'], type_or_value=str, name="setting 'reasoning_effort'")
        valid_values = ["", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
        assert_log(
            expression=settings['reasoning_effort'] in valid_values,
            message=f"Expected setting 'reasoning_effort' to be in {valid_values} but got '{settings['reasoning_effort']}'."
        )

        # reasoning_summary
        assert_type_value(obj=settings['reasoning_summary'], type_or_value=[None, "auto", "concise", "detailed"], name="setting 'reasoning_summary'")

        # send_reasoning
        assert_type_value(obj=settings['send_reasoning'], type_or_value=bool, name="setting 'send_reasoning'")

        # verbosity
        assert_type_value(obj=settings['verbosity'], type_or_value=[None, "low", "medium", "high"], name="setting 'verbosity'")

        # truncation
        assert_type_value(obj=settings['truncation'], type_or_value=["auto", "disabled"], name="setting 'truncation'")

        # include
        assert_type_value(obj=settings['include'], type_or_value=[list, None], name="setting 'include'")
        if settings['include'] is not None:
            valid_values = [
                "reasoning.encrypted_content",
                "file_search_call.results",
                "code_interpreter_call.outputs",
                "web_search_call.results",
                "web_search_call.action.sources",
                "output.encrypted_content"
            ]
            for index, field in enumerate(settings['include']):
                assert_type_value(obj=field, type_or_value=valid_values, name=f"setting 'include[{index}]'")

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

        # parallel_tool_calls
        assert_type_value(obj=settings['parallel_tool_calls'], type_or_value=bool, name="setting 'parallel_tool_calls'")

        # max_tool_calls
        assert_type_value(obj=settings['max_tool_calls'], type_or_value=[int, None], name="setting 'max_tool_calls'")
        if isinstance(settings['max_tool_calls'], int):
            assert_log(
                expression=settings['max_tool_calls'] > 0,
                message=f"Expected setting 'max_tool_calls' to be None or greater than zero but got '{settings['max_tool_calls']}'."
            )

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

        # timeout_response
        assert_type_value(obj=settings['timeout_response'], type_or_value=[float, int, None], name="setting 'timeout_response'")
        if settings['timeout_response'] is not None:
            assert_log(
                expression=0 < settings['timeout_response'] <= sys.float_info.max,
                message=f"Expected setting 'timeout_response' to be None or positive and finite but got '{settings['timeout_response']}'."
            )

        # apply settings
        self._endpoint = settings['endpoints'][settings['endpoint']]
        return self._apply_settings(settings, mode)

    # Generation and response validation

    def _generate(self, input_items, request_options):
        # parse arguments
        input_items = self._prepare_outgoing_items(input_items)
        instructions = self._settings['instructions']
        if not (instructions and instructions.strip()):
            for item in input_items:
                if item.get('type') != "message" or 'role' not in item:
                    break
                if isinstance(item['content'], str):
                    if item['content'].strip():
                        break
                elif any(part['type'] not in ["input_text", "output_text"] or part['text'].strip() for part in item['content']):
                    break
            else:
                raise UnrecoverableError("Expected outgoing context items or nonempty instructions before requesting a response.")

        # retrieve API key
        success, message, api_key = self.get_api_key()
        if not success:
            raise UnrecoverableError(message)

        # validate connection
        if self._cancel.is_set():
            raise ClientInterrupt("Responses generation interrupted before model validation.")
        success, message = self.validate_connection(api_key=api_key)
        if not success:
            return False, message, None, None

        # construct payload
        flavor = self._endpoint['api_flavor']
        data = {
            'model': self._settings['model'],
            'instructions': self._settings['instructions'],
            'tools': self._tools,
            'parallel_tool_calls': self._settings['parallel_tool_calls'],
            'max_output_tokens': self._settings['max_tokens'],
            'temperature': self._settings['temperature'],
            'top_p': self._settings['top_p'],
            'presence_penalty': self._settings['presence_penalty'] if flavor != "openai" else None,
            'frequency_penalty': self._settings['frequency_penalty'] if flavor != "openai" else None,
            'top_k': self._settings['top_k'] if flavor in ["openrouter", "vllm"] else None,
            'stop': self._settings['stop'],
            'truncation': self._settings['truncation'],
            'include': self._get_include(),
            'stream': self._settings['stream'],
            'store': False
        }
        data = copy.deepcopy({key: value for key, value in data.items() if value is not None})
        data['input'] = input_items
        if self._settings['stream'] and flavor in ["openai", "openresponses"]:
            data['stream_options'] = {'include_obfuscation': False}
        reasoning = {}
        if self._settings['reasoning_effort'] != "":
            reasoning['effort'] = self._settings['reasoning_effort']
        if self._settings['reasoning_summary'] is not None and flavor != "vllm":
            reasoning['summary'] = self._settings['reasoning_summary']
        if reasoning:
            data['reasoning'] = reasoning
        tier = self._settings['service_tier']
        if tier is not None:
            if flavor == "openrouter":
                data['provider'] = {'sort': tier}
                if tier != "price":
                    data['service_tier'] = "ultrafast"
            elif flavor != "vllm":
                data['service_tier'] = "flex" if tier == "price" else "priority"
        data.update(request_options)

        # use API
        stamp_start = datetime.datetime.now(datetime.timezone.utc)
        stamp = time.perf_counter()
        success, message, response = self._request(api_url=self._endpoint['api_url'], data=data, api_key=api_key, stream=self._settings['stream'])
        if not success:
            return False, message, None, None
        duration = time.perf_counter() - stamp
        stamp_stop = datetime.datetime.now(datetime.timezone.utc)

        # parse response
        try:
            assert_type_value(obj=response, type_or_value=dict, name="Responses API response")
            if response.get('error') is not None:
                return False, f"Responses API returned an error: {format_obj(response['error'])}", None, None
            self._validate_response(response)
            if response['status'] not in ["completed", "incomplete"]:
                return False, f"Responses API returned status '{response['status']}' for response '{response['id']}'.", None, None
        except (ValueError, UnrecoverableError) as e:
            return False, f"Failed to parse Responses API response: {e}", None, None

        timing = {
            'stamp_start': stamp_start.isoformat(),
            'stamp_stop': stamp_stop.isoformat(),
            'duration': duration
        }
        return True, "", response, timing

    def _get_include(self):
        fields = self._settings['include']
        if fields is None:
            return None
        flavor = self._endpoint['api_flavor']
        supported = ["reasoning.encrypted_content"]
        if flavor in ["openai", "openrouter", "vllm"]:
            supported += [
                "file_search_call.results",
                "code_interpreter_call.outputs"
            ]
        if flavor in ["openai", "openrouter"]:
            supported += ["web_search_call.results", "web_search_call.action.sources"]
        if flavor == "openrouter":
            supported.append("output.encrypted_content")
        return [field for field in fields if field in supported]

    def _validate_response(self, response):
        assert_keys(obj=response, keys=['id', 'object', 'status', 'output'], mode="required", name="Responses API response")
        assert_type_value(obj=response['id'], type_or_value=str, name="key 'id' in Responses API response")
        assert_log(expression=bool(response['id'].strip()), message=f"Expected a non-whitespace character in key 'id' of the Responses API response but got '{response['id']}'.")
        assert_type_value(obj=response['object'], type_or_value="response", name="key 'object' in Responses API response")
        assert_type_value(obj=response['status'], type_or_value=["completed", "incomplete", "failed", "cancelled", "queued", "in_progress"], name="key 'status' in Responses API response")
        self._validate_items(response['output'], "Responses API output", generation=True)
        for item in response['output']:
            if item['type'] == "tool_search_call":
                assert_keys(obj=item, keys=['execution', 'arguments'], mode="required", name="Responses API tool search call")
                assert_type_value(obj=item['arguments'], type_or_value=dict, name="key 'arguments' in Responses API tool search call")

    def _validate_items(self, items, name, generation=False):
        assert_type_value(obj=items, type_or_value=list, name=name)
        for index, item in enumerate(items):
            label = f"item '{index}' in {name}"
            assert_type_value(obj=item, type_or_value=dict, name=label)
            if generation:
                assert_keys(obj=item, keys=['type'], mode="required", name=label)
            if 'type' in item:
                assert_type_value(obj=item['type'], type_or_value=str, name=f"key 'type' in {label}")
                assert_log(expression=bool(item['type'].strip()), message=f"Expected a non-whitespace character in key 'type' of {label} but got '{item['type']}'.")
            kind = item.get('type')
            if kind in self._TOOL_OUTPUT_TYPES and item.get('status') is not None:
                assert_type_value(obj=item['status'], type_or_value=str, name=f"key 'status' in {label}")
            if kind in self._TOOL_OUTPUT_TYPES or kind in self._TOOL_OUTPUT_TYPES.values():
                search = kind in ["tool_search_call", "tool_search_output"]
                if search and 'execution' in item:
                    assert_type_value(obj=item['execution'], type_or_value=["client", "server"], name=f"key 'execution' in {label}")
                caller_required = kind == "function_call_output" and item.get('call_id') is None
                if caller_required:
                    assert_keys(obj=item, keys=['name', 'caller'], mode="required", name=label)
                    assert_type_value(obj=item['name'], type_or_value=str, name=f"key 'name' in {label}")
                elif not search or item.get('execution') == "client" or item.get('call_id') is not None:
                    key = "id" if kind == "local_shell_call_output" else "call_id"
                    assert_keys(obj=item, keys=[key], mode="required", name=label)
                    assert_type_value(obj=item[key], type_or_value=str, name=f"key '{key}' in {label}")
                    assert_log(expression=bool(item[key].strip()), message=f"Expected a non-whitespace character in key '{key}' of {label} but got '{item[key]}'.")
                if caller_required or item.get('caller') is not None:
                    assert_type_value(obj=item['caller'], type_or_value=dict, name=f"key 'caller' in {label}")
                    if caller_required:
                        assert_log(expression=bool(item['name'].strip()), message=f"Expected a non-whitespace character in key 'name' of {label} but got '{item['name']}'.")
                    assert_keys(obj=item['caller'], keys=['type'], mode="required", name=f"key 'caller' in {label}")
                    assert_type_value(obj=item['caller']['type'], type_or_value=["direct", "program"], name=f"key 'type' of key 'caller' in {label}")
                    if item['caller']['type'] == "program":
                        assert_keys(obj=item['caller'], keys=['caller_id'], mode="required", name=f"key 'caller' in {label}")
                        assert_type_value(obj=item['caller']['caller_id'], type_or_value=str, name=f"key 'caller_id' of key 'caller' in {label}")
                        assert_log(expression=bool(item['caller']['caller_id'].strip()), message=f"Expected a non-whitespace character in key 'caller_id' of key 'caller' in {label} but got '{item['caller']['caller_id']}'.")
                if item.get('namespace') is not None:
                    assert_type_value(obj=item['namespace'], type_or_value=str, name=f"key 'namespace' in {label}")
                if item.get('async') is not None:
                    assert_type_value(obj=item['async'], type_or_value=bool, name=f"key 'async' in {label}")
            if kind == "function_call":
                assert_keys(obj=item, keys=['name', 'arguments'], mode="required", name=label)
                for key in ['name', 'arguments']:
                    assert_type_value(obj=item[key], type_or_value=str, name=f"key '{key}' in {label}")
                assert_log(expression=bool(item['name'].strip()), message=f"Expected a non-whitespace character in key 'name' of {label} but got '{item['name']}'.")
            elif kind == "custom_tool_call":
                assert_keys(obj=item, keys=['name', 'input'], mode="required", name=label)
                for key in ['name', 'input']:
                    assert_type_value(obj=item[key], type_or_value=str, name=f"key '{key}' in {label}")
                assert_log(expression=bool(item['name'].strip()), message=f"Expected a non-whitespace character in key 'name' of {label} but got '{item['name']}'.")
            elif kind in ["computer_call", "shell_call", "local_shell_call", "apply_patch_call"]:
                key = "operation" if kind == "apply_patch_call" else "action"
                if kind == "computer_call" and 'actions' in item:
                    key = "actions"
                assert_keys(obj=item, keys=[key], mode="required", name=label)
                assert_type_value(obj=item[key], type_or_value=list if key == "actions" else dict, name=f"key '{key}' in {label}")
                if key == "actions":
                    for action in item[key]:
                        assert_type_value(obj=action, type_or_value=dict, name=f"action in {label}")
            elif kind in self._TOOL_OUTPUT_TYPES.values():
                self._validate_tool_output(item, label)
            elif kind == "compaction":
                assert_type_value(obj=item.get('encrypted_content'), type_or_value=str, name=f"key 'encrypted_content' in {label}")
            elif kind == "reasoning":
                for key, part_type in [('summary', "summary_text"), ('content', "reasoning_text")]:
                    parts = item.get(key)
                    if parts is None:
                        continue
                    assert_type_value(obj=parts, type_or_value=list, name=f"key '{key}' in {label}")
                    for part_index, part in enumerate(parts):
                        part_label = f"part '{part_index}' of key '{key}' in {label}"
                        assert_type_value(obj=part, type_or_value=dict, name=part_label)
                        assert_keys(obj=part, keys=['type'], mode="required", name=part_label)
                        assert_type_value(obj=part['type'], type_or_value=str, name=f"key 'type' in {part_label}")
                        if part['type'] == part_type:
                            assert_keys(obj=part, keys=['text'], mode="required", name=part_label)
                            assert_type_value(obj=part['text'], type_or_value=str, name=f"key 'text' in {part_label}")
            elif kind == "item_reference" or (kind is None and 'id' in item and 'role' not in item and 'content' not in item):
                assert_keys(obj=item, keys=['id'], mode="required", name=label)
                assert_type_value(obj=item['id'], type_or_value=str, name=f"key 'id' in {label}")
                assert_log(expression=bool(item['id'].strip()), message=f"Expected a non-whitespace character in key 'id' of {label} but got '{item['id']}'.")
            elif kind in [None, "message"]:
                assert_keys(obj=item, keys=['role', 'content'], mode="required", name=label)
                roles = ["assistant"] if generation else ["user", "assistant", "system", "developer"]
                assert_type_value(obj=item['role'], type_or_value=roles, name=f"key 'role' in {label}")
                assert_type_value(obj=item['content'], type_or_value=[str, list], name=f"key 'content' in {label}")
                if isinstance(item['content'], list):
                    for part in item['content']:
                        assert_type_value(obj=part, type_or_value=dict, name=f"content part in {label}")
                        assert_keys(obj=part, keys=['type'], mode="required", name=f"content part in {label}")
                        assert_type_value(obj=part['type'], type_or_value=str, name=f"key 'type' of content part in {label}")
                        assert_log(expression=bool(part['type'].strip()), message=f"Expected a non-whitespace character in key 'type' of content part in {label} but got '{part['type']}'.")
                        if part['type'] in ["input_text", "output_text"]:
                            assert_keys(obj=part, keys=['text'], mode="required", name=f"content part in {label}")
                            assert_type_value(obj=part['text'], type_or_value=str, name=f"key 'text' of content part in {label}")
                        elif part['type'] == "refusal":
                            assert_keys(obj=part, keys=['refusal'], mode="required", name=f"content part in {label}")
                            assert_type_value(obj=part['refusal'], type_or_value=str, name=f"key 'refusal' of content part in {label}")

    def _validate_tool_output(self, item, label):
        kind = item['type']
        if kind == "apply_patch_call_output":
            assert_type_value(obj=item.get('status'), type_or_value=["completed", "failed"], name=f"key 'status' in {label}")
            assert_type_value(obj=item.get('output'), type_or_value=[str, None], name=f"key 'output' in {label}")
            return
        if item.get('status') is not None:
            statuses = ["completed", "in_progress", "incomplete"]
            if kind == "computer_call_output":
                statuses.append("failed")
            assert_type_value(obj=item['status'], type_or_value=statuses, name=f"key 'status' in {label}")
        if kind == "tool_search_output":
            self._validate_tools(item.get('tools'), f"key 'tools' in {label}")
            return

        output = item.get('output')
        if kind == "local_shell_call_output":
            assert_type_value(obj=output, type_or_value=str, name=f"key 'output' in {label}")
        elif kind == "shell_call_output":
            assert_type_value(obj=output, type_or_value=list, name=f"key 'output' in {label}")
            for index, chunk in enumerate(output):
                location = f"output chunk '{index}' in {label}"
                assert_type_value(obj=chunk, type_or_value=dict, name=location)
                for key in ['stdout', 'stderr']:
                    assert_type_value(obj=chunk.get(key), type_or_value=str, name=f"key '{key}' of {location}")
                outcome = chunk.get('outcome')
                assert_type_value(obj=outcome, type_or_value=dict, name=f"key 'outcome' of {location}")
                assert_type_value(obj=outcome.get('type'), type_or_value=["exit", "timeout"], name=f"key 'type' of key 'outcome' in {location}")
                if outcome['type'] == "exit":
                    assert_type_value(obj=outcome.get('exit_code'), type_or_value=int, name=f"key 'exit_code' of key 'outcome' in {location}")
        elif kind == "computer_call_output":
            assert_type_value(obj=output, type_or_value=dict, name=f"key 'output' in {label}")
            assert_type_value(obj=output.get('type'), type_or_value="computer_screenshot", name=f"key 'type' of key 'output' in {label}")
        else:
            assert_type_value(obj=output, type_or_value=[str, list], name=f"key 'output' in {label}")
            if isinstance(output, str):
                return
            for index, part in enumerate(output):
                location = f"output part '{index}' in {label}"
                assert_type_value(obj=part, type_or_value=dict, name=location)
                assert_type_value(obj=part.get('type'), type_or_value=str, name=f"key 'type' of {location}")
                assert_log(expression=bool(part['type'].strip()), message=f"Expected a non-whitespace character in key 'type' of {location} but got '{part['type']}'.")
                if part['type'] == "input_text":
                    assert_type_value(obj=part.get('text'), type_or_value=str, name=f"key 'text' of {location}")

    # Wrapper hooks and interruption

    def _wrap_start(self, function, args):
        if not self._initialized:
            return False
        self._cancel.clear()
        self._cancel.deadline = None
        self._pending_context = None
        self._pending_tools = None
        self._pending_hosted_shell_calls = []
        self._pending_openai_reasoning = set()
        if function.__name__ in ["prompt", "compact"]:
            with self._interrupt_lock:
                self._operation_done = threading.Event()
                self._interruptible = True
        return True

    def _retry_allowed(self, function, response):
        return not self._cancel.is_set()

    def _wrap_finish(self, function, response, operation_response, state):
        if not state:
            return response
        success = response[0]
        if success and self._pending_context is not None:
            self._messages = self._pending_context
            self._hosted_shell_calls = self._pending_hosted_shell_calls
            self._openai_reasoning = (self._openai_reasoning | self._pending_openai_reasoning) & {
                (item['id'], item['encrypted_content'])
                for item in self._messages
                if item.get('type') == "reasoning" and isinstance(item.get('id'), str) and isinstance(item.get('encrypted_content'), str)
            }
        if success and self._pending_tools is not None:
            self._tools = self._pending_tools
        self._pending_context = None
        self._pending_tools = None
        self._pending_hosted_shell_calls = []
        self._pending_openai_reasoning = set()
        self._cancel.deadline = None
        with self._interrupt_lock:
            if self._operation_done is not None:
                self._interruptible = False
                self._operation_done.set()
                self._operation_done = None
        return response

    def _accept_success(self):
        # Once success is accepted, a later interrupt cannot cancel this operation.
        with self._interrupt_lock:
            if self._cancel.is_set():
                return False
            self._interruptible = False
            return True

    def interrupt(self, wait_timeout):
        try:
            assert_type_value(obj=wait_timeout, type_or_value=[int, float], name="argument 'wait_timeout'")
            assert_log(expression=0 <= wait_timeout <= threading.TIMEOUT_MAX, message=f"Expected argument 'wait_timeout' to be between zero and '{threading.TIMEOUT_MAX}' seconds (inclusive) but got '{wait_timeout}'.")
        except UnrecoverableError as e:
            return False, str(e)
        with self._interrupt_lock:
            done = self._operation_done
            if self._interruptible:
                self._cancel.set()
                message = "Requested interruption of the active response operation."
            else:
                message = "There is no response operation in progress that could be interrupted."
        if done is not None and wait_timeout:
            if not done.wait(wait_timeout):
                message = f"Response operation did not finish within '{wait_timeout:.3f}s'."
                self._logger.warn(message)
                return False, message
            message = "The response operation has finished."
        self._logger.info(message)
        return True, message

    # Transport

    def _request(self, api_url, data, api_key, stream=False):
        # construct payload
        headers = {
            'Content-Type': "application/json",
            'Authorization': f"Bearer {api_key}",
            'HTTP-Referer': "https://github.com/ptzld/nimbro-api",
            'X-Title': "NimbRo API"
        }
        if api_key == "":
            del headers['Authorization']
        stamp = time.perf_counter()
        limits = ['timeout_response', 'timeout_chunk_first'] if stream else ['timeout_response']
        deadlines = {name: stamp + self._settings[name] for name in limits if self._settings[name] is not None}
        self._cancel.deadline = min(deadlines.values(), default=None)
        try:
            # use API
            if self._cancel.is_set():
                raise HttpRequestCancelled("Interrupted Responses request.")
            response = http_request(
                method="POST",
                api_url=api_url,
                headers=headers,
                json=data,
                stream=stream,
                timeout=(
                    self._settings['timeout_connect'],
                    self._settings['timeout_read']
                ),
                cancel_event=self._cancel,
                logger=self._logger
            )
            # parse response
            if stream:
                with response:
                    if not response.is_success:
                        error = bytearray()
                        for chunk in response.iter_content(chunk_size=1024):
                            error.extend(chunk)
                            if len(error) > 4096:
                                break
                        return False, self._http_error(response.status_code, error), None
                    result = self._read_stream(response, deadlines)
            else:
                if self._cancel.deadline is not None and time.perf_counter() >= self._cancel.deadline:
                    raise HttpRequestCancelled("Responses request exceeded its response deadline.")
                if not response.is_success:
                    return False, self._http_error(response.status_code, response.content), None
                result = response.json()
                if self._settings['logger_debug_chunks']:
                    self._logger.debug(f"Received response: {format_obj(self._filter_log_tools(result))}.")
            if self._cancel.is_set():
                raise HttpRequestCancelled("Interrupted Responses request.")
            return True, "Received Responses API response.", result
        except HttpRequestCancelled as exc:
            if self._cancel.is_set():
                raise ClientInterrupt("Responses API request interrupted.") from exc
            if self._cancel.deadline is not None and time.perf_counter() >= self._cancel.deadline:
                name = min(deadlines, key=deadlines.get)
                return False, f"Responses API request exceeded '{name}' after '{self._settings[name]:.3f}s'.", None
            return False, "Responses API request was cancelled.", None
        except (httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ReadTimeout, httpx.WriteTimeout) as e:
            name = "timeout_connect" if isinstance(e, (httpx.ConnectTimeout, httpx.PoolTimeout)) else "timeout_read"
            return False, f"Responses API request exceeded '{name}' ({type(e).__name__}).", None
        except (httpx.HTTPError, ValueError, RecursionError, OSError) as e:
            return False, f"Failed Responses API request: {e}", None
        finally:
            self._cancel.deadline = None

    def _http_error(self, status, body):
        prefix = f"Responses API returned HTTP '{status}'"
        if len(body) <= 4096:
            try:
                error = json.loads(body)
            except (ValueError, RecursionError):
                pass
            else:
                if isinstance(error, dict):
                    detail = error.get('error', error)
                    if isinstance(detail, dict):
                        detail = detail.get('message') or detail.get('detail')
                    if isinstance(detail, str) and detail.strip():
                        return f"{prefix}: {detail.strip()}"
        text = body[:4096].decode("utf-8", errors="replace").strip()
        return f"{prefix}: {text}{'...' if len(body) > 4096 else ''}" if text else f"{prefix}."

    def _read_stream(self, response, deadlines):
        decoder = codecs.getincrementaldecoder("utf-8-sig")()
        pending, data, output = [], [], {}
        event_name = None
        skip_lf = False
        for chunk in response.iter_chunks():
            received = time.perf_counter()
            if self._cancel.deadline is not None and received >= self._cancel.deadline:
                raise HttpRequestCancelled("Responses stream exceeded its response/chunk deadline.")
            if self._cancel.is_set():
                raise HttpRequestCancelled("Interrupted Responses stream.")
            decoded = decoder.decode(chunk)
            if skip_lf and decoded:
                if decoded.startswith("\n"):
                    decoded = decoded[1:]
                skip_lf = False
            if not decoded:
                continue
            skip_lf = decoded.endswith("\r")
            lines = decoded.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            for index, line in enumerate(lines):
                if index == len(lines) - 1:
                    if line:
                        pending.append(line)
                    continue
                if pending:
                    pending.append(line)
                    line = "".join(pending)
                    pending = []
                if self._cancel.is_set():
                    raise HttpRequestCancelled("Interrupted Responses stream.")
                if line:
                    field, _, value = line.partition(":")
                    if field == "data":
                        data.append(value.removeprefix(" "))
                    elif field == "event":
                        event_name = value.removeprefix(" ")
                    continue
                if not data:
                    event_name = None
                    continue
                raw = "\n".join(data)
                data = []
                if raw == "[DONE]":
                    raise ValueError("Responses stream ended without a terminal response event.")
                event = json.loads(raw)
                if not isinstance(event, dict):
                    raise ValueError(f"Expected a JSON object in a Responses stream event but got type '{type(event).__name__}'.")
                kind = event.get('type')
                if not isinstance(kind, str) or not kind.strip():
                    observed = repr(kind) if isinstance(kind, str) else f"type '{type(kind).__name__}'"
                    raise ValueError(f"Expected a nonblank string in key 'type' of a Responses stream event but got {observed}.")
                if event_name is not None and event_name != kind:
                    raise ValueError(f"Expected Responses stream event '{event_name}' to match its JSON type but got '{kind}'.")
                event_name = None
                if self._settings['logger_debug_chunks']:
                    self._logger.debug(f"Received event: {format_obj(self._filter_log_tools(event))}.")
                if kind == "response.output_item.done":
                    output_index = event.get('output_index')
                    if type(output_index) is not int or output_index < 0:
                        observed = f"'{output_index}'" if type(output_index) is int else f"type '{type(output_index).__name__}'"
                        raise ValueError(f"Expected a non-negative integer in key 'output_index' of a completed output event but got {observed}.")
                    if not isinstance(event.get('item'), dict):
                        raise ValueError(f"Expected a dictionary in key 'item' of a completed output event but got type '{type(event.get('item')).__name__}'.")
                    if output_index in output:
                        raise ValueError(f"Received a second completed output item at index '{output_index}'.")
                    output[output_index] = event['item']
                if kind == "error":
                    raise ValueError(f"Responses stream error: {format_obj(event)}")
                if kind in ["response.completed", "response.incomplete", "response.failed", "response.done"]:
                    terminal = event.get('response')
                    if not isinstance(terminal, dict):
                        raise ValueError(f"Expected a dictionary in key 'response' of the terminal stream event but got type '{type(terminal).__name__}'.")
                    if kind != "response.done" and terminal.get('status') != kind.removeprefix("response."):
                        raise ValueError(f"Expected a response status matching event '{kind}' but got '{terminal.get('status')}'.")
                    if 'output' not in terminal and kind == "response.done":
                        if max(output, default=-1) + 1 != len(output):
                            raise ValueError("Missing completed output indexes in the Responses stream.")
                        terminal['output'] = [output[i] for i in range(len(output))]
                    self._cancel.deadline = None
                    return terminal
                deadlines.pop('timeout_chunk_first', None)
                timeout = self._settings['timeout_chunk_next']
                if timeout is not None:
                    deadlines['timeout_chunk_next'] = received + timeout
                self._cancel.deadline = min(deadlines.values(), default=None)
        raise ValueError("Responses stream ended without a terminal response event.")

    # Context preparation and editing

    def _prepare_outgoing_items(self, input_items):
        if isinstance(input_items, str):
            return input_items
        items = []
        adapted = 0
        flavor = self._endpoint['api_flavor']
        for item in input_items:
            if flavor == "openai":
                item = self._openai_input_item(item)
                if item is None:
                    continue
            elif flavor == "openrouter":
                item = self._openrouter_audio_item(item)
            if item.get('type') != "reasoning":
                items.append(item)
                continue
            if not self._settings['send_reasoning']:
                adapted += 1
                continue
            if flavor == "openai" and 'format' in item:
                summary = [
                    {'type': "summary_text", 'text': part['text']}
                    for key, kind in [('summary', "summary_text"), ('content', "reasoning_text")]
                    for part in (item.get(key) or [])
                    if part['type'] == kind and part['text'].strip()
                ]
                if summary:
                    items.append({'type': "reasoning", 'summary': summary})
                adapted += 1
            elif (flavor == "openrouter" and 'format' not in item and isinstance(item.get('id'), str)
                  and isinstance(item.get('encrypted_content'), str) and (item['id'], item['encrypted_content']) in self._openai_reasoning):
                items.append(dict(item, format="openai-responses-v1"))
                adapted += 1
            else:
                items.append(item)
        if adapted:
            self._logger.debug(f"Adapted '{adapted}' reasoning item{'' if adapted == 1 else 's'} for the outgoing request. Native history is preserved.")
        return items

    def _openai_input_item(self, item):
        kind = item.get('type')
        if kind == "additional_tools":
            return item
        if kind == "computer_call_output" and item.get('status') == "failed":
            return None
        if kind == "custom_tool_call_output" and item.get('status') not in [None, "completed"]:
            return None

        if kind == "shell_call_output" and any('created_by' in chunk for chunk in item['output']):
            item = dict(item, output=[
                {key: value for key, value in chunk.items() if key != 'created_by'} if 'created_by' in chunk else chunk
                for chunk in item['output']
            ])
        if 'created_by' in item or kind == "custom_tool_call_output" and 'status' in item:
            item = item.copy()
            item.pop('created_by', None)
            if kind == "custom_tool_call_output":
                item.pop('status', None)
        return item

    def _openrouter_audio_item(self, item):
        kind = item.get('type')
        if kind in [None, "message"]:
            key = "content"
        elif kind in ["function_call_output", "custom_tool_call_output"]:
            key = "output"
        else:
            return item
        parts = item.get(key)
        if not isinstance(parts, list):
            return item
        outgoing = parts
        for index, part in enumerate(parts):
            if part['type'] != "input_audio":
                continue
            audio = part.get('input_audio')
            label = f"key 'input_audio' of part '{index}' in outgoing '{key}'"
            assert_type_value(obj=audio, type_or_value=dict, name=label)
            assert_type_value(obj=audio.get('format'), type_or_value=["wav", "mp3"], name=f"key 'format' of {label} for OpenRouter")
            data = audio.get('data')
            assert_type_value(obj=data, type_or_value=str, name=f"key 'data' of {label}")
            if data.startswith("data:"):
                metadata, separator, encoded = data.partition(",")
                assert_log(expression=bool(separator) and metadata.lower().endswith(";base64"), message=f"Expected a Base64 audio data URL in key 'data' of {label} for OpenRouter but got a malformed or non-Base64 data URL.")
                encoded = unquote(encoded)
            else:
                encoded = data
            assert_log(expression=bool(encoded) and is_base64(encoded), message=f"Expected nonempty Base64 audio data in key 'data' of {label} for OpenRouter but got invalid data of length '{len(encoded)}'.")
            if encoded != data:
                if outgoing is parts:
                    outgoing = list(parts)
                outgoing[index] = dict(part, input_audio=dict(audio, data=encoded))
        return item if outgoing is parts else {**item, key: outgoing}

    def _prepare_items(self, input_items, name="argument 'input_items'"):
        if isinstance(input_items, str):
            return input_items
        items = copy.deepcopy(input_items)
        for item_index, item in enumerate(items):
            kind = item.get('type')
            label = f"item '{item_index}' in {name}"
            if kind == "computer_call_output":
                self._prepare_media_part(item['output'], "image", f"key 'output' of {label}")
                continue
            if kind in [None, "message"]:
                if 'role' in item:
                    item.setdefault('type', "message")
                parts = item.get('content')
            elif kind in ["function_call_output", "custom_tool_call_output"]:
                parts = item['output']
            else:
                continue
            if not isinstance(parts, list):
                continue
            for index, part in enumerate(parts):
                if part['type'] in ["input_image", "input_audio", "input_video", "input_file"]:
                    self._prepare_media_part(part, part['type'].removeprefix("input_"), f"part '{index}' of {label}")
        return items

    def _prepare_media_part(self, part, media, label):
        target = part
        key = {
            'image': "image_url",
            'video': "video_url",
            'audio': "data",
            'file': "file_data"
        }[media]
        if media == "audio":
            target = part.get('input_audio')
            label = f"key 'input_audio' of {label}"
            assert_type_value(obj=target, type_or_value=dict, name=label)
            assert_type_value(obj=target.get('format'), type_or_value=str, name=f"key 'format' of {label}")
            assert_log(expression=bool(target['format'].strip()), message=f"Expected a nonempty 'format' in {label} but got '{target['format']}'.")
        if media == "file" and 'filename' in part:
            assert_type_value(obj=part['filename'], type_or_value=str, name=f"key 'filename' of {label}")
            assert_log(expression=bool(part['filename'].strip()), message=f"Expected a nonempty 'filename' in {label} but got '{part['filename']}'.")
        file_url = media == "file" and part.get('file_url') is not None
        if file_url:
            value = part['file_url']
            assert_type_value(obj=value, type_or_value=str, name=f"key 'file_url' of {label}")
            assert_log(expression=is_url(value), message=f"Expected a URL in key 'file_url' of {label} but got an invalid URL string of length '{len(value)}'.")
        else:
            value = target.get(key)
            if value is None and media in ["image", "file"]:
                assert_type_value(obj=part.get('file_id'), type_or_value=str, name=f"key 'file_id' of {label} without media data or URL")
                assert_log(expression=bool(part['file_id'].strip()), message=f"Expected a nonempty 'file_id' in {label} but got '{part['file_id']}'.")
                return
            assert_type_value(obj=value, type_or_value=[str, bytes], name=f"key '{key}' of {label}")
            assert_log(expression=bool(value.strip() if isinstance(value, str) else value), message=f"Expected nonempty media data in key '{key}' of {label} but got empty or whitespace-only data.")
            if isinstance(value, str) and value.startswith("data:"):
                return

        if isinstance(value, str) and is_url(value):
            assert_log(expression=media != "file" or file_url, message=f"Expected a remote file URL in key 'file_url' of {label} but got one in key 'file_data'.")
            if not self._settings[f'download_{media}']:
                return
            if file_url:
                part.setdefault('filename', urlsplit(value).path.rsplit("/", 1)[-1] or "file")
                del part['file_url']
            if self._cancel.is_set():
                raise ClientInterrupt("Responses operation interrupted before downloading media.")
            success, message, value = download_file(url=value, name=media, retry=1, logger=self._logger)
            if not success:
                raise ValueError(message)
            self._logger.debug(message)
        if isinstance(value, bytes):
            success, message, encoded = encode_b64(obj=value, name=media, logger=self._logger)
        elif os.path.isfile(value):
            if media == "file":
                part.setdefault('filename', os.path.basename(value))
            success, message, encoded = read_as_b64(file_path=value, name=media, logger=self._logger)
        else:
            assert_log(expression=not os.path.isdir(value) and is_base64(value), message=f"Expected a file path or Base64 data in key '{key}' of {label} but got an invalid path or media string of length '{len(value)}'.")
            success, message, encoded = True, "", value
        if not success:
            raise ValueError(message)
        if message:
            self._logger.debug(message)
        if media == "audio":
            target[key] = encoded
            return
        if media == "file":
            assert_keys(obj=part, keys=['filename'], mode="required", name=label)
            assert_log(expression=bool(part['filename'].strip()), message=f"Expected a nonempty 'filename' in {label} but got '{part['filename']}'.")
            mime = mimetypes.guess_type(part['filename'])[0] or "application/octet-stream"
        else:
            mime = "image/jpeg" if media == "image" else "video/mp4"
        target[key] = f"data:{mime};base64,{encoded}"

    def get_context(self):
        return True, "Retrieved context.", copy.deepcopy(self._messages)

    def set_context(self, mode, messages, index, reverse_indexing):
        # parse arguments
        assert_type_value(obj=mode, type_or_value=["reset", "insert", "replace", "remove"], name="argument 'mode'")
        assert_type_value(obj=messages, type_or_value=[list, dict, None], name="argument 'messages'")
        assert_type_value(obj=index, type_or_value=int, name="argument 'index'")
        assert_type_value(obj=reverse_indexing, type_or_value=bool, name="argument 'reverse_indexing'")
        if messages is None:
            messages = []
        elif isinstance(messages, dict):
            messages = [messages]

        num_old_items = len(self._messages)
        num_new_items = len(messages)
        if mode != "reset":
            last_position = num_old_items if mode == "insert" else num_old_items - 1
            position = last_position - index if reverse_indexing else index
            assert_log(expression=0 <= position <= last_position, message=f"Expected argument 'index' to select a valid context position for mode '{mode}' but got '{index}'.")
            if mode == "remove":
                assert_log(expression=num_new_items == 0, message=f"Expected no items in argument 'messages' for mode 'remove' but got '{num_new_items}'.")
            else:
                assert_log(expression=num_new_items > 0, message=f"Expected at least one item in argument 'messages' for mode '{mode}' but got '{num_new_items}'.")

        try:
            self._validate_items(messages, "argument 'messages'")
            items = self._prepare_items(messages, name="argument 'messages'")
        except ValueError as e:
            return False, f"Failed to prepare context items: {e}"

        item_label = "item" if num_new_items == 1 else "items"
        if mode == "reset":
            context = items
            if num_new_items:
                message = f"Set new context with '{num_new_items}' {item_label}."
            else:
                message = "Cleared context." if self._messages else "Kept empty context."
        else:
            context = list(self._messages)
            if mode == "insert":
                if position == num_old_items:
                    message = f"Appended '{num_new_items}' {item_label} to context."
                else:
                    message = f"Inserted '{num_new_items}' {item_label} into context."
                context[position:position] = items
            elif mode == "replace":
                replaced = min(num_new_items, num_old_items - position)
                added = num_new_items - replaced
                if added:
                    message = f"Replaced '{replaced}' and added '{added}' item{'' if added == 1 else 's'} in context."
                else:
                    message = f"Replaced '{num_new_items}' {item_label} in context."
                context[position:position + len(items)] = items
            else:
                del context[position]
                message = f"Removed item '{position}' from context."

        hosted_shell_calls = self._infer_hosted_shell_calls(context, self._available_tools(context), previous=self._messages)
        self._awaited_tools(context, hosted_shell_calls=hosted_shell_calls)
        self._pending_hosted_shell_calls = hosted_shell_calls
        self._pending_context = context
        return True, message

    # Tool configuration

    def get_tools(self):
        if not self._tools:
            return True, "There are no tools defined.", []

        tools = copy.deepcopy(self._tools)
        return True, f"Retrieved '{len(tools)}' tool{'' if len(tools) == 1 else 's'}.", tools

    def set_tools(self, tools):
        # parse arguments
        assert_type_value(obj=tools, type_or_value=[list, dict, None], name="argument 'tools'")
        if tools is None:
            tools = []
        elif isinstance(tools, dict):
            tools = [tools]
        tools = copy.deepcopy(tools)
        self._validate_tools(tools, "argument 'tools'")

        if not tools:
            message = "Undefined all tools." if self._tools else "Kept zero tool definitions."
        elif tools == self._tools:
            message = f"Kept already existing tool definition{'' if len(tools) == 1 else 's'}."
        else:
            message = "Updated tool definitions." if self._tools else f"Set tool definition{'' if len(tools) == 1 else 's'}."
            lines = []
            num_existing = 0
            for index, tool in enumerate(tools):
                exists = tool in self._tools
                num_existing += int(exists)
                definition = self._tool_log_fields(tool)
                lines.append(f"{index}{'*' if exists else ''}: {format_obj(definition)}")
            if num_existing:
                lines.append(f"*tool existed before ('{num_existing}' of '{len(tools)}')")
            self._logger.info("Tool definitions:\n" + "\n".join(lines))
        self._pending_tools = tools
        return True, message

    def _load_jsonschema(self):
        try:
            return importlib.import_module("jsonschema")
        except ImportError:
            return None

    @staticmethod
    def _tool_log_fields(tool):
        # Hosted definitions can contain credentials and other private configuration.
        keys = ['type', 'name', 'description', 'parameters', 'strict'] if tool.get('type') in ["function", "custom"] else ['type', 'server_label']
        return {key: tool[key] for key in keys if key in tool}

    def _filter_log_tools(self, record):
        if not isinstance(record, dict):
            return record
        display = record.copy()
        if 'tools' in record:
            tools = record['tools']
            display['tools'] = [self._tool_log_fields(tool) for tool in tools if isinstance(tool, dict)] if isinstance(tools, list) else []
        # Stream events can wrap either a whole response or a single output item.
        for key in ['response', 'item']:
            if isinstance(record.get(key), dict):
                display[key] = self._filter_log_tools(record[key])
        if isinstance(record.get('output'), list):
            display['output'] = [self._filter_log_tools(item) for item in record['output']]
        return display

    def _tool_definitions(self, tools, name="tools"):
        for index, tool in enumerate(tools):
            location = f"{name}[{index}]"
            if tool['type'] != "namespace":
                yield None, tool, location
            else:
                for nested_index, nested in enumerate(tool['tools']):
                    yield tool['name'], nested, f"{location}.tools[{nested_index}]"

    def _validate_tools(self, tools, name):
        assert_type_value(obj=tools, type_or_value=list, name=name)
        for index, tool in enumerate(tools):
            location = f"{name}[{index}]"
            assert_type_value(obj=tool, type_or_value=dict, name=location)
            assert_type_value(obj=tool.get('type'), type_or_value=str, name=f"{location}.type")
            assert_log(expression=bool(tool['type'].strip()), message=f"Expected a non-whitespace character in {location}.type but got '{tool['type']}'.")
            if tool['type'] == "namespace":
                assert_keys(obj=tool, keys=['name', 'description', 'tools'], mode="required", name=location)
                assert_type_value(obj=tool['name'], type_or_value=str, name=f"{location}.name")
                assert_log(expression=bool(tool['name'].strip()), message=f"Expected a non-whitespace character in {location}.name but got '{tool['name']}'.")
                assert_type_value(obj=tool['description'], type_or_value=str, name=f"{location}.description")
                assert_type_value(obj=tool['tools'], type_or_value=list, name=f"{location}.tools")

        used_names = set()
        for namespace, tool, location in self._tool_definitions(tools, name):
            if namespace is not None:
                assert_type_value(obj=tool, type_or_value=dict, name=location)
                assert_type_value(obj=tool.get('type'), type_or_value=["function", "custom"], name=f"{location}.type")
            kind = tool['type']
            if kind in ["function", "custom", "mcp"] and 'defer_loading' in tool:
                assert_type_value(obj=tool['defer_loading'], type_or_value=bool, name=f"{location}.defer_loading")
            if kind == "mcp":
                label = tool.get('server_label')
                assert_type_value(obj=label, type_or_value=str, name=f"{location}.server_label")
                assert_log(expression=bool(label.strip()), message=f"Expected a non-whitespace character in {location}.server_label but got '{label}'.")
            if kind == "tool_search" and 'execution' in tool:
                assert_type_value(obj=tool['execution'], type_or_value=["server", "client"], name=f"{location}.execution")
            if kind not in ["function", "custom"]:
                continue
            assert_type_value(obj=tool.get('name'), type_or_value=str, name=f"{location}.name")
            assert_log(expression=bool(tool['name'].strip()), message=f"Expected a non-whitespace character in {location}.name but got '{tool['name']}'.")
            assert_log(expression=namespace is not None or tool['name'] not in ("auto", "always", "none", "text", "json"), message=f"Expected a non-reserved tool name in {location}.name but got '{tool['name']}'.")
            identifier = (namespace, tool['name'])
            assert_log(expression=identifier not in used_names, message=f"Expected a unique name in {location}.name but got duplicate '{tool['name']}'.")
            used_names.add(identifier)
            if 'description' in tool:
                assert_type_value(obj=tool['description'], type_or_value=[str, None], name=f"{location}.description")
            if kind == "function":
                assert_type_value(obj=tool.get('strict'), type_or_value=[bool, None], name=f"{location}.strict")
                schema = tool.get('parameters')
                assert_type_value(obj=schema, type_or_value=[dict, None], name=f"{location}.parameters")
                if schema is not None:
                    self._validate_parameters(schema, tool.get('strict'), f"{location}.parameters")

    def _validate_parameters(self, schema, strict, location):
        if '$schema' in schema:
            assert_type_value(obj=schema['$schema'], type_or_value=str, name=f"{location}.$schema")
        if 'type' in schema:
            types = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
            assert_log(expression="object" in types, message=f"Expected {location}.type to allow JSON object arguments but got '{schema['type']}'.")
        if strict:
            self._validate_strict_objects(schema, location)
        jsonschema = self._load_jsonschema()
        if jsonschema is None:
            return
        validator = jsonschema.validators.validator_for(schema)
        try:
            validator.check_schema(schema)
        except (jsonschema.exceptions.SchemaError, TypeError, ValueError, RecursionError) as e:
            raise UnrecoverableError(f"Invalid JSON Schema in {location}: {e}") from e
        if 'registry' in inspect.signature(validator).parameters:
            # Resolve references offline while the owner of the definition is known.
            referencing = importlib.import_module("referencing")
            draft = referencing.jsonschema.specification_with(validator.ID_OF(validator.META_SCHEMA))
            root = draft.create_resource(schema)
            pending = [(root, referencing.Registry().resolver_with_root(root))]
            try:
                while pending:
                    resource, resolver = pending.pop()
                    if isinstance(resource.contents, dict):
                        for key in ['$ref', '$dynamicRef', '$recursiveRef']:
                            if key in resource.contents and key in validator.VALIDATORS:
                                resolver.lookup(resource.contents[key])
                    pending.extend((child, resolver.in_subresource(child)) for child in resource.subresources())
            except (referencing.exceptions.Unresolvable, ValueError, TypeError, RecursionError) as e:
                raise UnrecoverableError(f"Invalid JSON Schema reference in {location}: {e}") from e

    def _validate_strict_objects(self, schema, location):
        if 'additionalProperties' in schema:
            value = schema['additionalProperties']
            observed = f"'{value}'" if isinstance(value, bool) else f"type '{type(value).__name__}'"
            assert_log(expression=value is False, message=f"Expected {location}.additionalProperties to be false for a strict function but got {observed}.")
        for key in ['properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas']:
            if isinstance(schema.get(key), dict):
                for field, child in schema[key].items():
                    if isinstance(child, dict):
                        self._validate_strict_objects(child, f"{location}.{key}.{field}")
        for key in ['items', 'prefixItems', 'allOf', 'anyOf', 'oneOf', 'contains', 'if', 'then', 'else', 'not']:
            children = schema.get(key)
            for child in children if isinstance(children, list) else [children]:
                if isinstance(child, dict):
                    self._validate_strict_objects(child, f"{location}.{key}")

    # Tool call tracking

    def _is_application_call(self, item, hosted_shell_calls):
        kind = item.get('type')
        if kind == "tool_search_call":
            return item.get('execution') == "client"
        if kind == "shell_call":
            environment = item.get('environment')
            if isinstance(environment, dict):
                return environment.get('type') not in ["container_auto", "container_reference"]
            return not any(item is call for call in hosted_shell_calls)
        return kind in self._TOOL_OUTPUT_TYPES

    def _awaited_tools(self, context, calls=None, known=None, diagnose=False, hosted_shell_calls=None):
        if calls is None:
            calls = {}
        if hosted_shell_calls is None:
            hosted_shell_calls = self._hosted_shell_calls
        for item in context:
            if self._is_application_call(item, hosted_shell_calls):
                call_id = item['call_id']
                assert_log(expression=call_id not in calls, message=f"Expected a unique pending application tool call ID but got duplicate '{call_id}'.")
                if known is not None:
                    known[call_id] = item
                if item.get('status') in [None, "completed"]:
                    calls[call_id] = item
            elif item.get('type') in self._TOOL_OUTPUT_TYPES.values():
                if item['type'] == "tool_search_output" and item.get('execution') == "server":
                    continue
                if item.get('status') not in [None, "completed"] and item['type'] != "apply_patch_call_output":
                    continue
                call_id = item.get('call_id')
                if item['type'] == "local_shell_call_output":
                    call_id = item['id']
                    matches = [key for key, call in calls.items() if call['type'] == "local_shell_call" and call_id in [key, call.get('id')]]
                    assert_log(expression=len(matches) <= 1, message=f"Expected key 'id' of local shell output to match at most one pending call but got '{len(matches)}' matches for '{call_id}'.")
                    if matches:
                        call_id = matches[0]
                if call_id is None and item['type'] == "function_call_output":
                    matches = [key for key, call in calls.items() if call['type'] == "function_call" and call['name'] == item['name'] and call.get('namespace') == item.get('namespace') and (call.get('caller') or {'type': "direct"}) == item.get('caller')]
                    if len(matches) == 1:
                        call_id = matches[0]
                    elif diagnose and known:
                        reason = "multiple pending calls match" if matches else "no pending call matches"
                        self._logger.warn(f"Could not associate function output for '{item['name']}' with local history: {reason}.")
                call = calls.get(call_id)
                if call is not None and self._TOOL_OUTPUT_TYPES[call['type']] == item['type']:
                    calls.pop(call_id)
                elif call_id is not None and diagnose and known:
                    previous = known.get(call_id)
                    if previous is None:
                        self._logger.warn(f"No matching local tool call for output ID '{call_id}'.")
                    elif self._TOOL_OUTPUT_TYPES[previous['type']] != item['type']:
                        self._logger.warn(f"Expected tool output type '{self._TOOL_OUTPUT_TYPES[previous['type']]}' for call '{call_id}' but got '{item['type']}'.")
                    else:
                        self._logger.warn(f"Tool call '{call_id}' is not awaiting an output; it may already have an output or be unfinished.")
        return calls

    def get_awaited_tools(self):
        awaited = list(self._awaited_tools(self._messages))
        if not awaited:
            message = "Awaiting '0' tool responses."
        else:
            message = f"Awaiting '{len(awaited)}' tool response{'' if len(awaited) == 1 else 's'}: {awaited}"
        return True, message, awaited

    # Prompt pipeline

    def _log_prompt(self, context, response_type, reset_context, num_added):
        setting = self._settings['logger_info_prompt']
        if setting is False:
            return
        added = f"'{num_added}' new item{'' if num_added == 1 else 's'}"
        if reset_context:
            action = f"Reset context{' with ' + added if num_added else ''} before requesting"
        elif num_added:
            action = f"Added {added} to context before requesting"
        else:
            action = "Requesting"
        if isinstance(response_type, dict):
            response_type = "tool subset" if 'tools' in response_type else "JSON schema"
        self._logger.info(f"{action} response type '{response_type}' with '{len(context)}' context item{'' if len(context) == 1 else 's'}.")
        if setting == 0 or not context:
            return
        if setting is True:
            indices = range(len(context))
        elif setting > 0:
            indices = range(max(0, len(context) - setting), len(context))
        else:
            indices = range(min(len(context), -setting))

        threshold = self._settings['logger_info_prompt_threshold']
        cutoff = self._settings['logger_info_prompt_cutoff']

        media_fields = {'image_url', 'file_url', 'file_data', 'video_url', 'data', 'encrypted_content'}

        def shorten(value, media=False):
            if isinstance(value, str) and len(value) > threshold:
                length = cutoff if media else threshold
                return value[:length] + "..."
            if isinstance(value, dict):
                fields = media_fields | {'result'} if value.get('type') == "image_generation_call" else media_fields
                return {key: shorten(item, key in fields) for key, item in value.items()}
            if isinstance(value, list):
                return [shorten(item) for item in value]
            return value

        lines = []
        for index in indices:
            item = self._filter_log_tools(context[index])
            kind = item.get('type', "item")
            label = item.get('role', kind) if kind == "message" else kind
            prefix = f"{escape['blue']}>{escape['end']} {index}"
            if kind == "message" and isinstance(item.get('content'), list) and item['content']:
                for part_index, part in enumerate(item['content']):
                    part_type = part['type']
                    suffix = f".{part_index}" if len(item['content']) > 1 else ""
                    details = {key: value for key, value in shorten(part).items() if key != 'type'}
                    content = details['text'] if part_type in ["input_text", "output_text"] and len(details) == 1 else details
                    lines.append(f"{prefix}{suffix} {label} ({part_type}): {format_obj(content, cutoff=None)}")
                metadata = {key: value for key, value in item.items() if key not in ['type', 'role', 'content']}
                if metadata:
                    lines.append(f"{prefix} {label} (metadata): {format_obj(shorten(metadata), cutoff=None)}")
            else:
                call_id = item.get('call_id')
                excluded = {'type'}
                if kind == "message":
                    excluded.add('role')
                if isinstance(call_id, str):
                    label += f" '{call_id}'"
                    excluded.add('call_id')
                details = {key: value for key, value in shorten(item).items() if key not in excluded}
                content = details['content'] if kind == "message" and set(details) == {'content'} else details
                lines.append(f"{prefix} {label}: {format_obj(content, cutoff=None)}")
        self._logger.info(f"{escape['blue']}{escape['bold']}{escape['underline']}Prompt{escape['end']}:\n" + "\n".join(lines))

    def _parse_usage(self, data, logs):
        def warn(message):
            self._logger.warn(message)
            logs.append(message)

        usage = {
            'tokens_input': None,
            'tokens_input_cached': None,
            'tokens_input_uncached': None,
            'tokens_output': None,
            'tokens_output_reasoning': None,
            'tokens_total': None
        }
        if data is None:
            warn("Received a response without token usage.")
            return usage
        if not isinstance(data, dict):
            warn(f"Expected a dictionary for response usage but got '{type(data).__name__}'.")
            return usage
        paths = {
            'tokens_input': ['input_tokens'],
            'tokens_input_cached': ['input_tokens_details', 'cached_tokens'],
            'tokens_output': ['output_tokens'],
            'tokens_output_reasoning': ['output_tokens_details', 'reasoning_tokens'],
            'tokens_total': ['total_tokens']
        }
        for key, path in paths.items():
            value = data
            for part in path:
                if not isinstance(value, dict):
                    if value is not None:
                        warn(f"Expected a dictionary for key '{path[0]}' in response usage but got {format_obj(value)}.")
                    break
                value = value.get(part)
            else:
                if type(value) is int and value >= 0:
                    usage[key] = value
                elif value is not None or len(path) == 1:
                    warn(f"Expected a non-negative integer for key '{'.'.join(path)}' in response usage but got {format_obj(value)}.")
        if usage['tokens_input'] is not None:
            if usage['tokens_input_cached'] is not None and usage['tokens_input_cached'] > usage['tokens_input']:
                warn(f"Expected cached input tokens to be at most '{usage['tokens_input']}' but got '{usage['tokens_input_cached']}'.")
                usage['tokens_input_cached'] = None
            usage['tokens_input_uncached'] = usage['tokens_input'] - (usage['tokens_input_cached'] or 0)
        if usage['tokens_output'] is not None and usage['tokens_output_reasoning'] is not None and usage['tokens_output_reasoning'] > usage['tokens_output']:
            warn(f"Expected reasoning output tokens to be at most '{usage['tokens_output']}' but got '{usage['tokens_output_reasoning']}'.")
            usage['tokens_output_reasoning'] = None
        return usage

    def _resolve_tool_choice(self, identifier):
        assert_type_value(obj=identifier, type_or_value=str, name="tool identifier in argument 'response_type'")
        assert_log(expression=identifier not in ["auto", "none", "text", "json", "always"], message=f"Expected a non-reserved tool identifier in argument 'response_type' but got '{identifier}'.")
        choices = []
        for tool in self._tools:
            kind = tool['type']
            if kind in ["function", "custom"]:
                if identifier == tool['name']:
                    choices.append({'type': kind, 'name': tool['name']})
            elif kind == "mcp":
                prefix = f"mcp/{tool.get('server_label', '')}"
                if tool.get('server_label') and (identifier == prefix or identifier.startswith(prefix + "/")):
                    choice = {'type': "mcp", 'server_label': tool['server_label']}
                    if identifier != prefix:
                        name = identifier[len(prefix) + 1:]
                        assert_log(expression=bool(name) and "/" not in name, message=f"Expected one MCP tool name after the server label in argument 'response_type' but got '{identifier}'.")
                        choice['name'] = name
                    choices.append(choice)
            elif identifier == kind:
                choices.append({'type': kind})
        assert_log(expression=len(choices) == 1, message=f"Expected tool identifier '{identifier}' to select exactly one configured tool but got '{len(choices)}' matches.")
        return choices[0]

    def _available_tools(self, context):
        configured = [(namespace, tool) for namespace, tool, _ in self._tool_definitions(self._tools)]
        search_modes = {tool.get('execution', "server") for _, tool in configured if tool['type'] == "tool_search"}
        router_search = any(tool['type'] == "openrouter:tool_search" for _, tool in configured)
        implicit = self._endpoint['api_flavor'] == "openrouter" and not (search_modes or router_search)
        deferred = [(namespace, tool) for namespace, tool in configured if tool.get('defer_loading') is True]
        active = configured.copy() if implicit else [entry for entry in configured if entry not in deferred]
        if implicit and deferred:
            active.append((None, {'type': "openrouter:tool_search"}))
        try:
            for _, mode, found in self._tool_discoveries(context, active, history=True):
                self._activate_tools(active, found, hosted=mode == "server")
        except ValueError as e:
            raise UnrecoverableError(str(e)) from e
        return active

    def _tool_discoveries(self, items, active, history):
        modes = {tool.get('execution', "server") for _, tool in active if tool['type'] == "tool_search"}
        router_search = any(tool['type'] == "openrouter:tool_search" for _, tool in active)
        visible = {item.get('call_id') for item in items if item.get('type') == "tool_search_call"} if history else set()
        pending = []
        for index, item in enumerate(items):
            kind = item.get('type')
            call_id = item.get('call_id')
            if kind == "tool_search_call":
                if item.get('status') in [None, "completed"]:
                    pending.append((call_id, item.get('execution', "server")))
            elif kind == "tool_search_output" and item.get('status') in [None, "completed"]:
                mode = item.get('execution')
                if mode is None:
                    mode = next((execution for key, execution in pending if key == call_id), "client" if call_id else "server")
                if (call_id, mode) in pending:
                    pending.remove((call_id, mode))
                elif not history or call_id in visible:
                    raise ValueError(f"Tool search result '{call_id}' does not match a preceding '{mode}' search call.")
                if history and mode not in modes:
                    continue  # The search tool may have changed since this turn.
                if not history and mode != "server":
                    raise ValueError(f"Expected a hosted tool search result in provider output but got execution mode '{mode}'.")
                yield index, mode, [(ns, tool) for ns, tool, _ in self._tool_definitions(item['tools'])]
            elif kind == "openrouter:tool_search" and self._endpoint['api_flavor'] == "openrouter" and (router_search or "server" in modes) and item.get('status') in [None, "completed"]:
                # Some routes return just the search receipt; others identify each match.
                names = None
                if 'matches' in item:
                    names = set()
                    if not isinstance(item['matches'], list):
                        raise ValueError(f"Expected a list in key 'matches' of OpenRouter tool search output but got type '{type(item['matches']).__name__}'.")
                    for match_index, match in enumerate(item['matches']):
                        if not isinstance(match, dict):
                            raise ValueError(f"Expected a dictionary for OpenRouter tool search match '{match_index}' but got type '{type(match).__name__}'.")
                        if not isinstance(match.get('tool_id'), str):
                            raise ValueError(f"Expected a string in key 'tool_id' of OpenRouter tool search match '{match_index}' but got type '{type(match.get('tool_id')).__name__}'.")
                        names.add(match['tool_id'])
                found = [(ns, tool) for ns, tool, _ in self._tool_definitions(self._tools)
                         if tool.get('defer_loading') is True and (names is None or tool.get('name') in names)]
                yield index, "server", found

    def _activate_tools(self, active, found, hosted=False):
        configured = [(ns, tool) for ns, tool, _ in self._tool_definitions(self._tools)]
        for namespace, tool in found:
            kind = tool['type']
            if kind not in ["function", "custom", "mcp"]:
                if not hosted and (namespace, tool) not in active:
                    active.append((namespace, tool))
                continue
            key = "server_label" if kind == "mcp" else "name"
            name = tool[key]
            original = next((entry for ns, entry in configured if ns == namespace and entry.get(key) == name
                             and entry['type'] in (["mcp"] if kind == "mcp" else ["function", "custom"])), None)
            if hosted and original is None:
                raise ValueError(f"Hosted tool search returned unconfigured tool '{name}'.")
            if original is not None:
                if original['type'] != kind or ('parameters' in tool and original.get('parameters') != tool['parameters']):
                    raise ValueError(f"Conflicting discovered definition for configured tool '{name}'.")
                tool = original
            # Loaded top-level functions can be called under their own name as a namespace.
            groups = [namespace, name] if namespace is None and kind == "function" else [namespace]
            for group in groups:
                matches = [entry for ns, entry in active if ns == group and entry.get(key) == name
                           and entry['type'] in (["mcp"] if kind == "mcp" else ["function", "custom"])]
                if matches:
                    if any(entry != tool for entry in matches):
                        raise ValueError(f"Conflicting discovered tool '{name}' in namespace '{group}'.")
                else:
                    active.append((group, tool))

    def _infer_hosted_shell_calls(self, items, tools, previous=(), provider_output=False):
        implicit = [item for item in items if item.get('type') == "shell_call" and item.get('environment') is None]
        if not implicit:
            return []
        environments = [tool.get('environment') for _, tool in tools if tool['type'] == "shell"]
        hosted = environments and all(isinstance(env, dict) and env.get('type') in ["container_auto", "container_reference"] for env in environments)
        outputs = {item['call_id'] for item in items if item.get('type') == "shell_call_output"} if provider_output else set()
        hosted_calls = []
        for item in implicit:
            retained = next((call for call in previous if call is item), None)
            if retained is None:
                # Context snapshots contain copies of the original items.
                retained = next((call for call in previous if call == item), None)
            if retained is not None:
                if not self._is_application_call(retained, self._hosted_shell_calls):
                    hosted_calls.append(item)
            elif hosted or item['call_id'] in outputs:
                hosted_calls.append(item)
        return hosted_calls

    def _validate_tool_selection(self, response, choice, tools, logs, hosted_shell_calls, known):
        output = response['output']
        flavor = self._endpoint['api_flavor']
        web_search_tools = {"web_search", "web_search_2025_08_26", "web_search_preview", "web_search_preview_2025_03_11", "openrouter:web_search"}
        call_types = {
            'custom_tool_call': {"custom"},
            'computer_call': {"computer", "computer_use_preview"},
            'web_search_call': web_search_tools,
            'mcp_call': {"mcp"},
            'mcp_approval_request': {"mcp"}
        }
        # Recognize Router receipts on every route so a foreign receipt cannot
        # pass as opaque output, but only match tools on OpenRouter.
        call_types['openrouter:web_search'] = web_search_tools if flavor == "openrouter" else set()
        call_types['openrouter:tool_search'] = {"openrouter:tool_search", "tool_search"} if flavor == "openrouter" else set()
        if flavor == "openrouter":
            for receipt in ["advisor", "apply_patch", "bash", "browser_use", "code_interpreter", "datetime",
                            "experimental__search_models", "file_search", "files", "fusion", "image_generation",
                            "memory", "shell", "subagent", "text_editor", "web_fetch"]:
                kind = f"openrouter:{receipt}"
                call_types[kind] = {kind}
        no_tools = choice == "none" or (choice == "auto" and not tools)
        required = choice == "required"
        selected = None
        if isinstance(choice, dict):
            if choice['type'] == "allowed_tools":
                selected = choice['tools']
                required = choice['mode'] == "required"
            else:
                selected = [choice]
                required = True

        usage = response.get('usage')
        server_tools = None
        if isinstance(usage, dict):
            server_tools = usage.get('server_tool_use')
            if flavor == "openrouter":
                server_tools = usage.get('server_tool_use_details', server_tools)
        searches = server_tools.get('web_search_requests') if isinstance(server_tools, dict) else None
        search_reported = type(searches) is int and searches > 0
        if no_tools and (search_reported or any(item['type'] == "program" for item in output)):
            raise ValueError("The response contains tool calls when none were requested.")
        search_allowed = not no_tools and any(tool['type'] in web_search_tools for _, tool in tools)
        if selected is not None:
            search_allowed &= any(tool['type'] in web_search_tools for tool in selected)
        if search_reported and not search_allowed:
            raise ValueError("Response web search usage does not match the requested tool selection.")

        has_call = False
        has_completed_call = False
        seen_ids = set(known)
        num_calls = 0
        num_functions = 0
        discoveries = {index: found for index, _, found in self._tool_discoveries(output, tools, history=False)}
        for index, item in enumerate(output):
            kind = item['type']
            completed = item.get('status') in [None, "completed"]
            if self._is_application_call(item, hosted_shell_calls):
                call_id = item['call_id']
                if call_id in seen_ids:
                    raise ValueError(f"Expected a unique application tool call ID but got duplicate '{call_id}'.")
                seen_ids.add(call_id)
                if completed:
                    num_calls += 1
            if index in discoveries:
                self._activate_tools(tools, discoveries[index], hosted=True)
            if kind in call_types:
                types = call_types[kind]
            elif kind.endswith("_call"):
                types = {kind.removesuffix("_call")}
            else:
                continue
            if no_tools:
                raise ValueError("The response contains tool calls when none were requested.")
            for namespace, tool in tools:
                tool_type = tool['type']
                if tool_type not in types:
                    continue
                if tool_type in ["function", "custom"]:
                    if item.get('name') != tool['name'] or item.get('namespace') != namespace:
                        continue
                    if selected is not None and not any(tool is configured for configured in self._tools):
                        continue
                if tool_type == "mcp" and item.get('server_label') != tool['server_label']:
                    continue
                if tool_type == "tool_search" and tool.get('execution', "server") != item.get('execution', "server"):
                    continue
                if selected is None or any(option['type'] == tool_type and all(item.get(k) == v for k, v in option.items() if k != 'type') for option in selected):
                    break
            else:
                raise ValueError(f"Response tool call of type '{kind}' does not match the requested tool selection.")
            has_call = True
            has_completed_call |= completed
            if kind == "function_call" and completed:
                num_functions += 1
        if response['status'] == "completed" and required and not has_completed_call:
            citation_only = flavor not in ["openai", "openrouter"] and not has_call and search_allowed and self._has_url_citation(output)
            if not (search_reported or citation_only):
                raise ValueError("The response does not contain a required tool call.")
        if flavor == "openai" and not self._settings['parallel_tool_calls'] and num_functions > 1:
            raise ValueError(f"Expected at most one completed function call with parallel calls disabled but got '{num_functions}'.")
        limit = self._settings['max_tool_calls']
        if limit is not None and num_calls > limit:
            raise ValueError(f"Expected at most '{limit}' completed application tool calls but got '{num_calls}'.")
        logs.append("Validated response tool selection.")
        return tools

    def _has_url_citation(self, output):
        return any(
            isinstance(annotation, dict) and annotation.get('type') == "url_citation"
            for item in output if item['type'] == "message" and isinstance(item['content'], list)
            for part in item['content'] if part['type'] == "output_text" and isinstance(part.get('annotations'), list)
            for annotation in part['annotations']
        )

    def _validate_function_calls(self, output, tools, logs):
        parsed_arguments = {}
        for item in output:
            if item['type'] != "function_call" or item.get('status') not in [None, "completed"]:
                continue
            name = item['name']
            namespace = item.get('namespace')
            matched = next((tool for group, tool in tools
                            if tool['type'] == "function" and group == namespace and tool.get('name') == name), None)
            if matched is None:
                raise ValueError(f"Response function call '{name}' does not match a configured function.")
            try:
                arguments = json.loads(item['arguments'], parse_constant=self._reject_json_constant)
            except (ValueError, RecursionError) as e:
                raise ValueError(f"Failed to decode JSON arguments for response function call '{name}': {e}") from e
            if not isinstance(arguments, dict):
                raise ValueError(f"Expected a JSON object in key 'arguments' of response function call '{name}' but got type '{type(arguments).__name__}'.")
            schema = matched.get('parameters')
            jsonschema = self._load_jsonschema() if schema is not None else None
            if jsonschema is not None:
                validator = jsonschema.validators.validator_for(schema)
                # Never fetch schemas referenced by a tool definition.
                if 'registry' in inspect.signature(validator).parameters:
                    referencing = importlib.import_module("referencing")
                    try:
                        error = next(validator(schema, registry=referencing.Registry()).iter_errors(arguments), None)
                    except (referencing.exceptions.Unresolvable, RecursionError) as e:
                        raise ValueError(f"Could not validate local JSON Schema references for '{name}': {e}") from e
                    if error is not None:
                        raise ValueError(f"Response arguments for function call '{name}' violate its JSON Schema: {error.message}")
                else:
                    message = "Skipping local function argument schema validation: installed jsonschema has no offline reference registry."
                    self._logger.warn(message, once=True)
                    logs.append(message)
            parsed_arguments[item['call_id']] = arguments
            logs.append(f"Validated JSON arguments for function call '{name}'.")
        return parsed_arguments

    @staticmethod
    def _reject_json_constant(value):
        raise ValueError(f"Invalid JSON constant '{value}'.")

    def _extract_response_json(self, text):
        # Decode the entire outer container, never a valid fragment of a malformed one.
        start = re.search(r'[\[\]{}]', text)
        if start is None or start.group() not in "[{":
            return None
        try:
            result, end = json.JSONDecoder(parse_constant=self._reject_json_constant).raw_decode(text, start.start())
        except (ValueError, RecursionError):
            return None
        return result if not re.search(r'[\[\]{}]', text[end:]) else None

    def prompt(self, text, reset_context, response_type):
        if self._cancel.is_set():
            raise ClientInterrupt("Responses generation interrupted.")

        # parse arguments
        assert_type_value(obj=text, type_or_value=[str, dict, list, None], name="argument 'text'")
        assert_type_value(obj=reset_context, type_or_value=bool, name="argument 'reset_context'")
        assert_type_value(obj=response_type, type_or_value=[str, dict], name="argument 'response_type'")
        tool_choice = "auto"
        text_format = {'type': "text"}
        parse_json = response_type == "json"
        if isinstance(response_type, dict):
            num_selectors = ('tools' in response_type) + ('schema' in response_type)
            assert_log(expression=num_selectors == 1, message=f"Expected exactly one of 'tools' or 'schema' in argument 'response_type' but got '{num_selectors}'.")
            if 'tools' in response_type:
                assert_keys(obj=response_type, keys=['tools', 'mode'], mode="whitelist", name="argument 'response_type'")
                assert_type_value(obj=response_type['tools'], type_or_value=list, name="argument 'response_type.tools'")
                assert_log(expression=bool(response_type['tools']), message=f"Expected at least one entry in argument 'response_type.tools' but got '{len(response_type['tools'])}'.")
                mode = response_type.get('mode', "auto")
                assert_type_value(obj=mode, type_or_value=["auto", "required"], name="argument 'response_type.mode'")
                tool_choice = {
                    'type': "allowed_tools",
                    'mode': mode,
                    'tools': [self._resolve_tool_choice(identifier) for identifier in response_type['tools']]
                }
            else:
                assert_keys(obj=response_type, keys=['schema', 'name', 'strict', 'description'], mode="whitelist", name="argument 'response_type'")
                assert_type_value(obj=response_type['schema'], type_or_value=dict, name="argument 'response_type.schema'")
                name = response_type.get('name', "response")
                assert_type_value(obj=name, type_or_value=str, name="argument 'response_type.name'")
                if self._endpoint['api_flavor'] == "openai":
                    assert_log(expression=re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is not None, message=f"Expected 1 to 64 ASCII letters, digits, underscores or hyphens in argument 'response_type.name' but got '{name}'.")
                else:
                    assert_log(expression=bool(name.strip()), message=f"Expected a non-whitespace character in argument 'response_type.name' but got '{name}'.")
                strict = response_type.get('strict', True)
                assert_type_value(obj=strict, type_or_value=bool, name="argument 'response_type.strict'")
                text_format = {
                    'type': "json_schema",
                    'name': name,
                    'schema': copy.deepcopy(response_type['schema']),
                    'strict': strict
                }
                if 'description' in response_type:
                    assert_type_value(obj=response_type['description'], type_or_value=str, name="argument 'response_type.description'")
                    text_format['description'] = response_type['description']
                tool_choice = "none"
                parse_json = True
        elif response_type in ["text", "json"]:
            tool_choice = "none"
            if parse_json:
                text_format = {'type': "json_object"}
        elif response_type == "always":
            tool_choice = "required"
        elif response_type not in ["auto", "none"]:
            tool_choice = self._resolve_tool_choice(response_type)
        assert_log(expression=response_type != "none" or reset_context or text not in [None, []], message="Expected argument 'text' or 'reset_context' to alter context when 'response_type' is 'none' but got no context change.")
        # set context
        previous = [] if reset_context else self._messages
        context = list(previous)
        history_length = len(context)
        hosted_shell_calls = [] if reset_context else self._hosted_shell_calls.copy()
        known = {}
        awaited = self._awaited_tools(context, known=known, hosted_shell_calls=hosted_shell_calls)
        new_hosted_shell_indices = []
        if text is None:
            items = []
        elif isinstance(text, list):
            items = text
        else:
            items = [text]
        for item in items:
            assert_type_value(obj=item, type_or_value=[str, dict], name="item in argument 'text'")
            if isinstance(item, str):
                if awaited:
                    call = next(iter(awaited.values()))
                    kind = self._TOOL_OUTPUT_TYPES[call['type']]
                    assert_log(expression=call['type'] in ["function_call", "custom_tool_call"], message=f"Expected a native '{kind}' item in argument 'text' for this tool result but got a string.")
                    item = {
                        'type': kind,
                        'call_id': call['call_id'],
                        'output': item
                    }
                else:
                    item = {
                        'type': "message",
                        'role': "user",
                        'content': item
                    }
            self._validate_items([item], "argument 'text'")
            context.append(item)
            if item.get('type') == "shell_call" and item.get('environment') is None:
                if self._infer_hosted_shell_calls([item], self._available_tools(context), previous=previous):
                    new_hosted_shell_indices.append(len(context) - 1)
                    hosted_shell_calls.append(item)
            self._awaited_tools([item], awaited, known=known, diagnose=response_type != "none", hosted_shell_calls=hosted_shell_calls)
        blocking = [call for call in awaited.values() if not call.get('async')]
        assert_log(expression=response_type == "none" or not blocking, message=f"Expected outputs for synchronous tools before requesting a response but got '{len(blocking)}' unanswered calls.")
        assert_log(expression=response_type != "always" or bool(self._tools), message=f"Expected at least one configured tool for argument 'response_type' to be 'always' but got '{len(self._tools)}'.")

        # parse media
        try:
            context[history_length:] = self._prepare_items(context[history_length:], name="prompt context")
        except ValueError as e:
            return False, f"Failed to prepare prompt items: {e}", None
        hosted_shell_calls = ([] if reset_context else self._hosted_shell_calls.copy()) + [context[index] for index in new_hosted_shell_indices]
        if response_type == "none":
            if not self._accept_success():
                raise ClientInterrupt("Responses generation interrupted.")
            self._pending_context = context
            self._pending_hosted_shell_calls = hosted_shell_calls
            return True, "Updated context without generating a response.", None
        tools = self._available_tools(context)
        self._log_prompt(context, response_type, reset_context, len(context) - history_length)

        # construct payload
        request_options = {
            'tool_choice': tool_choice,
            'text': {'format': text_format}
        }
        if self._settings['verbosity'] is not None and self._endpoint['api_flavor'] != "vllm":
            request_options['text']['verbosity'] = self._settings['verbosity']

        # use API
        success, message, response, timing = self._generate(context, request_options)
        if not success:
            return False, message, None

        # parse response
        logs = []
        output = response['output']
        parts = [part for item in output if item.get('type') == "message" and isinstance(item.get('content'), list) for part in item['content']]
        refusals = [part['refusal'] for part in parts if part.get('type') == "refusal"]
        if refusals:
            reason = "\n".join(refusals).strip() or "No refusal reason provided."
            return False, f"Model refused the request: {reason}", None
        details = response.get('incomplete_details')
        if response['status'] == "incomplete" and isinstance(details, dict) and details.get('reason') == "content_filter":
            return False, "Responses API reported incomplete output due to content filtering.", None
        messages = [item for item in output if item['type'] == "message" and item['role'] == "assistant"]
        if parse_json:
            final_answers = [item for item in messages if item.get('phase') == "final_answer"]
            messages = final_answers or [item for item in messages if item.get('phase') != "commentary"]
        completion = "".join(
            item['content'] if isinstance(item['content'], str) else
            "".join(part['text'] for part in item['content'] if part['type'] == "output_text")
            for item in messages
        )
        completed = response['status'] == "completed"
        try:
            output_hosted_calls = self._infer_hosted_shell_calls(output, tools, provider_output=True)
            tools = self._validate_tool_selection(response, tool_choice, tools, logs, output_hosted_calls, known)
            parsed_arguments = self._validate_function_calls(output, tools, logs)
            output_awaited = self._awaited_tools(output, hosted_shell_calls=output_hosted_calls)
        except (ValueError, UnrecoverableError) as e:
            return False, str(e), None
        if completed and not completion.strip():
            has_output = (
                any(item['type'] != "message" and (
                    item['type'] != "reasoning" or item.get('summary') or item.get('content') or item.get('encrypted_content')
                ) for item in output)
                or any(part['type'] not in ["output_text", "input_text"] for part in parts)
            )
            if response_type == "text" or not (has_output or parse_json):
                return False, "The completed response does not contain the requested output.", None
        result_tools = copy.deepcopy(list(output_awaited.values()))
        for tool in result_tools:
            if tool['type'] == "function_call":
                tool['arguments'] = parsed_arguments[tool['call_id']]
        result = {
            'text': completion,
            'refusal': "",
            'reasoning': copy.deepcopy([item for item in output if item.get('type') == "reasoning"]),
            'tools': result_tools,
            'usage': {**self._parse_usage(response.get('usage'), logs), **timing},
            'logs': logs,
            'response': response
        }
        if parse_json:
            try:
                result['text'] = json.loads(completion, parse_constant=self._reject_json_constant)
            except (ValueError, RecursionError):
                result['text'] = None
                if completed:
                    if response_type == "json":
                        result['text'] = self._extract_response_json(completion)
                    if result['text'] is None:
                        return False, "Failed to parse structured response text as JSON.", None
                    message = "Extracted JSON from the completed response text."
                    self._logger.warn(message)
                    logs.append(message)
            else:
                logs.append("Decoded response text as JSON.")

        # finalize response
        if self._settings['logger_info_response']:
            reasoning_parts = []
            for item in result['reasoning']:
                summary = [part['text'] for part in item.get('summary') or [] if isinstance(part.get('text'), str) and part['text'].strip()]
                reasoning_parts.extend(summary or [part['text'] for part in item.get('content') or [] if part['type'] == "reasoning_text"])
            reasoning = "\n".join(reasoning_parts)
            tool_messages = []
            for index, tool in enumerate(result['tools']):
                prefix = f"{index}: " if len(result['tools']) > 1 else ""
                tool_messages.append(prefix + format_obj(tool))
            if sum([reasoning != "", completion != "", bool(tool_messages)]) > 1:
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Mixed-response{escape['end']}:\n"
                if reasoning != "":
                    response_msg += f"\n{escape['yellow']}{escape['bold']}>{escape['end']} Reasoning\n{escape['yellow']}{escape['bold']}'{escape['end']}\n{reasoning}\n{escape['yellow']}{escape['bold']}'{escape['end']}\n"
                if completion != "":
                    response_msg += f"\n{escape['cyan']}{escape['bold']}>{escape['end']} Text\n{escape['cyan']}{escape['bold']}'{escape['end']}\n{completion}\n{escape['cyan']}{escape['bold']}'{escape['end']}\n"
                if tool_messages:
                    tool_msg = ",\n".join(tool_messages)
                    if len(tool_messages) > 1:
                        tool_msg = f"[{tool_msg}]"
                    response_msg += f"\n{escape['white']}{escape['bold']}>{escape['end']} Tool-call{'' if len(tool_messages) == 1 else 's'}\n{tool_msg}\n"
            elif reasoning != "":
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Reasoning-response{escape['end']}:\n{escape['yellow']}{escape['bold']}'{escape['end']}\n{reasoning}\n{escape['yellow']}{escape['bold']}'{escape['end']}"
            elif completion != "":
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Text-response{escape['end']}:\n{escape['cyan']}{escape['bold']}'{escape['end']}\n{completion}\n{escape['cyan']}{escape['bold']}'{escape['end']}"
            elif tool_messages:
                tool_msg = "\n".join(tool_messages)
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Tool-response{escape['end']}:\n{tool_msg}"
            else:
                response_msg = f"{escape['green']}{escape['bold']}{escape['underline']}Response{escape['end']}:\nReceived '{len(output)}' output item{'' if len(output) == 1 else 's'}."
        saved_output = copy.deepcopy(output)
        self._pending_context = context + saved_output
        self._pending_hosted_shell_calls = hosted_shell_calls + [
            saved for item, saved in zip(output, saved_output) if any(item is call for call in output_hosted_calls)
        ]
        if self._endpoint['api_flavor'] == "openai":
            self._pending_openai_reasoning = {
                (item['id'], item['encrypted_content']) for item in output if item.get('type') == "reasoning"
                and isinstance(item.get('id'), str) and isinstance(item.get('encrypted_content'), str)
            }
        message = f"Generated response '{response['id']}' with status '{response['status']}' in '{result['usage']['duration']:.3f}s'."
        if not self._accept_success():
            raise ClientInterrupt("Responses generation interrupted.")
        logs.append(message)
        if self._settings['logger_info_response']:
            self._logger.info(response_msg)
        return True, message, result

    # Compaction

    def compact(self, input_items):
        stamp = time.perf_counter()
        if self._cancel.is_set():
            raise ClientInterrupt("Responses compaction interrupted.")

        # parse arguments
        assert_log(expression=self._endpoint['api_flavor'] in ["openai", "openresponses"], message=f"Expected the OpenAI or Open Responses flavor for compaction but got '{self._endpoint['api_flavor']}'.")
        try:
            assert_type_value(obj=input_items, type_or_value=[str, list], name="argument 'input_items'")
            if isinstance(input_items, list):
                self._validate_items(input_items, "argument 'input_items'")
            input_items = self._prepare_items(input_items)
        except ValueError as e:
            return False, f"Failed to prepare compaction input: {e}", None
        if isinstance(input_items, list):
            self._awaited_tools(input_items, known={}, diagnose=True)

        # retrieve API key
        success, message, api_key = self.get_api_key()
        if not success:
            raise UnrecoverableError(message)

        # construct payload
        data = {
            'model': self._settings['model'],
            'input': self._prepare_outgoing_items(input_items)
        }
        if self._endpoint['api_flavor'] == "openai" and self._settings['service_tier'] is not None:
            data['service_tier'] = "flex" if self._settings['service_tier'] == "price" else "priority"
        if self._settings['instructions'] is not None:
            data['instructions'] = self._settings['instructions']

        url = urlsplit(self._endpoint['api_url'])
        api_url = urlunsplit(url._replace(path=url.path.rstrip("/") + "/compact"))

        # use API
        success, message, response = self._request(api_url=api_url, data=data, api_key=api_key)
        if not success:
            return False, message, None

        # parse response
        try:
            assert_type_value(obj=response, type_or_value=dict, name="compaction response")
            if response.get('error') is not None:
                return False, f"Responses API returned a compaction error: {format_obj(response['error'])}", None
            assert_keys(obj=response, keys=['id', 'object', 'output'], mode="required", name="compaction response")
            assert_type_value(obj=response['id'], type_or_value=str, name="key 'id' in compaction response")
            assert_log(expression=bool(response['id'].strip()), message=f"Expected a non-whitespace character in key 'id' of the compaction response but got '{response['id']}'.")
            assert_type_value(obj=response['object'], type_or_value="response.compaction", name="key 'object' in compaction response")
            self._validate_items(response['output'], "compaction output")
        except UnrecoverableError as e:
            return False, f"Failed to parse compaction response: {e}", None

        # finalize response
        if not self._accept_success():
            raise ClientInterrupt("Responses compaction interrupted.")
        message = f"Compacted context in '{time.perf_counter() - stamp:.3f}s'."
        return True, message, response
