import os
import copy
import json
import uuid
import threading
import importlib.util
import multiprocessing
from pathlib import Path
from datetime import datetime, timedelta

import nimbro_api
from nimbro_api.utility.io import decode_b64, read_as_b64
from nimbro_api.utility.misc import UnrecoverableError, assert_type_value, assert_keys, assert_log
from ..client.responses import Responses

def test_001_utilities():
    client = Responses()

    settings = client.get_settings()
    assert_type_value(obj=settings['endpoint']['key_type'], type_or_value="environment", name="key 'key_type' of default endpoint")
    key_name = f"NIMBRO_API_TEST_KEY_{uuid.uuid4().hex}"
    settings['endpoint']['key_value'] = key_name
    key_now = "supersecretkey"
    try:
        os.environ[key_name] = key_now
        success, message, api_key = client.get_api_key(endpoint=settings['endpoint'])
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=api_key, type_or_value=key_now, name="API key")
        assert_type_value(obj=os.getenv(key_name), type_or_value=key_now, name=f"environment variable '{key_name}' (pre)")

        key_after = "updated-test-key"
        success, message = nimbro_api.set_api_key(name=key_name, key=key_after)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=os.getenv(key_name), type_or_value=key_after, name=f"environment variable '{key_name}' (post)")
    finally:
        os.environ.pop(key_name, None)
        nimbro_api.clear_cache(category="keys", identifier=key_name, mute=True)

def test_002_endpoint():
    client = Responses()

    success, message, models = client.get_models()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=models, type_or_value=list, name="result of get_models()")

# offline utilities

def test_003_utilities_context_config():
    client = Responses(retry=False)

    hello = {'role': "user", 'content': "Hello"}
    hi = {'role': "assistant", 'content': "Hi"}
    system = {'role': "system", 'content': "Be helpful"}
    new = {'role': "user", 'content': "New"}
    answer = {'role': "assistant", 'content': "Answer"}
    for mode, messages, index, reverse_indexing, expected_success, expected in [
        ("remove", None, 0, True, False, []),
        ("replace", hello, 0, True, False, []),
        ("insert", hello, 0, True, True, [hello]),
        ("insert", hi, 0, True, True, [hello, hi]),
        ("insert", system, 0, False, True, [system, hello, hi]),
        ("replace", [new, answer], 2, False, True, [system, hello, new, answer]),
        ("remove", None, 0, False, True, [hello, new, answer]),
        ("replace", [{}], 0, True, False, [hello, new, answer]),
        ("reset", None, 0, True, True, [])
    ]:
        success, message = client.set_context(mode=mode, messages=messages, index=index, reverse_indexing=reverse_indexing)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success == expected_success, message=f"Expected context mode '{mode}' to return '{expected_success}' but got '{success}': {message}")

        success, message, context = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=context, type_or_value=list, name="context")
        expected = [dict(item, type="message") for item in expected]
        assert_log(expression=context == expected, message=f"Expected context to be '{expected}' but got '{context}'.")
        context.clear()

    success, message, result = client.prompt(text="Remember 372", response_type="none", temperature=0)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=result, type_or_value=None, name="result of prompt()")
    assert_type_value(obj=client.get_settings('temperature'), type_or_value=None, name="restored temperature")

def test_004_utilities_tool_config():
    client = Responses(retry=False)

    tool_definitions = [{
        'type': "function",
        'name': name,
        'description': None,
        'parameters': {
            'type': "object",
            'properties': {
                'options': {
                    'type': "object",
                    'properties': {'text': {'type': "string"}},
                    'required': ['text'],
                    'additionalProperties': False
                }
            },
            'required': ['options'],
            'additionalProperties': False
        },
        'strict': True
    } for name in ["speak", "translate"]]
    namespaces = [{
        'type': "namespace",
        'name': name,
        'description': f"Tools for {name}.",
        'tools': [tool_definitions[0]]
    } for name in ["announcements", "conversations"]]
    for definitions in [tool_definitions, tool_definitions[0], [], None, namespaces]:
        success, message = client.set_tools(tools=definitions)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        expected = [definitions] if isinstance(definitions, dict) else definitions or []
        success, message, tools = client.get_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=tools, type_or_value=list, name="tools")
        assert_log(expression=tools == expected, message=f"Expected tools to match definitions '{expected}' but got '{tools}'.")

        tools.clear()
        success, message, tools = client.get_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=tools, type_or_value=list, name="tools")
        assert_log(expression=tools == expected, message=f"Expected mutating returned tools to leave definitions unchanged but got '{tools}'.")

    duplicate = dict(namespaces[0], tools=[tool_definitions[0], tool_definitions[0]])
    invalid_definitions = [
        ([tool_definitions[0], tool_definitions[0]], "Expected duplicate top-level function names to fail."),
        ([duplicate, namespaces[1]], "Expected duplicate function names within a namespace to fail."),
        ({'type': "namespace", 'name': "announcements", 'tools': [tool_definitions[0]]}, "Expected a namespace without a description to fail.")
    ]
    if importlib.util.find_spec("jsonschema") is not None:
        invalid = copy.deepcopy(tool_definitions[0])
        invalid['parameters']['properties']['options']['type'] = "invalid"
        invalid_definitions.append((invalid, "Expected an invalid function parameter schema to fail."))
    for definitions, expectation in invalid_definitions:
        success, message = client.set_tools(tools=definitions)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=not success, message=expectation)

        success, message, tools = client.get_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=tools, type_or_value=list, name="tools")
        assert_log(expression=tools == namespaces, message=f"Expected failed tool validation to leave definitions unchanged but got '{tools}'.")

    # Resolve a pending call with a string tool result.
    call = {
        'type': "function_call",
        'call_id': "call_number",
        'name': "get_number",
        'arguments': "{}"
    }
    success, message = client.set_context(messages=call)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    for supplied, expected in [(None, ["call_number"]), ("372", [])]:
        if supplied is not None:
            success, message, result = client.prompt(text=supplied, response_type="none")
            assert_type_value(obj=success, type_or_value=bool, name="success")
            assert_type_value(obj=message, type_or_value=str, name="message")
            assert_log(expression=success, message=message)
            assert_type_value(obj=result, type_or_value=None, name="result of prompt()")
        success, message, awaited = client.get_awaited_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
        assert_log(expression=awaited == expected, message=f"Expected pending call IDs '{expected}' but got '{awaited}'.")

def test_005_utilities_media():
    client = Responses()
    assets = os.path.join(nimbro_api.__path__[0], "test", "assets")

    def check_media(value, filename, mime=None):
        assert_type_value(obj=value, type_or_value=str, name=f"encoded media for '{filename}'")
        if mime is not None:
            prefix, _, value = value.partition(",")
            assert_type_value(obj=prefix, type_or_value=f"data:{mime};base64", name=f"data URL prefix for '{filename}'")
        success, message, data = decode_b64(string=value)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=data, type_or_value=bytes, name="decoded media")
        assert_log(expression=data == Path(assets, filename).read_bytes(), message=f"Expected the original bytes from '{filename}'.")

    messages = [{
        'role': "user",
        'content': [
            {'type': "input_image", 'image_url': os.path.join(assets, "test.png")},
            {'type': "input_file", 'file_data': os.path.join(assets, "test.pdf")},
            {'type': "input_audio", 'input_audio': {'data': os.path.join(assets, "test.wav"), 'format': "wav"}},
            {'type': "input_video", 'video_url': os.path.join(assets, "test.mp4")}
        ]
    }]
    before = copy.deepcopy(messages)
    success, message = client.set_context(messages=messages)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    parts = context[0]['content']
    check_media(parts[0]['image_url'], "test.png", "image/jpeg")
    check_media(parts[1]['file_data'], "test.pdf", "application/pdf")
    check_media(parts[2]['input_audio']['data'], "test.wav")
    check_media(parts[3]['video_url'], "test.mp4", "video/mp4")
    assert_log(expression=messages == before, message="Expected conversion not to mutate caller input.")
    for kind in ["function_call_output", "custom_tool_call_output", "computer_call_output"]:
        part = {
            'type': "computer_screenshot" if kind == "computer_call_output" else "input_image",
            'image_url': os.path.join(assets, "test.png")
        }
        item = {
            'type': kind,
            'call_id': "call_image",
            'output': part if kind == "computer_call_output" else [part]
        }
        before = copy.deepcopy(item)
        success, message = client.set_context(messages=item)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        success, message, context = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=context, type_or_value=list, name="tool context")
        output = context[0]['output']
        converted = output if isinstance(output, dict) else output[0]
        assert_log(expression=converted['type'] == part['type'], message="Expected embedded tool media with its native type.")
        check_media(converted['image_url'], "test.png", "image/jpeg")
        assert_log(expression=item == before, message="Expected caller-owned tool output not to change.")

# text completions

def _vllm_model():
    success, _, _ = nimbro_api.get_api_key(name="VLLM_API_KEY", retry=False, mute=True)
    if not success:
        return False, "Skipped: VLLM_API_KEY is not configured.", None
    client = Responses(endpoint="vLLM")
    success, message, models = client.get_models(retry=False, mute=True, timeout_connect=1, timeout_read=2)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    if not success and message.startswith("Failed to receive response from Models API ") and any(
        f": {error}(" in message for error in ["ConnectError", "ConnectTimeout"]
    ):
        return False, "Skipped: Local vLLM endpoint is unavailable.", None
    assert_log(expression=success, message=message)
    assert_type_value(obj=models, type_or_value=list, name="models")
    if not models:
        return False, "Skipped: vLLM endpoint is not hosting any models.", None
    return True, message, models[-1]

def _switch_context(client, settings, text, response_type="text"):
    success, message, before = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=before, type_or_value=list, name="context before switching")
    assert_log(expression=bool(before), message="Expected populated history before switching providers.")
    success, message = client.set_settings(settings=settings)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    for name, value in settings.items():
        assert_type_value(obj=client.get_settings(name), type_or_value=value, name=f"setting '{name}' after switching")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context after switching")
    assert_log(expression=context == before, message="Expected provider switching to preserve native history.")
    success, message, completion = client.prompt(text=text, response_type=response_type)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion after switching")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context after continuation")
    user_message = {
        'type': "message",
        'role': "user",
        'content': text
    }
    assert_log(expression=context == before + [user_message] + completion['response']['output'], message="Expected cross-provider continuation to append native output without rewriting prior history.")
    return completion

def _text_completions(switch_settings=None, **kwargs):
    client = Responses(kwargs)

    recall_prompt = "What number did I give you?"
    for text, reset_context in [("Remember the number 372. Reply briefly.", False), (recall_prompt, False), ("Say hello.", True)]:
        success, message, before = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=before, type_or_value=list, name="context before generation")
        if reset_context:
            before = []

        success, message, completion = client.prompt(text=text, reset_context=reset_context, response_type="text")
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=completion, type_or_value=dict, name="completion")
        assert_keys(obj=completion, keys=['text', 'refusal', 'reasoning', 'tools', 'usage', 'logs', 'response'], mode="match", name="completion")
        assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
        assert_type_value(obj=completion['refusal'], type_or_value="", name="refusal in completion")
        assert_type_value(obj=completion['reasoning'], type_or_value=list, name="reasoning in completion")
        assert_log(expression=completion['tools'] == [], message="Expected no tool calls for a text response.")
        assert_type_value(obj=completion['response'], type_or_value=dict, name="native response in completion")
        assert_log(expression=len(completion['text']) > 0, message="Expected text in completion to be a non-empty string.")
        if text == recall_prompt:
            assert_log(expression="372" in completion['text'], message=f"Expected text to recall '372' but got '{completion['text']}'.")
        assert_type_value(obj=completion['usage'], type_or_value=dict, name="usage in completion")
        for key in ['tokens_input', 'tokens_input_cached', 'tokens_input_uncached', 'tokens_output', 'tokens_output_reasoning', 'tokens_total']:
            assert_type_value(obj=completion['usage'][key], type_or_value=[int, None], name=f"usage '{key}'")
        for key in ['stamp_start', 'stamp_stop']:
            value = completion['usage'][key]
            assert_type_value(obj=value, type_or_value=str, name=f"usage '{key}'")
            assert_log(expression=datetime.fromisoformat(value).utcoffset() == timedelta(0), message=f"Expected UTC for usage '{key}' but got '{value}'.")
        duration = completion['usage']['duration']
        assert_type_value(obj=duration, type_or_value=float, name="usage 'duration'")
        assert_log(expression=duration >= 0, message=f"Expected non-negative duration but got '{duration}'.")
        assert_type_value(obj=completion['logs'], type_or_value=list, name="logs in completion")
        assert_log(expression=len(completion['logs']) > 0, message="Expected to find at least one log in completion.")
        for i, log in enumerate(completion['logs']):
            assert_type_value(obj=log, type_or_value=str, name=f"log '{i}' in completion logs")

        success, message, context = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=context, type_or_value=list, name="context")
        user_message = {
            'type': "message",
            'role': "user",
            'content': text
        }
        assert_log(expression=context == before + [user_message] + completion['response']['output'], message="Expected complete native history.")
        if switch_settings is not None and text == recall_prompt:
            completion = _switch_context(client, switch_settings, "What number did I give you? Reply using digits.")
            assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion after switching")
            assert_log(expression="372" in completion['text'], message=f"Expected retained number after switching but got '{completion['text']}'.")

    success, message = client.set_context(messages={'role': "user", 'content': "Say goodbye."})
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message, before = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=before, type_or_value=list, name="context before generation")
    success, message, completion = client.prompt()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context == before + completion['response']['output'], message="Expected generation without new input.")

def test_006_openai_text_completions():
    return _text_completions(endpoint="OpenAI", model="gpt-6-luna", stream=False)

def test_007_openai_text_completions_stream():
    return _text_completions(endpoint="OpenAI", model="gpt-6-luna", stream=True)

def test_008_openrouter_text_completions():
    return _text_completions(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=False)

def test_009_openrouter_text_completions_stream():
    return _text_completions(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=True)

def test_010_vllm_text_completions():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _text_completions(endpoint="vLLM", model=model, stream=False)

def test_011_vllm_text_completions_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _text_completions(endpoint="vLLM", model=model, stream=True)

def test_012_openai_openrouter_text_switch():
    for stream in [False, True]:
        _text_completions(endpoint="OpenAI", model="gpt-6-luna", stream=stream, switch_settings={'endpoint': "OpenRouter", 'model': "~google/gemini-flash-latest"})

def test_013_openrouter_openai_text_switch():
    for stream in [False, True]:
        _text_completions(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=stream, switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_014_openrouter_stop():
    client = Responses(endpoint="OpenRouter", model="~google/gemini-flash-latest")
    for stop in ["red", ["red", "green", "blue"]]:
        for word in [stop] if isinstance(stop, str) else stop:
            success, message, completion = client.prompt(
                text=f"Copy exactly the following text without quotes, formatting, or commentary: alpha {word} omega",
                reset_context=True, response_type="text", stop=stop
            )
            assert_type_value(obj=success, type_or_value=bool, name="success")
            assert_type_value(obj=message, type_or_value=str, name="message")
            assert_log(expression=success, message=message)
            assert_type_value(obj=completion, type_or_value=dict, name="completion")
            assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
            assert_log(expression=completion['text'].strip() == "alpha", message=f"Expected generation to stop before '{word}' but got '{completion['text']}'.")

# structured output

def _json_completions(schema=False, switch_settings=None, **kwargs):
    client = Responses(kwargs)

    if schema:
        expected = {'archive_slot_17': 372}
        text = "Return the integer 372 in the JSON object specified by the response schema."
        response_type = {
            'name': "answer",
            'schema': {
                'type': "object",
                'properties': {'archive_slot_17': {'type': "integer"}},
                'required': ['archive_slot_17'],
                'additionalProperties': False
            },
            'strict': True
        }
    else:
        response_type = "json"
        expected = {'number': 372}
        text = (
            "Return exactly one JSON object with the single key \"number\" and the integer value 372: "
            "{\"number\": 372}. Do not add other keys."
        )
    success, message, completion = client.prompt(text=text, response_type=response_type)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=dict, name="text in completion")
    assert_log(expression=completion['text'] == expected, message=f"Expected parsed structured output '{expected}' but got '{completion['text']}' with status '{completion['response']['status']}'.")

    def check_schema_text(output):
        messages = [item for item in output if item.get('type') == "message" and item.get('role') == "assistant" and item.get('phase') != "commentary"]
        final_answers = [item for item in messages if item.get('phase') == "final_answer"]
        native_text = "".join(
            item['content'] if isinstance(item['content'], str) else
            "".join(part['text'] for part in item['content'] if part.get('type') == "output_text")
            for item in (final_answers or messages)
        )
        parsed = json.loads(native_text)
        assert_log(expression=parsed == expected, message=f"Expected native schema response text to contain '{expected}' but got '{parsed}'.")

    output = completion['response']['output']
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context[1:] == output, message="Expected context to retain the native structured response.")
    if schema:
        check_schema_text(output)
    if switch_settings is not None:
        completion = _switch_context(client, switch_settings, "Return the same JSON object as before, using the same number and no other keys.", response_type=response_type)
        assert_type_value(obj=completion['text'], type_or_value=dict, name="parsed JSON after switching")
        assert_log(expression=completion['text'] == expected, message=f"Expected structured history reuse after switching but got '{completion['text']}'.")
        if schema:
            check_schema_text(completion['response']['output'])

def test_015_openai_json():
    return _json_completions(endpoint="OpenAI", model="gpt-6-luna", stream=False)

def test_016_openai_json_stream():
    return _json_completions(endpoint="OpenAI", model="gpt-6-luna", stream=True)

def test_017_openrouter_json():
    return _json_completions(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=False)

def test_018_openrouter_json_stream():
    return _json_completions(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=True)

def test_019_vllm_json():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _json_completions(endpoint="vLLM", model=model, stream=False)

def test_020_vllm_json_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _json_completions(endpoint="vLLM", model=model, stream=True)

def test_021_openai_json_schema():
    return _json_completions(schema=True, endpoint="OpenAI", model="gpt-6-luna", stream=False)

def test_022_openai_json_schema_stream():
    return _json_completions(schema=True, endpoint="OpenAI", model="gpt-6-luna", stream=True, timeout_chunk_next=20)

def test_023_openrouter_json_schema():
    return _json_completions(schema=True, endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=False)

def test_024_openrouter_json_schema_stream():
    return _json_completions(schema=True, endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=True)

def test_025_vllm_json_schema():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _json_completions(schema=True, endpoint="vLLM", model=model, stream=False)

def test_026_vllm_json_schema_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _json_completions(schema=True, endpoint="vLLM", model=model, stream=True)

def test_027_openai_openrouter_json_switch():
    for stream in [False, True]:
        _json_completions(endpoint="OpenAI", model="gpt-6-luna", stream=stream, switch_settings={'endpoint': "OpenRouter", 'model': "~google/gemini-flash-latest"})

def test_028_openrouter_openai_json_switch():
    for stream in [False, True]:
        _json_completions(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=stream, switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_029_openai_openrouter_json_schema_switch():
    for stream in [False, True]:
        _json_completions(schema=True, endpoint="OpenAI", model="gpt-6-luna", stream=stream, timeout_chunk_next=20, switch_settings={'endpoint': "OpenRouter", 'model': "~google/gemini-flash-latest"})

def test_030_openrouter_openai_json_schema_switch():
    for stream in [False, True]:
        _json_completions(schema=True, endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=stream, timeout_chunk_next=20, switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

# reasoning

def _reasoning_completion(switch_settings=None, require_readable=False, **kwargs):
    client = Responses(kwargs)

    success, message, completion = client.prompt(
        text="Find the smallest positive integer n with n modulo 17 = 5 and n modulo 19 = 7. Reply with only n."
    )
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=completion['text'].strip() == "311", message=f"Expected arithmetic answer '311' but got '{completion['text']}'.")
    reasoning = [item for item in completion['response']['output'] if item.get('type') == "reasoning"]
    assert_log(expression=bool(reasoning) and completion['reasoning'] == reasoning, message=f"Expected preserved native reasoning but got output types '{[item.get('type') for item in completion['response']['output']]}' with usage '{completion['usage']}' and status '{completion['response']['status']}'.")
    if kwargs.get('endpoint') == "OpenAI":
        assert_log(expression=any(item.get('encrypted_content') for item in reasoning), message="Expected encrypted reasoning to exercise replay.")
    if require_readable:
        readable = any(
            part.get('type') == kind and part['text'].strip()
            for item in reasoning if 'format' in item
            for key, kind in [('summary', "summary_text"), ('content', "reasoning_text")]
            for part in item.get(key) or []
        )
        assert_log(expression=readable, message="Expected readable OpenRouter reasoning to replay on OpenAI.")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context[1:] == completion['response']['output'], message="Expected replayable reasoning history.")
    if switch_settings is not None:
        success, message = client.set_settings(settings=switch_settings)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        success, message, switched_context = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=switched_context, type_or_value=list, name="context after switching")
        assert_log(expression=switched_context == context, message="Expected model/provider switching to preserve native reasoning history.")
    success, message, completion = client.prompt(text="Add one to your previous answer. Reply with only the number.")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=completion['text'].strip() == "312", message=f"Expected follow-up answer '312' but got '{completion['text']}'.")

def test_031_openai_reasoning():
    return _reasoning_completion(endpoint="OpenAI", model="gpt-6-luna", reasoning_effort="low", reasoning_summary="auto", stream=False)

def test_032_openai_reasoning_stream():
    return _reasoning_completion(endpoint="OpenAI", model="gpt-6-luna", reasoning_effort="low", reasoning_summary="auto", stream=True)

def test_033_openrouter_reasoning():
    return _reasoning_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", reasoning_effort="low", stream=False)

def test_034_openrouter_reasoning_stream():
    return _reasoning_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", reasoning_effort="low", stream=True)

def test_035_vllm_reasoning():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _reasoning_completion(endpoint="vLLM", model=model, reasoning_effort="low", stream=False)

def test_036_vllm_reasoning_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _reasoning_completion(endpoint="vLLM", model=model, reasoning_effort="low", stream=True)

def test_037_openai_astra_reasoning():
    return _reasoning_completion(endpoint="OpenAI", model="gpt-6-astra", reasoning_effort="low")

def test_038_openai_reasoning_model_switch():
    for summary in [None, "auto"]:
        _reasoning_completion(endpoint="OpenAI", model="gpt-6-luna", reasoning_effort="low", reasoning_summary=summary, switch_settings={'model': "gpt-6-astra"})

def test_039_openai_openrouter_reasoning_switch():
    for summary in [None, "auto"]:
        _reasoning_completion(endpoint="OpenAI", model="gpt-6-luna", reasoning_effort="low", reasoning_summary=summary, switch_settings={'endpoint': "OpenRouter", 'model': "~google/gemini-flash-latest"})

def test_040_openrouter_openai_reasoning_switch():
    for summary in [None, "auto"]:
        _reasoning_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", reasoning_effort="low", reasoning_summary=summary, switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_041_openai_openrouter_reasoning_format():
    for stream in [False, True]:
        _reasoning_completion(endpoint="OpenAI", model="gpt-6-luna", reasoning_effort="low", reasoning_summary="auto", stream=stream,
                              switch_settings={'endpoint': "OpenRouter", 'model': "anthropic/claude-sonnet-5"})

def test_042_openrouter_claude_readable_reasoning_switch():
    return _reasoning_completion(require_readable=True, endpoint="OpenRouter", model="anthropic/claude-sonnet-5", reasoning_effort="low", stream=True,
                                 switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_043_openrouter_deepseek_readable_reasoning_switch():
    return _reasoning_completion(require_readable=True, endpoint="OpenRouter", model="deepseek/deepseek-v4-pro-0813", reasoning_effort="low", stream=True,
                                 switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_044_openrouter_qwen_readable_reasoning_switch():
    return _reasoning_completion(require_readable=True, endpoint="OpenRouter", model="qwen/qwen3.8-flash", reasoning_effort="low", stream=True,
                                 switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_045_openrouter_gemini_readable_reasoning_switch():
    return _reasoning_completion(require_readable=True, endpoint="OpenRouter", model="google/gemini-3.7-flash", reasoning_effort="low", stream=True,
                                 switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_046_openrouter_openai_send_reasoning():
    client = Responses(endpoint="OpenRouter", model="google/gemini-3.7-flash", reasoning_effort="low")

    success, message, completion = client.prompt(text="Remember 372 and blue. Explain in one sentence why 372 is divisible by 3.")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_log(expression=bool(completion['reasoning']), message="Expected native reasoning to exercise omission.")
    success, message, before = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=before, type_or_value=list, name="context before omitting reasoning")
    success, message, completion = client.prompt(text="Repeat the number and color.", endpoint="OpenAI", model="gpt-6-luna", send_reasoning=False)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression="372" in completion['text'] and "blue" in completion['text'].lower(), message="Expected retained facts with reasoning replay disabled.")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context[:len(before)] == before, message="Expected native reasoning history to survive omission.")
    assert_type_value(obj=client.get_settings('send_reasoning'), type_or_value=True, name="setting 'send_reasoning' after the temporary override")
    for send_reasoning in [True, False]:
        success, message, compacted = client.compact(input_items=before, endpoint="OpenAI", model="gpt-6-luna", send_reasoning=send_reasoning)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=compacted, type_or_value=dict, name="compacted response")
        success, message, after = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=after, type_or_value=list, name="context after compaction")
        assert_log(expression=after == context, message="Expected compaction to preserve local history.")

# tool use

def _tool_use(switch_settings=None, **kwargs):
    client = Responses(kwargs)

    tools = [{
        'type': "function",
        'name': name,
        'description': f"Return the secret {name} value.",
        'parameters': {
            'type': "object",
            'properties': {},
            'additionalProperties': False
        },
        'strict': True
    } for name in ["get_number", "get_color"]]
    success, message = client.set_tools(tools=tools)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    for response_type in ["text", "auto", "get_number", "always"]:
        text = "Say hello without tools." if response_type == "text" else "Call get_number to retrieve the secret number. After receiving its result, report the number using decimal digits."
        success, message, completion = client.prompt(text=text, reset_context=True, response_type=response_type)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=completion, type_or_value=dict, name="completion")
        assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
        assert_log(expression=bool(completion['tools']) == (response_type != "text"), message=f"Unexpected tool calls for response type '{response_type}': {completion['tools']}")
        if response_type == "get_number":
            assert_log(expression=all(call['name'] == "get_number" for call in completion['tools']), message="Expected only the named tool.")
            success, message, completion = client.prompt(text=["372"] * len(completion['tools']), response_type="auto")
            assert_type_value(obj=success, type_or_value=bool, name="success")
            assert_type_value(obj=message, type_or_value=str, name="message")
            assert_log(expression=success, message=message)
            assert_type_value(obj=completion, type_or_value=dict, name="completion")
            assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
            assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
            assert_log(expression=not completion['tools'] and "372" in completion['text'], message=f"Expected the string tool result without further calls but got '{completion['text']}' with tools '{completion['tools']}' and status '{completion['response']['status']}'.")

    # single tool call
    success, message, completion = client.prompt(text="Call get_number once to retrieve the secret number.", reset_context=True, response_type="get_number", parallel_tool_calls=False, max_tool_calls=1)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
    assert_log(expression=len(completion['tools']) == 1, message=f"Expected '1' tool call in completion but got '{len(completion['tools'])}'.")

    # parallel tool calls
    success, message, completion = client.prompt(text="Call both get_number and get_color simultaneously. After receiving the results, report the number using decimal digits and the color by name.", reset_context=True, response_type="always", parallel_tool_calls=True, max_tool_calls=2)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
    assert_log(expression=len(completion['tools']) == 2, message=f"Expected '2' tool calls in completion but got '{len(completion['tools'])}'.")
    assert_log(expression={call['name'] for call in completion['tools']} == {tool['name'] for tool in tools}, message="Expected both parallel tools.")
    outputs = []
    for call in completion['tools']:
        assert_type_value(obj=call['call_id'], type_or_value=str, name="call ID")
        assert_log(expression=call['arguments'] == {}, message="Expected empty function arguments.")
        outputs.append({
            'type': "function_call_output",
            'call_id': call['call_id'],
            'output': "372" if call['name'] == "get_number" else "blue"
        })
    success, message, awaited = client.get_awaited_tools()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
    assert_log(expression=awaited == [item['call_id'] for item in outputs], message="Expected pending parallel call IDs.")
    success, message, before = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=before, type_or_value=list, name="context before tool outputs")
    success, message, completion = client.prompt(text=outputs, response_type="auto")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=not completion['tools'] and "372" in completion['text'] and "blue" in completion['text'].lower(), message=f"Expected both tool results without further calls but got '{completion['text']}' with tools '{completion['tools']}' and status '{completion['response']['status']}'.")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context == before + outputs + completion['response']['output'], message="Expected native tool-result history.")
    success, message, awaited = client.get_awaited_tools()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
    assert_log(expression=awaited == [], message="Expected all calls resolved.")
    if switch_settings is not None:
        success, message, tools_before = client.get_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=tools_before, type_or_value=list, name="tools before switching")
        completion = _switch_context(client, switch_settings, "Repeat the secret number and color returned by the tools earlier. Do not call tools again.")
        assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls after switching")
        assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion after switching")
        assert_log(expression=not completion['tools'] and "372" in completion['text'] and "blue" in completion['text'].lower(), message=f"Expected completed tool history reuse after switching but got '{completion['text']}' with calls '{completion['tools']}'.")
        success, message, tools_after = client.get_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=tools_after, type_or_value=list, name="tools after switching")
        assert_log(expression=tools_after == tools_before, message="Expected provider switching to preserve tool definitions.")
        success, message, awaited = client.get_awaited_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
        assert_log(expression=awaited == [], message="Expected no pending calls after switching with completed tool history.")

def test_047_openai_tool_use():
    return _tool_use(endpoint="OpenAI", model="gpt-6-luna", stream=False)

def test_048_openai_tool_use_stream():
    return _tool_use(endpoint="OpenAI", model="gpt-6-luna", stream=True)

def test_049_openrouter_tool_use():
    return _tool_use(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=False)

def test_050_openrouter_tool_use_stream():
    return _tool_use(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=True)

def test_051_vllm_tool_use():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _tool_use(endpoint="vLLM", model=model, stream=False)

def test_052_vllm_tool_use_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _tool_use(endpoint="vLLM", model=model, stream=True)

def test_053_openai_openrouter_tool_switch():
    for stream in [False, True]:
        _tool_use(endpoint="OpenAI", model="gpt-6-luna", stream=stream, switch_settings={'endpoint': "OpenRouter", 'model': "~google/gemini-flash-latest"})

def test_054_openrouter_openai_tool_switch():
    for stream in [False, True]:
        _tool_use(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=stream, switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_055_openrouter_parallel_tool_roundtrip():
    client = Responses(endpoint="OpenRouter", model="google/gemini-3.7-flash", reasoning_effort="low")

    tools = [{
        'type': "function",
        'name': name,
        'description': f"Retrieve secret {name}.",
        'parameters': {
            'type': "object",
            'properties': {},
            'additionalProperties': False
        },
        'strict': True
    } for name in ["number", "color"]]
    success, message = client.set_tools(tools=tools)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message, completion = client.prompt(text="Call both number and color in parallel.", response_type="always")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
    assert_log(expression={call['name'] for call in completion['tools']} == {"number", "color"}, message="Expected both parallel calls.")
    outputs = [{
        'type': "function_call_output",
        'call_id': call['call_id'],
        'output': "372" if call['name'] == "number" else "blue"
    } for call in completion['tools']]
    success, message, before = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=before, type_or_value=list, name="context before tool outputs")
    success, message, completion = client.prompt(text=outputs, endpoint="OpenAI", model="gpt-6-astra", response_type="text")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression="372" in completion['text'] and "blue" in completion['text'].lower(), message="Expected both tool results after switching.")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context == before + outputs + completion['response']['output'], message="Expected native mixed history after tool handoff.")
    assert_type_value(obj=client.get_settings('endpoint'), type_or_value="OpenRouter", name="setting 'endpoint' after the temporary override")
    assert_type_value(obj=client.get_settings('model'), type_or_value="google/gemini-3.7-flash", name="setting 'model' after the temporary override")

    success, message, completion = client.prompt(text="Repeat both secret values without calling tools. Reply with only the number and color.", response_type="text")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression="372" in completion['text'] and "blue" in completion['text'].lower(), message="Expected retained tool results after returning to the original provider.")

# application tool variants

def _application_tool(tool, text, kind, output):
    client = Responses(model="gpt-6-astra")

    success, message = client.set_tools(tools=tool)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message, completion = client.prompt(text=text, response_type="always")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    calls = completion['tools']
    assert_type_value(obj=calls, type_or_value=list, name="tool calls")
    assert_log(expression=bool(calls) and all(call['type'] == kind for call in calls), message=f"Expected '{kind}' calls but got '{calls}'.")
    outputs = []
    for call in calls:
        item = copy.deepcopy(output)
        item['call_id'] = call['call_id']
        outputs.append(item)
    success, message, completion = client.prompt(text=outputs, response_type="text")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    success, message, awaited = client.get_awaited_tools()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
    assert_log(expression=bool(completion['text']) and awaited == [], message="Expected tool-result continuation.")

def test_056_openai_custom_tool():
    return _application_tool(
        {'type': "custom", 'name': "get_number", 'description': "Return the secret number."},
        "Call get_number, then report its result.", "custom_tool_call",
        {'type': "custom_tool_call_output", 'output': "372"}
    )

def test_057_openai_computer_tool():
    success, message, encoded = read_as_b64(file_path=os.path.join(nimbro_api.__path__[0], "test", "assets", "test.png"))
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=encoded, type_or_value=str, name="encoded screenshot")
    return _application_tool(
        {'type': "computer"},
        "Take a screenshot, then describe it. Do not take any other actions.", "computer_call",
        {
            'type': "computer_call_output",
            'output': {
                'type': "computer_screenshot",
                'image_url': f"data:image/png;base64,{encoded}"
            }
        }
    )

def test_058_openai_shell_tool():
    return _application_tool(
        {
            'type': "shell",
            'environment': {'type': "local"}
        },
        "Ask the test shell to run echo 372, then report its output.", "shell_call",
        {
            'type': "shell_call_output",
            'output': [{
                'stdout': "372\n",
                'stderr': "",
                'outcome': {
                    'type': "exit",
                    'exit_code': 0
                }
            }]
        }
    )

def test_059_openai_patch_tool():
    return _application_tool(
        {'type': "apply_patch"},
        "Request deletion of example.txt in the test workspace, then report the supplied operation status.", "apply_patch_call",
        {'type': "apply_patch_call_output", 'status': "completed", 'output': "Deleted example.txt in the test workspace."}
    )

def _tool_search(hosted_tool_type, **kwargs):
    client = Responses(parallel_tool_calls=False, **kwargs)
    search_tool = {
        'type': "tool_search",
        'execution': "client",
        'description': "Find a function that can retrieve a secret test value.",
        'parameters': {
            'type': "object",
            'properties': {'goal': {'type': "string"}},
            'required': ['goal'],
            'additionalProperties': False
        }
    }
    number_tool = {
        'type': "function",
        'name': "get_secret_number",
        'description': "Return the secret test number.",
        'defer_loading': True,
        'strict': True,
        'parameters': {
            'type': "object",
            'properties': {},
            'additionalProperties': False
        }
    }
    success, message = client.set_tools(tools=search_tool)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)

    text = "Search for a function that retrieves the secret test number. Call the function you discover, then report its result in digits."
    success, message, completion = client.prompt(text=text)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    calls = completion['tools']
    assert_type_value(obj=calls, type_or_value=list, name="tool calls")
    assert_log(expression=len(calls) == 1, message=f"Expected one tool search call but got '{calls}'.")
    search_call = calls[0]
    assert_type_value(obj=search_call['type'], type_or_value="tool_search_call", name="search call type")
    assert_type_value(obj=search_call['execution'], type_or_value="client", name="search execution")
    search_id = search_call['call_id']
    assert_type_value(obj=search_id, type_or_value=str, name="search call ID")
    success, message, awaited = client.get_awaited_tools()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
    assert_log(expression=awaited == [search_id], message=f"Expected only search call '{search_id}' to be pending but got '{awaited}'.")

    search_output = {
        'type': "tool_search_output",
        'execution': "client",
        'call_id': search_id,
        'status': "completed",
        'tools': [number_tool]
    }
    success, message, completion = client.prompt(text=search_output)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    calls = completion['tools']
    assert_type_value(obj=calls, type_or_value=list, name="tool calls")
    assert_log(expression=len(calls) == 1, message=f"Expected one discovered function call but got '{calls}'.")
    call = calls[0]
    assert_type_value(obj=call['type'], type_or_value="function_call", name="discovered call type")
    assert_type_value(obj=call['name'], type_or_value=number_tool['name'], name="discovered function name")
    assert_log(expression=call['arguments'] == {}, message="Expected empty function arguments.")
    call_id = call['call_id']
    assert_type_value(obj=call_id, type_or_value=str, name="function call ID")
    success, message, awaited = client.get_awaited_tools()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
    assert_log(expression=awaited == [call_id], message=f"Expected only function call '{call_id}' to be pending but got '{awaited}'.")

    number = "372"
    output = {
        'type': "function_call_output",
        'call_id': call_id,
        'output': number
    }
    success, message, completion = client.prompt(text=output)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=not completion['tools'] and number in completion['text'], message=f"Expected '{number}' without further calls but got '{completion['text']}' with calls '{completion['tools']}'.")
    success, message, awaited = client.get_awaited_tools()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
    assert_log(expression=awaited == [], message=f"Expected no pending calls but got '{awaited}'.")
    _hosted_tool_search(client, hosted_tool_type, number_tool, text)

def _hosted_tool_search(client, hosted_tool_type, number_tool, text):
    success, message = client.set_tools(tools=[{'type': hosted_tool_type}, number_tool])
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)

    success, message, completion = client.prompt(text=text, reset_context=True)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    calls = completion['tools']
    assert_type_value(obj=calls, type_or_value=list, name="tool calls")
    assert_log(expression=len(calls) == 1, message=f"Expected only the discovered function call pending after hosted search but got '{calls}'.")
    call = calls[0]
    assert_type_value(obj=call['type'], type_or_value="function_call", name="discovered call type")
    assert_type_value(obj=call['name'], type_or_value=number_tool['name'], name="discovered function name")
    output = completion['response']['output']
    position = next((index for index, item in enumerate(output) if item['type'] == "function_call" and item['call_id'] == call['call_id']), None)
    assert_type_value(obj=position, type_or_value=int, name="position of discovered call in native output")
    arguments = output[position]['arguments']
    assert_type_value(obj=arguments, type_or_value=str, name="native function arguments")
    assert_type_value(obj=call['arguments'], type_or_value=dict, name="decoded function arguments")
    assert_log(expression=json.loads(arguments) == call['arguments'], message="Expected decoded arguments to match the native function call.")
    search_item_type = "tool_search_output" if hosted_tool_type == "tool_search" else hosted_tool_type
    assert_log(expression=any(item['type'] == search_item_type for item in output[:position]), message="Expected hosted search before the discovered function call.")

    success, message, completion = client.prompt(text="372")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['tools'], type_or_value=list, name="tool calls")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=not completion['tools'] and "372" in completion['text'], message=f"Expected the discovered function result without further calls but got '{completion['text']}' with calls '{completion['tools']}'.")

def test_060_openai_tool_search():
    return _tool_search(hosted_tool_type="tool_search", endpoint="OpenAI", model="gpt-6-luna")

def test_061_openrouter_tool_search():
    return _tool_search(hosted_tool_type="openrouter:tool_search", endpoint="OpenRouter", model="openai/gpt-6-luna")

# interrupt

def _interrupt(**kwargs):
    client = Responses(validate_model=False, retry=10, **kwargs)

    text = "Write a long novel chapter about a computer scientist."
    results = []
    thread = threading.Thread(target=lambda: results.append(client.prompt(text=text)))
    thread.start()
    try:
        thread.join(0.5)
        assert_log(expression=thread.is_alive(), message="Expected an active prompt before interruption.")
        success, interrupt_message = client.interrupt()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=interrupt_message, type_or_value=str, name="message")
        assert_log(expression=success, message=interrupt_message)

        thread.join(5)
        assert_log(expression=not thread.is_alive() and len(results) == 1, message="Expected prompt termination after interruption.")
        success, message, completion = results[0]
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=not success, message=message)
        assert_log(expression="interrupted" in message, message=f"Expected the prompt failure to identify interruption but got '{message}'.")
        assert_type_value(obj=completion, type_or_value=None, name="completion")

        success, message, context = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=context, type_or_value=list, name="context")
        assert_log(expression=context == [], message="Expected interruption not to commit partial history.")
    finally:
        if thread.is_alive():
            client.interrupt()
            thread.join(5)

    return interrupt_message

def test_062_interrupt():
    return _interrupt(stream=False)

def test_063_interrupt_stream():
    return _interrupt(stream=True)

# web search

def _web_search(**kwargs):
    client = Responses(kwargs)

    endpoint = client.get_settings('endpoint')
    success, message = client.set_tools(tools={'type': "openrouter:web_search" if endpoint == "OpenRouter" else "web_search"})
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)

    success, message, completion = client.prompt(text="Search for the official OpenAI Responses API documentation.", response_type="always")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    output = completion['response']['output']
    receipt_types = ["web_search_call", "openrouter:web_search"] if endpoint == "OpenRouter" else ["web_search_call"]
    has_search = any(item.get('type') in receipt_types for item in output)
    if not has_search and endpoint == "OpenRouter":
        usage = completion['response'].get('usage') or {}
        requests = (usage.get('server_tool_use_details') or {}).get('web_search_requests')
        assert_type_value(obj=requests, type_or_value=int, name="OpenRouter web search requests")
        has_search = requests > 0
    assert_log(expression=has_search, message="Expected a native web search call or reported search usage.")

def test_064_openai_web_search():
    return _web_search(endpoint="OpenAI", model="gpt-6-luna")

def test_065_openrouter_web_search():
    return _web_search(endpoint="OpenRouter", model="openai/gpt-6-luna")

# media input

def _media_input(part, switch_settings=None, **kwargs):
    client = Responses(kwargs)

    text = {
        'role': "user",
        'content': [
            {'type': "input_text", 'text': "Describe this input briefly."},
            part
        ]
    }
    success, message, completion = client.prompt(text=text)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=len(completion['text']) > 0, message="Expected text in completion to be a non-empty string.")
    if switch_settings is not None:
        completion = _switch_context(client, switch_settings, "Describe the original media input again, referring to its contents rather than just the previous description.")
        assert_type_value(obj=completion['text'], type_or_value=str, name="media description after switching")
        assert_log(expression=bool(completion['text'].strip()), message="Expected a media description after switching providers.")

    return completion['text']

def _image_file_input(**kwargs):
    return _media_input({'type': "input_image", 'image_url': os.path.join(nimbro_api.__path__[0], "test", "assets", "test.png")}, **kwargs)

def _image_url_input(**kwargs):
    return _media_input({'type': "input_image", 'image_url': "https://www.ais.uni-bonn.de/nimbro/@Home/images/RC24/RoboCup_2024_NimbRo_Home_Final_4__07_21.jpg"}, download_image=False, **kwargs)

def test_066_openai_image_file_input():
    return _image_file_input(endpoint="OpenAI", model="gpt-6-luna")

def test_067_openrouter_image_file_input():
    return _image_file_input(endpoint="OpenRouter", model="~google/gemini-flash-latest")

def test_068_vllm_image_file_input():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _image_file_input(endpoint="vLLM", model=model)

def test_069_openai_image_url_input():
    return _image_url_input(endpoint="OpenAI", model="gpt-6-luna")

def test_070_openrouter_image_url_input():
    return _image_url_input(endpoint="OpenRouter", model="~google/gemini-flash-latest")

def test_071_vllm_image_url_input():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _image_url_input(endpoint="vLLM", model=model)

def test_072_openai_openrouter_image_switch():
    for stream in [False, True]:
        _image_file_input(endpoint="OpenAI", model="gpt-6-luna", stream=stream, switch_settings={'endpoint': "OpenRouter", 'model': "~google/gemini-flash-latest"})

def test_073_openrouter_openai_image_switch():
    for stream in [False, True]:
        _image_file_input(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=stream, switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

def test_074_openrouter_audio_file_input():
    part = {
        'type': "input_audio",
        'input_audio': {
            'data': os.path.join(nimbro_api.__path__[0], "test", "assets", "test.wav"),
            'format': "wav"
        }
    }
    return _media_input(part, endpoint="OpenRouter", model="~google/gemini-flash-latest")

def test_075_openrouter_video_file_input():
    return _media_input({'type': "input_video", 'video_url': os.path.join(nimbro_api.__path__[0], "test", "assets", "test.mp4")}, endpoint="OpenRouter", model="~google/gemini-flash-latest")

def test_076_openrouter_video_url_input():
    return _media_input({'type': "input_video", 'video_url': "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}, endpoint="OpenRouter", model="~google/gemini-flash-latest", download_video=False)

def _file_local_input(**kwargs):
    return _media_input({'type': "input_file", 'file_data': os.path.join(nimbro_api.__path__[0], "test", "assets", "test.pdf")}, **kwargs)

def test_077_openai_file_local_input():
    return _file_local_input(endpoint="OpenAI", model="gpt-6-luna")

def test_078_openrouter_file_local_input():
    return _file_local_input(endpoint="OpenRouter", model="~google/gemini-flash-latest")

def test_079_openrouter_file_url_input():
    return _media_input({'type': "input_file", 'file_url': "https://bitcoinpaper.org/bitcoin.pdf"}, endpoint="OpenRouter", model="~google/gemini-flash-latest", download_file=False)

def test_080_openai_openrouter_file_switch():
    for stream in [False, True]:
        _file_local_input(endpoint="OpenAI", model="gpt-6-luna", stream=stream, switch_settings={'endpoint': "OpenRouter", 'model': "~google/gemini-flash-latest"})

def test_081_openrouter_openai_file_switch():
    for stream in [False, True]:
        _file_local_input(endpoint="OpenRouter", model="~google/gemini-flash-latest", stream=stream, switch_settings={'endpoint': "OpenAI", 'model': "gpt-6-luna"})

# concurrency

def _parallel_worker(index):
    client = Responses(logger_severity="off")

    success, message, completion = client.prompt(text=f"Reply with the number {index}.")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=str(index) in completion['text'], message=f"Expected worker '{index}' to get its own number but got '{completion['text']}'.")
    return index

def test_082_parallel_threads():
    results = []
    errors = []

    def worker(index):
        try:
            results.append(_parallel_worker(index))
        except UnrecoverableError as error:
            errors.append(str(error))
        except Exception as error:
            errors.append(repr(error))

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert_log(expression=not errors, message=f"Concurrent request failures: {errors}")
    assert_log(expression=sorted(results) == list(range(8)), message="Expected all threaded requests to complete.")

def test_083_parallel_processes():
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        results = pool.map(_parallel_worker, range(8))
    assert_log(expression=results == list(range(8)), message="Expected all process requests to complete.")

# service tiers

def _service_tier_completion(**kwargs):
    assert_log(expression='service_tier' in kwargs, message="Expected setting 'service_tier' to be provided by test definition.")
    client = Responses(kwargs)

    success, message, completion = client.prompt(text="Reply with one short greeting.")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=len(completion['text']) > 0, message="Expected text in completion to be a non-empty string.")
    if kwargs['endpoint'] == "OpenAI" and kwargs['service_tier'] == "price":
        assert_type_value(obj=completion['response'].get('service_tier'), type_or_value="flex", name="OpenAI service tier")

def test_084_openai_service_tier_none():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", service_tier=None, stream=False)

def test_085_openai_service_tier_none_stream():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", service_tier=None, stream=True)

def test_086_openrouter_service_tier_none():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier=None, stream=False)

def test_087_openrouter_service_tier_none_stream():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier=None, stream=True)

def test_088_vllm_service_tier_none():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier=None, stream=False)

def test_089_vllm_service_tier_none_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier=None, stream=True)

def test_090_openai_service_tier_price():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", reasoning_effort="none", service_tier="price", stream=False, timeout_read=900, timeout_response=900)

def test_091_openai_service_tier_price_stream():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", reasoning_effort="none", service_tier="price", stream=True, timeout_read=900, timeout_response=900, timeout_chunk_first=900, timeout_chunk_next=60)

def test_092_openrouter_service_tier_price():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier="price", stream=False)

def test_093_openrouter_service_tier_price_stream():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier="price", stream=True)

def test_094_vllm_service_tier_price():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier="price", stream=False)

def test_095_vllm_service_tier_price_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier="price", stream=True)

def test_096_openai_service_tier_latency():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", service_tier="latency", stream=False)

def test_097_openai_service_tier_latency_stream():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", service_tier="latency", stream=True)

def test_098_openrouter_service_tier_latency():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier="latency", stream=False)

def test_099_openrouter_service_tier_latency_stream():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier="latency", stream=True)

def test_100_vllm_service_tier_latency():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier="latency", stream=False)

def test_101_vllm_service_tier_latency_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier="latency", stream=True)

def test_102_openai_service_tier_throughput():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", service_tier="throughput", stream=False)

def test_103_openai_service_tier_throughput_stream():
    return _service_tier_completion(endpoint="OpenAI", model="gpt-6-luna", service_tier="throughput", stream=True)

def test_104_openrouter_service_tier_throughput():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier="throughput", stream=False)

def test_105_openrouter_service_tier_throughput_stream():
    return _service_tier_completion(endpoint="OpenRouter", model="~google/gemini-flash-latest", service_tier="throughput", stream=True)

def test_106_vllm_service_tier_throughput():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier="throughput", stream=False)

def test_107_vllm_service_tier_throughput_stream():
    success, message, model = _vllm_model()
    if not success:
        return message
    return _service_tier_completion(endpoint="vLLM", model=model, service_tier="throughput", stream=True)

# context compaction

def test_108_openai_compact():
    client = Responses(model="gpt-6-luna")

    success, message, completion = client.prompt(text="Remember the number 372. Reply briefly.")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    success, message, before = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=before, type_or_value=list, name="context before compaction")
    success, message, compacted = client.compact(input_items=before)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=compacted, type_or_value=dict, name="compaction response")
    assert_type_value(obj=compacted['object'], type_or_value="response.compaction", name="key 'object' in compaction response")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context == before, message="Expected explicit compaction not to change history.")
    success, message = client.set_context(messages=compacted['output'])
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message, completion = client.prompt(text="What number did I give you?")
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression="372" in completion['text'], message="Expected compacted history reuse.")

# native context and tool results

def test_109_utilities_native_context():
    client = Responses(retry=False)

    endpoint = client.get_settings()['endpoint']
    endpoint['api_flavor'] = "openresponses"
    success, message = client.set_settings(endpoint=endpoint, presence_penalty=0, frequency_penalty=0)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    items = [
        {'role': "user", 'content': "Remember 372."},
        {
            'type': "reasoning",
            'encrypted_content': "opaque",
            'summary': []
        },
        {
            'type': "message",
            'role': "assistant",
            'phase': "final_answer",
            'content': [{'type': "output_text", 'text': "372"}]
        }
    ]
    before = copy.deepcopy(items)
    success, message = client.set_context(messages=items)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="native context")
    assert_log(expression=context[0]['type'] == "message" and context[1:] == items[1:], message="Expected Open Responses normalization and preserved opaque native items.")
    assert_log(expression=items == before, message="Expected caller-owned context not to change.")

def test_110_utilities_tool_results():
    client = Responses(retry=False)

    calls = [
        {
            'type': "function_call",
            'call_id': "partial",
            'name': "lookup",
            'arguments': "{",
            'status': "incomplete"
        },
        {
            'type': "function_call",
            'call_id': "async",
            'name': "lookup",
            'arguments': "{}",
            'async': True
        },
        {
            'type': "function_call",
            'call_id': "program",
            'name': "lookup",
            'arguments': "{}",
            'caller': {
                'type': "program",
                'caller_id': "parent"
            }
        },
        {
            'type': "computer_call",
            'call_id': "computer",
            'actions': [{'type': "screenshot"}]
        },
        {
            'type': "custom_tool_call",
            'call_id': "custom",
            'name': "echo",
            'input': "hello"
        },
        {
            'type': "shell_call",
            'call_id': "shell",
            'action': {'commands': ["echo hello"]}
        },
        {
            'type': "apply_patch_call",
            'call_id': "patch",
            'operation': {
                'type': "delete_file",
                'path': "example.txt"
            }
        }
    ]
    success, message = client.set_context(messages=calls)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    outputs = [
        ({
            'type': "custom_tool_call_output",
            'call_id': "async",
            'output': "wrong type"
        }, ["async", "program", "computer", "custom", "shell", "patch"]),
        ({
            'type': "function_call_output",
            'name': "lookup",
            'caller': {
                'type': "program",
                'caller_id': "parent"
            },
            'output': "372"
        }, ["async", "computer", "custom", "shell", "patch"]),
        ({
            'type': "computer_call_output",
            'call_id': "computer",
            'output': {
                'type': "computer_screenshot",
                'file_id': "file_1",
                'image_url': None
            }
        }, ["async", "custom", "shell", "patch"]),
        ({
            'type': "function_call_output",
            'call_id': "async",
            'output': "372"
        }, ["custom", "shell", "patch"]),
        ("hello", ["shell", "patch"]),
        ({
            'type': "shell_call_output",
            'call_id': "shell",
            'output': [{
                'stdout': "hello",
                'stderr': "",
                'outcome': {
                    'type': "exit",
                    'exit_code': 0
                }
            }]
        }, ["patch"]),
        ({
            'type': "apply_patch_call_output",
            'call_id': "patch",
            'status': "completed"
        }, [])
    ]
    for output, expected in outputs:
        success, message, result = client.prompt(text=output, response_type="none")
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=result, type_or_value=None, name="result of prompt()")
        success, message, awaited = client.get_awaited_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
        assert_log(expression=awaited == expected, message=f"Expected pending tools '{expected}' but got '{awaited}'.")
    calls[0]['arguments'] = "changed"
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    assert_log(expression=context[0]['arguments'] == "{", message="Expected incomplete calls to be preserved without sharing caller data.")

    search_call = {
        'type': "tool_search_call",
        'call_id': "search",
        'execution': "client",
        'arguments': {'goal': "Find the number lookup."}
    }
    success, message = client.set_context(messages=search_call)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    search_output = {
        'type': "tool_search_output",
        'call_id': "search",
        'execution': "client"
    }
    for output, expected_success, expected in [
        (search_output, False, ["search"]),
        (dict(search_output, tools={}, status="completed"), False, ["search"]),
        (dict(search_output, tools=[], status="incomplete"), True, ["search"]),
        (dict(search_output, tools=[], status="completed"), True, [])
    ]:
        success, message, before = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=before, type_or_value=list, name="context before tool search output")
        success, message, result = client.prompt(text=output, response_type="none")
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success == expected_success, message=f"Expected tool search output '{output}' to return '{expected_success}' but got '{success}': {message}")
        assert_type_value(obj=result, type_or_value=None, name="result of prompt()")
        success, message, context = client.get_context()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=context, type_or_value=list, name="context")
        expected_context = before + [output] if expected_success else before
        assert_log(expression=context == expected_context, message=f"Expected tool search context '{expected_context}' but got '{context}'.")
        success, message, awaited = client.get_awaited_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
        assert_log(expression=awaited == expected, message=f"Expected pending search calls '{expected}' but got '{awaited}'.")

    hosted = {
        'type': "shell_call",
        'call_id': "shell",
        'action': {'commands': ["echo hosted"]}
    }
    local = dict(hosted, action={'commands': ["echo local"]})
    success, message = client.set_tools(tools={
        'type': "shell",
        'environment': {'type': "container_auto"}
    })
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message = client.set_context(messages=hosted)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    success, message = client.set_tools(tools={
        'type': "shell",
        'environment': {'type': "local"}
    })
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    for shell_call, expected in [(hosted, []), (local, ["shell"])]:
        success, message = client.set_context(messages=shell_call)
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        success, message, awaited = client.get_awaited_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
        assert_log(expression=awaited == expected, message=f"Expected pending shell calls '{expected}' but got '{awaited}'.")

    for environment, expected in [("container_auto", []), ("local", ["shell"])]:
        success, message = client.set_tools(tools={'type': "shell", 'environment': {'type': environment}})
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        success, message, result = client.prompt(text=local, reset_context=True, response_type="none")
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=result, type_or_value=None, name="result of prompt()")
        success, message, awaited = client.get_awaited_tools()
        assert_type_value(obj=success, type_or_value=bool, name="success")
        assert_type_value(obj=message, type_or_value=str, name="message")
        assert_log(expression=success, message=message)
        assert_type_value(obj=awaited, type_or_value=list, name="awaited tools")
        assert_log(expression=awaited == expected, message=f"Expected pending shell calls '{expected}' after resetting context but got '{awaited}'.")

# optional response data

def _include_response(client, text, response_type="auto"):
    success, message, completion = client.prompt(text=text, response_type=response_type)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=completion, type_or_value=dict, name="completion")
    success, message, context = client.get_context()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=context, type_or_value=list, name="context")
    output = completion['response']['output']
    assert_log(expression=bool(output) and context[-len(output):] == output, message="Expected extra output data preserved in context.")
    return completion

def _include_reasoning(endpoint, field):
    client = Responses(endpoint=endpoint, model="gpt-6-luna" if endpoint == "OpenAI" else "openai/gpt-6-luna", reasoning_effort="low", include=[field])

    completion = _include_response(client, "Find the smallest positive integer n with n modulo 17 = 5 and n modulo 19 = 7. Reply with only n.")
    assert_type_value(obj=completion['text'], type_or_value=str, name="text in completion")
    assert_log(expression=completion['text'].strip() == "311", message=f"Expected initial answer '311' but got '{completion['text']}'.")
    encrypted = [item for item in completion['response']['output'] if item.get('encrypted_content')]
    assert_log(expression=bool(encrypted), message=f"Expected encrypted output with include '{field}'.")
    for item in encrypted:
        assert_type_value(obj=item['encrypted_content'], type_or_value=str, name="encrypted content returned by the provider")
        assert_log(expression=bool(item['encrypted_content'].strip()), message="Expected nonempty returned encrypted content.")
    if field == "reasoning.encrypted_content":
        assert_log(expression=any(item.get('type') == "reasoning" for item in encrypted), message="Expected encrypted reasoning state.")
    followup = _include_response(client, "Add one to your answer. Output only the final integer in digits without separators.")
    assert_type_value(obj=followup['text'], type_or_value=str, name="text in follow-up completion")
    assert_log(expression=followup['text'].strip() == "312", message=f"Expected follow-up answer '312' using replayed history but got '{followup['text']}'.")

def test_111_openai_include_reasoning():
    return _include_reasoning("OpenAI", "reasoning.encrypted_content")

def test_112_openrouter_include_reasoning():
    return _include_reasoning("OpenRouter", "reasoning.encrypted_content")

def test_113_openrouter_include_encrypted_output():
    return _include_reasoning("OpenRouter", "output.encrypted_content")

def _include_file_search(endpoint):
    # Supply a populated vector store belonging to the selected provider/account.
    variable = "OPENAI_TEST_VECTOR_STORE_ID" if endpoint == "OpenAI" else "OPENROUTER_TEST_VECTOR_STORE_ID"
    vector_store_id = os.getenv(variable)
    if not vector_store_id:
        return f"Skipped: Set '{variable}' to a populated vector store to test included file-search results."
    client = Responses(endpoint=endpoint, model="gpt-6-luna" if endpoint == "OpenAI" else "openai/gpt-6-luna", include=["file_search_call.results"])

    success, message = client.set_tools(tools={'type': "file_search", 'vector_store_ids': [vector_store_id]})
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    completion = _include_response(client, "Search the available documents and quote one passage from a document.", response_type="always")
    results = [result for item in completion['response']['output'] if item.get('type') == "file_search_call" for result in item.get('results') or []]
    assert_log(expression=bool(results) and any(result.get('text') for result in results), message="Expected included retrieved document passages.")

def test_114_openai_include_file_search():
    return _include_file_search("OpenAI")

def test_115_openrouter_include_file_search():
    return _include_file_search("OpenRouter")

def test_116_openai_include_code_outputs():
    client = Responses(endpoint="OpenAI", model="gpt-6-luna", include=["code_interpreter_call.outputs"])

    success, message = client.set_tools(tools={'type': "code_interpreter", 'container': {'type': "auto"}})
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    completion = _include_response(client, "Use Python to execute print(372).", response_type="always")
    calls = [item for item in completion['response']['output'] if item.get('type') == "code_interpreter_call"]
    outputs = [output for call in calls for output in call.get('outputs') or []]
    assert_log(expression=any(output.get('type') == "logs" and "372" in output.get('logs', "") for output in outputs), message=f"Expected included code-interpreter logs but got calls '{calls}'.")

def _include_web_search(field):
    client = Responses(include=[field])

    success, message = client.set_tools(tools={'type': "web_search"})
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    completion = _include_response(client, "Search the web for the official OpenAI Responses API documentation.", response_type="always")
    calls = [item for item in completion['response']['output'] if item.get('type') == "web_search_call"]
    if field == "web_search_call.action.sources":
        assert_log(expression=any(source.get('url') for call in calls for source in call.get('action', {}).get('sources') or []), message="Expected included web-search source URLs.")
    else:
        assert_log(expression=any(call.get('results') for call in calls), message="Expected included web-search results.")

def test_117_openai_include_web_results():
    return _include_web_search("web_search_call.results")

def test_118_openai_include_web_sources():
    return _include_web_search("web_search_call.action.sources")
