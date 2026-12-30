import os
import uuid

import nimbro_api
from nimbro_api.utility.misc import assert_type_value, assert_log
from ..client.images import Images

def test_1_utilities():
    client = Images()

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

def test_2_endpoint():
    client = Images()

    success, message, models = client.get_models()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=models, type_or_value=list, name="result of get_models()")

def _inference(prompt="A cat named 'The evil power in Mirkwood'.", **kwargs):
    client = Images(cache_read=False, timeout_read=180, retry=False, **kwargs)

    success, message, image = client.get_image(prompt=prompt)
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    endpoint = kwargs['endpoint']
    if not success and endpoint == "vLLM":
        if message.startswith("Failed to receive response from Images API ") and any(
            f": {error}(" in message for error in ["ConnectError", "ConnectTimeout"]
        ):
            return f"Skipped: {endpoint} endpoint is unavailable."
        if message.startswith("Images API ") and "responded with status code '404'" in message:
            detail = message.partition("': ")[2]
            if detail in ["", "'Not Found'."]:
                return f"Skipped: {endpoint} endpoint does not serve image generation."
    assert_log(expression=success, message=message)
    assert_type_value(obj=image, type_or_value=str, name="result of get_image()")
    assert_log(expression=os.path.isfile(image) and os.path.getsize(image) > 0, message=f"Expected a nonempty generated image file at '{image}'.")
    output_format = kwargs.get('output_format', "")
    if output_format != "":
        assert_log(expression=image.endswith(f".{output_format}"), message=f"Expected generated file '{image}' to have extension '{output_format}'.")
    return None

def test_3_openai_inference():
    return _inference(endpoint="OpenAI", model="gpt-image-2.6-flare", quality="low", output_format="jpeg")

def test_4_openrouter_inference():
    return _inference(endpoint="OpenRouter", model="google/gemini-nano-banana-3")

def test_5_vllm_inference():
    success, _, _ = nimbro_api.get_api_key(name="VLLM_API_KEY", retry=False, mute=True)
    if not success:
        return "Skipped: VLLM_API_KEY is not configured."
    return _inference(endpoint="vLLM", model="Qwen/Qwen-Image", validate_model=False)
