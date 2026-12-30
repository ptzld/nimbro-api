import os
import uuid

import nimbro_api
from nimbro_api.utility.misc import assert_type_value, assert_log
from ..client.transcriptions import Transcriptions

def test_1_utilities():
    client = Transcriptions()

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
    client = Transcriptions()

    success, message, models = client.get_models()
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    assert_log(expression=success, message=message)
    assert_type_value(obj=models, type_or_value=list, name="result of get_models()")

def _inference(**kwargs):
    client = Transcriptions(timeout_read=30, **kwargs)

    success, message, transcription = client.get_transcription(audio=os.path.join(nimbro_api.__path__[0], "test", "assets", "test.wav"))
    assert_type_value(obj=success, type_or_value=bool, name="success")
    assert_type_value(obj=message, type_or_value=str, name="message")
    endpoint = kwargs['endpoint']
    if not success and endpoint in ["AIS", "vLLM"]:
        if message.startswith("Failed to receive response from Transcriptions API ") and any(
            f": {error}(" in message for error in ["ConnectError", "ConnectTimeout"]
        ):
            return f"Skipped: {endpoint} endpoint is unavailable."
        if message.startswith("Transcriptions API ") and "responded with status code '404'" in message:
            detail = message.partition("': ")[2]
            if detail in ["", "'Not Found'."]:
                return f"Skipped: {endpoint} endpoint does not serve transcriptions."
    assert_log(expression=success, message=message)
    assert_type_value(obj=transcription, type_or_value=dict, name="result of get_transcription()")
    assert_log(expression=bool(transcription['text'].strip()), message="Expected nonempty transcription text.")
    return None

def test_3_openai_inference():
    return _inference(endpoint="OpenAI", model="gpt-transcribe")

def test_4_openrouter_inference():
    return _inference(endpoint="OpenRouter", model="mistralai/voxtral-mini-transcribe-3-1")

def test_5_mistral_inference():
    return _inference(endpoint="Mistral", model="voxtral-mini-transcribe-3-1")

def test_6_groq_inference():
    success, _, _ = nimbro_api.get_api_key(name="GROQ_API_KEY", retry=False, mute=True)
    if not success:
        return "Skipped: GROQ_API_KEY is not configured."
    return _inference(endpoint="Groq", model="whisper-large-v3-turbo")

def test_7_together_ai_inference():
    success, _, _ = nimbro_api.get_api_key(name="TOGETHER_API_KEY", retry=False, mute=True)
    if not success:
        return "Skipped: TOGETHER_API_KEY is not configured."
    return _inference(endpoint="Together AI", model="nvidia/nemotron-3.5-asr-streaming-0.6b")

def test_8_ais_inference():
    success, _, _ = nimbro_api.get_api_key(name="AIS_API_KEY", retry=False, mute=True)
    if not success:
        return "Skipped: AIS_API_KEY is not configured."
    return _inference(endpoint="AIS", model="openai/whisper-large-v3-turbo", validate_model=False)

def test_9_vllm_inference():
    success, _, _ = nimbro_api.get_api_key(name="VLLM_API_KEY", retry=False, mute=True)
    if not success:
        return "Skipped: VLLM_API_KEY is not configured."
    return _inference(endpoint="vLLM", model="openai/whisper-large-v3-turbo", validate_model=False)
