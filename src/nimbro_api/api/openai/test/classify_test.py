import os
import uuid

import nimbro_api
from nimbro_api.utility.misc import assert_type_value, assert_log
from ..client.classify import Classify

def test_1_utilities():
    client = Classify()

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

### No public endpoint currently available

# def test_2_endpoint():
#     client = Classify(
#         endpoint={
#             'name': "robo4",
#             'api_url': "http://robo4:8000/classify",
#             'models_url': "http://robo4:8000/v1/models",
#             'key_type': "plain",
#             'key_value': ""
#         },
#         retry=False,
#     )

#     success, message, models = client.get_models()
#     assert_type_value(obj=success, type_or_value=bool, name="success")
#     assert_type_value(obj=message, type_or_value=str, name="message")
#     assert_log(expression=success, message=message)
#     assert_type_value(obj=models, type_or_value=list, name="result of get_models()")

# def test_3_inference():
#     client = Classify(
#         mode="input",
#         endpoint={
#             'name': "robo4",
#             'api_url': "http://robo4:8000/classify",
#             'models_url': "http://robo4:8000/v1/models",
#             'key_type': "plain",
#             'key_value': ""
#         },
#         retry=False,
#     )

#     success, message, classification = client.classify(prompt="This is a test.")
#     assert_type_value(obj=success, type_or_value=bool, name="success")
#     assert_type_value(obj=message, type_or_value=str, name="message")
#     assert_log(expression=success, message=message)
#     assert_type_value(obj=classification, type_or_value=dict, name="result of classify()")
