import datetime
from urllib.parse import urlsplit

import nimbro_api
from nimbro_api.utility.api import get_request
from nimbro_api.utility.misc import UnrecoverableError, assert_type_value, assert_log

def validate_connection(self, api_key):
    if self._settings['validate_model'] is False:
        success = True
        message = "Not probing Models API."
    elif 'models_url' not in self._endpoint:
        success = True
        message = "Not probing Models API for endpoint that does not contain a Models URL."
    else:
        age = 0 if self._settings['validate_model'] is True else self._settings['validate_model']
        success, message, models = self.get_models(age=age, api_key=api_key)
        if success:
            if len(models) == 0:
                self._logger.warn(message)
            else:
                self._logger.debug(message)

            # evaluate
            model = self._settings['model']
            flavor = self._endpoint.get('api_flavor')
            if flavor is None and urlsplit(self._endpoint['api_url']).hostname in {"openrouter.ai", "eu.openrouter.ai", "us.openrouter.ai"}:
                flavor = "openrouter"
            if model not in models and flavor == "openrouter":
                # Only routing variants are absent from OpenRouter's catalog.
                slug, *variants = model.split(":")
                routing = {"nitro", "floor", "exacto", "online"}
                model = ":".join([slug] + [variant for variant in variants if variant not in routing])
            if model in models:
                message = f"Model '{self._settings['model']}' is served under Models API '{self._endpoint['models_url']}'."
            else:
                raise UnrecoverableError(f"Model '{self._settings['model']}' is not served under Models API '{self._endpoint['models_url']}': {models}")

    if success:
        self._logger.debug(message)

    return success, message

def get_models(self, age, api_key=None):
    # parse arguments
    assert_type_value(obj=age, type_or_value=[int, float, None], name="argument 'age'")
    if isinstance(age, (int, float)):
        assert_log(expression=age >= 0, message=f"Expected argument 'age' provided as '{type(age).__name__}' to be non-negative but got '{age}'.")

    # validate endpoint
    if 'models_url' not in self._endpoint:
        message = f"Endpoint '{self._settings['endpoint']}' does not specify a URL for the Models API."
        return False, message, None

    if age is None or age > 0:
        # query cache
        success, message, cache = nimbro_api.query_cache(
            category="models",
            identifier=self._endpoint['models_url'],
            age=age,
            mute=True
        )
        if success and isinstance(cache['data'], list) and all(isinstance(model, str) and model.strip() for model in cache['data']):
            cached_stamp = datetime.datetime.fromisoformat(cache['stamp'])
            now_stamp = datetime.datetime.now(datetime.timezone.utc)
            delta = (now_stamp - cached_stamp).total_seconds()
            models = cache['data']
            if len(models) == 0:
                message = f"Models API '{self._endpoint['models_url']}' did not serve any models '{delta:.3f}s' ago."
            else:
                message = f"Models served '{delta:.3f}s' ago under Models API '{self._endpoint['models_url']}': {models}"
            return True, message, models
        self._logger.debug(message)

    if api_key is None:
        # retrieve API key
        success, message, api_key = self.get_api_key()
        if not success:
            raise UnrecoverableError(message)

    # use Models API
    headers = {
        'Content-Type': "application/json",
        'Authorization': f"Bearer {api_key}",
        'HTTP-Referer': "https://github.com/ptzld/nimbro-api",
        'X-Title': "NimbRo API"
    }
    if api_key == "":
        del headers['Authorization']
    success, message, response = get_request(
        api_name="Models API",
        api_url=self._endpoint['models_url'],
        headers=headers,
        timeout=(self._settings['timeout_connect'], self._settings['timeout_read']),
        logger=self._logger
    )
    if not success:
        return False, message, None
    self._logger.debug(message)

    # parse response
    try:
        data = response.json()['data']
        assert_type_value(obj=data, type_or_value=list, name="key 'data' in Models API response")
        models = []
        for index, entry in enumerate(data):
            model = entry['id']
            name = f"key 'id' in Models API entry '{index}'"
            assert_type_value(obj=model, type_or_value=str, name=name)
            assert_log(expression=bool(model.strip()), message=f"Expected a nonblank model ID in {name}.")
            models.append(model)
    except Exception as e:
        success = False
        message = f"Failed to parse response from Models API '{self._endpoint['models_url']}': {repr(e)}"
        models = None
    else:
        if len(models) == 0:
            message = f"There are no models served under Models API '{self._endpoint['models_url']}'."
        else:
            message = f"Models served under Models API '{self._endpoint['models_url']}': {models}"

    # update cache
    if success:
        _success, _message = nimbro_api.update_cache(
            category="models",
            identifier=self._endpoint['models_url'],
            data=models,
            mute=True
        )
        if _success:
            self._logger.debug(_message)
        else:
            self._logger.warn(_message)

    return success, message, models
